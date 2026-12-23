//! `SlackAdapter`: Socket Mode receive loop + `chat.postMessage` send,
//! implementing the frozen F3a `hermes_gateway::PlatformAdapter` trait.
//!
//! Shutdown is cancel-before-close, mirroring Python's
//! `_stop_socket_mode_handler`: the receive/ack loop is cancelled and
//! awaited first (bounded by the 15 s [`SHUTDOWN_WATCHDOG`]), and only
//! then is the socket closed — closing first would let a dead client's
//! reconnect loop respawn underneath us. `next_inbound` yields `None`
//! once the inbound channel closes at shutdown.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_gateway::messaging::LiveState;
use hermes_gateway::{
    AdapterCapabilities, AdapterError, ChatInfo, Download, Event, FileKind, InboundMessage, Limits,
    MediaMessage, MediaSource, OutboundMessage, PlatformAdapter, ReceiptId, RemoteFile, Route,
    messaging::Choice,
};
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinHandle;

use crate::block_kit::{
    MAX_ACTIONS_ELEMENTS, MAX_MESSAGE_LENGTH, actions_block, button_block, chunk_text,
    post_message_payload, sanitize_blocks, section_block,
};
pub use crate::events_api::events_router;
use crate::normalize::{
    CHOICE_ACTION_ID, SlashForm, ack_payload, event_callback_payload, extract_envelope_id,
    is_disconnect_frame, is_hello_frame, is_ping_frame, is_pong_frame, normalize_block_actions,
    normalize_envelope, normalize_rich_message, normalize_slash_event, parse_slash_form,
    thread_ts_of,
};
use crate::rehydrate;
use crate::ssrf;
use crate::transport::{
    MAX_PRIVATE_FILE_BYTES, SlackTransport, SocketStream, TransportError, validate_socket_url,
};
use crate::watermark::ThreadWatermarks;

pub const PLATFORM: &str = "slack";

/// Watchdog poll interval (Python polls every 15 s).
pub const WATCHDOG_INTERVAL: Duration = Duration::from_secs(15);
/// Silence after which the socket is considered stale (Python grace:
/// `max(60 s, 2 * ping_interval)`).
pub const STALE_AFTER: Duration = Duration::from_secs(60);
/// Bound on awaiting loop cancellation during shutdown before aborting.
pub const SHUTDOWN_WATCHDOG: Duration = Duration::from_secs(15);
/// How long the managed socket waits for `hello` after dialing.
const HELLO_WAIT: Duration = Duration::from_secs(30);
/// Settlement window for an accepted rich envelope: `settled(true)`
/// arriving later leaves the envelope unacknowledged for Slack retry.
const ACK_TIMEOUT: Duration = Duration::from_millis(2_500);
/// Redial delays after `disconnect`/EOF/stale/close, capped at 30 s.
const REDIAL_DELAYS: &[u64] = &[1, 2, 4, 8, 16, 30];
/// Bound on tracked-but-unsettled rich envelopes (full → the new
/// envelope stays unacknowledged for Slack retry).
const PENDING_CAP: usize = 256;
/// Bound on envelope ids remembered per normalized event.
const MAX_ENVELOPES_PER_EVENT: usize = 16;
/// Bound on remembered normalized event ids (reconnect replays share
/// one durable event instead of re-queueing).
const SEEN_CAP: usize = 2_048;
/// Bound on retained rehydrate diagnostics (fixed strings only, no
/// provider detail, no token material).
const REHYDRATE_DIAGNOSTICS_CAP: usize = 32;

const INBOUND_CAPACITY: usize = 256;
const RICH_CAPACITY: usize = 256;
const TOUCHED_CAPACITY: usize = 5_000;
/// Private refusal for an unauthorized S4 button click. The prompt is
/// never mutated; only the clicker sees this, via `chat.postEphemeral`.
const BUTTON_REFUSAL: &str = "Only the person this prompt is for can answer it.";

/// Fixed failure for every inbound file download error: missing scopes,
/// login HTML, mismatched ids, oversized or unknown-size documents and
/// transport failures all surface this notice. It carries no URL, status
/// or provider body.
pub const FILE_UNAVAILABLE: &str =
    "[Slack attachment notice] File unavailable. Check the app's files:read scope.";

fn unavailable() -> AdapterError {
    AdapterError::Platform {
        platform: PLATFORM.to_owned(),
        message: FILE_UNAVAILABLE.to_owned(),
    }
}

/// Split a durable file ref into its `(team, file id)` pair. Anything
/// else (unparsable JSON, wrong shape, empty ids) is refused with the
/// fixed notice.
fn parse_file_ref(raw: &str) -> Option<(String, String)> {
    let value: Value = serde_json::from_str(raw).ok()?;
    let ids = value.as_array()?;
    if ids.len() != 2 {
        return None;
    }
    let team = ids[0].as_str().filter(|id| !id.is_empty())?;
    let file_id = ids[1].as_str().filter(|id| !id.is_empty())?;
    Some((team.to_owned(), file_id.to_owned()))
}

/// Ingress rejection for [`SlackAdapter::offer_payload`]: `Invalid` is a
/// malformed payload (HTTP 400), `ForeignTeam` names another workspace
/// (HTTP 403) and `Unavailable` is a full queue or a draining adapter
/// (HTTP 503, Slack retries).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SlackIngressError {
    Invalid,
    ForeignTeam,
    Unavailable,
}

/// Slack delivery mode of one live installation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SlackMode {
    /// Socket Mode websocket (default transport).
    Socket,
    /// Signed Events API HTTP delivery.
    Events,
}

/// Live routing configuration for one Slack installation. Defaults
/// (applied by the factory, Plan 02 G3): `require_mention`,
/// `reply_in_thread` and `dm_top_level_threads_as_sessions` are
/// `true`; every other flag is `false` and every list is empty.
#[derive(Clone, Debug)]
pub struct SlackLive {
    pub mode: SlackMode,
    pub team: String,
    pub checkpoint: PathBuf,
    pub require_mention: bool,
    pub thread_require_mention: bool,
    pub strict_mention: bool,
    pub ignore_other_user_mentions: bool,
    pub thread_followup_silence: bool,
    pub disable_dms: bool,
    pub reply_in_thread: bool,
    pub dm_top_level_threads_as_sessions: bool,
    pub allowed_channels: Vec<String>,
    pub ignored_channels: Vec<String>,
    pub free_response_channels: Vec<String>,
    pub require_mention_channels: Vec<String>,
    pub commands: Vec<String>,
}

/// Bounded set of `(channel, thread root)` pairs the bot has
/// addressed or replied in. Follow-ups in these threads wake the
/// bot without a fresh mention; oldest entries evict past the cap.
#[derive(Debug, Default)]
struct TouchedThreads {
    set: HashSet<(String, String)>,
    order: VecDeque<(String, String)>,
}

impl TouchedThreads {
    fn snapshot(&self) -> HashSet<(String, String)> {
        self.set.clone()
    }

    fn mark(&mut self, channel: &str, root: &str) {
        let key = (channel.to_owned(), root.to_owned());
        if self.set.insert(key.clone()) {
            self.order.push_back(key);
            while self.order.len() > TOUCHED_CAPACITY {
                match self.order.pop_front() {
                    Some(old) => {
                        self.set.remove(&old);
                    }
                    None => break,
                }
            }
        }
    }
}

/// Adapter configuration. Tokens come from the environment
/// (`SLACK_BOT_TOKEN`, `SLACK_APP_TOKEN`) via [`SlackConfig::from_env`].
///
/// `Debug` never renders token material: both fields print redacted.
#[derive(Clone)]
pub struct SlackConfig {
    pub bot_token: String,
    pub app_token: String,
}

impl std::fmt::Debug for SlackConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlackConfig")
            .field("bot_token", &"[REDACTED]")
            .field("app_token", &"[REDACTED]")
            .finish()
    }
}

impl SlackConfig {
    /// Read tokens from `SLACK_BOT_TOKEN` / `SLACK_APP_TOKEN`.
    /// Missing either is an `Unavailable` error, never a panic, and the
    /// message names the variable without echoing any value.
    pub fn from_env() -> Result<Self, AdapterError> {
        Self::from_vars(
            std::env::var("SLACK_BOT_TOKEN").ok(),
            std::env::var("SLACK_APP_TOKEN").ok(),
        )
    }

    /// Build from already-read token values (the `from_env` core, split
    /// out so tests exercise every missing-token branch without mutating
    /// process env). Missing or blank either token is `Unavailable`;
    /// the error names the variable and never echoes a value.
    pub fn from_vars(
        bot_token: Option<String>,
        app_token: Option<String>,
    ) -> Result<Self, AdapterError> {
        let bot_token = bot_token
            .filter(|v| !v.trim().is_empty())
            .ok_or_else(|| AdapterError::Unavailable("SLACK_BOT_TOKEN is not set".to_owned()))?;
        let app_token = app_token
            .filter(|v| !v.trim().is_empty())
            .ok_or_else(|| AdapterError::Unavailable("SLACK_APP_TOKEN is not set".to_owned()))?;
        Ok(Self {
            bot_token,
            app_token,
        })
    }

    /// Dummy-token config for tests and simulations.
    pub fn for_test() -> Self {
        Self {
            bot_token: "xoxb-test-dummy".to_owned(),
            app_token: "xapp-test-dummy".to_owned(),
        }
    }
}

/// One tracked-but-unsettled rich event: every envelope id Slack may
/// retry, plus when the event was first admitted (settlements past
/// [`ACK_TIMEOUT`] no longer acknowledge).
struct PendingEntry {
    envelopes: Vec<String>,
    first_seen: Instant,
}

/// Bounded FIFO of normalized event ids already delivered. Reconnect
/// replays share one durable event instead of re-queueing.
#[derive(Default)]
struct SeenIds {
    set: HashSet<String>,
    order: VecDeque<String>,
}

impl SeenIds {
    /// Remember `event_id`, evicting oldest past the cap. Returns
    /// `true` when the id was already known (a duplicate delivery).
    fn insert(&mut self, event_id: &str) -> bool {
        if self.set.contains(event_id) {
            return true;
        }
        self.set.insert(event_id.to_owned());
        self.order.push_back(event_id.to_owned());
        while self.order.len() > SEEN_CAP {
            match self.order.pop_front() {
                Some(old) => {
                    self.set.remove(&old);
                }
                None => break,
            }
        }
        false
    }

    /// Forget `event_id` (admission withdrawn: full queue or full
    /// pending map leaves the envelope for Slack retry).
    fn remove(&mut self, event_id: &str) {
        self.set.remove(event_id);
        self.order.retain(|id| id != event_id);
    }
}

struct Inner {
    config: SlackConfig,
    transport: Arc<dyn SlackTransport>,
    inbound_rx: tokio::sync::Mutex<Option<mpsc::Receiver<InboundMessage>>>,
    /// Taken (`None`) at shutdown so `next_inbound` observes channel close.
    inbound_tx: Mutex<Option<mpsc::Sender<InboundMessage>>>,
    socket: Mutex<Option<Arc<dyn SocketStream>>>,
    loop_handle: Mutex<Option<JoinHandle<()>>>,
    /// Serializes the managed lifecycle: start, redial and shutdown
    /// never interleave a connection swap.
    lifecycle: tokio::sync::Mutex<()>,
    /// Connection generation: fencing token so exactly one reader owns
    /// the current connection. Bumped before every close and every
    /// spawn; a reader whose generation mismatches exits quietly.
    generation: AtomicU64,
    /// Connection state for live installations; `None` for standalone
    /// adapters without a live configuration.
    live_state: Mutex<Option<LiveState>>,
    /// `event_id` → envelopes awaiting durable settlement.
    pending: Mutex<HashMap<String, PendingEntry>>,
    /// `event_id` → Events API waiter awaiting durable settlement.
    http_pending: Mutex<HashMap<String, oneshot::Sender<bool>>>,
    /// Normalized event ids already delivered (bounded dedup).
    seen: Mutex<SeenIds>,
    /// Persistent cancel flag (`watch` state survives missed wakeups,
    /// unlike a bare `Notify`): `true` asks the receive loop to exit.
    cancel: watch::Sender<bool>,
    /// Keepalive receiver: `watch::send` fails (dropping the value) with
    /// zero receivers, which would lose a cancel sent before the loop
    /// task first subscribes. Holding one forever makes sends stick.
    _cancel_keepalive: watch::Receiver<bool>,
    closed: AtomicBool,
    shutting_down: AtomicBool,
    last_activity: Mutex<Instant>,
    malformed_count: AtomicUsize,
    shutdown_events: Mutex<Vec<String>>,
    watermarks: Arc<ThreadWatermarks>,
    /// `(channel, thread root)` pairs already rehydrated under the
    /// current connection generation (one attempt per thread per
    /// generation; cleared on every successful (re)connect).
    rehydrate_attempts: Mutex<HashSet<(String, String)>>,
    /// Cached `conversations.history` thread-root lookups (2,500
    /// entries, 60 s TTL); persists across generations so a reconnect
    /// does not refetch a root fetched just before the drop.
    root_cache: Mutex<rehydrate::RootLookupCache>,
    /// `event_id` → `(channel, thread root)` for admitted addressed
    /// thread events awaiting durable settlement. Bounded like the
    /// pending map; entries leave on settlement.
    settled_meta: Mutex<HashMap<String, (String, String)>>,
    /// Fixed rehydrate diagnostics (e.g. `missing_scope`), newest
    /// last, bounded. The failed fetch itself never advances the
    /// persisted watermark past the currently settled message.
    rehydrate_diagnostics: Mutex<VecDeque<String>>,
    /// Live routing configuration; `None` keeps the legacy
    /// `InboundMessage` queue behavior for standalone callers.
    live: Mutex<Option<SlackLive>>,
    /// S4 choice-prompt text by `(channel, prompt ts)`, recorded by
    /// [`SlackAdapter::send_choices`] so a later button verdict can
    /// retire the controls with the prompt's own fallback text.
    /// Bounded like the pending map; arbitrary eviction past the cap.
    prompt_texts: Mutex<HashMap<(String, String), String>>,
    /// Prompts already retired (or refused past retirement): later
    /// verdicts for them are no-ops, which doubles as the
    /// double-click guard.
    retired_prompts: Mutex<HashSet<(String, String)>>,
    /// Own bot user id, resolved by `auth.test` at rich startup.
    /// Rich normalization stays unavailable while this is `None`.
    bot_user_id: Mutex<Option<String>>,
    touched: Mutex<TouchedThreads>,
    rich_tx: Mutex<Option<mpsc::Sender<Event>>>,
    rich_rx: tokio::sync::Mutex<Option<mpsc::Receiver<Event>>>,
}

/// Slack platform adapter (Socket Mode only; no webhook listener).
#[derive(Clone)]
pub struct SlackAdapter {
    inner: Arc<Inner>,
}

impl SlackAdapter {
    pub fn new(config: SlackConfig, transport: Arc<dyn SlackTransport>) -> Self {
        let (tx, rx) = mpsc::channel::<InboundMessage>(INBOUND_CAPACITY);
        let (rich_tx, rich_rx) = mpsc::channel::<Event>(RICH_CAPACITY);
        let (cancel_tx, cancel_rx) = watch::channel(false);
        Self {
            inner: Arc::new(Inner {
                config,
                transport,
                inbound_rx: tokio::sync::Mutex::new(Some(rx)),
                inbound_tx: Mutex::new(Some(tx)),
                rich_rx: tokio::sync::Mutex::new(Some(rich_rx)),
                rich_tx: Mutex::new(Some(rich_tx)),
                prompt_texts: Mutex::new(HashMap::new()),
                retired_prompts: Mutex::new(HashSet::new()),
                lifecycle: tokio::sync::Mutex::new(()),
                generation: AtomicU64::new(0),
                live_state: Mutex::new(None),
                pending: Mutex::new(HashMap::new()),
                http_pending: Mutex::new(HashMap::new()),
                seen: Mutex::new(SeenIds::default()),
                live: Mutex::new(None),
                bot_user_id: Mutex::new(None),
                touched: Mutex::new(TouchedThreads::default()),
                socket: Mutex::new(None),
                loop_handle: Mutex::new(None),
                cancel: cancel_tx,
                _cancel_keepalive: cancel_rx,
                closed: AtomicBool::new(false),
                shutting_down: AtomicBool::new(false),
                last_activity: Mutex::new(Instant::now()),
                malformed_count: AtomicUsize::new(0),
                shutdown_events: Mutex::new(Vec::new()),
                watermarks: Arc::new(ThreadWatermarks::new()),
                rehydrate_attempts: Mutex::new(HashSet::new()),
                root_cache: Mutex::new(rehydrate::RootLookupCache::new()),
                settled_meta: Mutex::new(HashMap::new()),
                rehydrate_diagnostics: Mutex::new(VecDeque::new()),
            }),
        }
    }

    /// Production adapter over [`crate::transport::HttpTransport`].
    pub fn from_env() -> Result<Self, AdapterError> {
        let config = SlackConfig::from_env()?;
        let transport: Arc<dyn SlackTransport> = Arc::new(crate::transport::HttpTransport::new(
            config.bot_token.clone(),
            config.app_token.clone(),
        ));
        Ok(Self::new(config, transport))
    }

    pub fn config(&self) -> &SlackConfig {
        &self.inner.config
    }

    /// Attach the live routing configuration. Call before `start`:
    /// the receive loop then normalizes rich [`Event`]s into the
    /// bounded rich queue instead of the legacy inbound queue.
    pub fn with_live(self, live: SlackLive) -> Self {
        *self.inner.live.lock().expect("live lock") = Some(live);
        *self.inner.live_state.lock().expect("state lock") = Some(LiveState::Starting);
        self
    }

    /// Where the live connection is. `None` for standalone adapters
    /// without a live configuration.
    pub fn live_state(&self) -> Option<LiveState> {
        self.inner.live_state.lock().expect("state lock").clone()
    }

    fn set_state(&self, state: LiveState) {
        if self.inner.live.lock().expect("live lock").is_some() {
            *self.inner.live_state.lock().expect("state lock") = Some(state);
        }
    }

    /// Record the bot's own user id (resolved by `auth.test` at rich
    /// startup). Rich messages stay unavailable until this is set.
    pub fn set_bot_user_id(&self, user_id: &str) {
        *self.inner.bot_user_id.lock().expect("bot id lock") = Some(user_id.to_owned());
    }

    fn mark_touched(&self, channel: &str, root: &str) {
        self.inner
            .touched
            .lock()
            .expect("touched lock")
            .mark(channel, root);
    }

    /// Per-thread watermark tracker (gateway persists snapshots via
    /// `SessionPort`; this crate opens no database).
    pub fn watermarks(&self) -> &Arc<ThreadWatermarks> {
        &self.inner.watermarks
    }

    /// Fixed rehydrate diagnostics retained so far, oldest first.
    pub fn rehydrate_diagnostics(&self) -> Vec<String> {
        self.inner
            .rehydrate_diagnostics
            .lock()
            .expect("diagnostics lock")
            .iter()
            .cloned()
            .collect()
    }

    fn push_diagnostic(&self, diagnostic: String) {
        let mut guard = self
            .inner
            .rehydrate_diagnostics
            .lock()
            .expect("diagnostics lock");
        guard.push_back(diagnostic);
        while guard.len() > REHYDRATE_DIAGNOSTICS_CAP {
            guard.pop_front();
        }
    }

    /// Claim the single rehydration attempt for `(channel, root)`
    /// under the current connection generation: `true` for the first
    /// claimant, `false` when this thread was already attempted.
    fn claim_rehydrate(&self, channel: &str, root: &str) -> bool {
        self.inner
            .rehydrate_attempts
            .lock()
            .expect("rehydrate attempts lock")
            .insert((channel.to_owned(), root.to_owned()))
    }

    /// Restore durable thread watermarks after a successful `auth.test`:
    /// a foreign-team or wrong-version checkpoint restores nothing, and
    /// every restored root re-arms bot-touched wakeup (those roots were
    /// settled before they were persisted, so follow-ups wake without
    /// a fresh mention; unknown threads still need one for cold wakeup).
    fn restore_thread_checkpoints(&self, live: &SlackLive) {
        let marks = rehydrate::load_checkpoint_marks(&live.checkpoint, &live.team);
        if marks.is_empty() {
            return;
        }
        self.inner.watermarks.restore(&marks);
        let mut touched = self.inner.touched.lock().expect("touched lock");
        for (channel, root, _) in &marks {
            touched.mark(channel, root);
        }
    }

    /// Rewrite the checkpoint after durable settlement of an addressed
    /// thread event: sorted marks, 5,000 cap, ids only, atomically at
    /// `0600`. A failed write keeps the previous file (the rename never
    /// lands) and records a fixed diagnostic; the next settlement
    /// retries from the live watermarks.
    fn save_thread_checkpoint(&self, live: &SlackLive) {
        let marks = self.inner.watermarks.snapshot();
        if let Err(error) = rehydrate::save_checkpoint_marks(&live.checkpoint, &live.team, &marks) {
            self.push_diagnostic(format!("slack checkpoint save failed: {}", error.kind()));
        }
    }

    /// Bind one verified Events API payload to the authenticated
    /// workspace before normalization. `None` means ignored (policy
    /// drop or a retried delivery of an already admitted event);
    /// `Some` is a durable settlement receiver resolved by [`settled`].
    /// The profile is this adapter's own live configuration: the body
    /// never selects it. Sync like the Socket Mode reader's admission
    /// (bounded `try_send`, no network await).
    pub fn offer_payload(
        &self,
        payload: &Value,
    ) -> Result<Option<oneshot::Receiver<bool>>, SlackIngressError> {
        let live = self
            .inner
            .live
            .lock()
            .expect("live lock")
            .clone()
            .ok_or(SlackIngressError::Invalid)?;
        if self.inner.closed.load(Ordering::SeqCst)
            || self.inner.shutting_down.load(Ordering::SeqCst)
        {
            return Err(SlackIngressError::Unavailable);
        }
        match bound_workspace(payload, &live.team) {
            Some(true) | None => {}
            Some(false) => return Err(SlackIngressError::ForeignTeam),
        }
        let bot = self.inner.bot_user_id.lock().expect("bot id lock").clone();
        let touched = self.inner.touched.lock().expect("touched lock").snapshot();
        match normalize_rich_message(payload, &live, bot.as_deref(), &touched) {
            Err(_) => Err(SlackIngressError::Invalid),
            Ok(None) => Ok(None),
            Ok(Some(event)) => self.admit_http_event(event),
        }
    }

    /// Bind one verified S4 form body (URL-encoded slash params or one
    /// encoded JSON `payload` for `block_actions`) to the authenticated
    /// workspace before normalization. Same settlement contract as
    /// [`SlackAdapter::offer_payload`]: `None` means ignored (policy
    /// drop or a retried delivery of an already admitted event);
    /// `Some` is a durable settlement receiver resolved by [`settled`].
    /// Only S3-signed bodies are parsed — the signature is verified by
    /// the Events API router before this runs. The trigger id and any
    /// response URL never enter the admitted event.
    pub fn offer_form(
        &self,
        body: &str,
    ) -> Result<Option<oneshot::Receiver<bool>>, SlackIngressError> {
        let live = self
            .inner
            .live
            .lock()
            .expect("live lock")
            .clone()
            .ok_or(SlackIngressError::Invalid)?;
        if self.inner.closed.load(Ordering::SeqCst)
            || self.inner.shutting_down.load(Ordering::SeqCst)
        {
            return Err(SlackIngressError::Unavailable);
        }
        let form = parse_slash_form(body).map_err(|_| SlackIngressError::Invalid)?;
        let payload = match &form {
            SlashForm::Slash(params) | SlashForm::Actions(params) => params,
        };
        match bound_workspace(payload, &live.team) {
            Some(true) | None => {}
            Some(false) => return Err(SlackIngressError::ForeignTeam),
        }
        let normalized = match &form {
            SlashForm::Slash(params) => normalize_slash_event(params, &live),
            SlashForm::Actions(payload) => normalize_block_actions(payload, &live),
        };
        match normalized {
            Err(_) => Err(SlackIngressError::Invalid),
            Ok(None) => Ok(None),
            Ok(Some(event)) => self.admit_http_event(event),
        }
    }

    /// Admit one Events API event through the same bounded rich queue
    /// and dedup map as Socket Mode. Duplicates share the one durable
    /// event: only the original Slack event identity dedups, never
    /// transport headers. A full waiter map or a full/closed queue
    /// withdraws tracking so Slack's retry re-admits a fresh entry.
    fn admit_http_event(
        &self,
        event: Event,
    ) -> Result<Option<oneshot::Receiver<bool>>, SlackIngressError> {
        let event_id = event.event_id.clone();
        if self.inner.seen.lock().expect("seen lock").insert(&event_id) {
            return Ok(None);
        }
        {
            let pending = self.inner.http_pending.lock().expect("http pending lock");
            if pending.len() >= PENDING_CAP && !pending.contains_key(&event_id) {
                self.inner.seen.lock().expect("seen lock").remove(&event_id);
                return Err(SlackIngressError::Unavailable);
            }
        }
        let (tx, rx) = oneshot::channel();
        self.inner
            .http_pending
            .lock()
            .expect("http pending lock")
            .insert(event_id.clone(), tx);
        let root = event
            .route
            .thread
            .clone()
            .unwrap_or_else(|| event_id.clone());
        let chat = event.route.chat.clone();
        let addressed = event.addressed;
        let has_thread = event.route.thread.is_some();
        let rich_tx = self.inner.rich_tx.lock().expect("rich tx lock").clone();
        match rich_tx {
            Some(tx) if tx.try_send(event).is_ok() => {
                self.inner.watermarks.observe(&chat, &root, &event_id);
                if addressed {
                    self.inner
                        .touched
                        .lock()
                        .expect("touched lock")
                        .mark(&chat, &root);
                }
                if addressed && has_thread {
                    let mut meta = self.inner.settled_meta.lock().expect("meta lock");
                    if meta.len() < PENDING_CAP {
                        meta.insert(event_id, (chat, root));
                    }
                }
                Ok(Some(rx))
            }
            _ => {
                self.inner
                    .http_pending
                    .lock()
                    .expect("http pending lock")
                    .remove(&event_id);
                self.inner.seen.lock().expect("seen lock").remove(&event_id);
                Err(SlackIngressError::Unavailable)
            }
        }
    }

    /// Malformed frames dropped by the receive loop so far.
    pub fn malformed_count(&self) -> usize {
        self.inner.malformed_count.load(Ordering::SeqCst)
    }

    /// Ordered shutdown steps recorded by [`PlatformAdapter::shutdown`]
    /// (empty until shutdown). Tests assert cancel precedes close here.
    pub fn shutdown_events(&self) -> Vec<String> {
        self.inner
            .shutdown_events
            .lock()
            .expect("shutdown events lock")
            .clone()
    }

    pub fn is_closed(&self) -> bool {
        self.inner.closed.load(Ordering::SeqCst)
    }

    /// Open the Socket Mode connection and spawn the receive/ack loop.
    /// Idempotent while running. Live installations take the managed
    /// path (`auth.test` → pinned-URL dial → `hello` → settlement
    /// ACKs); standalone callers keep the legacy ack-first loop.
    pub async fn start(&self) -> Result<(), AdapterError> {
        if self.inner.closed.load(Ordering::SeqCst) {
            return Err(AdapterError::Unavailable("adapter shut down".to_owned()));
        }
        if self.inner.live.lock().expect("live lock").is_some() {
            return self.start_managed().await;
        }
        if self.inner.socket.lock().expect("socket lock").is_some() {
            return Ok(());
        }
        let url = self
            .inner
            .transport
            .open_socket_url()
            .await
            .map_err(to_adapter_error)?;
        let socket = self
            .inner
            .transport
            .dial_socket(&url)
            .await
            .map_err(to_adapter_error)?;
        self.spawn_loop(socket);
        Ok(())
    }

    /// Managed rich startup: confirm `auth.test` binds the configured
    /// team and a usable bot identity, then (Socket mode) open a fresh
    /// app-token URL, accept `wss` only on the pinned hosts, and wait
    /// up to 30 s for `hello`. Events mode starts intake without
    /// dialing. Auth rejection fails without retry; raw provider
    /// errors never surface (fixed messages only).
    async fn start_managed(&self) -> Result<(), AdapterError> {
        let _guard = self.inner.lifecycle.lock().await;
        if self.inner.closed.load(Ordering::SeqCst) {
            return Err(AdapterError::Unavailable("adapter shut down".to_owned()));
        }
        if self.inner.socket.lock().expect("socket lock").is_some() {
            return Ok(());
        }
        let live = self
            .inner
            .live
            .lock()
            .expect("live lock")
            .clone()
            .expect("managed start needs a live configuration");
        self.set_state(LiveState::Starting);
        let bot_user_id = match self.authenticate(&live).await {
            Ok(user_id) => user_id,
            Err(e) => {
                self.set_state(LiveState::Failed);
                return Err(e);
            }
        };
        *self.inner.bot_user_id.lock().expect("bot id lock") = Some(bot_user_id);
        self.restore_thread_checkpoints(&live);
        if matches!(live.mode, SlackMode::Events) {
            self.set_state(LiveState::Running);
            return Ok(());
        }
        let socket = match self.open_and_hello().await {
            Ok(socket) => socket,
            Err(fatal) => {
                self.set_state(LiveState::Failed);
                return Err(fatal);
            }
        };
        let generation = self.inner.generation.fetch_add(1, Ordering::SeqCst) + 1;
        self.spawn_managed_loop(socket, generation);
        self.set_state(LiveState::Running);
        Ok(())
    }

    /// `auth.test` over the bot token: require `team_id` equal to the
    /// configured team and a usable non-empty `user_id`. Fixed errors
    /// only — no raw provider detail, no token material.
    async fn authenticate(&self, live: &SlackLive) -> Result<String, AdapterError> {
        let body = self
            .inner
            .transport
            .api_call("auth.test", &json!({}))
            .await
            .map_err(|e| match &e {
                TransportError::Api(code) if is_fatal_auth(code) => {
                    AdapterError::Unavailable("slack auth rejected".to_owned())
                }
                _ => AdapterError::Unavailable("slack auth unavailable".to_owned()),
            })?;
        let team_id = body.get("team_id").and_then(Value::as_str).unwrap_or("");
        if team_id != live.team {
            return Err(AdapterError::Unavailable("slack team mismatch".to_owned()));
        }
        let user_id = body.get("user_id").and_then(Value::as_str).unwrap_or("");
        if user_id.is_empty() {
            return Err(AdapterError::Unavailable(
                "slack identity unavailable".to_owned(),
            ));
        }
        Ok(user_id.to_owned())
    }

    /// One fresh `apps.connections.open` → pinned-host dial → `hello`
    /// wait. `Ok` is a live socket; `Err` is a fixed adapter error
    /// (fatal auth-shaped rejections never arise here: this path opens
    /// with the app token and only reports transport outcomes).
    async fn open_and_hello(&self) -> Result<Arc<dyn SocketStream>, AdapterError> {
        let url = self
            .inner
            .transport
            .open_socket_url()
            .await
            .map_err(to_adapter_error)?;
        if validate_socket_url(&url).is_err() {
            return Err(AdapterError::Malformed {
                platform: PLATFORM.to_owned(),
                detail: "socket url rejected".to_owned(),
            });
        }
        let socket = self
            .inner
            .transport
            .dial_socket(&url)
            .await
            .map_err(to_adapter_error)?;
        if let Err(e) = wait_for_hello(&socket).await {
            let _ = socket.close().await;
            return Err(to_adapter_error(e));
        }
        Ok(socket)
    }

    fn spawn_loop(&self, socket: Arc<dyn SocketStream>) {
        let _ = self.inner.cancel.send(false);
        *self.inner.socket.lock().expect("socket lock") = Some(Arc::clone(&socket));
        *self.inner.last_activity.lock().expect("activity lock") = Instant::now();
        let inner = Arc::clone(&self.inner);
        let handle = tokio::spawn(async move {
            receive_loop(inner, socket).await;
        });
        *self.inner.loop_handle.lock().expect("loop handle lock") = Some(handle);
    }

    /// Spawn the settlement-driven reader for `socket`: cancel cleared
    /// first, old-socket close already happened in the caller, so the
    /// new reader is never concurrent with the old socket. Caller
    /// holds the lifecycle lock.
    fn spawn_managed_loop(&self, socket: Arc<dyn SocketStream>, generation: u64) {
        // A successful (re)connect opens a new generation: every thread
        // gets one fresh rehydration attempt.
        self.inner
            .rehydrate_attempts
            .lock()
            .expect("rehydrate attempts lock")
            .clear();
        let _ = self.inner.cancel.send(false);
        *self.inner.socket.lock().expect("socket lock") = Some(Arc::clone(&socket));
        *self.inner.last_activity.lock().expect("activity lock") = Instant::now();
        let owned = self.clone();
        let handle = tokio::spawn(async move {
            owned.receive_managed_loop(socket, generation).await;
        });
        *self.inner.loop_handle.lock().expect("loop handle lock") = Some(handle);
    }

    /// Claim the single redial for `generation`: only the winner
    /// reconnects, losers exit quietly. Exactly one reader per
    /// connection, and the old socket closes before the new reader.
    fn claim_reconnect(&self, generation: u64) -> bool {
        self.inner
            .generation
            .compare_exchange(
                generation,
                generation + 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .is_ok()
    }

    /// Redial after `disconnect`, EOF, stale traffic or close: cancel
    /// before closing, then a fresh `apps.connections.open` per
    /// attempt after 1, 2, 4, 8, 16, 30 s (capped). Drives the
    /// existing 15 s watchdog's stale signal to the same path.
    /// Holds the lifecycle lock; never runs under shutdown.
    async fn reconnect_inner(&self) {
        let _guard = self.inner.lifecycle.lock().await;
        if self.inner.closed.load(Ordering::SeqCst)
            || self.inner.shutting_down.load(Ordering::SeqCst)
        {
            return;
        }
        if !matches!(
            self.inner
                .live
                .lock()
                .expect("live lock")
                .as_ref()
                .map(|l| l.mode),
            Some(SlackMode::Socket)
        ) {
            return;
        }
        self.set_state(LiveState::Reconnecting);
        let _ = self.inner.cancel.send(true);
        let old = self.inner.socket.lock().expect("socket lock").take();
        if let Some(old) = old {
            let _ = old.close().await;
        }
        // Fresh `apps.connections.open` per attempt after 1, 2, 4, 8,
        // 16, 30 s, then every 30 s until shutdown.
        let mut attempt: usize = 0;
        loop {
            if self.inner.closed.load(Ordering::SeqCst)
                || self.inner.shutting_down.load(Ordering::SeqCst)
            {
                return;
            }
            match self.open_and_hello().await {
                Ok(socket) => {
                    if self.inner.closed.load(Ordering::SeqCst)
                        || self.inner.shutting_down.load(Ordering::SeqCst)
                    {
                        let _ = socket.close().await;
                        return;
                    }
                    let generation = self.inner.generation.fetch_add(1, Ordering::SeqCst) + 1;
                    self.spawn_managed_loop(socket, generation);
                    self.set_state(LiveState::Running);
                    return;
                }
                Err(e) if is_terminal_redial(&e) => {
                    self.set_state(LiveState::Failed);
                    return;
                }
                Err(_) => {
                    let delay = REDIAL_DELAYS
                        .get(attempt)
                        .copied()
                        .unwrap_or(*REDIAL_DELAYS.last().expect("redial delays"));
                    attempt = attempt.saturating_add(1);
                    tokio::time::sleep(Duration::from_secs(delay)).await;
                }
            }
        }
    }

    /// Watchdog evaluation: stale when no frame arrived within
    /// [`STALE_AFTER`]. Pure with respect to `now` so tests drive it
    /// directly instead of sleeping through the 15 s poll.
    pub fn watchdog_stale(&self, now: Instant) -> bool {
        let last = *self.inner.last_activity.lock().expect("activity lock");
        now.duration_since(last) > STALE_AFTER
    }

    /// One watchdog tick. Returns `true` when the socket was stale and a
    /// redial was performed. Cancel-before-close applies to the old loop.
    /// Live installations redial through the managed reconnect path.
    pub async fn tick_watchdog(&self, now: Instant) -> bool {
        if self.inner.closed.load(Ordering::SeqCst) || !self.watchdog_stale(now) {
            return false;
        }
        if self.inner.live.lock().expect("live lock").is_some() {
            let generation = self.inner.generation.load(Ordering::SeqCst);
            if self.claim_reconnect(generation) {
                self.reconnect_inner().await;
            }
            return self.live_state() == Some(LiveState::Running);
        }
        self.stop_loop().await;
        if self.inner.closed.load(Ordering::SeqCst) {
            return false;
        }
        match self.start().await {
            Ok(()) => true,
            Err(_) => false,
        }
    }

    /// Settlement-driven reader for one managed connection. Ignored
    /// envelopes (unknown types, policy drops, malformed frames) are
    /// ACKed immediately; accepted rich candidates register bounded
    /// pending envelope ids and are ACKed only by `settled(true)`
    /// within [`ACK_TIMEOUT`]. The reader performs no network await
    /// for settled-tracked events: intake uses `try_send`, and the ACK
    /// goes through the current connection from `settled`. `ping`
    /// frames are answered without touching the app lifecycle; every
    /// frame (ping/pong included) refreshes activity for the watchdog.
    async fn receive_managed_loop(&self, socket: Arc<dyn SocketStream>, generation: u64) {
        let live = match self.inner.live.lock().expect("live lock").clone() {
            Some(live) => live,
            None => return,
        };
        let mut cancel_rx = self.inner.cancel.subscribe();
        loop {
            if *cancel_rx.borrow() {
                break;
            }
            if self.inner.generation.load(Ordering::SeqCst) != generation {
                break;
            }
            let frame = tokio::select! {
                biased;
                _ = cancel_rx.wait_for(|flag| *flag) => break,
                frame = socket.recv_text() => frame,
            };
            let Some(frame) = frame else {
                // EOF: the server closed the socket. Only the owning
                // generation redials; fenced readers exit quietly.
                if self.claim_reconnect(generation) {
                    self.reconnect_inner().await;
                }
                break;
            };
            *self.inner.last_activity.lock().expect("activity lock") = Instant::now();
            if is_ping_frame(&frame) {
                let _ = socket.send_text("{\"type\":\"pong\"}").await;
                continue;
            }
            if is_pong_frame(&frame) || is_hello_frame(&frame) {
                continue;
            }
            if is_disconnect_frame(&frame) {
                if self.claim_reconnect(generation) {
                    self.reconnect_inner().await;
                }
                break;
            }
            if self.inner.generation.load(Ordering::SeqCst) != generation {
                break;
            }
            let envelope_id = extract_envelope_id(&frame);
            match event_callback_payload(&frame) {
                Ok(Some(payload)) => {
                    let kind = payload.get("type").and_then(Value::as_str).unwrap_or("");
                    let normalized = match kind {
                        "event_callback" => {
                            let bot_id =
                                self.inner.bot_user_id.lock().expect("bot id lock").clone();
                            let touched =
                                self.inner.touched.lock().expect("touched lock").snapshot();
                            normalize_rich_message(&payload, &live, bot_id.as_deref(), &touched)
                        }
                        // S4: slash and button envelopes settle like
                        // messages (same deadline, same pending map).
                        "slash_commands" => normalize_slash_event(&payload, &live),
                        "block_actions" => normalize_block_actions(&payload, &live),
                        _ => Ok(None),
                    };
                    match normalized {
                        Ok(Some(event)) => {
                            self.admit_managed_envelope(
                                &socket,
                                generation,
                                envelope_id.as_deref(),
                                event,
                            )
                            .await;
                        }
                        Ok(None) => {
                            if let Some(id) = envelope_id {
                                let _ = socket.send_text(&ack_payload(&id)).await;
                            }
                        }
                        Err(_) => {
                            self.inner.malformed_count.fetch_add(1, Ordering::SeqCst);
                            if let Some(id) = envelope_id {
                                let _ = socket.send_text(&ack_payload(&id)).await;
                            }
                        }
                    }
                }
                Ok(None) => {
                    // Unknown envelope types still carry ids Slack
                    // expects back; without one there is nothing to do.
                    if let Some(id) = envelope_id {
                        let _ = socket.send_text(&ack_payload(&id)).await;
                    }
                }
                Err(_) => {
                    self.inner.malformed_count.fetch_add(1, Ordering::SeqCst);
                    if let Some(id) = envelope_id {
                        let _ = socket.send_text(&ack_payload(&id)).await;
                    }
                }
            }
        }
    }

    /// Admit one accepted rich candidate: duplicates share the one
    /// durable event (their envelope joins the pending entry, or is
    /// ACKed at once when the original already settled); new events
    /// enqueue through the bounded rich queue and register pending
    /// envelopes. A full pending map or a full queue leaves the
    /// envelope unacknowledged for Slack retry — no side effects
    /// (watermarks, touched roots, dedup beyond the pending entry)
    /// happen on a dropped event.
    async fn admit_managed_envelope(
        &self,
        socket: &Arc<dyn SocketStream>,
        generation: u64,
        envelope_id: Option<&str>,
        event: Event,
    ) {
        if self.inner.generation.load(Ordering::SeqCst) != generation {
            return;
        }
        let event_id = event.event_id.clone();
        let duplicate = self.inner.seen.lock().expect("seen lock").insert(&event_id);
        if duplicate {
            if let Some(envelope) = envelope_id {
                // Settle the bookkeeping first (sync lock), then ACK
                // (network await) with no guard held: guards are not
                // `Send`, and the spawned reader must stay `Send`.
                let retry: Option<String> = {
                    let mut pending = self.inner.pending.lock().expect("pending lock");
                    match pending.get_mut(&event_id) {
                        Some(entry) => {
                            if entry.envelopes.len() < MAX_ENVELOPES_PER_EVENT
                                && !entry.envelopes.iter().any(|e| e == envelope)
                            {
                                entry.envelopes.push(envelope.to_owned());
                            }
                            None
                        }
                        None => Some(envelope.to_owned()),
                    }
                };
                // The original already settled: durable acceptance is
                // recorded, so ACK the retry at once on this socket.
                if let Some(envelope) = retry {
                    let _ = socket.send_text(&ack_payload(&envelope)).await;
                }
            }
            return;
        }
        {
            let pending = self.inner.pending.lock().expect("pending lock");
            if pending.len() >= PENDING_CAP && !pending.contains_key(&event_id) {
                self.inner.seen.lock().expect("seen lock").remove(&event_id);
                return;
            }
        }
        if let Some(envelope) = envelope_id {
            self.inner.pending.lock().expect("pending lock").insert(
                event_id.clone(),
                PendingEntry {
                    envelopes: vec![envelope.to_owned()],
                    first_seen: Instant::now(),
                },
            );
        }
        let root = event
            .route
            .thread
            .clone()
            .unwrap_or_else(|| event.event_id.clone());
        let chat = event.route.chat.clone();
        let addressed = event.addressed;
        let has_thread = event.route.thread.is_some();
        let mut event = event;
        // S6: on the first live inbound reply per thread root per
        // connection generation, fold missed context into this same
        // admitted event — quoted background, never a separate event
        // and never new commands. The fetch runs after admission, so
        // the port only ever looks up already-admitted work, and the
        // pending/ACK bookkeeping above is untouched: a failed fetch
        // preserves Slack's delivery retry instead of consuming it.
        // S4 interaction events (`slash:`/`ask:`/`button:` ids) never
        // carry a message ts: they skip rehydration and checkpoint
        // bookkeeping below, which key on provider message ids.
        let is_message = event.event_id.parse::<f64>().is_ok_and(|ts| ts.is_finite());
        let is_reply = event
            .route
            .thread
            .as_deref()
            .is_some_and(|thread| thread != event.event_id);
        if is_message && is_reply && self.claim_rehydrate(&chat, &root) {
            let watermark_before = self.inner.watermarks.watermark(&chat, &root);
            let outcome = rehydrate::hydrate_thread_text(
                &*self.inner.transport,
                &self.inner.root_cache,
                &chat,
                &root,
                watermark_before.as_deref(),
                &event_id,
                &event.msg.text,
            )
            .await;
            if outcome.hydrated {
                event.msg.text = outcome.text;
            }
            if let Some(diagnostic) = outcome.diagnostic {
                self.push_diagnostic(diagnostic.to_owned());
            }
        }
        let rich_tx = self.inner.rich_tx.lock().expect("rich tx lock").clone();
        match rich_tx {
            Some(tx) if tx.try_send(event).is_ok() => {
                self.inner.watermarks.observe(&chat, &root, &event_id);
                if addressed {
                    self.inner
                        .touched
                        .lock()
                        .expect("touched lock")
                        .mark(&chat, &root);
                }
                if is_message && addressed && has_thread {
                    // Remember where this event settles so `settled`
                    // can persist the checkpoint past it — and only
                    // past durably settled addressed thread events.
                    let mut meta = self.inner.settled_meta.lock().expect("meta lock");
                    if meta.len() < PENDING_CAP {
                        meta.insert(event_id, (chat, root));
                    }
                }
            }
            _ => {
                // Full or closed queue: withdraw tracking so Slack's
                // retry re-admits a fresh pending entry.
                self.inner
                    .pending
                    .lock()
                    .expect("pending lock")
                    .remove(&event_id);
                self.inner.seen.lock().expect("seen lock").remove(&event_id);
            }
        }
    }

    /// Cancel the receive loop and await it (bounded by
    /// [`SHUTDOWN_WATCHDOG`]), then close the socket. Shared by
    /// `shutdown` and watchdog restart. Records each step.
    async fn stop_loop(&self) {
        let _ = self.inner.cancel.send(true);
        let handle = self
            .inner
            .loop_handle
            .lock()
            .expect("loop handle lock")
            .take();
        if let Some(mut handle) = handle
            && tokio::time::timeout(SHUTDOWN_WATCHDOG, &mut handle)
                .await
                .is_err()
        {
            // Watchdog fired: abort the stuck loop, then still close.
            handle.abort();
            let _ = handle.await;
        }
        self.record_event("ack-loop-cancelled");
        let socket = self.socket_take();
        if let Some(socket) = socket {
            let _ = socket.close().await;
        }
        self.record_event("socket-closed");
    }

    fn socket_take(&self) -> Option<Arc<dyn SocketStream>> {
        self.inner.socket.lock().expect("socket lock").take()
    }

    fn record_event(&self, event: &str) {
        self.inner
            .shutdown_events
            .lock()
            .expect("shutdown events lock")
            .push(event.to_owned());
    }

    /// Send a pre-built Block Kit payload with text fallback. On a
    /// block-payload rejection the send retries once without blocks
    /// (Python `_call_with_block_fallback`), so layout never loses the
    /// message. Returns the provider `ts` of the (last) post.
    pub async fn send_blocks(
        &self,
        chat_id: &str,
        text_fallback: &str,
        blocks: &[Value],
        reply_to: Option<&str>,
    ) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        if text_fallback.trim().is_empty() && blocks.is_empty() {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: "empty message text".to_owned(),
            });
        }
        let payload = post_message_payload(chat_id, text_fallback, reply_to, Some(blocks));
        match self.inner.transport.post_message(&payload).await {
            Ok(ts) => Ok(ts),
            Err(e) if e.is_block_payload_rejection() => {
                let plain = post_message_payload(chat_id, text_fallback, reply_to, None);
                self.inner
                    .transport
                    .post_message(&plain)
                    .await
                    .map_err(to_adapter_error)
            }
            Err(e) => Err(to_adapter_error(e)),
        }
    }

    /// Fetch media bytes after the SSRF guard. Rejected URLs never reach
    /// the transport. Slack-CDN-only variant for token-bearing downloads.
    pub async fn fetch_media(&self, raw_url: &str) -> Result<Vec<u8>, AdapterError> {
        let url = ssrf::assert_safe_media_url(raw_url).map_err(|e| AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message: format!("unsafe media url: {e}"),
        })?;
        self.inner
            .transport
            .fetch_bytes(&url)
            .await
            .map_err(to_adapter_error)
    }

    /// Fetch a Slack CDN file (generic SSRF guard + CDN allowlist).
    pub async fn fetch_slack_file(&self, raw_url: &str) -> Result<Vec<u8>, AdapterError> {
        let url =
            ssrf::assert_safe_slack_file_url(raw_url).map_err(|e| AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: format!("unsafe slack file url: {e}"),
            })?;
        self.inner
            .transport
            .fetch_bytes(&url)
            .await
            .map_err(to_adapter_error)
    }

    /// Slack external-upload flow (`files.getUploadURLExternal` →
    /// PUT bytes → `files.completeUploadExternal`), mirroring
    /// upstream `files_upload_v2`. Returns the uploaded file id.
    async fn upload_media_inner(&self, msg: &MediaMessage) -> Result<ReceiptId, AdapterError> {
        let (bytes, file_name) = match &msg.source {
            MediaSource::Url(url) => {
                let bytes = self.fetch_media(url).await?;
                let file_name = msg.file_name.clone().unwrap_or_else(|| {
                    let tail = url
                        .split(['?', '#'])
                        .next()
                        .unwrap_or(url)
                        .rsplit('/')
                        .next()
                        .unwrap_or("");
                    if tail.is_empty() {
                        "file.bin".to_owned()
                    } else {
                        tail.to_owned()
                    }
                });
                (bytes, file_name)
            }
            MediaSource::FilePath(path) => {
                let file_name = msg.file_name.clone().unwrap_or_else(|| {
                    let tail = path.rsplit(['/', '\\']).next().unwrap_or(path);
                    if tail.is_empty() {
                        "file.bin".to_owned()
                    } else {
                        tail.to_owned()
                    }
                });
                let bytes = tokio::fs::read(path)
                    .await
                    .map_err(|e| AdapterError::Platform {
                        platform: PLATFORM.to_owned(),
                        message: format!("cannot read media file {}: {}", file_name, e.kind()),
                    })?;
                (bytes, file_name)
            }
            MediaSource::Bytes(bytes) => (
                bytes.clone(),
                msg.file_name
                    .clone()
                    .unwrap_or_else(|| "file.bin".to_owned()),
            ),
        };
        let length = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        let opened = self
            .inner
            .transport
            .api_call(
                "files.getUploadURLExternal",
                &json!({ "filename": file_name, "length": length }),
            )
            .await
            .map_err(to_adapter_error)?;
        let str_field = |body: &Value, key: &str| {
            body.get(key)
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
        };
        let upload_url =
            str_field(&opened, "upload_url").ok_or_else(|| AdapterError::Malformed {
                platform: PLATFORM.to_owned(),
                detail: "files.getUploadURLExternal response lacks upload_url".to_owned(),
            })?;
        let file_id = str_field(&opened, "file_id").ok_or_else(|| AdapterError::Malformed {
            platform: PLATFORM.to_owned(),
            detail: "files.getUploadURLExternal response lacks file_id".to_owned(),
        })?;
        self.inner
            .transport
            .put_bytes(&upload_url, &bytes)
            .await
            .map_err(to_adapter_error)?;
        let mut payload = json!({
            "files": [{ "id": file_id, "title": file_name }],
            "channel_id": msg.chat_id,
            "initial_comment": msg.caption.clone().unwrap_or_default(),
        });
        if let Some(reply_to) = &msg.reply_to {
            payload["thread_ts"] = json!(reply_to);
        }
        let done = self
            .inner
            .transport
            .api_call("files.completeUploadExternal", &payload)
            .await
            .map_err(to_adapter_error)?;
        done.pointer("/files/0/id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .ok_or_else(|| AdapterError::Malformed {
                platform: PLATFORM.to_owned(),
                detail: "files.completeUploadExternal response lacks files[0].id".to_owned(),
            })
    }

    /// Remember one choice prompt's text for a later button verdict.
    /// Bounded like the pending map; an arbitrary entry is evicted
    /// past the cap so prompts never grow without bound.
    fn record_prompt_text(&self, channel: &str, prompt_ts: &str, text: &str) {
        let mut prompts = self.inner.prompt_texts.lock().expect("prompts lock");
        if prompts.len() >= PENDING_CAP
            && !prompts.contains_key(&(channel.to_owned(), prompt_ts.to_owned()))
        {
            if let Some(victim) = prompts.keys().next().cloned() {
                prompts.remove(&victim);
            }
        }
        prompts.insert((channel.to_owned(), prompt_ts.to_owned()), text.to_owned());
    }

    /// Settle one button verdict off the intake path: an authorized
    /// press retires the prompt's controls via `chat.update` with
    /// empty blocks; an unauthorized click gets at most a private
    /// refusal, never a prompt mutation. Retired prompts stay retired
    /// (later verdicts for them are no-ops). Best effort throughout:
    /// a failed retirement leaves the prompt for the next verdict.
    async fn settle_button_verdict(
        &self,
        channel: &str,
        prompt_ts: &str,
        user: &str,
        thread: Option<&str>,
        authorized: bool,
    ) {
        let key = (channel.to_owned(), prompt_ts.to_owned());
        if self
            .inner
            .retired_prompts
            .lock()
            .expect("retired lock")
            .contains(&key)
        {
            return;
        }
        if authorized {
            let text = self
                .inner
                .prompt_texts
                .lock()
                .expect("prompts lock")
                .get(&key)
                .cloned()
                .unwrap_or_default();
            let payload = json!({
                "channel": channel,
                "ts": prompt_ts,
                "text": text,
                "blocks": [],
            });
            if self
                .inner
                .transport
                .api_call("chat.update", &payload)
                .await
                .is_ok()
            {
                self.inner
                    .prompt_texts
                    .lock()
                    .expect("prompts lock")
                    .remove(&key);
                self.inner
                    .retired_prompts
                    .lock()
                    .expect("retired lock")
                    .insert(key);
            }
            return;
        }
        let mut payload = json!({
            "channel": channel,
            "user": user,
            "text": BUTTON_REFUSAL,
        });
        if let Some(thread) = thread.filter(|t| !t.is_empty()) {
            payload["thread_ts"] = json!(thread);
        }
        let _ = self
            .inner
            .transport
            .api_call("chat.postEphemeral", &payload)
            .await;
    }

    fn ensure_open(&self) -> Result<(), AdapterError> {
        if self.inner.closed.load(Ordering::SeqCst)
            || self.inner.shutting_down.load(Ordering::SeqCst)
        {
            return Err(AdapterError::Unavailable("adapter shut down".to_owned()));
        }
        Ok(())
    }
}

/// One team field that may be a bare id or an `{id}` object.
fn team_str<'a>(value: &'a Value, field: &str) -> Option<&'a str> {
    match value.get(field) {
        Some(Value::String(id)) if !id.is_empty() => Some(id.as_str()),
        Some(Value::Object(map)) => map
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty()),
        _ => None,
    }
}

/// Workspace binding for one Events API payload, before
/// normalization. Candidate order follows Bolt's shared-channel rule
/// (`authorizations[0].team_id`, then the envelope `team_id`, then the
/// inner event team): `Some(true)` when any presented id names this
/// installation, `Some(false)` when ids are present but foreign, and
/// `None` when no team id is presented (the normalizer then decides;
/// a missing team is a policy drop, never a foreign-team rejection).
fn bound_workspace(payload: &Value, live_team: &str) -> Option<bool> {
    let mut candidates: Vec<&str> = Vec::new();
    if let Some(auths) = payload.get("authorizations").and_then(Value::as_array)
        && let Some(team) = auths.first().and_then(|auth| team_str(auth, "team_id"))
    {
        candidates.push(team);
    }
    if let Some(team) = team_str(payload, "team_id").or_else(|| team_str(payload, "team")) {
        candidates.push(team);
    }
    if let Some(event) = payload.get("event") {
        if let Some(team) = team_str(event, "team_id").or_else(|| team_str(event, "team")) {
            candidates.push(team);
        }
    }
    if candidates.is_empty() {
        return None;
    }
    Some(candidates.iter().any(|team| *team == live_team))
}

fn to_adapter_error(error: TransportError) -> AdapterError {
    match error {
        TransportError::Closed => AdapterError::Unavailable("socket closed".to_owned()),
        TransportError::Io(message) => AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message,
        },
        TransportError::Api(message) => AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message,
        },
        TransportError::Malformed(message) => AdapterError::Malformed {
            platform: PLATFORM.to_owned(),
            detail: message,
        },
    }
}

/// `auth.test` codes that fail without retry: the credential itself is
/// rejected (Slack names `invalid_auth`; revoked tokens surface with a
/// `revok` fragment). Anything else is a transient transport outcome.
fn is_fatal_auth(code: &str) -> bool {
    code == "invalid_auth" || code == "account_inactive" || code.contains("revok")
}

/// Redial errors that end the lifecycle instead of backing off: the
/// server URL itself was rejected (fixed configuration/protocol
/// error, not a transient transport outcome).
fn is_terminal_redial(error: &AdapterError) -> bool {
    matches!(
        error,
        AdapterError::Malformed { detail, .. } if detail == "socket url rejected"
    )
}

/// Wait up to [`HELLO_WAIT`] for the Socket Mode `hello` frame after
/// dialing. `disconnect` while waiting is a closure; anything else is
/// ignored until `hello` or the deadline. Timeouts and closures stay
/// distinct so the lifecycle can back off instead of failing.
async fn wait_for_hello(socket: &Arc<dyn SocketStream>) -> Result<(), TransportError> {
    let deadline = Instant::now() + HELLO_WAIT;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(TransportError::Io("socket hello timeout".to_owned()));
        }
        match tokio::time::timeout(remaining, socket.recv_text()).await {
            Err(_) => return Err(TransportError::Io("socket hello timeout".to_owned())),
            Ok(None) => return Err(TransportError::Closed),
            Ok(Some(frame)) => {
                if is_hello_frame(&frame) {
                    return Ok(());
                }
                if is_disconnect_frame(&frame) {
                    return Err(TransportError::Closed);
                }
                continue;
            }
        }
    }
}

/// Receive loop: ack every envelope first, then normalize and forward.
/// Cancellation (shutdown/watchdog) wins over a pending receive via the
/// biased select, which is what makes cancel-before-close prompt.
async fn receive_loop(inner: Arc<Inner>, socket: Arc<dyn SocketStream>) {
    let Some(inbound_tx) = inner.inbound_tx.lock().expect("inbound tx lock").clone() else {
        return;
    };
    let mut cancel_rx = inner.cancel.subscribe();
    loop {
        // Check the persistent flag directly, not only via wait_for: a
        // cancel sent before this task first polls (startup race) must
        // not be missed.
        if *cancel_rx.borrow() {
            break;
        }
        let frame = tokio::select! {
            biased;
            _ = cancel_rx.wait_for(|flag| *flag) => break,
            frame = socket.recv_text() => frame,
        };
        let Some(frame) = frame else { break };
        *inner.last_activity.lock().expect("activity lock") = Instant::now();
        if let Some(envelope_id) = extract_envelope_id(&frame) {
            // Ack before any slow processing; Slack auto-disables apps
            // that leave too many envelopes unacked.
            let _ = socket.send_text(&ack_payload(&envelope_id)).await;
        }
        let live = inner.live.lock().expect("live lock").clone();
        if let Some(live) = live {
            match event_callback_payload(&frame) {
                Ok(Some(payload)) => {
                    let bot_id = inner.bot_user_id.lock().expect("bot id lock").clone();
                    let touched = inner.touched.lock().expect("touched lock").snapshot();
                    match normalize_rich_message(&payload, &live, bot_id.as_deref(), &touched) {
                        Ok(Some(event)) => {
                            let root = event
                                .route
                                .thread
                                .clone()
                                .unwrap_or_else(|| event.event_id.clone());
                            inner
                                .watermarks
                                .observe(&event.route.chat, &root, &event.event_id);
                            if event.addressed {
                                inner
                                    .touched
                                    .lock()
                                    .expect("touched lock")
                                    .mark(&event.route.chat, &root);
                            }
                            let Some(rich_tx) = inner.rich_tx.lock().expect("rich tx lock").clone()
                            else {
                                break;
                            };
                            if *cancel_rx.borrow() {
                                break;
                            }
                            tokio::select! {
                                biased;
                                _ = cancel_rx.wait_for(|flag| *flag) => break,
                                sent = rich_tx.send(event) => {
                                    if sent.is_err() {
                                        break; // receiver gone (shutdown dropped it)
                                    }
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(_) => {
                            inner.malformed_count.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                }
                Ok(None) => {}
                Err(_) => {
                    inner.malformed_count.fetch_add(1, Ordering::SeqCst);
                }
            }
            continue;
        }
        match normalize_envelope(&frame) {
            Ok(Some(msg)) => {
                if let (Some(ts), Some(thread)) = (msg.message_id.as_deref(), thread_ts_of(&frame))
                {
                    inner.watermarks.observe(&msg.chat_id, &thread, ts);
                }
                if *cancel_rx.borrow() {
                    break;
                }
                tokio::select! {
                    biased;
                    _ = cancel_rx.wait_for(|flag| *flag) => break,
                    sent = inbound_tx.send(msg) => {
                        if sent.is_err() {
                            break; // receiver gone (shutdown dropped it)
                        }
                    }
                }
            }
            Ok(None) => {}
            Err(_) => {
                inner.malformed_count.fetch_add(1, Ordering::SeqCst);
            }
        }
    }
}

#[async_trait]
impl PlatformAdapter for SlackAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    /// Deliver text via `chat.postMessage`-shaped payloads, chunked at
    /// [`MAX_MESSAGE_LENGTH`]; every chunk threads under `reply_to` when
    /// set. Returns the final chunk's `ts` as the receipt id.
    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        if msg.text.trim().is_empty() {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: "empty message text".to_owned(),
            });
        }
        let chunks = chunk_text(&msg.text, MAX_MESSAGE_LENGTH);
        let mut last_ts: Option<String> = None;
        for chunk in &chunks {
            let payload = post_message_payload(&msg.chat_id, chunk, msg.reply_to.as_deref(), None);
            let ts = self
                .inner
                .transport
                .post_message(&payload)
                .await
                .map_err(to_adapter_error)?;
            last_ts = Some(ts);
        }
        last_ts.ok_or_else(|| AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message: "empty message text".to_owned(),
        })
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        let mut guard = self.inner.inbound_rx.lock().await;
        let rx = guard.as_mut()?;
        rx.recv().await
    }

    /// Rich intake: with a live configuration, poll the bounded rich
    /// queue (one consumer; `mpsc::recv` is cancel-safe, so a dropped
    /// poll loses nothing). Without one, keep the single legacy
    /// consumer mapping `next_inbound` through `Event::legacy`.
    async fn next_event(&self) -> Option<Event> {
        if self.inner.live.lock().expect("live lock").is_some() {
            let mut guard = self.inner.rich_rx.lock().await;
            let rx = guard.as_mut()?;
            return rx.recv().await;
        }
        while let Some(msg) = self.next_inbound().await {
            if msg.timestamp.is_finite() {
                return Some(Event::legacy(msg));
            }
        }
        None
    }

    fn limits(&self) -> Limits {
        Limits {
            text: MAX_MESSAGE_LENGTH,
            caption: MAX_MESSAGE_LENGTH,
            utf16: false,
            max_parts: None,
        }
    }

    /// Durable settlement for one managed rich event. `accepted`
    /// within [`ACK_TIMEOUT`] ACKs every pending envelope of the
    /// event on the *current* connection; a full queue, timeout, or
    /// negative settlement leaves the envelopes unacknowledged for
    /// Slack retry. Unknown ids (legacy events, stale or repeated
    /// settlements) change nothing. Standalone adapters already
    /// acked at intake, so this is a no-op for them.
    async fn settled(&self, event_id: &str, accepted: bool) {
        if self.inner.live.lock().expect("live lock").is_none() {
            return;
        }
        // S6: checkpoint writes gate on durable settlement of an
        // addressed thread event only. Take the admission-time note
        // first so every settlement path consumes it exactly once.
        let settled_thread = self
            .inner
            .settled_meta
            .lock()
            .expect("meta lock")
            .remove(event_id);
        let entry = self
            .inner
            .pending
            .lock()
            .expect("pending lock")
            .remove(event_id);
        // S3: resolve any Events API waiter bound to the same identity.
        if let Some(tx) = self
            .inner
            .http_pending
            .lock()
            .expect("http pending lock")
            .remove(event_id)
        {
            let _ = tx.send(accepted);
        }
        let live = self.inner.live.lock().expect("live lock").clone();
        if accepted
            && settled_thread.is_some()
            && let Some(live) = live
        {
            self.save_thread_checkpoint(&live);
        }
        let Some(entry) = entry else { return };
        if !accepted || entry.first_seen.elapsed() > ACK_TIMEOUT || entry.envelopes.is_empty() {
            return;
        }
        let socket = self.inner.socket.lock().expect("socket lock").clone();
        let Some(socket) = socket else { return };
        let remaining = ACK_TIMEOUT
            .checked_sub(entry.first_seen.elapsed())
            .unwrap_or(Duration::ZERO);
        for envelope in &entry.envelopes {
            let payload = ack_payload(envelope);
            let _ = tokio::time::timeout(remaining, socket.send_text(&payload)).await;
        }
    }

    fn live_state(&self) -> Option<LiveState> {
        self.live_state()
    }

    /// Whether a reply to `event` must stay off the public send path.
    /// S4 slash commands (`slash:` event ids) answer privately; free-form
    /// questions (`ask:`) and button presses answer on the prompt's
    /// own route.
    fn private_reply(&self, event: &Event) -> bool {
        event.event_id.starts_with("slash:")
    }

    /// Deliver one reply chunk for `event` on that event's own route.
    /// Private slash replies never touch the public send path or a
    /// capability URL: one `chat.postEphemeral` post per chunk, scoped
    /// to the channel, the invoking actor and the thread. Streaming is
    /// suppressed — the ephemeral post is the whole reply.
    async fn send_for(
        &self,
        event: &Event,
        msg: &OutboundMessage,
    ) -> Result<ReceiptId, AdapterError> {
        if !self.private_reply(event) {
            return self.send_to(&event.route, msg).await;
        }
        self.ensure_open()?;
        if event.route.chat != msg.chat_id {
            return Err(AdapterError::unsupported(PLATFORM, "send_for"));
        }
        let chunks = chunk_text(&msg.text, MAX_MESSAGE_LENGTH);
        if chunks.iter().all(|chunk| chunk.trim().is_empty()) {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: "empty message text".to_owned(),
            });
        }
        let mut last_ts: Option<String> = None;
        for chunk in &chunks {
            let mut payload = json!({
                "channel": event.route.chat,
                "user": event.msg.user_id,
                "text": chunk,
            });
            if let Some(thread) = event.route.thread.as_deref().filter(|t| !t.is_empty()) {
                payload["thread_ts"] = json!(thread);
            }
            let body = self
                .inner
                .transport
                .api_call("chat.postEphemeral", &payload)
                .await
                .map_err(to_adapter_error)?;
            last_ts = body
                .get("message_ts")
                .or_else(|| body.get("ts"))
                .and_then(Value::as_str)
                .filter(|ts| !ts.is_empty())
                .map(ToOwned::to_owned)
                .or(last_ts);
        }
        last_ts.ok_or_else(|| AdapterError::Malformed {
            platform: PLATFORM.to_owned(),
            detail: "chat.postEphemeral response lacks message_ts".to_owned(),
        })
    }

    /// Learn what the core decided about a button press. For a command
    /// there is nothing to record; for a press the verdict says whether
    /// exactly this press resolved its prompt. Settlement (socket ACK /
    /// HTTP 200) is independent of this. Returns at once with no network
    /// I/O; the retirement or refusal runs in a background task once
    /// both the verdict and the prompt bookkeeping are in place.
    fn report_verdict(&self, event: &Event, authorized: bool) {
        if !event.event_id.starts_with("button:") {
            return;
        }
        let Some(prompt_ts) = event.msg.message_id.clone() else {
            return;
        };
        let owned = self.clone();
        let channel = event.route.chat.clone();
        let user = event.msg.user_id.clone();
        let thread = event.route.thread.clone();
        tokio::spawn(async move {
            owned
                .settle_button_verdict(&channel, &prompt_ts, &user, thread.as_deref(), authorized)
                .await;
        });
    }

    /// Send `text` to `route` with one control per choice; returns the
    /// prompt message id a button press arrives with. Buttons carry
    /// action id `hermes_choice` and the opaque gateway token as their
    /// value, sanitized and posted through [`Self::send_blocks`].
    /// [`AdapterError::Unsupported`] promises that nothing was sent.
    async fn send_choices(
        &self,
        route: &Route,
        text: &str,
        choices: &[Choice],
    ) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        if text.trim().is_empty() {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: "empty message text".to_owned(),
            });
        }
        if choices.is_empty() {
            return Err(AdapterError::Malformed {
                platform: PLATFORM.to_owned(),
                detail: "no choices to send".to_owned(),
            });
        }
        let mut blocks = vec![section_block(text)];
        let mut elements = Vec::with_capacity(choices.len());
        for choice in choices {
            elements.push(button_block(
                &choice.label,
                CHOICE_ACTION_ID,
                &choice.action,
                None,
            ));
        }
        for window in elements.chunks(MAX_ACTIONS_ELEMENTS) {
            blocks.push(actions_block(window.to_vec()));
        }
        let blocks = sanitize_blocks(&blocks);
        let receipt = self
            .send_blocks(
                &route.chat,
                text,
                &blocks,
                route.thread.as_deref().filter(|t| !t.is_empty()),
            )
            .await?;
        self.record_prompt_text(&route.chat, &receipt, text);
        Ok(receipt)
    }

    /// Send text to `route`: a threaded route rewrites `reply_to`
    /// to the thread root before the existing chunked send, never
    /// falling back to the parent chat or the caller's anchor.
    async fn send_to(
        &self,
        route: &Route,
        msg: &OutboundMessage,
    ) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        if route.chat != msg.chat_id {
            return Err(AdapterError::unsupported(PLATFORM, "send_to"));
        }
        let thread = route.thread.as_deref().filter(|t| !t.is_empty());
        let mut effective = msg.clone();
        if let Some(thread) = thread {
            effective.reply_to = Some(thread.to_owned());
        }
        let receipt = self.send(&effective).await?;
        if let Some(thread) = thread {
            self.mark_touched(&route.chat, thread);
        }
        Ok(receipt)
    }

    /// Send media or voice to `route`, rewriting `reply_to` to the
    /// thread root for threaded routes like [`Self::send_to`].
    async fn media_to(
        &self,
        route: &Route,
        msg: &MediaMessage,
        voice: bool,
    ) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        if route.chat != msg.chat_id {
            return Err(AdapterError::unsupported(PLATFORM, "media_to"));
        }
        let thread = route.thread.as_deref().filter(|t| !t.is_empty());
        let mut effective = msg.clone();
        if let Some(thread) = thread {
            effective.reply_to = Some(thread.to_owned());
        }
        let receipt = if voice {
            self.send_voice(&effective).await?
        } else {
            self.send_media(&effective).await?
        };
        if let Some(thread) = thread {
            self.mark_touched(&route.chat, thread);
        }
        Ok(receipt)
    }

    fn capabilities(&self) -> AdapterCapabilities {
        AdapterCapabilities {
            text_send: true,
            media_send: true,
            voice_send: true,
            edit_message: true,
            delete_message: true,
            // Slack typing is `assistant.threads.setStatus`, which
            // needs a thread_ts the chat_id-only trait verb lacks.
            typing: false,
            reactions: true,
            chat_info: true,
        }
    }

    async fn send_media(&self, msg: &MediaMessage) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        self.upload_media_inner(msg).await
    }

    async fn send_voice(&self, msg: &MediaMessage) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        self.upload_media_inner(msg).await
    }

    /// Download one inbound file referenced by [`RemoteFile::id`]
    /// (`["team", "file_id"]`). The fresh `url_private[_download]` comes
    /// only from `files.info` on the same workspace bot; a mismatched
    /// team or file id is refused, the stream is capped at the smaller
    /// of the caller max and 20 MiB, and documents require a known size.
    /// Authorized bytes flow only through
    /// [`SlackTransport::fetch_private_file`], never the generic fetch.
    /// Every failure — missing scopes, login HTML, oversized bodies,
    /// transport errors — surfaces the fixed [`FILE_UNAVAILABLE`]
    /// notice, never a URL.
    async fn download(&self, file: &RemoteFile, max: usize) -> Result<Download, AdapterError> {
        let (team, file_id) = parse_file_ref(&file.id).ok_or_else(unavailable)?;
        if let Some(live) = self.inner.live.lock().expect("live lock").clone()
            && live.team != team
        {
            return Err(unavailable());
        }
        let limit = max.min(MAX_PRIVATE_FILE_BYTES);
        if limit == 0 {
            return Err(unavailable());
        }
        let body = self
            .inner
            .transport
            .api_call("files.info", &json!({ "file": file_id }))
            .await
            .map_err(|_| unavailable())?;
        let entry = body.get("file").ok_or_else(unavailable)?;
        let returned_id = entry.get("id").and_then(Value::as_str).unwrap_or("");
        if returned_id != file_id {
            return Err(unavailable());
        }
        let size = entry.get("size").and_then(Value::as_u64).or(file.size);
        if size.is_some_and(|known| known > limit as u64) {
            return Err(unavailable());
        }
        if file.kind == FileKind::Document && size.unwrap_or(0) == 0 {
            return Err(unavailable());
        }
        let raw_url = entry
            .get("url_private_download")
            .and_then(Value::as_str)
            .filter(|url| !url.is_empty())
            .or_else(|| {
                entry
                    .get("url_private")
                    .and_then(Value::as_str)
                    .filter(|url| !url.is_empty())
            })
            .ok_or_else(unavailable)?;
        let url = url::Url::parse(raw_url).map_err(|_| unavailable())?;
        let bytes = self
            .inner
            .transport
            .fetch_private_file(&url, limit)
            .await
            .map_err(|_| unavailable())?;
        let mime = entry
            .get("mimetype")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|mime| !mime.is_empty())
            .unwrap_or("application/octet-stream")
            .to_owned();
        Ok(Download { bytes, mime })
    }

    /// Edit via `chat.update`. Over-limit text is a named error
    /// (upstream truncates to the first chunk; this adapter does
    /// not truncate silently).
    async fn edit_message(
        &self,
        chat_id: &str,
        message_id: &str,
        content: &str,
    ) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        if content.chars().count() > MAX_MESSAGE_LENGTH {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: format!(
                    "text exceeds {MAX_MESSAGE_LENGTH} characters; chunk it before editing"
                ),
            });
        }
        let payload = json!({
            "channel": chat_id,
            "ts": message_id,
            "text": content,
        });
        self.inner
            .transport
            .api_call("chat.update", &payload)
            .await
            .map_err(to_adapter_error)?;
        Ok(message_id.to_owned())
    }

    async fn delete_message(&self, chat_id: &str, message_id: &str) -> Result<(), AdapterError> {
        self.ensure_open()?;
        let payload = json!({ "channel": chat_id, "ts": message_id });
        self.inner
            .transport
            .api_call("chat.delete", &payload)
            .await
            .map_err(to_adapter_error)?;
        Ok(())
    }

    /// Slack typing (`assistant.threads.setStatus`) is per-thread;
    /// the trait verb carries only a chat id, so this is a named
    /// refusal, not a silent no-op.
    async fn send_typing(&self, _chat_id: &str) -> Result<(), AdapterError> {
        Err(AdapterError::unsupported(
            PLATFORM,
            "send_typing (needs thread_ts for assistant.threads.setStatus)",
        ))
    }

    /// `emoji` is passed as the Slack reaction `name` with
    /// surrounding colons stripped (e.g. `"thumbsup"` or
    /// `":thumbsup:"`); raw unicode emoji are not valid Slack
    /// reaction names and surface as a Slack API error.
    async fn add_reaction(
        &self,
        chat_id: &str,
        message_id: &str,
        emoji: &str,
    ) -> Result<(), AdapterError> {
        self.ensure_open()?;
        let name = emoji.trim().trim_matches(':');
        if name.is_empty() {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: "empty reaction name".to_owned(),
            });
        }
        let payload = json!({
            "channel": chat_id,
            "timestamp": message_id,
            "name": name,
        });
        self.inner
            .transport
            .api_call("reactions.add", &payload)
            .await
            .map_err(to_adapter_error)?;
        Ok(())
    }

    async fn remove_reaction(
        &self,
        chat_id: &str,
        message_id: &str,
        emoji: &str,
    ) -> Result<(), AdapterError> {
        self.ensure_open()?;
        let name = emoji.trim().trim_matches(':');
        if name.is_empty() {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: "empty reaction name".to_owned(),
            });
        }
        let payload = json!({
            "channel": chat_id,
            "timestamp": message_id,
            "name": name,
        });
        self.inner
            .transport
            .api_call("reactions.remove", &payload)
            .await
            .map_err(to_adapter_error)?;
        Ok(())
    }

    async fn get_chat_info(&self, chat_id: &str) -> Result<ChatInfo, AdapterError> {
        self.ensure_open()?;
        let payload = json!({ "channel": chat_id });
        let body = self
            .inner
            .transport
            .api_call("conversations.info", &payload)
            .await
            .map_err(to_adapter_error)?;
        let channel = body.get("channel").cloned().unwrap_or(Value::Null);
        let name = channel
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| chat_id.to_owned());
        let chat_type = if channel.get("is_im").and_then(Value::as_bool) == Some(true) {
            "dm"
        } else {
            "group"
        };
        Ok(ChatInfo {
            name,
            chat_type: chat_type.to_owned(),
            username: None,
        })
    }

    /// Cancel-before-close: signal the ack loop, await it under the
    /// 15 s watchdog, then close the socket, then drain the channels.
    /// Serialized with the managed lifecycle so a redial cannot store
    /// a new socket underneath shutdown. Idempotent.
    async fn shutdown(&self) {
        if self.inner.shutting_down.swap(true, Ordering::SeqCst) {
            return;
        }
        self.inner.closed.store(true, Ordering::SeqCst);
        let _guard = self.inner.lifecycle.lock().await;
        // Fence every reader (a late redial success closes its fresh
        // socket instead of spawning under shutdown).
        self.inner.generation.fetch_add(1, Ordering::SeqCst);
        self.stop_loop().await;
        // Loop task has exited and dropped its sender clone; dropping
        // ours closes the channels so receivers yield None. Pending
        // envelopes stay unacknowledged so Slack redelivers them.
        *self.inner.inbound_tx.lock().expect("inbound tx lock") = None;
        *self.inner.rich_tx.lock().expect("rich tx lock") = None;
        self.inner.pending.lock().expect("pending lock").clear();
        self.set_state(LiveState::Closed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::FakeTransport;
    use hermes_gateway::{Kind, Limits};
    use std::path::PathBuf;

    fn live_default() -> SlackLive {
        SlackLive {
            mode: SlackMode::Socket,
            team: "T1".to_owned(),
            checkpoint: PathBuf::from("slack-T1.json"),
            require_mention: true,
            thread_require_mention: false,
            strict_mention: false,
            ignore_other_user_mentions: false,
            thread_followup_silence: false,
            disable_dms: false,
            reply_in_thread: true,
            dm_top_level_threads_as_sessions: true,
            allowed_channels: Vec::new(),
            ignored_channels: Vec::new(),
            free_response_channels: Vec::new(),
            require_mention_channels: Vec::new(),
            commands: Vec::new(),
        }
    }

    fn rich_frame(envelope_id: &str, event: Value) -> String {
        json!({
            "envelope_id": envelope_id,
            "type": "events_api",
            "accepts_response_payload": false,
            "payload": {"type": "event_callback", "team_id": "T1", "event": event},
        })
        .to_string()
    }

    #[tokio::test]
    async fn bot_touched_thread_keeps_root_with_flat_replies() {
        let fake = Arc::new(FakeTransport::new());
        fake.queue_api_result(Ok(serde_json::json!({
            "ok": true, "team_id": "T1", "user_id": "UBOT",
        })));
        let mut live = live_default();
        live.reply_in_thread = false;
        let adapter = SlackAdapter::new(SlackConfig::for_test(), fake.clone()).with_live(live);
        fake.push_socket_frame(r#"{"type":"hello"}"#.to_owned());
        adapter.start().await.expect("start ok");

        fake.push_socket_frame(rich_frame(
            "env-root",
            json!({
                "type": "app_mention", "user": "U1", "channel": "C1",
                "text": "<@UBOT> start", "ts": "1.000001", "channel_type": "channel",
            }),
        ));
        let root = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
            .await
            .expect("root within timeout")
            .expect("root event");
        assert!(root.addressed);
        assert_eq!(root.event_id, "1.000001");
        assert_eq!(root.route.scope.as_deref(), Some("T1"));

        fake.push_socket_frame(rich_frame(
            "env-reply",
            json!({
                "type": "message", "user": "U1", "channel": "C1",
                "text": "follow up", "ts": "2.000001", "thread_ts": "1.000001",
                "channel_type": "channel",
            }),
        ));
        let reply = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
            .await
            .expect("reply within timeout")
            .expect("reply event");
        assert!(reply.addressed, "bot-touched follow-up must wake the bot");
        assert_eq!(reply.route.kind, Kind::Thread);
        assert_eq!(reply.route.thread.as_deref(), Some("1.000001"));

        // Core delivery anchors on the reply id; the adapter must
        // rewrite it to the thread root before posting.
        let receipt = adapter
            .send_to(
                &reply.route,
                &OutboundMessage {
                    chat_id: "C1".to_owned(),
                    text: "answer".to_owned(),
                    reply_to: Some("2.000001".to_owned()),
                },
            )
            .await
            .expect("send_to ok");
        assert!(!receipt.is_empty());
        let posted = fake.posted_payloads();
        assert_eq!(posted.len(), 1);
        assert_eq!(posted[0]["thread_ts"], "1.000001");
        adapter.shutdown().await;
    }

    fn scratch_checkpoint(tag: &str, body: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "hermes-slack-adapter-{}-{}-{n}.json",
            std::process::id(),
            tag
        ));
        std::fs::write(&path, body).expect("scratch checkpoint");
        path
    }

    #[tokio::test]
    async fn restart_restores_checkpoint_hydrates_once_and_persists() {
        // S6 end to end: the checkpoint restores the watermark and the
        // bot-touched wakeup, the first reply folds missed context into
        // its own event, a second reply refetches nothing, and durable
        // settlement rewrites the checkpoint.
        let checkpoint = scratch_checkpoint(
            "restart",
            r#"{"version":1,"team":"T1","marks":[["C1","1.000001","2.000001"]]}"#,
        );
        let fake = Arc::new(FakeTransport::new());
        fake.queue_api_result(Ok(serde_json::json!({
            "ok": true, "team_id": "T1", "user_id": "UBOT",
        })));
        fake.queue_api_result(Ok(serde_json::json!({
            "ok": true,
            "messages": [
                {"type": "message", "user": "U1", "text": "missed while away", "ts": "2.500001"},
            ],
        })));
        let mut live = live_default();
        live.checkpoint = checkpoint.clone();
        let adapter = SlackAdapter::new(SlackConfig::for_test(), fake.clone()).with_live(live);
        fake.push_socket_frame(r#"{"type":"hello"}"#.to_owned());
        adapter.start().await.expect("start ok");
        assert_eq!(
            adapter.watermarks().watermark("C1", "1.000001").as_deref(),
            Some("2.000001")
        );

        // Follow-up without a fresh mention still wakes the bot: the
        // restored root re-armed bot-touched wakeup.
        fake.push_socket_frame(rich_frame(
            "env-reply",
            json!({
                "type": "message", "user": "U1", "channel": "C1",
                "text": "live reply", "ts": "3.000001", "thread_ts": "1.000001",
                "channel_type": "channel",
            }),
        ));
        let first = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
            .await
            .expect("first within timeout")
            .expect("first event");
        assert!(first.addressed);
        assert!(first.msg.text.contains("missed while away"));
        assert!(!first.msg.text.contains("1.000001"));
        assert!(first.msg.text.ends_with("live reply"));
        assert!(adapter.rehydrate_diagnostics().is_empty());

        // Durable settlement persists the checkpoint past this event.
        adapter.settled("3.000001", true).await;
        let saved: Value =
            serde_json::from_str(&std::fs::read_to_string(&checkpoint).expect("checkpoint saved"))
                .expect("valid checkpoint");
        assert_eq!(saved.get("version").and_then(Value::as_u64), Some(1));
        assert_eq!(saved.get("team").and_then(Value::as_str), Some("T1"));
        assert!(
            saved
                .get("marks")
                .and_then(Value::as_array)
                .is_some_and(|marks| marks
                    .iter()
                    .any(|mark| mark == &json!(["C1", "1.000001", "3.000001"])))
        );

        // Second reply in the same generation: no second fetch, the
        // turn flows through unmodified.
        fake.push_socket_frame(rich_frame(
            "env-reply-2",
            json!({
                "type": "message", "user": "U1", "channel": "C1",
                "text": "second", "ts": "4.000001", "thread_ts": "1.000001",
                "channel_type": "channel",
            }),
        ));
        let second = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
            .await
            .expect("second within timeout")
            .expect("second event");
        assert_eq!(second.msg.text, "second");
        let replies = fake
            .api_calls()
            .into_iter()
            .filter(|(method, _)| method == "conversations.replies")
            .count();
        assert_eq!(replies, 1);
        adapter.settled("4.000001", true).await;
        adapter.shutdown().await;
        let _ = std::fs::remove_file(&checkpoint);
    }

    #[tokio::test]
    async fn missing_scope_keeps_turn_and_records_diagnostic() {
        // Without the history scope the reply flows through verbatim
        // and the fixed diagnostic is recorded.
        let checkpoint = scratch_checkpoint("scope", r#"{"version":1,"team":"T1","marks":[]}"#);
        let fake = Arc::new(FakeTransport::new());
        fake.queue_api_result(Ok(serde_json::json!({
            "ok": true, "team_id": "T1", "user_id": "UBOT",
        })));
        fake.queue_api_result(Err(crate::transport::TransportError::Api(
            "missing_scope".to_owned(),
        )));
        let mut live = live_default();
        live.checkpoint = checkpoint.clone();
        let adapter = SlackAdapter::new(SlackConfig::for_test(), fake.clone()).with_live(live);
        fake.push_socket_frame(r#"{"type":"hello"}"#.to_owned());
        adapter.start().await.expect("start ok");

        // Cold thread: the root needs the mention, then the follow-up
        // is bot-touched and triggers the (doomed) fetch.
        fake.push_socket_frame(rich_frame(
            "env-root",
            json!({
                "type": "app_mention", "user": "U1", "channel": "C1",
                "text": "<@UBOT> cold", "ts": "9.000001", "channel_type": "channel",
            }),
        ));
        let root = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
            .await
            .expect("root within timeout")
            .expect("root event");
        assert!(root.addressed);
        fake.push_socket_frame(rich_frame(
            "env-follow",
            json!({
                "type": "message", "user": "U1", "channel": "C1",
                "text": "follow", "ts": "9.000002", "thread_ts": "9.000001",
                "channel_type": "channel",
            }),
        ));
        let follow = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
            .await
            .expect("follow within timeout")
            .expect("follow event");
        assert!(follow.addressed);
        assert_eq!(follow.msg.text, "follow");
        assert_eq!(
            adapter.rehydrate_diagnostics(),
            vec![crate::rehydrate::MISSING_SCOPE_DIAGNOSTIC.to_owned()]
        );
        adapter.shutdown().await;
        let _ = std::fs::remove_file(&checkpoint);
    }

    #[test]
    fn rich_limits_use_slack_text_cap() {
        let fake = Arc::new(FakeTransport::new());
        let adapter = SlackAdapter::new(SlackConfig::for_test(), fake).with_live(live_default());
        let limits: Limits = adapter.limits();
        assert_eq!(limits.text, 39_000);
        assert!(!limits.utf16);
    }
}
