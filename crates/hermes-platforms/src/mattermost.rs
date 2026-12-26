//! Mattermost adapter (REST v4 + WebSocket `posted` event shape).
//!
//! Wire contract mirrors the Python adapter: posts are
//! `POST {base}/api/v4/posts` with a Bearer token and a
//! mentions-disabled payload (`props.disable_mentions`); inbound
//! WebSocket events carry the post as a JSON *string* under
//! `data.post`. Base URL and token come from config /
//! `MATTERMOST_URL` and `MATTERMOST_TOKEN`.

use crate::common::{
    Inbox, bearer_header, chunk_text, json_str, json_str_nonempty, malformed, now_unix_secs,
    resolve_setting, trim_base_url,
};
use crate::transport::{HttpRequest, HttpTransport, ensure_success, lines, transport_error, ws};
use futures_util::{SinkExt, StreamExt};
use hermes_gateway::messaging::{Event, Kind, Route};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde_json::{Value, json};
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message as WsMessage;

/// Platform id for this adapter.
pub const PLATFORM: &str = "mattermost";

/// Python `MAX_POST_LENGTH` (long posts are chunked).
pub const MAX_POST_LENGTH: usize = 4000;

/// Maximum buffered events awaiting `next_event`.
const EVENT_QUEUE_CAPACITY: usize = 1000;
/// Initial reconnect backoff delay, in seconds.
const BACKOFF_INITIAL_SECS: u64 = 1;
/// Maximum reconnect backoff delay, in seconds.
const BACKOFF_MAX_SECS: u64 = 30;

/// Build a mentions-disabled post payload (Python `_with_mentions_disabled`
/// and `_post_message` shape): `channel_id`, `message`, optional `root_id` and
/// `file_ids`, and `props.disable_mentions = true`.
pub fn build_post_payload(
    channel_id: &str,
    message: &str,
    root_id: Option<&str>,
    file_ids: Option<&[String]>,
) -> Value {
    let mut payload = json!({
        "channel_id": channel_id,
        "message": message,
        "props": { "disable_mentions": true },
    });
    if let Some(root) = root_id.filter(|s| !s.trim().is_empty()) {
        payload["root_id"] = json!(root);
    }
    if let Some(files) = file_ids
        && !files.is_empty()
    {
        payload["file_ids"] = json!(files);
    }
    payload
}

/// Mattermost adapter configuration.
#[derive(Debug, Clone, Default)]
pub struct MattermostConfig {
    /// Server base URL (`MATTERMOST_URL`), no trailing slash needed.
    pub base_url: Option<String>,
    /// Bot token (`MATTERMOST_TOKEN`).
    pub token: Option<String>,
    /// When true, `reply_to` becomes the post `root_id` (thread mode).
    pub thread_mode: bool,
}

impl MattermostConfig {
    /// Resolve from explicit values and environment variables.
    pub fn from_env() -> Self {
        Self {
            base_url: Some(resolve_setting(None, "MATTERMOST_URL", "")),
            token: Some(resolve_setting(None, "MATTERMOST_TOKEN", "")),
            thread_mode: false,
        }
    }

    fn base_url(&self) -> String {
        trim_base_url(&resolve_setting(
            self.base_url.as_deref(),
            "MATTERMOST_URL",
            "",
        ))
    }

    fn token(&self) -> String {
        resolve_setting(self.token.as_deref(), "MATTERMOST_TOKEN", "")
    }

    /// Human-readable reason the adapter cannot operate, if any.
    pub fn unavailable_reason(&self) -> Option<String> {
        if self.base_url().is_empty() {
            Some("MATTERMOST_URL is not set".to_owned())
        } else if self.token().is_empty() {
            Some("MATTERMOST_TOKEN is not set".to_owned())
        } else {
            None
        }
    }
}

/// Normalise one Mattermost WebSocket event.
///
/// Returns `Ok(None)` for non-`posted` events, system posts, and posts
/// we recognise as our own when `bot_user_id` is supplied. A `posted`
/// event whose `data.post` is not valid JSON is `Err(Malformed)` —
/// never a panic (Python likewise drops unparseable posts, but the F3a
/// contract asks adapters to surface malformed provider payloads).
pub fn parse_ws_event(
    event: &Value,
    bot_user_id: Option<&str>,
) -> Result<Option<InboundMessage>, AdapterError> {
    if event.get("event").and_then(Value::as_str) != Some("posted") {
        return Ok(None);
    }
    let data = event.get("data").cloned().unwrap_or(Value::Null);
    let post_raw = data
        .get("post")
        .and_then(Value::as_str)
        .ok_or_else(|| malformed(PLATFORM, "posted event missing data.post string"))?;
    let post: Value = serde_json::from_str(post_raw)
        .map_err(|e| malformed(PLATFORM, format!("posted event post is not JSON: {e}")))?;
    let sender_id = json_str(&post, "user_id");
    if let Some(bot) = bot_user_id
        && !bot.is_empty()
        && sender_id == bot
    {
        return Ok(None);
    }
    if post
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|t| !t.is_empty())
    {
        return Ok(None); // system post
    }
    let channel_id = json_str_nonempty(&post, "channel_id")
        .ok_or_else(|| malformed(PLATFORM, "posted event missing channel_id"))?;
    let post_id = json_str_nonempty(&post, "id");
    let text = json_str(&post, "message").to_owned();
    Ok(Some(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id: channel_id,
        user_id: sender_id.to_owned(),
        text,
        message_id: post_id,
        timestamp: now_unix_secs(),
    }))
}

/// Reply threading mode for inbound Mattermost channel messages.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MattermostReplyMode {
    /// Reply directly in the channel unless the inbound post is already threaded.
    #[default]
    Off,
    /// Reply in a thread rooted at the top-level post id for non-DM posts.
    Thread,
}

/// Runtime filtering and routing options for [`MattermostAdapter`].
#[derive(Debug, Clone)]
pub struct MattermostPollOptions {
    /// Threading policy (`off` by default; `thread` roots non-DM replies at `post.id`).
    pub reply_mode: MattermostReplyMode,
    /// Require `@<bot_username>` mention in non-DM channels (default `true`).
    pub require_mention: bool,
    /// Channel allowlist; when non-empty, non-DM posts outside this set are ignored.
    pub allowed_channels: HashSet<String>,
    /// Non-DM channels where mentions are not required.
    pub free_response_channels: HashSet<String>,
    /// Configured allowed user ids (also enforced by gateway `PlatformAdmission`).
    pub allowed_users: HashSet<String>,
}

impl Default for MattermostPollOptions {
    fn default() -> Self {
        Self {
            reply_mode: MattermostReplyMode::Off,
            require_mention: true,
            allowed_channels: HashSet::new(),
            free_response_channels: HashSet::new(),
            allowed_users: HashSet::new(),
        }
    }
}

#[derive(Debug, Clone, Default)]
struct BotIdentity {
    user_id: Option<String>,
    username: Option<String>,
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

enum MeOutcome {
    Ready,
    Unauthorized(u16),
    Retry(String),
}

enum WsOutcome {
    Unauthorized,
    Eof,
    Retry(String),
}

fn api_url(base_raw: &str, suffix: &str) -> Result<String, &'static str> {
    let mut url = lines::trusted_stream_url(base_raw)?;
    let base_path = url.path().trim_end_matches('/');
    url.set_path(&format!("{base_path}{suffix}"));
    url.set_query(None);
    url.set_fragment(None);
    Ok(url.to_string())
}

fn build_ws_url(base_raw: &str) -> Result<reqwest::Url, &'static str> {
    let mut url = lines::trusted_stream_url(base_raw)?;
    let ws_scheme = match url.scheme() {
        "https" => "wss",
        "http" => "ws",
        _ => return Err("unsupported scheme for mattermost websocket"),
    };
    url.set_scheme(ws_scheme)
        .map_err(|()| "failed to convert mattermost url scheme to websocket")?;
    let base_path = url.path().trim_end_matches('/');
    url.set_path(&format!("{base_path}/api/v4/websocket"));
    url.set_query(None);
    url.set_fragment(None);
    ws::trusted_ws_url(url.as_str())
}

/// Remove only `@<bot_username>` mentions (case-insensitive, bounded by
/// non-identifier characters). Returns `None` when the bot was not mentioned.
fn strip_bot_mention(text: &str, bot_username: &str) -> Option<String> {
    let uname = bot_username.trim();
    if uname.is_empty() {
        return None;
    }
    let needle = format!("@{uname}");
    let needle_bytes = needle.as_bytes();
    let needle_len = needle_bytes.len();
    let bytes = text.as_bytes();
    let mut matched = false;
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    while cursor < bytes.len() {
        if cursor + needle_len <= bytes.len()
            && text.is_char_boundary(cursor)
            && text.is_char_boundary(cursor + needle_len)
            && bytes[cursor..cursor + needle_len].eq_ignore_ascii_case(needle_bytes)
        {
            let prev_ok = cursor == 0
                || (!bytes[cursor - 1].is_ascii_alphanumeric()
                    && bytes[cursor - 1] != b'_'
                    && bytes[cursor - 1] != b'-');
            let end = cursor + needle_len;
            let next_ok = end == bytes.len()
                || (!bytes[end].is_ascii_alphanumeric()
                    && bytes[end] != b'_'
                    && bytes[end] != b'-');
            if prev_ok && next_ok {
                matched = true;
                let mut after = end;
                if out.ends_with(' ') && bytes.get(after) == Some(&b' ') {
                    after += 1;
                }
                cursor = after;
                continue;
            }
        }
        let Some(ch) = text[cursor..].chars().next() else {
            break;
        };
        out.push(ch);
        cursor += ch.len_utf8();
    }
    matched.then(|| out.trim().to_owned())
}

fn post_timestamp(post: &Value) -> f64 {
    match post.get("create_at") {
        Some(Value::Number(n)) => n
            .as_f64()
            .filter(|ms| ms.is_finite() && *ms > 0.0)
            .map_or_else(now_unix_secs, |ms| ms / 1000.0),
        _ => now_unix_secs(),
    }
}

fn is_from_bot(post: &Value) -> bool {
    match post.get("props").and_then(|p| p.get("from_bot")) {
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => s.trim().eq_ignore_ascii_case("true"),
        _ => false,
    }
}

/// Normalise one authenticated Mattermost WebSocket `posted` event into a
/// rich [`Event`], applying channel allowlist, mention gating, bot flag, and
/// thread routing. Returns `None` for non-`posted`, malformed, own, system,
/// or gated-out posts.
fn parse_ws_event_rich(
    event: &Value,
    identity: &BotIdentity,
    options: &MattermostPollOptions,
) -> Option<Event> {
    if event.get("event").and_then(Value::as_str) != Some("posted") {
        return None;
    }
    let data = event.get("data")?.as_object()?;
    let post_raw = data.get("post")?.as_str()?;
    let post = serde_json::from_str::<Value>(post_raw).ok()?;
    let sender_id = json_str(&post, "user_id").trim();
    if let Some(bot_id) = identity.user_id.as_deref()
        && !bot_id.is_empty()
        && sender_id == bot_id
    {
        return None;
    }
    if post
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|t| !t.is_empty())
    {
        return None;
    }
    let channel_id = json_str_nonempty(&post, "channel_id")?;
    let post_id = json_str_nonempty(&post, "id")?;
    let channel_type = data
        .get("channel_type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let is_dm = channel_type == "D";
    let raw_text = json_str(&post, "message");

    let text = if is_dm {
        raw_text.to_owned()
    } else {
        if !options.allowed_channels.is_empty() && !options.allowed_channels.contains(&channel_id) {
            return None;
        }
        let is_free = options.free_response_channels.contains(&channel_id);
        if options.require_mention && !is_free {
            let username = identity.username.as_deref().filter(|u| !u.is_empty())?;
            strip_bot_mention(raw_text, username)?
        } else if let Some(username) = identity.username.as_deref().filter(|u| !u.is_empty()) {
            strip_bot_mention(raw_text, username).unwrap_or_else(|| raw_text.to_owned())
        } else {
            raw_text.to_owned()
        }
    };

    let root_id = json_str_nonempty(&post, "root_id");
    let thread = if let Some(root) = root_id {
        Some(root)
    } else if !is_dm && options.reply_mode == MattermostReplyMode::Thread {
        Some(post_id.clone())
    } else {
        None
    };
    let kind = if is_dm {
        Kind::Dm
    } else if thread.is_some() {
        Kind::Thread
    } else {
        Kind::Group
    };

    let msg = InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id: channel_id.clone(),
        user_id: sender_id.to_owned(),
        text,
        message_id: Some(post_id.clone()),
        timestamp: post_timestamp(&post),
    };
    Some(Event {
        msg,
        route: Route {
            chat: channel_id,
            kind,
            thread,
            scope: None,
        },
        event_id: post_id,
        files: Vec::new(),
        addressed: true,
        callback: None,
        bot: is_from_bot(&post),
    })
}

/// Mattermost adapter implementing the frozen F3a contract.
pub struct MattermostAdapter {
    transport: Arc<dyn HttpTransport>,
    config: MattermostConfig,
    options: MattermostPollOptions,
    bot_identity: Mutex<BotIdentity>,
    inbox: Arc<Inbox>,
    events: Arc<EventQueue>,
    closed: AtomicBool,
}

impl MattermostAdapter {
    /// Adapter over the given transport and config.
    pub fn new(transport: Arc<dyn HttpTransport>, config: MattermostConfig) -> Self {
        Self {
            transport,
            config,
            options: MattermostPollOptions::default(),
            bot_identity: Mutex::new(BotIdentity::default()),
            inbox: Arc::new(Inbox::default()),
            events: Arc::new(EventQueue::new(EVENT_QUEUE_CAPACITY)),
            closed: AtomicBool::new(false),
        }
    }

    /// Set the bot's own user id so its posts are filtered from inbound.
    pub fn with_bot_user_id(self, bot_user_id: &str) -> Self {
        self.bot_identity.lock().expect("bot identity lock").user_id = Some(bot_user_id.to_owned());
        self
    }

    /// Configure runtime channel gating, mention checking, and reply threading.
    pub fn with_options(mut self, options: MattermostPollOptions) -> Self {
        self.options = options;
        self
    }

    /// Shared inbox handle.
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    /// Normalise one WebSocket event and queue it when dispatchable.
    pub fn ingest_ws_event(&self, event: &Value) -> Result<Option<InboundMessage>, AdapterError> {
        let bot_user_id = self
            .bot_identity
            .lock()
            .expect("bot identity lock")
            .user_id
            .clone();
        let parsed = parse_ws_event(event, bot_user_id.as_deref())?;
        if let Some(msg) = &parsed {
            self.inbox.push(msg.clone());
        }
        Ok(parsed)
    }

    /// Connect to Mattermost REST `/api/v4/users/me` and WebSocket
    /// `/api/v4/websocket`, authenticate with `authentication_challenge`,
    /// and stream `posted` events into the bounded async event queue until
    /// quiesced or refused with a terminal auth/URL error.
    pub async fn run_ws_loop(self: &Arc<Self>) {
        if let Some(reason) = self.config.unavailable_reason() {
            eprintln!("hermes-agent gateway: mattermost unavailable: {reason}");
            self.close_queues();
            return;
        }
        let base_url = self.config.base_url();
        let me_url = match api_url(&base_url, "/api/v4/users/me") {
            Ok(url) => url,
            Err(reason) => {
                eprintln!("hermes-agent gateway: mattermost refused: {reason}");
                self.close_queues();
                return;
            }
        };
        let ws_url = match build_ws_url(&base_url) {
            Ok(url) => url,
            Err(reason) => {
                eprintln!("hermes-agent gateway: mattermost websocket refused: {reason}");
                self.close_queues();
                return;
            }
        };
        let token = self.config.token();

        let mut delay_secs = BACKOFF_INITIAL_SECS;
        let mut last_error: Option<String> = None;
        while !self.closed.load(Ordering::Relaxed) {
            match self.fetch_me(&me_url, &token).await {
                MeOutcome::Ready => {}
                MeOutcome::Unauthorized(status) => {
                    eprintln!(
                        "hermes-agent gateway: mattermost users/me refused (HTTP {status}): check bot token"
                    );
                    self.close_queues();
                    return;
                }
                MeOutcome::Retry(detail) => {
                    if self.closed.load(Ordering::Relaxed) {
                        return;
                    }
                    if last_error.as_deref() != Some(detail.as_str()) {
                        eprintln!("hermes-agent gateway: mattermost auth error: {detail}");
                        last_error = Some(detail);
                    }
                    tokio::time::sleep(Duration::from_secs(delay_secs)).await;
                    delay_secs = (delay_secs * 2).min(BACKOFF_MAX_SECS);
                    continue;
                }
            }

            if self.closed.load(Ordering::Relaxed) {
                return;
            }

            match self
                .ws_session_once(ws_url.as_str(), &token, &mut delay_secs)
                .await
            {
                WsOutcome::Unauthorized => {
                    eprintln!(
                        "hermes-agent gateway: mattermost websocket authentication failed: check bot token"
                    );
                    self.close_queues();
                    return;
                }
                WsOutcome::Eof => {
                    if self.closed.load(Ordering::Relaxed) {
                        return;
                    }
                    last_error = None;
                }
                WsOutcome::Retry(detail) => {
                    if self.closed.load(Ordering::Relaxed) {
                        return;
                    }
                    if last_error.as_deref() != Some(detail.as_str()) {
                        eprintln!("hermes-agent gateway: mattermost websocket error: {detail}");
                        last_error = Some(detail);
                    }
                }
            }

            if self.closed.load(Ordering::Relaxed) {
                return;
            }
            tokio::time::sleep(Duration::from_secs(delay_secs)).await;
            delay_secs = (delay_secs * 2).min(BACKOFF_MAX_SECS);
        }
    }

    async fn fetch_me(&self, me_url: &str, token: &str) -> MeOutcome {
        let req = HttpRequest::new("GET", me_url).header("Authorization", bearer_header(token));
        let resp = match self.transport.request(req).await {
            Ok(resp) => resp,
            Err(err) => return MeOutcome::Retry(transport_error(PLATFORM, &err).to_string()),
        };
        if resp.status == 401 || resp.status == 403 {
            return MeOutcome::Unauthorized(resp.status);
        }
        if !(200..300).contains(&resp.status) {
            return MeOutcome::Retry(format!("users/me returned HTTP {}", resp.status));
        }
        let body: Value = match resp.json_value() {
            Ok(v) => v,
            Err(err) => return MeOutcome::Retry(format!("users/me invalid JSON: {err}")),
        };
        let Some(user_id) = json_str_nonempty(&body, "id") else {
            return MeOutcome::Retry("users/me missing id".to_owned());
        };
        let username = json_str_nonempty(&body, "username");
        {
            let mut identity = self.bot_identity.lock().expect("bot identity lock");
            identity.user_id = Some(user_id);
            identity.username = username;
        }
        MeOutcome::Ready
    }

    async fn ws_session_once(&self, ws_url: &str, token: &str, delay_secs: &mut u64) -> WsOutcome {
        let mut socket = match ws::connect(ws_url).await {
            Ok(socket) => socket,
            Err(err) => return WsOutcome::Retry(transport_error(PLATFORM, &err).to_string()),
        };
        let challenge = json!({
            "seq": 1,
            "action": "authentication_challenge",
            "data": { "token": token },
        });
        if socket
            .send(WsMessage::Text(challenge.to_string().into()))
            .await
            .is_err()
        {
            return WsOutcome::Retry("failed to send authentication challenge".to_owned());
        }

        let mut authenticated = false;
        while !self.closed.load(Ordering::Relaxed) {
            let frame = match socket.next().await {
                Some(Ok(frame)) => frame,
                Some(Err(_)) => return WsOutcome::Retry("websocket read failed".to_owned()),
                None => return WsOutcome::Eof,
            };
            let parsed = match frame {
                WsMessage::Ping(payload) => {
                    if socket.send(WsMessage::Pong(payload)).await.is_err() {
                        return WsOutcome::Retry("failed to send websocket pong".to_owned());
                    }
                    continue;
                }
                WsMessage::Pong(_) => continue,
                WsMessage::Close(_) => return WsOutcome::Eof,
                WsMessage::Text(text) => match serde_json::from_str::<Value>(text.as_str()) {
                    Ok(value) => value,
                    Err(_) => continue,
                },
                WsMessage::Binary(bytes) => match serde_json::from_slice::<Value>(bytes.as_ref()) {
                    Ok(value) => value,
                    Err(_) => continue,
                },
                _ => continue,
            };

            if parsed.get("seq_reply").and_then(Value::as_i64) == Some(1) {
                let status = parsed.get("status").and_then(Value::as_str).unwrap_or("");
                if status.eq_ignore_ascii_case("OK") {
                    if !authenticated {
                        authenticated = true;
                        *delay_secs = BACKOFF_INITIAL_SECS;
                    }
                    continue;
                }
                return WsOutcome::Unauthorized;
            }
            if parsed.get("event").and_then(Value::as_str) == Some("hello") {
                if !authenticated {
                    authenticated = true;
                    *delay_secs = BACKOFF_INITIAL_SECS;
                }
                continue;
            }
            if !authenticated {
                continue;
            }

            let identity = self.bot_identity.lock().expect("bot identity lock").clone();
            if let Some(ev) = parse_ws_event_rich(&parsed, &identity, &self.options)
                && self.inbox.push(ev.msg.clone())
            {
                self.events.push(ev);
            }
        }
        WsOutcome::Eof
    }

    fn close_queues(&self) {
        self.closed.store(true, Ordering::Relaxed);
        self.inbox.close();
        self.events.close();
    }

    fn posts_url(&self) -> String {
        format!("{}/api/v4/posts", self.config.base_url())
    }

    async fn post_message(
        &self,
        channel_id: &str,
        text: &str,
        root_id: Option<&str>,
    ) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "mattermost adapter shut down".to_owned(),
            ));
        }
        if let Some(reason) = self.config.unavailable_reason() {
            return Err(AdapterError::Unavailable(reason));
        }
        if text.is_empty() {
            return Ok(String::new());
        }
        let mut last_id = String::new();
        for chunk in chunk_text(text, MAX_POST_LENGTH) {
            let payload = build_post_payload(channel_id, &chunk, root_id, None);
            let req = HttpRequest::new("POST", self.posts_url())
                .header("Authorization", bearer_header(&self.config.token()))
                .json(&payload);
            let resp = self
                .transport
                .request(req)
                .await
                .map_err(|e| transport_error(PLATFORM, &e))?;
            let resp = ensure_success(PLATFORM, resp)?;
            let data: Value = resp
                .json_value()
                .map_err(|e| malformed(PLATFORM, format!("invalid post response: {e}")))?;
            last_id = data
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            if last_id.is_empty() {
                return Err(malformed(PLATFORM, "post response missing id"));
            }
        }
        Ok(last_id)
    }
}

#[async_trait::async_trait]
impl PlatformAdapter for MattermostAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        let root_id = if self.config.thread_mode {
            msg.reply_to.as_deref()
        } else {
            None
        };
        self.post_message(&msg.chat_id, &msg.text, root_id).await
    }

    async fn send_to(
        &self,
        route: &Route,
        msg: &OutboundMessage,
    ) -> Result<ReceiptId, AdapterError> {
        self.post_message(&route.chat, &msg.text, route.thread.as_deref())
            .await
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        self.inbox.pop()
    }

    async fn next_event(&self) -> Option<Event> {
        self.events.next().await
    }

    async fn quiesce(&self) -> Result<(), AdapterError> {
        self.close_queues();
        Ok(())
    }

    async fn shutdown(&self) {
        self.close_queues();
        self.inbox.clear();
        self.events.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::{FakeTransport, HttpResponse};

    fn cfg() -> MattermostConfig {
        MattermostConfig {
            base_url: Some("https://mm.test".to_owned()),
            token: Some("bot-token".to_owned()),
            thread_mode: false,
        }
    }

    fn outbound(text: &str) -> OutboundMessage {
        OutboundMessage {
            chat_id: "chan1".to_owned(),
            text: text.to_owned(),
            reply_to: None,
        }
    }

    #[tokio::test]
    async fn send_posts_mentions_disabled_payload_and_returns_id() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::json(
            201,
            &json!({"id": "post123"}),
        )]));
        let adapter = MattermostAdapter::new(fake.clone(), cfg());
        let receipt = adapter
            .send(&outbound("hello team"))
            .await
            .expect("send ok");
        assert_eq!(receipt, "post123");
        let reqs = fake.requests();
        assert_eq!(reqs[0].url, "https://mm.test/api/v4/posts");
        assert_eq!(
            reqs[0].header_value("Authorization"),
            Some("Bearer bot-token")
        );
        let body = reqs[0].body_json().expect("json");
        assert_eq!(body["channel_id"], "chan1");
        assert_eq!(body["message"], "hello team");
        assert_eq!(body["props"]["disable_mentions"], true);
        assert!(body.get("root_id").is_none());
    }

    #[tokio::test]
    async fn thread_mode_sends_root_id_from_reply_to() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::json(201, &json!({"id": "p2"}))
        }));
        let mut config = cfg();
        config.thread_mode = true;
        let adapter = MattermostAdapter::new(fake.clone(), config);
        let msg = OutboundMessage {
            chat_id: "chan1".to_owned(),
            text: "threaded".to_owned(),
            reply_to: Some("rootpost".to_owned()),
        };
        adapter.send(&msg).await.expect("ok");
        let body = fake.requests()[0].body_json().expect("json");
        assert_eq!(body["root_id"], "rootpost");
    }

    #[tokio::test]
    async fn http_and_shape_errors_map_without_panic() {
        let fake = Arc::new(FakeTransport::from_responses(vec![
            HttpResponse::json(400, &json!({"id": "error", "message": "bad channel"})),
            HttpResponse::json(201, &json!({"no_id_here": true})),
            HttpResponse::text(200, "not json at all"),
        ]));
        let adapter = MattermostAdapter::new(fake.clone(), cfg());
        let e1 = adapter.send(&outbound("x")).await.expect_err("400 fails");
        assert!(
            matches!(e1, AdapterError::Platform { .. }) && e1.to_string().contains("bad channel")
        );
        let e2 = adapter
            .send(&outbound("x"))
            .await
            .expect_err("missing id fails");
        assert!(matches!(e2, AdapterError::Malformed { .. }));
        let e3 = adapter
            .send(&outbound("x"))
            .await
            .expect_err("bad json fails");
        assert!(matches!(e3, AdapterError::Malformed { .. }));
    }

    #[tokio::test]
    async fn unconfigured_and_empty_send() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let bare = MattermostAdapter::new(fake.clone(), MattermostConfig::default());
        assert!(matches!(
            bare.send(&outbound("x")).await,
            Err(AdapterError::Unavailable(_))
        ));
        assert_eq!(fake.request_count(), 0);
        let ready = MattermostAdapter::new(fake.clone(), cfg());
        assert_eq!(ready.send(&outbound("")).await.expect("empty ok"), "");
        assert_eq!(fake.request_count(), 0);
    }

    fn posted_event(post: Value) -> Value {
        json!({
            "event": "posted",
            "data": {
                "post": post.to_string(),
                "channel_type": "O",
                "sender_name": "alice"
            }
        })
    }

    #[test]
    fn parse_ws_event_happy_and_filtered() {
        let msg = parse_ws_event(
            &posted_event(
                json!({"id":"p1","user_id":"u1","channel_id":"chan1","message":"hi all"}),
            ),
            Some("bot1"),
        )
        .expect("ok")
        .expect("dispatchable");
        assert_eq!(msg.platform, "mattermost");
        assert_eq!(msg.chat_id, "chan1");
        assert_eq!(msg.user_id, "u1");
        assert_eq!(msg.text, "hi all");
        assert_eq!(msg.message_id.as_deref(), Some("p1"));

        // Non-posted, system, and own posts are filtered.
        assert!(
            parse_ws_event(&json!({"event":"typing"}), None)
                .expect("ok")
                .is_none()
        );
        assert!(
            parse_ws_event(
                &posted_event(
                    json!({"id":"p2","user_id":"u1","channel_id":"c","type":"system_join_channel"})
                ),
                None,
            )
            .expect("ok")
            .is_none()
        );
        assert!(
            parse_ws_event(
                &posted_event(
                    json!({"id":"p3","user_id":"bot1","channel_id":"c","message":"mine"})
                ),
                Some("bot1"),
            )
            .expect("ok")
            .is_none()
        );
    }

    #[test]
    fn parse_ws_event_malformed_never_panics() {
        // post is not JSON.
        let bad = json!({"event":"posted","data":{"post":"{not json"}});
        assert!(matches!(
            parse_ws_event(&bad, None),
            Err(AdapterError::Malformed { .. })
        ));
        // post missing entirely / wrong types.
        let missing = json!({"event":"posted","data":{}});
        assert!(matches!(
            parse_ws_event(&missing, None),
            Err(AdapterError::Malformed { .. })
        ));
        let wrong_types = json!({"event":"posted","data":{"post": 42}});
        assert!(matches!(
            parse_ws_event(&wrong_types, None),
            Err(AdapterError::Malformed { .. })
        ));
        // Valid JSON but missing channel_id.
        let no_channel = posted_event(json!({"id":"p","user_id":"u","message":"x"}));
        assert!(matches!(
            parse_ws_event(&no_channel, None),
            Err(AdapterError::Malformed { .. })
        ));
        // Completely alien payloads.
        assert!(parse_ws_event(&Value::Null, None).expect("ok").is_none());
        assert!(
            parse_ws_event(&json!("posted"), None)
                .expect("ok")
                .is_none()
        );
    }

    #[tokio::test]
    async fn ingest_queues_inbound() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = MattermostAdapter::new(fake, cfg()).with_bot_user_id("bot1");
        let queued = adapter
            .ingest_ws_event(&posted_event(
                json!({"id":"p9","user_id":"u9","channel_id":"chan1","message":"queued"}),
            ))
            .expect("ok")
            .expect("queued");
        assert_eq!(queued.text, "queued");
        assert_eq!(
            adapter.next_inbound().await.expect("inbound").text,
            "queued"
        );
        assert!(adapter.next_inbound().await.is_none());
    }

    #[test]
    fn payload_builder_variants() {
        let plain = build_post_payload("c", "m", None, None);
        assert!(plain.get("file_ids").is_none());
        let with_files = build_post_payload("c", "m", Some("root"), Some(&["f1".to_owned()]));
        assert_eq!(with_files["root_id"], "root");
        assert_eq!(with_files["file_ids"], json!(["f1"]));
        assert_eq!(with_files["props"]["disable_mentions"], true);
    }

    #[test]
    fn strip_bot_mention_removes_only_bot() {
        assert_eq!(
            strip_bot_mention("@HermesBot hi @alice", "hermesbot"),
            Some("hi @alice".to_owned())
        );
        assert_eq!(
            strip_bot_mention("ping @hermesbot please", "hermesbot"),
            Some("ping please".to_owned())
        );
        assert_eq!(strip_bot_mention("@hermesbot2 hi", "hermesbot"), None);
        assert_eq!(strip_bot_mention("no mention here", "hermesbot"), None);
    }

    #[test]
    fn rich_event_gating_threads_and_bot_flag() {
        let identity = BotIdentity {
            user_id: Some("bot1".to_owned()),
            username: Some("hermesbot".to_owned()),
        };
        let mut opts = MattermostPollOptions {
            reply_mode: MattermostReplyMode::Thread,
            require_mention: true,
            allowed_channels: ["ch-ok".to_owned()].into_iter().collect(),
            free_response_channels: ["ch-free".to_owned()].into_iter().collect(),
            allowed_users: HashSet::new(),
        };

        // DM bypasses channel allowlist and mention check.
        let dm = json!({
            "event": "posted",
            "data": {
                "channel_type": "D",
                "post": json!({"id":"dm1","user_id":"u1","channel_id":"dm-c","message":"hello"}).to_string()
            }
        });
        let ev = parse_ws_event_rich(&dm, &identity, &opts).expect("dm accepted");
        assert_eq!(ev.route.kind, Kind::Dm);
        assert_eq!(ev.route.thread, None);
        assert_eq!(ev.msg.text, "hello");
        assert!(!ev.bot);

        // Disallowed channel dropped.
        let blocked = json!({
            "event": "posted",
            "data": {
                "channel_type": "O",
                "post": json!({"id":"b1","user_id":"u1","channel_id":"ch-no","message":"@hermesbot hi"}).to_string()
            }
        });
        assert!(parse_ws_event_rich(&blocked, &identity, &opts).is_none());

        // Top-level non-DM post in thread mode uses post.id as root.
        let top = json!({
            "event": "posted",
            "data": {
                "channel_type": "O",
                "post": json!({"id":"top1","user_id":"u1","channel_id":"ch-ok","message":"@hermesbot hi @bob","props":{"from_bot":"true"}}).to_string()
            }
        });
        let ev = parse_ws_event_rich(&top, &identity, &opts).expect("top accepted");
        assert_eq!(ev.route.kind, Kind::Thread);
        assert_eq!(ev.route.thread.as_deref(), Some("top1"));
        assert_eq!(ev.msg.text, "hi @bob");
        assert!(ev.bot);

        // Free-response channel allows posts without mention and preserves off mode.
        opts.reply_mode = MattermostReplyMode::Off;
        opts.allowed_channels.insert("ch-free".to_owned());
        let free = json!({
            "event": "posted",
            "data": {
                "channel_type": "O",
                "post": json!({"id":"f1","user_id":"u1","channel_id":"ch-free","message":"open chat","props":{"from_bot":true}}).to_string()
            }
        });
        let ev = parse_ws_event_rich(&free, &identity, &opts).expect("free accepted");
        assert_eq!(ev.route.kind, Kind::Group);
        assert_eq!(ev.route.thread, None);
        assert!(ev.bot);
    }

    #[test]
    fn build_ws_url_converts_scheme_and_preserves_prefix() {
        let wss = build_ws_url("https://mm.example.com/sub/").expect("wss");
        assert_eq!(wss.as_str(), "wss://mm.example.com/sub/api/v4/websocket");
        let ws_loop = build_ws_url("http://127.0.0.1:8065").expect("loopback ws");
        assert_eq!(ws_loop.as_str(), "ws://127.0.0.1:8065/api/v4/websocket");
        assert!(build_ws_url("http://mm.example.com").is_err());
    }
}
