//! Signal adapter over the external signal-cli REST sidecar.
//!
//! The sidecar process stays external (signal-cli daemon); this adapter
//! keeps its HTTP contract byte-compatible with the Python adapter:
//! JSON-RPC 2.0 envelopes POSTed to `{base}/api/v1/rpc`, liveness at
//! `{base}/api/v1/check`, events at `{base}/api/v1/events?account=…`.
//! Base URL comes from config or `SIGNAL_SIDECAR_URL` (also accepting
//! `SIGNAL_HTTP_URL`); with neither set the adapter reports itself
//! unavailable instead of guessing a port.

use crate::common::{
    Inbox, json_str, json_str_nonempty, malformed, now_millis_string, now_unix_secs,
    platform_error, resolve_setting, trim_base_url,
};
use crate::transport::{HttpRequest, HttpTransport, ensure_success, lines, transport_error};
use hermes_gateway::messaging::{Event, Kind, Route};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde_json::{Map, Value, json};
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Platform id for this adapter.
pub const PLATFORM: &str = "signal";

const SSE_MAX_LINE_BYTES: usize = 256 * 1024;
const SSE_IDLE_TIMEOUT: Duration = Duration::from_secs(120);
const BACKOFF_INITIAL_SECS: f64 = 2.0;
const BACKOFF_MAX_SECS: f64 = 60.0;
const BACKOFF_JITTER_FRAC: f64 = 0.2;
const EVENT_QUEUE_CAPACITY: usize = 1000;

/// Signal adapter configuration.
#[derive(Debug, Clone, Default)]
pub struct SignalConfig {
    /// Sidecar base URL, e.g. from `SIGNAL_SIDECAR_URL`.
    pub base_url: Option<String>,
    /// signal-cli account identifier (phone number or UUID).
    pub account: Option<String>,
}

impl SignalConfig {
    /// Resolve from explicit values and environment variables.
    pub fn from_env() -> Self {
        Self {
            base_url: Some(resolve_setting(
                None,
                "SIGNAL_SIDECAR_URL",
                &resolve_setting(None, "SIGNAL_HTTP_URL", ""),
            )),
            account: Some(resolve_setting(None, "SIGNAL_ACCOUNT", "")),
        }
    }

    fn resolved_base_url(&self) -> String {
        trim_base_url(&resolve_setting(
            self.base_url.as_deref(),
            "SIGNAL_SIDECAR_URL",
            &resolve_setting(None, "SIGNAL_HTTP_URL", ""),
        ))
    }

    fn resolved_account(&self) -> String {
        resolve_setting(self.account.as_deref(), "SIGNAL_ACCOUNT", "")
    }

    /// Human-readable reason the adapter cannot operate, if any.
    pub fn unavailable_reason(&self) -> Option<String> {
        if self.resolved_base_url().is_empty() {
            return Some("SIGNAL_SIDECAR_URL is not set (signal-cli sidecar base URL)".to_owned());
        }
        if self.resolved_account().is_empty() {
            return Some("SIGNAL_ACCOUNT is not set".to_owned());
        }
        None
    }
}

/// Build one signal-cli JSON-RPC request envelope (Python `_rpc` shape):
/// `{"jsonrpc":"2.0","method":…,"params":…,"id":…}`.
pub fn build_rpc_request(method: &str, params: Value, rpc_id: Option<&str>) -> Value {
    let id = rpc_id
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("{method}_{}", now_millis_string()));
    json!({
        "jsonrpc": "2.0",
        "method": method,
        "params": params,
        "id": id,
    })
}

/// Build `send` RPC params (Python `_with_target` + `send` shape):
/// `{"account":…,"recipient":[…]|"groupId":…,"message":…}` with optional
/// `textStyle` (single) / `textStyles` (multiple).
pub fn build_send_params(
    account: &str,
    chat_id: &str,
    message: &str,
    text_styles: &[String],
) -> Value {
    let mut params = json!({ "account": account, "message": message });
    if let Some(group_id) = chat_id.strip_prefix("group:") {
        params["groupId"] = json!(group_id);
    } else {
        params["recipient"] = json!([chat_id]);
    }
    if text_styles.len() == 1 {
        params["textStyle"] = json!(text_styles[0]);
    } else if !text_styles.is_empty() {
        params["textStyles"] = json!(text_styles);
    }
    params
}

/// Validate a signal-cli `send` result (Python `_validate_send_result`).
/// Returns `Err(detail)` when any result entry reports failure.
pub fn validate_send_result(result: &Value) -> Result<(), String> {
    let results = result.get("results").and_then(Value::as_array);
    if let Some(results) = results {
        for r in results {
            let rtype = r.get("type").and_then(Value::as_str);
            if let Some(t) = rtype
                && t != "SUCCESS"
            {
                return Err(t.to_owned());
            }
            if let Some(success) = r.get("success").and_then(Value::as_bool)
                && !success
            {
                let failure = r.get("failure").and_then(Value::as_str);
                return Err(failure
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| "Recipient delivery failed".to_owned()));
            }
        }
    }
    Ok(())
}

/// Group and story filtering policy applied before queueing inbound
/// envelopes.
#[derive(Debug, Clone)]
struct GroupPolicy {
    /// Allowed group senders (empty disables all group messages).
    allow_from: HashSet<String>,
    /// Require a mention of the configured account for group addressing.
    require_mention: bool,
    /// Drop story envelopes (default true).
    ignore_stories: bool,
}

struct ParsedEnvelope {
    event: Event,
}

/// Pure inbound normalisation (Python `_handle_envelope`, text path).
///
/// Returns `Ok(None)` for envelopes that carry no dispatchable user
/// message (self echo, story, contentless, non-note-to-self sync), and
/// `Err(Malformed)` only for structurally impossible payloads. Group
/// mention gating and attachment fetching are gateway concerns left to
/// the caller / gateway layer.
pub fn parse_envelope(envelope: &Value) -> Result<Option<InboundMessage>, AdapterError> {
    Ok(parse_envelope_full(envelope, None, None)?.map(|p| p.event.msg))
}

fn parse_envelope_full(
    envelope: &Value,
    configured_account: Option<&str>,
    policy: Option<&GroupPolicy>,
) -> Result<Option<ParsedEnvelope>, AdapterError> {
    let account = configured_account.map(str::trim).filter(|s| !s.is_empty());

    // Ignore envelopes scoped to a different linked account.
    if let Some(cfg_account) = account
        && let Some(env_account) = envelope
            .as_object()
            .and_then(|m| first_nonempty(m, &["account"]))
        && !env_account.eq_ignore_ascii_case(cfg_account)
    {
        return Ok(None);
    }

    let data = envelope
        .get("envelope")
        .filter(|v| v.is_object())
        .unwrap_or(envelope);
    let data = data
        .as_object()
        .ok_or_else(|| malformed(PLATFORM, "envelope is not an object"))?;

    if let Some(cfg_account) = account
        && let Some(env_account) = first_nonempty(data, &["account"])
        && !env_account.eq_ignore_ascii_case(cfg_account)
    {
        return Ok(None);
    }

    // Note-to-Self / group sync-sent promotion (Python _unwrap_sync_message):
    // only promote a sentMessage; sender stays the envelope source.
    let mut promoted: Option<Map<String, Value>> = None;
    let is_sync = data.contains_key("syncMessage");
    if let Some(sync) = data.get("syncMessage") {
        let sent = sync.get("sentMessage").filter(|v| v.is_object());
        match sent {
            Some(sent_msg) => {
                let mut copy = data.clone();
                copy.insert("dataMessage".to_owned(), sent_msg.clone());
                promoted = Some(copy);
            }
            None => return Ok(None),
        }
    }
    let data: &Map<String, Value> = match &promoted {
        Some(map) => map,
        None => data,
    };

    let sender = first_nonempty(data, &["sourceNumber", "sourceUuid", "source"]);
    let Some(sender) = sender else {
        return Ok(None);
    };
    let ignore_stories = policy.is_none_or(|p| p.ignore_stories);
    if ignore_stories && data.contains_key("storyMessage") {
        return Ok(None);
    }
    let data_message = data
        .get("dataMessage")
        .filter(|v| v.is_object())
        .or_else(|| {
            data.get("editMessage")
                .and_then(|e| e.get("dataMessage"))
                .filter(|v| v.is_object())
        });
    let Some(data_message) = data_message else {
        return Ok(None);
    };

    let group_id = data_message
        .get("groupInfo")
        .and_then(|g| json_str_nonempty(g, "groupId"));

    let dest = data_message
        .as_object()
        .and_then(|m| first_nonempty(m, &["destinationNumber", "destinationUuid", "destination"]))
        .or_else(|| {
            first_nonempty(
                data,
                &["destinationNumber", "destinationUuid", "destination"],
            )
        });

    // Preserve Note-to-Self; filter other self echoes.
    if is_sync {
        if group_id.is_some() {
            return Ok(None);
        }
        let Some(dest_id) = dest.as_deref() else {
            return Ok(None);
        };
        let is_note_to_self = account.is_some_and(|a| dest_id.eq_ignore_ascii_case(a))
            || sender_matches_id(data, dest_id);
        if !is_note_to_self {
            return Ok(None);
        }
    } else if let Some(cfg_account) = account
        && sender_matches_id(data, cfg_account)
    {
        if group_id.is_some() {
            return Ok(None);
        }
        if let Some(dest_id) = dest.as_deref()
            && !dest_id.eq_ignore_ascii_case(cfg_account)
        {
            return Ok(None);
        }
    }

    let text = json_str(data_message, "message");
    let has_attachments = data_message
        .get("attachments")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());
    if text.trim().is_empty() && !has_attachments {
        return Ok(None);
    }
    let (kind, chat_id) = match &group_id {
        Some(g) => (Kind::Group, format!("group:{g}")),
        None => (Kind::Dm, sender.clone()),
    };
    if kind == Kind::Group
        && let Some(policy) = policy
        && !group_sender_allowed(data, &policy.allow_from)
    {
        return Ok(None);
    }
    let addressed = match kind {
        Kind::Dm => true,
        Kind::Group => match policy {
            Some(p) if p.require_mention => is_mentioned(data_message, account),
            _ => true,
        },
        _ => true,
    };
    // Quote id (the quoted message's timestamp) becomes the message id of
    // the *quoted* message; the inbound message's own id is its timestamp
    // when present (Python keeps quote in raw_message; F3a has no reply
    // field, so the quoted id is surfaced via message_id fallback only
    // when no own timestamp exists).
    let ts_ms = data
        .get("timestamp")
        .and_then(Value::as_i64)
        .or_else(|| data_message.get("timestamp").and_then(Value::as_i64))
        .unwrap_or(0);
    let timestamp = if ts_ms > 0 {
        ts_ms as f64 / 1000.0
    } else {
        now_unix_secs()
    };
    let message_id = if ts_ms > 0 {
        Some(ts_ms.to_string())
    } else {
        data_message
            .get("quote")
            .and_then(|q| q.get("id"))
            .and_then(Value::as_i64)
            .map(|id| id.to_string())
    };
    let msg = InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id: chat_id.clone(),
        user_id: sender.clone(),
        text: text.to_owned(),
        message_id: message_id.clone(),
        timestamp,
    };
    let event_id = match &message_id {
        Some(id) if !id.is_empty() => format!("{sender}:{id}"),
        _ => Event::legacy(msg.clone()).event_id,
    };
    Ok(Some(ParsedEnvelope {
        event: Event {
            msg,
            route: Route {
                chat: chat_id,
                kind,
                thread: None,
                scope: None,
            },
            event_id,
            files: Vec::new(),
            addressed,
            callback: None,
            bot: false,
        },
    }))
}

fn sender_matches_id(data: &Map<String, Value>, target: &str) -> bool {
    ["sourceNumber", "sourceUuid", "source"].iter().any(|key| {
        data.get(*key)
            .and_then(Value::as_str)
            .map(str::trim)
            .is_some_and(|id| !id.is_empty() && id.eq_ignore_ascii_case(target))
    })
}

fn group_sender_allowed(data: &Map<String, Value>, allow_from: &HashSet<String>) -> bool {
    if allow_from.is_empty() {
        return false;
    }
    if allow_from.contains("*") {
        return true;
    }
    ["sourceNumber", "sourceUuid", "source"].iter().any(|key| {
        data.get(*key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .is_some_and(|id| allow_from.contains(id))
    })
}

fn is_mentioned(data_message: &Value, account: Option<&str>) -> bool {
    let Some(account) = account else {
        return false;
    };
    data_message
        .get("mentions")
        .and_then(Value::as_array)
        .is_some_and(|mentions| {
            mentions.iter().any(|entry| {
                ["number", "uuid", "author"].iter().any(|key| {
                    entry
                        .get(*key)
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .is_some_and(|id| id.eq_ignore_ascii_case(account))
                })
            })
        })
}

fn first_nonempty(map: &Map<String, Value>, keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|k| {
        map.get(*k)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
    })
}

fn build_endpoint_url(
    base: &reqwest::Url,
    segments: &[&str],
    query: &[(&str, &str)],
) -> Result<reqwest::Url, &'static str> {
    let mut url = base.clone();
    {
        let mut path = url
            .path_segments_mut()
            .map_err(|_| "stream url cannot be a base")?;
        path.pop_if_empty();
        for seg in segments {
            path.push(seg);
        }
    }
    if !query.is_empty() {
        let mut pairs = url.query_pairs_mut();
        for (k, v) in query {
            pairs.append_pair(k, v);
        }
    }
    Ok(url)
}

fn backoff_delay(base_secs: f64) -> Duration {
    let capped = base_secs.clamp(BACKOFF_INITIAL_SECS, BACKOFF_MAX_SECS);
    let mut buf = [0u8; 8];
    let frac = if getrandom::fill(&mut buf).is_ok() {
        (u64::from_le_bytes(buf) as f64) / (u64::MAX as f64)
    } else {
        0.0
    };
    let jittered = capped * (1.0 + frac * BACKOFF_JITTER_FRAC);
    Duration::from_secs_f64(jittered)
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

/// Signal adapter implementing the frozen F3a contract over an injected
/// [`HttpTransport`]. Inbound envelopes are fed via [`SignalAdapter::ingest_envelope`]
/// or via [`SignalAdapter::run_sse_loop`] over the sidecar's SSE endpoint.
pub struct SignalAdapter {
    transport: Arc<dyn HttpTransport>,
    config: SignalConfig,
    group_policy: Option<GroupPolicy>,
    inbox: Arc<Inbox>,
    events: Arc<EventQueue>,
    closed: AtomicBool,
}

impl SignalAdapter {
    /// Adapter over the given transport and config.
    pub fn new(transport: Arc<dyn HttpTransport>, config: SignalConfig) -> Self {
        Self {
            transport,
            config,
            group_policy: None,
            inbox: Arc::new(Inbox::default()),
            events: Arc::new(EventQueue::new(EVENT_QUEUE_CAPACITY)),
            closed: AtomicBool::new(false),
        }
    }

    /// Configure inbound group allowlist, mention addressing, and story
    /// filtering. When installed, group messages are dropped unless the
    /// sender is listed in `group_allow_from` (empty disables groups).
    pub fn with_group_policy(
        mut self,
        group_allow_from: HashSet<String>,
        require_mention: bool,
        ignore_stories: bool,
    ) -> Self {
        self.group_policy = Some(GroupPolicy {
            allow_from: group_allow_from,
            require_mention,
            ignore_stories,
        });
        self
    }

    /// Shared inbox handle (for a future SSE reader task).
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    /// Normalise one provider envelope and queue it when dispatchable.
    /// Returns the normalised message when one was queued.
    pub fn ingest_envelope(
        &self,
        envelope: &Value,
    ) -> Result<Option<InboundMessage>, AdapterError> {
        let account = self.config.resolved_account();
        let account = (!account.is_empty()).then_some(account.as_str());
        let parsed = parse_envelope_full(envelope, account, self.group_policy.as_ref())?;
        let Some(parsed) = parsed else {
            return Ok(None);
        };
        let msg = parsed.event.msg.clone();
        if self.inbox.push(msg.clone()) {
            self.events.push(parsed.event);
        }
        Ok(Some(msg))
    }

    /// Probe `/api/v1/check` for HTTP 200 and consume `/api/v1/events`
    /// as bounded SSE lines until closed. Reconnects with 2..60 s
    /// backoff and up to 20% jitter on probe failures, non-200
    /// responses, stream EOF, or read/idle errors.
    pub async fn run_sse_loop(self: &Arc<Self>) {
        if let Some(reason) = self.config.unavailable_reason() {
            eprintln!("hermes-agent gateway: signal sse unavailable: {reason}");
            self.close_queues();
            return;
        }
        let base_raw = self.config.resolved_base_url();
        let base_url = match lines::trusted_stream_url(&base_raw) {
            Ok(url) => url,
            Err(reason) => {
                eprintln!("hermes-agent gateway: signal sse refused: {reason}");
                self.close_queues();
                return;
            }
        };
        let account = self.config.resolved_account();
        let check_url = match build_endpoint_url(&base_url, &["api", "v1", "check"], &[]) {
            Ok(url) => url,
            Err(reason) => {
                eprintln!("hermes-agent gateway: signal sse refused: {reason}");
                self.close_queues();
                return;
            }
        };
        let events_url = match build_endpoint_url(
            &base_url,
            &["api", "v1", "events"],
            &[("account", account.as_str())],
        ) {
            Ok(url) => url,
            Err(reason) => {
                eprintln!("hermes-agent gateway: signal sse refused: {reason}");
                self.close_queues();
                return;
            }
        };

        let mut backoff = BACKOFF_INITIAL_SECS;
        let mut last_error: Option<String> = None;
        loop {
            if self.closed.load(Ordering::Relaxed) {
                break;
            }
            let outcome = self
                .sse_once(
                    check_url.as_str(),
                    events_url.as_str(),
                    &mut backoff,
                    &mut last_error,
                )
                .await;
            if self.closed.load(Ordering::Relaxed) {
                break;
            }
            if let Err(text) = outcome
                && last_error.as_deref() != Some(text.as_str())
            {
                eprintln!("hermes-agent gateway: signal sse error: {text}");
                last_error = Some(text);
            }
            let delay = backoff_delay(backoff);
            backoff = (backoff * 2.0).min(BACKOFF_MAX_SECS);
            tokio::time::sleep(delay).await;
        }
    }

    async fn sse_once(
        &self,
        check_url: &str,
        events_url: &str,
        backoff: &mut f64,
        last_error: &mut Option<String>,
    ) -> Result<(), String> {
        let check = self
            .transport
            .request(HttpRequest::new("GET", check_url))
            .await
            .map_err(|e| transport_error(PLATFORM, &e).to_string())?;
        if check.status != 200 {
            return Err(format!("/api/v1/check returned HTTP {}", check.status));
        }
        if self.closed.load(Ordering::Relaxed) {
            return Ok(());
        }
        let req = HttpRequest::new("GET", events_url).header("Accept", "text/event-stream");
        let mut stream = lines::open(req, SSE_IDLE_TIMEOUT, SSE_MAX_LINE_BYTES)
            .await
            .map_err(|e| transport_error(PLATFORM, &e).to_string())?;
        if stream.status() != 200 {
            return Err(format!("/api/v1/events returned HTTP {}", stream.status()));
        }
        *backoff = BACKOFF_INITIAL_SECS;
        *last_error = None;
        while !self.closed.load(Ordering::Relaxed) {
            match stream.next().await {
                Ok(Some(raw_line)) => {
                    let Ok(line) = std::str::from_utf8(&raw_line) else {
                        continue;
                    };
                    if line.is_empty() || line.starts_with(':') {
                        continue;
                    }
                    let Some(rest) = line.strip_prefix("data:") else {
                        continue;
                    };
                    let payload = rest.strip_prefix(' ').unwrap_or(rest).trim();
                    if payload.is_empty() {
                        continue;
                    }
                    let Ok(value) = serde_json::from_str::<Value>(payload) else {
                        continue;
                    };
                    let _ = self.ingest_envelope(&value);
                }
                Ok(None) => return Ok(()),
                Err(e) => return Err(transport_error(PLATFORM, &e).to_string()),
            }
        }
        Ok(())
    }

    fn close_queues(&self) {
        self.closed.store(true, Ordering::Relaxed);
        self.inbox.close();
        self.events.close();
    }

    fn rpc_url(&self) -> String {
        format!("{}/api/v1/rpc", self.config.resolved_base_url())
    }
}

#[async_trait::async_trait]
impl PlatformAdapter for SignalAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "signal adapter shut down".to_owned(),
            ));
        }
        if let Some(reason) = self.config.unavailable_reason() {
            return Err(AdapterError::Unavailable(reason));
        }
        if msg.text.trim().is_empty() {
            // Python returns success with no message id for empty content.
            return Ok(String::new());
        }
        let account = self.config.resolved_account();
        let params = build_send_params(&account, &msg.chat_id, &msg.text, &[]);
        let payload = build_rpc_request("send", params, None);
        let req = HttpRequest::new("POST", self.rpc_url()).json(&payload);
        let resp = self
            .transport
            .request(req)
            .await
            .map_err(|e| transport_error(PLATFORM, &e))?;
        let resp = ensure_success(PLATFORM, resp)?;
        let data: Value = resp
            .json_value()
            .map_err(|e| malformed(PLATFORM, format!("invalid JSON-RPC response: {e}")))?;
        if let Some(err) = data.get("error") {
            let detail = err
                .get("message")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| err.to_string());
            return Err(platform_error(PLATFORM, detail));
        }
        let result = data.get("result").cloned().unwrap_or(Value::Null);
        validate_send_result(&result).map_err(|d| platform_error(PLATFORM, d))?;
        let receipt = result
            .get("timestamp")
            .map(|t| t.to_string())
            .filter(|s| s != "null")
            .unwrap_or_else(now_millis_string);
        Ok(receipt)
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        self.inbox.pop()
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

    fn cfg() -> SignalConfig {
        SignalConfig {
            base_url: Some("http://sidecar.test".to_owned()),
            account: Some("+15550001111".to_owned()),
        }
    }

    fn outbound(chat: &str, text: &str) -> OutboundMessage {
        OutboundMessage {
            chat_id: chat.to_owned(),
            text: text.to_owned(),
            reply_to: None,
        }
    }

    #[tokio::test]
    async fn send_builds_rpc_envelope_and_returns_timestamp_receipt() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::json(
            200,
            &json!({"jsonrpc":"2.0","id":"x","result":{"timestamp": 1767000000000_i64, "results":[{"type":"SUCCESS"}]}}),
        )]));
        let adapter = SignalAdapter::new(fake.clone(), cfg());
        let receipt = adapter
            .send(&outbound("+15559992222", "hello"))
            .await
            .expect("send ok");
        assert_eq!(receipt, "1767000000000");
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].method, "POST");
        assert_eq!(reqs[0].url, "http://sidecar.test/api/v1/rpc");
        let body = reqs[0].body_json().expect("json body");
        assert_eq!(body["jsonrpc"], "2.0");
        assert_eq!(body["method"], "send");
        assert_eq!(body["params"]["account"], "+15550001111");
        assert_eq!(body["params"]["recipient"], json!(["+15559992222"]));
        assert_eq!(body["params"]["message"], "hello");
        assert!(body["id"].as_str().expect("id").starts_with("send_"));
    }

    #[tokio::test]
    async fn group_send_uses_group_id_key() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::json(200, &json!({"result": {"results":[{"type":"SUCCESS"}]}}))
        }));
        let adapter = SignalAdapter::new(fake.clone(), cfg());
        adapter
            .send(&outbound("group:abc123", "hi group"))
            .await
            .expect("ok");
        let body = fake.requests()[0].body_json().expect("json");
        assert_eq!(body["params"]["groupId"], "abc123");
        assert!(body["params"].get("recipient").is_none());
    }

    #[tokio::test]
    async fn rpc_error_and_result_failure_map_to_platform_error() {
        let fake = Arc::new(FakeTransport::from_responses(vec![
            HttpResponse::json(200, &json!({"error": {"message": "unknown recipient"}})),
            HttpResponse::json(
                200,
                &json!({"result": {"results":[{"type":"RATE_LIMITED"}]}}),
            ),
            HttpResponse::text(500, "sidecar exploded"),
        ]));
        let adapter = SignalAdapter::new(fake.clone(), cfg());
        let e1 = adapter
            .send(&outbound("+1555", "a"))
            .await
            .expect_err("rpc error");
        assert!(
            matches!(e1, AdapterError::Platform { .. })
                && e1.to_string().contains("unknown recipient")
        );
        let e2 = adapter
            .send(&outbound("+1555", "a"))
            .await
            .expect_err("result failure");
        assert!(e2.to_string().contains("RATE_LIMITED"));
        let e3 = adapter
            .send(&outbound("+1555", "a"))
            .await
            .expect_err("http 500");
        assert!(e3.to_string().contains("sidecar exploded"));
    }

    #[tokio::test]
    async fn unconfigured_adapter_is_unavailable_and_empty_text_is_noop() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = SignalAdapter::new(
            fake.clone(),
            SignalConfig {
                base_url: None,
                account: None,
            },
        );
        match adapter.send(&outbound("+1555", "hi")).await {
            Err(AdapterError::Unavailable(reason)) => {
                assert!(reason.contains("SIGNAL_SIDECAR_URL"))
            }
            other => panic!("expected Unavailable, got {other:?}"),
        }
        assert_eq!(fake.request_count(), 0);

        let ready = SignalAdapter::new(fake.clone(), cfg());
        let receipt = ready
            .send(&outbound("+1555", "   "))
            .await
            .expect("empty noop ok");
        assert_eq!(receipt, "");
        assert_eq!(fake.request_count(), 0);
    }

    #[test]
    fn parse_envelope_dm_group_and_filters() {
        let dm = parse_envelope(&json!({
            "envelope": {
                "sourceNumber": "+15559992222",
                "timestamp": 1767000000000_i64,
                "dataMessage": {"message": "hello signal"}
            }
        }))
        .expect("parse ok")
        .expect("dispatchable");
        assert_eq!(dm.platform, "signal");
        assert_eq!(dm.chat_id, "+15559992222");
        assert_eq!(dm.user_id, "+15559992222");
        assert_eq!(dm.text, "hello signal");
        assert_eq!(dm.message_id.as_deref(), Some("1767000000000"));
        assert_eq!(dm.timestamp, 1767000000.0);

        let group = parse_envelope(&json!({
            "sourceUuid": "uuid-1",
            "timestamp": 1767000001000_i64,
            "dataMessage": {"message": "group hi", "groupInfo": {"groupId": "g1"}}
        }))
        .expect("parse ok")
        .expect("dispatchable");
        assert_eq!(group.chat_id, "group:g1");
        assert_eq!(group.user_id, "uuid-1");

        // Contentless, story, senderless and non-object payloads never panic.
        assert!(
            parse_envelope(&json!({"envelope": {"sourceNumber":"+1","dataMessage":{}}}))
                .expect("ok")
                .is_none()
        );
        assert!(
            parse_envelope(
                &json!({"sourceNumber":"+1","storyMessage":{},"dataMessage":{"message":"x"}})
            )
            .expect("ok")
            .is_none()
        );
        assert!(
            parse_envelope(&json!({"dataMessage":{"message":"x"}}))
                .expect("ok")
                .is_none()
        );
        assert!(matches!(
            parse_envelope(&json!("just a string")),
            Err(AdapterError::Malformed { .. })
        ));
        assert!(matches!(
            parse_envelope(&Value::Null),
            Err(AdapterError::Malformed { .. })
        ));
    }

    #[test]
    fn parse_envelope_promotes_note_to_self() {
        let parsed = parse_envelope(&json!({
            "sourceNumber": "+15550001111",
            "syncMessage": {"sentMessage": {
                "destinationNumber": "+15550001111",
                "timestamp": 1767000002000_i64,
                "message": "note to self"
            }}
        }))
        .expect("parse ok")
        .expect("promoted");
        assert_eq!(parsed.text, "note to self");
        // Non-message sync payloads are dropped, not promoted.
        assert!(
            parse_envelope(&json!({"syncMessage": {"readMessages": []}}))
                .expect("ok")
                .is_none()
        );
    }

    #[tokio::test]
    async fn ingest_queues_for_next_inbound_and_shutdown_closes() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = SignalAdapter::new(fake, cfg());
        let queued = adapter
            .ingest_envelope(&json!({"sourceNumber":"+1555","dataMessage":{"message":"queued"}}))
            .expect("ingest ok");
        assert!(queued.is_some());
        let first = adapter.next_inbound().await.expect("one inbound");
        assert_eq!(first.text, "queued");
        assert!(adapter.next_inbound().await.is_none());
        adapter.shutdown().await;
        assert!(matches!(
            adapter.send(&outbound("+1555", "late")).await,
            Err(AdapterError::Unavailable(_))
        ));
    }

    #[test]
    fn validate_send_result_cases() {
        assert!(validate_send_result(&json!({"results":[{"type":"SUCCESS"}]})).is_ok());
        assert!(validate_send_result(&json!({})).is_ok());
        assert_eq!(
            validate_send_result(&json!({"results":[{"success":false,"failure":"nope"}]}))
                .expect_err("fail"),
            "nope"
        );
    }

    #[test]
    fn build_endpoint_url_encodes_account_and_keeps_base_path() {
        let base = lines::trusted_stream_url("https://signal.example/sidecar/").expect("valid url");
        let events =
            build_endpoint_url(&base, &["api", "v1", "events"], &[("account", "+15550100")])
                .expect("events url");
        assert_eq!(
            events.as_str(),
            "https://signal.example/sidecar/api/v1/events?account=%2B15550100"
        );
        let check = build_endpoint_url(&base, &["api", "v1", "check"], &[]).expect("check url");
        assert_eq!(
            check.as_str(),
            "https://signal.example/sidecar/api/v1/check"
        );
    }

    #[test]
    fn parse_envelope_account_scope_and_self_echo_rules() {
        let account = Some("+15550100");
        // Wrong top-level or inner account is dropped.
        assert!(
            parse_envelope_full(
                &json!({
                    "account": "+15559999",
                    "envelope": {"sourceNumber": "+15550101", "dataMessage": {"message": "hi"}}
                }),
                account,
                None,
            )
            .expect("ok")
            .is_none()
        );
        // Note-to-Self preserved.
        let note = parse_envelope_full(
            &json!({
                "envelope": {
                    "sourceNumber": "+15550100",
                    "syncMessage": {"sentMessage": {
                        "destinationNumber": "+15550100",
                        "timestamp": 1000,
                        "message": "self note"
                    }}
                }
            }),
            account,
            None,
        )
        .expect("ok")
        .expect("note kept");
        assert_eq!(note.event.msg.text, "self note");
        assert_eq!(note.event.event_id, "+15550100:1000");

        // Self sync message to another recipient or group is dropped.
        assert!(
            parse_envelope_full(
                &json!({
                    "envelope": {
                        "sourceNumber": "+15550100",
                        "syncMessage": {"sentMessage": {
                            "destinationNumber": "+15550101",
                            "message": "echo"
                        }}
                    }
                }),
                account,
                None,
            )
            .expect("ok")
            .is_none()
        );
        assert!(
            parse_envelope_full(
                &json!({
                    "envelope": {
                        "sourceNumber": "+15550100",
                        "syncMessage": {"sentMessage": {
                            "destinationNumber": "+15550100",
                            "groupInfo": {"groupId": "g1"},
                            "message": "group echo"
                        }}
                    }
                }),
                account,
                None,
            )
            .expect("ok")
            .is_none()
        );
        // Non-sync echo from self to another destination or group is dropped.
        assert!(
            parse_envelope_full(
                &json!({
                    "envelope": {
                        "sourceNumber": "+15550100",
                        "dataMessage": {"destinationNumber": "+15550101", "message": "echo"}
                    }
                }),
                account,
                None,
            )
            .expect("ok")
            .is_none()
        );
        assert!(
            parse_envelope_full(
                &json!({
                    "envelope": {
                        "sourceNumber": "+15550100",
                        "dataMessage": {"groupInfo": {"groupId": "g1"}, "message": "echo"}
                    }
                }),
                account,
                None,
            )
            .expect("ok")
            .is_none()
        );
    }

    #[tokio::test]
    async fn group_policy_filters_senders_and_sets_mention_addressed() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let cfg = SignalConfig {
            base_url: Some("http://127.0.0.1:8080".to_owned()),
            account: Some("+15550100".to_owned()),
        };

        // Empty group_allow_from disables groups.
        let no_groups = SignalAdapter::new(fake.clone(), cfg.clone()).with_group_policy(
            HashSet::new(),
            false,
            true,
        );
        assert!(
            no_groups
                .ingest_envelope(&json!({
                    "envelope": {
                        "sourceNumber": "+15550101",
                        "dataMessage": {
                            "message": "hi",
                            "timestamp": 1000,
                            "groupInfo": {"groupId": "g1"}
                        }
                    }
                }))
                .expect("ok")
                .is_none()
        );

        // Allowed sender, require_mention=true.
        let mut allowed = HashSet::new();
        allowed.insert("+15550101".to_owned());
        let adapter = SignalAdapter::new(fake, cfg).with_group_policy(allowed, true, true);
        assert!(
            adapter
                .ingest_envelope(&json!({
                    "envelope": {
                        "sourceNumber": "+15559999",
                        "dataMessage": {
                            "message": "blocked",
                            "timestamp": 1000,
                            "groupInfo": {"groupId": "g1"}
                        }
                    }
                }))
                .expect("ok")
                .is_none()
        );
        assert!(
            adapter
                .ingest_envelope(&json!({
                    "envelope": {
                        "sourceNumber": "+15550101",
                        "dataMessage": {
                            "message": "unmentioned",
                            "timestamp": 1001,
                            "groupInfo": {"groupId": "g1"}
                        }
                    }
                }))
                .expect("ok")
                .is_some()
        );
        assert!(
            adapter
                .ingest_envelope(&json!({
                    "envelope": {
                        "sourceNumber": "+15550101",
                        "dataMessage": {
                            "message": "mentioned",
                            "timestamp": 1002,
                            "groupInfo": {"groupId": "g1"},
                            "mentions": [{"number": "+15550100"}]
                        }
                    }
                }))
                .expect("ok")
                .is_some()
        );
        let first = adapter.next_event().await.expect("first event");
        assert_eq!(first.route.kind, Kind::Group);
        assert_eq!(first.route.chat, "group:g1");
        assert_eq!(first.event_id, "+15550101:1001");
        assert!(!first.addressed);

        let second = adapter.next_event().await.expect("second event");
        assert_eq!(second.route.kind, Kind::Group);
        assert_eq!(second.event_id, "+15550101:1002");
        assert!(second.addressed);
    }

    #[test]
    fn backoff_delay_stays_within_bounds_and_jitter() {
        let low = backoff_delay(0.1);
        assert!(low >= Duration::from_secs(2) && low <= Duration::from_secs_f64(2.4));
        let high = backoff_delay(120.0);
        assert!(high >= Duration::from_secs(60) && high <= Duration::from_secs_f64(72.0));
    }
}
