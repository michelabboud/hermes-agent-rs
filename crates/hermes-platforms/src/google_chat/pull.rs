//! Google Cloud Pub/Sub REST pull worker for Google Chat (Plan 03 P03-05a).
//!
//! Uses `POST {api_base}/v1/{subscription}:pull`, `:acknowledge`, and
//! `:modifyAckDeadline` over the shared [`HttpTransport`] seam with OAuth2
//! bearer tokens from [`auth::ServiceAccountTokens`].
//!
//! Delivery guarantees:
//! - Malformed or ignored (membership, widget, card, bot, non-MESSAGE)
//!   deliveries are acknowledged immediately to prevent poison replay.
//! - Valid text events are enqueued into a bounded queue and their ack IDs
//!   stay tracked until Plan 01 calls `settled(event_id, accepted)`:
//!   - `accepted == true` -> `:acknowledge` (including duplicate ack IDs
//!     collected for the same in-flight `event_id`).
//!   - `accepted == false` -> `:modifyAckDeadline` with
//!     `ackDeadlineSeconds: 0` so Pub/Sub retries cleanly.
//! - Already-accepted event IDs are deduplicated and acknowledged immediately
//!   without starting a second turn.
//! - Shutdown/quiesce stops polling, closes the queue, and drops unsettled
//!   ack IDs without acknowledging them so Pub/Sub redelivers.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hermes_gateway::AdapterError;
use hermes_gateway::messaging::Event;
use serde_json::{Value, json};
use tokio::sync::{Mutex as AsyncMutex, Notify, mpsc, watch};

use crate::common::intake::stable_event_id;
use crate::common::{bearer_header, trim_base_url};
use crate::transport::{HttpRequest, HttpResponse, HttpTransport};

use super::{auth, parse_pubsub_push_event};

/// Default Pub/Sub REST API origin.
pub const PUBSUB_API_BASE: &str = "https://pubsub.googleapis.com";
/// Maximum messages requested per `:pull` call.
pub const MAX_PULL_MESSAGES: usize = 10;
/// Maximum total in-flight ack IDs tracked simultaneously (including duplicates).
pub const MAX_IN_FLIGHT_ACKS: usize = 20;
/// Bounded event queue capacity between the pull worker and `next_event`.
pub const PULL_QUEUE_CAPACITY: usize = 20;
/// Default per-request HTTP timeout for Pub/Sub REST calls.
pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(15);
/// Default delay before re-polling after an empty `:pull` response.
pub const DEFAULT_EMPTY_POLL_INTERVAL: Duration = Duration::from_secs(1);
/// Default initial backoff after 429/5xx/transport errors.
pub const INITIAL_BACKOFF: Duration = Duration::from_secs(1);
/// Default maximum backoff after consecutive errors.
pub const MAX_BACKOFF: Duration = Duration::from_secs(30);
/// Default wait when no free in-flight slots remain.
pub const DEFAULT_IDLE_WAIT: Duration = Duration::from_millis(50);

const DEDUP_CAPACITY: usize = 5000;
const SETTLEMENT_QUEUE_CAPACITY: usize = 64;

const ERR_SUBSCRIPTION_FORMAT: &str = "GOOGLE_CHAT_SUBSCRIPTION_NAME must match 'projects/<project>/subscriptions/<sub>' with URL-safe path segments.";
const ERR_PROJECT_MISMATCH: &str = "project_id in GOOGLE_CHAT_PROJECT_ID does not match the project embedded in GOOGLE_CHAT_SUBSCRIPTION_NAME.";

/// Validate that `subscription` matches `projects/<project>/subscriptions/<sub>`
/// with URL-safe path segments (`[A-Za-z0-9._~%-]+`, no empty segments, no `.`
/// or `..`, no encoded slashes/backslashes/dots) and matches `project_id` when
/// provided. Returns `(project, normalized_subscription)`.
pub fn validate_subscription(
    subscription: &str,
    project_id: Option<&str>,
) -> Result<(String, String), &'static str> {
    let trimmed = subscription.trim();
    let mut parts = trimmed.split('/');
    let (Some("projects"), Some(project), Some("subscriptions"), Some(sub), None) = (
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
    ) else {
        return Err(ERR_SUBSCRIPTION_FORMAT);
    };
    if !is_url_safe_segment(project) || !is_url_safe_segment(sub) {
        return Err(ERR_SUBSCRIPTION_FORMAT);
    }
    if let Some(expected) = project_id.map(str::trim).filter(|s| !s.is_empty())
        && project != expected
    {
        return Err(ERR_PROJECT_MISMATCH);
    }
    Ok((project.to_owned(), trimmed.to_owned()))
}

fn is_url_safe_segment(segment: &str) -> bool {
    if segment.is_empty() || segment == "." || segment.contains("..") {
        return false;
    }
    if !segment
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'~' | b'%' | b'-'))
    {
        return false;
    }
    let lower = segment.to_ascii_lowercase();
    !lower.contains("%2f") && !lower.contains("%5c") && !lower.contains("%2e")
}

#[derive(Clone)]
enum PullAuth {
    ServiceAccount(Arc<auth::ServiceAccountTokens>),
    #[cfg(test)]
    Static(String),
}

/// Configuration for the Google Pub/Sub REST pull worker.
#[derive(Clone)]
pub struct PullConfig {
    /// Validated `projects/<project>/subscriptions/<sub>` path.
    pub subscription: String,
    /// Pub/Sub API origin (defaults to [`PUBSUB_API_BASE`]).
    pub api_base: String,
    auth: PullAuth,
    /// Delay after an empty `:pull` response.
    pub empty_poll_interval: Duration,
    /// Per-request timeout for `:pull`, `:acknowledge`, and `:modifyAckDeadline`.
    pub request_timeout: Duration,
    /// Initial retry backoff after errors (429/5xx/transport/token).
    pub initial_backoff: Duration,
    /// Maximum retry backoff cap.
    pub max_backoff: Duration,
    /// Wait interval when all in-flight ack or queue slots are occupied.
    pub idle_wait: Duration,
}

impl PullConfig {
    /// Build a production pull configuration backed by [`auth::ServiceAccountTokens`].
    pub fn new(subscription: impl Into<String>, tokens: Arc<auth::ServiceAccountTokens>) -> Self {
        Self {
            subscription: subscription.into(),
            api_base: PUBSUB_API_BASE.to_owned(),
            auth: PullAuth::ServiceAccount(tokens),
            empty_poll_interval: DEFAULT_EMPTY_POLL_INTERVAL,
            request_timeout: REQUEST_TIMEOUT,
            initial_backoff: INITIAL_BACKOFF,
            max_backoff: MAX_BACKOFF,
            idle_wait: DEFAULT_IDLE_WAIT,
        }
    }

    /// Build an offline unit-test configuration with a static bearer token.
    #[cfg(test)]
    pub(crate) fn with_static_token(
        subscription: impl Into<String>,
        token: impl Into<String>,
    ) -> Self {
        Self {
            subscription: subscription.into(),
            api_base: PUBSUB_API_BASE.to_owned(),
            auth: PullAuth::Static(token.into()),
            empty_poll_interval: DEFAULT_EMPTY_POLL_INTERVAL,
            request_timeout: REQUEST_TIMEOUT,
            initial_backoff: INITIAL_BACKOFF,
            max_backoff: MAX_BACKOFF,
            idle_wait: DEFAULT_IDLE_WAIT,
        }
    }

    /// Override the Pub/Sub API origin (used by offline tests).
    pub fn with_api_base(mut self, api_base: impl Into<String>) -> Self {
        self.api_base = api_base.into();
        self
    }

    /// Override the delay after an empty `:pull` response.
    pub fn with_empty_poll_interval(mut self, interval: Duration) -> Self {
        self.empty_poll_interval = interval;
        self
    }

    /// Override the exponential backoff bounds.
    pub fn with_backoff(mut self, initial: Duration, max: Duration) -> Self {
        self.initial_backoff = initial;
        self.max_backoff = max;
        self
    }

    /// Override the per-request HTTP timeout.
    pub fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = timeout;
        self
    }

    /// Override the idle wait when no free slots remain.
    pub fn with_idle_wait(mut self, wait: Duration) -> Self {
        self.idle_wait = wait;
        self
    }

    async fn bearer_token(&self) -> Result<String, AdapterError> {
        match &self.auth {
            PullAuth::ServiceAccount(tokens) => tokens.access_token().await,
            #[cfg(test)]
            PullAuth::Static(token) => Ok(token.clone()),
        }
    }
}

#[derive(Debug)]
struct Settlement {
    ack_ids: Vec<String>,
    accepted: bool,
}

struct InnerState {
    tx: Option<mpsc::Sender<Event>>,
    settlement_tx: Option<mpsc::Sender<Settlement>>,
    in_flight: HashMap<String, Vec<String>>,
    seen_ids: VecDeque<String>,
    closed: bool,
}

impl InnerState {
    fn in_flight_ack_count(&self) -> usize {
        self.in_flight.values().map(Vec::len).sum()
    }

    fn is_seen(&self, id: &str) -> bool {
        !id.is_empty() && self.seen_ids.iter().any(|existing| existing == id)
    }

    fn record_seen(&mut self, id: &str) {
        if id.is_empty() || self.is_seen(id) {
            return;
        }
        self.seen_ids.push_back(id.to_owned());
        while self.seen_ids.len() > DEDUP_CAPACITY {
            self.seen_ids.pop_front();
        }
    }
}

enum AdmitOutcome {
    Enqueued,
    DuplicateInFlight,
    AlreadyAccepted(String),
    AtCapacity,
    Closed,
}

/// Shared pull queue and in-flight ack tracker connecting [`run_pull_loop`]
/// with `GoogleChatAdapter`.
pub struct PullState {
    inner: Mutex<InnerState>,
    rx: AsyncMutex<mpsc::Receiver<Event>>,
    settlement_rx: Mutex<Option<mpsc::Receiver<Settlement>>>,
    shutdown_tx: watch::Sender<bool>,
    slot_notify: Notify,
}

impl PullState {
    /// Create an open pull state with bounded event and settlement queues.
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel(PULL_QUEUE_CAPACITY);
        let (settlement_tx, settlement_rx) = mpsc::channel(SETTLEMENT_QUEUE_CAPACITY);
        let (shutdown_tx, _shutdown_rx) = watch::channel(false);
        Self {
            inner: Mutex::new(InnerState {
                tx: Some(tx),
                settlement_tx: Some(settlement_tx),
                in_flight: HashMap::new(),
                seen_ids: VecDeque::new(),
                closed: false,
            }),
            rx: AsyncMutex::new(rx),
            settlement_rx: Mutex::new(Some(settlement_rx)),
            shutdown_tx,
            slot_notify: Notify::new(),
        }
    }

    /// Receive the next queued event, or `None` once closed.
    pub async fn next(&self) -> Option<Event> {
        if self.is_closed() {
            return None;
        }
        let mut rx = self.rx.lock().await;
        let event = rx.recv().await?;
        if self.is_closed() {
            return None;
        }
        Some(event)
    }

    /// Record Plan 01's durable acceptance verdict for `event_id` and queue
    /// the corresponding `:acknowledge` (`accepted == true`) or
    /// `:modifyAckDeadline` 0 (`accepted == false`).
    pub fn settled(&self, event_id: &str, accepted: bool) {
        let (ack_ids, tx) = {
            let mut inner = self.inner.lock().expect("pull state lock");
            if inner.closed {
                return;
            }
            let Some(ack_ids) = inner.in_flight.remove(event_id) else {
                return;
            };
            if accepted {
                inner.record_seen(event_id);
            }
            (ack_ids, inner.settlement_tx.clone())
        };
        self.slot_notify.notify_one();
        if let Some(tx) = tx
            && !ack_ids.is_empty()
        {
            let _ = tx.try_send(Settlement { ack_ids, accepted });
        }
    }

    /// Stop polling, close the event queue, and drop unsettled ack IDs
    /// without acknowledging them so Pub/Sub redelivers. Idempotent.
    pub fn close(&self) {
        {
            let mut inner = self.inner.lock().expect("pull state lock");
            if inner.closed {
                return;
            }
            inner.closed = true;
            inner.tx = None;
            inner.settlement_tx = None;
            inner.in_flight.clear();
        }
        self.shutdown_tx.send_replace(true);
        self.slot_notify.notify_waiters();
    }

    /// Whether the pull state has been closed.
    pub fn is_closed(&self) -> bool {
        self.inner.lock().expect("pull state lock").closed
    }

    /// Total in-flight ack IDs (including duplicates across tracked events).
    pub fn in_flight_acks(&self) -> usize {
        self.inner
            .lock()
            .expect("pull state lock")
            .in_flight_ack_count()
    }

    /// Number of distinct events currently awaiting settlement.
    pub fn in_flight_events(&self) -> usize {
        self.inner.lock().expect("pull state lock").in_flight.len()
    }

    fn free_slots(&self) -> usize {
        let inner = self.inner.lock().expect("pull state lock");
        if inner.closed {
            return 0;
        }
        let ack_free = MAX_IN_FLIGHT_ACKS.saturating_sub(inner.in_flight_ack_count());
        let queue_free = inner.tx.as_ref().map_or(0, mpsc::Sender::capacity);
        ack_free.min(queue_free).min(MAX_PULL_MESSAGES)
    }

    fn take_settlement_rx(&self) -> Option<mpsc::Receiver<Settlement>> {
        self.settlement_rx.lock().expect("pull state lock").take()
    }

    fn subscribe_shutdown(&self) -> watch::Receiver<bool> {
        self.shutdown_tx.subscribe()
    }

    fn admit_or_track(&self, event: Event, ack_id: String) -> AdmitOutcome {
        let mut inner = self.inner.lock().expect("pull state lock");
        if inner.closed {
            return AdmitOutcome::Closed;
        }
        if inner.is_seen(&event.event_id) {
            return AdmitOutcome::AlreadyAccepted(ack_id);
        }
        let current_acks = inner.in_flight_ack_count();
        if inner.in_flight.contains_key(&event.event_id) {
            if let Some(ids) = inner.in_flight.get_mut(&event.event_id)
                && !ids.contains(&ack_id)
                && current_acks < MAX_IN_FLIGHT_ACKS
            {
                ids.push(ack_id);
            }
            return AdmitOutcome::DuplicateInFlight;
        }
        if current_acks >= MAX_IN_FLIGHT_ACKS {
            return AdmitOutcome::AtCapacity;
        }
        let Some(tx) = inner.tx.clone() else {
            return AdmitOutcome::Closed;
        };
        let permit = match tx.try_reserve() {
            Ok(permit) => permit,
            Err(mpsc::error::TrySendError::Full(())) => return AdmitOutcome::AtCapacity,
            Err(mpsc::error::TrySendError::Closed(())) => return AdmitOutcome::Closed,
        };
        inner
            .in_flight
            .entry(event.event_id.clone())
            .or_default()
            .push(ack_id);
        permit.send(event);
        AdmitOutcome::Enqueued
    }
}

impl Default for PullState {
    fn default() -> Self {
        Self::new()
    }
}

/// Handle owning a shared [`PullState`] for attaching to `GoogleChatAdapter`
/// and passing to [`run_pull_loop`].
#[derive(Clone)]
pub struct PullHandle {
    state: Arc<PullState>,
}

impl PullHandle {
    /// Allocate a new [`PullHandle`] and underlying [`PullState`].
    pub fn new() -> Self {
        Self {
            state: Arc::new(PullState::new()),
        }
    }

    /// Clone the shared [`PullState`].
    pub fn state(&self) -> Arc<PullState> {
        Arc::clone(&self.state)
    }

    /// Signal shutdown/quiesce without acknowledging unsettled ack IDs.
    pub fn close(&self) {
        self.state.close();
    }

    /// Whether the pull state has been closed.
    pub fn is_closed(&self) -> bool {
        self.state.is_closed()
    }

    /// Total in-flight ack IDs awaiting settlement.
    pub fn in_flight_acks(&self) -> usize {
        self.state.in_flight_acks()
    }

    /// Distinct in-flight events awaiting settlement.
    pub fn in_flight_events(&self) -> usize {
        self.state.in_flight_events()
    }
}

impl Default for PullHandle {
    fn default() -> Self {
        Self::new()
    }
}

fn endpoint_url(api_base: &str, subscription: &str, action: &str) -> String {
    format!("{}/v1/{subscription}:{action}", trim_base_url(api_base))
}

fn next_backoff(current: Duration, max: Duration) -> Duration {
    current.saturating_mul(2).min(max)
}

async fn post_json(
    http: &Arc<dyn HttpTransport>,
    url: &str,
    token: &str,
    body: &Value,
    timeout: Duration,
) -> Option<HttpResponse> {
    let req = HttpRequest::new("POST", url)
        .header("Authorization", bearer_header(token))
        .json(body);
    match tokio::time::timeout(timeout, http.request(req)).await {
        Ok(Ok(resp)) => Some(resp),
        Ok(Err(_)) | Err(_) => None,
    }
}

async fn acknowledge_ids(config: &PullConfig, http: &Arc<dyn HttpTransport>, ack_ids: &[String]) {
    if ack_ids.is_empty() {
        return;
    }
    let Ok(token) = config.bearer_token().await else {
        return;
    };
    let url = endpoint_url(&config.api_base, &config.subscription, "acknowledge");
    let body = json!({ "ackIds": ack_ids });
    let _ = post_json(http, &url, &token, &body, config.request_timeout).await;
}

async fn modify_ack_deadline(
    config: &PullConfig,
    http: &Arc<dyn HttpTransport>,
    ack_ids: &[String],
    deadline_seconds: u64,
) {
    if ack_ids.is_empty() {
        return;
    }
    let Ok(token) = config.bearer_token().await else {
        return;
    };
    let url = endpoint_url(&config.api_base, &config.subscription, "modifyAckDeadline");
    let body = json!({
        "ackIds": ack_ids,
        "ackDeadlineSeconds": deadline_seconds,
    });
    let _ = post_json(http, &url, &token, &body, config.request_timeout).await;
}

fn fallback_event_id(entry: &Value) -> String {
    if let Some(id) = entry
        .get("message")
        .and_then(|m| m.get("messageId"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return format!("pubsub:{id}");
    }
    let data = entry
        .get("message")
        .and_then(|m| m.get("data"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .as_bytes();
    stable_event_id(data, 0)
}

fn classify_and_enqueue(messages: &[Value], state: &PullState) -> (Vec<String>, bool) {
    let mut immediate_acks = Vec::new();
    let mut closed = false;
    for entry in messages {
        let ack_id = entry
            .get("ackId")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        match parse_pubsub_push_event(entry) {
            Err(_) | Ok(None) => {
                // Malformed or ignored (membership/widget/card/bot/non-MESSAGE):
                // ack immediately to prevent poison replay.
                if let Some(id) = ack_id
                    && !immediate_acks.contains(&id)
                {
                    immediate_acks.push(id);
                }
            }
            Ok(Some(mut event)) => {
                let Some(ack_id) = ack_id else {
                    continue;
                };
                if event.event_id.trim().is_empty() {
                    event.event_id = fallback_event_id(entry);
                }
                match state.admit_or_track(event, ack_id) {
                    AdmitOutcome::Enqueued | AdmitOutcome::DuplicateInFlight => {}
                    AdmitOutcome::AlreadyAccepted(id) => {
                        if !immediate_acks.contains(&id) {
                            immediate_acks.push(id);
                        }
                    }
                    AdmitOutcome::AtCapacity => {
                        // Leave unacked so Pub/Sub redelivers when capacity frees up.
                    }
                    AdmitOutcome::Closed => {
                        closed = true;
                        break;
                    }
                }
            }
        }
    }
    (immediate_acks, closed)
}

async fn sleep_or_shutdown(duration: Duration, shutdown: &mut watch::Receiver<bool>) -> bool {
    if *shutdown.borrow() {
        return true;
    }
    tokio::select! {
        () = tokio::time::sleep(duration) => *shutdown.borrow(),
        res = shutdown.changed() => res.is_err() || *shutdown.borrow(),
    }
}

async fn wait_for_slot_or_shutdown(
    duration: Duration,
    slot_notify: &Notify,
    shutdown: &mut watch::Receiver<bool>,
) -> bool {
    if *shutdown.borrow() {
        return true;
    }
    let notified = slot_notify.notified();
    tokio::select! {
        () = notified => *shutdown.borrow(),
        () = tokio::time::sleep(duration) => *shutdown.borrow(),
        res = shutdown.changed() => res.is_err() || *shutdown.borrow(),
    }
}

async fn poll_loop(
    config: &PullConfig,
    http: &Arc<dyn HttpTransport>,
    state: &Arc<PullState>,
    mut shutdown: watch::Receiver<bool>,
) {
    let pull_url = endpoint_url(&config.api_base, &config.subscription, "pull");
    let mut backoff = config.initial_backoff.min(config.max_backoff);

    while !*shutdown.borrow() && !state.is_closed() {
        let free = state.free_slots();
        if free == 0 {
            if wait_for_slot_or_shutdown(config.idle_wait, &state.slot_notify, &mut shutdown).await
            {
                break;
            }
            continue;
        }

        let Ok(token) = config.bearer_token().await else {
            if sleep_or_shutdown(backoff, &mut shutdown).await {
                break;
            }
            backoff = next_backoff(backoff, config.max_backoff);
            continue;
        };

        let body = json!({ "maxMessages": free });
        let Some(resp) = post_json(http, &pull_url, &token, &body, config.request_timeout).await
        else {
            if sleep_or_shutdown(backoff, &mut shutdown).await {
                break;
            }
            backoff = next_backoff(backoff, config.max_backoff);
            continue;
        };

        if !(200..300).contains(&resp.status) {
            if sleep_or_shutdown(backoff, &mut shutdown).await {
                break;
            }
            backoff = next_backoff(backoff, config.max_backoff);
            continue;
        }

        let Ok(payload) = serde_json::from_slice::<Value>(&resp.body) else {
            if sleep_or_shutdown(backoff, &mut shutdown).await {
                break;
            }
            backoff = next_backoff(backoff, config.max_backoff);
            continue;
        };
        if !payload.is_object() {
            if sleep_or_shutdown(backoff, &mut shutdown).await {
                break;
            }
            backoff = next_backoff(backoff, config.max_backoff);
            continue;
        }

        backoff = config.initial_backoff.min(config.max_backoff);
        let Some(messages) = payload
            .get("receivedMessages")
            .and_then(Value::as_array)
            .filter(|m| !m.is_empty())
        else {
            if sleep_or_shutdown(config.empty_poll_interval, &mut shutdown).await {
                break;
            }
            continue;
        };

        let (immediate_acks, was_closed) = classify_and_enqueue(messages, state);
        if was_closed || *shutdown.borrow() || state.is_closed() {
            break;
        }
        if !immediate_acks.is_empty() {
            acknowledge_ids(config, http, &immediate_acks).await;
        }
    }
}

async fn settlement_loop(
    config: &PullConfig,
    http: &Arc<dyn HttpTransport>,
    state: &Arc<PullState>,
    mut settlement_rx: mpsc::Receiver<Settlement>,
    mut shutdown: watch::Receiver<bool>,
) {
    loop {
        let item = tokio::select! {
            biased;
            res = shutdown.changed() => {
                if res.is_err() || *shutdown.borrow() {
                    break;
                }
                continue;
            }
            maybe = settlement_rx.recv() => maybe,
        };
        let Some(settlement) = item else {
            break;
        };
        if *shutdown.borrow() || state.is_closed() {
            break;
        }
        if settlement.accepted {
            acknowledge_ids(config, http, &settlement.ack_ids).await;
        } else {
            modify_ack_deadline(config, http, &settlement.ack_ids, 0).await;
        }
    }
}

/// Run the Pub/Sub REST pull loop and concurrent settlement dispatcher until
/// `state.close()` is called or this future is aborted. On invalid
/// subscription configuration, closes `state` immediately and returns.
pub async fn run_pull_loop(
    mut config: PullConfig,
    http: Arc<dyn HttpTransport>,
    state: Arc<PullState>,
) {
    let Ok((_, normalized_sub)) = validate_subscription(&config.subscription, None) else {
        state.close();
        return;
    };
    config.subscription = normalized_sub;

    let Some(settlement_rx) = state.take_settlement_rx() else {
        state.close();
        return;
    };

    let mut shutdown_top = state.subscribe_shutdown();
    if *shutdown_top.borrow() || state.is_closed() {
        state.close();
        return;
    }
    let poll_shutdown = state.subscribe_shutdown();
    let settle_shutdown = state.subscribe_shutdown();

    tokio::select! {
        _ = shutdown_top.wait_for(|closed| *closed) => {}
        () = async {
            let poll = poll_loop(&config, &http, &state, poll_shutdown);
            let settle = settlement_loop(&config, &http, &state, settlement_rx, settle_shutdown);
            tokio::join!(poll, settle);
        } => {}
    }
    state.close();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::google_chat::{GoogleChatAdapter, GoogleChatConfig};
    use crate::transport::FakeTransport;
    use base64::Engine as _;
    use hermes_gateway::{Kind, PlatformAdapter};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const SUB: &str = "projects/proj-1/subscriptions/sub-1";
    const API_BASE: &str = "http://pubsub.test";

    fn push_entry(ack_id: &str, ce_type: &str, payload: &Value) -> Value {
        let data = base64::engine::general_purpose::STANDARD
            .encode(serde_json::to_vec(payload).expect("payload json"));
        json!({
            "ackId": ack_id,
            "message": {
                "data": data,
                "attributes": { "ce-type": ce_type }
            }
        })
    }

    fn text_payload(name: &str, text: &str) -> Value {
        json!({
            "type": "MESSAGE",
            "space": { "name": "spaces/AAA", "type": "DM" },
            "message": {
                "name": name,
                "sender": { "name": "users/1", "email": "ada@test.dev", "type": "HUMAN" },
                "text": text,
                "thread": { "name": "spaces/AAA/threads/t1" }
            }
        })
    }

    async fn wait_until<F>(mut cond: F, description: &str)
    where
        F: FnMut() -> bool,
    {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !cond() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for: {description}"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[test]
    fn validate_subscription_checks_format_segments_and_project() {
        assert_eq!(
            validate_subscription(
                "projects/my-proj.1/subscriptions/sub_2~a%2Db",
                Some("my-proj.1")
            ),
            Ok((
                "my-proj.1".to_owned(),
                "projects/my-proj.1/subscriptions/sub_2~a%2Db".to_owned()
            ))
        );
        assert_eq!(
            validate_subscription("projects/proj-1/subscriptions/sub-1", None),
            Ok((
                "proj-1".to_owned(),
                "projects/proj-1/subscriptions/sub-1".to_owned()
            ))
        );
        assert_eq!(
            validate_subscription("projects/proj-1/subscriptions/sub-1", Some("other")),
            Err(ERR_PROJECT_MISMATCH)
        );
        for bad in [
            "",
            "not-a-sub",
            "projects/p/subscriptions/",
            "projects//subscriptions/s",
            "projects/p/subscriptions/s/extra",
            "projects/p/subscriptions/s/",
            "projects/../subscriptions/s",
            "projects/p/subscriptions/.",
            "projects/a..b/subscriptions/s",
            "projects/p/subscriptions/a%2Fb",
            "projects/p/subscriptions/a%5Cb",
            "projects/p/subscriptions/a%2e%2e",
            "projects/p/subscriptions/s?x=1",
            "projects/p/subscriptions/s#f",
            "projects/p/subscriptions/s:pull",
            "projects/p/subscriptions/s 1",
        ] {
            assert!(
                validate_subscription(bad, None).is_err(),
                "{bad:?} must be rejected"
            );
        }
    }

    #[tokio::test]
    async fn pull_acks_durable_acceptance_only() {
        let batches: Arc<Mutex<VecDeque<Value>>> = Arc::new(Mutex::new(VecDeque::new()));
        let acked: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        type NackLog = Arc<Mutex<Vec<(Vec<String>, u64)>>>;
        let nacked: NackLog = Arc::new(Mutex::new(Vec::new()));
        let pull_calls = Arc::new(AtomicUsize::new(0));

        let b_handler = Arc::clone(&batches);
        let a_handler = Arc::clone(&acked);
        let n_handler = Arc::clone(&nacked);
        let p_handler = Arc::clone(&pull_calls);
        let expected_auth = ["Bea", "rer test-pull-tok"].concat();

        let fake = Arc::new(FakeTransport::with_handler(move |req| {
            assert_eq!(req.method, "POST");
            assert_eq!(
                req.header_value("authorization"),
                Some(expected_auth.as_str())
            );
            if req.url.ends_with(":pull") {
                p_handler.fetch_add(1, Ordering::SeqCst);
                let body = req.body_json().expect("pull body json");
                let max = body["maxMessages"].as_u64().expect("maxMessages int");
                assert!((1..=MAX_PULL_MESSAGES as u64).contains(&max));
                let next = b_handler
                    .lock()
                    .expect("batches lock")
                    .pop_front()
                    .unwrap_or_else(|| json!({ "receivedMessages": [] }));
                HttpResponse::json(200, &next)
            } else if req.url.ends_with(":acknowledge") {
                let body = req.body_json().expect("ack body json");
                let ids: Vec<String> = body["ackIds"]
                    .as_array()
                    .expect("ackIds array")
                    .iter()
                    .filter_map(Value::as_str)
                    .map(ToOwned::to_owned)
                    .collect();
                a_handler.lock().expect("acked lock").extend(ids);
                HttpResponse::json(200, &json!({}))
            } else if req.url.ends_with(":modifyAckDeadline") {
                let body = req.body_json().expect("nack body json");
                let ids: Vec<String> = body["ackIds"]
                    .as_array()
                    .expect("ackIds array")
                    .iter()
                    .filter_map(Value::as_str)
                    .map(ToOwned::to_owned)
                    .collect();
                let deadline = body["ackDeadlineSeconds"].as_u64().expect("deadline int");
                n_handler.lock().expect("nacked lock").push((ids, deadline));
                HttpResponse::json(200, &json!({}))
            } else {
                panic!("unexpected url: {}", req.url);
            }
        }));

        let handle = PullHandle::new();
        let adapter = GoogleChatAdapter::new(fake.clone(), GoogleChatConfig::default())
            .with_pull(handle.state());
        let cfg = PullConfig::with_static_token(SUB, "test-pull-tok")
            .with_api_base(API_BASE)
            .with_empty_poll_interval(Duration::from_millis(20))
            .with_backoff(Duration::from_millis(20), Duration::from_millis(100))
            .with_idle_wait(Duration::from_millis(20));

        // Batch 1: ignored membership event + valid text event.
        batches.lock().expect("batches").push_back(json!({
            "receivedMessages": [
                push_entry(
                    "ack-mem",
                    "google.workspace.chat.membership.created.v1",
                    &text_payload("spaces/AAA/messages/mem1", "joined")
                ),
                push_entry(
                    "ack-txt-1",
                    "google.workspace.chat.message.created.v1",
                    &text_payload("spaces/AAA/messages/m1", "hello")
                ),
            ]
        }));

        let http: Arc<dyn HttpTransport> = fake.clone();
        let worker = tokio::spawn(run_pull_loop(cfg, http, handle.state()));

        // Ignored membership is acked immediately.
        wait_until(
            || acked.lock().expect("acked").contains(&"ack-mem".to_owned()),
            "membership acked immediately",
        )
        .await;

        // Valid text arrives preserving route and thread.
        let ev = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
            .await
            .expect("event in time")
            .expect("text event");
        assert_eq!(ev.event_id, "spaces/AAA/messages/m1");
        assert_eq!(ev.route.kind, Kind::Dm);
        assert_eq!(ev.route.thread.as_deref(), Some("spaces/AAA/threads/t1"));

        // Text must NOT be acked before settlement.
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            !acked
                .lock()
                .expect("acked")
                .contains(&"ack-txt-1".to_owned()),
            "text must not be acked before settled"
        );
        assert!(nacked.lock().expect("nacked").is_empty());

        // Duplicate delivery while still in-flight attaches its ack id without starting a second turn.
        batches.lock().expect("batches").push_back(json!({
            "receivedMessages": [push_entry(
                "ack-txt-1-dup",
                "google.workspace.chat.message.created.v1",
                &text_payload("spaces/AAA/messages/m1", "hello")
            )]
        }));
        wait_until(
            || handle.in_flight_acks() == 2,
            "duplicate ack id tracked on same event",
        )
        .await;
        assert!(
            tokio::time::timeout(Duration::from_millis(50), adapter.next_event())
                .await
                .is_err(),
            "in-flight duplicate must not start a second turn"
        );

        // Durable acceptance acks both ack IDs.
        adapter.settled(&ev.event_id, true).await;
        wait_until(
            || {
                let guard = acked.lock().expect("acked");
                guard.contains(&"ack-txt-1".to_owned())
                    && guard.contains(&"ack-txt-1-dup".to_owned())
            },
            "both text ack IDs acked after settled(true)",
        )
        .await;

        // Replay after durable acceptance is acked immediately without starting a second turn.
        batches.lock().expect("batches").push_back(json!({
            "receivedMessages": [push_entry(
                "ack-txt-1-replay",
                "google.workspace.chat.message.created.v1",
                &text_payload("spaces/AAA/messages/m1", "hello")
            )]
        }));
        wait_until(
            || {
                acked
                    .lock()
                    .expect("acked")
                    .contains(&"ack-txt-1-replay".to_owned())
            },
            "replay acked via dedup",
        )
        .await;
        assert!(
            tokio::time::timeout(Duration::from_millis(50), adapter.next_event())
                .await
                .is_err(),
            "replay after acceptance must not start a second turn"
        );

        // Rejected text sends :modifyAckDeadline with ackDeadlineSeconds: 0.
        batches.lock().expect("batches").push_back(json!({
            "receivedMessages": [push_entry(
                "ack-txt-2",
                "google.workspace.chat.message.created.v1",
                &text_payload("spaces/AAA/messages/m2", "retry me")
            )]
        }));
        let ev2 = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
            .await
            .expect("ev2 in time")
            .expect("ev2");
        assert_eq!(ev2.event_id, "spaces/AAA/messages/m2");
        adapter.settled(&ev2.event_id, false).await;
        wait_until(
            || {
                nacked
                    .lock()
                    .expect("nacked")
                    .iter()
                    .any(|(ids, deadline)| {
                        ids.len() == 1 && ids[0] == "ack-txt-2" && *deadline == 0
                    })
            },
            "rejected text sends modifyAckDeadline 0",
        )
        .await;
        assert!(
            !acked
                .lock()
                .expect("acked")
                .contains(&"ack-txt-2".to_owned())
        );

        // Redelivery after rejection IS accepted for retry; shutdown leaves it unacked.
        batches.lock().expect("batches").push_back(json!({
            "receivedMessages": [push_entry(
                "ack-txt-2-retry",
                "google.workspace.chat.message.created.v1",
                &text_payload("spaces/AAA/messages/m2", "retry me")
            )]
        }));
        let ev2_retry = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
            .await
            .expect("ev2 retry in time")
            .expect("ev2 retry");
        assert_eq!(ev2_retry.event_id, "spaces/AAA/messages/m2");

        adapter.shutdown().await;
        tokio::time::timeout(Duration::from_secs(2), worker)
            .await
            .expect("worker stopped cleanly")
            .expect("worker joined");
        assert!(
            !acked
                .lock()
                .expect("acked")
                .contains(&"ack-txt-2-retry".to_owned()),
            "unsettled event must not be acked on shutdown"
        );
        assert!(
            !nacked
                .lock()
                .expect("nacked")
                .iter()
                .any(|(ids, _)| ids.contains(&"ack-txt-2-retry".to_owned())),
            "unsettled event must expire naturally on shutdown"
        );

        let pull_urls: Vec<String> = fake
            .requests()
            .into_iter()
            .filter(|r| r.url.ends_with(":pull"))
            .map(|r| r.url)
            .collect();
        assert!(!pull_urls.is_empty());
        assert_eq!(pull_urls[0], format!("{API_BASE}/v1/{SUB}:pull"));
    }

    #[tokio::test]
    async fn malformed_pubsub_entry_acked_immediately() {
        let acked: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let a_handler = Arc::clone(&acked);
        let served = Arc::new(AtomicUsize::new(0));
        let s_handler = Arc::clone(&served);

        let fake = Arc::new(FakeTransport::with_handler(move |req| {
            if req.url.ends_with(":pull") {
                if s_handler.fetch_add(1, Ordering::SeqCst) == 0 {
                    HttpResponse::json(
                        200,
                        &json!({
                            "receivedMessages": [
                                { "ackId": "ack-bad-b64", "message": { "data": "!!!bad!!!" } },
                                { "ackId": "ack-no-msg" }
                            ]
                        }),
                    )
                } else {
                    HttpResponse::json(200, &json!({ "receivedMessages": [] }))
                }
            } else if req.url.ends_with(":acknowledge") {
                let ids: Vec<String> = req.body_json().expect("json")["ackIds"]
                    .as_array()
                    .expect("array")
                    .iter()
                    .filter_map(Value::as_str)
                    .map(ToOwned::to_owned)
                    .collect();
                a_handler.lock().expect("acked").extend(ids);
                HttpResponse::json(200, &json!({}))
            } else {
                HttpResponse::json(200, &json!({}))
            }
        }));

        let handle = PullHandle::new();
        let cfg = PullConfig::with_static_token(SUB, "test-tok")
            .with_api_base(API_BASE)
            .with_empty_poll_interval(Duration::from_millis(20));
        let http: Arc<dyn HttpTransport> = fake;
        let worker = tokio::spawn(run_pull_loop(cfg, http, handle.state()));

        wait_until(
            || {
                let guard = acked.lock().expect("acked");
                guard.contains(&"ack-bad-b64".to_owned())
                    && guard.contains(&"ack-no-msg".to_owned())
            },
            "malformed entries acked immediately",
        )
        .await;
        handle.close();
        tokio::time::timeout(Duration::from_secs(2), worker)
            .await
            .expect("worker stopped")
            .expect("worker joined");
    }

    #[test]
    fn backoff_doubles_and_caps() {
        assert_eq!(
            next_backoff(Duration::from_secs(1), Duration::from_secs(30)),
            Duration::from_secs(2)
        );
        assert_eq!(
            next_backoff(Duration::from_secs(16), Duration::from_secs(30)),
            Duration::from_secs(30)
        );
        assert_eq!(
            next_backoff(Duration::from_secs(30), Duration::from_secs(30)),
            Duration::from_secs(30)
        );
    }
}
