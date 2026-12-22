//! Cancelable Matrix sync loop with plaintext room-state tracking.
//!
//! The loop owns one full-state initial sync (proving which joined rooms
//! are plaintext) followed by 30 s long-poll syncs under a 45 s hard cap
//! with an 8 MiB body bound. Room state (joined-member counts with prior
//! values as fallback, encryption) is absorbed from joined `state` and
//! timeline state *before* any message in the batch routes. Explicit
//! `m.room.encryption` state or any `m.room.encrypted` timeline event
//! marks the room blocked for both send and receive; invites, raw
//! encrypted events and messages from unresolved-encryption rooms never
//! dispatch. Permanent auth failures (HTTP 401/403 or the token errcodes)
//! stop the loop; 429 honors `retry_after_ms` (capped at 60 s); anything
//! else transient retries after 5 s with the cursor kept.
//!
//! M5 checkpointing: after a restart the loop resumes from the last
//! settled `next_batch` cursor (see [`super::catch_up`]) and replays the
//! bounded offline window through M1 routing. The cursor advances only
//! after every admitted event in a batch settles (policy drops count),
//! checkpoint I/O runs off the event loop, and no lock is held across
//! awaits.

use super::{
    LiveMatrixClient,
    catch_up::{self, BatchGate},
    is_permanent_auth, parse_errcode,
};
use crate::adapter::MatrixAdapter;
use crate::adapter::routing::RoutingError;
use crate::client::{MatrixClient, SyncLoopOutcome, SyncLoopStatus};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Fixed local diagnostic for rooms refused because Matrix encryption is
/// unavailable in this build. This string — never a warning sent into the
/// room — is the only signal for blocked send *and* receive.
pub const ENCRYPTED_ROOM_DIAGNOSTIC: &str = "Matrix encrypted room unsupported";

/// Long-poll `timeout` on every normal sync (Python parity).
const SYNC_POLL_TIMEOUT_SECS: u64 = 30;
/// Outer hard cap per sync request (Python parity: guards TCP-level hangs
/// the long poll cannot catch).
const SYNC_HARD_CAP_SECS: u64 = 45;
/// Upper bound on one sync response body; anything larger is a transient
/// failure with the cursor kept.
const SYNC_BODY_CAP_BYTES: usize = 8 * 1024 * 1024;
/// Backoff for transient failures (matches the Python sync loop).
const TRANSIENT_RETRY_MS: u64 = 5000;
/// Upper bound honored from a 429 `retry_after_ms`.
const MAX_429_WAIT_MS: u64 = 60_000;
/// Fresh starts ignore events older than start minus this skew.
const FRESH_START_SKEW_MS: u64 = 5000;
/// Structured errcodes meaning the resume cursor is unusable: retry once
/// with a full-state sync without `since` (Python parity).
const UNKNOWN_POS_ERRCODES: &[&str] = &["M_UNKNOWN_POS", "M_INVALID_PARAM"];

/// What the sync loop knows about one joined room's encryption.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RoomEncryption {
    /// Seen but never with complete state (mid-run joins before M5's
    /// resume proves them): fail closed until proven otherwise.
    Unknown,
    /// Proven by a clear complete state: receives route, sends allowed.
    Plaintext,
    /// Explicit `m.room.encryption` state or any `m.room.encrypted` seen:
    /// blocked for send *and* receive, permanently (until the room is
    /// left; encryption cannot be removed).
    Encrypted,
}

/// Sync-tracked per-room state: joined-member count (with the prior
/// known value as fallback when a sync omits the summary) and
/// encryption. Only joined rooms are present; left rooms are removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RoomState {
    pub(crate) joined_member_count: Option<usize>,
    pub(crate) encryption: RoomEncryption,
}

impl RoomState {
    pub(crate) fn is_plaintext(&self) -> bool {
        self.encryption == RoomEncryption::Plaintext
    }
}

/// Run one cancelable sync session for `client`, routing admitted events
/// through the adapter's shared rich queue. Returns how the run ended;
/// also records it via the client's [`MatrixClient::sync_status`].
pub(crate) async fn run_sync_loop(
    client: &LiveMatrixClient,
    adapter: &MatrixAdapter<LiveMatrixClient>,
    initial_since: Option<String>,
    shutdown: &AtomicBool,
) -> SyncLoopOutcome {
    client.set_sync_status(SyncLoopStatus::Running);
    let outcome = run_inner(client, adapter, initial_since, shutdown).await;
    client.set_sync_status(match outcome {
        SyncLoopOutcome::Shutdown => SyncLoopStatus::Stopped,
        SyncLoopOutcome::AuthFailed => SyncLoopStatus::AuthFailed,
        SyncLoopOutcome::Unsupported => SyncLoopStatus::Unsupported,
    });
    outcome
}

/// Mutable cursor and resume context for one sync-loop run.
struct LoopState {
    /// Cursor for the next `/sync` request.
    since: Option<String>,
    /// Last cursor durably written to the checkpoint file.
    saved_since: Option<String>,
    /// Checkpoint resume still owed its catch-up replay batch.
    resume: Option<ResumePlan>,
    /// The one full-state fallback without `since` is consumed.
    fallback_done: bool,
    /// Clean start: no cursor anywhere (fresh seed + old-event cutoff).
    fresh: bool,
    /// Events older than this never route (fresh or checkpoint resume).
    cutoff_ms: Option<u64>,
    /// The next batch carries complete room state (fresh seed, resume
    /// or fallback), so joined rooms prove plaintext.
    prove_plaintext: bool,
    /// Loop start in ms: the catch-up window's `startup` edge.
    startup_ms: u64,
}

impl LoopState {
    fn fresh(startup_ms: u64) -> Self {
        Self {
            since: None,
            saved_since: None,
            resume: None,
            fallback_done: false,
            fresh: true,
            cutoff_ms: Some(startup_ms.saturating_sub(FRESH_START_SKEW_MS)),
            prove_plaintext: true,
            startup_ms,
        }
    }
}

/// Catch-up replay owed on the first sync after a checkpoint resume.
struct ResumePlan {
    window_secs: u32,
    saved_at_secs: f64,
}

async fn run_inner(
    client: &LiveMatrixClient,
    adapter: &MatrixAdapter<LiveMatrixClient>,
    initial_since: Option<String>,
    shutdown: &AtomicBool,
) -> SyncLoopOutcome {
    // Startup: verify the token identity before the first sync.
    loop {
        if shutdown.load(Ordering::SeqCst) {
            return SyncLoopOutcome::Shutdown;
        }
        match verify_whoami(client).await {
            Identity::Verified => break,
            Identity::Mismatch | Identity::Permanent => {
                return SyncLoopOutcome::AuthFailed;
            }
            Identity::Transient => {
                if sleep_cancelable(TRANSIENT_RETRY_MS, shutdown).await {
                    return SyncLoopOutcome::Shutdown;
                }
            }
        }
    }

    // M5: resolve the starting cursor. An explicit cursor (live
    // reconnect) wins and resumes plainly; otherwise the last settled
    // checkpoint resumes with its catch-up replay. An absent, expired,
    // invalid or wrong-user checkpoint starts clean (fresh seed).
    // Checkpoint I/O runs off the event loop.
    let startup_ms = now_ms();
    let window_secs = client.catch_up_window_seconds;
    let mut state = if let Some(cursor) = initial_since {
        LoopState {
            since: Some(cursor),
            saved_since: None,
            resume: None,
            fallback_done: false,
            fresh: false,
            cutoff_ms: None,
            prove_plaintext: false,
            startup_ms,
        }
    } else if !client.checkpoint.as_os_str().is_empty() {
        match catch_up::read_checkpoint(
            client.checkpoint.clone(),
            client.profile_home.clone(),
            client.own_user_id.clone(),
        )
        .await
        {
            Some(checkpoint) => {
                // With a zero window old events are still skipped on
                // startup, while the loop resumes from the last
                // settled cursor.
                LoopState {
                    since: Some(checkpoint.since.clone()),
                    saved_since: Some(checkpoint.since),
                    resume: Some(ResumePlan {
                        window_secs,
                        saved_at_secs: checkpoint.saved_at_secs,
                    }),
                    fallback_done: false,
                    fresh: false,
                    cutoff_ms: Some(startup_ms.saturating_sub(FRESH_START_SKEW_MS)),
                    prove_plaintext: true,
                    startup_ms,
                }
            }
            None => LoopState::fresh(startup_ms),
        }
    } else {
        LoopState::fresh(startup_ms)
    };
    loop {
        if shutdown.load(Ordering::SeqCst) {
            return SyncLoopOutcome::Shutdown;
        }
        match poll_once(client, adapter, &mut state, shutdown).await {
            Step::Next => {
                state.prove_plaintext = false;
            }
            Step::Retry => {}
            Step::Permanent => return SyncLoopOutcome::AuthFailed,
            Step::Stop => return SyncLoopOutcome::Shutdown,
        }
    }
}

/// One sync request plus absorb-and-route. The cursor only advances past
/// a fully settled batch; every error path keeps it.
enum Step {
    Next,
    Retry,
    Permanent,
    Stop,
}

/// One fetched `/sync` response, classified.
enum Fetched {
    /// A 2xx sync body to absorb and settle.
    Body(Value),
    /// Structured cursor rejection on a resume sync (`M_UNKNOWN_POS` /
    /// `M_INVALID_PARAM`): the saved cursor is unusable.
    UnknownPos,
    /// Transient failure (timeouts, 429, 5xx, garbled bodies): keep the
    /// cursor and retry after the carried backoff in ms.
    Retry(u64),
    /// Permanent auth failure (HTTP 401/403 or the token errcodes).
    Permanent,
    /// Shutdown won while fetching.
    Stop,
}

/// Fetch one `/sync` response and classify it. Structured signals only
/// (Python `adapter_sync.py` rationale): a 5xx HTML error page may
/// contain 403-like digits.
async fn fetch_sync(
    client: &LiveMatrixClient,
    since: Option<&str>,
    full_state: bool,
    shutdown: &AtomicBool,
) -> Fetched {
    let mut url = format!(
        "{}/_matrix/client/v3/sync?timeout={SYNC_POLL_TIMEOUT_SECS}",
        client.homeserver_url
    );
    if let Some(since) = since {
        url.push_str("&since=");
        url.push_str(&super::percent_encode_path_segment(since));
    }
    if full_state {
        url.push_str("&full_state=true");
    }
    let request = client.http.get(&url).bearer_auth(&client.access_token);
    let response =
        match tokio::time::timeout(Duration::from_secs(SYNC_HARD_CAP_SECS), request.send()).await {
            Ok(Ok(response)) => response,
            _ => return Fetched::Retry(TRANSIENT_RETRY_MS),
        };
    if shutdown.load(Ordering::SeqCst) {
        return Fetched::Stop;
    }
    let (status, body) = match read_capped(response, SYNC_BODY_CAP_BYTES).await {
        Ok(ok) => ok,
        Err(_) => return Fetched::Retry(TRANSIENT_RETRY_MS),
    };
    if status == 429 {
        return Fetched::Retry(retry_delay_ms(std::str::from_utf8(&body).unwrap_or("")));
    }
    if status == 401 || status == 403 {
        return Fetched::Permanent;
    }
    if !(200..300).contains(&status) {
        let errcode = parse_errcode(std::str::from_utf8(&body).unwrap_or(""));
        if is_permanent_auth(status, errcode.as_deref()) {
            return Fetched::Permanent;
        }
        if is_unknown_pos(errcode.as_deref()) {
            return Fetched::UnknownPos;
        }
        return Fetched::Retry(TRANSIENT_RETRY_MS);
    }
    match serde_json::from_slice(&body) {
        Ok(parsed) => Fetched::Body(parsed),
        Err(_) => Fetched::Retry(TRANSIENT_RETRY_MS),
    }
}

/// Whether the structured errcode rejects the resume cursor.
fn is_unknown_pos(errcode: Option<&str>) -> bool {
    errcode.is_some_and(|code| {
        UNKNOWN_POS_ERRCODES
            .iter()
            .any(|known| known.eq_ignore_ascii_case(code))
    })
}

async fn poll_once(
    client: &LiveMatrixClient,
    adapter: &MatrixAdapter<LiveMatrixClient>,
    state: &mut LoopState,
    shutdown: &AtomicBool,
) -> Step {
    // The resume batch (like the fresh seed) carries complete room
    // state so joined rooms prove plaintext.
    let full_state = (state.fresh && state.since.is_none()) || state.resume.is_some();
    match fetch_sync(client, state.since.as_deref(), full_state, shutdown).await {
        Fetched::Stop => Step::Stop,
        Fetched::Permanent => Step::Permanent,
        Fetched::Retry(ms) => after_sleep(Step::Retry, ms, shutdown).await,
        Fetched::UnknownPos if state.resume.is_some() && !state.fallback_done => {
            // The saved cursor is rejected: try one full-state sync
            // without `since`, keeping the old checkpoint file until
            // the first replacement batch settles.
            state.fallback_done = true;
            state.resume = None;
            state.fresh = true;
            state.prove_plaintext = true;
            state.since = None;
            match fetch_sync(client, None, true, shutdown).await {
                Fetched::Body(parsed) => {
                    settle_parsed(client, adapter, state, &parsed, shutdown).await
                }
                Fetched::Stop => Step::Stop,
                Fetched::Permanent => Step::Permanent,
                Fetched::Retry(ms) => after_sleep(Step::Retry, ms, shutdown).await,
                Fetched::UnknownPos => after_sleep(Step::Retry, TRANSIENT_RETRY_MS, shutdown).await,
            }
        }
        Fetched::UnknownPos => after_sleep(Step::Retry, TRANSIENT_RETRY_MS, shutdown).await,
        Fetched::Body(parsed) => settle_parsed(client, adapter, state, &parsed, shutdown).await,
    }
}

/// Absorb one sync body, settle every admitted event, and advance the
/// cursor only when the whole batch settles. Policy drops count as
/// settled; an offer failure or a negative result retries the old
/// cursor. Checkpoint I/O runs off the event loop with no lock held
/// across awaits; a failed write keeps the previous token.
async fn settle_parsed(
    client: &LiveMatrixClient,
    adapter: &MatrixAdapter<LiveMatrixClient>,
    state: &mut LoopState,
    body: &Value,
    shutdown: &AtomicBool,
) -> Step {
    let next = body
        .get("next_batch")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let absorb = absorb_batch(client, adapter, body, state);
    if absorb.closed {
        return Step::Stop;
    }
    // M3: redact bot seeds retired by accepted reaction callbacks.
    // Best-effort with bounded retry: a failed redaction requeues for
    // a later batch, and the already-queued decision event never waits
    // on cleanup.
    for (room, seed) in adapter.take_pending_redactions() {
        if client.redact_reaction(&room, &seed).await.is_err() {
            adapter.requeue_redaction(room, seed);
        }
    }
    let mut gate = BatchGate::new(state.since.clone(), next.clone(), absorb.settled.len());
    for settled in &absorb.settled {
        gate.settle(*settled);
    }
    // Bounded-queue backpressure fails the gate: keep the old cursor
    // so the batch retries; already-queued events are deduped.
    let Some(next_batch) = gate.advance_to() else {
        return after_sleep(Step::Retry, TRANSIENT_RETRY_MS, shutdown).await;
    };
    let effective = next_batch.or_else(|| state.since.clone());
    if effective == state.saved_since {
        // Cursor already durable (or nothing new): advance in memory
        // without touching the file.
        state.since = effective;
        state.resume = None;
        return Step::Next;
    }
    let Some(next) = effective else {
        // No cursor anywhere (cursor-less body on a clean start):
        // nothing to persist, keep polling clean.
        state.resume = None;
        return Step::Next;
    };
    if client.checkpoint.as_os_str().is_empty() {
        // Checkpointing unconfigured (M2 behavior): advance in memory.
        state.since = Some(next);
        state.resume = None;
        return Step::Next;
    }
    // Clone everything the write needs: no lock is held across the
    // await below (room-state guards stay scoped inside absorb).
    let persisted = catch_up::persist_checkpoint(
        client.checkpoint.clone(),
        client.profile_home.clone(),
        client.own_user_id.clone(),
        next.clone(),
        now_secs(),
    )
    .await;
    match persisted {
        Ok(()) => {
            state.since = Some(next.clone());
            state.saved_since = Some(next);
            state.resume = None;
            Step::Next
        }
        Err(_) => {
            // Keep the previous token; the batch retries and core
            // dedup makes replay safe.
            after_sleep(Step::Retry, TRANSIENT_RETRY_MS, shutdown).await
        }
    }
}

/// Outcome of absorbing one sync body: per-message-event settlement
/// (`true` = settled, `false` = offer failure) and whether the adapter
/// closed (stop the loop). A failed gate retries the old cursor.
struct Absorb {
    settled: Vec<bool>,
    closed: bool,
}

/// Absorb joined-room state and counts *before* routing any message in
/// the batch. On a checkpoint resume the bounded catch-up window
/// selects which old events replay; anything older routes only past
/// the cutoff. Returns per-event settlement plus adapter closure.
fn absorb_batch(
    client: &LiveMatrixClient,
    adapter: &MatrixAdapter<LiveMatrixClient>,
    body: &Value,
    state: &LoopState,
) -> Absorb {
    let join = body
        .get("rooms")
        .and_then(|rooms| rooms.get("join"))
        .and_then(Value::as_object);
    // Phase 1: room state, encryption and member counts.
    {
        let mut room_state = client.room_state.lock().expect("room state lock");
        if let Some(leave) = body
            .get("rooms")
            .and_then(|rooms| rooms.get("leave"))
            .and_then(Value::as_object)
        {
            for room_id in leave.keys() {
                room_state.remove(room_id);
            }
        }
        if let Some(join) = join {
            for (room_id, room) in join {
                let entry = room_state.entry(room_id.clone()).or_insert(RoomState {
                    joined_member_count: None,
                    encryption: if state.prove_plaintext {
                        RoomEncryption::Plaintext
                    } else {
                        RoomEncryption::Unknown
                    },
                });
                if room_encrypted(room) {
                    entry.encryption = RoomEncryption::Encrypted;
                }
                if let Some(count) = room
                    .get("summary")
                    .and_then(|summary| summary.get("m.joined_member_count"))
                    .and_then(Value::as_u64)
                    .and_then(|count| usize::try_from(count).ok())
                {
                    entry.joined_member_count = Some(count);
                }
            }
        }
    }
    // The resume batch selects the bounded catch-up window up front;
    // limited timelines surface a local gap diagnostic (the server
    // reports a gap catch-up does not recover).
    let exempt: Option<std::collections::HashSet<String>> = state.resume.as_ref().map(|plan| {
        let selection = catch_up::select_catch_up(
            body,
            state.startup_ms,
            plan.window_secs,
            plan.saved_at_secs,
            &client.own_user_id,
        );
        client.set_catch_up_gaps(selection.limited.clone());
        selection.ids
    });
    // Phase 2: route plaintext timeline messages; invites, raw encrypted
    // events and unresolved-encryption rooms never dispatch.
    let mut absorb = Absorb {
        settled: Vec::new(),
        closed: false,
    };
    if let Some(join) = join {
        for (room_id, room) in join {
            let (plaintext, joined_member_count) = {
                let room_state = client.room_state.lock().expect("room state lock");
                match room_state.get(room_id) {
                    Some(known) => (known.is_plaintext(), known.joined_member_count),
                    None => continue,
                }
            };
            if !plaintext {
                continue;
            }
            let Some(events) = room
                .get("timeline")
                .and_then(|timeline| timeline.get("events"))
                .and_then(Value::as_array)
            else {
                continue;
            };
            for event in events {
                // M3: trusted timeline reactions resolve prompts the
                // adapter seeded; anything else settles as a drop.
                if event.get("type").and_then(Value::as_str) == Some("m.reaction") {
                    if !reaction_in_scope(state, exempt.as_ref(), event) {
                        continue;
                    }
                    match adapter.ingest_reaction_event(room_id, event) {
                        Ok(_) => absorb.settled.push(true),
                        Err(RoutingError::QueueFull) => {
                            absorb.settled.push(false);
                            return absorb;
                        }
                        Err(RoutingError::Closed) => {
                            absorb.closed = true;
                            return absorb;
                        }
                        Err(_) => absorb.settled.push(true),
                    }
                    continue;
                }
                if event.get("type").and_then(Value::as_str) != Some("m.room.message") {
                    continue;
                }
                if let Some(allowed) = exempt.as_ref() {
                    // Catch-up replay: only selected old events and
                    // live events past the cutoff route. Never
                    // synthesize from unrelated history.
                    let selected = event
                        .get("event_id")
                        .and_then(Value::as_str)
                        .is_some_and(|id| allowed.contains(id));
                    if !selected {
                        let ts = event
                            .get("origin_server_ts")
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        if state.cutoff_ms.is_some_and(|cutoff| ts < cutoff) {
                            continue;
                        }
                    }
                } else if let Some(cutoff) = state.cutoff_ms {
                    let ts = event
                        .get("origin_server_ts")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    if ts < cutoff {
                        continue;
                    }
                }
                match adapter.ingest_room_event(room_id, joined_member_count, event) {
                    // Admitted events and policy drops settle alike.
                    Ok(_) => absorb.settled.push(true),
                    Err(RoutingError::QueueFull) => {
                        absorb.settled.push(false);
                        return absorb;
                    }
                    Err(RoutingError::Closed) => {
                        absorb.closed = true;
                        return absorb;
                    }
                    // Permanent per-event drops (invalid ids,
                    // malformed shapes) settle like policy drops.
                    Err(_) => absorb.settled.push(true),
                }
            }
        }
    }
    absorb
}

/// Whether a timeline `m.reaction` event is in scope: the same cutoff
/// and catch-up selection as room messages, so stale reactions from
/// before the session never resolve prompts this session did not seed.
fn reaction_in_scope(
    state: &LoopState,
    exempt: Option<&std::collections::HashSet<String>>,
    event: &Value,
) -> bool {
    if let Some(allowed) = exempt {
        let selected = event
            .get("event_id")
            .and_then(Value::as_str)
            .is_some_and(|id| allowed.contains(id));
        if selected {
            return true;
        }
    }
    match state.cutoff_ms {
        None => true,
        Some(cutoff) => {
            let ts = event
                .get("origin_server_ts")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            ts >= cutoff
        }
    }
}

/// Explicit `m.room.encryption` state or any `m.room.encrypted` timeline
/// event marks the room encrypted. Fail closed on the type alone.
fn room_encrypted(room: &Value) -> bool {
    let state_events = room
        .get("state")
        .and_then(|state| state.get("events"))
        .and_then(Value::as_array);
    if state_events
        .into_iter()
        .flatten()
        .any(|event| event.get("type").and_then(Value::as_str) == Some("m.room.encryption"))
    {
        return true;
    }
    room.get("timeline")
        .and_then(|timeline| timeline.get("events"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .any(|event| event.get("type").and_then(Value::as_str) == Some("m.room.encrypted"))
}

enum Identity {
    Verified,
    Mismatch,
    Permanent,
    Transient,
}

/// Verify the token identity with a dedicated no-redirect client so a
/// hostile redirect can never receive the bearer token. Returns whether
/// the resolved MXID matches the expected one; error strings never
/// contain request URLs.
async fn verify_whoami(client: &LiveMatrixClient) -> Identity {
    let http = match reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(30))
        .build()
    {
        Ok(http) => http,
        Err(_) => return Identity::Transient,
    };
    let url = format!("{}/_matrix/client/v3/account/whoami", client.homeserver_url);
    let response = match http
        .get(&url)
        .bearer_auth(&client.access_token)
        .send()
        .await
    {
        Ok(response) => response,
        Err(_) => return Identity::Transient,
    };
    let status = response.status().as_u16();
    let body = match read_capped(response, SYNC_BODY_CAP_BYTES).await {
        Ok((_, body)) => body,
        Err(_) => return Identity::Transient,
    };
    let body_text = std::str::from_utf8(&body).unwrap_or("");
    if !(200..300).contains(&status) {
        if is_permanent_auth(status, parse_errcode(body_text).as_deref()) {
            return Identity::Permanent;
        }
        return Identity::Transient;
    }
    match serde_json::from_slice::<Value>(&body)
        .ok()
        .and_then(|parsed| {
            parsed
                .get("user_id")
                .and_then(Value::as_str)
                .map(str::to_owned)
        }) {
        Some(user) if user.eq_ignore_ascii_case(&client.own_user_id) => Identity::Verified,
        _ => Identity::Mismatch,
    }
}

/// Read a response body bounded at `cap` bytes without loading more.
async fn read_capped(mut response: reqwest::Response, cap: usize) -> Result<(u16, Vec<u8>), ()> {
    let status = response.status().as_u16();
    let mut body = Vec::new();
    loop {
        match response.chunk().await {
            Ok(Some(chunk)) => {
                body.extend_from_slice(&chunk);
                if body.len() > cap {
                    return Err(());
                }
            }
            Ok(None) => return Ok((status, body)),
            Err(_) => return Err(()),
        }
    }
}

/// 429 backoff from `retry_after_ms`, capped at 60 s (default 5 s when
/// the body carries no usable value).
fn retry_delay_ms(body: &str) -> u64 {
    const DEFAULT_MS: u64 = 5000;
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|parsed| parsed.get("retry_after_ms").and_then(Value::as_u64))
        .map(|ms| ms.min(MAX_429_WAIT_MS))
        .unwrap_or(DEFAULT_MS)
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0) as u64
}

fn now_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Sleep `ms`, polling for shutdown; returns true when shutdown won.
async fn sleep_cancelable(ms: u64, shutdown: &AtomicBool) -> bool {
    for _ in 0..ms.div_ceil(50) {
        if shutdown.load(Ordering::SeqCst) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    shutdown.load(Ordering::SeqCst)
}

/// Sleep first, then yield `step` — or `Stop` when shutdown won the wait.
async fn after_sleep(step: Step, ms: u64, shutdown: &AtomicBool) -> Step {
    if sleep_cancelable(ms, shutdown).await {
        Step::Stop
    } else {
        step
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::MatrixClient;
    use crate::live::MatrixLive;
    use hermes_gateway::{AdapterError, OutboundMessage, PlatformAdapter};
    use std::collections::VecDeque;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    };
    use std::time::{Duration, SystemTime};

    /// Raw-socket loopback fixture: records `(method, target)` per request
    /// and answers queued canned responses. Once the script drains it
    /// answers an empty sync after a short pause so the loop under test
    /// stays alive without spinning.
    struct Fixture {
        base: String,
        requests: Arc<Mutex<Vec<(String, String)>>>,
    }

    impl Fixture {
        fn serve(script: Vec<Vec<u8>>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
            let base = format!("http://{}", listener.local_addr().expect("addr"));
            let requests: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
            let log = Arc::clone(&requests);
            let queue = Arc::new(Mutex::new(VecDeque::from(script)));
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(mut stream) = stream else { return };
                    let mut head = Vec::new();
                    let mut byte = [0u8; 1];
                    while !head.ends_with(b"\r\n\r\n") {
                        match stream.read(&mut byte) {
                            Ok(0) => break,
                            Ok(_) => head.push(byte[0]),
                            Err(_) => break,
                        }
                        if head.len() > 65_536 {
                            break;
                        }
                    }
                    let head_text = String::from_utf8_lossy(&head).into_owned();
                    let mut parts = head_text.split_whitespace();
                    let method = parts.next().unwrap_or("").to_owned();
                    let target = parts.next().unwrap_or("").to_owned();
                    let scripted = queue.lock().expect("queue").pop_front();
                    log.lock().expect("log").push((method, target));
                    match scripted {
                        Some(response) => {
                            let _ = stream.write_all(&response);
                        }
                        None => {
                            std::thread::sleep(Duration::from_millis(20));
                            let _ = stream.write_all(&empty_sync());
                        }
                    }
                }
            });
            Self { base, requests }
        }

        fn requests(&self) -> Vec<(String, String)> {
            self.requests.lock().expect("log").clone()
        }
    }

    fn http_response(status: &str, content_type: &str, body: &[u8]) -> Vec<u8> {
        let mut raw = format!(
            "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        raw.extend_from_slice(body);
        raw
    }

    fn json_200(body: &[u8]) -> Vec<u8> {
        http_response("200 OK", "application/json", body)
    }

    fn empty_sync() -> Vec<u8> {
        json_200(br#"{"next_batch":"s-default","rooms":{"join":{},"leave":{}}}"#)
    }

    fn live_opts() -> MatrixLive {
        MatrixLive {
            // Empty checkpoint: persistence unconfigured, so these M2
            // loop tests never touch the filesystem.
            checkpoint: PathBuf::new(),
            profile_home: PathBuf::new(),
            catch_up_window_seconds: 0,
            max_media_bytes: 1024,
            reactions: false,
        }
    }

    fn now_ms() -> u64 {
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0) as u64
    }

    fn test_config() -> crate::config::MatrixConfig {
        let mut cfg = crate::config::MatrixConfig::new("https://hs.example.invalid").unwrap();
        cfg.own_user_id = Some("@bot:hs.example".to_owned());
        // Group rooms allowed so the plaintext control room is admissible
        // and only the encryption gate can refuse the blocked room.
        cfg.allow_group_rooms = true;
        cfg
    }

    /// Encrypted state blocks a room for intake and output: the plaintext
    /// timeline event in the encrypted room yields no Event, a send to
    /// that room fails with the fixed diagnostic, and nothing but GETs
    /// reaches the homeserver — while a clear room in the same batch
    /// routes normally.
    #[tokio::test]
    async fn encrypted_room_refuses_intake_and_output() {
        let ts = now_ms();
        let message = |event_id: &str| {
            serde_json::json!({
                "type": "m.room.message",
                "event_id": event_id,
                "sender": "@alice:example.org",
                "origin_server_ts": ts,
                "content": {"msgtype": "m.text", "body": "hi @bot:hs.example"},
            })
        };
        let first_sync = serde_json::json!({
            "next_batch": "s1",
            "rooms": {"join": {
                "!enc:hs.example": {
                    "state": {"events": [{
                        "type": "m.room.encryption",
                        "state_key": "",
                        "content": {"algorithm": "m.megolm.v1.aes-sha2"},
                    }]},
                    "timeline": {"events": [message("$e1:hs.example")], "limited": false},
                },
                "!plain:hs.example": {
                    "state": {"events": []},
                    "summary": {"m.joined_member_count": 3},
                    "timeline": {"events": [message("$p1:hs.example")], "limited": false},
                },
            }},
        })
        .to_string();
        let fixture = Fixture::serve(vec![
            json_200(br#"{"user_id":"@bot:hs.example"}"#),
            json_200(first_sync.as_bytes()),
        ]);
        let client = Arc::new(
            LiveMatrixClient::configured(
                &fixture.base,
                "test-token",
                "@bot:hs.example",
                live_opts(),
            )
            .expect("loopback configured"),
        );
        assert_eq!(client.sync_status(), SyncLoopStatus::Idle);
        let adapter = Arc::new(MatrixAdapter::with_client(
            test_config(),
            Arc::clone(&client),
        ));
        let shutdown = Arc::new(AtomicBool::new(false));
        let task = tokio::spawn({
            let (c, a, s) = (
                Arc::clone(&client),
                Arc::clone(&adapter),
                Arc::clone(&shutdown),
            );
            async move { c.run_sync_loop(&a, None, &s).await }
        });

        // The clear room in the same batch routes: exactly one Event.
        let event = tokio::time::timeout(Duration::from_secs(10), adapter.next_event())
            .await
            .expect("plaintext control message should route")
            .expect("event");
        assert_eq!(event.msg.chat_id, "!plain:hs.example");
        assert_eq!(client.sync_status(), SyncLoopStatus::Running);
        // Quiescence: the encrypted room's message never arrives.
        assert!(
            tokio::time::timeout(Duration::from_millis(500), adapter.next_event())
                .await
                .is_err(),
            "encrypted room message must not route"
        );

        // Output to the blocked room fails closed with the fixed
        // diagnostic and never reaches the wire.
        let refused = OutboundMessage {
            chat_id: "!enc:hs.example".to_owned(),
            text: "hello".to_owned(),
            reply_to: None,
        };
        match adapter.send(&refused).await {
            Err(AdapterError::Unavailable(message)) => {
                assert_eq!(message, ENCRYPTED_ROOM_DIAGNOSTIC)
            }
            other => panic!("expected fixed-diagnostic refusal, got {other:?}"),
        }

        shutdown.store(true, Ordering::SeqCst);
        let outcome = tokio::time::timeout(Duration::from_secs(10), task)
            .await
            .expect("loop should stop")
            .expect("task");
        assert_eq!(outcome, SyncLoopOutcome::Shutdown);
        assert_eq!(client.sync_status(), SyncLoopStatus::Stopped);

        let requests = fixture.requests();
        assert!(
            requests.iter().any(|(_, t)| t.contains("/account/whoami")),
            "whoami must be verified at startup: {requests:?}"
        );
        assert!(
            requests.iter().all(|(m, _)| m == "GET"),
            "no outgoing POST/PUT is allowed for a blocked room: {requests:?}"
        );
    }

    /// A 503 with an HTML body (carrying 403-like digits, the classic
    /// substring false-positive) is transient: the next attempt reuses
    /// the same cursor and the loop continues.
    #[tokio::test]
    async fn matrix_sync_503_preserves_cursor() {
        let fixture = Fixture::serve(vec![
            json_200(br#"{"user_id":"@bot:hs.example"}"#),
            json_200(br#"{"next_batch":"s1","rooms":{"join":{},"leave":{}}}"#),
            http_response(
                "503 Service Unavailable",
                "text/html",
                b"<html><body>proxy error 1403.2 upstream</body></html>",
            ),
            json_200(br#"{"next_batch":"s2","rooms":{"join":{},"leave":{}}}"#),
        ]);
        let client = Arc::new(
            LiveMatrixClient::configured(
                &fixture.base,
                "test-token",
                "@bot:hs.example",
                live_opts(),
            )
            .expect("loopback configured"),
        );
        let adapter = Arc::new(MatrixAdapter::with_client(
            test_config(),
            Arc::clone(&client),
        ));
        let shutdown = Arc::new(AtomicBool::new(false));
        let task = tokio::spawn({
            let (c, a, s) = (
                Arc::clone(&client),
                Arc::clone(&adapter),
                Arc::clone(&shutdown),
            );
            async move { c.run_sync_loop(&a, None, &s).await }
        });

        // Wait until the post-503 batch advances the cursor to s2.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
        loop {
            let seen_s2 = fixture
                .requests()
                .iter()
                .any(|(_, t)| t.contains("/sync") && t.contains("since=s2"));
            if seen_s2 {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "loop did not recover past the 503: {:?}",
                fixture.requests()
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        shutdown.store(true, Ordering::SeqCst);
        let outcome = tokio::time::timeout(Duration::from_secs(10), task)
            .await
            .expect("loop should stop")
            .expect("task");
        assert_eq!(outcome, SyncLoopOutcome::Shutdown);

        let sync_targets: Vec<String> = fixture
            .requests()
            .into_iter()
            .filter(|(_, t)| t.contains("/sync"))
            .map(|(_, t)| t)
            .collect();
        assert!(sync_targets.len() >= 3, "{sync_targets:?}");
        assert!(
            sync_targets[0].contains("full_state=true") && !sync_targets[0].contains("since="),
            "first sync is full-state: {sync_targets:?}"
        );
        let mut saw_s2 = false;
        for target in &sync_targets[1..] {
            if target.contains("since=s2") {
                saw_s2 = true;
                break;
            }
            assert!(
                target.contains("since=s1"),
                "cursor must be preserved across the 503: {sync_targets:?}"
            );
        }
        assert!(saw_s2, "loop must advance after the 503: {sync_targets:?}");
    }

    #[test]
    fn setup_validation_requires_https_or_loopback() {
        // Real setups require HTTPS.
        assert!(
            LiveMatrixClient::configured(
                "https://hs.example",
                "tok",
                "@bot:hs.example",
                live_opts()
            )
            .is_ok()
        );
        assert!(
            LiveMatrixClient::configured(
                "http://hs.example",
                "tok",
                "@bot:hs.example",
                live_opts()
            )
            .is_err()
        );
        // Loopback HTTP exists only so tests can inject a fixture origin.
        assert!(
            LiveMatrixClient::configured(
                "http://127.0.0.1:9",
                "tok",
                "@bot:hs.example",
                live_opts()
            )
            .is_ok()
        );
        assert!(
            LiveMatrixClient::configured("https://hs.example", "", "@bot:hs.example", live_opts())
                .is_err()
        );
        assert!(
            LiveMatrixClient::configured("https://hs.example", "tok", "not-a-user", live_opts())
                .is_err()
        );
    }

    /// M3: only an exact known (room, receipt, emoji) reaction resolves.
    /// A wrong-room reaction and an unknown emoji settle without a
    /// callback; the matching event yields exactly one callback with
    /// (reaction event id, action), the prompt receipt as message id,
    /// and the reactor as actor — and retires the bot seed ids.
    #[tokio::test]
    async fn reaction_requires_known_prompt_room_and_key() {
        use hermes_gateway::{Kind, PlatformAdapter as _, Route, messaging::Choice};
        // Seed one two-choice prompt through the real send path: the
        // fixture answers whoami, the text PUT with the prompt receipt
        // and the two reaction PUTs with the bot seed ids. `connect`
        // (not `configured`) so sends do not gate on joined room state.
        let fixture = Fixture::serve(vec![
            json_200(br#"{"user_id":"@bot:hs.example"}"#),
            json_200(br#"{"event_id":"$prompt1:hs.example"}"#),
            json_200(br#"{"event_id":"$seed1:hs.example"}"#),
            json_200(br#"{"event_id":"$seed2:hs.example"}"#),
        ]);
        let client = Arc::new(
            LiveMatrixClient::connect(&fixture.base, "test-token")
                .await
                .expect("loopback connect"),
        );
        let adapter = Arc::new(MatrixAdapter::with_client(
            test_config(),
            Arc::clone(&client),
        ));
        let route = Route {
            chat: "!room:hs.example".to_owned(),
            kind: Kind::Group,
            thread: None,
            scope: None,
        };
        // send_choices reads MATRIX_REACTIONS: serialize with the
        // env-mutating adapter test through the shared lock.
        let receipt = {
            let _guard = crate::adapter::TEST_ENV_SERIAL.lock().expect("env lock");
            adapter
                .send_choices(
                    &route,
                    "pick one",
                    &[
                        Choice {
                            label: "Alpha".to_owned(),
                            action: "act:a".to_owned(),
                        },
                        Choice {
                            label: "Beta".to_owned(),
                            action: "act:b".to_owned(),
                        },
                    ],
                )
                .await
                .expect("choices send")
        };
        assert_eq!(receipt, "$prompt1:hs.example");

        let ts = now_ms();
        let reaction = |id: &str, sender: &str, target: &str, key: &str| {
            serde_json::json!({
                "type": "m.reaction",
                "event_id": id,
                "sender": sender,
                "origin_server_ts": ts,
                "content": {"m.relates_to": {
                    "rel_type": "m.annotation",
                    "event_id": target,
                    "key": key,
                }},
            })
        };
        let room_timeline = |events: Vec<Value>| {
            serde_json::json!({
                "state": {"events": []},
                "summary": {"m.joined_member_count": 3},
                "timeline": {"events": events, "limited": false},
            })
        };
        let body = serde_json::json!({
            "next_batch": "s1",
            "rooms": {"join": {
                "!room:hs.example": room_timeline(vec![
                    // Unknown emoji: settles, no callback.
                    reaction("$rx-emoji:hs.example", "@alice:example.org", "$prompt1:hs.example", "9\u{fe0f}\u{20e3}"),
                    // Self reaction: settles, no callback.
                    reaction("$rx-self:hs.example", "@bot:hs.example", "$prompt1:hs.example", "1\u{fe0f}\u{20e3}"),
                    // Exact match: the only callback.
                    reaction("$rx-match:hs.example", "@alice:example.org", "$prompt1:hs.example", "1\u{fe0f}\u{20e3}"),
                ]),
                "!other:hs.example": room_timeline(vec![
                    // Right target and emoji, wrong room: settles, no callback.
                    reaction("$rx-room:hs.example", "@alice:example.org", "$prompt1:hs.example", "1\u{fe0f}\u{20e3}"),
                ]),
            }},
        });
        let state = LoopState::fresh(now_ms());
        let absorb = absorb_batch(&client, &adapter, &body, &state);
        assert!(!absorb.closed);
        assert_eq!(absorb.settled, vec![true; 4]);

        let event = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
            .await
            .expect("callback event arrives")
            .expect("event");
        assert_eq!(
            event.callback,
            Some(("$rx-match:hs.example".to_owned(), "act:a".to_owned()))
        );
        assert_eq!(event.msg.message_id.as_deref(), Some("$prompt1:hs.example"));
        assert_eq!(event.msg.user_id, "@alice:example.org");
        assert_eq!(event.route.chat, "!room:hs.example");
        // No other reaction resolved: the queue stays empty.
        assert!(
            tokio::time::timeout(Duration::from_millis(200), adapter.next_event())
                .await
                .is_err(),
            "only the exact match may yield a callback"
        );
        // The accepted decision retires the bot seed ids for redaction.
        let mut retired = adapter.take_pending_redactions();
        retired.sort();
        assert_eq!(
            retired,
            vec![
                (
                    "!room:hs.example".to_owned(),
                    "$seed1:hs.example".to_owned()
                ),
                (
                    "!room:hs.example".to_owned(),
                    "$seed2:hs.example".to_owned()
                ),
            ]
        );
    }

    #[test]
    fn retry_after_ms_is_clamped() {
        assert_eq!(super::retry_delay_ms(r#"{"retry_after_ms":2000}"#), 2000);
        assert_eq!(super::retry_delay_ms(r#"{}"#), 5000);
        assert_eq!(super::retry_delay_ms("not json"), 5000);
        assert_eq!(super::retry_delay_ms(r#"{"retry_after_ms":"soon"}"#), 5000);
        assert_eq!(
            super::retry_delay_ms(r#"{"retry_after_ms":99999999}"#),
            60_000
        );
        assert_eq!(super::retry_delay_ms(r#"{"retry_after_ms":0}"#), 0);
    }
}
