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

use super::{LiveMatrixClient, is_permanent_auth, parse_errcode};
use crate::adapter::MatrixAdapter;
use crate::adapter::routing::RoutingError;
use crate::client::{SyncLoopOutcome, SyncLoopStatus};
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

    // M2 has no checkpoint resume (M5): `None` always means a fresh
    // start that seeds current room state and ignores events older than
    // start minus the skew. A carried cursor is used as-is.
    let mut since = initial_since;
    let fresh = since.is_none();
    let fresh_cutoff_ms = fresh.then(|| now_ms().saturating_sub(FRESH_START_SKEW_MS));
    let mut prove_plaintext = fresh;
    loop {
        if shutdown.load(Ordering::SeqCst) {
            return SyncLoopOutcome::Shutdown;
        }
        let full_state = fresh && since.is_none();
        let step = poll_once(
            client,
            adapter,
            since.as_deref(),
            full_state,
            prove_plaintext,
            fresh_cutoff_ms,
            shutdown,
        )
        .await;
        match step {
            Step::Next(next) => {
                since = next;
                prove_plaintext = false;
            }
            Step::Retry => {}
            Step::Permanent => return SyncLoopOutcome::AuthFailed,
            Step::Stop => return SyncLoopOutcome::Shutdown,
        }
    }
}

/// One sync request plus absorb-and-route. The cursor only advances past
/// a fully absorbed batch; every error path keeps it.
enum Step {
    Next(Option<String>),
    Retry,
    Permanent,
    Stop,
}

#[allow(clippy::too_many_arguments)]
async fn poll_once(
    client: &LiveMatrixClient,
    adapter: &MatrixAdapter<LiveMatrixClient>,
    since: Option<&str>,
    full_state: bool,
    prove_plaintext: bool,
    fresh_cutoff_ms: Option<u64>,
    shutdown: &AtomicBool,
) -> Step {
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
            _ => {
                return after_sleep(Step::Retry, TRANSIENT_RETRY_MS, shutdown).await;
            }
        };
    let (status, body) = match read_capped(response, SYNC_BODY_CAP_BYTES).await {
        Ok(ok) => ok,
        Err(_) => return after_sleep(Step::Retry, TRANSIENT_RETRY_MS, shutdown).await,
    };
    if status == 429 {
        let wait = retry_delay_ms(std::str::from_utf8(&body).unwrap_or(""));
        return after_sleep(Step::Retry, wait, shutdown).await;
    }
    if status == 401 || status == 403 {
        return Step::Permanent;
    }
    if !(200..300).contains(&status) {
        // Structured signals only (Python `adapter_sync.py` rationale):
        // a 5xx HTML error page may contain 403-like digits.
        let errcode = parse_errcode(std::str::from_utf8(&body).unwrap_or(""));
        if is_permanent_auth(status, errcode.as_deref()) {
            return Step::Permanent;
        }
        return after_sleep(Step::Retry, TRANSIENT_RETRY_MS, shutdown).await;
    }
    let parsed: Value = match serde_json::from_slice(&body) {
        Ok(parsed) => parsed,
        Err(_) => return after_sleep(Step::Retry, TRANSIENT_RETRY_MS, shutdown).await,
    };
    let next = parsed
        .get("next_batch")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let absorb = absorb_batch(client, adapter, &parsed, prove_plaintext, fresh_cutoff_ms);
    if absorb.closed {
        return Step::Stop;
    }
    if absorb.stalled {
        // Bounded-queue backpressure: keep the old cursor so the batch
        // retries; already-queued events are deduped by the adapter.
        return after_sleep(Step::Retry, TRANSIENT_RETRY_MS, shutdown).await;
    }
    Step::Next(next.or_else(|| since.map(str::to_owned)))
}

/// Outcome of absorbing one sync body: whether routing stalled on queue
/// backpressure (retry the batch) or the adapter closed (stop the loop).
struct Absorb {
    stalled: bool,
    closed: bool,
}

/// Absorb joined-room state and counts *before* routing any message in
/// the batch. Returns whether the batch stalled or the adapter closed.
fn absorb_batch(
    client: &LiveMatrixClient,
    adapter: &MatrixAdapter<LiveMatrixClient>,
    body: &Value,
    prove_plaintext: bool,
    fresh_cutoff_ms: Option<u64>,
) -> Absorb {
    let join = body
        .get("rooms")
        .and_then(|rooms| rooms.get("join"))
        .and_then(Value::as_object);
    // Phase 1: room state, encryption and member counts.
    {
        let mut state = client.room_state.lock().expect("room state lock");
        if let Some(leave) = body
            .get("rooms")
            .and_then(|rooms| rooms.get("leave"))
            .and_then(Value::as_object)
        {
            for room_id in leave.keys() {
                state.remove(room_id);
            }
        }
        if let Some(join) = join {
            for (room_id, room) in join {
                let entry = state.entry(room_id.clone()).or_insert(RoomState {
                    joined_member_count: None,
                    encryption: if prove_plaintext {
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
    // Phase 2: route plaintext timeline messages; invites, raw encrypted
    // events and unresolved-encryption rooms never dispatch.
    let mut absorb = Absorb {
        stalled: false,
        closed: false,
    };
    if let Some(join) = join {
        for (room_id, room) in join {
            let (plaintext, joined_member_count) = {
                let state = client.room_state.lock().expect("room state lock");
                match state.get(room_id) {
                    Some(room_state) => (room_state.is_plaintext(), room_state.joined_member_count),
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
                if event.get("type").and_then(Value::as_str) != Some("m.room.message") {
                    continue;
                }
                if let Some(cutoff) = fresh_cutoff_ms {
                    let ts = event
                        .get("origin_server_ts")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    if ts < cutoff {
                        continue;
                    }
                }
                match adapter.ingest_room_event(room_id, joined_member_count, event) {
                    Ok(_) => {}
                    Err(RoutingError::QueueFull) => {
                        absorb.stalled = true;
                        return absorb;
                    }
                    Err(RoutingError::Closed) => {
                        absorb.closed = true;
                        return absorb;
                    }
                    Err(_) => {}
                }
            }
        }
    }
    absorb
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
            checkpoint: PathBuf::from("matrix-sync.json"),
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
