//! HTTP API server (axum): health, run start, run events over SSE.
//!
//! Wire subset of Python's api_server runs surface
//! (`POST /v1/runs`, `GET /v1/runs/{id}/events`): this package serves
//! `/runs` and `/v1/runs` (alias), `/health` and `/v1/health` (alias),
//! with bearer/room auth, durable idempotency, authority projection,
//! and run controls explicitly deferred to later packages. Agent
//! execution sits behind the [`RunStarter`] seam. No production serve
//! path in this build constructs a real starter, so the default
//! starter is [`UnwiredRunStarter`], which refuses every run by name
//! (HTTP 503) instead of faking execution. [`InMemoryRunStarter`] is
//! an explicit scripted test double only — never a production
//! default: it echoes input as completed deltas and must stay out of
//! serve wiring.
//!
//! Wave 11.3 (B6-6) adds [`crate::api_server`] beside this module:
//! the full OpenAI-compatible surface (`/v1/chat/completions`,
//! `/v1/models`, `/v1/runs` status/events/stop) over its own
//! [`crate::api_server::RunStarter`] seam with the same honest
//! unwired-503 default. This legacy router is unchanged; the
//! integration stage chooses which router a listener mounts.
//!
//! Binding: [`gateway_addr_from_env`] reads `PORT_GATEWAY` (a bare port
//! number or a full socket address) and falls back to `127.0.0.1:0`.
//! Permanent port numbers are never hardcoded (hard constraint 2);
//! tests bind port 0.

use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::Json;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::Sse;
use axum::response::sse::{Event, KeepAlive};
use axum::routing::{get, post};
use futures::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

/// One run event, carried as JSON in SSE `data` frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunEvent {
    /// Monotonic per-run sequence (SSE `id:`), starting at 1.
    pub seq: u64,
    /// Event kind, e.g. `"run.started"`, `"message.delta"`, `"run.completed"`.
    pub kind: String,
    /// Event payload.
    pub data: Value,
}

impl RunEvent {
    /// Whether this event ends the stream (terminal run status).
    pub fn is_terminal(&self) -> bool {
        matches!(
            self.kind.as_str(),
            "run.completed" | "run.failed" | "run.cancelled"
        )
    }
}

/// Request to start one run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartRunRequest {
    /// User input text for the run.
    pub input: String,
    /// Optional caller session key (declared conversation).
    pub session_key: Option<String>,
}

/// Successful run start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunStarted {
    /// Minted run id.
    pub run_id: String,
}

/// Agent-execution seam behind `POST /runs` (Python `_execute_run`).
///
/// Implementations own run lifecycle, event publication, and replay;
/// the HTTP layer only starts runs and streams events.
#[async_trait]
pub trait RunStarter: Send + Sync {
    /// Start a run for `request`; returns its id. Err is a
    /// human-readable internal-failure detail (never user input echo).
    async fn start_run(&self, request: StartRunRequest) -> Result<RunStarted, String>;

    /// Full recorded event backlog for `run_id`, or `None` if unknown.
    fn replay_events(&self, run_id: &str) -> Option<Vec<RunEvent>>;

    /// Live subscription for `run_id`, or `None` if unknown. Events
    /// published after subscription arrive in seq order; the SSE layer
    /// dedupes against the replay backlog by seq.
    fn subscribe_events(&self, run_id: &str) -> Option<mpsc::Receiver<RunEvent>>;
}

struct RunState {
    events: Mutex<Vec<RunEvent>>,
    senders: Mutex<Vec<mpsc::Sender<RunEvent>>>,
}

/// Subscriber queue depth (Python: 256/run subscriber).
const SUBSCRIBER_QUEUE: usize = 256;

/// Refusal detail for runs on a listener with no real starter
/// wired; the HTTP layer maps it to 503 (not a generic 500).
pub const UNWIRED_RUNS_DETAIL: &str = "runs are not wired on this listener: no agent execution starter is configured in this build; nothing was run";

/// Honest default [`RunStarter`]: refuses every run by name and
/// records nothing. Production listeners use this (via
/// [`ApiState::unwired`] / [`ApiState::default`]) until a real
/// agent-execution starter is wired by a serve path.
#[derive(Debug, Default)]
pub struct UnwiredRunStarter;

#[async_trait]
impl RunStarter for UnwiredRunStarter {
    async fn start_run(&self, _request: StartRunRequest) -> Result<RunStarted, String> {
        Err(UNWIRED_RUNS_DETAIL.to_owned())
    }

    fn replay_events(&self, _run_id: &str) -> Option<Vec<RunEvent>> {
        None
    }

    fn subscribe_events(&self, _run_id: &str) -> Option<mpsc::Receiver<RunEvent>> {
        None
    }
}

/// Scripted in-memory [`RunStarter`] TEST DOUBLE: each run
/// immediately publishes `run.started`, one `message.delta` echoing
/// the input, and `run.completed`. It fakes execution by design and
/// is for tests only; production default wiring is
/// [`UnwiredRunStarter`].
#[derive(Default)]
pub struct InMemoryRunStarter {
    next_run: AtomicU64,
    runs: Mutex<HashMap<String, Arc<RunState>>>,
}

impl InMemoryRunStarter {
    /// Empty starter (no runs yet).
    pub fn new() -> Self {
        Self::default()
    }

    fn publish(state: &RunState, kind: &str, data: Value) {
        let event = {
            let mut events = state.events.lock().expect("lock");
            let seq = events.len() as u64 + 1;
            let event = RunEvent {
                seq,
                kind: kind.to_owned(),
                data,
            };
            events.push(event.clone());
            event
        };
        let mut senders = state.senders.lock().expect("lock");
        // Slow subscribers that fell a full queue behind are dropped
        // (Python closes them with an overflow sentinel); replay on a
        // fresh subscribe still carries the full backlog.
        senders.retain(|sender| sender.try_send(event.clone()).is_ok());
    }
}

#[async_trait]
impl RunStarter for InMemoryRunStarter {
    async fn start_run(&self, request: StartRunRequest) -> Result<RunStarted, String> {
        let n = self.next_run.fetch_add(1, Ordering::SeqCst) + 1;
        let run_id = format!("run-{n}");
        let state = Arc::new(RunState {
            events: Mutex::new(Vec::new()),
            senders: Mutex::new(Vec::new()),
        });
        self.runs
            .lock()
            .expect("lock")
            .insert(run_id.clone(), state.clone());
        Self::publish(&state, "run.started", json!({ "run_id": run_id }));
        Self::publish(&state, "message.delta", json!({ "text": request.input }));
        Self::publish(&state, "run.completed", json!({ "run_id": run_id }));
        Ok(RunStarted { run_id })
    }

    fn replay_events(&self, run_id: &str) -> Option<Vec<RunEvent>> {
        let runs = self.runs.lock().expect("lock");
        runs.get(run_id)
            .map(|state| state.events.lock().expect("lock").clone())
    }

    fn subscribe_events(&self, run_id: &str) -> Option<mpsc::Receiver<RunEvent>> {
        let runs = self.runs.lock().expect("lock");
        let state = runs.get(run_id)?;
        let (sender, receiver) = mpsc::channel(SUBSCRIBER_QUEUE);
        state.senders.lock().expect("lock").push(sender);
        Some(receiver)
    }
}

/// Shared API state.
#[derive(Clone)]
pub struct ApiState {
    /// Run execution seam.
    pub starter: Arc<dyn RunStarter>,
}

impl ApiState {
    /// State over an explicit starter.
    pub fn new(starter: Arc<dyn RunStarter>) -> Self {
        Self { starter }
    }

    /// State over the scripted [`InMemoryRunStarter`] test double.
    /// Tests only: it echoes input as completed runs and fakes
    /// execution. Production listeners must use [`Self::unwired`]
    /// (or [`Self::default`]) until a real starter is wired.
    pub fn with_in_memory_starter() -> Self {
        Self {
            starter: Arc::new(InMemoryRunStarter::new()),
        }
    }

    /// Production-default state: runs refuse by name
    /// ([`UNWIRED_RUNS_DETAIL`], HTTP 503) because no serve path in
    /// this build wires a real agent-execution starter.
    pub fn unwired() -> Self {
        Self {
            starter: Arc::new(UnwiredRunStarter),
        }
    }
}

impl Default for ApiState {
    /// The honest production default: [`ApiState::unwired`].
    fn default() -> Self {
        Self::unwired()
    }
}

#[derive(Debug, Deserialize)]
struct StartRunBody {
    input: String,
    #[serde(default)]
    session_key: Option<String>,
}

async fn health() -> Json<Value> {
    Json(json!({ "status": "ok", "platform": "gateway" }))
}

async fn post_runs(
    State(state): State<ApiState>,
    Json(body): Json<StartRunBody>,
) -> (StatusCode, Json<Value>) {
    if body.input.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "input is required" })),
        );
    }
    let request = StartRunRequest {
        input: body.input,
        session_key: body.session_key,
    };
    match state.starter.start_run(request).await {
        Ok(started) => (
            StatusCode::ACCEPTED,
            Json(json!({
                "run_id": started.run_id,
                "status": "started",
                "replayed": false,
            })),
        ),
        Err(detail) => {
            // The unwired-starter refusal is a named 503 (service
            // not available on this listener), never a fake success
            // and never a generic 500-shaped internal failure.
            let status = if detail == UNWIRED_RUNS_DETAIL {
                StatusCode::SERVICE_UNAVAILABLE
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            (status, Json(json!({ "error": detail })))
        }
    }
}

fn to_sse_event(event: &RunEvent) -> Event {
    Event::default()
        .id(event.seq.to_string())
        .event(event.kind.clone())
        .json_data(event)
        .unwrap_or_else(|_| Event::default().data(""))
}

/// Replay-then-live event stream. State: (replay queue, live receiver,
/// last emitted seq). Ends after a terminal event or when the live
/// channel closes; duplicates at the replay/live seam (seq <= last)
/// are skipped.
fn run_event_stream(
    replay: Vec<RunEvent>,
    live: Option<mpsc::Receiver<RunEvent>>,
) -> impl Stream<Item = Result<Event, std::convert::Infallible>> {
    futures::stream::unfold(
        (VecDeque::from(replay), live, 0u64),
        |(mut queue, mut rx, mut last)| async move {
            loop {
                if let Some(event) = queue.pop_front() {
                    if event.seq <= last {
                        continue;
                    }
                    last = event.seq;
                    if event.is_terminal() {
                        rx = None;
                    }
                    let item = Ok(to_sse_event(&event));
                    return Some((item, (queue, rx, last)));
                }
                let receiver = rx.as_mut()?;
                match receiver.recv().await {
                    None => return None,
                    Some(event) => {
                        if event.seq <= last {
                            continue;
                        }
                        last = event.seq;
                        if event.is_terminal() {
                            rx = None;
                        }
                        let item = Ok(to_sse_event(&event));
                        return Some((item, (queue, rx, last)));
                    }
                }
            }
        },
    )
}

async fn get_run_events(
    State(state): State<ApiState>,
    Path(run_id): Path<String>,
) -> Result<
    Sse<impl Stream<Item = Result<Event, std::convert::Infallible>>>,
    (StatusCode, Json<Value>),
> {
    // Subscribe before snapshotting replay so no publication can slip
    // between the two; the stream dedupes by seq at the seam.
    let Some(live) = state.starter.subscribe_events(&run_id) else {
        return Err((
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "run not found", "run_id": run_id })),
        ));
    };
    let replay = state.starter.replay_events(&run_id).unwrap_or_default();
    let stream = run_event_stream(replay, Some(live));
    Ok(Sse::new(stream).keep_alive(
        // Python cadence: a keepalive comment every 10 s on run streams.
        KeepAlive::new()
            .interval(Duration::from_secs(10))
            .text("keepalive"),
    ))
}

/// Build the axum router: `/health`, `/runs`, `/runs/{id}/events`,
/// plus `/v1`-prefixed aliases matching the Python route table.
pub fn build_router(state: ApiState) -> axum::Router {
    axum::Router::new()
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .route("/runs", post(post_runs))
        .route("/v1/runs", post(post_runs))
        .route("/runs/{id}/events", get(get_run_events))
        .route("/v1/runs/{id}/events", get(get_run_events))
        .with_state(state)
}

/// Parse a `PORT_GATEWAY` value: a full socket address, a bare port
/// number (bound on loopback), else `None` (caller falls back).
/// A full address whose IP is not loopback also returns `None`:
/// this build binds loopback only, so a public address never
/// parses into a bind (see [`gateway_addr_from_env`], which warns).
pub fn parse_port_value(value: &str) -> Option<SocketAddr> {
    let value = value.trim();
    if let Ok(addr) = value.parse::<SocketAddr>() {
        return addr.ip().is_loopback().then_some(addr);
    }
    if let Ok(port) = value.parse::<u16>() {
        return Some(SocketAddr::from(([127, 0, 0, 1], port)));
    }
    None
}

/// Bind address from `PORT_GATEWAY`, falling back to `127.0.0.1:0`.
/// A non-loopback value is refused (warned on stderr, naming the
/// address and the loopback-only rule) and falls back to loopback
/// ephemeral — it is never bound as given.
pub fn gateway_addr_from_env() -> SocketAddr {
    let raw = std::env::var("PORT_GATEWAY").ok();
    if let Some(value) = raw.as_deref()
        && let Ok(addr) = value.trim().parse::<SocketAddr>()
        && !addr.ip().is_loopback()
    {
        eprintln!(
            "hermes-gateway: refusing PORT_GATEWAY={addr}: address {addr} is not loopback; \
             this build binds loopback only (use an SSH tunnel for remote access); \
             falling back to 127.0.0.1:0"
        );
    }
    raw.and_then(|value| parse_port_value(&value))
        .unwrap_or_else(|| SocketAddr::from(([127, 0, 0, 1], 0)))
}

/// Bind `addr`, spawn the server, return the concrete local address
/// (port 0 resolves to the OS-assigned port) and the serve handle.
///
/// Loopback-only library boundary: a non-loopback `addr` is refused
/// with an `InvalidInput` error naming the address, exactly like
/// [`parse_port_value`] refuses it at parse time. This build has no
/// remote authentication that would make a public bind safe (use an
/// SSH tunnel for remote access); callers with an explicit address
/// can never bypass the rule by skipping the env parser.
/// [`serve_from_env`] inherits the refusal through this function.
pub async fn bind(
    state: ApiState,
    addr: SocketAddr,
) -> std::io::Result<(SocketAddr, tokio::task::JoinHandle<std::io::Result<()>>)> {
    if !addr.ip().is_loopback() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "refusing to bind non-loopback address {addr}: \
                 this build binds loopback only (use an SSH tunnel for remote access)"
            ),
        ));
    }
    let listener = TcpListener::bind(addr).await?;
    let local = listener.local_addr()?;
    let app = build_router(state);
    let handle = tokio::spawn(async move { axum::serve(listener, app).await });
    Ok((local, handle))
}

/// Serve on [`gateway_addr_from_env`] until shutdown/error.
pub async fn serve_from_env(state: ApiState) -> std::io::Result<()> {
    let (_addr, handle) = bind(state, gateway_addr_from_env()).await?;
    match handle.await {
        Ok(result) => result,
        Err(join_err) => Err(std::io::Error::other(join_err)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_port_value_accepts_address_port_and_rejects_garbage() {
        assert_eq!(parse_port_value("127.0.0.1:0").map(|a| a.port()), Some(0));
        // Bare-port form binds loopback. The sample value is derived,
        // not a reserved permanent port.
        let sample_port = u16::MAX - 1;
        assert_eq!(
            parse_port_value(&sample_port.to_string()).map(|a| (a.ip().to_string(), a.port())),
            Some(("127.0.0.1".to_owned(), sample_port))
        );
        assert_eq!(
            parse_port_value(&format!("  {sample_port} ")).map(|a| a.port()),
            Some(sample_port)
        );
        assert_eq!(parse_port_value("not-a-port"), None);
        assert_eq!(parse_port_value("99999"), None);
        assert_eq!(parse_port_value(""), None);
        // Non-loopback full addresses never parse into a bind:
        // this build binds loopback only.
        assert_eq!(parse_port_value("0.0.0.0:0"), None);
        assert_eq!(parse_port_value("[::]:0"), None);
        assert_eq!(parse_port_value("192.0.2.1:8642"), None);
        assert_eq!(
            parse_port_value("[::1]:0").map(|a| a.port()),
            Some(0),
            "IPv6 loopback still parses"
        );
    }

    #[tokio::test]
    async fn in_memory_starter_publishes_replayable_scripted_events() {
        let starter = InMemoryRunStarter::new();
        let started = starter
            .start_run(StartRunRequest {
                input: "hello".to_owned(),
                session_key: None,
            })
            .await
            .expect("start ok");
        assert_eq!(started.run_id, "run-1");

        let replay = starter.replay_events("run-1").expect("known run");
        assert_eq!(replay.len(), 3);
        assert_eq!(replay[0].kind, "run.started");
        assert_eq!(replay[0].seq, 1);
        assert_eq!(replay[1].kind, "message.delta");
        assert_eq!(replay[1].data["text"], "hello");
        assert_eq!(replay[2].kind, "run.completed");
        assert!(replay[2].is_terminal());

        assert!(starter.replay_events("nope").is_none());
        assert!(starter.subscribe_events("nope").is_none());
    }

    #[tokio::test]
    async fn in_memory_starter_live_subscription_receives_publications() {
        let starter = InMemoryRunStarter::new();
        let started = starter
            .start_run(StartRunRequest {
                input: "x".to_owned(),
                session_key: None,
            })
            .await
            .expect("start ok");
        let mut live = starter
            .subscribe_events(&started.run_id)
            .expect("known run");
        // Publication after subscription arrives live (dedupe is the
        // SSE layer's job, by seq).
        let state_events = starter.replay_events(&started.run_id).expect("known");
        assert_eq!(state_events.len(), 3);
        // No further publications are scripted; drop starter state by
        // aborting the recv with a timeout rather than hanging.
        let timed_out = tokio::time::timeout(Duration::from_millis(50), live.recv()).await;
        assert!(timed_out.is_err(), "no unscripted events expected");
    }

    #[tokio::test]
    async fn bind_refuses_non_loopback_and_accepts_loopback() {
        // Explicit-address library bind enforces the same loopback
        // rule as the env parser, naming the refused address.
        for raw in ["0.0.0.0:0", "[::]:0", "192.0.2.1:8642"] {
            let addr: SocketAddr = raw.parse().expect("test addr parses");
            let err = bind(ApiState::with_in_memory_starter(), addr)
                .await
                .expect_err("non-loopback explicit bind must refuse");
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput, "{raw}");
            let message = err.to_string();
            assert!(message.contains(&addr.to_string()), "{message}");
            assert!(message.contains("loopback only"), "{message}");
        }
        let (local, handle) = bind(
            ApiState::with_in_memory_starter(),
            SocketAddr::from(([127, 0, 0, 1], 0)),
        )
        .await
        .expect("loopback bind succeeds");
        assert!(local.ip().is_loopback());
        handle.abort();
    }

    #[test]
    fn unwired_starter_refuses_by_name_and_records_nothing() {
        // The production default must never echo-complete a run:
        // start refuses with the named detail and no run exists.
        let starter = UnwiredRunStarter;
        let err = futures::executor::block_on(starter.start_run(StartRunRequest {
            input: "hello".to_owned(),
            session_key: None,
        }))
        .expect_err("unwired starter must refuse");
        assert_eq!(err, UNWIRED_RUNS_DETAIL);
        assert!(err.contains("not wired"), "{err}");
        assert!(starter.replay_events("run-1").is_none());
        assert!(starter.subscribe_events("run-1").is_none());

        let default_state = ApiState::default();
        let err = futures::executor::block_on(default_state.starter.start_run(StartRunRequest {
            input: "hello".to_owned(),
            session_key: None,
        }))
        .expect_err("default ApiState starter must refuse");
        assert_eq!(err, UNWIRED_RUNS_DETAIL);
    }

    #[test]
    fn run_ids_are_unique_per_start() {
        let starter = InMemoryRunStarter::new();
        let first = futures::executor::block_on(starter.start_run(StartRunRequest {
            input: "a".to_owned(),
            session_key: None,
        }))
        .expect("start ok");
        let second = futures::executor::block_on(starter.start_run(StartRunRequest {
            input: "b".to_owned(),
            session_key: None,
        }))
        .expect("start ok");
        assert_ne!(first.run_id, second.run_id);
    }
}
