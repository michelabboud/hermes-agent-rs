//! OpenAI-compatible HTTP API server (wave 11.3, B6-6): the Rust port
//! of Python's `gateway/platforms/api_server.py` surface that this
//! build actually serves — `POST /v1/chat/completions` (streaming SSE
//! and non-streaming), `GET /v1/models`, `POST /v1/runs` plus status,
//! events and stop, and `GET /health`.
//!
//! Agent execution sits behind the [`RunStarter`] seam defined here.
//! This crate deliberately does NOT depend on `hermes-agent` (the
//! production direction is `hermes-daemon -> hermes-agent`, and
//! `hermes-daemon -> hermes-gateway`): the integration stage wires a
//! real starter in the daemon over
//! `hermes_agent::turn_factory::run_unattended_turn_cancellable`,
//! which takes a single prompt, a cooperative
//! `hermes_agent::CancellationToken`, and returns a typed outcome
//! with no streaming callbacks and no token usage. A starter built
//! on it therefore flattens [`TurnRequest::prompt_text`] into that
//! one prompt, forwards no incremental deltas (or synthesizes none),
//! and reports zero usage — each such gap is the integrating
//! starter's named limitation, never papered over by this layer:
//! this router only shapes bytes from what the starter produced.
//!
//! The DEFAULT starter is [`UnwiredTurnStarter`]: every turn endpoint
//! refuses by name with HTTP 503 ([`UNWIRED_TURN_DETAIL`]) and
//! nothing is echoed or faked, on any path (chat non-streaming, chat
//! streaming, runs). This mirrors the wave-11.1 rule in
//! [`crate::api`] where `UnwiredRunStarter` is the production
//! default. [`ScriptedTurnStarter`] exists only in tests.
//!
//! Wire shapes mirror upstream bodies, by file and line at the time
//! of writing (Python tree `gateway/platforms/`):
//!
//! - Error envelopes: `_openai_error` (`api_server.py:737-740`),
//!   the bare `_invalid_request` shape (`api_server.py:751-753`),
//!   and the auth failure body (`api_server.py:1405-1409`).
//! - Auth: `_check_auth` (`api_server.py:1411-1431`) — an empty
//!   configured key accepts any caller (this listener binds
//!   loopback only, see [`bind`]); a configured key requires
//!   `Authorization: Bearer <key>`, compared in constant time. The
//!   key is supplied at router construction by the integration
//!   stage (from gateway config / profile secrets), mirroring how
//!   the daemon passes its dashboard token through state
//!   (`hermes-daemon/src/state.rs:118-127`); this module never
//!   reads the process environment for it.
//! - Chat completions: `api_server_openai_routes.py:867-1064`
//!   (validation, session headers, non-streaming body at
//!   `:1046-1051`, hard-fail 502 at `:1036-1044`) and the SSE writer
//!   at `:1157-1252` (role chunk, content/reasoning chunks,
//!   `hermes.tool.progress` / `hermes.status` named events, final
//!   chunk with usage, `data: [DONE]`). Message parsing follows
//!   `_parse_chat_messages` (`:714-735`) and the content
//!   normalization in `api_server.py:362-500`.
//! - Session continuity: `X-Hermes-Session-Id` (explicit ids echo
//!   back verbatim) and `X-Hermes-Session-Key`
//!   (`api_server.py:1653-1672`). Both headers REQUIRE a configured
//!   API key (403 otherwise, upstream `:904-911` and `:1660-1666`);
//!   ids are capped at 256 chars (`api_server.py:1595`). Header-less
//!   turns do NOT reuse upstream's bare
//!   `api-<sha256(system + first_user)[:16]>` derivation
//!   (`api_server.py:876-888`) on their own: two independent clients
//!   with the same opening would otherwise share one persisted
//!   transcript (Hexe #5 H2). The derived key binds the caller
//!   principal scope (a fingerprint of the configured API key, or
//!   the loopback-trust principal when no key is configured) and a
//!   per-request nonce, so independent requests never share history.
//!   Continuity exists only where the client asked for it: an
//!   explicit session id, or a declared session key (which seeds the
//!   derivation stably within that caller's scope). Explicit
//!   continuations resolve to a principal-scoped store key (see
//!   [`scoped_store_session_id`]), so another principal presenting
//!   the same raw id lands on its own empty transcript, never the
//!   owner's.
//! - Runs: `api_server_runs.py:805-938` (202 admission body
//!   `:587-593`, input parsing `:755-765`, history validation
//!   `:540-549`), pollable status built by `_set_run_status`
//!   (`:349-374`), SSE events (`:1294-1384`, payload shape
//!   `_run_event` `:263-265` plus `seq`), terminal mapping
//!   `terminal_run_status` (`:268-287`), and stop (`:1546-1576`).
//!   Upstream names cancellation `stop`; this router also accepts
//!   `POST /v1/runs/{id}/cancel` as an alias for the same handler.
//! - Models: `api_server.py:2317-2332` — primary advertised model
//!   plus configured aliases, `{id, object: "model", created,
//!   owned_by: "hermes", permission: [], root, parent}`. A request
//!   naming a model outside the advertised set is refused with a
//!   400 `model_not_found` envelope (the integration stage must
//!   advertise every model id it accepts, primary or alias).
//!
//! Named non-goals (each answers 404 `route_not_found`, never a
//! fake success): `/v1/responses`, `/v1/capabilities`,
//! `/api/sessions*`, `/api/jobs*`, `/v1/skills`, `/v1/toolsets`,
//! run approval/steer/clarify/resolve-unknown, profile-prefix
//! routing (`/p/<profile>/...`), room grants, and durable
//! (cross-process) run/idempotency stores — runs and idempotency
//! records live in memory for this process only, under the named
//! retention caps below. Run retention and run-idempotency
//! retention are coupled: evicting a terminal run also evicts its
//! idempotency entry, so an entry never outlives its run. A replay
//! arriving after that eviction executes fresh under a new run id
//! (`replayed: false`) — it never fabricates a `started` status
//! for a run id that would 404 on poll. Live-run admission is
//! bounded by [`MAX_LIVE_RUNS`]; past it, admission refuses with a
//! named 429. Chat `Idempotency-Key` IS honored in memory (same
//! key + same fingerprint replays, same key + different
//! fingerprint is a 409), mirroring runs; the key is reserved
//! BEFORE execution, so a concurrent same-key + same-body chat
//! refuses with an explicit 409 `idempotency_in_flight` instead
//! of running the starter a second time (the caller retries and
//! then replays the settled outcome). Reservations carry an
//! owner token: only the owning execution may settle or remove
//! them, pending entries are exempt from cache eviction, and
//! pending admission is capped separately (named 429
//! `too_many_pending_idempotency`). A streaming disconnect only
//! detaches the SSE writer — the spawned worker settles the
//! reservation when it finishes.

use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use axum::Json;
use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, Uri};
use axum::response::sse::{Event, KeepAlive};
use axum::response::{IntoResponse, Response, Sse};
use axum::routing::{get, post};
use futures::Stream;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokio::net::TcpListener;
use tokio::sync::mpsc;

/// Refusal detail when no real [`RunStarter`] is wired. The router
/// maps it to a named HTTP 503 on every turn endpoint.
pub const UNWIRED_TURN_DETAIL: &str = "agent turns are not wired on this listener: no turn starter is configured in this build; nothing was run";

/// Max length for `X-Hermes-Session-Id` / `X-Hermes-Session-Key`
/// header values (upstream `_MAX_SESSION_HEADER_LEN`).
pub const MAX_SESSION_HEADER_LEN: usize = 256;

/// Retained run records (in-memory idempotency/run stores).
/// Past the cap, the oldest terminal run evicts first; a live
/// oldest run is skipped so eviction never drops an active turn.
/// Evicting a run also evicts its idempotency entry (coupled
/// retention), so a later replay executes fresh instead of
/// resurrecting the evicted run id.
pub const MAX_RETAINED_RUNS: usize = 512;
/// Retained `/v1/runs` idempotency entries; oldest evicts first.
/// Aligned with [`MAX_RETAINED_RUNS`] so entries can never
/// outnumber — and, with the coupled eviction in
/// `ApiServerState::evict_runs`, never outlive — retained runs.
pub const MAX_RUN_IDEMPOTENCY_ENTRIES: usize = MAX_RETAINED_RUNS;
/// Live-run admission ceiling for `POST /v1/runs`: at most this
/// many non-terminal runs may exist at once. A new admission past
/// the ceiling refuses with a named 429 `too_many_live_runs`
/// instead of growing live state without bound. Reuses the
/// retained-run cap as the admission ceiling.
pub const MAX_LIVE_RUNS: usize = MAX_RETAINED_RUNS;
/// Retained chat-completions idempotency entries; oldest first.
/// Pending (in-flight) entries are exempt from this eviction:
/// only the oldest settled entry evicts, so filling the cache
/// can never drop a live reservation.
pub const MAX_CHAT_IDEMPOTENCY_ENTRIES: usize = 1024;
/// Live chat-idempotency reservations admitted at once. Pending
/// entries are never evicted to make room, so admission is
/// bounded separately: a new reservation past this cap refuses
/// with a named 429 `too_many_pending_idempotency` instead of
/// growing in-flight state without bound.
pub const MAX_CHAT_PENDING_IDEMPOTENCY_ENTRIES: usize = 128;
/// Per-run SSE replay backlog (upstream `_RunStream.BACKLOG_LIMIT`).
pub const MAX_RUN_EVENT_BACKLOG: usize = 1000;
/// Per-subscriber SSE queue (upstream `_RunStream.SUBSCRIBER_QUEUE_LIMIT`):
/// a subscriber that falls this far behind is detached (its sender
/// is dropped); the retained backlog still replays on reconnect.
pub const RUN_SUBSCRIBER_QUEUE_LIMIT: usize = 256;
/// Starter-to-router turn-event channel capacity: a starter that
/// publishes faster than the router drains blocks at this bound
/// instead of growing memory without limit.
pub const TURN_EVENT_QUEUE_LIMIT: usize = 256;

/// Token counts for one turn, as reported by the starter. The
/// integration starter over `run_unattended_turn_cancellable`
/// currently has no usage to report and must pass zeroes (which
/// surface as zeroes — counted from the turn result, never
/// invented here).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TurnUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
}

impl TurnUsage {
    /// OpenAI chat `usage` block (upstream `_chat_usage_payload`,
    /// `api_server.py:594-597`): prompt/completion/total. A zero
    /// total with nonzero parts is summed so the block stays
    /// internally consistent.
    pub fn chat_payload(&self) -> Value {
        let total = if self.total_tokens == 0 {
            self.prompt_tokens + self.completion_tokens
        } else {
            self.total_tokens
        };
        json!({
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": total,
        })
    }

    /// Agent-history usage shape used on run status/events
    /// (upstream usage dict keys `input_tokens`/`output_tokens`).
    pub fn run_payload(&self) -> Value {
        let total = if self.total_tokens == 0 {
            self.prompt_tokens + self.completion_tokens
        } else {
            self.total_tokens
        };
        json!({
            "input_tokens": self.prompt_tokens,
            "output_tokens": self.completion_tokens,
            "total_tokens": total,
        })
    }
}

/// One normalized conversation message handed to a starter: a role
/// (`user`/`assistant`; system text lives in
/// [`TurnRequest::system_prompt`]) and its flattened text content.
/// Image parts are carried separately in
/// [`TurnRequest::image_urls`]; a starter that cannot accept images
/// must refuse by name rather than silently drop them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessageInput {
    pub role: String,
    pub content: String,
}

/// One turn for [`RunStarter::execute_turn`]: the resolved pieces
/// of a chat-completions or runs request. `history` excludes the
/// last message (that is `user_message`), matching upstream
/// `run_kwargs` (`api_server_openai_routes.py:950-954`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnRequest {
    /// Ephemeral system prompt (all system messages joined).
    pub system_prompt: Option<String>,
    /// Prior user/assistant messages, oldest first.
    pub history: Vec<ChatMessageInput>,
    /// Final user message text (the turn's input).
    pub user_message: String,
    /// Image URLs from `image_url`/`input_image` content parts.
    pub image_urls: Vec<String>,
    /// Resolved target session: the explicitly provided
    /// `X-Hermes-Session-Id` / body `session_id`, else the
    /// fingerprint-derived id (chat) or the run id (runs).
    pub session_id: String,
    /// True when the client addressed `session_id` explicitly.
    /// Upstream then loads persisted history for that session
    /// instead of trusting the body (`:919-932`); the integrating
    /// starter owns the profile store and honors this flag.
    pub history_from_session: bool,
    /// Declared conversation key (`X-Hermes-Session-Key`): scopes
    /// long-term memory per channel, independent of `session_id`.
    /// Resolution to a live session is the starter/store owner's
    /// job (upstream `_declared_conversation_session`).
    pub session_key: Option<String>,
    /// Client-requested advertised model id, if any.
    pub model: Option<String>,
    /// Caller principal scope: a SHA-256 fingerprint (never the
    /// credential itself) of the profile + expected API key this
    /// listener authenticated, mirroring upstream
    /// `_run_idempotency_scope` (`api_server_runs.py:457-465`); the
    /// empty-key loopback listener uses a fixed local principal.
    /// Starters MUST bind persisted transcripts to this scope (see
    /// [`scoped_store_session_id`]) so one principal's explicit
    /// continuation never loads another principal's history.
    pub principal_scope: String,
}

impl TurnRequest {
    /// Flatten to the single-prompt shape
    /// `run_unattended_turn_cancellable` accepts: system prompt,
    /// then `role: content` history lines, then the user message.
    /// This is a lossy projection for starters with no structured
    /// conversation API; structured starters should use the fields
    /// directly. Image URLs are appended as explicit markers —
    /// never silently dropped — so a text-only starter surfaces
    /// them in the prompt instead of pretending they were seen as
    /// images.
    pub fn prompt_text(&self) -> String {
        let mut out = String::new();
        if let Some(system) = &self.system_prompt
            && !system.is_empty()
        {
            out.push_str(system);
            out.push('\n');
        }
        for message in &self.history {
            out.push_str(&message.role);
            out.push_str(": ");
            out.push_str(&message.content);
            out.push('\n');
        }
        out.push_str(&self.user_message);
        for url in &self.image_urls {
            out.push_str("\n[image: ");
            out.push_str(url);
            out.push(']');
        }
        out
    }
}

/// Incremental events a starter may publish while a turn runs.
/// Send failures on the events channel are non-fatal by contract
/// (the SSE client may be gone); cancellation is signalled through
/// [`CancelFlag`], which cooperative starters check at iteration
/// and tool-dispatch boundaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnEvent {
    /// Assistant text delta (upstream `stream_delta_callback`).
    TextDelta(String),
    /// Reasoning delta, mapped to `delta.reasoning_content` on
    /// the chat stream (upstream `__reasoning__`, `:1183-1186`).
    ReasoningDelta(String),
    /// Tool lifecycle, mapped to the `hermes.tool.progress` SSE
    /// event on chat streams and `tool.started`/`tool.completed`
    /// run events on run streams.
    ToolProgress {
        tool: String,
        tool_call_id: String,
        /// `"running"` or `"completed"` (upstream spellings).
        status: String,
        label: Option<String>,
        emoji: Option<String>,
    },
    /// Lifecycle/status notice, mapped to the `hermes.status` SSE
    /// event (upstream `__status__`, `:1187-1188`).
    Status { kind: String, text: String },
}

/// Cooperative cancellation flag handed to every turn. The
/// integration starter bridges it to the agentloop cancellation
/// token (e.g. a watcher task) so stop/disconnect settles the
/// turn interrupted instead of letting tools keep executing.
#[derive(Debug, Clone, Default)]
pub struct CancelFlag {
    inner: Arc<AtomicBool>,
}

impl CancelFlag {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.inner.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.inner.load(Ordering::SeqCst)
    }
}

/// Terminal outcome of one [`RunStarter::execute_turn`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnOutcome {
    /// Final assistant text. Empty on a hard failure with no text.
    pub text: String,
    /// Token usage counted by the starter (zeroes when unknown).
    pub usage: TurnUsage,
    /// The turn finished normally (upstream `completed`).
    pub completed: bool,
    /// The turn produced partial output (upstream `partial`).
    pub partial: bool,
    /// The turn failed (upstream `failed`).
    pub failed: bool,
    /// The turn was interrupted (upstream `interrupted`).
    pub interrupted: bool,
    /// Machine exit reason (`budget_exhausted`, …) when known.
    pub turn_exit_reason: Option<String>,
    /// Live session id when the starter resolved/rotated one;
    /// echoed in `X-Hermes-Session-Id` (upstream
    /// `result.get("session_id", session_id)`, `:1031`).
    pub session_id: Option<String>,
    /// Human-readable failure detail when `failed`/`partial`
    /// (or the hard-fail envelope message). Starters must supply
    /// text that is safe to cross the HTTP boundary.
    pub error_message: Option<String>,
}

impl TurnOutcome {
    /// Budget-capped turns report `length`, mirroring upstream
    /// `_budget_exhausted` (`api_server_openai_routes.py:77-83`).
    pub fn budget_exhausted(&self) -> bool {
        self.turn_exit_reason.as_deref().is_some_and(|reason| {
            reason.starts_with("budget_exhausted") || reason.starts_with("max_iterations_reached(")
        })
    }

    /// Run terminal status, upstream `terminal_run_status`
    /// (`api_server_runs.py:268-287`): `cancelled` when
    /// interrupted, `completed` when finished, else `failed`.
    pub fn terminal_status(&self) -> &'static str {
        let finished = !self.interrupted && !self.failed && !self.partial && self.completed;
        if self.interrupted {
            "cancelled"
        } else if finished {
            "completed"
        } else {
            "failed"
        }
    }

    /// OpenAI `finish_reason`, upstream `_finish_reason`
    /// (`api_server_openai_routes.py:85-99`).
    pub fn finish_reason(&self) -> &'static str {
        let has_error = self.error_message.as_deref().is_some_and(|m| !m.is_empty());
        if self.partial
            && self
                .error_message
                .as_deref()
                .is_some_and(|m| m.to_lowercase().contains("truncat"))
        {
            return "length";
        }
        if self.failed || (!self.completed && has_error) {
            return "error";
        }
        if self.budget_exhausted() {
            return "length";
        }
        if !self.completed { "cancelled" } else { "stop" }
    }

    /// Upstream `_hermes_extras` (`:148-153`) for incomplete turns.
    pub fn hermes_extras(&self) -> Value {
        let finish = self.finish_reason();
        let error_code = if self.budget_exhausted() && finish == "length" {
            "iteration_budget_exhausted"
        } else if finish == "length" {
            "output_truncated"
        } else {
            "agent_error"
        };
        json!({
            "completed": self.completed && !self.interrupted,
            "partial": self.partial,
            "failed": self.failed,
            "error": self.error_message.clone().unwrap_or_default(),
            "error_code": error_code,
        })
    }
}

/// Agent-execution seam for every turn endpoint in this module
/// (chat completions and runs share one starter).
///
/// Contract for implementations:
/// - Run the turn for `request`, publish incremental events on
///   `events` as they happen (send errors are non-fatal: record
///   them and continue), and check `cancel` cooperatively —
///   stop/disconnect must settle the turn interrupted promptly.
/// - Return the terminal [`TurnOutcome`]; `Err(detail)` is an
///   internal failure whose detail must be safe to cross the HTTP
///   boundary (never echo secrets or raw provider payloads).
///   Returning `Err(UNWIRED_TURN_DETAIL)` maps to a named 503.
/// - Never fabricate a completion: a turn that did not run must
///   be an `Err`, not an echo.
#[async_trait]
pub trait RunStarter: Send + Sync {
    async fn execute_turn(
        &self,
        request: TurnRequest,
        events: mpsc::Sender<TurnEvent>,
        cancel: CancelFlag,
    ) -> Result<TurnOutcome, String>;

    /// True for the honest-refusal default: the router refuses
    /// every turn endpoint with 503 before spawning anything.
    fn is_unwired(&self) -> bool {
        false
    }
}

/// Honest default [`RunStarter`]: refuses every turn by name with
/// [`UNWIRED_TURN_DETAIL`] and records nothing. Production
/// listeners use this (via [`ApiServerState::unwired`] /
/// [`ApiServerState::default`]) until the integration stage wires
/// a real starter over `hermes-agent`'s turn factory.
#[derive(Debug, Default)]
pub struct UnwiredTurnStarter;

#[async_trait]
impl RunStarter for UnwiredTurnStarter {
    async fn execute_turn(
        &self,
        _request: TurnRequest,
        _events: mpsc::Sender<TurnEvent>,
        _cancel: CancelFlag,
    ) -> Result<TurnOutcome, String> {
        Err(UNWIRED_TURN_DETAIL.to_owned())
    }

    fn is_unwired(&self) -> bool {
        true
    }
}

/// One named error response: HTTP status plus the full JSON body.
/// Handlers return `Result<Response, ApiError>` and convert with
/// [`ApiError::into_response`].
pub struct ApiError {
    pub status: StatusCode,
    pub body: Value,
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body)).into_response()
    }
}

/// OpenAI-style error envelope (upstream `_openai_error`,
/// `api_server.py:737-740`).
fn openai_error(message: &str, err_type: &str, param: Option<&str>, code: Option<&str>) -> Value {
    json!({
        "error": {
            "message": message,
            "type": err_type,
            "param": param,
            "code": code,
        }
    })
}

fn error_response(
    status: StatusCode,
    message: &str,
    err_type: &str,
    param: Option<&str>,
    code: Option<&str>,
) -> ApiError {
    ApiError {
        status,
        body: openai_error(message, err_type, param, code),
    }
}

/// Bare `{error:{message,type}}` 400 (upstream `_invalid_request`,
/// `api_server.py:751-753`) used by the OpenAI-compatible
/// validators upstream uses it for.
fn invalid_request(message: &str) -> ApiError {
    ApiError {
        status: StatusCode::BAD_REQUEST,
        body: json!({ "error": { "message": message, "type": "invalid_request_error" } }),
    }
}

fn auth_failed() -> ApiError {
    // Upstream `_auth_failed_response` (`api_server.py:1405-1409`).
    ApiError {
        status: StatusCode::UNAUTHORIZED,
        body: json!({
            "error": {
                "message": "Invalid gateway API key (API_SERVER_KEY)",
                "type": "gateway_auth_error",
                "code": "gateway_auth_failed",
            }
        }),
    }
}

fn run_not_found(run_id: &str) -> ApiError {
    error_response(
        StatusCode::NOT_FOUND,
        &format!("Run not found: {run_id}"),
        "invalid_request_error",
        None,
        Some("run_not_found"),
    )
}

fn unwired_refusal() -> ApiError {
    error_response(
        StatusCode::SERVICE_UNAVAILABLE,
        UNWIRED_TURN_DETAIL,
        "server_error",
        None,
        Some("turn_starter_unwired"),
    )
}

/// Map a starter `Err(detail)` to its HTTP refusal: the unwired
/// detail is a named 503, anything else a 500 `server_error`.
/// Starter detail text is surfaced (starters contractually supply
/// boundary-safe text); it is never the client's own input echo
/// from this layer.
fn starter_error(detail: &str) -> ApiError {
    if detail == UNWIRED_TURN_DETAIL {
        unwired_refusal()
    } else {
        error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            detail,
            "server_error",
            None,
            None,
        )
    }
}

/// One extra advertised model (alias) for `GET /v1/models`,
/// mirroring upstream `model_routes` entries (`api_server.py:2329-2331`):
/// the client addresses `id`; `root` is the resolved model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelAlias {
    pub id: String,
    pub root: String,
}

/// Shared router state. Construction supplies everything the
/// integration stage owns — the starter, the bearer key, the
/// advertised model name(s), and the product version string —
/// mirroring how the daemon injects its dashboard token through
/// state (`hermes-daemon/src/state.rs:118-127`). This module
/// reads no environment and no secrets of its own.
#[derive(Clone)]
pub struct ApiServerState {
    /// Agent execution seam.
    pub starter: Arc<dyn RunStarter>,
    /// Bearer API key. Empty = loopback-trust (any caller on this
    /// loopback-only listener is accepted, upstream's no-key
    /// branch `api_server.py:1417-1419`); session-continuity and
    /// session-key headers still refuse 403 in that mode.
    pub api_key: String,
    /// Primary advertised model id (upstream `self._model_name`).
    pub model_name: String,
    /// Extra advertised aliases accepted alongside `model_name`.
    pub model_aliases: Vec<ModelAlias>,
    /// Product version for `GET /health`, when the integration
    /// stage supplies one; omitted from the body when `None`.
    pub version: Option<String>,
    runs: Arc<Mutex<HashMap<String, Arc<RunRecord>>>>,
    runs_order: Arc<Mutex<VecDeque<String>>>,
    idempotency: Arc<Mutex<HashMap<String, (String, String)>>>,
    idempotency_order: Arc<Mutex<VecDeque<String>>>,
    chat_idempotency: Arc<Mutex<HashMap<String, ChatIdempotencyEntry>>>,
    chat_idempotency_order: Arc<Mutex<VecDeque<String>>>,
    next_id: Arc<AtomicU64>,
}

/// Cached non-streaming wire response for chat idempotency replay:
/// HTTP status, flattened headers, body.
type CachedChatResponse = (u16, Vec<(String, String)>, Value);

/// One retained chat-completions idempotency response (in-memory;
/// bounded by [`MAX_CHAT_IDEMPOTENCY_ENTRIES`]). `response` is the
/// non-streaming wire replay (status, headers, body); `outcome` is
/// the streaming replay source. Only starter-produced outcomes are
/// stored — a starter `Err` (500) is never cached, so a retry runs.
///
/// `pending` marks the in-flight reservation recorded BEFORE the
/// starter runs: while set, a concurrent same-key request refuses
/// (409 `idempotency_in_flight` for the same fingerprint, 409
/// `idempotency_key_conflict` for a different one) instead of
/// executing the starter a second time. Completion replaces the
/// pending entry with the settled outcome; a starter `Err`
/// removes it so a retry executes fresh.
///
/// `owner_token` identifies the execution that owns a pending
/// reservation. Settlement and removal only apply when the
/// caller's token matches the current entry, so stale cleanup
/// from an earlier execution can never settle or remove a newer
/// reservation recorded under a reused key. Settled entries
/// carry no token.
#[derive(Clone)]
struct ChatIdempotencyEntry {
    fingerprint: String,
    response: Option<CachedChatResponse>,
    outcome: Option<TurnOutcome>,
    stream_session_headers: Option<HeaderMap>,
    pending: bool,
    owner_token: Option<String>,
}

impl ChatIdempotencyEntry {
    fn pending(fingerprint: String, owner_token: String) -> Self {
        Self {
            fingerprint,
            response: None,
            outcome: None,
            stream_session_headers: None,
            pending: true,
            owner_token: Some(owner_token),
        }
    }

    fn completed(
        fingerprint: String,
        response: Option<CachedChatResponse>,
        outcome: Option<TurnOutcome>,
    ) -> Self {
        Self {
            fingerprint,
            response,
            outcome,
            stream_session_headers: None,
            pending: false,
            owner_token: None,
        }
    }
}

/// Outcome of [`ApiServerState::decide_chat_idempotency`]: serve a
/// settled replay, or execute under a fresh in-flight reservation
/// the caller now holds.
enum ChatIdempotencyDecision {
    Replay(Box<ChatIdempotencyEntry>),
    /// Fresh in-flight reservation; the payload is its owner
    /// token, which alone may settle or remove it.
    Reserved(String),
}

impl ApiServerState {
    /// State over an explicit starter, bearer key, and primary
    /// model name.
    pub fn new(starter: Arc<dyn RunStarter>, api_key: &str, model_name: &str) -> Self {
        Self {
            starter,
            api_key: api_key.to_owned(),
            model_name: model_name.to_owned(),
            model_aliases: Vec::new(),
            version: None,
            runs: Arc::new(Mutex::new(HashMap::new())),
            runs_order: Arc::new(Mutex::new(VecDeque::new())),
            idempotency: Arc::new(Mutex::new(HashMap::new())),
            idempotency_order: Arc::new(Mutex::new(VecDeque::new())),
            chat_idempotency: Arc::new(Mutex::new(HashMap::new())),
            chat_idempotency_order: Arc::new(Mutex::new(VecDeque::new())),
            next_id: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Production-default state: the honest [`UnwiredTurnStarter`]
    /// refusal, loopback-trust auth, and upstream's fallback model
    /// name `hermes-agent` (`api_server.py:1310-1320`).
    pub fn unwired() -> Self {
        Self::new(Arc::new(UnwiredTurnStarter), "", "hermes-agent")
    }

    /// Builder: extra advertised model aliases.
    pub fn with_model_aliases(mut self, aliases: Vec<ModelAlias>) -> Self {
        self.model_aliases = aliases;
        self
    }

    /// Builder: product version for the health body.
    pub fn with_version(mut self, version: &str) -> Self {
        self.version = Some(version.to_owned());
        self
    }

    /// Every model id this listener accepts and advertises:
    /// primary first, then aliases (upstream models order).
    pub fn advertised_model_ids(&self) -> Vec<String> {
        let mut ids = vec![self.model_name.clone()];
        for alias in &self.model_aliases {
            if alias.id != self.model_name && !ids.contains(&alias.id) {
                ids.push(alias.id.clone());
            }
        }
        ids
    }

    /// Validate a client-requested model against the advertised
    /// set. `None`/empty means "the configured primary".
    fn validate_model(&self, requested: Option<&str>) -> Result<String, ApiError> {
        let Some(model) = requested.filter(|m| !m.is_empty()) else {
            return Ok(self.model_name.clone());
        };
        if self.advertised_model_ids().iter().any(|id| id == model) {
            return Ok(model.to_owned());
        }
        Err(error_response(
            StatusCode::BAD_REQUEST,
            &format!(
                "Unknown model '{model}'. Advertised models: {}",
                self.advertised_model_ids().join(", ")
            ),
            "invalid_request_error",
            Some("model"),
            Some("model_not_found"),
        ))
    }

    /// Bearer check (upstream `_check_auth`, `api_server.py:1411-1431`).
    /// Constant-time comparison, same idiom as the gateway webhook
    /// verifier (`webhook.rs:88`).
    fn check_auth(&self, headers: &HeaderMap) -> Result<(), ApiError> {
        if self.api_key.is_empty() {
            return Ok(());
        }
        let presented = headers
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.strip_prefix("Bearer "))
            .map(str::trim)
            .unwrap_or("");
        let expected = self.api_key.as_bytes();
        let provided = presented.as_bytes();
        if expected.len() == provided.len() && expected.ct_eq(provided).into() {
            Ok(())
        } else {
            Err(auth_failed())
        }
    }

    /// Caller principal scope for every authenticated route on
    /// this listener (upstream `_run_idempotency_scope`,
    /// `api_server_runs.py:457-465`): SHA-256 of the profile name
    /// (`default` — this build serves no profile prefixes) and the
    /// expected API key, or the fixed loopback principal when no
    /// key is configured. The credential itself never leaves this
    /// hash.
    pub fn principal_scope(&self) -> String {
        let key_part = if self.api_key.is_empty() {
            "unauthenticated-loopback"
        } else {
            self.api_key.as_str()
        };
        let digest = Sha256::digest(format!("default\0{key_part}").as_bytes());
        digest.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn get_run(&self, run_id: &str) -> Option<Arc<RunRecord>> {
        self.runs.lock().expect("runs lock").get(run_id).cloned()
    }

    /// Register a run record and evict past [`MAX_RETAINED_RUNS`]:
    /// oldest terminal runs go first (live runs are never evicted;
    /// if every retained run is live the map temporarily exceeds
    /// the cap rather than dropping an active turn).
    #[cfg(test)]
    fn insert_run(&self, record: Arc<RunRecord>) {
        let run_id = record.run_id.clone();
        {
            let mut runs = self.runs.lock().expect("runs lock");
            runs.insert(run_id.clone(), record);
        }
        self.runs_order
            .lock()
            .expect("runs order lock")
            .push_back(run_id.clone());
        self.evict_runs();
    }

    fn evict_runs(&self) {
        loop {
            let victim = {
                let runs = self.runs.lock().expect("runs lock");
                if runs.len() <= MAX_RETAINED_RUNS {
                    break;
                }
                let order = self.runs_order.lock().expect("runs order lock");
                order
                    .iter()
                    .find(|id| runs.get(*id).is_some_and(|existing| existing.is_terminal()))
                    .cloned()
            };
            let Some(victim) = victim else { break };
            self.runs.lock().expect("runs lock").remove(&victim);
            {
                let mut order = self.runs_order.lock().expect("runs order lock");
                if let Some(pos) = order.iter().position(|id| *id == victim) {
                    order.remove(pos);
                }
            }
            // Coupled retention: the evicted run's idempotency
            // entry goes with it, so a replay can never resurrect
            // (or fabricate a status for) a run id that is gone.
            self.remove_idempotency_for_run(&victim);
        }
    }

    /// Drop every run-idempotency entry pointing at `run_id`
    /// (coupled retention, see [`Self::evict_runs`]). Holds
    /// `idempotency -> idempotency_order` together so a concurrent
    /// insert cannot lose its order entry.
    fn remove_idempotency_for_run(&self, run_id: &str) {
        let mut idem = self.idempotency.lock().expect("idempotency lock");
        let victims: Vec<String> = idem
            .iter()
            .filter(|(_, (_, existing_run_id))| existing_run_id == run_id)
            .map(|(key, _)| key.clone())
            .collect();
        if victims.is_empty() {
            return;
        }
        for victim in &victims {
            idem.remove(victim);
        }
        let mut order = self
            .idempotency_order
            .lock()
            .expect("idempotency order lock");
        order.retain(|key| !victims.contains(key));
    }

    /// Record one run-idempotency reservation, evicting oldest
    /// entries past [`MAX_RUN_IDEMPOTENCY_ENTRIES`].
    #[cfg(test)]
    fn insert_run_idempotency(&self, scoped_key: String, fingerprint: String, run_id: String) {
        {
            let mut idem = self.idempotency.lock().expect("idempotency lock");
            idem.insert(scoped_key.clone(), (fingerprint, run_id));
            self.idempotency_order
                .lock()
                .expect("idempotency order lock")
                .push_back(scoped_key);
        }
        self.evict_run_idempotency();
    }

    /// Evict oldest run-idempotency entries past the cap, but
    /// only entries whose run is terminal or gone (coupled
    /// retention, see [`Self::evict_runs`]): an entry pointing at
    /// a live run is never evicted, so filling the cache cannot
    /// drop a live run's reservation and let a replay execute
    /// the starter a second time. If every entry points at a
    /// live run the map temporarily exceeds the cap.
    /// Strict lock order: `runs -> idempotency -> idempotency_order`.
    fn evict_run_idempotency(&self) {
        let runs = self.runs.lock().expect("runs lock");
        let mut idem = self.idempotency.lock().expect("idempotency lock");
        if idem.len() <= MAX_RUN_IDEMPOTENCY_ENTRIES {
            return;
        }
        let mut order = self
            .idempotency_order
            .lock()
            .expect("idempotency order lock");
        while idem.len() > MAX_RUN_IDEMPOTENCY_ENTRIES {
            let Some(pos) = order.iter().position(|key| {
                idem.get(key)
                    .is_some_and(|(_, run_id)| runs.get(run_id).is_none_or(|r| r.is_terminal()))
            }) else {
                break;
            };
            let victim = order.remove(pos).expect("valid index");
            idem.remove(&victim);
        }
    }

    /// Decide one keyed chat request under a single lock
    /// acquisition: replay a settled entry, refuse a fingerprint
    /// conflict or an in-flight duplicate, or record the
    /// in-flight reservation BEFORE the caller executes anything.
    /// The unwired refusal is decided here too, so a refused
    /// caller never leaves a reservation behind.
    fn decide_chat_idempotency(
        &self,
        scoped_key: &str,
        fingerprint: &str,
        stream: bool,
    ) -> Result<ChatIdempotencyDecision, ApiError> {
        let mut cache = self.chat_idempotency.lock().expect("chat idempotency lock");
        let pending_count = cache.values().filter(|entry| entry.pending).count();
        let pending_full = || {
            error_response(
                StatusCode::TOO_MANY_REQUESTS,
                &format!(
                    "Too many in-flight chat requests holding idempotency \
                     reservations: admission is capped at \
                     {MAX_CHAT_PENDING_IDEMPOTENCY_ENTRIES} pending reservations; \
                     retry after one settles"
                ),
                "server_error",
                None,
                Some("too_many_pending_idempotency"),
            )
        };
        match cache.get(scoped_key).cloned() {
            Some(entry) if entry.fingerprint != fingerprint => Err(error_response(
                StatusCode::CONFLICT,
                "Idempotency-Key was already used with a different request payload",
                "invalid_request_error",
                None,
                Some("idempotency_key_conflict"),
            )),
            Some(entry) if entry.pending => Err(error_response(
                StatusCode::CONFLICT,
                "Idempotency-Key request is already in flight; retry after it settles",
                "invalid_request_error",
                None,
                Some("idempotency_in_flight"),
            )),
            Some(entry) => {
                if !stream && entry.response.is_none() {
                    // Settled streaming-origin entry with no
                    // non-streaming wire replay: re-reserve the
                    // key in-flight so this execution is
                    // single-flight too, then run fresh. The
                    // re-reservation counts against the pending
                    // cap and carries a fresh owner token; the
                    // unwired refusal leaves the settled entry
                    // untouched.
                    if self.starter.is_unwired() {
                        return Err(unwired_refusal());
                    }
                    if pending_count >= MAX_CHAT_PENDING_IDEMPOTENCY_ENTRIES {
                        return Err(pending_full());
                    }
                    let owner_token = self.mint_id("idem_", 32);
                    cache.insert(
                        scoped_key.to_owned(),
                        ChatIdempotencyEntry::pending(fingerprint.to_owned(), owner_token.clone()),
                    );
                    Ok(ChatIdempotencyDecision::Reserved(owner_token))
                } else {
                    Ok(ChatIdempotencyDecision::Replay(Box::new(entry)))
                }
            }
            None => {
                if self.starter.is_unwired() {
                    return Err(unwired_refusal());
                }
                if pending_count >= MAX_CHAT_PENDING_IDEMPOTENCY_ENTRIES {
                    return Err(pending_full());
                }
                let owner_token = self.mint_id("idem_", 32);
                cache.insert(
                    scoped_key.to_owned(),
                    ChatIdempotencyEntry::pending(fingerprint.to_owned(), owner_token.clone()),
                );
                self.chat_idempotency_order
                    .lock()
                    .expect("chat idempotency order lock")
                    .push_back(scoped_key.to_owned());
                drop(cache);
                self.evict_chat_idempotency();
                Ok(ChatIdempotencyDecision::Reserved(owner_token))
            }
        }
    }

    /// Remove a still-pending chat reservation owned by
    /// `owner_token` (starter `Err`, cancelled handler): a
    /// settled entry, a reservation owned by a different
    /// execution, or a missing entry is left untouched, so
    /// stale cleanup from an earlier execution can never
    /// remove a newer reservation under a reused key.
    /// Holds `chat_idempotency -> chat_idempotency_order` together
    /// so a concurrent re-insertion cannot lose its order entry.
    fn remove_pending_chat_idempotency(&self, scoped_key: &str, owner_token: &str) {
        let mut cache = self.chat_idempotency.lock().expect("chat idempotency lock");
        let removed = match cache.get(scoped_key) {
            Some(entry) if entry.pending && entry.owner_token.as_deref() == Some(owner_token) => {
                cache.remove(scoped_key).is_some()
            }
            _ => false,
        };
        if removed {
            let mut order = self
                .chat_idempotency_order
                .lock()
                .expect("chat idempotency order lock");
            order.retain(|key| key != scoped_key);
        }
    }

    /// Settle the pending reservation owned by `owner_token`
    /// with a completed entry. Returns `false` (and stores
    /// nothing) when the current entry is not that owner's
    /// pending reservation — e.g. a stale finisher whose key
    /// was reused by a newer execution.
    fn settle_chat_idempotency(
        &self,
        scoped_key: &str,
        owner_token: &str,
        entry: ChatIdempotencyEntry,
    ) -> bool {
        let settled = {
            let mut cache = self.chat_idempotency.lock().expect("chat idempotency lock");
            match cache.get(scoped_key) {
                Some(current)
                    if current.pending && current.owner_token.as_deref() == Some(owner_token) =>
                {
                    cache.insert(scoped_key.to_owned(), entry);
                    // Retention age starts when a response can first be replayed.
                    let mut order = self
                        .chat_idempotency_order
                        .lock()
                        .expect("chat idempotency order lock");
                    order.retain(|queued| queued != scoped_key);
                    order.push_back(scoped_key.to_owned());
                    true
                }
                _ => false,
            }
        };
        if settled {
            self.evict_chat_idempotency();
        }
        settled
    }

    /// Test-only direct insertion of a settled entry (cache
    /// filling); production settlement goes through
    /// [`Self::settle_chat_idempotency`].
    #[cfg(test)]
    fn insert_chat_idempotency(&self, scoped_key: String, entry: ChatIdempotencyEntry) {
        {
            let mut cache = self.chat_idempotency.lock().expect("chat idempotency lock");
            let is_new = !cache.contains_key(&scoped_key);
            cache.insert(scoped_key.clone(), entry);
            if is_new {
                self.chat_idempotency_order
                    .lock()
                    .expect("chat idempotency order lock")
                    .push_back(scoped_key);
            }
        }
        self.evict_chat_idempotency();
    }

    /// Evict oldest settled entries past
    /// [`MAX_CHAT_IDEMPOTENCY_ENTRIES`]. Pending entries are
    /// exempt: the scan skips them wherever they sit in the
    /// order. Holds `chat_idempotency -> chat_idempotency_order`
    /// atomically.
    fn evict_chat_idempotency(&self) {
        let mut cache = self.chat_idempotency.lock().expect("chat idempotency lock");
        if cache.len() <= MAX_CHAT_IDEMPOTENCY_ENTRIES {
            return;
        }
        let mut order = self
            .chat_idempotency_order
            .lock()
            .expect("chat idempotency order lock");
        while cache.len() > MAX_CHAT_IDEMPOTENCY_ENTRIES {
            let Some(pos) = order
                .iter()
                .position(|key| cache.get(key).is_some_and(|entry| !entry.pending))
            else {
                break;
            };
            let victim = order.remove(pos).expect("valid index");
            cache.remove(&victim);
        }
    }

    /// Mint an upstream-shaped id: `chatcmpl-` + 29 hex chars or
    /// `run_` + 32 hex chars, mixed from a monotonic counter and
    /// the wall clock. Uniqueness within the process is what the
    /// run registry needs; ids are not bearer capability (the
    /// configured API key gates every route that uses them).
    fn mint_id(&self, prefix: &str, hex_len: usize) -> String {
        let n = self.next_id.fetch_add(1, Ordering::SeqCst) + 1;
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let mut state = nanos ^ n.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut hex = String::with_capacity(hex_len);
        while hex.len() < hex_len {
            // SplitMix64 step.
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            hex.push_str(&format!("{z:016x}"));
        }
        hex.truncate(hex_len);
        format!("{prefix}{hex}")
    }
}

impl Default for ApiServerState {
    /// The honest production default: [`Self::unwired`].
    fn default() -> Self {
        Self::unwired()
    }
}

fn now_unix_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Upstream `_derive_chat_session_id` (`api_server.py:876-888`,
/// default-profile form): stable `api-<sha256(system + "\n" +
/// first_user)[:16]>`, constant across one conversation's turns.
pub fn derive_chat_session_id(system_prompt: Option<&str>, first_user_message: &str) -> String {
    let seed = format!("{}\n{first_user_message}", system_prompt.unwrap_or(""));
    let digest = Sha256::digest(seed.as_bytes());
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    format!("api-{}", &hex[..16])
}

/// Principal-scoped store session key a starter must persist
/// under: `api-owner:<fingerprint16>:<raw session_id>`. The same
/// raw explicit id presented by another principal resolves to a
/// different store row, so its transcript load starts empty
/// instead of reading the owner's history. The fingerprint is a
/// hash prefix, never credential material. The `api-owner:` prefix
/// is the binding marker `hermes-agent` stamps as the session's
/// `session_key` owner on first ensure.
pub fn scoped_store_session_id(principal_scope: &str, session_id: &str) -> String {
    let fingerprint: String = principal_scope.chars().take(16).collect();
    format!("api-owner:{fingerprint}:{session_id}")
}

/// Header-less chat session derivation (the H2 fix): binds the
/// caller principal scope and, unless the client declared
/// continuity via `X-Hermes-Session-Key`, a fresh per-request
/// nonce — two independent requests with identical system prompt
/// and first user message never derive the same session, while a
/// declared session key keeps upstream's stable mapping within
/// that caller's scope. Explicit `X-Hermes-Session-Id` clients
/// never reach this function (their id echoes verbatim and the
/// starter scopes it with [`scoped_store_session_id`]).
fn derive_scoped_chat_session_id(
    state: &ApiServerState,
    principal_scope: &str,
    system_prompt: Option<&str>,
    first_user_message: &str,
    session_key: Option<&str>,
) -> String {
    let mut seed = format!(
        "{principal_scope}\0{}\0{}\n{first_user_message}",
        session_key.unwrap_or(""),
        system_prompt.unwrap_or("")
    );
    if session_key.is_none() {
        seed.push('\0');
        seed.push_str(&state.mint_id("", 16));
    }
    let digest = Sha256::digest(seed.as_bytes());
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    format!("api-{}", &hex[..16])
}

/// Validate a client-supplied session id/key header value:
/// control characters, path separators/`..`, and length beyond
/// 256 refuse (upstream `:914-917`, `:1668-1671`, cap `:1595`).
fn validate_session_value(value: &str, kind: &str) -> Result<(), ApiError> {
    let unsafe_chars = value
        .chars()
        .any(|c| (c as u32) < 0x20 || c == '/' || c == '\\')
        || value.contains("..");
    if unsafe_chars {
        return Err(invalid_request(&format!("Invalid {kind}")));
    }
    if value.chars().count() > MAX_SESSION_HEADER_LEN {
        return Err(invalid_request(&format!("{kind} too long")));
    }
    Ok(())
}

/// Parse and validate `X-Hermes-Session-Key` (upstream
/// `_parse_session_key_header`, `api_server.py:1653-1672`).
fn parse_session_key(
    state: &ApiServerState,
    headers: &HeaderMap,
) -> Result<Option<String>, ApiError> {
    let raw = headers
        .get("x-hermes-session-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .unwrap_or("");
    if raw.is_empty() {
        return Ok(None);
    }
    if state.api_key.is_empty() {
        return Err(error_response(
            StatusCode::FORBIDDEN,
            "X-Hermes-Session-Key requires API key authentication. \
             Configure API_SERVER_KEY to enable this feature.",
            "invalid_request_error",
            None,
            None,
        ));
    }
    validate_session_value(raw, "session key")?;
    Ok(Some(raw.to_owned()))
}

/// Parse and validate an explicitly provided `X-Hermes-Session-Id`
/// (upstream `api_server_openai_routes.py:903-918`). Returns
/// `Some(id)` only when the header is present; absence is `None`.
fn parse_provided_session_id(
    state: &ApiServerState,
    headers: &HeaderMap,
) -> Result<Option<String>, ApiError> {
    let raw = headers
        .get("x-hermes-session-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .unwrap_or("");
    if raw.is_empty() {
        return Ok(None);
    }
    if state.api_key.is_empty() {
        return Err(error_response(
            StatusCode::FORBIDDEN,
            "Session continuation requires API key authentication. \
             Configure API_SERVER_KEY to enable this feature.",
            "invalid_request_error",
            None,
            None,
        ));
    }
    validate_session_value(raw, "session ID")?;
    Ok(Some(raw.to_owned()))
}

/// Normalized message content: flattened text plus any image URLs.
#[derive(Debug, Default, PartialEq, Eq)]
struct NormalizedContent {
    text: String,
    image_urls: Vec<String>,
}

impl NormalizedContent {
    fn has_visible_payload(&self) -> bool {
        !self.text.trim().is_empty() || !self.image_urls.is_empty()
    }
}

/// Normalize OpenAI chat content (upstream
/// `_normalize_multimodal_content`, `api_server.py:434-477`, and
/// `_normalize_image_part` `:404-431`): plain strings pass
/// through; text parts join with "\n"; image parts validate to
/// http(s) or `data:image/` URLs; file parts and unknown part
/// types refuse with a 400 naming the part type. `param` is the
/// JSON pointer used in the error envelope (upstream
/// `messages[{idx}].content`).
fn normalize_content(value: &Value, param: &str) -> Result<NormalizedContent, ApiError> {
    match value {
        Value::String(text) => Ok(NormalizedContent {
            text: text.clone(),
            image_urls: Vec::new(),
        }),
        Value::Array(parts) => {
            let mut texts: Vec<String> = Vec::new();
            let mut image_urls: Vec<String> = Vec::new();
            for part in parts {
                match part {
                    Value::String(text) => {
                        if !text.is_empty() {
                            texts.push(text.clone());
                        }
                    }
                    Value::Object(map) => {
                        let raw_type = map
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim()
                            .to_lowercase();
                        match raw_type.as_str() {
                            "text" | "input_text" | "output_text" => {
                                if let Some(text) = map.get("text").and_then(Value::as_str)
                                    && !text.is_empty()
                                {
                                    texts.push(text.to_owned());
                                }
                            }
                            "image_url" | "input_image" => {
                                let url = map
                                    .get("image_url")
                                    .and_then(|v| {
                                        v.as_str().map(str::to_owned).or_else(|| {
                                            v.get("url").and_then(Value::as_str).map(str::to_owned)
                                        })
                                    })
                                    .unwrap_or_default();
                                let url = url.trim();
                                if url.is_empty() {
                                    return Err(error_response(
                                        StatusCode::BAD_REQUEST,
                                        "Image parts must include a non-empty image URL.",
                                        "invalid_request_error",
                                        Some(param),
                                        Some("invalid_image_url"),
                                    ));
                                }
                                let lowered = url.to_lowercase();
                                let ok = (lowered.starts_with("http://")
                                    || lowered.starts_with("https://"))
                                    || (lowered.starts_with("data:image/") && url.contains(','));
                                if !ok {
                                    return Err(error_response(
                                        StatusCode::BAD_REQUEST,
                                        "Image inputs must use http(s) URLs or data:image/... URLs.",
                                        "invalid_request_error",
                                        Some(param),
                                        Some("invalid_image_url"),
                                    ));
                                }
                                image_urls.push(url.to_owned());
                            }
                            "file" | "input_file" => {
                                return Err(error_response(
                                    StatusCode::BAD_REQUEST,
                                    "Inline image inputs are supported, but uploaded files \
                                     and document inputs are not supported on this endpoint.",
                                    "invalid_request_error",
                                    Some(param),
                                    Some("unsupported_content_type"),
                                ));
                            }
                            other => {
                                return Err(error_response(
                                    StatusCode::BAD_REQUEST,
                                    &format!(
                                        "Unsupported content part type {other}. Only text and \
                                         image_url/input_image parts are supported."
                                    ),
                                    "invalid_request_error",
                                    Some(param),
                                    Some("unsupported_content_type"),
                                ));
                            }
                        }
                    }
                    // Unknown scalars are ignored for forward
                    // compatibility (upstream `:453-454`).
                    _ => {}
                }
            }
            Ok(NormalizedContent {
                text: texts.join("\n"),
                image_urls,
            })
        }
        Value::Null => Ok(NormalizedContent::default()),
        Value::Number(n) => Ok(NormalizedContent {
            text: n.to_string(),
            image_urls: Vec::new(),
        }),
        Value::Bool(b) => Ok(NormalizedContent {
            text: b.to_string(),
            image_urls: Vec::new(),
        }),
        Value::Object(_) => Ok(NormalizedContent::default()),
    }
}

/// System-message text: text parts only, flattened (upstream
/// `_normalize_chat_content`, `api_server.py:362-394`).
fn normalize_system_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Array(parts) => {
            let mut texts = Vec::new();
            for part in parts {
                match part {
                    Value::String(text) => {
                        if !text.is_empty() {
                            texts.push(text.clone());
                        }
                    }
                    Value::Object(map) => {
                        let part_type = map
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim()
                            .to_lowercase();
                        if ["text", "input_text", "output_text"].contains(&part_type.as_str())
                            && let Some(text) = map.get("text").and_then(Value::as_str)
                            && !text.is_empty()
                        {
                            texts.push(text.to_owned());
                        }
                    }
                    _ => {}
                }
            }
            texts.join("\n")
        }
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Upstream `_coerce_request_bool` (`api_server.py:225-248`) for
/// the shapes clients actually send: booleans pass through,
/// `"true"/"1"/"yes"` (any case) are true; everything else,
/// including absence, is the default.
fn coerce_request_bool(value: Option<&Value>, default: bool) -> bool {
    match value {
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => matches!(s.trim().to_lowercase().as_str(), "true" | "1" | "yes"),
        Some(Value::Number(n)) => n.as_i64().is_some_and(|i| i != 0),
        _ => default,
    }
}

/// Parse a JSON request body by hand so malformed JSON gets our
/// named envelope instead of axum's default extractor refusal.
fn parse_json_body(body: &Bytes, invalid_message: &str) -> Result<Value, ApiError> {
    serde_json::from_slice::<Value>(body).map_err(|_| {
        error_response(
            StatusCode::BAD_REQUEST,
            invalid_message,
            "invalid_request_error",
            None,
            None,
        )
    })
}

/// Parsed `POST /v1/chat/completions` messages (upstream
/// `_parse_chat_messages`, `api_server_openai_routes.py:714-735`):
/// system messages join into one system prompt; user/assistant
/// messages keep order with normalized content; other roles are
/// dropped exactly as upstream drops them.
struct ParsedChatMessages {
    system_prompt: Option<String>,
    conversation: Vec<(String, NormalizedContent)>,
}

fn parse_chat_messages(messages: &[Value]) -> Result<ParsedChatMessages, ApiError> {
    let mut system_prompt: Option<String> = None;
    let mut conversation = Vec::new();
    for (idx, msg) in messages.iter().enumerate() {
        let Some(obj) = msg.as_object() else {
            continue;
        };
        let role = obj.get("role").and_then(Value::as_str).unwrap_or("");
        let content = obj.get("content").cloned().unwrap_or(Value::Null);
        match role {
            "system" => {
                let text = normalize_system_text(&content);
                system_prompt = Some(match system_prompt {
                    None => text,
                    Some(prev) => format!("{prev}\n{text}"),
                });
            }
            "user" | "assistant" => {
                let normalized = normalize_content(&content, &format!("messages[{idx}].content"))?;
                conversation.push((role.to_owned(), normalized));
            }
            _ => {}
        }
    }
    Ok(ParsedChatMessages {
        system_prompt,
        conversation,
    })
}

/// In-memory record for one `/v1/runs` run (the upstream
/// `_run_statuses` and `_run_streams` tables): pollable status,
/// SSE backlog with subscribers, and the cooperative cancel flag
/// for its turn.
struct RunRecord {
    run_id: String,
    inner: Mutex<RunInner>,
}

struct RunInner {
    status: String,
    session_id: String,
    session_key: Option<String>,
    model: String,
    created_at: f64,
    updated_at: f64,
    output: Option<String>,
    usage: Option<TurnUsage>,
    error: Option<String>,
    last_event: Option<String>,
    events: VecDeque<crate::api::RunEvent>,
    next_seq: u64,
    senders: Vec<mpsc::Sender<crate::api::RunEvent>>,
    cancel: CancelFlag,
}

impl RunRecord {
    fn new(run_id: String, session_id: String, session_key: Option<String>, model: String) -> Self {
        let now = now_unix_secs();
        Self {
            run_id,
            inner: Mutex::new(RunInner {
                status: "queued".to_owned(),
                session_id,
                session_key,
                model,
                created_at: now,
                updated_at: now,
                output: None,
                usage: None,
                error: None,
                last_event: None,
                events: VecDeque::new(),
                next_seq: 0,
                senders: Vec::new(),
                cancel: CancelFlag::new(),
            }),
        }
    }

    fn cancel_flag(&self) -> CancelFlag {
        self.inner.lock().expect("run lock").cancel.clone()
    }

    fn set_status(&self, status: &str) {
        let mut inner = self.inner.lock().expect("run lock");
        inner.status = status.to_owned();
        inner.updated_at = now_unix_secs();
    }

    /// Upstream `_run_event(payload)` shape (`api_server_runs.py:263-265`):
    /// `{event, run_id, timestamp, ...fields}`; the SSE layer adds
    /// `seq` when writing (ours stores it on the envelope instead).
    fn publish(&self, kind: &str, fields: Value) {
        let mut data = json!({
            "event": kind,
            "run_id": self.run_id,
            "timestamp": now_unix_secs(),
        });
        if let Value::Object(extra) = fields
            && let Value::Object(map) = &mut data
        {
            map.extend(extra);
        }
        let mut inner = self.inner.lock().expect("run lock");
        inner.next_seq += 1;
        let seq = inner.next_seq;
        let event = crate::api::RunEvent {
            seq,
            kind: kind.to_owned(),
            data,
        };
        inner.events.push_back(event.clone());
        while inner.events.len() > MAX_RUN_EVENT_BACKLOG {
            inner.events.pop_front();
        }
        inner.last_event = Some(kind.to_owned());
        inner.updated_at = now_unix_secs();
        // Bounded fanout: a subscriber 256 events behind is
        // detached (sender dropped) instead of growing memory.
        // Its stream layer emits an explicit `run.gap`
        // (`subscriber_overflow`) event when the closed channel
        // drains, before the stream ends; it can then reconnect
        // and replay from the retained backlog. The gap cannot
        // be queued here: the channel is full by construction.
        inner
            .senders
            .retain(|sender| sender.try_send(event.clone()).is_ok());
    }

    /// Map one starter event onto the runs stream (upstream kinds:
    /// `message.delta` `:1114`, tool lifecycle `:1159-1166`).
    fn publish_turn_event(&self, event: &TurnEvent) {
        match event {
            TurnEvent::TextDelta(text) => {
                self.publish("message.delta", json!({ "delta": text }));
            }
            TurnEvent::ReasoningDelta(text) => {
                self.publish("message.reasoning", json!({ "text": text }));
            }
            TurnEvent::ToolProgress {
                tool,
                tool_call_id,
                status,
                label,
                emoji,
            } => {
                let kind = if status == "completed" {
                    "tool.completed"
                } else {
                    "tool.started"
                };
                let mut fields = json!({
                    "tool": tool,
                    "tool_call_id": tool_call_id,
                    "status": status,
                });
                if let Some(label) = label {
                    fields["label"] = json!(label);
                }
                if let Some(emoji) = emoji {
                    fields["emoji"] = json!(emoji);
                }
                self.publish(kind, fields);
            }
            TurnEvent::Status { kind, text } => {
                self.publish("hermes.status", json!({ "kind": kind, "text": text }));
            }
        }
    }

    /// Settle the run from its terminal outcome and publish the
    /// terminal event (upstream `_finish`, `api_server_runs.py:1126-1137`).
    /// A stop requested mid-turn (`cancel` flagged) settles
    /// `cancelled` even if the starter raced to completion.
    fn settle(&self, outcome: &TurnOutcome) {
        let cancelled_by_stop = self.cancel_flag().is_cancelled() && outcome.completed;
        let status = if cancelled_by_stop {
            "cancelled"
        } else {
            outcome.terminal_status()
        };
        let interrupted = status == "cancelled";
        let finished = status == "completed";
        {
            let mut inner = self.inner.lock().expect("run lock");
            inner.status = status.to_owned();
            inner.updated_at = now_unix_secs();
            if !outcome.text.is_empty() || finished {
                inner.output = Some(outcome.text.clone());
            }
            inner.usage = Some(outcome.usage);
            inner.error = outcome.error_message.clone();
            if let Some(exit_reason) = &outcome.turn_exit_reason
                && !finished
            {
                inner.error = inner.error.clone().or_else(|| Some(exit_reason.clone()));
            }
        }
        let mut fields = json!({
            "completed": finished,
            "partial": outcome.partial && !interrupted,
            "interrupted": interrupted,
        });
        if !outcome.text.is_empty() || finished {
            fields["output"] = json!(outcome.text);
        }
        fields["usage"] = outcome.usage.run_payload();
        if let Some(error) = &outcome.error_message
            && !finished
        {
            fields["error"] = json!(error);
        }
        self.publish(&format!("run.{status}"), fields);
    }

    /// Settle as failed from a starter `Err` (or panicked task).
    fn settle_failed(&self, detail: &str) {
        let outcome = TurnOutcome {
            text: String::new(),
            usage: TurnUsage::default(),
            completed: false,
            partial: false,
            failed: true,
            interrupted: false,
            turn_exit_reason: None,
            session_id: None,
            error_message: Some(detail.to_owned()),
        };
        self.settle(&outcome);
    }

    /// Pollable status object (upstream `_set_run_status` shape,
    /// `api_server_runs.py:349-374`).
    fn status_payload(&self) -> Value {
        let inner = self.inner.lock().expect("run lock");
        let mut payload = json!({
            "object": "hermes.run",
            "run_id": self.run_id,
            "status": inner.status,
            "created_at": inner.created_at,
            "updated_at": inner.updated_at,
            "session_id": inner.session_id,
            "model": inner.model,
        });
        if let Some(key) = &inner.session_key {
            payload["session_key"] = json!(key);
        }
        if let Some(output) = &inner.output {
            payload["output"] = json!(output);
        }
        if let Some(usage) = inner.usage {
            payload["usage"] = usage.run_payload();
        }
        if let Some(error) = &inner.error {
            payload["error"] = json!(error);
        }
        if let Some(last_event) = &inner.last_event {
            payload["last_event"] = json!(last_event);
        }
        payload
    }

    fn is_terminal(&self) -> bool {
        let inner = self.inner.lock().expect("run lock");
        matches!(inner.status.as_str(), "completed" | "failed" | "cancelled")
    }

    fn subscribe(
        &self,
    ) -> (
        Vec<crate::api::RunEvent>,
        mpsc::Receiver<crate::api::RunEvent>,
    ) {
        let (sender, receiver) = mpsc::channel(RUN_SUBSCRIBER_QUEUE_LIMIT);
        let mut inner = self.inner.lock().expect("run lock");
        inner.senders.push(sender);
        (inner.events.iter().cloned().collect(), receiver)
    }
}

/// Drive one run's turn in the background: publish starter events
/// onto the run stream as they arrive, then settle the record
/// from the outcome (upstream `_execute_run`, `:1104-1230`).
async fn drive_run(starter: Arc<dyn RunStarter>, record: Arc<RunRecord>, request: TurnRequest) {
    record.set_status("running");
    let cancel = record.cancel_flag();
    if cancel.is_cancelled() {
        // Stop landed between admission and the task's first tick
        // (upstream `:1146-1148`): settle cancelled, run nothing.
        record.settle(&TurnOutcome {
            text: String::new(),
            usage: TurnUsage::default(),
            completed: false,
            partial: false,
            failed: false,
            interrupted: true,
            turn_exit_reason: None,
            session_id: None,
            error_message: None,
        });
        return;
    }
    let (events_tx, mut events_rx) = mpsc::channel::<TurnEvent>(TURN_EVENT_QUEUE_LIMIT);
    let handle =
        tokio::spawn(async move { starter.execute_turn(request, events_tx, cancel).await });
    while let Some(event) = events_rx.recv().await {
        record.publish_turn_event(&event);
    }
    match handle.await {
        Ok(Ok(outcome)) => record.settle(&outcome),
        Ok(Err(detail)) => record.settle_failed(&detail),
        Err(join_err) => record.settle_failed(&format!("turn task ended abnormally: {join_err}")),
    }
}

/// Chat-idempotency settlement owned by the spawned turn task:
/// the reservation (scoped key + owner token + fingerprint) the
/// worker settles when execution finishes, whether or not the
/// SSE response is still attached.
struct ChatSettlement {
    state: ApiServerState,
    scoped_key: String,
    owner_token: String,
    fingerprint: String,
    session_headers: HeaderMap,
}

/// Spawn a turn execution for a chat request and return its event
/// channel plus outcome handle (upstream `_spawn_stream_agent`).
/// When `settlement` is present the spawned task holds the
/// pending-reservation guard and settles the reservation itself
/// before returning the outcome: a client disconnect only
/// detaches the SSE writer (the event receiver drops; the
/// starter's send errors are non-fatal), so the reservation
/// survives until the worker finishes and a retry replays the
/// settled outcome instead of executing twice.
fn spawn_turn(
    starter: Arc<dyn RunStarter>,
    request: TurnRequest,
    cancel: CancelFlag,
    settlement: Option<ChatSettlement>,
) -> (
    mpsc::Receiver<TurnEvent>,
    tokio::task::JoinHandle<Result<TurnOutcome, String>>,
) {
    let (events_tx, events_rx) = mpsc::channel::<TurnEvent>(TURN_EVENT_QUEUE_LIMIT);
    let pending_guard = settlement.as_ref().map(|settlement| {
        PendingChatGuard(
            settlement.state.clone(),
            settlement.scoped_key.clone(),
            settlement.owner_token.clone(),
        )
    });
    let handle = tokio::spawn(async move {
        let _pending_guard = pending_guard;
        let result = starter.execute_turn(request, events_tx, cancel).await;
        if let Some(settlement) = &settlement {
            match &result {
                Ok(outcome) => {
                    settlement.state.settle_chat_idempotency(
                        &settlement.scoped_key,
                        &settlement.owner_token,
                        ChatIdempotencyEntry {
                            stream_session_headers: Some(settlement.session_headers.clone()),
                            ..ChatIdempotencyEntry::completed(
                                settlement.fingerprint.clone(),
                                None,
                                Some(outcome.clone()),
                            )
                        },
                    );
                }
                Err(_) => {
                    // Starter `Err` is never cached: release the
                    // reservation so a retry executes fresh.
                    settlement.state.remove_pending_chat_idempotency(
                        &settlement.scoped_key,
                        &settlement.owner_token,
                    );
                }
            }
        }
        result
    });
    (events_rx, handle)
}

/// `GET /health` (+ `/v1/health` alias): unauthenticated, upstream
/// `_handle_health` (`api_server.py:2268-2270`).
async fn health(State(state): State<ApiServerState>) -> Json<Value> {
    let mut body = json!({ "status": "ok", "platform": "hermes-agent" });
    if let Some(version) = &state.version {
        body["version"] = json!(version);
    }
    Json(body)
}

/// `GET /v1/models` (upstream `:2317-2332`).
async fn list_models(
    State(state): State<ApiServerState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    state.check_auth(&headers)?;
    let now = now_unix();
    let model = |id: &str, root: &str, parent: Option<&str>| {
        json!({
            "id": id,
            "object": "model",
            "created": now,
            "owned_by": "hermes",
            "permission": [],
            "root": root,
            "parent": parent,
        })
    };
    let mut models = vec![model(&state.model_name, &state.model_name, None)];
    for alias in &state.model_aliases {
        if alias.id != state.model_name {
            models.push(model(&alias.id, &alias.root, Some(&state.model_name)));
        }
    }
    Ok(Json(json!({ "object": "list", "data": models })))
}

/// Session response headers for chat turns (upstream `:1031-1033`).
fn chat_session_headers(echo_session_id: &str, session_key: Option<&str>) -> HeaderMap {
    let mut headers = HeaderMap::new();
    if let Ok(value) = HeaderValue::from_str(echo_session_id) {
        headers.insert("x-hermes-session-id", value);
    }
    if let Some(key) = session_key
        && let Ok(value) = HeaderValue::from_str(key)
    {
        headers.insert("x-hermes-session-key", value);
    }
    headers
}

fn json_response(status: StatusCode, headers: HeaderMap, body: Value) -> Response {
    let mut response = Json(body).into_response();
    *response.status_mut() = status;
    response.headers_mut().extend(headers);
    response
}

fn insert_header(headers: &mut HeaderMap, name: &str, value: &str) {
    if let (Ok(name), Ok(value)) = (
        axum::http::HeaderName::from_str(name),
        HeaderValue::from_str(value),
    ) {
        headers.insert(name, value);
    }
}

/// One `chat.completion.chunk` frame (upstream `_chunk`,
/// `api_server_openai_routes.py:1168-1171`).
fn chat_chunk(
    completion_id: &str,
    model: &str,
    created: u64,
    delta: Value,
    finish_reason: Option<&str>,
    usage: Option<Value>,
) -> Value {
    let mut chunk = json!({
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{ "index": 0, "delta": delta, "finish_reason": finish_reason }],
    });
    if let Some(usage) = usage {
        chunk["usage"] = usage;
    }
    chunk
}

/// Terminal turn state held by the chat SSE stream between the
/// fallback-content and finish chunks.
struct FinishedTurn {
    outcome: TurnOutcome,
    starter_error: Option<String>,
}

impl FinishedTurn {
    fn finish_chunk(&self, completion_id: &str, model: &str, created: u64) -> Value {
        let finish = self.outcome.finish_reason();
        let mut chunk = chat_chunk(
            completion_id,
            model,
            created,
            json!({}),
            Some(finish),
            Some(self.outcome.usage.chat_payload()),
        );
        if finish != "stop" {
            let (message, err_type) = match &self.starter_error {
                Some(detail) => (detail.clone(), "agent_error"),
                None => (
                    self.outcome.error_message.clone().unwrap_or_default(),
                    "agent_error",
                ),
            };
            if !message.is_empty() {
                chunk["error"] = json!({ "message": message, "type": err_type });
            }
            chunk["hermes"] = self.outcome.hermes_extras();
        }
        chunk
    }
}

/// Cancels the turn when the SSE stream is dropped (client
/// disconnect): axum drops the stream, this guard drops, the
/// starter's cooperative cancel fires (upstream interrupts the
/// agent on SSE disconnect, `:1242-1244`).
struct CancelGuard(CancelFlag);

impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// Releases a chat-idempotency in-flight reservation when its
/// owner goes away without settling (starter `Err`, cancelled
/// handler, panicked worker). Removal is owner-token checked
/// and settled entries are untouched (see
/// `remove_pending_chat_idempotency`), so this is safe to hold
/// across the whole execution and drop at scope exit — and a
/// stale guard can never remove a newer reservation under a
/// reused key. For streaming turns the guard lives in the
/// spawned worker task (see [`spawn_turn`]), never in the SSE
/// stream state, so a client disconnect cannot release the
/// reservation while the turn may still run.
struct PendingChatGuard(ApiServerState, String, String);

impl Drop for PendingChatGuard {
    fn drop(&mut self) {
        self.0.remove_pending_chat_idempotency(&self.1, &self.2);
    }
}

struct ChatStreamState {
    rx: Option<mpsc::Receiver<TurnEvent>>,
    handle: Option<tokio::task::JoinHandle<Result<TurnOutcome, String>>>,
    completion_id: String,
    model: String,
    created: u64,
    role_sent: bool,
    content_sent: bool,
    fallback_text: Option<String>,
    finished: Option<FinishedTurn>,
    done_sent: bool,
    ended: bool,
    /// Cancels the turn when the SSE stream drops, for streams
    /// with no worker-owned settlement. Keyed fresh streams
    /// hold `None` here: disconnect only detaches the writer
    /// and the worker settles the reservation when it finishes.
    _guard: Option<CancelGuard>,
}

fn chunk_sse_event(chunk: &Value) -> Event {
    Event::default()
        .json_data(chunk)
        .unwrap_or_else(|_| Event::default().data(""))
}

/// `POST /v1/chat/completions` (upstream
/// `api_server_openai_routes.py:867-1064`). Both modes run the
/// same starter turn; streaming forwards its events as OpenAI
/// delta chunks, non-streaming awaits the outcome.
async fn chat_completions_inner(
    state: ApiServerState,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    state.check_auth(&headers)?;
    let parsed_body = parse_json_body(&body, "Invalid JSON in request body")?;
    let Some(messages) = parsed_body.get("messages").and_then(Value::as_array) else {
        return Err(invalid_request("Missing or invalid 'messages' field"));
    };
    if messages.is_empty() {
        return Err(invalid_request("Missing or invalid 'messages' field"));
    }
    let stream = coerce_request_bool(parsed_body.get("stream"), false);
    let parsed = parse_chat_messages(messages)?;
    let Some((_, last)) = parsed.conversation.last() else {
        return Err(invalid_request("No user message found in messages"));
    };
    if !last.has_visible_payload() {
        return Err(invalid_request("No user message found in messages"));
    }
    let session_key = parse_session_key(&state, &headers)?;
    let provided_session_id = parse_provided_session_id(&state, &headers)?;
    let principal_scope = state.principal_scope();
    let first_user_text = parsed
        .conversation
        .iter()
        .find(|(role, _)| role == "user")
        .map(|(_, content)| content.text.as_str())
        .unwrap_or("");
    // H2: header-less turns derive a principal-bound key with a
    // per-request nonce (stable only under a declared session
    // key), so independent clients never share a transcript.
    let session_id = provided_session_id.clone().unwrap_or_else(|| {
        derive_scoped_chat_session_id(
            &state,
            &principal_scope,
            parsed.system_prompt.as_deref(),
            first_user_text,
            session_key.as_deref(),
        )
    });
    let requested_model = parsed_body
        .get("model")
        .and_then(Value::as_str)
        .filter(|m| !m.is_empty())
        .map(str::to_owned);
    let model = state.validate_model(requested_model.as_deref())?;

    // History excludes the final message; history image parts are
    // inlined as explicit markers in their text (the final
    // message's images ride in `TurnRequest::image_urls`).
    let last_index = parsed.conversation.len() - 1;
    let mut history: Vec<ChatMessageInput> = Vec::new();
    let mut image_urls: Vec<String> = Vec::new();
    for (idx, (role, content)) in parsed.conversation.iter().enumerate() {
        if idx == last_index {
            image_urls = content.image_urls.clone();
        } else {
            let mut text = content.text.clone();
            for url in &content.image_urls {
                text.push_str(&format!(" [image: {url}]"));
            }
            history.push(ChatMessageInput {
                role: role.clone(),
                content: text,
            });
        }
    }
    // Chat idempotency (in-memory, mirroring runs): the
    // fingerprint covers the accepted normalized request —
    // system, history, user text, final image URLs, session
    // addressing, model, and stream mode — but never the
    // nonce-derived session id, or a faithful retry could never
    // replay. Scoped by principal + logical route + client key.
    let idempotency_key = parse_idempotency_key(&headers)?;
    let chat_fingerprint = {
        let base = fingerprint_parts(
            &last.text,
            &history,
            &image_urls,
            provided_session_id.as_deref().unwrap_or(""),
            session_key.as_deref(),
            &model,
        );
        let seed = json!({
            "system": parsed.system_prompt,
            "stream": stream,
            "base": base,
        });
        let digest = Sha256::digest(seed.to_string().as_bytes());
        digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    let chat_idem_scoped = idempotency_key
        .as_ref()
        .map(|key| format!("chat\0{principal_scope}\0{key}"));
    // Reserve-before-execute: a fresh key records its in-flight
    // reservation here, under the same lock acquisition that
    // checks for a replay/conflict, so overlapping same-key
    // requests can never both reach the starter. A concurrent
    // same-body duplicate gets the explicit 409
    // `idempotency_in_flight` (see `decide_chat_idempotency`);
    // after the first request settles, a retry replays instead.
    let mut chat_replay: Option<ChatIdempotencyEntry> = None;
    let mut chat_reserved = false;
    let mut chat_owner_token: Option<String> = None;
    if let Some(scoped) = &chat_idem_scoped {
        match state.decide_chat_idempotency(scoped, &chat_fingerprint, stream)? {
            ChatIdempotencyDecision::Replay(entry) => chat_replay = Some(*entry),
            ChatIdempotencyDecision::Reserved(owner_token) => {
                chat_reserved = true;
                chat_owner_token = Some(owner_token);
            }
        }
    }

    let request = TurnRequest {
        system_prompt: parsed.system_prompt.clone(),
        user_message: last.text.clone(),
        history,
        image_urls,
        session_id: session_id.clone(),
        history_from_session: provided_session_id.is_some(),
        session_key: session_key.clone(),
        model: requested_model,
        principal_scope: principal_scope.clone(),
    };

    // The unwired default refuses by name before anything runs,
    // on both the streaming and non-streaming paths. A cached
    // replay is served first: it was produced by a wired starter.
    if chat_replay.is_none() && state.starter.is_unwired() {
        return Err(unwired_refusal());
    }

    let completion_id = state.mint_id("chatcmpl-", 29);
    let created = now_unix();

    if stream {
        let cancel = CancelFlag::new();
        let session_headers = chat_replay
            .as_ref()
            .and_then(|entry| entry.stream_session_headers.clone())
            .unwrap_or_else(|| chat_session_headers(&session_id, session_key.as_deref()));
        // Idempotent replay: synthesize the same SSE sequence from
        // the cached outcome (role chunk, fallback content, finish
        // chunk) without running the starter again.
        // A fresh keyed turn settles inside the spawned worker:
        // neither the pending guard nor the disconnect-cancel
        // guard lives in the stream state, so dropping this
        // response only detaches the SSE writer.
        let keyed_fresh = chat_replay.is_none() && chat_idem_scoped.is_some();
        let (rx, handle) = match &chat_replay {
            Some(entry) => {
                let outcome = entry.outcome.clone().unwrap_or(TurnOutcome {
                    text: String::new(),
                    usage: TurnUsage::default(),
                    completed: false,
                    partial: false,
                    failed: true,
                    interrupted: false,
                    turn_exit_reason: None,
                    session_id: None,
                    error_message: Some("no cached outcome for replayed request".to_owned()),
                });
                let (_tx, rx) = mpsc::channel::<TurnEvent>(1);
                let handle = tokio::spawn(async move { Ok::<TurnOutcome, String>(outcome) });
                (rx, handle)
            }
            None => {
                let settlement = match (&chat_idem_scoped, &chat_owner_token) {
                    (Some(scoped), Some(owner_token)) => Some(ChatSettlement {
                        state: state.clone(),
                        scoped_key: scoped.clone(),
                        owner_token: owner_token.clone(),
                        fingerprint: chat_fingerprint.clone(),
                        session_headers: session_headers.clone(),
                    }),
                    _ => None,
                };
                spawn_turn(state.starter.clone(), request, cancel.clone(), settlement)
            }
        };
        let stream_state = ChatStreamState {
            rx: Some(rx),
            handle: Some(handle),
            completion_id: completion_id.clone(),
            model: model.clone(),
            created,
            role_sent: false,
            content_sent: false,
            fallback_text: None,
            finished: None,
            done_sent: false,
            ended: false,
            _guard: if keyed_fresh {
                None
            } else {
                Some(CancelGuard(cancel))
            },
        };
        let sse_stream = futures::stream::unfold(stream_state, |mut st| async move {
            loop {
                if st.ended {
                    return None;
                }
                if !st.role_sent {
                    st.role_sent = true;
                    let chunk = chat_chunk(
                        &st.completion_id,
                        &st.model,
                        st.created,
                        json!({ "role": "assistant" }),
                        None,
                        None,
                    );
                    return Some((
                        Ok::<Event, std::convert::Infallible>(chunk_sse_event(&chunk)),
                        st,
                    ));
                }
                if let Some(text) = st.fallback_text.take() {
                    st.content_sent = true;
                    let chunk = chat_chunk(
                        &st.completion_id,
                        &st.model,
                        st.created,
                        json!({ "content": text }),
                        None,
                        None,
                    );
                    return Some((
                        Ok::<Event, std::convert::Infallible>(chunk_sse_event(&chunk)),
                        st,
                    ));
                }
                if let Some(finished) = st.finished.take() {
                    let chunk = finished.finish_chunk(&st.completion_id, &st.model, st.created);
                    st.done_sent = true;
                    return Some((
                        Ok::<Event, std::convert::Infallible>(chunk_sse_event(&chunk)),
                        st,
                    ));
                }
                if st.done_sent {
                    st.ended = true;
                    return Some((
                        Ok::<Event, std::convert::Infallible>(Event::default().data("[DONE]")),
                        st,
                    ));
                }
                // Live events first; when the channel closes, await
                // the outcome and queue fallback/finish chunks.
                let next_event = match st.rx.as_mut() {
                    Some(rx) => rx.recv().await,
                    None => None,
                };
                match next_event {
                    Some(TurnEvent::TextDelta(text)) => {
                        if !text.is_empty() {
                            st.content_sent = true;
                        }
                        let chunk = chat_chunk(
                            &st.completion_id,
                            &st.model,
                            st.created,
                            json!({ "content": text }),
                            None,
                            None,
                        );
                        return Some((
                            Ok::<Event, std::convert::Infallible>(chunk_sse_event(&chunk)),
                            st,
                        ));
                    }
                    Some(TurnEvent::ReasoningDelta(text)) => {
                        let chunk = chat_chunk(
                            &st.completion_id,
                            &st.model,
                            st.created,
                            json!({ "reasoning_content": text }),
                            None,
                            None,
                        );
                        return Some((
                            Ok::<Event, std::convert::Infallible>(chunk_sse_event(&chunk)),
                            st,
                        ));
                    }
                    Some(TurnEvent::ToolProgress {
                        tool,
                        tool_call_id,
                        status,
                        label,
                        emoji,
                    }) => {
                        let mut payload = json!({
                            "tool": tool,
                            "toolCallId": tool_call_id,
                            "status": status,
                        });
                        if let Some(label) = label {
                            payload["label"] = json!(label);
                        }
                        if let Some(emoji) = emoji {
                            payload["emoji"] = json!(emoji);
                        }
                        let event = Event::default()
                            .event("hermes.tool.progress")
                            .json_data(&payload)
                            .unwrap_or_else(|_| Event::default().data(""));
                        return Some((Ok::<Event, std::convert::Infallible>(event), st));
                    }
                    Some(TurnEvent::Status { kind, text }) => {
                        let payload = json!({ "kind": kind, "text": text });
                        let event = Event::default()
                            .event("hermes.status")
                            .json_data(&payload)
                            .unwrap_or_else(|_| Event::default().data(""));
                        return Some((Ok::<Event, std::convert::Infallible>(event), st));
                    }
                    None => {
                        st.rx = None;
                        let finished = match st.handle.take() {
                            Some(handle) => match handle.await {
                                Ok(Ok(outcome)) => FinishedTurn {
                                    outcome,
                                    starter_error: None,
                                },
                                Ok(Err(detail)) => FinishedTurn {
                                    outcome: TurnOutcome {
                                        text: String::new(),
                                        usage: TurnUsage::default(),
                                        completed: false,
                                        partial: false,
                                        failed: true,
                                        interrupted: false,
                                        turn_exit_reason: None,
                                        session_id: None,
                                        error_message: Some(detail.clone()),
                                    },
                                    starter_error: Some(detail),
                                },
                                Err(join_err) => {
                                    let detail = format!("turn task ended abnormally: {join_err}");
                                    FinishedTurn {
                                        outcome: TurnOutcome {
                                            text: String::new(),
                                            usage: TurnUsage::default(),
                                            completed: false,
                                            partial: false,
                                            failed: true,
                                            interrupted: false,
                                            turn_exit_reason: None,
                                            session_id: None,
                                            error_message: Some(detail.clone()),
                                        },
                                        starter_error: Some(detail),
                                    }
                                }
                            },
                            None => FinishedTurn {
                                outcome: TurnOutcome {
                                    text: String::new(),
                                    usage: TurnUsage::default(),
                                    completed: false,
                                    partial: false,
                                    failed: true,
                                    interrupted: false,
                                    turn_exit_reason: None,
                                    session_id: None,
                                    error_message: Some(
                                        "turn stream ended without an outcome".to_owned(),
                                    ),
                                },
                                starter_error: Some(
                                    "turn stream ended without an outcome".to_owned(),
                                ),
                            },
                        };
                        // Recovery fallback (upstream `:1223-1226`):
                        // a final text that never streamed is
                        // emitted once so the client is not empty.
                        if !st.content_sent
                            && finished.starter_error.is_none()
                            && !finished.outcome.text.is_empty()
                        {
                            st.fallback_text = Some(finished.outcome.text.clone());
                        }
                        // Chat-idempotency settlement already
                        // happened inside the spawned worker
                        // before it returned this outcome (see
                        // `spawn_turn`): a starter `Err` outcome
                        // released the reservation there, a
                        // success settled it. Nothing to do here
                        // — and if this stream was dropped first,
                        // the worker still settles on finish.
                        st.finished = Some(finished);
                        // Loop: emit fallback, then finish, then DONE.
                    }
                }
            }
        });
        let sse = Sse::new(sse_stream).keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(10))
                .text("keepalive"),
        );
        let mut response = sse.into_response();
        response.headers_mut().extend(session_headers);
        return Ok(response);
    }

    // Idempotent replay (non-streaming): return the cached wire
    // response verbatim plus the replay marker; the starter does
    // not run again.
    if let Some(entry) = &chat_replay
        && let Some((status, cached_headers, cached_body)) = &entry.response
    {
        let mut replay_headers = HeaderMap::new();
        for (name, value) in cached_headers {
            insert_header(&mut replay_headers, name, value);
        }
        insert_header(&mut replay_headers, "idempotency-replayed", "true");
        let status = StatusCode::from_u16(*status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        return Ok(json_response(status, replay_headers, cached_body.clone()));
    }

    // Non-streaming: await the turn directly, draining (and
    // discarding) its events so the starter never blocks on a
    // full channel nobody reads. The guard releases the
    // in-flight reservation on every unsettled exit (starter
    // `Err` below, or this handler being cancelled); settled
    // inserts replace the pending entry, so its drop no-ops.
    let _pending_guard = if chat_reserved {
        match (&chat_idem_scoped, &chat_owner_token) {
            (Some(scoped), Some(owner_token)) => Some(PendingChatGuard(
                state.clone(),
                scoped.clone(),
                owner_token.clone(),
            )),
            _ => None,
        }
    } else {
        None
    };
    let (events_tx, mut events_rx) = mpsc::channel::<TurnEvent>(TURN_EVENT_QUEUE_LIMIT);
    let drain = tokio::spawn(async move { while events_rx.recv().await.is_some() {} });
    let outcome = state
        .starter
        .execute_turn(request, events_tx, CancelFlag::new())
        .await;
    drain.abort();
    let outcome = outcome.map_err(|detail| starter_error(&detail))?;

    let completed = outcome.completed && !outcome.interrupted;
    let echo_session_id = provided_session_id
        .clone()
        .or_else(|| outcome.session_id.clone())
        .unwrap_or_else(|| session_id.clone());
    let mut response_headers = chat_session_headers(&echo_session_id, session_key.as_deref());
    let finish_reason = outcome.finish_reason();

    // Hard fail (upstream `:1036-1044`): no usable text AND a real
    // failure -> 502 OpenAI envelope, never failure text dressed
    // as message content.
    if outcome.text.is_empty() && (outcome.failed || outcome.partial) {
        let message = outcome
            .error_message
            .clone()
            .filter(|m| !m.is_empty())
            .unwrap_or_else(|| "Agent run did not produce a response.".to_owned());
        let mut body = openai_error(&message, "server_error", None, Some("agent_incomplete"));
        body["error"]["hermes"] = json!({
            "completed": completed,
            "partial": outcome.partial,
            "failed": outcome.failed,
        });
        insert_header(&mut response_headers, "x-hermes-completed", "false");
        insert_header(
            &mut response_headers,
            "x-hermes-partial",
            if outcome.partial { "true" } else { "false" },
        );
        if let (Some(scoped), Some(owner_token)) = (&chat_idem_scoped, &chat_owner_token) {
            state.settle_chat_idempotency(
                scoped,
                owner_token,
                ChatIdempotencyEntry::completed(
                    chat_fingerprint.clone(),
                    Some((
                        StatusCode::BAD_GATEWAY.as_u16(),
                        headers_to_pairs(&response_headers),
                        body.clone(),
                    )),
                    Some(outcome.clone()),
                ),
            );
        }
        return Ok(json_response(
            StatusCode::BAD_GATEWAY,
            response_headers,
            body,
        ));
    }

    let mut body = json!({
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": outcome.text },
            "finish_reason": finish_reason,
        }],
        "usage": outcome.usage.chat_payload(),
    });
    if outcome.partial || outcome.failed || !completed {
        body["hermes"] = outcome.hermes_extras();
        insert_header(&mut response_headers, "x-hermes-completed", "false");
        insert_header(
            &mut response_headers,
            "x-hermes-partial",
            if outcome.partial { "true" } else { "false" },
        );
        if let Some(message) = outcome.error_message.as_deref().filter(|m| !m.is_empty()) {
            let truncated: String = message.chars().take(200).collect();
            insert_header(&mut response_headers, "x-hermes-error", &truncated);
        }
    }
    if let (Some(scoped), Some(owner_token)) = (&chat_idem_scoped, &chat_owner_token) {
        state.settle_chat_idempotency(
            scoped,
            owner_token,
            ChatIdempotencyEntry::completed(
                chat_fingerprint.clone(),
                Some((
                    StatusCode::OK.as_u16(),
                    headers_to_pairs(&response_headers),
                    body.clone(),
                )),
                Some(outcome.clone()),
            ),
        );
    }
    Ok(json_response(StatusCode::OK, response_headers, body))
}

/// Flatten response headers for idempotency replay storage.
fn headers_to_pairs(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .map(|(name, value)| (name.to_string(), value.to_str().unwrap_or("").to_owned()))
        .collect()
}

async fn chat_completions(
    State(state): State<ApiServerState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    match chat_completions_inner(state, headers, body).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

/// Validate a runs `Idempotency-Key` header (upstream `:823-827`):
/// absent/blank is unkeyed; 1-255 visible ASCII is keyed;
/// anything else refuses 400 `invalid_idempotency_key`.
fn parse_idempotency_key(headers: &HeaderMap) -> Result<Option<String>, ApiError> {
    let raw = headers
        .get("idempotency-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .unwrap_or("");
    if raw.is_empty() {
        return Ok(None);
    }
    if raw.len() > 255 || raw.chars().any(|c| (c as u32) < 33 || (c as u32) > 126) {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "Idempotency-Key must be 1-255 visible ASCII characters",
            "invalid_request_error",
            None,
            Some("invalid_idempotency_key"),
        ));
    }
    Ok(Some(raw.to_owned()))
}

fn fingerprint_parts(
    user_message: &str,
    history: &[ChatMessageInput],
    image_urls: &[String],
    session_id: &str,
    session_key: Option<&str>,
    model: &str,
) -> String {
    // Includes the final image URLs: a changed image under the
    // same idempotency key is a different request, never a replay
    // of the original admission.
    let seed = json!({
        "input": user_message,
        "history": history
            .iter()
            .map(|m| json!({ "role": m.role, "content": m.content }))
            .collect::<Vec<_>>(),
        "image_urls": image_urls,
        "session_id": session_id,
        "session_key": session_key,
        "model": model,
    });
    let digest = Sha256::digest(seed.to_string().as_bytes());
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// `POST /v1/runs` (upstream `:805-938`): admit a run, return 202
/// immediately; the turn executes in the background over the same
/// starter as chat completions. In-memory idempotency: a replayed
/// key with the same fingerprint returns the original run
/// (`replayed: true`); a different payload under the same key is
/// a 409 conflict (upstream `:596-604`). Retention is coupled:
/// once the original run is evicted its idempotency entry is gone
/// too, so a replay after eviction executes fresh under a new
/// run id (`replayed: false`) rather than resurrecting the old
/// id. Admission is bounded by [`MAX_LIVE_RUNS`] live runs; past
/// the ceiling a new admission refuses with a named 429
/// `too_many_live_runs` (replays of existing runs are unaffected).
async fn create_run_inner(
    state: ApiServerState,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    state.check_auth(&headers)?;
    let session_key = parse_session_key(&state, &headers)?;
    let idempotency_key = parse_idempotency_key(&headers)?;
    let parsed_body = parse_json_body(&body, "Invalid JSON")?;
    let body_obj = parsed_body.as_object().cloned().unwrap_or_default();

    // `input` parsing (upstream `_run_user_message`, `:755-765`):
    // a string, or a message list whose last entry carries the
    // user message (text + image parts normalized as in chat).
    let raw_input = body_obj.get("input").cloned().unwrap_or(Value::Null);
    if raw_input.is_null() {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "Missing 'input' field",
            "invalid_request_error",
            None,
            None,
        ));
    }
    let (user_message, mut image_urls, input_history) = match &raw_input {
        Value::String(text) => (text.clone(), Vec::<String>::new(), Vec::new()),
        Value::Array(items) => {
            let last = items.last().cloned().unwrap_or(Value::Null);
            let last_content = last.get("content").cloned().unwrap_or(Value::Null);
            let normalized = normalize_content(&last_content, "input[-1].content")?;
            let mut history = Vec::new();
            for item in &items[..items.len().saturating_sub(1)] {
                if let Some(obj) = item.as_object() {
                    let role = obj.get("role").and_then(Value::as_str).unwrap_or("user");
                    if role == "user" || role == "assistant" {
                        let content = obj.get("content").cloned().unwrap_or(Value::Null);
                        let normalized_item = normalize_content(&content, "input.content")?;
                        let mut text = normalized_item.text;
                        for url in &normalized_item.image_urls {
                            text.push_str(&format!(" [image: {url}]"));
                        }
                        history.push(ChatMessageInput {
                            role: role.to_owned(),
                            content: text,
                        });
                    }
                }
            }
            (normalized.text, normalized.image_urls, history)
        }
        _ => (String::new(), Vec::new(), Vec::new()),
    };
    if user_message.trim().is_empty() && image_urls.is_empty() {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "No user message found in input",
            "invalid_request_error",
            None,
            None,
        ));
    }

    // Optional `conversation_history` (upstream `:540-549`): when
    // present it must be an array of {role, content} objects and
    // it precedes any list-input history.
    let mut history: Vec<ChatMessageInput> = Vec::new();
    if let Some(raw_history) = body_obj.get("conversation_history") {
        let Some(entries) = raw_history.as_array() else {
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                "'conversation_history' must be an array of message objects",
                "invalid_request_error",
                None,
                None,
            ));
        };
        for (idx, entry) in entries.iter().enumerate() {
            let Some(obj) = entry.as_object() else {
                return Err(error_response(
                    StatusCode::BAD_REQUEST,
                    &format!("conversation_history[{idx}] must have 'role' and 'content' fields"),
                    "invalid_request_error",
                    None,
                    None,
                ));
            };
            if !obj.contains_key("role") || !obj.contains_key("content") {
                return Err(error_response(
                    StatusCode::BAD_REQUEST,
                    &format!("conversation_history[{idx}] must have 'role' and 'content' fields"),
                    "invalid_request_error",
                    None,
                    None,
                ));
            }
            let role = obj
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let content_value = obj.get("content").cloned().unwrap_or(Value::Null);
            let content = normalize_content(
                &content_value,
                &format!("conversation_history[{idx}].content"),
            )?;
            let mut text = content.text;
            for url in &content.image_urls {
                text.push_str(&format!(" [image: {url}]"));
            }
            history.push(ChatMessageInput {
                role,
                content: text,
            });
        }
    }
    history.extend(input_history);

    // Session selection (upstream `:866-878` precedence, our
    // store-less form): explicit body `session_id`, else the run
    // id; the declared session key rides along for the starter's
    // store to resolve.
    let body_session_id = body_obj
        .get("session_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    if let Some(session_id) = &body_session_id {
        validate_session_value(session_id, "session ID")?;
    }
    let requested_model = body_obj
        .get("model")
        .and_then(Value::as_str)
        .filter(|m| !m.is_empty())
        .map(str::to_owned);
    let model = state.validate_model(requested_model.as_deref())?;

    if state.starter.is_unwired() {
        return Err(unwired_refusal());
    }

    let run_id = state.mint_id("run_", 32);
    let session_id = body_session_id.clone().unwrap_or_else(|| run_id.clone());
    let principal_scope = state.principal_scope();
    // Fingerprint excludes the minted run id (the fallback
    // session), or a faithful retry could never replay; it
    // includes the final image URLs and the principal scope.
    let fingerprint = fingerprint_parts(
        &user_message,
        &history,
        &image_urls,
        body_session_id.as_deref().unwrap_or(""),
        session_key.as_deref(),
        &model,
    );
    let run_idem_scoped = idempotency_key
        .as_ref()
        .map(|key| format!("run\0{principal_scope}\0{key}"));

    // Idempotent replay/conflict is decided before spawning; the
    // reservation is recorded under the same lock acquisition
    // that registers the run, so a raced retry cannot double-run.
    // Retention eviction runs after the locks drop.
    let record = Arc::new(RunRecord::new(
        run_id.clone(),
        session_id.clone(),
        session_key.clone(),
        model.clone(),
    ));
    {
        let mut runs = state.runs.lock().expect("runs lock");
        let mut idem = state.idempotency.lock().expect("idempotency lock");
        if let Some(key) = &run_idem_scoped
            && let Some((original_fingerprint, original_run_id)) = idem.get(key).cloned()
        {
            if original_fingerprint != fingerprint {
                return Err(error_response(
                    StatusCode::CONFLICT,
                    "Idempotency-Key was already used with a different request payload",
                    "invalid_request_error",
                    None,
                    Some("idempotency_key_conflict"),
                ));
            }
            if let Some(existing) = runs.get(&original_run_id) {
                let status = existing.inner.lock().expect("run lock").status.clone();
                drop(idem);
                drop(runs);
                let headers_out = session_key_headers(session_key.as_deref(), true);
                return Ok(json_response(
                    StatusCode::ACCEPTED,
                    headers_out,
                    json!({ "run_id": original_run_id, "status": status, "replayed": true }),
                ));
            }
            // Expired: the original run was evicted. Coupled
            // retention (`evict_runs`) normally removes this entry
            // with it; drop any orphan defensively and fall
            // through to execute fresh under the new run id —
            // never fabricate a status for the evicted id.
            idem.remove(key);
            let mut order = state
                .idempotency_order
                .lock()
                .expect("idempotency order lock");
            order.retain(|queued| queued != key);
            drop(order);
        }
        // Live admission ceiling, counted and enforced under the
        // runs lock so concurrent admissions cannot overshoot.
        let live_runs = runs.values().filter(|run| !run.is_terminal()).count();
        if live_runs >= MAX_LIVE_RUNS {
            return Err(error_response(
                StatusCode::TOO_MANY_REQUESTS,
                &format!(
                    "Too many live runs: admission is capped at {MAX_LIVE_RUNS} \
                     concurrent runs; retry after a run settles"
                ),
                "server_error",
                None,
                Some("too_many_live_runs"),
            ));
        }
        if let Some(key) = &run_idem_scoped {
            idem.insert(key.clone(), (fingerprint, run_id.clone()));
            state
                .idempotency_order
                .lock()
                .expect("idempotency order lock")
                .push_back(key.clone());
        }
        runs.insert(run_id.clone(), record.clone());
        state
            .runs_order
            .lock()
            .expect("runs order lock")
            .push_back(run_id.clone());
    }
    state.evict_runs();
    state.evict_run_idempotency();

    let request = TurnRequest {
        system_prompt: None,
        history,
        user_message,
        image_urls: std::mem::take(&mut image_urls),
        session_id,
        history_from_session: body_session_id.is_some(),
        session_key: session_key.clone(),
        model: requested_model,
        principal_scope,
    };
    tokio::spawn(drive_run(state.starter.clone(), record, request));

    // 202 admission (upstream `_accepted_response`, `:587-593`).
    Ok(json_response(
        StatusCode::ACCEPTED,
        session_key_headers(session_key.as_deref(), false),
        json!({ "run_id": run_id, "status": "started", "replayed": false }),
    ))
}

fn session_key_headers(session_key: Option<&str>, replayed: bool) -> HeaderMap {
    let mut headers = HeaderMap::new();
    if replayed {
        insert_header(&mut headers, "idempotency-replayed", "true");
    }
    if let Some(key) = session_key {
        insert_header(&mut headers, "x-hermes-session-key", key);
    }
    headers
}

async fn create_run(
    State(state): State<ApiServerState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    match create_run_inner(state, headers, body).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

/// `GET /v1/runs/{run_id}` — pollable status (upstream `:1287-1291`).
async fn get_run(
    State(state): State<ApiServerState>,
    headers: HeaderMap,
    Path(run_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    state.check_auth(&headers)?;
    let Some(record) = state.get_run(&run_id) else {
        return Err(run_not_found(&run_id));
    };
    Ok(Json(record.status_payload()))
}

/// `POST /v1/runs/{run_id}/stop` (upstream `:1546-1576`): terminal
/// runs return their status; active runs are flagged stopping and
/// their cancel flag fires. `/cancel` is an alias for the same
/// handler.
async fn stop_run(
    State(state): State<ApiServerState>,
    headers: HeaderMap,
    Path(run_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    state.check_auth(&headers)?;
    let Some(record) = state.get_run(&run_id) else {
        return Err(run_not_found(&run_id));
    };
    if record.is_terminal() {
        return Ok(Json(record.status_payload()));
    }
    {
        let mut inner = record.inner.lock().expect("run lock");
        if !matches!(inner.status.as_str(), "completed" | "failed" | "cancelled") {
            inner.status = "stopping".to_owned();
            inner.updated_at = now_unix_secs();
        }
        inner.cancel.cancel();
    }
    Ok(Json(json!({ "run_id": run_id, "status": "stopping" })))
}

#[derive(Debug, Deserialize)]
struct LastSeqQuery {
    last_seq: Option<String>,
}

/// Explicit gap event (`event: run.gap`): the stream is about to
/// end (or skip ahead) with events the client never received —
/// either its live subscriber queue overflowed and it was
/// detached (`subscriber_overflow`), or its cursor predates the
/// retained backlog (`backlog_evicted`, emitted on connect
/// instead). Clients reconnect with their last seen `seq` and
/// replay-heal from the retained backlog; the gap makes the
/// loss visible instead of a silent discontinuity.
fn run_gap_sse_event(run_id: &str, reason: &str, extra: Value) -> Event {
    let mut data = json!({
        "event": "run.gap",
        "run_id": run_id,
        "timestamp": now_unix_secs(),
        "reason": reason,
    });
    if let Value::Object(fields) = extra
        && let Value::Object(map) = &mut data
    {
        map.extend(fields);
    }
    Event::default()
        .event("run.gap")
        .json_data(&data)
        .unwrap_or_else(|_| Event::default().data(""))
}

fn to_run_sse_event(event: &crate::api::RunEvent) -> Event {
    let mut payload = event.data.clone();
    if let Value::Object(map) = &mut payload {
        map.insert("seq".to_owned(), json!(event.seq));
    }
    Event::default()
        .id(event.seq.to_string())
        .event(event.kind.clone())
        .json_data(&payload)
        .unwrap_or_else(|_| Event::default().data(""))
}

/// `GET /v1/runs/{run_id}/events` — replay-then-live SSE
/// (upstream `:1294-1384`): `Last-Event-ID` header or `?last_seq=`
/// resumes after a sequence number; the stream ends after the
/// terminal run event. Two explicit `run.gap` markers keep loss
/// visible: a cursor predating the retained backlog gets a
/// `backlog_evicted` gap on connect (naming the missing seq
/// range) before the retained replay, and a subscriber detached
/// for overflowing its live queue gets a `subscriber_overflow`
/// gap as the last event before close.
async fn get_run_events(
    State(state): State<ApiServerState>,
    headers: HeaderMap,
    Path(run_id): Path<String>,
    Query(query): Query<LastSeqQuery>,
) -> Result<Sse<impl Stream<Item = Result<Event, std::convert::Infallible>>>, ApiError> {
    state.check_auth(&headers)?;
    let Some(record) = state.get_run(&run_id) else {
        return Err(run_not_found(&run_id));
    };
    let raw_last = headers
        .get("last-event-id")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned)
        .or(query.last_seq);
    let last_seq: i64 = raw_last
        .as_deref()
        .and_then(|s| s.trim().parse::<i64>().ok())
        .map(|n| n.max(-1))
        .unwrap_or(-1);

    // Subscribe before snapshotting replay so no publication can
    // slip between the two; seq filtering dedupes at the seam.
    let (replay_all, live) = record.subscribe();
    // Stale cursor: the events right after the client's cursor
    // already fell out of the retained backlog, so replay would
    // silently skip a seq range. Prefix the replay with a
    // synthetic gap event naming that range (its seq is the last
    // missing one, so the stream's dedupe passes it exactly once).
    let expected_next = (last_seq + 1).max(1) as u64;
    let mut replay: VecDeque<crate::api::RunEvent> = VecDeque::new();
    if let Some(first) = replay_all.first()
        && first.seq > expected_next
    {
        replay.push_back(crate::api::RunEvent {
            seq: first.seq - 1,
            kind: "run.gap".to_owned(),
            data: json!({
                "event": "run.gap",
                "run_id": &run_id,
                "timestamp": now_unix_secs(),
                "reason": "backlog_evicted",
                "missing_from": expected_next,
                "missing_to": first.seq - 1,
            }),
        });
    }
    replay.extend(
        replay_all
            .into_iter()
            .filter(|event| (event.seq as i64) > last_seq),
    );
    let stream = futures::stream::unfold(
        (replay, Some(live), last_seq.max(0) as u64, run_id.clone()),
        |(mut queue, mut rx, mut last, run_id)| async move {
            loop {
                if let Some(event) = queue.pop_front() {
                    if event.seq <= last {
                        continue;
                    }
                    last = event.seq;
                    let terminal = event.is_terminal();
                    if terminal {
                        rx = None;
                    }
                    return Some((Ok(to_run_sse_event(&event)), (queue, rx, last, run_id)));
                }
                let receiver = rx.as_mut()?;
                match receiver.recv().await {
                    // Channel closed without a terminal event
                    // reaching this subscriber: it was detached
                    // for overflowing its queue. Emit the explicit
                    // gap as the final event before closing (the
                    // normal terminal path sets `rx = None` above
                    // and never reaches this branch).
                    None => {
                        let gap = run_gap_sse_event(
                            &run_id,
                            "subscriber_overflow",
                            json!({ "last_seq": last }),
                        );
                        return Some((
                            Ok::<Event, std::convert::Infallible>(gap),
                            (queue, None, last, run_id),
                        ));
                    }
                    Some(event) => {
                        if event.seq <= last {
                            continue;
                        }
                        last = event.seq;
                        let terminal = event.is_terminal();
                        if terminal {
                            rx = None;
                        }
                        return Some((Ok(to_run_sse_event(&event)), (queue, rx, last, run_id)));
                    }
                }
            }
        },
    );
    Ok(Sse::new(stream).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(10))
            .text("keepalive"),
    ))
}

/// Named 404 for every unimplemented route (upstream surfaces this
/// build does not serve: `/v1/responses`, `/v1/capabilities`,
/// `/api/sessions*`, `/api/jobs*`, profile prefixes, run controls).
async fn route_not_found(method: Method, uri: Uri) -> ApiError {
    error_response(
        StatusCode::NOT_FOUND,
        &format!("Not found: {method} {}", uri.path()),
        "invalid_request_error",
        None,
        Some("route_not_found"),
    )
}

/// Build the OpenAI-compatible router: health, models, chat
/// completions, and the runs surface. Anything else is a named
/// 404 via the fallback.
pub fn build_router(state: ApiServerState) -> axum::Router {
    axum::Router::new()
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/runs", post(create_run))
        .route("/v1/runs/{id}", get(get_run))
        .route("/v1/runs/{id}/events", get(get_run_events))
        .route("/v1/runs/{id}/stop", post(stop_run))
        .route("/v1/runs/{id}/cancel", post(stop_run))
        .fallback(route_not_found)
        .with_state(state)
}

/// Bind `addr` (loopback only, exactly like [`crate::api::bind`]:
/// a non-loopback address is refused with `InvalidInput` naming
/// it), spawn the server, and return the concrete local address
/// plus the serve handle.
pub async fn bind(
    state: ApiServerState,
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

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;

    const TEST_KEY: &str = "test-api-key-0123456789abcdef";

    /// Scripted [`RunStarter`] test double: publishes a fixed
    /// event script and returns a fixed completed outcome, with
    /// prompt-keyed variants (`blockme` waits for cancellation,
    /// `failme` errors, `partialme` returns a truncated partial,
    /// `noevents` returns text without deltas). Records every
    /// request it saw. Never used as a production default.
    struct ScriptedTurnStarter {
        seen: Arc<Mutex<Vec<TurnRequest>>>,
        session_id: Option<String>,
    }

    impl ScriptedTurnStarter {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                seen: Arc::new(Mutex::new(Vec::new())),
                session_id: None,
            })
        }

        fn with_session_id(session_id: &str) -> Arc<Self> {
            Arc::new(Self {
                seen: Arc::new(Mutex::new(Vec::new())),
                session_id: Some(session_id.to_owned()),
            })
        }
    }

    fn scripted_outcome(text: &str) -> TurnOutcome {
        TurnOutcome {
            text: text.to_owned(),
            usage: TurnUsage {
                prompt_tokens: 11,
                completion_tokens: 7,
                total_tokens: 18,
            },
            completed: true,
            partial: false,
            failed: false,
            interrupted: false,
            turn_exit_reason: Some("text_response".to_owned()),
            session_id: None,
            error_message: None,
        }
    }

    #[async_trait]
    impl RunStarter for ScriptedTurnStarter {
        async fn execute_turn(
            &self,
            request: TurnRequest,
            events: mpsc::Sender<TurnEvent>,
            cancel: CancelFlag,
        ) -> Result<TurnOutcome, String> {
            self.seen.lock().expect("seen lock").push(request.clone());
            let prompt = request.user_message.as_str();
            if prompt.contains("failme") {
                return Err("scripted starter failure".to_owned());
            }
            if prompt.contains("blockme") {
                let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
                while !cancel.is_cancelled() {
                    if tokio::time::Instant::now() >= deadline {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                let mut outcome = scripted_outcome("");
                outcome.completed = false;
                outcome.interrupted = true;
                outcome.turn_exit_reason = Some("interrupted".to_owned());
                return Ok(outcome);
            }
            if !prompt.contains("noevents") {
                let script = [
                    TurnEvent::ReasoningDelta("thinking aloud".to_owned()),
                    TurnEvent::TextDelta("Hel".to_owned()),
                    TurnEvent::ToolProgress {
                        tool: "terminal".to_owned(),
                        tool_call_id: "call-1".to_owned(),
                        status: "running".to_owned(),
                        label: Some("ls".to_owned()),
                        emoji: Some("🖥".to_owned()),
                    },
                    TurnEvent::TextDelta("lo".to_owned()),
                    TurnEvent::ToolProgress {
                        tool: "terminal".to_owned(),
                        tool_call_id: "call-1".to_owned(),
                        status: "completed".to_owned(),
                        label: None,
                        emoji: None,
                    },
                    TurnEvent::Status {
                        kind: "provider_wait".to_owned(),
                        text: "waiting".to_owned(),
                    },
                ];
                for event in script {
                    if cancel.is_cancelled() {
                        break;
                    }
                    let _ = events.send(event).await;
                }
            }
            if prompt.contains("partialme") {
                let mut outcome = scripted_outcome("partial text");
                outcome.completed = false;
                outcome.partial = true;
                outcome.error_message = Some("output truncated by budget".to_owned());
                return Ok(outcome);
            }
            let text = if prompt.contains("noevents") {
                "fallback text"
            } else {
                "Hello, scripted world"
            };
            let mut outcome = scripted_outcome(text);
            outcome.session_id = self.session_id.clone();
            Ok(outcome)
        }
    }

    /// Starter that signals entry and blocks until released, so
    /// a test can hold one turn in flight while issuing a second
    /// request against the same idempotency key.
    struct GatedTurnStarter {
        seen: Arc<Mutex<Vec<TurnRequest>>>,
        entered: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
    }

    impl GatedTurnStarter {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                seen: Arc::new(Mutex::new(Vec::new())),
                entered: Arc::new(tokio::sync::Notify::new()),
                release: Arc::new(tokio::sync::Notify::new()),
            })
        }
    }

    #[async_trait]
    impl RunStarter for GatedTurnStarter {
        async fn execute_turn(
            &self,
            request: TurnRequest,
            _events: mpsc::Sender<TurnEvent>,
            _cancel: CancelFlag,
        ) -> Result<TurnOutcome, String> {
            self.seen.lock().expect("seen lock").push(request);
            self.entered.notify_one();
            self.release.notified().await;
            Ok(scripted_outcome("gated hello"))
        }
    }

    fn keyed_state(starter: Arc<ScriptedTurnStarter>) -> ApiServerState {
        ApiServerState::new(starter, TEST_KEY, "hermes-test").with_model_aliases(vec![ModelAlias {
            id: "fast-alias".to_owned(),
            root: "hermes-test-fast".to_owned(),
        }])
    }

    async fn bind_state(
        state: ApiServerState,
    ) -> (String, tokio::task::JoinHandle<std::io::Result<()>>) {
        let (addr, handle) = bind(state, SocketAddr::from(([127, 0, 0, 1], 0)))
            .await
            .expect("bind port 0");
        (format!("http://{addr}"), handle)
    }

    fn bearer() -> String {
        format!("Bearer {TEST_KEY}")
    }

    async fn read_stream_until(
        mut stream: impl Stream<Item = Result<Bytes, reqwest::Error>> + Unpin,
        needle: &str,
    ) -> String {
        let mut body = String::new();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while !body.contains(needle) {
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for {needle:?}; received:\n{body}"
            );
            match tokio::time::timeout(Duration::from_secs(2), stream.next()).await {
                Ok(Some(Ok(chunk))) => body.push_str(&String::from_utf8_lossy(&chunk)),
                Ok(Some(Err(err))) => panic!("stream error: {err}"),
                Ok(None) => break,
                Err(_) => panic!("timed out on SSE chunk; received:\n{body}"),
            }
        }
        body
    }

    async fn poll_run_status(
        client: &reqwest::Client,
        base: &str,
        run_id: &str,
        terminal: &[&str],
    ) -> Value {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            let resp = client
                .get(format!("{base}/v1/runs/{run_id}"))
                .header("authorization", bearer())
                .send()
                .await
                .expect("poll run");
            assert_eq!(resp.status(), reqwest::StatusCode::OK, "poll run status");
            let status: Value = resp.json().await.expect("status json");
            if terminal.contains(&status["status"].as_str().unwrap_or("")) {
                return status;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "run {run_id} never reached {terminal:?}; last status: {status}"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn health_is_open_and_models_list_primary_plus_alias() {
        let (base, server) = bind_state(keyed_state(ScriptedTurnStarter::new())).await;
        let client = reqwest::Client::new();

        // Health needs no auth even on a keyed listener.
        let health: Value = client
            .get(format!("{base}/health"))
            .send()
            .await
            .expect("health")
            .error_for_status()
            .expect("health 2xx")
            .json()
            .await
            .expect("health json");
        assert_eq!(health["status"], "ok");
        assert_eq!(health["platform"], "hermes-agent");
        assert!(
            health.get("version").is_none(),
            "no version configured: {health}"
        );

        let v1_health = client
            .get(format!("{base}/v1/health"))
            .send()
            .await
            .expect("v1 health");
        assert_eq!(v1_health.status(), reqwest::StatusCode::OK);

        // Models without the bearer key: named 401 envelope.
        let denied = client
            .get(format!("{base}/v1/models"))
            .send()
            .await
            .expect("models denied");
        assert_eq!(denied.status(), reqwest::StatusCode::UNAUTHORIZED);
        let denied_body: Value = denied.json().await.expect("denied json");
        assert_eq!(denied_body["error"]["code"], "gateway_auth_failed");
        assert_eq!(denied_body["error"]["type"], "gateway_auth_error");

        let models: Value = client
            .get(format!("{base}/v1/models"))
            .header("authorization", bearer())
            .send()
            .await
            .expect("models")
            .error_for_status()
            .expect("models 2xx")
            .json()
            .await
            .expect("models json");
        assert_eq!(models["object"], "list");
        let data = models["data"].as_array().expect("data list");
        assert_eq!(data.len(), 2, "primary + one alias: {models}");
        assert_eq!(data[0]["id"], "hermes-test");
        assert_eq!(data[0]["object"], "model");
        assert_eq!(data[0]["owned_by"], "hermes");
        assert_eq!(data[0]["root"], "hermes-test");
        assert!(data[0]["parent"].is_null());
        assert_eq!(data[1]["id"], "fast-alias");
        assert_eq!(data[1]["root"], "hermes-test-fast");
        assert_eq!(data[1]["parent"], "hermes-test");

        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn chat_nonstream_shape_usage_and_session_headers() {
        let starter = ScriptedTurnStarter::new();
        let seen = starter.seen.clone();
        let (base, server) = bind_state(keyed_state(starter)).await;
        let client = reqwest::Client::new();

        let resp = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", bearer())
            .header("x-hermes-session-id", "sess-123")
            .header("x-hermes-session-key", "chan-1")
            .json(&serde_json::json!({
                "model": "fast-alias",
                "stream": false,
                "messages": [
                    { "role": "system", "content": "Be terse." },
                    { "role": "user", "content": "first question" },
                    { "role": "assistant", "content": "first answer" },
                    { "role": "user", "content": "second question" }
                ]
            }))
            .send()
            .await
            .expect("chat request");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        // Explicit session id echoes verbatim; key echoes too.
        assert_eq!(resp.headers()["x-hermes-session-id"], "sess-123");
        assert_eq!(resp.headers()["x-hermes-session-key"], "chan-1");
        let body: Value = resp.json().await.expect("chat json");
        assert_eq!(body["object"], "chat.completion");
        assert!(
            body["id"].as_str().expect("id").starts_with("chatcmpl-"),
            "{body}"
        );
        assert_eq!(body["model"], "fast-alias");
        assert_eq!(body["choices"][0]["message"]["role"], "assistant");
        assert_eq!(
            body["choices"][0]["message"]["content"],
            "Hello, scripted world"
        );
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(body["usage"]["prompt_tokens"], 11);
        assert_eq!(body["usage"]["completion_tokens"], 7);
        assert_eq!(body["usage"]["total_tokens"], 18);

        // The starter saw the upstream `run_kwargs` split.
        let seen = seen.lock().expect("seen lock");
        assert_eq!(seen.len(), 1);
        let request = &seen[0];
        assert_eq!(request.system_prompt.as_deref(), Some("Be terse."));
        assert_eq!(request.history.len(), 2);
        assert_eq!(request.history[0].role, "user");
        assert_eq!(request.history[0].content, "first question");
        assert_eq!(request.history[1].role, "assistant");
        assert_eq!(request.user_message, "second question");
        assert_eq!(request.session_id, "sess-123");
        assert!(request.history_from_session);
        assert_eq!(request.session_key.as_deref(), Some("chan-1"));
        assert_eq!(request.model.as_deref(), Some("fast-alias"));

        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn chat_stream_emits_openai_delta_sequence_and_done() {
        let (base, server) = bind_state(keyed_state(ScriptedTurnStarter::new())).await;
        let client = reqwest::Client::new();

        let resp = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", bearer())
            .json(&serde_json::json!({
                "stream": true,
                "messages": [{ "role": "user", "content": "stream please" }]
            }))
            .send()
            .await
            .expect("stream chat");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let content_type = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_owned();
        assert!(
            content_type.contains("text/event-stream"),
            "SSE content type, got {content_type:?}"
        );
        let derived = resp.headers()["x-hermes-session-id"]
            .to_str()
            .expect("session header")
            .to_owned();
        assert!(derived.starts_with("api-"), "derived id: {derived}");
        let body = read_stream_until(resp.bytes_stream(), "[DONE]").await;

        // Order: role chunk, reasoning, Hel, tool progress, lo,
        // status, finish chunk with usage, [DONE].
        let at = |needle: &str| {
            body.find(needle)
                .unwrap_or_else(|| panic!("missing {needle:?} in:\n{body}"))
        };
        assert!(at("\"role\":\"assistant\"") < at("reasoning_content"));
        assert!(at("reasoning_content") < at("\"content\":\"Hel\""));
        assert!(at("\"content\":\"Hel\"") < at("hermes.tool.progress"));
        assert!(at("hermes.tool.progress") < at("\"content\":\"lo\""));
        assert!(at("\"content\":\"lo\"") < at("hermes.status"));
        assert!(at("hermes.status") < at("\"finish_reason\":\"stop\""));
        assert!(at("\"finish_reason\":\"stop\"") < at("[DONE]"));
        assert!(
            body.contains("\"prompt_tokens\":11"),
            "usage in finish chunk:\n{body}"
        );
        assert!(
            body.contains("\"object\":\"chat.completion.chunk\""),
            "chunk object:\n{body}"
        );
        assert_eq!(
            body.matches("[DONE]").count(),
            1,
            "exactly one terminator:\n{body}"
        );

        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn chat_stream_fallback_text_when_no_deltas_sent() {
        // Upstream recovery path (`:1223-1226`): a final text that
        // never streamed is emitted once before the finish chunk.
        let (base, server) = bind_state(keyed_state(ScriptedTurnStarter::new())).await;
        let client = reqwest::Client::new();
        let resp = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", bearer())
            .json(&serde_json::json!({
                "stream": true,
                "messages": [{ "role": "user", "content": "noevents please" }]
            }))
            .send()
            .await
            .expect("stream chat");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let body = read_stream_until(resp.bytes_stream(), "[DONE]").await;
        assert_eq!(
            body.matches("fallback text").count(),
            1,
            "fallback emitted exactly once:\n{body}"
        );
        assert!(body.contains("\"finish_reason\":\"stop\""), "{body}");

        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn auth_bad_model_and_message_validation_errors() {
        let (base, server) = bind_state(keyed_state(ScriptedTurnStarter::new())).await;
        let client = reqwest::Client::new();
        let chat_url = format!("{base}/v1/chat/completions");
        let valid_body = serde_json::json!({
            "messages": [{ "role": "user", "content": "hi" }]
        });

        // No bearer -> 401 gateway_auth_failed.
        let denied = client
            .post(&chat_url)
            .json(&valid_body)
            .send()
            .await
            .expect("no-auth chat");
        assert_eq!(denied.status(), reqwest::StatusCode::UNAUTHORIZED);
        let denied_body: Value = denied.json().await.expect("denied json");
        assert_eq!(denied_body["error"]["code"], "gateway_auth_failed");

        // Wrong bearer -> 401.
        let wrong = client
            .post(&chat_url)
            .header("authorization", "Bearer wrong-token")
            .json(&valid_body)
            .send()
            .await
            .expect("wrong-auth chat");
        assert_eq!(wrong.status(), reqwest::StatusCode::UNAUTHORIZED);

        // Bad model -> 400 model_not_found naming the model param.
        let bad_model = client
            .post(&chat_url)
            .header("authorization", bearer())
            .json(&serde_json::json!({
                "model": "no-such-model",
                "messages": [{ "role": "user", "content": "hi" }]
            }))
            .send()
            .await
            .expect("bad model chat");
        assert_eq!(bad_model.status(), reqwest::StatusCode::BAD_REQUEST);
        let bad_body: Value = bad_model.json().await.expect("bad model json");
        assert_eq!(bad_body["error"]["code"], "model_not_found");
        assert_eq!(bad_body["error"]["param"], "model");
        assert_eq!(bad_body["error"]["type"], "invalid_request_error");
        assert!(
            bad_body["error"]["message"]
                .as_str()
                .expect("message")
                .contains("no-such-model"),
            "{bad_body}"
        );

        // Missing messages -> bare invalid_request shape (no param/code keys).
        let missing = client
            .post(&chat_url)
            .header("authorization", bearer())
            .json(&serde_json::json!({ "model": "hermes-test" }))
            .send()
            .await
            .expect("missing messages");
        assert_eq!(missing.status(), reqwest::StatusCode::BAD_REQUEST);
        let missing_body: Value = missing.json().await.expect("missing json");
        assert_eq!(
            missing_body["error"]["message"],
            "Missing or invalid 'messages' field"
        );
        assert_eq!(missing_body["error"]["type"], "invalid_request_error");
        assert!(
            missing_body["error"].get("code").is_none(),
            "{missing_body}"
        );

        // Empty final user message -> bare 400.
        let empty = client
            .post(&chat_url)
            .header("authorization", bearer())
            .json(&serde_json::json!({
                "messages": [{ "role": "user", "content": "   " }]
            }))
            .send()
            .await
            .expect("empty user message");
        assert_eq!(empty.status(), reqwest::StatusCode::BAD_REQUEST);
        let empty_body: Value = empty.json().await.expect("empty json");
        assert_eq!(
            empty_body["error"]["message"],
            "No user message found in messages"
        );

        // File content part -> named unsupported_content_type.
        let file_part = client
            .post(&chat_url)
            .header("authorization", bearer())
            .json(&serde_json::json!({
                "messages": [{ "role": "user", "content": [
                    { "type": "file", "file": { "file_id": "file-1" } }
                ]}]
            }))
            .send()
            .await
            .expect("file part");
        assert_eq!(file_part.status(), reqwest::StatusCode::BAD_REQUEST);
        let file_body: Value = file_part.json().await.expect("file json");
        assert_eq!(file_body["error"]["code"], "unsupported_content_type");
        assert_eq!(file_body["error"]["param"], "messages[0].content");

        // Malformed JSON -> named 400, never a bare axum refusal/panic.
        let malformed = client
            .post(&chat_url)
            .header("authorization", bearer())
            .header("content-type", "application/json")
            .body("{not json")
            .send()
            .await
            .expect("malformed json");
        assert_eq!(malformed.status(), reqwest::StatusCode::BAD_REQUEST);
        let malformed_body: Value = malformed.json().await.expect("malformed json body");
        assert_eq!(
            malformed_body["error"]["message"],
            "Invalid JSON in request body"
        );

        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn session_headers_require_a_configured_key() {
        // Loopback-trust (empty key): continuity headers refuse 403.
        let open_state = ApiServerState::new(ScriptedTurnStarter::new(), "", "hermes-test");
        let (base, server) = bind_state(open_state).await;
        let client = reqwest::Client::new();
        let chat_url = format!("{base}/v1/chat/completions");
        let body = serde_json::json!({
            "messages": [{ "role": "user", "content": "steady conversation" }]
        });

        let session_id_resp = client
            .post(&chat_url)
            .header("x-hermes-session-id", "sess-1")
            .json(&body)
            .send()
            .await
            .expect("session id without key");
        assert_eq!(session_id_resp.status(), reqwest::StatusCode::FORBIDDEN);
        let session_id_body: Value = session_id_resp.json().await.expect("403 json");
        assert!(
            session_id_body["error"]["message"]
                .as_str()
                .expect("message")
                .contains("Session continuation requires API key authentication"),
            "{session_id_body}"
        );

        let session_key_resp = client
            .post(&chat_url)
            .header("x-hermes-session-key", "chan-1")
            .json(&body)
            .send()
            .await
            .expect("session key without key");
        assert_eq!(session_key_resp.status(), reqwest::StatusCode::FORBIDDEN);

        // Header-less calls derive an isolated session id per
        // independent request (Hexe #5 H2 supersedes upstream's
        // stable bare derivation, which shared one transcript
        // across every client with the same opening).
        let mut derived_ids = Vec::new();
        for _ in 0..2 {
            let resp = client
                .post(&chat_url)
                .json(&body)
                .send()
                .await
                .expect("headerless chat");
            assert_eq!(resp.status(), reqwest::StatusCode::OK);
            derived_ids.push(
                resp.headers()["x-hermes-session-id"]
                    .to_str()
                    .expect("derived header")
                    .to_owned(),
            );
        }
        assert_ne!(derived_ids[0], derived_ids[1], "derived ids are isolated");
        assert!(derived_ids[0].starts_with("api-"), "{}", derived_ids[0]);
        server.abort();

        // Keyed listener: path-unsafe session id refuses 400.
        let (base, server) = bind_state(keyed_state(ScriptedTurnStarter::new())).await;
        let bad = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", bearer())
            .header("x-hermes-session-id", "a/b")
            .json(&body)
            .send()
            .await
            .expect("unsafe session id");
        assert_eq!(bad.status(), reqwest::StatusCode::BAD_REQUEST);
        let bad_body: Value = bad.json().await.expect("bad session json");
        assert_eq!(bad_body["error"]["message"], "Invalid session ID");

        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn partial_and_starter_failure_map_honestly() {
        let (base, server) = bind_state(keyed_state(ScriptedTurnStarter::new())).await;
        let client = reqwest::Client::new();

        // Partial with text: 200, finish length, hermes extras.
        let partial = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", bearer())
            .json(&serde_json::json!({
                "messages": [{ "role": "user", "content": "partialme please" }]
            }))
            .send()
            .await
            .expect("partial chat");
        assert_eq!(partial.status(), reqwest::StatusCode::OK);
        assert_eq!(partial.headers()["x-hermes-partial"], "true");
        assert_eq!(partial.headers()["x-hermes-completed"], "false");
        let partial_body: Value = partial.json().await.expect("partial json");
        assert_eq!(
            partial_body["choices"][0]["message"]["content"],
            "partial text"
        );
        assert_eq!(partial_body["choices"][0]["finish_reason"], "length");
        assert_eq!(partial_body["hermes"]["partial"], true);
        assert_eq!(partial_body["hermes"]["error_code"], "output_truncated");

        // Starter Err: named 500 server_error, no fake completion.
        let failed = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", bearer())
            .json(&serde_json::json!({
                "messages": [{ "role": "user", "content": "failme please" }]
            }))
            .send()
            .await
            .expect("failing chat");
        assert_eq!(failed.status(), reqwest::StatusCode::INTERNAL_SERVER_ERROR);
        let failed_body: Value = failed.json().await.expect("failed json");
        assert_eq!(failed_body["error"]["type"], "server_error");
        assert_eq!(failed_body["error"]["message"], "scripted starter failure");
        assert!(
            failed_body.get("choices").is_none(),
            "no completion on failure: {failed_body}"
        );

        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn runs_create_poll_events_and_idempotency() {
        let (base, server) = bind_state(keyed_state(ScriptedTurnStarter::new())).await;
        let client = reqwest::Client::new();

        let created = client
            .post(format!("{base}/v1/runs"))
            .header("authorization", bearer())
            .header("idempotency-key", "run-key-1")
            .json(&serde_json::json!({ "input": "run hello" }))
            .send()
            .await
            .expect("create run");
        assert_eq!(created.status(), reqwest::StatusCode::ACCEPTED);
        let created_body: Value = created.json().await.expect("created json");
        let run_id = created_body["run_id"].as_str().expect("run_id").to_owned();
        assert!(run_id.starts_with("run_"), "{created_body}");
        assert_eq!(created_body["status"], "started");
        assert_eq!(created_body["replayed"], false);

        // Faithful retry under the same key replays the same run.
        let replayed = client
            .post(format!("{base}/v1/runs"))
            .header("authorization", bearer())
            .header("idempotency-key", "run-key-1")
            .json(&serde_json::json!({ "input": "run hello" }))
            .send()
            .await
            .expect("replayed run");
        assert_eq!(replayed.status(), reqwest::StatusCode::ACCEPTED);
        assert_eq!(replayed.headers()["idempotency-replayed"], "true");
        let replayed_body: Value = replayed.json().await.expect("replayed json");
        assert_eq!(replayed_body["run_id"], run_id);
        assert_eq!(replayed_body["replayed"], true);

        // Same key, different payload -> named 409 conflict.
        let conflict = client
            .post(format!("{base}/v1/runs"))
            .header("authorization", bearer())
            .header("idempotency-key", "run-key-1")
            .json(&serde_json::json!({ "input": "different input" }))
            .send()
            .await
            .expect("conflicting run");
        assert_eq!(conflict.status(), reqwest::StatusCode::CONFLICT);
        let conflict_body: Value = conflict.json().await.expect("conflict json");
        assert_eq!(conflict_body["error"]["code"], "idempotency_key_conflict");

        // Poll to completion: output + agent-shaped usage ride along.
        let status = poll_run_status(&client, &base, &run_id, &["completed"]).await;
        assert_eq!(status["object"], "hermes.run");
        assert_eq!(status["output"], "Hello, scripted world");
        assert_eq!(status["usage"]["input_tokens"], 11);
        assert_eq!(status["usage"]["output_tokens"], 7);
        assert_eq!(status["model"], "hermes-test");

        // Events replay: deltas then the terminal event.
        let events_resp = client
            .get(format!("{base}/v1/runs/{run_id}/events"))
            .header("authorization", bearer())
            .send()
            .await
            .expect("run events");
        assert_eq!(events_resp.status(), reqwest::StatusCode::OK);
        let events = read_stream_until(events_resp.bytes_stream(), "run.completed").await;
        assert!(events.contains("event: message.delta"), "{events}");
        assert!(events.contains("\"delta\":\"Hel\""), "{events}");
        assert!(events.contains("\"event\":\"run.completed\""), "{events}");
        assert!(events.contains("\"seq\":1"), "seq stamped: {events}");

        // Resume after seq 2 (the "Hel" delta) skips that delta.
        let resumed_resp = client
            .get(format!("{base}/v1/runs/{run_id}/events"))
            .header("authorization", bearer())
            .header("last-event-id", "2")
            .send()
            .await
            .expect("resumed events");
        let resumed = read_stream_until(resumed_resp.bytes_stream(), "run.completed").await;
        assert!(!resumed.contains("\"delta\":\"Hel\""), "{resumed}");
        assert!(resumed.contains("\"delta\":\"lo\""), "{resumed}");

        // Unknown run: named 404 on poll, events, and stop.
        for action in ["get", "events", "stop"] {
            let resp = match action {
                "get" => client
                    .get(format!("{base}/v1/runs/run-nope"))
                    .header("authorization", bearer())
                    .send()
                    .await
                    .expect("unknown get"),
                "events" => client
                    .get(format!("{base}/v1/runs/run-nope/events"))
                    .header("authorization", bearer())
                    .send()
                    .await
                    .expect("unknown events"),
                _ => client
                    .post(format!("{base}/v1/runs/run-nope/stop"))
                    .header("authorization", bearer())
                    .send()
                    .await
                    .expect("unknown stop"),
            };
            assert_eq!(resp.status(), reqwest::StatusCode::NOT_FOUND, "{action}");
            let body: Value = resp.json().await.expect("404 json");
            assert_eq!(body["error"]["code"], "run_not_found", "{action}: {body}");
            assert!(
                body["error"]["message"]
                    .as_str()
                    .expect("message")
                    .contains("run-nope"),
                "{action}: {body}"
            );
        }

        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn runs_stop_cancels_a_blocking_turn() {
        let (base, server) = bind_state(keyed_state(ScriptedTurnStarter::new())).await;
        let client = reqwest::Client::new();

        let created = client
            .post(format!("{base}/v1/runs"))
            .header("authorization", bearer())
            .json(&serde_json::json!({ "input": "blockme please" }))
            .send()
            .await
            .expect("create blocking run");
        assert_eq!(created.status(), reqwest::StatusCode::ACCEPTED);
        let run_id = created.json::<Value>().await.expect("created json")["run_id"]
            .as_str()
            .expect("run_id")
            .to_owned();

        // Let the turn start, then stop it.
        let running = poll_run_status(&client, &base, &run_id, &["running"]).await;
        assert_eq!(running["status"], "running");
        let stopped = client
            .post(format!("{base}/v1/runs/{run_id}/stop"))
            .header("authorization", bearer())
            .send()
            .await
            .expect("stop run");
        assert_eq!(stopped.status(), reqwest::StatusCode::OK);
        let stopped_body: Value = stopped.json().await.expect("stop json");
        assert_eq!(stopped_body["run_id"], run_id);
        assert_eq!(stopped_body["status"], "stopping");

        // The cooperative starter settles cancelled promptly.
        let settled = poll_run_status(&client, &base, &run_id, &["cancelled"]).await;
        assert_eq!(settled["status"], "cancelled");

        // Stopping a terminal run returns its status (upstream).
        let again = client
            .post(format!("{base}/v1/runs/{run_id}/cancel"))
            .header("authorization", bearer())
            .send()
            .await
            .expect("cancel alias on terminal run");
        assert_eq!(again.status(), reqwest::StatusCode::OK);
        let again_body: Value = again.json().await.expect("again json");
        assert_eq!(again_body["status"], "cancelled");

        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn unwired_default_refuses_every_turn_by_name() {
        let (base, server) = bind_state(ApiServerState::unwired()).await;
        let client = reqwest::Client::new();

        // Non-streaming chat: named 503, input never echoed as content.
        let chat = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&serde_json::json!({
                "messages": [{ "role": "user", "content": "echo me please" }]
            }))
            .send()
            .await
            .expect("unwired chat");
        assert_eq!(chat.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
        let chat_body: Value = chat.json().await.expect("unwired chat json");
        assert_eq!(chat_body["error"]["code"], "turn_starter_unwired");
        assert!(
            chat_body["error"]["message"]
                .as_str()
                .expect("message")
                .contains("nothing was run"),
            "{chat_body}"
        );
        assert!(chat_body.get("choices").is_none(), "{chat_body}");

        // Streaming chat: same named 503 JSON, not a fake SSE stream.
        let streaming = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&serde_json::json!({
                "stream": true,
                "messages": [{ "role": "user", "content": "echo me please" }]
            }))
            .send()
            .await
            .expect("unwired streaming chat");
        assert_eq!(streaming.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
        let streaming_body: Value = streaming.json().await.expect("unwired stream json");
        assert_eq!(streaming_body["error"]["code"], "turn_starter_unwired");

        // Runs: named 503 at admission, no run recorded.
        let run = client
            .post(format!("{base}/v1/runs"))
            .json(&serde_json::json!({ "input": "echo me please" }))
            .send()
            .await
            .expect("unwired run");
        assert_eq!(run.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);

        // Models/health still serve (loopback-trust, empty key).
        let models: Value = client
            .get(format!("{base}/v1/models"))
            .send()
            .await
            .expect("unwired models")
            .error_for_status()
            .expect("models 2xx")
            .json()
            .await
            .expect("models json");
        assert_eq!(models["data"][0]["id"], "hermes-agent");

        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn unknown_routes_are_named_404s() {
        let (base, server) = bind_state(keyed_state(ScriptedTurnStarter::new())).await;
        let client = reqwest::Client::new();
        for path in [
            "/v1/responses",
            "/v1/capabilities",
            "/api/sessions",
            "/nope",
        ] {
            let resp = client
                .get(format!("{base}{path}"))
                .header("authorization", bearer())
                .send()
                .await
                .expect("unknown route");
            assert_eq!(resp.status(), reqwest::StatusCode::NOT_FOUND, "{path}");
            let body: Value = resp.json().await.expect("404 json");
            assert_eq!(body["error"]["code"], "route_not_found", "{path}: {body}");
            assert!(
                body["error"]["message"]
                    .as_str()
                    .expect("message")
                    .contains(path),
                "{path}: {body}"
            );
        }
        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn starter_resolved_session_id_wins_over_derived() {
        // Upstream echoes `result.session_id` over the derived id
        // for header-less calls (`:1031`).
        let starter = ScriptedTurnStarter::with_session_id("api-live-tip");
        let (base, server) = bind_state(keyed_state(starter)).await;
        let client = reqwest::Client::new();
        let resp = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", bearer())
            .json(&serde_json::json!({
                "messages": [{ "role": "user", "content": "who am i" }]
            }))
            .send()
            .await
            .expect("chat request");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        assert_eq!(resp.headers()["x-hermes-session-id"], "api-live-tip");
        server.abort();
    }

    #[test]
    fn derivation_finish_reason_and_flattening_units() {
        // Stable per (system, first user); differs across openings.
        let a = derive_chat_session_id(Some("sys"), "hello");
        assert_eq!(a, derive_chat_session_id(Some("sys"), "hello"));
        assert_ne!(a, derive_chat_session_id(Some("sys"), "other"));
        assert_ne!(a, derive_chat_session_id(None, "hello"));
        assert!(a.starts_with("api-") && a.len() == "api-".len() + 16, "{a}");

        // Terminal/finish mapping mirrors upstream helpers.
        let budget = TurnOutcome {
            text: "wrap-up".to_owned(),
            usage: TurnUsage::default(),
            completed: false,
            partial: false,
            failed: false,
            interrupted: false,
            turn_exit_reason: Some("budget_exhausted".to_owned()),
            session_id: None,
            error_message: None,
        };
        assert_eq!(budget.finish_reason(), "length");
        assert_eq!(budget.terminal_status(), "failed");
        let interrupted = TurnOutcome {
            interrupted: true,
            completed: false,
            turn_exit_reason: None,
            ..budget.clone()
        };
        assert_eq!(interrupted.finish_reason(), "cancelled");
        assert_eq!(interrupted.terminal_status(), "cancelled");

        // prompt_text flattening keeps images visible as markers.
        let request = TurnRequest {
            system_prompt: Some("sys".to_owned()),
            history: vec![ChatMessageInput {
                role: "user".to_owned(),
                content: "earlier".to_owned(),
            }],
            user_message: "now".to_owned(),
            image_urls: vec!["https://example.invalid/x.png".to_owned()],
            session_id: "s1".to_owned(),
            history_from_session: false,
            session_key: None,
            model: None,
            principal_scope: "test-principal".to_owned(),
        };
        let flat = request.prompt_text();
        assert!(flat.contains("sys"), "{flat}");
        assert!(flat.contains("user: earlier"), "{flat}");
        assert!(flat.contains("now"), "{flat}");
        assert!(
            flat.contains("[image: https://example.invalid/x.png]"),
            "{flat}"
        );

        // Unwired starter refuses by name and records nothing runable.
        let starter = UnwiredTurnStarter;
        assert!(starter.is_unwired());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn independent_identical_first_messages_get_isolated_sessions() {
        // H2 regression: two independent header-less requests with
        // byte-identical system prompt + first user message must
        // never derive the same session (no shared transcript).
        let starter = ScriptedTurnStarter::new();
        let seen = starter.seen.clone();
        let (base, server) = bind_state(keyed_state(starter)).await;
        let client = reqwest::Client::new();
        let body = serde_json::json!({
            "messages": [
                { "role": "system", "content": "Be helpful." },
                { "role": "user", "content": "identical opening" }
            ]
        });
        let mut session_headers = Vec::new();
        for _ in 0..2 {
            let resp = client
                .post(format!("{base}/v1/chat/completions"))
                .header("authorization", bearer())
                .json(&body)
                .send()
                .await
                .expect("chat request");
            assert_eq!(resp.status(), reqwest::StatusCode::OK);
            session_headers.push(
                resp.headers()["x-hermes-session-id"]
                    .to_str()
                    .expect("session header")
                    .to_owned(),
            );
            let _: Value = resp.json().await.expect("chat json");
        }
        assert_ne!(
            session_headers[0], session_headers[1],
            "independent requests must not share a derived session: {session_headers:?}"
        );
        let seen = seen.lock().expect("seen lock");
        assert_eq!(seen.len(), 2);
        assert_ne!(seen[0].session_id, seen[1].session_id);
        assert!(!seen[0].history_from_session && !seen[1].history_from_session);
        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn explicit_continuation_is_scoped_to_calling_principal() {
        // H2 regression: the same raw explicit session id from two
        // principals (two listeners, two API keys, one shared
        // starter/store seam) resolves to different scoped store
        // keys, so the second principal loads an empty transcript;
        // the owning principal's continuation resolves identically.
        let starter = ScriptedTurnStarter::new();
        let seen = starter.seen.clone();
        let key_a = "principal-a-key-0123456789";
        let key_b = "principal-b-key-0123456789";
        let state_a = ApiServerState::new(starter.clone(), key_a, "hermes-test");
        let state_b = ApiServerState::new(starter.clone(), key_b, "hermes-test");
        let (base_a, server_a) = bind_state(state_a).await;
        let (base_b, server_b) = bind_state(state_b).await;
        let client = reqwest::Client::new();
        let body = serde_json::json!({
            "messages": [{ "role": "user", "content": "continue please" }]
        });
        for (base, key) in [(&base_a, key_a), (&base_b, key_b), (&base_a, key_a)] {
            let resp = client
                .post(format!("{base}/v1/chat/completions"))
                .header("authorization", format!("Bearer {key}"))
                .header("x-hermes-session-id", "shared-raw-id")
                .json(&body)
                .send()
                .await
                .expect("chat request");
            assert_eq!(resp.status(), reqwest::StatusCode::OK);
            // The raw client id still echoes verbatim.
            assert_eq!(resp.headers()["x-hermes-session-id"], "shared-raw-id");
            let _: Value = resp.json().await.expect("chat json");
        }
        let seen = seen.lock().expect("seen lock");
        assert_eq!(seen.len(), 3);
        assert_ne!(seen[0].principal_scope, seen[1].principal_scope);
        assert_eq!(seen[0].principal_scope, seen[2].principal_scope);
        let scoped =
            |req: &TurnRequest| scoped_store_session_id(&req.principal_scope, &req.session_id);
        assert_ne!(
            scoped(&seen[0]),
            scoped(&seen[1]),
            "other principal is isolated"
        );
        assert_eq!(
            scoped(&seen[0]),
            scoped(&seen[2]),
            "owner continuation binds"
        );
        assert!(seen.iter().all(|req| req.history_from_session));
        server_a.abort();
        server_b.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn declared_session_key_keeps_stable_derived_session() {
        // Explicit continuity survives the H2 fix: a declared
        // session key seeds a stable derivation within the caller.
        let starter = ScriptedTurnStarter::new();
        let seen = starter.seen.clone();
        let (base, server) = bind_state(keyed_state(starter)).await;
        let client = reqwest::Client::new();
        let body = serde_json::json!({
            "messages": [{ "role": "user", "content": "same opening" }]
        });
        for _ in 0..2 {
            let resp = client
                .post(format!("{base}/v1/chat/completions"))
                .header("authorization", bearer())
                .header("x-hermes-session-key", "chan-9")
                .json(&body)
                .send()
                .await
                .expect("chat request");
            assert_eq!(resp.status(), reqwest::StatusCode::OK);
            let _: Value = resp.json().await.expect("chat json");
        }
        let seen = seen.lock().expect("seen lock");
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].session_id, seen[1].session_id);
        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn chat_idempotency_replays_and_conflicts() {
        let starter = ScriptedTurnStarter::new();
        let seen = starter.seen.clone();
        let (base, server) = bind_state(keyed_state(starter)).await;
        let client = reqwest::Client::new();
        let url = format!("{base}/v1/chat/completions");
        let body = serde_json::json!({
            "messages": [{ "role": "user", "content": "idem hello" }]
        });
        let first = client
            .post(&url)
            .header("authorization", bearer())
            .header("idempotency-key", "chat-key-1")
            .json(&body)
            .send()
            .await
            .expect("first chat");
        assert_eq!(first.status(), reqwest::StatusCode::OK);
        let first_body: Value = first.json().await.expect("first json");

        let replay = client
            .post(&url)
            .header("authorization", bearer())
            .header("idempotency-key", "chat-key-1")
            .json(&body)
            .send()
            .await
            .expect("replay chat");
        assert_eq!(replay.status(), reqwest::StatusCode::OK);
        assert_eq!(replay.headers()["idempotency-replayed"], "true");
        let replay_body: Value = replay.json().await.expect("replay json");
        assert_eq!(replay_body, first_body, "replayed response is verbatim");
        assert_eq!(
            seen.lock().expect("seen lock").len(),
            1,
            "starter ran exactly once"
        );

        let conflict = client
            .post(&url)
            .header("authorization", bearer())
            .header("idempotency-key", "chat-key-1")
            .json(&serde_json::json!({
                "messages": [{ "role": "user", "content": "different hello" }]
            }))
            .send()
            .await
            .expect("conflict chat");
        assert_eq!(conflict.status(), reqwest::StatusCode::CONFLICT);
        let conflict_body: Value = conflict.json().await.expect("conflict json");
        assert_eq!(conflict_body["error"]["code"], "idempotency_key_conflict");
        assert_eq!(seen.lock().expect("seen lock").len(), 1);
        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn run_idempotency_fingerprint_includes_image_urls() {
        let starter = ScriptedTurnStarter::new();
        let (base, server) = bind_state(keyed_state(starter)).await;
        let client = reqwest::Client::new();
        let url = format!("{base}/v1/runs");
        let run_body = |image: &str| {
            serde_json::json!({
                "input": [{
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "look" },
                        { "type": "image_url", "image_url": { "url": image } }
                    ]
                }]
            })
        };
        let first = client
            .post(&url)
            .header("authorization", bearer())
            .header("idempotency-key", "run-key-img")
            .json(&run_body("https://example.invalid/a.png"))
            .send()
            .await
            .expect("first run");
        assert_eq!(first.status(), reqwest::StatusCode::ACCEPTED);
        let first_body: Value = first.json().await.expect("first json");

        let replay = client
            .post(&url)
            .header("authorization", bearer())
            .header("idempotency-key", "run-key-img")
            .json(&run_body("https://example.invalid/a.png"))
            .send()
            .await
            .expect("replay run");
        assert_eq!(replay.status(), reqwest::StatusCode::ACCEPTED);
        let replay_body: Value = replay.json().await.expect("replay json");
        assert_eq!(replay_body["run_id"], first_body["run_id"]);
        assert_eq!(replay_body["replayed"], true);

        let conflict = client
            .post(&url)
            .header("authorization", bearer())
            .header("idempotency-key", "run-key-img")
            .json(&run_body("https://example.invalid/b.png"))
            .send()
            .await
            .expect("conflict run");
        assert_eq!(
            conflict.status(),
            reqwest::StatusCode::CONFLICT,
            "a changed final image URL must not replay the original admission"
        );
        server.abort();
    }

    #[test]
    fn retention_caps_evict_oldest_terminal_runs_and_entries() {
        let state = ApiServerState::new(ScriptedTurnStarter::new(), TEST_KEY, "hermes-test");
        for i in 0..(MAX_RETAINED_RUNS + 5) {
            let record = Arc::new(RunRecord::new(
                format!("run_old_{i}"),
                "sess".to_owned(),
                None,
                "hermes-test".to_owned(),
            ));
            record.set_status("completed");
            state.insert_run(record);
        }
        let runs = state.runs.lock().expect("runs lock");
        assert_eq!(runs.len(), MAX_RETAINED_RUNS);
        assert!(!runs.contains_key("run_old_0"), "oldest evicted");
        assert!(
            runs.contains_key(&format!("run_old_{}", MAX_RETAINED_RUNS + 4)),
            "newest retained"
        );
        drop(runs);
        for i in 0..(MAX_RUN_IDEMPOTENCY_ENTRIES + 3) {
            state.insert_run_idempotency(
                format!("run\0scope\0key-{i}"),
                "fp".to_owned(),
                format!("run_{i}"),
            );
        }
        let idem = state.idempotency.lock().expect("idempotency lock");
        assert_eq!(idem.len(), MAX_RUN_IDEMPOTENCY_ENTRIES);
    }

    #[test]
    fn run_event_backlog_and_subscriber_queue_are_bounded() {
        let record = Arc::new(RunRecord::new(
            "run_bounded".to_owned(),
            "sess".to_owned(),
            None,
            "hermes-test".to_owned(),
        ));
        let (_replay, mut receiver) = record.subscribe();
        for i in 0..(MAX_RUN_EVENT_BACKLOG + 5) {
            record.publish("message.delta", json!({ "delta": i.to_string() }));
        }
        let inner = record.inner.lock().expect("run lock");
        assert_eq!(inner.events.len(), MAX_RUN_EVENT_BACKLOG);
        let seqs: Vec<u64> = inner.events.iter().map(|e| e.seq).collect();
        assert!(
            seqs.windows(2).all(|w| w[1] == w[0] + 1),
            "seq stays monotonic across backlog eviction"
        );
        // The undrained subscriber was detached at the 256 bound
        // instead of accumulating without limit.
        assert!(inner.senders.is_empty(), "slow subscriber detached");
        drop(inner);
        let mut drained = 0;
        while receiver.try_recv().is_ok() {
            drained += 1;
        }
        assert_eq!(drained, RUN_SUBSCRIBER_QUEUE_LIMIT);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn evicted_run_replay_executes_fresh_never_fabricated_started() {
        let starter = ScriptedTurnStarter::new();
        let seen = starter.seen.clone();
        let state = keyed_state(starter);
        let shared = state.clone();
        let (base, server) = bind_state(state).await;
        let client = reqwest::Client::new();
        let url = format!("{base}/v1/runs");
        let body = serde_json::json!({ "input": "evict me" });
        let first = client
            .post(&url)
            .header("authorization", bearer())
            .header("idempotency-key", "run-key-evict")
            .json(&body)
            .send()
            .await
            .expect("first run");
        assert_eq!(first.status(), reqwest::StatusCode::ACCEPTED);
        let first_body: Value = first.json().await.expect("first json");
        assert_eq!(first_body["replayed"], false);
        let run_id = first_body["run_id"].as_str().expect("run id").to_owned();
        poll_run_status(&client, &base, &run_id, &["completed"]).await;

        // Force retention eviction of the completed run (and, by
        // coupled retention, its idempotency entry).
        for i in 0..MAX_RETAINED_RUNS {
            let record = Arc::new(RunRecord::new(
                format!("run_dummy_{i}"),
                "sess".to_owned(),
                None,
                "hermes-test".to_owned(),
            ));
            record.set_status("completed");
            shared.insert_run(record);
        }
        assert!(shared.get_run(&run_id).is_none(), "run evicted");
        {
            let idem = shared.idempotency.lock().expect("idempotency lock");
            assert!(
                idem.values().all(|(_, existing)| existing != &run_id),
                "idempotency entry evicted with its run"
            );
        }
        let gone = client
            .get(format!("{base}/v1/runs/{run_id}"))
            .header("authorization", bearer())
            .send()
            .await
            .expect("poll evicted run");
        assert_eq!(gone.status(), reqwest::StatusCode::NOT_FOUND);

        // Replay after eviction: fresh execution under a new id,
        // never `replayed: true` with a fabricated `started` for
        // the evicted (404-polling) id.
        let replay = client
            .post(&url)
            .header("authorization", bearer())
            .header("idempotency-key", "run-key-evict")
            .json(&body)
            .send()
            .await
            .expect("replay run");
        assert_eq!(replay.status(), reqwest::StatusCode::ACCEPTED);
        assert!(
            replay.headers().get("idempotency-replayed").is_none(),
            "fresh execution carries no replay marker"
        );
        let replay_body: Value = replay.json().await.expect("replay json");
        assert_eq!(replay_body["replayed"], false);
        let fresh_id = replay_body["run_id"].as_str().expect("fresh id").to_owned();
        assert_ne!(fresh_id, run_id, "fresh run id, not the evicted one");
        let status = poll_run_status(&client, &base, &fresh_id, &["completed"]).await;
        assert_eq!(status["status"], "completed");
        assert_eq!(
            seen.lock().expect("seen lock").len(),
            2,
            "starter ran for the original and the fresh execution only"
        );
        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn live_run_admission_cap_refuses_beyond_bound() {
        let starter = ScriptedTurnStarter::new();
        let seen = starter.seen.clone();
        let state = keyed_state(starter);
        let shared = state.clone();
        // Fill the live ceiling with non-terminal records
        // directly (retention keeps them: live runs never evict).
        for i in 0..MAX_LIVE_RUNS {
            shared.insert_run(Arc::new(RunRecord::new(
                format!("run_live_{i}"),
                "sess".to_owned(),
                None,
                "hermes-test".to_owned(),
            )));
        }
        let (base, server) = bind_state(state).await;
        let client = reqwest::Client::new();
        let refused = client
            .post(format!("{base}/v1/runs"))
            .header("authorization", bearer())
            .json(&serde_json::json!({ "input": "one too many" }))
            .send()
            .await
            .expect("over-cap run");
        assert_eq!(refused.status(), reqwest::StatusCode::TOO_MANY_REQUESTS);
        let refused_body: Value = refused.json().await.expect("refused json");
        assert_eq!(refused_body["error"]["code"], "too_many_live_runs");
        assert_eq!(seen.lock().expect("seen lock").len(), 0, "nothing executed");
        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn concurrent_duplicate_chat_executes_starter_once() {
        let gated = GatedTurnStarter::new();
        let seen = gated.seen.clone();
        let entered = gated.entered.clone();
        let release = gated.release.clone();
        let starter: Arc<dyn RunStarter> = gated;
        let state = ApiServerState::new(starter, TEST_KEY, "hermes-test");
        let (base, server) = bind_state(state).await;
        let client = reqwest::Client::new();
        let url = format!("{base}/v1/chat/completions");
        let body = serde_json::json!({
            "messages": [{ "role": "user", "content": "gated hello" }]
        });

        let first_client = client.clone();
        let first_url = url.clone();
        let first_body = body.clone();
        let first = tokio::spawn(async move {
            first_client
                .post(&first_url)
                .header("authorization", bearer())
                .header("idempotency-key", "chat-key-gated")
                .json(&first_body)
                .send()
                .await
                .expect("first chat")
        });
        tokio::time::timeout(Duration::from_secs(10), entered.notified())
            .await
            .expect("starter entered within deadline");

        // Same key + same body while in flight: explicit 409,
        // no second execution.
        let duplicate = client
            .post(&url)
            .header("authorization", bearer())
            .header("idempotency-key", "chat-key-gated")
            .json(&body)
            .send()
            .await
            .expect("duplicate chat");
        assert_eq!(duplicate.status(), reqwest::StatusCode::CONFLICT);
        let duplicate_body: Value = duplicate.json().await.expect("duplicate json");
        assert_eq!(duplicate_body["error"]["code"], "idempotency_in_flight");

        // Same key + different body while in flight: conflict.
        let conflict = client
            .post(&url)
            .header("authorization", bearer())
            .header("idempotency-key", "chat-key-gated")
            .json(&serde_json::json!({
                "messages": [{ "role": "user", "content": "different gated" }]
            }))
            .send()
            .await
            .expect("conflicting chat");
        assert_eq!(conflict.status(), reqwest::StatusCode::CONFLICT);
        let conflict_body: Value = conflict.json().await.expect("conflict json");
        assert_eq!(conflict_body["error"]["code"], "idempotency_key_conflict");
        assert_eq!(
            seen.lock().expect("seen lock").len(),
            1,
            "starter ran exactly once while in flight"
        );

        release.notify_one();
        let first_resp = tokio::time::timeout(Duration::from_secs(10), first)
            .await
            .expect("first chat settled")
            .expect("first chat task");
        assert_eq!(first_resp.status(), reqwest::StatusCode::OK);

        // After settle, a retry replays the outcome instead of
        // executing again.
        let replay = client
            .post(&url)
            .header("authorization", bearer())
            .header("idempotency-key", "chat-key-gated")
            .json(&body)
            .send()
            .await
            .expect("settled replay");
        assert_eq!(replay.status(), reqwest::StatusCode::OK);
        assert_eq!(replay.headers()["idempotency-replayed"], "true");
        assert_eq!(seen.lock().expect("seen lock").len(), 1);
        server.abort();
    }

    #[test]
    fn stale_owner_guard_cannot_remove_newer_reservation() {
        let state = ApiServerState::new(ScriptedTurnStarter::new(), TEST_KEY, "hermes-test");
        let key = "chat\0scope\0reuse-key";
        let token1 = match state
            .decide_chat_idempotency(key, "fp", false)
            .ok()
            .expect("first reservation")
        {
            ChatIdempotencyDecision::Reserved(token) => token,
            ChatIdempotencyDecision::Replay(_) => panic!("first decide must reserve"),
        };
        // First execution cleans up and its key is reused by a
        // newer reservation before the stale guard drops.
        state.remove_pending_chat_idempotency(key, &token1);
        let token2 = match state
            .decide_chat_idempotency(key, "fp", false)
            .ok()
            .expect("second reservation")
        {
            ChatIdempotencyDecision::Reserved(token) => token,
            ChatIdempotencyDecision::Replay(_) => panic!("second decide must reserve"),
        };
        assert_ne!(token1, token2, "each reservation mints a fresh token");
        drop(PendingChatGuard(
            state.clone(),
            key.to_owned(),
            token1.clone(),
        ));
        {
            let cache = state
                .chat_idempotency
                .lock()
                .expect("chat idempotency lock");
            let entry = cache.get(key).expect("newer reservation retained");
            assert!(entry.pending, "stale guard drop must not remove it");
            assert_eq!(entry.owner_token.as_deref(), Some(token2.as_str()));
        }
        // A stale finisher cannot settle the newer reservation,
        // and its token-checked removal is a no-op.
        assert!(
            !state.settle_chat_idempotency(
                key,
                &token1,
                ChatIdempotencyEntry::completed(
                    "fp".to_owned(),
                    None,
                    Some(scripted_outcome("stale")),
                ),
            ),
            "stale token must not settle"
        );
        state.remove_pending_chat_idempotency(key, &token1);
        assert!(
            state
                .chat_idempotency
                .lock()
                .expect("chat idempotency lock")
                .get(key)
                .is_some_and(|entry| entry.pending),
            "newer reservation still pending"
        );
        // The owning execution settles normally; a later
        // token-checked removal leaves the settled entry alone.
        assert!(
            state.settle_chat_idempotency(
                key,
                &token2,
                ChatIdempotencyEntry::completed(
                    "fp".to_owned(),
                    None,
                    Some(scripted_outcome("fresh")),
                ),
            )
        );
        state.remove_pending_chat_idempotency(key, &token2);
        let cache = state
            .chat_idempotency
            .lock()
            .expect("chat idempotency lock");
        assert!(
            cache.get(key).is_some_and(|entry| !entry.pending),
            "settled entry retained"
        );
    }

    #[test]
    fn pending_chat_reservation_cap_refuses_excess_with_named_429() {
        let state = ApiServerState::new(ScriptedTurnStarter::new(), TEST_KEY, "hermes-test");
        for i in 0..MAX_CHAT_PENDING_IDEMPOTENCY_ENTRIES {
            let key = format!("chat\0scope\0cap-{i}");
            match state
                .decide_chat_idempotency(&key, "fp", false)
                .ok()
                .expect("reservation within cap")
            {
                ChatIdempotencyDecision::Reserved(_) => {}
                ChatIdempotencyDecision::Replay(_) => panic!("fresh key must reserve"),
            }
        }
        let overflow = state
            .decide_chat_idempotency("chat\0scope\0cap-overflow", "fp", false)
            .err()
            .expect("overflow must refuse");
        assert_eq!(overflow.status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            overflow.body["error"]["code"],
            "too_many_pending_idempotency"
        );
        let cache = state
            .chat_idempotency
            .lock()
            .expect("chat idempotency lock");
        assert!(
            !cache.contains_key("chat\0scope\0cap-overflow"),
            "refused admission leaves no reservation"
        );
    }

    #[test]
    fn run_idempotency_eviction_skips_live_run_entry() {
        let state = ApiServerState::new(ScriptedTurnStarter::new(), TEST_KEY, "hermes-test");
        state.insert_run(Arc::new(RunRecord::new(
            "run_live_keep".to_owned(),
            "sess".to_owned(),
            None,
            "hermes-test".to_owned(),
        )));
        state.insert_run_idempotency(
            "run\0scope\0live-key".to_owned(),
            "fp".to_owned(),
            "run_live_keep".to_owned(),
        );
        for i in 0..MAX_RUN_IDEMPOTENCY_ENTRIES {
            state.insert_run_idempotency(
                format!("run\0scope\0filler-{i}"),
                "fp".to_owned(),
                format!("run_missing_{i}"),
            );
        }
        let idem = state.idempotency.lock().expect("idempotency lock");
        assert_eq!(idem.len(), MAX_RUN_IDEMPOTENCY_ENTRIES);
        assert!(
            idem.contains_key("run\0scope\0live-key"),
            "live run's idempotency entry is never evicted"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn pending_chat_reservation_survives_cache_eviction() {
        let gated = GatedTurnStarter::new();
        let seen = gated.seen.clone();
        let entered = gated.entered.clone();
        let release = gated.release.clone();
        let starter: Arc<dyn RunStarter> = gated;
        let state = ApiServerState::new(starter, TEST_KEY, "hermes-test");
        let shared = state.clone();
        let scoped = format!("chat\0{}\0chat-key-evict-pending", shared.principal_scope());
        let (base, server) = bind_state(state).await;
        let client = reqwest::Client::new();
        let url = format!("{base}/v1/chat/completions");
        let body = serde_json::json!({
            "messages": [{ "role": "user", "content": "gated hello" }]
        });

        let first_client = client.clone();
        let first_url = url.clone();
        let first_body = body.clone();
        let first = tokio::spawn(async move {
            first_client
                .post(&first_url)
                .header("authorization", bearer())
                .header("idempotency-key", "chat-key-evict-pending")
                .json(&first_body)
                .send()
                .await
                .expect("first chat")
        });
        tokio::time::timeout(Duration::from_secs(10), entered.notified())
            .await
            .expect("starter entered within deadline");

        // Flood the cache well past its cap with settled
        // entries: the pending reservation (oldest in the
        // order) must be skipped, never evicted.
        for i in 0..(MAX_CHAT_IDEMPOTENCY_ENTRIES + 16) {
            shared.insert_chat_idempotency(
                format!("chat\0filler-{i}"),
                ChatIdempotencyEntry::completed(
                    "fp-filler".to_owned(),
                    None,
                    Some(scripted_outcome("filler")),
                ),
            );
        }
        {
            let cache = shared
                .chat_idempotency
                .lock()
                .expect("chat idempotency lock");
            let entry = cache
                .get(&scoped)
                .expect("pending reservation survived eviction flood");
            assert!(entry.pending);
        }

        let duplicate = client
            .post(&url)
            .header("authorization", bearer())
            .header("idempotency-key", "chat-key-evict-pending")
            .json(&body)
            .send()
            .await
            .expect("duplicate chat");
        assert_eq!(duplicate.status(), reqwest::StatusCode::CONFLICT);
        let duplicate_body: Value = duplicate.json().await.expect("duplicate json");
        assert_eq!(duplicate_body["error"]["code"], "idempotency_in_flight");
        assert_eq!(
            seen.lock().expect("seen lock").len(),
            1,
            "retry after eviction flood must not re-execute"
        );

        release.notify_one();
        let first_resp = tokio::time::timeout(Duration::from_secs(10), first)
            .await
            .expect("first chat settled")
            .expect("first chat task");
        assert_eq!(first_resp.status(), reqwest::StatusCode::OK);

        let replay = client
            .post(&url)
            .header("authorization", bearer())
            .header("idempotency-key", "chat-key-evict-pending")
            .json(&body)
            .send()
            .await
            .expect("settled replay");
        assert_eq!(replay.status(), reqwest::StatusCode::OK);
        assert_eq!(replay.headers()["idempotency-replayed"], "true");
        assert_eq!(seen.lock().expect("seen lock").len(), 1);
        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn stream_disconnect_detaches_writer_worker_still_settles() {
        let gated = GatedTurnStarter::new();
        let seen = gated.seen.clone();
        let entered = gated.entered.clone();
        let release = gated.release.clone();
        let starter: Arc<dyn RunStarter> = gated;
        let state = ApiServerState::new(starter, TEST_KEY, "hermes-test");
        let shared = state.clone();
        let scoped = format!("chat\0{}\0chat-key-disconnect", shared.principal_scope());
        let (base, server) = bind_state(state).await;
        let client = reqwest::Client::new();
        let url = format!("{base}/v1/chat/completions");
        let body = serde_json::json!({
            "stream": true,
            "messages": [{ "role": "user", "content": "gated hello" }]
        });

        let resp = client
            .post(&url)
            .header("authorization", bearer())
            .header("idempotency-key", "chat-key-disconnect")
            .json(&body)
            .send()
            .await
            .expect("stream chat");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        tokio::time::timeout(Duration::from_secs(10), entered.notified())
            .await
            .expect("starter entered within deadline");
        // Read the role chunk, then drop the stream: the
        // client disconnect detaches only the SSE writer.
        let first_body = read_stream_until(resp.bytes_stream(), "assistant").await;
        assert!(first_body.contains("assistant"), "{first_body}");

        {
            let cache = shared
                .chat_idempotency
                .lock()
                .expect("chat idempotency lock");
            let entry = cache
                .get(&scoped)
                .expect("reservation retained after disconnect");
            assert!(entry.pending, "disconnect must not release it");
        }
        let duplicate = client
            .post(&url)
            .header("authorization", bearer())
            .header("idempotency-key", "chat-key-disconnect")
            .json(&body)
            .send()
            .await
            .expect("duplicate chat");
        assert_eq!(duplicate.status(), reqwest::StatusCode::CONFLICT);
        let duplicate_body: Value = duplicate.json().await.expect("duplicate json");
        assert_eq!(duplicate_body["error"]["code"], "idempotency_in_flight");
        assert_eq!(
            seen.lock().expect("seen lock").len(),
            1,
            "retry after disconnect must not re-execute"
        );

        release.notify_one();
        // The detached worker settles the reservation itself.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            let settled = {
                let cache = shared
                    .chat_idempotency
                    .lock()
                    .expect("chat idempotency lock");
                cache.get(&scoped).is_some_and(|entry| !entry.pending)
            };
            if settled {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "worker never settled the reservation after disconnect"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }

        let replay = client
            .post(&url)
            .header("authorization", bearer())
            .header("idempotency-key", "chat-key-disconnect")
            .json(&body)
            .send()
            .await
            .expect("settled replay");
        assert_eq!(replay.status(), reqwest::StatusCode::OK);
        let replay_body = read_stream_until(replay.bytes_stream(), "[DONE]").await;
        assert!(
            replay_body.contains("gated hello"),
            "settled outcome replays: {replay_body}"
        );
        assert_eq!(
            seen.lock().expect("seen lock").len(),
            1,
            "starter ran exactly once across disconnect and replay"
        );
        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn sse_stale_cursor_gets_backlog_gap_on_connect() {
        let state = keyed_state(ScriptedTurnStarter::new());
        let record = Arc::new(RunRecord::new(
            "run_gap_cursor".to_owned(),
            "sess".to_owned(),
            None,
            "hermes-test".to_owned(),
        ));
        state.insert_run(record.clone());
        for i in 0..(MAX_RUN_EVENT_BACKLOG + 5) {
            record.publish("message.delta", json!({ "delta": i.to_string() }));
        }
        let (base, server) = bind_state(state).await;
        let client = reqwest::Client::new();
        let resp = client
            .get(format!("{base}/v1/runs/run_gap_cursor/events?last_seq=2"))
            .header("authorization", bearer())
            .send()
            .await
            .expect("events stream");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        // Backlog now holds seqs 6..=1005; cursor 2 predates it,
        // so seqs 3..=5 are missing and must be named by a gap.
        let body = read_stream_until(resp.bytes_stream(), "backlog_evicted").await;
        assert!(body.contains("run.gap"), "gap event kind: {body}");
        assert!(
            body.contains("\"missing_from\":3"),
            "gap range start: {body}"
        );
        assert!(body.contains("\"missing_to\":5"), "gap range end: {body}");
        server.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn sse_overflow_detach_emits_gap_before_close() {
        let state = keyed_state(ScriptedTurnStarter::new());
        let record = Arc::new(RunRecord::new(
            "run_gap_overflow".to_owned(),
            "sess".to_owned(),
            None,
            "hermes-test".to_owned(),
        ));
        state.insert_run(record.clone());
        let mut headers = HeaderMap::new();
        headers.insert(
            axum::http::HeaderName::from_static("authorization"),
            HeaderValue::from_str(&bearer()).expect("bearer header"),
        );
        let sse = get_run_events(
            State(state),
            headers,
            Path("run_gap_overflow".to_owned()),
            Query(LastSeqQuery { last_seq: None }),
        )
        .await
        .ok()
        .expect("events handler");
        // Overflow the subscriber queue before the stream is ever
        // polled: the subscriber detaches at the bound.
        for i in 0..(RUN_SUBSCRIBER_QUEUE_LIMIT + 44) {
            record.publish("message.delta", json!({ "delta": i.to_string() }));
        }
        assert!(
            record.inner.lock().expect("run lock").senders.is_empty(),
            "slow subscriber detached"
        );
        let response = sse.into_response();
        let bytes = tokio::time::timeout(
            Duration::from_secs(10),
            axum::body::to_bytes(response.into_body(), usize::MAX),
        )
        .await
        .expect("stream finished within deadline")
        .expect("stream body");
        let body = String::from_utf8_lossy(&bytes);
        assert!(body.contains("run.gap"), "gap event emitted: {body}");
        assert!(
            body.contains("subscriber_overflow"),
            "overflow gap reason: {body}"
        );
        assert!(
            body.trim_end().ends_with("[DONE]") || !body.contains("run.completed"),
            "stream closed after the gap without a terminal event: {body}"
        );
    }

    #[test]
    fn unpolled_stream_worker_releases_its_reservation_when_dropped() {
        let state = keyed_state(ScriptedTurnStarter::new());
        let key = "chat\0scope\0unpolled";
        let Ok(ChatIdempotencyDecision::Reserved(owner_token)) =
            state.decide_chat_idempotency(key, "fp", true)
        else {
            panic!("first request should reserve");
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        {
            let _entered = runtime.enter();
            spawn_turn(
                state.starter.clone(),
                TurnRequest {
                    system_prompt: None,
                    history: vec![],
                    user_message: "unpolled".into(),
                    image_urls: vec![],
                    session_id: "session".into(),
                    history_from_session: false,
                    session_key: None,
                    model: None,
                    principal_scope: state.principal_scope(),
                },
                CancelFlag::new(),
                Some(ChatSettlement {
                    state: state.clone(),
                    scoped_key: key.into(),
                    owner_token,
                    fingerprint: "fp".into(),
                    session_headers: chat_session_headers("session", None),
                }),
            );
        }
        // A current-thread runtime dropped before block_on has never
        // polled the worker, but cancellation still releases the key.
        drop(runtime);
        assert!(matches!(
            state.decide_chat_idempotency(key, "fp", true),
            Ok(ChatIdempotencyDecision::Reserved(_))
        ));
    }

    #[tokio::test]
    async fn settled_stream_replay_echoes_the_original_session_headers() {
        let starter = ScriptedTurnStarter::with_session_id("a-different-outcome-session");
        let state = keyed_state(starter.clone());
        let mut headers = HeaderMap::new();
        insert_header(&mut headers, "authorization", &bearer());
        insert_header(&mut headers, "idempotency-key", "stream-session");
        let body = Bytes::from_static(
            br#"{"stream":true,"messages":[{"role":"user","content":"noevents"}]}"#,
        );
        let original = chat_completions_inner(state.clone(), headers.clone(), body.clone())
            .await
            .map_err(|err| err.status)
            .expect("original stream");
        let original_session = original.headers()["x-hermes-session-id"].clone();
        let original_body = axum::body::to_bytes(original.into_body(), usize::MAX)
            .await
            .expect("settled stream body");
        assert!(String::from_utf8_lossy(&original_body).contains("[DONE]"));

        let replay = chat_completions_inner(state, headers, body)
            .await
            .map_err(|err| err.status)
            .expect("replayed stream");
        assert_eq!(replay.headers()["x-hermes-session-id"], original_session);
        assert!(!replay.headers().contains_key("x-hermes-session-key"));
        let seen = starter.seen.lock().expect("seen lock");
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].session_id, original_session.to_str().unwrap());
    }

    #[test]
    fn late_chat_completion_remains_replayable_under_eviction() {
        let state = keyed_state(ScriptedTurnStarter::new());
        let key = "chat\0scope\0slow";
        let Ok(ChatIdempotencyDecision::Reserved(token)) =
            state.decide_chat_idempotency(key, "slow-fp", true)
        else {
            panic!("first request should reserve");
        };
        for i in 0..MAX_CHAT_IDEMPOTENCY_ENTRIES {
            state.insert_chat_idempotency(
                format!("chat\0scope\0fill-{i}"),
                ChatIdempotencyEntry::completed("fp".into(), None, None),
            );
        }
        assert!(state.settle_chat_idempotency(
            key,
            &token,
            ChatIdempotencyEntry::completed(
                "slow-fp".into(),
                None,
                Some(scripted_outcome("slow result")),
            ),
        ));
        state.insert_chat_idempotency(
            "chat\0scope\0next".into(),
            ChatIdempotencyEntry::completed("fp".into(), None, None),
        );
        let Ok(ChatIdempotencyDecision::Replay(replay)) =
            state.decide_chat_idempotency(key, "slow-fp", true)
        else {
            panic!("the just-completed request should still replay under pressure");
        };
        assert_eq!(replay.outcome.expect("cached outcome").text, "slow result");
    }

    #[test]
    fn rapid_chat_idempotency_reserve_cancel_keeps_order_and_cache_in_sync() {
        let state = keyed_state(ScriptedTurnStarter::new());
        let key = "chat\0scope\0race-key";
        for round in 0..32 {
            let fp = format!("fp-{round}");
            let token = match state.decide_chat_idempotency(key, &fp, false) {
                Ok(ChatIdempotencyDecision::Reserved(t)) => t,
                Ok(ChatIdempotencyDecision::Replay(_)) => panic!("unexpected replay"),
                Err(_) => panic!("unexpected reserve error"),
            };
            state.remove_pending_chat_idempotency(key, &token);
        }
        // Final re-reserve, settle, and confirm eviction clears it cleanly.
        let final_token = match state.decide_chat_idempotency(key, "fp-final", false) {
            Ok(ChatIdempotencyDecision::Reserved(t)) => t,
            Ok(ChatIdempotencyDecision::Replay(_)) => panic!("unexpected replay"),
            Err(_) => panic!("unexpected final reserve error"),
        };
        assert!(state.settle_chat_idempotency(
            key,
            &final_token,
            ChatIdempotencyEntry::completed(
                "fp-final".into(),
                Some((200, Vec::new(), json!({ "ok": true }))),
                None,
            ),
        ));
        for i in 0..=MAX_CHAT_IDEMPOTENCY_ENTRIES {
            state.insert_chat_idempotency(
                format!("chat\0scope\0fill-{i}"),
                ChatIdempotencyEntry::completed(
                    "fp".into(),
                    Some((200, Vec::new(), json!({ "ok": true }))),
                    None,
                ),
            );
        }
        let cache = state.chat_idempotency.lock().expect("cache");
        let order = state.chat_idempotency_order.lock().expect("order");
        assert!(
            !cache.contains_key(key),
            "settled key must remain evictable without leaking out of order"
        );
        assert_eq!(cache.len(), order.len());
    }
}
