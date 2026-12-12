//! Turn execution behind the ACP surface: the injected responder trait,
//! its cancellation token, and the echo responder used by tests and by
//! the explicit `--echo-responder` stdio flag.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use hermes_agent::{Agent, CancellationToken, TurnObserver, TurnResult};
use hermes_contracts::{MessageRecord, SessionId};
use tokio::sync::{Notify, mpsc};

use crate::types::{PromptBlock, StopReason};

/// Shared cancellation signal for one in-flight turn.
///
/// `session/cancel` flips the flag and wakes any waiter; the server also
/// races the responder future against [`CancelToken::cancelled`], so a
/// responder that ignores the token still cannot hang the turn.
#[derive(Debug, Clone)]
pub struct CancelToken {
    flag: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl CancelToken {
    /// A fresh, uncancelled token.
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
            notify: Arc::new(Notify::new()),
        }
    }

    /// Signal cancellation. Idempotent.
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    /// Whether cancellation was requested.
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    /// Resolves once cancellation is requested (immediately if it already
    /// was). Safe against lost wakeups.
    pub async fn cancelled(&self) {
        let notified = self.notify.notified();
        tokio::pin!(notified);
        // Register interest first, then re-check the flag: a cancel()
        // racing the check either sets the flag before we look, or
        // wakes the registered future.
        let _ = notified.as_mut().enable();
        if self.is_cancelled() {
            return;
        }
        notified.await;
    }
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

/// One streamed turn event from a responder to the server. Text
/// becomes an `agent_message_chunk` notification in order; tool
/// events become `tool_call` / `tool_call_update` notifications.
#[derive(Debug, Clone, PartialEq)]
pub enum TurnEvent {
    /// One assistant text fragment.
    Text(String),
    /// A tool call started. `title` is the bare tool name (the
    /// observer seam fires before arguments arrive — see
    /// [`crate::types::ToolCallStart`]).
    ToolCallStart {
        /// Adapter-minted tool-call id (`tc-<12 hex>`).
        tool_call_id: String,
        /// Tool name (also the start event's title in this subset).
        name: String,
    },
    /// Arguments for an open tool call are complete (the observer
    /// seam delivered the full parsed arguments at result time);
    /// the server renders this once as the single `in_progress`
    /// richness update between the bare start and the closing
    /// update — upstream sends the same richness on the start
    /// itself because its callback already holds the arguments.
    ToolCallInProgress {
        /// Id of the matching [`TurnEvent::ToolCallStart`].
        tool_call_id: String,
        /// Tool name.
        name: String,
        /// Parsed arguments object, when they parsed as one.
        arguments: Option<serde_json::Value>,
    },
    /// A tool call finished (or was abandoned at turn end).
    ToolCallUpdate {
        /// Id of the matching [`TurnEvent::ToolCallStart`].
        tool_call_id: String,
        /// Tool name, for kind mapping.
        name: String,
        /// Executor verdict: `true` = failed.
        is_error: bool,
        /// Short result preview from the agent loop's observer
        /// seam (kept for compatibility; rendering uses
        /// `result`).
        preview: String,
        /// Full tool result text (upstream `result`).
        result: String,
        /// Parsed arguments from the full observer callback, when
        /// present; otherwise parsed from `arguments` fragments.
        parsed_arguments: Option<serde_json::Value>,
        /// Raw argument fragments accumulated for this call.
        arguments: String,
    },
}

impl TurnEvent {
    fn text(fragment: impl Into<String>) -> Self {
        TurnEvent::Text(fragment.into())
    }
}

/// Channel the server gives a responder to stream turn events on.
pub type DeltaSender = mpsc::Sender<TurnEvent>;

/// One stored session as the backing store reports it for
/// `session/list` (a factory catalog seam; `None` from
/// [`AcpResponder::list_sessions`] means "no catalog — the server
/// lists the sessions registered on this connection").
#[derive(Debug, Clone, PartialEq)]
pub struct StoredSessionInfo {
    /// Stored session id.
    pub session_id: String,
    /// Session working directory as stored.
    pub cwd: String,
    /// Session title, when the store reports one.
    pub title: Option<String>,
    /// Last activity as an ISO 8601 string, when known. Catalog
    /// entries sort by this string descending (missing sorts last).
    pub updated_at: Option<String>,
}

/// One prompt turn handed to a responder.
#[derive(Debug, Clone)]
pub struct RespondRequest {
    /// ACP session id (also the mapped hermes session id in gateway mode).
    pub session_id: String,
    /// Session working directory captured at
    /// `session/new` / `session/load` / `session/resume` (`"."` when
    /// the client sent none). The production factory binds the
    /// turn's tools to this directory instead of the launcher's.
    pub cwd: String,
    /// Prompt content blocks, in order.
    pub prompt: Vec<PromptBlock>,
    /// Cancellation signal for this turn.
    pub cancel: CancelToken,
    /// Model pinned for this session by `session/set_model` (or a
    /// `model` config option), when the client pinned one. `None`
    /// means "the factory's configured model".
    pub model: Option<String>,
    /// Session config options set via `session/set_config_option`
    /// (free-form id -> string value), snapshotted for this turn.
    pub config_options: BTreeMap<String, String>,
}

impl RespondRequest {
    /// Concatenated text of all text blocks.
    pub fn prompt_text(&self) -> String {
        let mut out = String::new();
        for block in &self.prompt {
            if block.kind == "text" {
                out.push_str(&block.text);
            }
        }
        out
    }
}

/// Failure reported by a responder (maps to JSON-RPC `-32603`).
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("responder error: {0}")]
pub struct ResponderError(pub String);

/// Runs prompt turns and streams text deltas.
///
/// Implementations must stop promptly when `request.cancel` fires: the
/// server races the returned future against cancellation and drops the
/// delta receiver, so a well-behaved responder observes either the token
/// or a failed send and returns [`StopReason::Cancelled`].
#[async_trait]
pub trait AcpResponder: Send + Sync {
    /// Stream one turn's deltas into `deltas`; resolve with the stop
    /// reason when the turn ends.
    async fn respond(
        &self,
        request: RespondRequest,
        deltas: DeltaSender,
    ) -> Result<StopReason, ResponderError>;

    /// Whether this responder can load a stored session's history
    /// (`session/load` + `session/resume`); advertised in
    /// `initialize` only when true. Default: no.
    fn supports_load(&self) -> bool {
        false
    }

    /// Stored history for `session_id`, in transcript order:
    /// `Ok(Some(records))` when a non-empty history exists,
    /// `Ok(None)` when the session is unknown or has no stored
    /// messages, and `Err(detail)` when the store itself failed.
    /// The server maps those honestly: unknown is "session not
    /// found" for `session/load` (fresh session for resume,
    /// upstream semantics), while a store failure is an internal
    /// error and never a synthesized empty session.
    async fn load_history(&self, _session_id: &str) -> Result<Option<Vec<MessageRecord>>, String> {
        Ok(None)
    }

    /// Whether `session/fork` is implemented (advertised in
    /// `initialize` only when true; the gateway-projection port is
    /// an independent real seam the server also checks). Default: no.
    fn supports_fork(&self) -> bool {
        false
    }

    /// Fork `session_id` into `new_id` in the backing store (history
    /// copied, parent linkage recorded by the store seam) and return
    /// the number of messages copied. Default: honestly unsupported.
    /// The `Err` detail reaches the client nowhere — the server maps
    /// an unsupported fork to its not-advertised refusal before
    /// calling this when [`Self::supports_fork`] is false.
    async fn fork_session(&self, _session_id: &str, _new_id: &str) -> Result<usize, String> {
        Err("session/fork is not supported by this responder".to_string())
    }

    /// Stored-session catalog for `session/list`, optionally filtered
    /// by working directory: `Ok(Some(entries))` when a catalog seam
    /// exists, `Ok(None)` when it does not (the server then lists
    /// sessions registered on this connection, which is always
    /// real), `Err(detail)` when the store itself failed.
    async fn list_sessions(
        &self,
        _cwd: Option<&str>,
    ) -> Result<Option<Vec<StoredSessionInfo>>, String> {
        Ok(None)
    }

    /// Whether `session/set_model` may pin a model for later prompts
    /// of a session (the factory must actually build that model —
    /// see [`AgentFactory::build_agent_with_model`]). Default: no,
    /// so an accepted-but-ignored model switch can never happen.
    fn supports_model_switch(&self) -> bool {
        false
    }

    /// Validate a requested model id before it is stored
    /// (`Err(detail)` maps to an invalid-params refusal and leaves
    /// the session on its previous model). Default: accept any
    /// non-empty id (transport construction is then the backstop).
    async fn validate_model(&self, _model_id: &str) -> Result<(), String> {
        Ok(())
    }

    /// Model in force by default, for the `models` field of session
    /// responses. `None` omits the field entirely.
    fn current_model(&self) -> Option<String> {
        None
    }
}

/// Echo responder: streams `echo: <prompt>` back word by word.
///
/// Exists for tests and for smoke-testing the stdio surface with the
/// explicit `--echo-responder` flag. It is *not* a model-backed agent.
#[derive(Debug, Clone)]
pub struct EchoResponder {
    /// Pause between word deltas (tests use this to cancel mid-stream).
    pub chunk_delay: Duration,
}

impl EchoResponder {
    /// Echo with no artificial delay.
    pub fn new() -> Self {
        Self {
            chunk_delay: Duration::ZERO,
        }
    }

    /// Echo with a per-word delay.
    pub fn with_delay(chunk_delay: Duration) -> Self {
        Self { chunk_delay }
    }
}

impl Default for EchoResponder {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl AcpResponder for EchoResponder {
    async fn respond(
        &self,
        request: RespondRequest,
        deltas: DeltaSender,
    ) -> Result<StopReason, ResponderError> {
        let text = request.prompt_text();
        let mut first = true;
        for word in text.split_whitespace() {
            if request.cancel.is_cancelled() {
                return Ok(StopReason::Cancelled);
            }
            let piece = if first {
                first = false;
                format!("echo: {word}")
            } else {
                format!(" {word}")
            };
            if deltas.send(TurnEvent::text(piece)).await.is_err() {
                return Ok(StopReason::Cancelled);
            }
            if !self.chunk_delay.is_zero() {
                tokio::time::sleep(self.chunk_delay).await;
            }
        }
        if request.cancel.is_cancelled() {
            return Ok(StopReason::Cancelled);
        }
        Ok(StopReason::EndTurn)
    }
}

/// Builds one real [`Agent`] per ACP turn (the CLI wires this to
/// its chat transport / tool registry / own-profile store; tests
/// wire scripted transports). The responder owns no transport,
/// store, or registry itself — every turn goes through
/// `hermes_agent::Agent::run_conversation`, which persists the user
/// message before the first model call and runs the full
/// budget/classifier/tool loop.
#[async_trait]
pub trait AgentFactory: Send + Sync {
    /// Agent for one turn in `session_id`, already carrying
    /// `cancel` (fired by the ACP cancel watcher) and `observer`
    /// (streaming text deltas back). `cwd` is the session working
    /// directory from `session/new` / `session/load` /
    /// `session/resume`; the factory must bind the turn's tools to
    /// it (never silently fall back to the launcher's directory).
    /// Errors are surfaced to the client as a `refusal` turn
    /// carrying a short error detail — never a fake reply.
    async fn build_agent(
        &self,
        session_id: &str,
        cwd: &str,
        cancel: CancellationToken,
        observer: Arc<dyn TurnObserver>,
    ) -> Result<Agent, String>;

    /// Agent for one turn honoring a session-pinned `model` and
    /// `config_options` (from `session/set_model` /
    /// `session/set_config_option`). The default delegates to
    /// [`Self::build_agent`] and therefore applies neither — which
    /// is why [`Self::supports_model_override`] defaults to `false`
    /// and the server refuses model switches until a factory
    /// overrides this method *and* opts in. A factory that opts in
    /// must build its transport and agent config for `model`
    /// (`Some`) instead of its configured default, and should apply
    /// known config keys it understands (e.g. `reasoning_effort`,
    /// `service_tier`) to the agent config.
    async fn build_agent_with_model(
        &self,
        session_id: &str,
        cwd: &str,
        cancel: CancellationToken,
        observer: Arc<dyn TurnObserver>,
        _model: Option<&str>,
        _config_options: &BTreeMap<String, String>,
    ) -> Result<Agent, String> {
        self.build_agent(session_id, cwd, cancel, observer).await
    }

    /// Whether this factory actually builds a session-pinned model
    /// (see [`Self::build_agent_with_model`]). Default: `false`.
    fn supports_model_override(&self) -> bool {
        false
    }

    /// Validate a model id requested via `session/set_model`
    /// before it is stored. Default: accept (the transport build
    /// at prompt time then remains the backstop).
    async fn validate_model(&self, _model_id: &str) -> Result<(), String> {
        Ok(())
    }

    /// Model in force by default, for `models` response fields.
    /// Default: `None` (field omitted).
    fn current_model(&self) -> Option<String> {
        None
    }

    /// Stored transcript for `session_id` (for
    /// `session/load` / `session/resume` replay).
    async fn load_messages(&self, session_id: &str) -> Result<Vec<MessageRecord>, String>;

    /// Whether `session/fork` can copy a stored session into
    /// `new_id` with parent linkage. Default: `false`.
    fn supports_fork(&self) -> bool {
        false
    }

    /// Copy `parent_id`'s stored history into `new_id` (parent
    /// linkage recorded), returning the copied message count.
    /// `Err` on an unknown parent or store failure. Default:
    /// honestly unsupported.
    async fn fork_session(&self, _parent_id: &str, _new_id: &str) -> Result<usize, String> {
        Err("session/fork is not implemented by this agent factory".to_string())
    }

    /// Whether a stored-session catalog exists for `session/list`
    /// beyond the sessions registered on this connection.
    /// Default: `false`.
    fn supports_list(&self) -> bool {
        false
    }

    /// Stored-session catalog, optionally filtered by working
    /// directory. `Ok(None)` = no catalog seam (server falls back
    /// to registered sessions). Default: `Ok(None)`.
    async fn list_sessions(
        &self,
        _cwd: Option<&str>,
    ) -> Result<Option<Vec<StoredSessionInfo>>, String> {
        Ok(None)
    }
}

/// One open tool call in [`ChannelObserver`]: the id minted at
/// start, the raw argument fragments accumulated since, and the
/// parsed arguments once the full result callback supplies them.
struct PendingToolCall {
    tool_call_id: String,
    arguments: String,
    parsed_arguments: Option<serde_json::Value>,
}

/// [`TurnObserver`] forwarding text and tool events into an
/// unbounded channel the responder drains onto the bounded ACP
/// event channel, preserving wire order across text and tools.
///
/// Tool pairing mirrors upstream `acp_adapter/events.py`: each
/// start mints an id (`tc-<12 hex>`, upstream `make_tool_call_id`)
/// and queues FIFO per tool name; argument fragments accumulate
/// onto the oldest open call of that name; a result closes the
/// oldest open call with the executor's verdict, preceded by one
/// in-progress event carrying the parsed arguments (complete by
/// result time). Rendering (titles, locations, formatted
/// content) happens server-side in `crate::tool_render`.
///
/// Ordering/backpressure: this observer forwards into an
/// *unbounded* channel because [`TurnObserver`] is a synchronous
/// callback (`try_send`-style observers elsewhere drop on full;
/// blocking here would stall the agent loop mid-turn). The
/// forwarder task then hands events to the server's bounded
/// `mpsc(32)` channel, so wire order stays single-forwarder
/// ordered and the writer lock serialises emission. Bounding the
/// observer hop itself needs a synchronous-observer redesign —
/// deliberately out of scope.
struct ChannelObserver {
    tx: mpsc::UnboundedSender<TurnEvent>,
    forwarded_bytes: Arc<AtomicUsize>,
    pending: Mutex<HashMap<String, VecDeque<PendingToolCall>>>,
}

impl ChannelObserver {
    fn new(tx: mpsc::UnboundedSender<TurnEvent>, forwarded_bytes: Arc<AtomicUsize>) -> Self {
        Self {
            tx,
            forwarded_bytes,
            pending: Mutex::new(HashMap::new()),
        }
    }

    /// Adapter-minted tool-call id, upstream shape:
    /// `tc-` + the first 12 hex chars of a fresh UUID.
    fn mint_tool_call_id() -> String {
        let hex: String = uuid::Uuid::new_v4()
            .as_simple()
            .encode_lower(&mut uuid::Uuid::encode_buffer())
            .chars()
            .filter(|c| c.is_ascii_hexdigit())
            .take(12)
            .collect();
        format!("tc-{hex}")
    }
}

impl TurnObserver for ChannelObserver {
    fn on_text_delta(&self, fragment: &str) {
        if fragment.is_empty() {
            return;
        }
        self.forwarded_bytes
            .fetch_add(fragment.len(), Ordering::SeqCst);
        let _ = self.tx.send(TurnEvent::text(fragment.to_owned()));
    }

    fn on_tool_call_start(&self, name: &str) {
        let tool_call_id = Self::mint_tool_call_id();
        self.pending
            .lock()
            .expect("pending tool calls lock")
            .entry(name.to_owned())
            .or_default()
            .push_back(PendingToolCall {
                tool_call_id: tool_call_id.clone(),
                arguments: String::new(),
                parsed_arguments: None,
            });
        let _ = self.tx.send(TurnEvent::ToolCallStart {
            tool_call_id,
            name: name.to_owned(),
        });
    }

    fn on_tool_call_args(&self, name: &str, fragment: &str) {
        if fragment.is_empty() {
            return;
        }
        let mut pending = self.pending.lock().expect("pending tool calls lock");
        if let Some(queue) = pending.get_mut(name)
            && let Some(call) = queue.front_mut()
        {
            call.arguments.push_str(fragment);
        }
    }

    fn on_tool_result(&self, name: &str, is_error: bool, preview: &str) {
        self.close_tool_call(name, is_error, preview, preview, None);
    }

    fn on_tool_result_full(
        &self,
        name: &str,
        is_error: bool,
        preview: &str,
        full_result: &str,
        arguments: &serde_json::Value,
    ) {
        self.close_tool_call(
            name,
            is_error,
            preview,
            full_result,
            Some(arguments.clone()),
        );
    }
}

impl ChannelObserver {
    /// Close the oldest open call for `name`: emit the single
    /// in-progress richness event (arguments complete by now),
    /// then the closing update with the full result text.
    fn close_tool_call(
        &self,
        name: &str,
        is_error: bool,
        preview: &str,
        result: &str,
        parsed_arguments: Option<serde_json::Value>,
    ) {
        let call = {
            let mut pending = self.pending.lock().expect("pending tool calls lock");
            let popped = pending
                .get_mut(name)
                .and_then(VecDeque::pop_front)
                .map(|call| (call.tool_call_id, call.arguments, call.parsed_arguments));
            match popped {
                Some(triple) => triple,
                None => {
                    // No start was observed for this result (the
                    // loop always emits start first in-tree; stay
                    // lossless if that ever changes): mint an id
                    // and emit the start before its closing update.
                    let tool_call_id = Self::mint_tool_call_id();
                    let _ = self.tx.send(TurnEvent::ToolCallStart {
                        tool_call_id: tool_call_id.clone(),
                        name: name.to_owned(),
                    });
                    (tool_call_id, String::new(), None)
                }
            }
        };
        let (tool_call_id, arguments, pending_parsed) = call;
        // Prefer the seam's parsed arguments; fall back to parsing
        // the accumulated fragments (preview-only path).
        let parsed = parsed_arguments
            .or(pending_parsed)
            .or_else(|| serde_json::from_str::<serde_json::Value>(&arguments).ok());
        let _ = self.tx.send(TurnEvent::ToolCallInProgress {
            tool_call_id: tool_call_id.clone(),
            name: name.to_owned(),
            arguments: parsed.clone(),
        });
        let _ = self.tx.send(TurnEvent::ToolCallUpdate {
            tool_call_id,
            name: name.to_owned(),
            is_error,
            preview: preview.to_owned(),
            result: result.to_owned(),
            parsed_arguments: parsed,
            arguments,
        });
    }
}

/// Short failure detail for a refusal payload: the first line of
/// `raw`, capped at 200 chars. Callers prefix the failure kind
/// (`auth_failed: HTTP 401 …`); implementations must not embed
/// secret values in the strings they pass here — the cap bounds
/// length, it is not a redactor.
pub(crate) fn short_error_detail(raw: &str) -> String {
    const MAX_CHARS: usize = 200;
    let first = raw.lines().next().unwrap_or("").trim();
    if first.chars().count() <= MAX_CHARS {
        first.to_string()
    } else {
        let mut out: String = first.chars().take(MAX_CHARS - 3).collect();
        out.push_str("...");
        out
    }
}

/// `kind: detail` refusal text, capped via [`short_error_detail`].
fn refusal_detail(kind: &str, raw: &str) -> String {
    let detail = short_error_detail(raw);
    if detail.is_empty() {
        short_error_detail(kind)
    } else {
        short_error_detail(&format!("{kind}: {detail}"))
    }
}

/// Map a finished agent turn onto an ACP stop reason.
fn stop_reason_for(result: &TurnResult) -> StopReason {
    if result.interrupted {
        return StopReason::Cancelled;
    }
    if result.completed {
        return StopReason::EndTurn;
    }
    match result.turn_exit_reason.as_str() {
        hermes_agent::REASON_CONTENT_POLICY => StopReason::Refusal,
        hermes_agent::REASON_BUDGET_EXHAUSTED => StopReason::MaxTurnRequests,
        hermes_agent::REASON_TRUNCATED => StopReason::MaxTokens,
        // ACP has no error stop reason; every other failure (auth,
        // billing, retries exhausted, persistence, …) ends the
        // turn as a refusal. The responder returns the failure
        // kind + short detail as a `ResponderError` so the server
        // attaches it to the refusal payload even when text
        // already streamed this turn.
        _ => StopReason::Refusal,
    }
}

/// Real model-backed responder: one `hermes_agent::Agent` turn per
/// ACP prompt, built by the injected [`AgentFactory`]. Text
/// fragments stream to the client through a [`TurnObserver`]; the
/// ACP cancel token is bridged onto the agent's
/// [`CancellationToken`] so `session/cancel` interrupts the turn
/// at its next boundary (the server also races the future).
pub struct AgentResponder {
    factory: Arc<dyn AgentFactory>,
}

impl AgentResponder {
    /// Responder over a per-turn agent factory.
    pub fn new(factory: Arc<dyn AgentFactory>) -> Self {
        Self { factory }
    }
}

#[async_trait]
impl AcpResponder for AgentResponder {
    fn supports_load(&self) -> bool {
        true
    }

    fn supports_fork(&self) -> bool {
        self.factory.supports_fork()
    }

    async fn fork_session(&self, session_id: &str, new_id: &str) -> Result<usize, String> {
        self.factory.fork_session(session_id, new_id).await
    }

    async fn list_sessions(
        &self,
        cwd: Option<&str>,
    ) -> Result<Option<Vec<StoredSessionInfo>>, String> {
        self.factory.list_sessions(cwd).await
    }

    fn supports_model_switch(&self) -> bool {
        self.factory.supports_model_override()
    }

    async fn validate_model(&self, model_id: &str) -> Result<(), String> {
        self.factory.validate_model(model_id).await
    }

    fn current_model(&self) -> Option<String> {
        self.factory.current_model()
    }

    async fn load_history(&self, session_id: &str) -> Result<Option<Vec<MessageRecord>>, String> {
        match self.factory.load_messages(session_id).await {
            Ok(records) if !records.is_empty() => Ok(Some(records)),
            Ok(_) => Ok(None),
            Err(e) => Err(e),
        }
    }

    async fn respond(
        &self,
        request: RespondRequest,
        deltas: DeltaSender,
    ) -> Result<StopReason, ResponderError> {
        let prompt_text = request.prompt_text();
        // Unbounded observer hop: TurnObserver is synchronous, so
        // the observer cannot await the server's bounded channel
        // without stalling the agent loop. The forwarder below
        // drains into the bounded mpsc(32) in order. Bounding this
        // hop needs a synchronous-observer redesign (out of scope).
        let (obs_tx, mut obs_rx) = mpsc::unbounded_channel::<TurnEvent>();
        let forwarded = Arc::new(AtomicUsize::new(0));
        let observer: Arc<dyn TurnObserver> =
            Arc::new(ChannelObserver::new(obs_tx, Arc::clone(&forwarded)));
        let cancel = CancellationToken::new();
        let agent = match self
            .factory
            .build_agent_with_model(
                &request.session_id,
                &request.cwd,
                cancel.clone(),
                observer,
                request.model.as_deref(),
                &request.config_options,
            )
            .await
        {
            Ok(agent) => agent,
            Err(error) => {
                // Surface the honest failure (missing key, paused,
                // …) as the turn's text and as the refusal detail;
                // never a fabricated reply.
                let detail = refusal_detail("agent_build_failed", &error);
                if deltas
                    .send(TurnEvent::text(short_error_detail(&error)))
                    .await
                    .is_err()
                {
                    return Ok(StopReason::Cancelled);
                }
                return Err(ResponderError(detail));
            }
        };

        // ACP cancel -> agent-interrupt bridge.
        let acp_cancel = request.cancel.clone();
        let watcher = tokio::spawn(async move {
            acp_cancel.cancelled().await;
            cancel.cancel();
        });

        // Observer events -> bounded ACP event channel, in order.
        let forward_deltas = deltas.clone();
        let forwarder = tokio::spawn(async move {
            while let Some(event) = obs_rx.recv().await {
                if forward_deltas.send(event).await.is_err() {
                    break;
                }
            }
        });

        let session_id = SessionId::new(request.session_id.clone());
        let outcome = agent.run_conversation(&session_id, &prompt_text).await;
        watcher.abort();
        // Drop the agent (and its observer) so the fragment channel
        // closes; give the forwarder a bounded moment to drain,
        // then abort rather than hang the turn on a wedged drain.
        drop(agent);
        let _ = tokio::time::timeout(Duration::from_secs(2), forwarder).await;

        match outcome {
            Ok(result) => {
                let stop = stop_reason_for(&result);
                if stop == StopReason::Refusal {
                    // Provider/infrastructure/content-policy failure:
                    // carry kind + short detail on the refusal even
                    // when text already streamed (previously the
                    // detail was lost in exactly that case). When
                    // nothing streamed, also surface the short
                    // detail as the turn's text.
                    let raw = result.final_response.as_deref().unwrap_or("");
                    if forwarded.load(Ordering::SeqCst) == 0
                        && !raw.is_empty()
                        && deltas
                            .send(TurnEvent::text(short_error_detail(raw)))
                            .await
                            .is_err()
                    {
                        return Ok(StopReason::Cancelled);
                    }
                    return Err(ResponderError(refusal_detail(
                        &result.turn_exit_reason,
                        raw,
                    )));
                }
                // Burst paths that never reached the observer (none
                // in the agent loop today, but keep the contract):
                // stream the final text once instead of losing it.
                if forwarded.load(Ordering::SeqCst) == 0
                    && stop != StopReason::Cancelled
                    && let Some(text) = result.final_response.as_deref().filter(|t| !t.is_empty())
                    && deltas.send(TurnEvent::text(text.to_owned())).await.is_err()
                {
                    return Ok(StopReason::Cancelled);
                }
                Ok(stop)
            }
            Err(error) => {
                let detail = refusal_detail("transport_failed", &error.to_string());
                if forwarded.load(Ordering::SeqCst) == 0
                    && deltas
                        .send(TurnEvent::text(short_error_detail(&error.to_string())))
                        .await
                        .is_err()
                {
                    return Ok(StopReason::Cancelled);
                }
                Err(ResponderError(detail))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cancel_token_wakes_waiters() {
        let token = CancelToken::new();
        let clone = token.clone();
        let waiter = tokio::spawn(async move {
            clone.cancelled().await;
            clone.is_cancelled()
        });
        token.cancel();
        assert!(waiter.await.unwrap());
    }

    #[tokio::test]
    async fn cancel_token_already_cancelled_resolves_immediately() {
        let token = CancelToken::new();
        token.cancel();
        tokio::time::timeout(Duration::from_millis(50), token.cancelled())
            .await
            .unwrap();
    }

    #[test]
    fn short_error_detail_caps_at_200_chars_first_line() {
        let long = format!("{}\nsecond line must not leak", "x".repeat(300));
        let short = short_error_detail(&long);
        assert_eq!(short.chars().count(), 200);
        assert!(short.ends_with("..."), "{short}");
        assert_eq!(
            short_error_detail("  HTTP 401 unauthorized  \nignored"),
            "HTTP 401 unauthorized"
        );
        assert_eq!(refusal_detail("auth_failed", ""), "auth_failed");
    }

    #[tokio::test]
    async fn echo_streams_words_then_end_turn() {
        let (tx, mut rx) = mpsc::channel(8);
        let req = RespondRequest {
            session_id: "s1".into(),
            cwd: ".".into(),
            prompt: vec![PromptBlock {
                kind: "text".into(),
                text: "hello brave world".into(),
            }],
            cancel: CancelToken::new(),
            model: None,
            config_options: BTreeMap::new(),
        };
        let stop = EchoResponder::new().respond(req, tx).await.unwrap();
        assert_eq!(stop, StopReason::EndTurn);
        let mut got = String::new();
        while let Ok(TurnEvent::Text(piece)) = rx.try_recv() {
            got.push_str(&piece);
        }
        assert!(got.contains("hello"), "echo pieces: {got:?}");
        assert!(got.contains("world"), "echo pieces: {got:?}");
    }

    #[test]
    fn observer_pairs_tool_start_args_and_result_fifo() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TurnEvent>();
        let observer = ChannelObserver::new(tx, Arc::new(AtomicUsize::new(0)));
        // Two same-name calls open before either resolves: fragments
        // land on the oldest, results close FIFO (upstream events.py).
        observer.on_tool_call_start("read_file");
        observer.on_tool_call_start("read_file");
        observer.on_tool_call_args("read_file", "{\"pa");
        observer.on_tool_call_args("read_file", "th\":\"/a\"}");
        observer.on_tool_result("read_file", false, "body-a");
        observer.on_tool_call_args("read_file", "{\"path\":\"/b\"}");
        observer.on_tool_result("read_file", true, "boom");
        let mut events = Vec::new();
        while let Ok(event) = rx.try_recv() {
            events.push(event);
        }
        // start, start, in-progress, update, in-progress, update:
        // each result is preceded by its in-progress richness
        // event carrying the parsed arguments.
        assert_eq!(events.len(), 6, "{events:?}");
        let TurnEvent::ToolCallStart {
            tool_call_id: first_id,
            name: first_name,
        } = &events[0]
        else {
            panic!("expected start, got {:?}", events[0]);
        };
        assert_eq!(first_name, "read_file");
        assert!(
            first_id.starts_with("tc-") && first_id.len() == 15,
            "{first_id}"
        );
        let TurnEvent::ToolCallInProgress {
            tool_call_id,
            arguments,
            ..
        } = &events[2]
        else {
            panic!("expected in-progress, got {:?}", events[2]);
        };
        assert_eq!(tool_call_id, first_id);
        assert_eq!(
            arguments.as_ref().and_then(|v| v.get("path")),
            Some(&serde_json::json!("/a")),
            "fragment-parsed arguments ride the in-progress event"
        );
        let TurnEvent::ToolCallUpdate {
            tool_call_id,
            arguments,
            is_error,
            result,
            ..
        } = &events[3]
        else {
            panic!("expected update, got {:?}", events[3]);
        };
        assert_eq!(tool_call_id, first_id);
        assert_eq!(arguments, "{\"path\":\"/a\"}");
        assert!(!is_error);
        assert_eq!(result, "body-a");
        let TurnEvent::ToolCallUpdate {
            tool_call_id: second_id,
            arguments,
            is_error,
            preview,
            result,
            parsed_arguments,
            ..
        } = &events[5]
        else {
            panic!("expected update, got {:?}", events[5]);
        };
        assert_ne!(second_id, first_id);
        assert_eq!(arguments, "{\"path\":\"/b\"}");
        assert!(is_error);
        assert_eq!(preview, "boom");
        assert_eq!(result, "boom");
        assert_eq!(
            parsed_arguments.as_ref().and_then(|v| v.get("path")),
            Some(&serde_json::json!("/b"))
        );
    }
}
