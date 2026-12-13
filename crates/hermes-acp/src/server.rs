//! ACP server: JSON-RPC dispatch over NDJSON lines (the ACP v1
//! stdio standard; see [`crate::framing`]) or, behind the explicit
//! `run_framed` / `run_stdio_framed` entries, `Content-Length` frames.
//!
//! The read loop is sequential, but each `session/prompt` runs in its own
//! task so a subsequent `session/cancel` notification is read and acted
//! on while the turn streams. All writes (responses and `session/update`
//! notifications) serialise through one lock so messages never interleave.
//!
//! Session control: at most one prompt is active per session. A
//! concurrent `session/prompt` (and `session/load` / `session/resume`
//! of a busy session) is refused with a session-busy error instead
//! of replacing the live turn. Each accepted prompt owns a
//! generation-scoped cancellation token and completion signal;
//! cleanup only clears the slot when the generation still matches.
//! `session/cancel` and end-of-input both cancel the token and
//! *join* the responder task before replying or returning.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use hermes_contracts::{AppendMessagesRequest, EnsureSessionRequest, MessageRecord, SessionPort};
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt};
use tokio::sync::{Mutex, Notify, mpsc};

use crate::framing::{
    Frame, FrameReader, NdjsonRead, NdjsonReader, write_frame, write_ndjson_line,
};
use crate::responder::{AcpResponder, CancelToken, RespondRequest, TurnEvent, short_error_detail};
use crate::tool_render::{
    ABANDONED_TEXT, build_plan_update_with_args, build_start_render, build_tool_complete,
    coerce_tool_args,
};
use crate::types::{
    AVAILABLE_COMMANDS, AgentCapabilities, AgentInfo, AgentMessageChunk, AuthenticateParams,
    CancelParams, ErrorCode, ForkSessionCapabilities, ForkSessionParams, ForkSessionResult,
    InitializeResult, JsonRpcError, LIST_SESSIONS_PAGE_SIZE, ListSessionCapabilities,
    ListSessionsParams, ListSessionsResult, LoadSessionParams, NewSessionParams, NewSessionResult,
    PROTOCOL_VERSION, PromptCapabilities, PromptParams, PromptResult, ResumeSessionCapabilities,
    ResumeSessionResult, SESSION_MODES, SessionCapabilities, SessionInfoEntry, SessionModelOption,
    SessionModelState, SessionUpdateParams, SetConfigOptionParams, SetModelParams, StopReason,
    TERMINAL_SETUP_AUTH_METHOD_ID, TextContent, ToolCallContent, ToolCallStart, ToolCallUpdate,
    UserMessageChunk, auth_methods_for, help_text, mode_for_edit_policy, tool_kind_for,
};

/// How sessions and turns are backed.
pub enum ServerMode {
    /// Responder runs directly in-process; no persistence.
    InProcess {
        /// Injected turn executor.
        responder: Arc<dyn AcpResponder>,
    },
    /// Gateway-projection: ACP sessions map onto hermes session ids and
    /// turns persist through [`SessionPort`] only (this crate never opens
    /// a database file). The responder stands in for the gateway stream.
    GatewayProjection {
        /// Persistence port owned by the store crate / daemon.
        port: Arc<dyn SessionPort>,
        /// Turn executor (in production a gateway-pumped stream).
        responder: Arc<dyn AcpResponder>,
    },
}

impl ServerMode {
    /// The responder both modes run turns through.
    pub fn responder(&self) -> &Arc<dyn AcpResponder> {
        match self {
            ServerMode::InProcess { responder } => responder,
            ServerMode::GatewayProjection { responder, .. } => responder,
        }
    }

    /// Session persistence port, if gateway-projection.
    pub fn port(&self) -> Option<&Arc<dyn SessionPort>> {
        match self {
            ServerMode::InProcess { .. } => None,
            ServerMode::GatewayProjection { port, .. } => Some(port),
        }
    }
}

/// Completion signal for one prompt task: set only after the
/// responder task has been joined and the turn fully settled, so
/// `session/cancel` and EOF can wait for real termination instead
/// of fire-and-forget.
#[derive(Debug)]
struct TurnDone {
    signalled: AtomicBool,
    notify: Notify,
}

impl TurnDone {
    fn new() -> Self {
        Self {
            signalled: AtomicBool::new(false),
            notify: Notify::new(),
        }
    }

    fn signal(&self) {
        self.signalled.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    async fn wait(&self) {
        let notified = self.notify.notified();
        tokio::pin!(notified);
        let _ = notified.as_mut().enable();
        if self.signalled.load(Ordering::SeqCst) {
            return;
        }
        notified.await;
    }
}

/// The one in-flight prompt of a session, identified by generation
/// so a finishing older turn can never clear a newer turn's slot.
#[derive(Debug, Clone)]
struct ActiveTurn {
    /// Monotonic per-session prompt number (starts at 1).
    generation: u64,
    /// Cancellation signal for this exact turn.
    cancel: CancelToken,
    /// Set when the prompt task (and its joined responder) settled.
    done: Arc<TurnDone>,
}

#[derive(Debug)]
struct SessionState {
    /// Working directory captured at `session/new` / load / resume;
    /// handed to the responder (and thus the agent factory) on
    /// every prompt of this session.
    cwd: String,
    /// The in-flight turn, if any. Invariant: at most one.
    active: Option<ActiveTurn>,
    /// Last generation issued (next accepted prompt gets +1).
    generation: u64,
    /// Model pinned by `session/set_model` (or a `model` config
    /// option); `None` = the factory's configured model.
    model: Option<String>,
    /// Config options set via `session/set_config_option`,
    /// snapshotted onto every prompt's request.
    config_options: BTreeMap<String, String>,
    /// ACP session mode id derived from the
    /// `edit_approval_policy` config option, when one was set.
    /// Stored state only in this crate: enforcing the policy
    /// belongs to the factory's approval gate (integration seam).
    mode: Option<String>,
    /// Whether the session has any conversation history (an
    /// accepted prompt, or a fork that copied messages); mirrors
    /// upstream `list_sessions`'s history filter.
    has_history: bool,
    /// Last activity as an ISO 8601 string (`updatedAt` in
    /// `session/list`).
    updated_at: String,
}

impl SessionState {
    fn new(cwd: String) -> Self {
        Self {
            cwd,
            active: None,
            generation: 0,
            model: None,
            config_options: BTreeMap::new(),
            mode: None,
            has_history: false,
            updated_at: iso8601_now(),
        }
    }
}

/// ACP server value: mode plus the live session table.
pub struct AcpServer {
    mode: ServerMode,
    sessions: Arc<Mutex<HashMap<String, SessionState>>>,
    /// Configured provider id advertised in `initialize` (set only
    /// when usable credentials resolve — see [`auth_methods_for`]).
    auth_provider: Option<String>,
    /// Whether `initialize` completed on the current connection.
    /// Reset at the start of every serve loop; session methods are
    /// refused (`ServerNotInitialized`) until it is set.
    initialized: Arc<AtomicBool>,
}

impl AcpServer {
    /// Build a server in the given mode.
    pub fn new(mode: ServerMode) -> Self {
        Self {
            mode,
            sessions: Arc::new(Mutex::new(HashMap::new())),
            auth_provider: None,
            initialized: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Builder: advertise `provider` runtime credentials as an
    /// auth method (the caller resolves it only when credentials
    /// actually exist; `None`/unset advertises terminal setup
    /// only, and `authenticate` for it then fails honestly).
    pub fn with_auth_provider(mut self, provider: impl Into<String>) -> Self {
        self.auth_provider = Some(provider.into());
        self
    }

    /// In-process server around a responder (explicit opt-in; the Python
    /// default is gateway-projection).
    pub fn in_process(responder: Arc<dyn AcpResponder>) -> Self {
        Self::new(ServerMode::InProcess { responder })
    }

    /// Gateway-projection server: persistence via `port`, turns via
    /// `responder`.
    pub fn gateway_projection(
        port: Arc<dyn SessionPort>,
        responder: Arc<dyn AcpResponder>,
    ) -> Self {
        Self::new(ServerMode::GatewayProjection { port, responder })
    }

    /// Serve one NDJSON stream (the ACP v1 stdio standard: one
    /// JSON-RPC object per line) until EOF. Returns the first I/O
    /// error verbatim instead of swallowing it into success; clean
    /// EOF is `Ok`. Any in-flight turns are cancelled and joined
    /// before returning, whatever the exit reason.
    pub async fn run<R, W>(&self, reader: R, writer: W) -> std::io::Result<()>
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        self.serve(reader, writer, true).await
    }

    /// Serve one `Content-Length`-framed stream. Explicit
    /// non-default entry point retained for framed peers; standard
    /// ACP v1 clients speak NDJSON via [`AcpServer::run`].
    pub async fn run_framed<R, W>(&self, reader: R, writer: W) -> std::io::Result<()>
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        self.serve(reader, writer, false).await
    }

    /// Serve the process stdio streams as NDJSON until EOF. The
    /// standard ACP entry point: transport failures (read error,
    /// oversized line, unrecoverable framing) are returned as
    /// `Err`, never reported as success.
    pub async fn run_stdio(&self) -> std::io::Result<()> {
        let stdin = tokio::io::stdin();
        let stdout = tokio::io::stdout();
        self.serve(stdin, stdout, true).await
    }

    /// Serve process stdio with `Content-Length` framing.
    /// Non-default; prefer [`AcpServer::run_stdio`] (NDJSON).
    pub async fn run_stdio_framed(&self) -> std::io::Result<()> {
        let stdin = tokio::io::stdin();
        let stdout = tokio::io::stdout();
        self.serve(stdin, stdout, false).await
    }

    async fn serve<R, W>(&self, reader: R, writer: W, ndjson: bool) -> std::io::Result<()>
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        self.initialized.store(false, Ordering::SeqCst);
        let out = Outbound {
            writer: Arc::new(Mutex::new(writer)),
            ndjson,
        };
        let mut result: std::io::Result<()> = Ok(());

        if ndjson {
            let mut lines = NdjsonReader::new(reader);
            loop {
                match lines.read_line().await {
                    Ok(NdjsonRead::Eof) => break,
                    Ok(NdjsonRead::Oversized) => {
                        // Unrecoverable: report once, then close. The
                        // remaining bytes are never retried as a line.
                        let err = JsonRpcError::with_message(
                            ErrorCode::ParseError,
                            "oversized NDJSON line; stream closed",
                        );
                        let _ = out.write_value(&error_envelope(Value::Null, &err)).await;
                        result = Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "oversized NDJSON line; stream closed",
                        ));
                        break;
                    }
                    Ok(NdjsonRead::Line(bytes)) => {
                        if bytes.iter().all(|b| b.is_ascii_whitespace()) {
                            // Blank separator line: not a message.
                            continue;
                        }
                        if let Err(e) = self.handle_body(&out, &bytes).await {
                            result = Err(e);
                            break;
                        }
                    }
                    Err(e) => {
                        result = Err(e);
                        break;
                    }
                }
            }
        } else {
            let mut frames = FrameReader::new(reader);
            loop {
                match frames.read_frame().await {
                    Ok(Frame::Eof) => break,
                    Ok(Frame::Malformed(reason)) => {
                        let err = JsonRpcError::with_message(ErrorCode::ParseError, reason);
                        if let Err(e) = out.write_value(&error_envelope(Value::Null, &err)).await {
                            result = Err(e);
                            break;
                        }
                    }
                    Ok(Frame::Unrecoverable(reason)) => {
                        // Body boundary unknown: one parse error, then
                        // close instead of desyncing on body bytes.
                        let err = JsonRpcError::with_message(
                            ErrorCode::ParseError,
                            format!("unrecoverable framing: {reason}"),
                        );
                        let _ = out.write_value(&error_envelope(Value::Null, &err)).await;
                        result = Err(std::io::Error::new(std::io::ErrorKind::InvalidData, reason));
                        break;
                    }
                    Ok(Frame::Body(body)) => {
                        if let Err(e) = self.handle_body(&out, &body).await {
                            result = Err(e);
                            break;
                        }
                    }
                    Err(e) => {
                        result = Err(e);
                        break;
                    }
                }
            }
        }

        // EOF / transport failure: cancel every in-flight turn and
        // join its prompt task (which joins the responder) instead
        // of abandoning tasks that may write into a closed stream.
        self.cancel_all_turns().await;
        result
    }

    /// Cancel every active turn and wait until each prompt task —
    /// and therefore its joined responder — has fully settled.
    async fn cancel_all_turns(&self) {
        let actives: Vec<ActiveTurn> = {
            let sessions = self.sessions.lock().await;
            sessions.values().filter_map(|s| s.active.clone()).collect()
        };
        for active in &actives {
            active.cancel.cancel();
        }
        for active in actives {
            active.done.wait().await;
        }
    }

    /// Parse one message body and dispatch; `Err` only when the
    /// transport write fails (the serve loop then ends). A body
    /// that is not JSON-RPC recoverable here (valid JSON but no
    /// `method`) is answered with the envelope `id` when one could
    /// be recovered, null-id otherwise.
    async fn handle_body<W>(&self, writer: &Outbound<W>, body: &[u8]) -> Result<(), std::io::Error>
    where
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let value: Value = match serde_json::from_slice(body) {
            Ok(v) => v,
            Err(e) => {
                let err =
                    JsonRpcError::with_message(ErrorCode::ParseError, format!("invalid JSON: {e}"));
                return writer.write_value(&error_envelope(Value::Null, &err)).await;
            }
        };

        let envelope = match value.as_object() {
            Some(obj) => obj.clone(),
            None => {
                let err = JsonRpcError::new(ErrorCode::InvalidRequest);
                return writer.write_value(&error_envelope(Value::Null, &err)).await;
            }
        };

        let id = envelope.get("id").cloned();
        let method = envelope
            .get("method")
            .and_then(Value::as_str)
            .map(str::to_string);
        let params = envelope.get("params").cloned().unwrap_or(Value::Null);

        match (method, id) {
            // A response to a request we never sent (this subset sends no
            // client requests): ignore, per JSON-RPC.
            (None, Some(_)) => Ok(()),
            (None, None) => {
                let err = JsonRpcError::new(ErrorCode::InvalidRequest);
                writer.write_value(&error_envelope(Value::Null, &err)).await
            }
            (Some(method), id) => {
                let is_request = id.is_some();
                let id = id.unwrap_or(Value::Null);
                self.dispatch(writer, &method, params, id, is_request).await
            }
        }
    }

    async fn dispatch<W>(
        &self,
        writer: &Outbound<W>,
        method: &str,
        params: Value,
        id: Value,
        is_request: bool,
    ) -> Result<(), std::io::Error>
    where
        W: AsyncWrite + Unpin + Send + 'static,
    {
        // Request methods sent as notifications (no id) must never
        // execute: only true notification methods (`session/cancel`)
        // are accepted id-less. Answer once with the null id and
        // do not run anything.
        const REQUEST_METHODS: [&str; 10] = [
            "initialize",
            "session/new",
            "session/load",
            "session/resume",
            "session/fork",
            "session/list",
            "session/set_model",
            "session/set_config_option",
            "session/prompt",
            "authenticate",
        ];
        if !is_request && REQUEST_METHODS.contains(&method) {
            let err = JsonRpcError::with_message(
                ErrorCode::InvalidRequest,
                format!("method '{method}' is a request and requires an id; not executed"),
            );
            return writer.reply_error(&id, &err).await;
        }
        // Session methods require a completed `initialize` first.
        if matches!(
            method,
            "session/new"
                | "session/load"
                | "session/resume"
                | "session/fork"
                | "session/list"
                | "session/set_model"
                | "session/set_config_option"
                | "session/prompt"
        ) && !self.initialized.load(Ordering::SeqCst)
        {
            let err = JsonRpcError::with_message(
                ErrorCode::ServerNotInitialized,
                format!("server not initialized: send 'initialize' before '{method}'"),
            );
            return writer.reply_error(&id, &err).await;
        }
        match method {
            "initialize" => {
                // Tolerant: missing/null params negotiate defaults; a
                // present-but-non-object params is an error.
                if !params.is_null() && !params.is_object() {
                    return writer
                        .reply_error(&id, &JsonRpcError::new(ErrorCode::InvalidParams))
                        .await;
                }
                self.initialized.store(true, Ordering::SeqCst);
                let load_supported = self.mode.responder().supports_load();
                let fork_supported =
                    self.mode.responder().supports_fork() || self.mode.port().is_some();
                let result = InitializeResult {
                    protocol_version: PROTOCOL_VERSION,
                    agent_info: AgentInfo {
                        name: "hermes-agent".to_string(),
                        version: env!("CARGO_PKG_VERSION").to_string(),
                    },
                    agent_capabilities: AgentCapabilities {
                        load_session: load_supported,
                        prompt_capabilities: PromptCapabilities {
                            image: false,
                            audio: false,
                            embedded_context: false,
                        },
                        session_capabilities: SessionCapabilities {
                            fork: fork_supported.then_some(ForkSessionCapabilities {}),
                            list: Some(ListSessionCapabilities {}),
                            resume: load_supported.then_some(ResumeSessionCapabilities {}),
                        },
                    },
                    auth_methods: auth_methods_for(self.auth_provider.as_deref()),
                };
                writer
                    .reply_result(&id, serde_json::to_value(result).unwrap_or(Value::Null))
                    .await
            }
            "session/new" => self.handle_new_session(writer, params, id).await,
            "session/load" => self.handle_load_session(writer, params, id, false).await,
            "session/resume" => self.handle_load_session(writer, params, id, true).await,
            "session/fork" => self.handle_fork_session(writer, params, id).await,
            "session/list" => self.handle_list_sessions(writer, params, id).await,
            "session/set_model" => self.handle_set_model(writer, params, id).await,
            "session/set_config_option" => self.handle_set_config_option(writer, params, id).await,
            "session/prompt" => self.handle_prompt(writer, params, id).await,
            // `session/cancel` is the ACP v1 notification name; the
            // `session/cancelled` spelling is accepted as an alias.
            "session/cancel" | "session/cancelled" => {
                self.handle_cancel(writer, params, id, is_request).await
            }
            "authenticate" => self.handle_authenticate(writer, params, id).await,
            // Direction is agent -> client; an incoming *notification* is
            // ignored, an incoming *request* is a method-not-found (we do
            // not serve client->agent session/update calls).
            "session/update" if !is_request => Ok(()),
            other => {
                if is_request {
                    let err = JsonRpcError::with_message(
                        ErrorCode::MethodNotFound,
                        format!("method not found: {other}"),
                    );
                    writer.reply_error(&id, &err).await
                } else {
                    // JSON-RPC forbids replying to notifications.
                    Ok(())
                }
            }
        }
    }

    async fn handle_new_session<W>(
        &self,
        writer: &Outbound<W>,
        params: Value,
        id: Value,
    ) -> Result<(), std::io::Error>
    where
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let params: NewSessionParams = match parse_params(params) {
            Ok(p) => p,
            Err(err) => return writer.reply_error(&id, &err).await,
        };
        let cwd = params.cwd.unwrap_or_else(|| ".".to_string());
        let session_id = uuid::Uuid::new_v4().to_string();

        if let Some(port) = self.mode.port() {
            let request = EnsureSessionRequest {
                session_id: hermes_contracts::SessionId::new(session_id.clone()),
                source: "acp".to_string(),
                parent_session_id: None,
                model: None,
                user_id: None,
                session_key: Some(session_id.clone()),
            };
            if let Err(e) = port.ensure_session(request).await {
                let err = JsonRpcError::with_message(
                    ErrorCode::InternalError,
                    format!("session store error: {e}"),
                );
                return writer.reply_error(&id, &err).await;
            }
        }

        self.sessions
            .lock()
            .await
            .insert(session_id.clone(), SessionState::new(cwd));

        let result = NewSessionResult {
            session_id: session_id.clone(),
            models: self.models_for(None),
        };
        writer
            .reply_result(&id, serde_json::to_value(result).unwrap_or(Value::Null))
            .await?;
        // Upstream schedules the commands advertisement after the
        // session response fields (`_session_response_fields`); the
        // notification therefore follows the reply, never precedes it.
        self.send_available_commands_update(writer, &session_id)
            .await
    }

    async fn handle_cancel<W>(
        &self,
        writer: &Outbound<W>,
        params: Value,
        id: Value,
        is_request: bool,
    ) -> Result<(), std::io::Error>
    where
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let params: CancelParams = match parse_params_allow_missing(params) {
            Ok(p) => p,
            Err(err) => {
                return if is_request {
                    writer.reply_error(&id, &err).await
                } else {
                    Ok(())
                };
            }
        };
        let active = {
            let sessions = self.sessions.lock().await;
            sessions
                .get(&params.session_id)
                .and_then(|s| s.active.clone())
        };
        // Python in-process cancels are silent no-ops for idle/unknown
        // sessions; the same tolerance here (gateway-mode Python raises
        // not_found — a documented deviation of this subset).
        if let Some(active) = active {
            // Fire the token, then join: reply only once the prompt
            // task (and its responder) has actually settled, so a
            // `cancelled` reply never races a still-running turn.
            active.cancel.cancel();
            active.done.wait().await;
            self.clear_active_if_generation(&params.session_id, active.generation)
                .await;
        }
        if is_request {
            writer.reply_result(&id, Value::Null).await
        } else {
            Ok(())
        }
    }

    /// `authenticate`: only the method ids advertised in
    /// `initialize` succeed (upstream `authenticate` semantics).
    /// The provider method succeeds when the caller resolved a
    /// configured provider (credentials exist); the terminal
    /// setup method succeeds only then too. Anything else is an
    /// honest `AuthRequired` error naming the unknown id.
    async fn handle_authenticate<W>(
        &self,
        writer: &Outbound<W>,
        params: Value,
        id: Value,
    ) -> Result<(), std::io::Error>
    where
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let params: AuthenticateParams = match parse_params(params) {
            Ok(p) => p,
            Err(err) => return writer.reply_error(&id, &err).await,
        };
        let method = params.method_id.trim().to_lowercase();
        let provider = self
            .auth_provider
            .as_deref()
            .map(str::trim)
            .filter(|p| !p.is_empty());
        let known = match provider {
            Some(provider) => {
                method == provider.to_lowercase() || method == TERMINAL_SETUP_AUTH_METHOD_ID
            }
            None => false,
        };
        if known {
            return writer.reply_result(&id, json!({})).await;
        }
        let err = if method == TERMINAL_SETUP_AUTH_METHOD_ID {
            JsonRpcError::with_message(
                ErrorCode::AuthRequired,
                "authentication required: no provider credentials are configured yet; \
                 run `hermes-agent model` (or `hermes-agent acp --setup`) in a terminal, \
                 then authenticate again",
            )
        } else {
            JsonRpcError::with_message(
                ErrorCode::AuthRequired,
                format!("authentication required: unknown auth method '{method}'"),
            )
        };
        writer.reply_error(&id, &err).await
    }

    /// `session/load` (`resume=false`) replays stored text history
    /// as `session/update` notifications BEFORE responding (ACP
    /// clients measure notifications synchronously against the
    /// load response — upstream `_session_response_fields`), then
    /// registers the session so later prompts continue it.
    /// `session/resume` (`resume=true`) registers the session
    /// WITHOUT replaying history, per ACP v1. Load of an unknown
    /// session is an invalid-params error; resume of an unknown
    /// session mints a fresh one (upstream `resume_session`). A
    /// store *failure* (as opposed to unknown/empty) is an
    /// internal error for both — never a synthesized empty
    /// session. When the responder cannot load history at all,
    /// both fail honestly (never advertised then). Either verb is
    /// refused while the target session has a prompt in flight,
    /// so registering can never replace a live turn mid-prompt.
    async fn handle_load_session<W>(
        &self,
        writer: &Outbound<W>,
        params: Value,
        id: Value,
        resume: bool,
    ) -> Result<(), std::io::Error>
    where
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let params: LoadSessionParams = match parse_params(params) {
            Ok(p) => p,
            Err(err) => return writer.reply_error(&id, &err).await,
        };
        let verb = if resume {
            "session/resume"
        } else {
            "session/load"
        };
        if !self.mode.responder().supports_load() {
            let err = JsonRpcError::with_message(
                ErrorCode::InvalidParams,
                format!("{verb} is not supported by this agent (loadSession was not advertised)"),
            );
            return writer.reply_error(&id, &err).await;
        }
        let busy = {
            let sessions = self.sessions.lock().await;
            sessions
                .get(&params.session_id)
                .is_some_and(|s| s.active.is_some())
        };
        if busy {
            let err = JsonRpcError::with_message(
                ErrorCode::SessionBusy,
                format!(
                    "{verb} refused: session '{}' has a prompt in flight",
                    params.session_id
                ),
            );
            return writer.reply_error(&id, &err).await;
        }
        let history = match self.mode.responder().load_history(&params.session_id).await {
            Ok(history) => history,
            Err(e) => {
                let err = JsonRpcError::with_message(
                    ErrorCode::InternalError,
                    format!("session store error: {e}"),
                );
                return writer.reply_error(&id, &err).await;
            }
        };
        let found = history.as_ref().is_some_and(|records| !records.is_empty());
        if !found && !resume {
            let err = JsonRpcError::with_message(
                ErrorCode::InvalidParams,
                format!("session not found: {}", params.session_id),
            );
            return writer.reply_error(&id, &err).await;
        }
        let effective_id = if found {
            params.session_id.clone()
        } else {
            uuid::Uuid::new_v4().to_string()
        };
        // Check-and-insert under one lock acquisition: if a prompt
        // became active while history loaded, refuse instead of
        // replacing the live entry. Re-registering an already-known
        // session keeps its pinned model/config/mode (only the cwd
        // follows the latest load/resume, upstream `update_cwd`).
        let requested_cwd = params.cwd.clone();
        let became_busy = {
            let mut sessions = self.sessions.lock().await;
            if sessions
                .get(&params.session_id)
                .is_some_and(|s| s.active.is_some())
            {
                true
            } else if let Some(existing) = sessions.get_mut(&effective_id) {
                if let Some(cwd) = &requested_cwd {
                    existing.cwd = cwd.clone();
                }
                if found {
                    existing.has_history = true;
                }
                existing.updated_at = iso8601_now();
                false
            } else {
                let mut state = SessionState::new(requested_cwd.unwrap_or_else(|| ".".to_string()));
                state.has_history = found;
                sessions.insert(effective_id.clone(), state);
                false
            }
        };
        if became_busy {
            let err = JsonRpcError::with_message(
                ErrorCode::SessionBusy,
                format!(
                    "{verb} refused: session '{}' has a prompt in flight",
                    params.session_id
                ),
            );
            return writer.reply_error(&id, &err).await;
        }
        if !resume && let Some(records) = &history {
            let mut replay_state = ReplayState::default();
            for record in records {
                for envelope in replay_envelopes(&effective_id, record, &mut replay_state) {
                    writer.write_value(&envelope).await?;
                }
            }
            // Stored starts whose result row never landed close
            // as failed/abandoned, exactly like the live-path
            // turn-end flush; closed calls flush nothing.
            for envelope in replay_flush_envelopes(&effective_id, &mut replay_state) {
                writer.write_value(&envelope).await?;
            }
        }
        let session_model = {
            let sessions = self.sessions.lock().await;
            sessions.get(&effective_id).and_then(|s| s.model.clone())
        };
        let models = self.models_for(session_model.as_deref());
        if resume {
            let result = ResumeSessionResult {
                session_id: effective_id.clone(),
                models,
            };
            writer
                .reply_result(&id, serde_json::to_value(result).unwrap_or(Value::Null))
                .await?;
        } else {
            // `session/load` answers `{}` unless a model state is
            // known, in which case it carries `models` like
            // upstream's `LoadSessionResponse` fields.
            let payload = match models {
                Some(models) => {
                    json!({ "models": serde_json::to_value(models).unwrap_or(Value::Null) })
                }
                None => json!({}),
            };
            writer.reply_result(&id, payload).await?;
        }
        // Commands advertisement follows the response (see
        // `handle_new_session`).
        self.send_available_commands_update(writer, &effective_id)
            .await
    }

    /// `session/fork`: duplicate a session under a fresh id. The
    /// copy path is the mode's real store seam — gateway-projection
    /// copies through the [`SessionPort`] (ensure with parent
    /// linkage, then append the parent's records with fresh message
    /// uids); in-process goes through the responder/factory fork
    /// seam. A fork of an unadvertised seam is refused, never
    /// simulated; an unknown parent is invalid-params. Refused
    /// while the parent has a prompt in flight.
    async fn handle_fork_session<W>(
        &self,
        writer: &Outbound<W>,
        params: Value,
        id: Value,
    ) -> Result<(), std::io::Error>
    where
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let params: ForkSessionParams = match parse_params(params) {
            Ok(p) => p,
            Err(err) => return writer.reply_error(&id, &err).await,
        };
        // Snapshot the parent's registered state (if any) and refuse
        // a fork beside a live turn, upstream's idle-only rule.
        let parent_snapshot = {
            let sessions = self.sessions.lock().await;
            sessions.get(&params.session_id).map(|s| {
                (
                    s.active.is_some(),
                    s.cwd.clone(),
                    s.model.clone(),
                    s.config_options.clone(),
                    s.mode.clone(),
                )
            })
        };
        if parent_snapshot.as_ref().is_some_and(|(busy, ..)| *busy) {
            let err = JsonRpcError::with_message(
                ErrorCode::SessionBusy,
                format!(
                    "session/fork refused: session '{}' has a prompt in flight",
                    params.session_id
                ),
            );
            return writer.reply_error(&id, &err).await;
        }
        let new_id = uuid::Uuid::new_v4().to_string();
        let copied: usize;
        if let Some(port) = self.mode.port() {
            let records = match port
                .load_messages(&hermes_contracts::SessionId::new(params.session_id.clone()))
                .await
            {
                Ok(records) => records,
                Err(e) => {
                    let err = JsonRpcError::with_message(
                        ErrorCode::InternalError,
                        format!("session store error: {e}"),
                    );
                    return writer.reply_error(&id, &err).await;
                }
            };
            if parent_snapshot.is_none() && records.is_empty() {
                let err = JsonRpcError::with_message(
                    ErrorCode::InvalidParams,
                    format!("session not found: {}", params.session_id),
                );
                return writer.reply_error(&id, &err).await;
            }
            let ensure = EnsureSessionRequest {
                session_id: hermes_contracts::SessionId::new(new_id.clone()),
                source: "acp".to_string(),
                parent_session_id: Some(hermes_contracts::SessionId::new(
                    params.session_id.clone(),
                )),
                model: parent_snapshot
                    .as_ref()
                    .and_then(|(_, _, m, _, _)| m.clone()),
                user_id: None,
                session_key: Some(new_id.clone()),
            };
            if let Err(e) = port.ensure_session(ensure).await {
                let err = JsonRpcError::with_message(
                    ErrorCode::InternalError,
                    format!("session store error: {e}"),
                );
                return writer.reply_error(&id, &err).await;
            }
            if !records.is_empty() {
                // Fresh message uids: identity belongs to the row in
                // its own session, never copied across the fork.
                let cloned: Vec<MessageRecord> = records
                    .into_iter()
                    .map(|mut r| {
                        r.message_uid = None;
                        r
                    })
                    .collect();
                copied = cloned.len();
                let batch = AppendMessagesRequest {
                    session_id: hermes_contracts::SessionId::new(new_id.clone()),
                    messages: cloned,
                };
                if let Err(e) = port.append_messages(batch).await {
                    let err = JsonRpcError::with_message(
                        ErrorCode::InternalError,
                        format!("session store error: {e}"),
                    );
                    return writer.reply_error(&id, &err).await;
                }
            } else {
                copied = 0;
            }
        } else {
            if !self.mode.responder().supports_fork() {
                let err = JsonRpcError::with_message(
                    ErrorCode::InvalidParams,
                    "session/fork is not supported by this agent (fork was not advertised)",
                );
                return writer.reply_error(&id, &err).await;
            }
            let known = if parent_snapshot.is_some() {
                true
            } else {
                match self.mode.responder().load_history(&params.session_id).await {
                    Ok(history) => history.is_some_and(|r| !r.is_empty()),
                    Err(e) => {
                        let err = JsonRpcError::with_message(
                            ErrorCode::InternalError,
                            format!("session store error: {e}"),
                        );
                        return writer.reply_error(&id, &err).await;
                    }
                }
            };
            if !known {
                let err = JsonRpcError::with_message(
                    ErrorCode::InvalidParams,
                    format!("session not found: {}", params.session_id),
                );
                return writer.reply_error(&id, &err).await;
            }
            match self
                .mode
                .responder()
                .fork_session(&params.session_id, &new_id)
                .await
            {
                Ok(count) => copied = count,
                Err(e) => {
                    let err = JsonRpcError::with_message(
                        ErrorCode::InternalError,
                        format!("session store error: {e}"),
                    );
                    return writer.reply_error(&id, &err).await;
                }
            }
        }
        let cwd = params
            .cwd
            .clone()
            .or_else(|| parent_snapshot.as_ref().map(|(_, c, _, _, _)| c.clone()))
            .unwrap_or_else(|| ".".to_string());
        let mut state = SessionState::new(cwd);
        if let Some((_, _, model, config_options, mode)) = &parent_snapshot {
            state.model = model.clone();
            state.config_options = config_options.clone();
            state.mode = mode.clone();
        }
        state.has_history = copied > 0;
        let models = self.models_for(state.model.as_deref());
        self.sessions.lock().await.insert(new_id.clone(), state);
        let result = ForkSessionResult {
            session_id: new_id.clone(),
            models,
        };
        writer
            .reply_result(&id, serde_json::to_value(result).unwrap_or(Value::Null))
            .await?;
        self.send_available_commands_update(writer, &new_id).await
    }

    /// `session/list`: the responder's stored catalog when it
    /// provides one, unioned with sessions registered on this
    /// connection that have history (upstream's filter); otherwise
    /// just the registered sessions. Sorted newest activity first,
    /// paged by cursor-as-session-id at a fixed page size — an
    /// unknown cursor yields an empty page (upstream semantics).
    /// The catalog seam is the responder's; without it, sessions
    /// persisted by earlier connections are not listed (named
    /// limitation: `SessionPort` has no list verb yet).
    async fn handle_list_sessions<W>(
        &self,
        writer: &Outbound<W>,
        params: Value,
        id: Value,
    ) -> Result<(), std::io::Error>
    where
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let params: ListSessionsParams = match parse_params_allow_missing(params) {
            Ok(p) => p,
            Err(err) => return writer.reply_error(&id, &err).await,
        };
        let catalog = match self
            .mode
            .responder()
            .list_sessions(params.cwd.as_deref())
            .await
        {
            Ok(catalog) => catalog,
            Err(e) => {
                let err = JsonRpcError::with_message(
                    ErrorCode::InternalError,
                    format!("session store error: {e}"),
                );
                return writer.reply_error(&id, &err).await;
            }
        };
        let mut entries: Vec<SessionInfoEntry> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        if let Some(catalog) = catalog {
            for entry in catalog {
                seen.insert(entry.session_id.clone());
                entries.push(SessionInfoEntry {
                    session_id: entry.session_id,
                    cwd: entry.cwd,
                    title: entry.title,
                    updated_at: entry.updated_at,
                });
            }
        }
        {
            let sessions = self.sessions.lock().await;
            for (session_id, state) in sessions.iter() {
                if seen.contains(session_id) || !state.has_history {
                    continue;
                }
                if let Some(want) = &params.cwd
                    && !cwd_matches(&state.cwd, want)
                {
                    continue;
                }
                entries.push(SessionInfoEntry {
                    session_id: session_id.clone(),
                    cwd: state.cwd.clone(),
                    title: None,
                    updated_at: Some(state.updated_at.clone()),
                });
            }
        }
        // Newest activity first (upstream `list_sessions` sort);
        // entries without a timestamp sort last.
        entries.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        if let Some(cursor) = &params.cursor {
            match entries.iter().position(|e| &e.session_id == cursor) {
                Some(idx) => {
                    entries.drain(..=idx);
                }
                None => entries.clear(),
            }
        }
        let has_more = entries.len() > LIST_SESSIONS_PAGE_SIZE;
        let page: Vec<SessionInfoEntry> =
            entries.into_iter().take(LIST_SESSIONS_PAGE_SIZE).collect();
        let next_cursor = if has_more {
            page.last().map(|e| e.session_id.clone())
        } else {
            None
        };
        let result = ListSessionsResult {
            sessions: page,
            next_cursor,
        };
        writer
            .reply_result(&id, serde_json::to_value(result).unwrap_or(Value::Null))
            .await
    }

    /// `session/set_model`: pin a model for later prompts of the
    /// session. Refused while a turn runs (upstream's busy rule),
    /// refused when the responder cannot actually build a pinned
    /// model, and refused for a model the responder rejects — in
    /// every refusal the session keeps its previous model.
    async fn handle_set_model<W>(
        &self,
        writer: &Outbound<W>,
        params: Value,
        id: Value,
    ) -> Result<(), std::io::Error>
    where
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let params: SetModelParams = match parse_params(params) {
            Ok(p) => p,
            Err(err) => return writer.reply_error(&id, &err).await,
        };
        match self
            .apply_session_model(&params.session_id, &params.model_id)
            .await
        {
            Ok(()) => writer.reply_result(&id, json!({})).await,
            Err(err) => writer.reply_error(&id, &err).await,
        }
    }

    /// Validate + store a session model pin. Shared by
    /// `session/set_model` and the `model` config option.
    async fn apply_session_model(
        &self,
        session_id: &str,
        model_id: &str,
    ) -> Result<(), JsonRpcError> {
        if model_id.trim().is_empty() {
            return Err(JsonRpcError::with_message(
                ErrorCode::InvalidParams,
                "modelId must not be empty",
            ));
        }
        {
            let sessions = self.sessions.lock().await;
            match sessions.get(session_id) {
                None => {
                    return Err(JsonRpcError::with_message(
                        ErrorCode::InvalidParams,
                        format!("session not found: {session_id}"),
                    ));
                }
                Some(state) if state.active.is_some() => {
                    return Err(JsonRpcError::with_message(
                        ErrorCode::SessionBusy,
                        "Session is busy; switch models while the session is idle",
                    ));
                }
                Some(_) => {}
            }
        }
        if !self.mode.responder().supports_model_switch() {
            return Err(JsonRpcError::with_message(
                ErrorCode::InvalidParams,
                "session/set_model is not supported by this agent \
                 (model switch was not advertised)",
            ));
        }
        if let Err(e) = self.mode.responder().validate_model(model_id).await {
            return Err(JsonRpcError::with_message(
                ErrorCode::InvalidParams,
                format!("invalid modelId: {}", short_error_detail(&e)),
            ));
        }
        // Re-check under the lock at store time: a prompt claimed
        // during validation must win over the switch (the switch is
        // refused, never applied under a running turn).
        let mut sessions = self.sessions.lock().await;
        match sessions.get_mut(session_id) {
            None => Err(JsonRpcError::with_message(
                ErrorCode::InvalidParams,
                format!("session not found: {session_id}"),
            )),
            Some(state) if state.active.is_some() => Err(JsonRpcError::with_message(
                ErrorCode::SessionBusy,
                "Session is busy; switch models while the session is idle",
            )),
            Some(state) => {
                state.model = Some(model_id.to_string());
                state.updated_at = iso8601_now();
                Ok(())
            }
        }
    }

    /// `session/set_config_option`: store a config value on the
    /// session (snapshotted onto later prompts). Known ids are
    /// validated and applied to session state — `model` delegates
    /// to the model switch, `edit_approval_policy` derives the
    /// session mode, `reasoning_effort`/`service_tier` are checked
    /// against the known vocabularies; any other id is stored
    /// verbatim, upstream in-process semantics. The reply carries
    /// `configOptions: []` exactly as upstream's in-process
    /// `SetSessionConfigOptionResponse` (this crate does not
    /// advertise typed config options on session responses).
    /// Enforcement of stored keys beyond `model` is the factory's
    /// build seam (see `AgentFactory::build_agent_with_model`).
    async fn handle_set_config_option<W>(
        &self,
        writer: &Outbound<W>,
        params: Value,
        id: Value,
    ) -> Result<(), std::io::Error>
    where
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let params: SetConfigOptionParams = match parse_params(params) {
            Ok(p) => p,
            Err(err) => return writer.reply_error(&id, &err).await,
        };
        let value = match &params.value {
            Value::String(s) => s.clone(),
            Value::Bool(b) => b.to_string(),
            Value::Number(n) => n.to_string(),
            Value::Null => String::new(),
            other => {
                let err = JsonRpcError::with_message(
                    ErrorCode::InvalidParams,
                    format!("config value must be a scalar, got {}", json_kind(other)),
                );
                return writer.reply_error(&id, &err).await;
            }
        };
        // Existence first, so an unknown session is refused even
        // for a free-form id (upstream `get_session` gate).
        {
            let sessions = self.sessions.lock().await;
            if !sessions.contains_key(&params.session_id) {
                let err = JsonRpcError::with_message(
                    ErrorCode::InvalidParams,
                    format!("session not found: {}", params.session_id),
                );
                return writer.reply_error(&id, &err).await;
            }
        }
        let config_id = params.config_id.as_str();
        if config_id == "model" {
            return match self.apply_session_model(&params.session_id, &value).await {
                Ok(()) => {
                    writer
                        .reply_result(&id, json!({ "configOptions": [] }))
                        .await
                }
                Err(err) => writer.reply_error(&id, &err).await,
            };
        }
        if config_id == crate::types::EDIT_APPROVAL_POLICY_CONFIG_ID {
            let valid = SESSION_MODES
                .iter()
                .any(|(_, policy, _, _)| *policy == value);
            if !valid {
                let err = JsonRpcError::with_message(
                    ErrorCode::InvalidParams,
                    format!("invalid edit_approval_policy value: {value}"),
                );
                return writer.reply_error(&id, &err).await;
            }
        } else if config_id == "reasoning_effort" {
            let valid = value == "default"
                || hermes_agent::turn_factory::VALID_REASONING_EFFORTS.contains(&value.as_str());
            if !valid {
                let err = JsonRpcError::with_message(
                    ErrorCode::InvalidParams,
                    format!("invalid reasoning_effort value: {value}"),
                );
                return writer.reply_error(&id, &err).await;
            }
        } else if config_id == "service_tier" {
            // Upstream `SERVICE_TIER_LABELS` keys
            // (`acp_adapter/gateway_session_meta.py`).
            let valid = ["normal", "fast", "auto", "cold"].contains(&value.as_str());
            if !valid {
                let err = JsonRpcError::with_message(
                    ErrorCode::InvalidParams,
                    format!("invalid service_tier value: {value}"),
                );
                return writer.reply_error(&id, &err).await;
            }
        }
        {
            let mut sessions = self.sessions.lock().await;
            let state = sessions
                .get_mut(&params.session_id)
                .expect("session existence checked above; sessions are never removed");
            if config_id == crate::types::EDIT_APPROVAL_POLICY_CONFIG_ID {
                state.mode = Some(mode_for_edit_policy(&value).to_string());
            }
            state.config_options.insert(config_id.to_string(), value);
            state.updated_at = iso8601_now();
        }
        writer
            .reply_result(&id, json!({ "configOptions": [] }))
            .await
    }

    async fn handle_prompt<W>(
        &self,
        writer: &Outbound<W>,
        params: Value,
        id: Value,
    ) -> Result<(), std::io::Error>
    where
        W: AsyncWrite + Unpin + Send + 'static,
    {
        // Tolerate `prompt` given as a bare string as well as blocks.
        let params = normalize_prompt_params(params);
        let params: PromptParams = match parse_params(params) {
            Ok(p) => p,
            Err(err) => return writer.reply_error(&id, &err).await,
        };

        {
            let sessions = self.sessions.lock().await;
            if !sessions.contains_key(&params.session_id) {
                let err = JsonRpcError::with_message(
                    ErrorCode::InvalidParams,
                    format!("session not found: {}", params.session_id),
                );
                return writer.reply_error(&id, &err).await;
            }
        }

        let prompt_text: String = params
            .prompt
            .iter()
            .filter(|b| b.kind == "text")
            .map(|b| b.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        if prompt_text.trim().is_empty() {
            // Python in-process: empty prompt is an end_turn no-op.
            let result = PromptResult {
                stop_reason: StopReason::EndTurn,
                error_detail: None,
            };
            return writer
                .reply_result(&id, serde_json::to_value(result).unwrap_or(Value::Null))
                .await;
        }

        // Local slash commands: exactly the advertised set
        // (`AVAILABLE_COMMANDS`) is handled here without a model
        // turn, mirroring upstream's in-process dispatch (first
        // token, case-insensitive; unknown `/commands` fall through
        // to the responder as normal prompt text). These are
        // non-mutating, so they neither claim the turn slot nor are
        // busy-gated; in gateway mode both messages persist like a
        // normal exchange.
        let first_token = prompt_text.split_whitespace().next().unwrap_or("");
        let local_reply = if first_token.eq_ignore_ascii_case("/help") {
            Some(help_text())
        } else if first_token.eq_ignore_ascii_case("/version") {
            Some(format!("hermes-agent {}", env!("CARGO_PKG_VERSION")))
        } else {
            None
        };
        if let Some(reply_text) = local_reply {
            if let Some(port) = self.mode.port() {
                let sid = hermes_contracts::SessionId::new(params.session_id.clone());
                for record in [
                    message_record("user", &prompt_text),
                    message_record("assistant", &reply_text),
                ] {
                    let batch = AppendMessagesRequest {
                        session_id: sid.clone(),
                        messages: vec![record],
                    };
                    if let Err(e) = port.append_messages(batch).await {
                        let err = JsonRpcError::with_message(
                            ErrorCode::InternalError,
                            format!("session store error: {e}"),
                        );
                        return writer.reply_error(&id, &err).await;
                    }
                }
            }
            {
                let mut sessions = self.sessions.lock().await;
                if let Some(state) = sessions.get_mut(&params.session_id) {
                    state.has_history = true;
                    state.updated_at = iso8601_now();
                }
            }
            let params_out = SessionUpdateParams {
                session_id: params.session_id.clone(),
                update: AgentMessageChunk {
                    session_update: "agent_message_chunk",
                    content: TextContent {
                        kind: "text",
                        text: reply_text,
                    },
                    message_id: uuid::Uuid::new_v4().to_string(),
                },
            };
            let envelope = json!({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": serde_json::to_value(params_out).unwrap_or(Value::Null),
            });
            writer.write_value(&envelope).await?;
            let result = PromptResult {
                stop_reason: StopReason::EndTurn,
                error_detail: None,
            };
            return writer
                .reply_result(&id, serde_json::to_value(result).unwrap_or(Value::Null))
                .await;
        }

        // One active prompt per session: claim the slot under the
        // lock with a fresh generation-scoped token + done signal.
        // A concurrent prompt is refused (session busy) and never
        // replaces the live turn's token.
        let claimed = {
            let mut sessions = self.sessions.lock().await;
            let state = sessions
                .get_mut(&params.session_id)
                .expect("session existence checked above; sessions are never removed");
            if state.active.is_some() {
                None
            } else {
                state.generation += 1;
                let generation = state.generation;
                let cancel = CancelToken::new();
                let done = Arc::new(TurnDone::new());
                state.active = Some(ActiveTurn {
                    generation,
                    cancel: cancel.clone(),
                    done: Arc::clone(&done),
                });
                state.has_history = true;
                state.updated_at = iso8601_now();
                Some((
                    cancel,
                    done,
                    generation,
                    state.cwd.clone(),
                    state.model.clone(),
                    state.config_options.clone(),
                ))
            }
        };
        let (cancel, done, generation, cwd, model, config_options) = match claimed {
            Some(claimed) => claimed,
            None => {
                let err = JsonRpcError::with_message(
                    ErrorCode::SessionBusy,
                    format!(
                        "session busy: session '{}' already has a prompt in flight",
                        params.session_id
                    ),
                );
                return writer.reply_error(&id, &err).await;
            }
        };

        // Gateway-projection persist-before-execute: the user message
        // lands before the responder runs.
        if let Some(port) = self.mode.port() {
            let batch = AppendMessagesRequest {
                session_id: hermes_contracts::SessionId::new(params.session_id.clone()),
                messages: vec![message_record("user", &prompt_text)],
            };
            if let Err(e) = port.append_messages(batch).await {
                self.clear_active_if_generation(&params.session_id, generation)
                    .await;
                done.signal();
                let err = JsonRpcError::with_message(
                    ErrorCode::InternalError,
                    format!("session store error: {e}"),
                );
                return writer.reply_error(&id, &err).await;
            }
        }

        let out = writer.clone();
        let sessions = Arc::clone(&self.sessions);
        let port = self.mode.port().cloned();
        let responder = Arc::clone(self.mode.responder());
        let session_id = params.session_id.clone();
        let request = RespondRequest {
            session_id: session_id.clone(),
            cwd,
            prompt: params.prompt.clone(),
            cancel: cancel.clone(),
            model,
            config_options,
        };

        tokio::spawn(async move {
            let (stop_reason, combined, error_detail) =
                run_turn(responder, request, out.clone(), &session_id).await;

            // Persist the assistant reply (combined deltas) in gateway mode.
            if let Some(port) = &port
                && !combined.is_empty()
            {
                let batch = AppendMessagesRequest {
                    session_id: hermes_contracts::SessionId::new(session_id.clone()),
                    messages: vec![message_record("assistant", &combined)],
                };
                let _ = port.append_messages(batch).await;
            }

            // Generation-fenced cleanup: only clear the slot if it
            // still holds this turn, never a newer turn's.
            {
                let mut sessions = sessions.lock().await;
                if let Some(state) = sessions.get_mut(&session_id)
                    && state
                        .active
                        .as_ref()
                        .is_some_and(|a| a.generation == generation)
                {
                    state.active = None;
                }
            }
            // Signal after the responder is joined and persisted:
            // cancel/EOF waiters may reply only from here on.
            done.signal();

            let result = PromptResult {
                stop_reason,
                error_detail,
            };
            let _ = out
                .reply_result(&id, serde_json::to_value(result).unwrap_or(Value::Null))
                .await;
        });

        Ok(())
    }

    /// Clear the active slot only when it still holds `generation`;
    /// a stale finisher never clears a newer turn's token.
    async fn clear_active_if_generation(&self, session_id: &str, generation: u64) {
        let mut sessions = self.sessions.lock().await;
        if let Some(state) = sessions.get_mut(session_id)
            && state
                .active
                .as_ref()
                .is_some_and(|a| a.generation == generation)
        {
            state.active = None;
        }
    }

    /// `models` response field for a session: the session's pinned
    /// model, else the responder's current model, as a one-entry
    /// picker (see [`SessionModelState`]); `None` when neither is
    /// known, so the field is omitted rather than fabricated.
    fn models_for(&self, session_model: Option<&str>) -> Option<SessionModelState> {
        let current = session_model
            .map(str::to_string)
            .or_else(|| self.mode.responder().current_model())?;
        let current = current.trim().to_string();
        if current.is_empty() {
            return None;
        }
        Some(SessionModelState {
            available_models: vec![SessionModelOption {
                model_id: current.clone(),
                name: current.clone(),
            }],
            current_model_id: current,
        })
    }

    /// Emit the `available_commands_update` notification for a
    /// session, after its creating/loading/forking response
    /// (upstream `_schedule_available_commands_update` timing).
    /// The list is exactly `AVAILABLE_COMMANDS` — the commands
    /// this server handles locally — never a larger catalog it
    /// cannot execute.
    async fn send_available_commands_update<W>(
        &self,
        writer: &Outbound<W>,
        session_id: &str,
    ) -> Result<(), std::io::Error>
    where
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let update = json!({
            "sessionUpdate": "available_commands_update",
            "availableCommands": AVAILABLE_COMMANDS
                .iter()
                .map(|(name, description)| json!({ "name": name, "description": description }))
                .collect::<Vec<_>>(),
        });
        let envelope = json!({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": { "sessionId": session_id, "update": update },
        });
        writer.write_value(&envelope).await
    }
}

/// Run one turn: spawn the responder, forward deltas as `session/update`
/// notifications, race cancellation so forwarding stops promptly —
/// then *join* the responder task before returning, on every path.
/// Returns (stop reason, combined text, short failure detail). A
/// responder error maps to `refusal` with its (capped) detail
/// attached, even if text already streamed this turn.
async fn run_turn<W>(
    responder: Arc<dyn AcpResponder>,
    request: RespondRequest,
    out: Outbound<W>,
    session_id: &str,
) -> (StopReason, String, Option<String>)
where
    W: AsyncWrite + Unpin + Send + 'static,
{
    let (delta_tx, mut delta_rx) = mpsc::channel::<TurnEvent>(32);
    let cancel = request.cancel.clone();

    let responder_task = tokio::spawn(async move { responder.respond(request, delta_tx).await });

    let message_id = uuid::Uuid::new_v4().to_string();
    let mut combined = String::new();
    let mut cancelled = false;
    // Tool calls started but not yet closed, in start order. Any
    // still open when the turn ends are flushed as `failed` below
    // (upstream `flush_open_tool_calls`): a blocked/denied tool
    // projects no completion, and an open bubble must not spin
    // forever on the client.
    let mut open_tool_calls: Vec<(String, String)> = Vec::new();

    loop {
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                cancelled = true;
                break;
            }
            piece = delta_rx.recv() => {
                match piece {
                    Some(TurnEvent::Text(text)) => {
                        combined.push_str(&text);
                        let params = SessionUpdateParams {
                            session_id: session_id.to_string(),
                            update: AgentMessageChunk {
                                session_update: "agent_message_chunk",
                                content: TextContent {
                                    kind: "text",
                                    text,
                                },
                                message_id: message_id.clone(),
                            },
                        };
                        let envelope = json!({
                            "jsonrpc": "2.0",
                            "method": "session/update",
                            "params": serde_json::to_value(params).unwrap_or(Value::Null),
                        });
                        if out.write_value(&envelope).await.is_err() {
                            cancelled = true;
                            break;
                        }
                    }
                    Some(TurnEvent::ToolCallStart { tool_call_id, name }) => {
                        open_tool_calls.push((tool_call_id.clone(), name.clone()));
                        // Bare start: the observer seam fires this
                        // before argument fragments arrive, so the
                        // rich fields ride the in-progress update
                        // below (upstream sends them here because
                        // its callback already holds the arguments).
                        let update = ToolCallStart {
                            session_update: "tool_call",
                            title: name.clone(),
                            kind: tool_kind_for(&name),
                            status: "pending",
                            tool_call_id,
                            content: None,
                            locations: None,
                            raw_input: None,
                        };
                        let envelope = json!({
                            "jsonrpc": "2.0",
                            "method": "session/update",
                            "params": {
                                "sessionId": session_id,
                                "update": serde_json::to_value(update).unwrap_or(Value::Null),
                            },
                        });
                        if out.write_value(&envelope).await.is_err() {
                            cancelled = true;
                            break;
                        }
                    }
                    Some(TurnEvent::ToolCallInProgress {
                        tool_call_id,
                        name,
                        arguments,
                    }) => {
                        // The single richness update: arguments are
                        // complete by now (streaming accumulation or
                        // the burst path), so title/content/
                        // locations/raw_input render exactly as
                        // upstream's start does.
                        let render =
                            build_start_render(&name, arguments.as_ref().unwrap_or(&Value::Null));
                        let update = ToolCallUpdate {
                            session_update: "tool_call_update",
                            tool_call_id,
                            status: "in_progress",
                            title: Some(render.title),
                            kind: Some(tool_kind_for(&name)),
                            content: render.content,
                            locations: Some(render.locations),
                            raw_input: render.raw_input,
                            raw_output: None,
                        };
                        let envelope = json!({
                            "jsonrpc": "2.0",
                            "method": "session/update",
                            "params": {
                                "sessionId": session_id,
                                "update": serde_json::to_value(update).unwrap_or(Value::Null),
                            },
                        });
                        if out.write_value(&envelope).await.is_err() {
                            cancelled = true;
                            break;
                        }
                    }
                    Some(TurnEvent::ToolCallUpdate {
                        tool_call_id,
                        name,
                        is_error,
                        result,
                        parsed_arguments,
                        arguments,
                        ..
                    }) => {
                        open_tool_calls.retain(|(id, _)| id != &tool_call_id);
                        let args_value = parsed_arguments
                            .or_else(|| serde_json::from_str::<Value>(&arguments).ok())
                            .unwrap_or(Value::Null);
                        let render = build_tool_complete(
                            &name,
                            Some(&result),
                            Some(&args_value),
                            is_error,
                        );
                        let update = ToolCallUpdate {
                            session_update: "tool_call_update",
                            tool_call_id,
                            status: if render.failed { "failed" } else { "completed" },
                            title: None,
                            kind: Some(tool_kind_for(&name)),
                            content: render.content,
                            locations: None,
                            raw_input: None,
                            raw_output: render.raw_output,
                        };
                        let envelope = json!({
                            "jsonrpc": "2.0",
                            "method": "session/update",
                            "params": {
                                "sessionId": session_id,
                                "update": serde_json::to_value(update).unwrap_or(Value::Null),
                            },
                        });
                        if out.write_value(&envelope).await.is_err() {
                            cancelled = true;
                            break;
                        }
                        // Todo completion also re-emits the native
                        // plan (upstream step callback order:
                        // close first, then plan).
                        if name == "todo"
                            && let Some(plan) = build_plan_update_with_args(Some(&result), &args_value)
                        {
                            let envelope = json!({
                                "jsonrpc": "2.0",
                                "method": "session/update",
                                "params": {
                                    "sessionId": session_id,
                                    "update": serde_json::to_value(plan).unwrap_or(Value::Null),
                                },
                            });
                            if out.write_value(&envelope).await.is_err() {
                                cancelled = true;
                                break;
                            }
                        }
                    }
                    None => break,
                }
            }
        }
    }

    if cancelled {
        // Drop the receiver so a responder blocked on send wakes
        // with an error, then join: the turn is only `cancelled`
        // once the responder has actually stopped.
        drop(delta_rx);
        let _ = responder_task.await;
        flush_open_tool_calls(&out, session_id, &open_tool_calls).await;
        return (StopReason::Cancelled, combined, None);
    }

    let settled = match responder_task.await {
        Ok(Ok(reason)) => (reason, combined, None),
        Ok(Err(e)) => (
            StopReason::Refusal,
            combined,
            Some(short_error_detail(&e.0)),
        ),
        Err(join_err) => (
            StopReason::Refusal,
            combined,
            Some(short_error_detail(&format!(
                "responder task failed: {join_err}"
            ))),
        ),
    };
    flush_open_tool_calls(&out, session_id, &open_tool_calls).await;
    settled
}

/// Close every tool call still open at turn end as `failed` with
/// upstream's abandoned text (`build_tool_abandoned` in
/// `acp_adapter/tools.py`). Write failures are ignored: the turn
/// is already settling and the prompt reply (or its absence on a
/// dead transport) is the honest signal there.
async fn flush_open_tool_calls<W>(
    out: &Outbound<W>,
    session_id: &str,
    open_tool_calls: &[(String, String)],
) where
    W: AsyncWrite + Unpin + Send + 'static,
{
    for (tool_call_id, name) in open_tool_calls {
        let update = ToolCallUpdate {
            session_update: "tool_call_update",
            tool_call_id: tool_call_id.clone(),
            status: "failed",
            title: None,
            kind: Some(tool_kind_for(name)),
            content: Some(vec![ToolCallContent::text(ABANDONED_TEXT)]),
            locations: None,
            raw_input: None,
            raw_output: None,
        };
        let envelope = json!({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": session_id,
                "update": serde_json::to_value(update).unwrap_or(Value::Null),
            },
        });
        let _ = out.write_value(&envelope).await;
    }
}

/// Current time as an ISO 8601 UTC string (`updatedAt` values).
fn iso8601_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    iso8601_from_epoch(secs)
}

/// Format epoch seconds as `YYYY-MM-DDTHH:MM:SSZ` (Howard Hinnant's
/// civil-from-days algorithm; no chrono dependency in this crate).
fn iso8601_from_epoch(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let tod = secs % 86_400;
    let (hh, mm, ss) = (tod / 3600, (tod % 3600) / 60, tod % 60);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100 + yoe / 400);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    if month <= 2 {
        year += 1;
    }
    format!("{year:04}-{month:02}-{day:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

/// Working-directory equality for `session/list` filtering:
/// trailing slashes are insignificant. Symlink aliasing (upstream
/// `_normalize_cwd_for_compare`) needs filesystem resolution this
/// crate deliberately does not do on the registered-sessions path;
/// a responder catalog may still match aliases on its own.
fn cwd_matches(have: &str, want: &str) -> bool {
    fn trim_slash(s: &str) -> &str {
        s.trim_end_matches('/')
    }
    trim_slash(have) == trim_slash(want)
}

/// JSON kind name for refusal messages (`"object"`, `"array"`, …).
fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// One `session/update` envelope wrapping an update value.
fn update_envelope(session_id: &str, update: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": { "sessionId": session_id, "update": update },
    })
}

/// Cross-record replay state: assistant `tool_calls` remembered
/// by id until their `tool` result rows close them (upstream
/// `_history_replay_updates`' `active_tool_calls`). Kept in start
/// order so the end-of-replay flush of calls with no stored result
/// closes bubbles in the order they opened.
#[derive(Default)]
struct ReplayState {
    active: Vec<(String, String, Value)>,
}

impl ReplayState {
    /// Remember an opened call (re-remembering an id replaces its
    /// name/arguments in place, keeping its start position).
    fn remember(&mut self, tool_call_id: String, tool_name: String, args: Value) {
        if let Some(slot) = self
            .active
            .iter_mut()
            .find(|(existing, _, _)| existing == &tool_call_id)
        {
            slot.1 = tool_name;
            slot.2 = args;
        } else {
            self.active.push((tool_call_id, tool_name, args));
        }
    }

    /// Forget a call closed by its stored `tool` result row.
    fn take(&mut self, tool_call_id: &str) -> Option<(String, Value)> {
        let position = self
            .active
            .iter()
            .position(|(existing, _, _)| existing == tool_call_id)?;
        let (_, tool_name, args) = self.active.remove(position);
        Some((tool_name, args))
    }
}

/// Stored records as `session/update` replay envelopes for
/// load/resume, in transcript order (upstream
/// `_history_replay_updates`): user/assistant text chunks,
/// rich tool-call starts from assistant `tool_calls` rows,
/// formatted completions (plus todo plans) from `tool` rows.
/// System seeds and unpairable rows replay nothing.
fn replay_envelopes(
    session_id: &str,
    record: &MessageRecord,
    state: &mut ReplayState,
) -> Vec<Value> {
    let mut envelopes = Vec::new();
    let text = record.content.as_deref().filter(|t| !t.is_empty());
    match record.role.as_str() {
        "user" => {
            if let Some(text) = text {
                let update = UserMessageChunk {
                    session_update: "user_message_chunk",
                    content: TextContent {
                        kind: "text",
                        text: text.to_owned(),
                    },
                    message_id: uuid::Uuid::new_v4().to_string(),
                };
                if let Ok(value) = serde_json::to_value(update) {
                    envelopes.push(update_envelope(session_id, value));
                }
            }
        }
        "assistant" => {
            if let Some(text) = text {
                let update = AgentMessageChunk {
                    session_update: "agent_message_chunk",
                    content: TextContent {
                        kind: "text",
                        text: text.to_owned(),
                    },
                    message_id: uuid::Uuid::new_v4().to_string(),
                };
                if let Ok(value) = serde_json::to_value(update) {
                    envelopes.push(update_envelope(session_id, value));
                }
            }
            if let Some(Value::Array(calls)) = &record.tool_calls {
                for call in calls {
                    let Some(call) = call.as_object() else {
                        continue;
                    };
                    let tool_call_id = ["id", "call_id", "tool_call_id"]
                        .iter()
                        .filter_map(|k| call.get(*k))
                        .find(|v| v.as_str().is_some_and(|s| !s.trim().is_empty()))
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .unwrap_or("");
                    if tool_call_id.is_empty() {
                        continue;
                    }
                    let (tool_name, args_value) = history_tool_call_name_args(call);
                    state.remember(
                        tool_call_id.to_string(),
                        tool_name.clone(),
                        args_value.clone(),
                    );
                    // Stored arguments are known upfront, so the
                    // replayed start is rich (upstream replay
                    // yields build_tool_start directly).
                    let render = build_start_render(&tool_name, &args_value);
                    let update = ToolCallStart {
                        session_update: "tool_call",
                        tool_call_id: tool_call_id.to_string(),
                        title: render.title,
                        kind: tool_kind_for(&tool_name),
                        status: "pending",
                        content: render.content,
                        locations: Some(render.locations),
                        raw_input: render.raw_input,
                    };
                    if let Ok(value) = serde_json::to_value(update) {
                        envelopes.push(update_envelope(session_id, value));
                    }
                }
            }
        }
        "tool" => {
            let tool_call_id = record.tool_call_id.as_deref().map(str::trim).unwrap_or("");
            if tool_call_id.is_empty() {
                return envelopes;
            }
            let (tool_name, args_value) = match state.take(tool_call_id) {
                Some(pair) => pair,
                None => (record.tool_name.clone().unwrap_or_default(), Value::Null),
            };
            if tool_name.trim().is_empty() {
                return envelopes;
            }
            let result_text = record.content.as_deref();
            let render = build_tool_complete(&tool_name, result_text, Some(&args_value), false);
            let update = ToolCallUpdate {
                session_update: "tool_call_update",
                tool_call_id: tool_call_id.to_string(),
                status: if render.failed { "failed" } else { "completed" },
                title: None,
                kind: Some(tool_kind_for(&tool_name)),
                content: render.content,
                locations: None,
                raw_input: None,
                raw_output: render.raw_output,
            };
            if let Ok(value) = serde_json::to_value(update) {
                envelopes.push(update_envelope(session_id, value));
            }
            if tool_name == "todo"
                && let Some(plan) = build_plan_update_with_args(result_text, &args_value)
                && let Ok(value) = serde_json::to_value(plan)
            {
                envelopes.push(update_envelope(session_id, value));
            }
        }
        _ => {}
    }
    envelopes
}

/// Final replay flush for stored starts with no matching `tool`
/// result row (the replay counterpart of the live turn-end
/// `flush_open_tool_calls`): each still-open call closes as
/// `failed` with the abandoned text, in start order, so a
/// replayed bubble never spins forever on the client. Drains the
/// state; a second call flushes nothing.
fn replay_flush_envelopes(session_id: &str, state: &mut ReplayState) -> Vec<Value> {
    let open = std::mem::take(&mut state.active);
    let mut envelopes = Vec::new();
    for (tool_call_id, tool_name, _args) in &open {
        let update = ToolCallUpdate {
            session_update: "tool_call_update",
            tool_call_id: tool_call_id.clone(),
            status: "failed",
            title: None,
            kind: Some(tool_kind_for(tool_name)),
            content: Some(vec![ToolCallContent::text(ABANDONED_TEXT)]),
            locations: None,
            raw_input: None,
            raw_output: None,
        };
        if let Ok(value) = serde_json::to_value(update) {
            envelopes.push(update_envelope(session_id, value));
        }
    }
    envelopes
}

/// Function name/arguments from a stored tool call (upstream
/// `_history_tool_call_name_args`): `function.name` /
/// `function.arguments` (OpenAI shape, arguments a JSON string)
/// or the flat `{id, name, arguments}` shape this crate stores.
fn history_tool_call_name_args(call: &serde_json::Map<String, Value>) -> (String, Value) {
    let function = call.get("function").and_then(Value::as_object);
    let name = function
        .and_then(|f| f.get("name"))
        .filter(|v| v.as_str().is_some_and(|s| !s.trim().is_empty()))
        .or_else(|| {
            call.get("name")
                .filter(|v| v.as_str().is_some_and(|s| !s.trim().is_empty()))
        })
        .and_then(Value::as_str)
        .unwrap_or("unknown_tool")
        .to_string();
    let raw_args = function
        .and_then(|f| f.get("arguments"))
        .filter(|v| !matches!(v, Value::Null))
        .or_else(|| call.get("arguments").filter(|v| !matches!(v, Value::Null)))
        .or_else(|| call.get("args").filter(|v| !matches!(v, Value::Null)))
        .cloned()
        .unwrap_or(Value::Object(Default::default()));
    let args_value = Value::Object(coerce_tool_args(&raw_args));
    (name, args_value)
}

fn message_record(role: &str, content: &str) -> MessageRecord {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    MessageRecord {
        role: role.to_string(),
        content: Some(content.to_string()),
        tool_name: None,
        tool_calls: None,
        tool_call_id: None,
        timestamp: ts,
        message_uid: None,
    }
}

/// Accept `prompt: "text"` by rewriting it to a one-block array before
/// strict parsing.
fn normalize_prompt_params(params: Value) -> Value {
    let mut params = params;
    if let Some(obj) = params.as_object_mut()
        && let Some(text) = obj
            .get("prompt")
            .and_then(Value::as_str)
            .map(str::to_string)
    {
        obj.insert(
            "prompt".to_string(),
            json!([{ "type": "text", "text": text }]),
        );
    }
    params
}

fn parse_params<T: serde::de::DeserializeOwned>(params: Value) -> Result<T, JsonRpcError> {
    serde_json::from_value(params).map_err(|e| {
        JsonRpcError::with_message(ErrorCode::InvalidParams, format!("invalid params: {e}"))
    })
}

fn parse_params_allow_missing<T: serde::de::DeserializeOwned + Default>(
    params: Value,
) -> Result<T, JsonRpcError> {
    if params.is_null() {
        return Ok(T::default());
    }
    parse_params(params)
}

fn success_envelope(id: &Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn error_envelope(id: Value, err: &JsonRpcError) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": err.to_value() })
}

/// Serialising outbound sink: every message (response or
/// `session/update`) takes the writer lock and is written in the
/// connection's wire format (NDJSON lines by default, or
/// `Content-Length` frames on the explicit framed entries).
struct Outbound<W> {
    writer: Arc<Mutex<W>>,
    ndjson: bool,
}

impl<W> Clone for Outbound<W> {
    fn clone(&self) -> Self {
        Self {
            writer: Arc::clone(&self.writer),
            ndjson: self.ndjson,
        }
    }
}

impl<W> Outbound<W>
where
    W: AsyncWrite + Unpin + Send + 'static,
{
    async fn write_value(&self, value: &Value) -> Result<(), std::io::Error> {
        let body = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
        let mut guard = self.writer.lock().await;
        if self.ndjson {
            write_ndjson_line(&mut *guard, &body).await
        } else {
            write_frame(&mut *guard, &body).await
        }
    }

    async fn reply_result(&self, id: &Value, result: Value) -> Result<(), std::io::Error> {
        self.write_value(&success_envelope(id, result)).await
    }

    async fn reply_error(&self, id: &Value, err: &JsonRpcError) -> Result<(), std::io::Error> {
        self.write_value(&error_envelope(id.clone(), err)).await
    }
}

/// Flush helper kept for the stdio entry point (stdout is line-buffered
/// by the OS only when a TTY; framed writes flush per frame already).
pub async fn flush_writer<W>(writer: &mut W) -> std::io::Result<()>
where
    W: AsyncWrite + Unpin + Send + 'static,
{
    writer.flush().await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso8601_from_epoch_matches_known_instants() {
        assert_eq!(iso8601_from_epoch(0), "1970-01-01T00:00:00Z");
        // 2026-01-01T00:00:00Z and a leap-day instant in 2024.
        assert_eq!(iso8601_from_epoch(1_767_225_600), "2026-01-01T00:00:00Z");
        assert_eq!(iso8601_from_epoch(1_709_208_000), "2024-02-29T12:00:00Z");
    }

    #[test]
    fn cwd_matches_ignores_trailing_slash_only() {
        assert!(cwd_matches("/tmp/proj", "/tmp/proj/"));
        assert!(cwd_matches("/tmp/proj", "/tmp/proj"));
        assert!(!cwd_matches("/tmp/proj", "/tmp/other"));
        assert!(!cwd_matches("", "/tmp"));
    }

    fn replay_record(
        role: &str,
        content: Option<&str>,
        tool_name: Option<&str>,
        tool_calls: Option<Value>,
        tool_call_id: Option<&str>,
    ) -> MessageRecord {
        MessageRecord {
            role: role.to_string(),
            content: content.map(str::to_string),
            tool_name: tool_name.map(str::to_string),
            tool_calls,
            tool_call_id: tool_call_id.map(str::to_string),
            timestamp: 0.0,
            message_uid: None,
        }
    }

    fn replay_all(records: &[MessageRecord]) -> Vec<Value> {
        let mut state = ReplayState::default();
        let mut envelopes = Vec::new();
        for record in records {
            envelopes.extend(replay_envelopes("s1", record, &mut state));
        }
        envelopes.extend(replay_flush_envelopes("s1", &mut state));
        envelopes
    }

    fn update_of(envelope: &Value) -> &Value {
        &envelope["params"]["update"]
    }

    #[test]
    fn replay_redacts_stored_browser_exec_and_flushes_open_start() {
        let fill = ["fill", "-", "s3cr3t", "-", "value", "-", "99"].concat();
        let records = vec![
            replay_record("user", Some("log in"), None, None, None),
            replay_record(
                "assistant",
                None,
                None,
                Some(json!([{
                    "id": "call-9",
                    "name": "browser_exec",
                    "arguments": {
                        "action": "fill_input",
                        "selector": "#pw",
                        "text": fill,
                    }
                }])),
                None,
            ),
            replay_record("assistant", Some("attempted"), None, None, None),
        ];
        let envelopes = replay_all(&records);
        let blob = serde_json::to_string(&envelopes).unwrap_or_default();
        assert!(!blob.contains(&fill), "fill secret leaked in replay");
        // user chunk, rich start, assistant chunk, failed flush.
        assert_eq!(envelopes.len(), 4, "unexpected replay envelope count");
        let start = update_of(&envelopes[1]);
        assert_eq!(start["sessionUpdate"], "tool_call");
        assert_eq!(start["rawInput"]["text"], "***");
        let flush = update_of(envelopes.last().expect("flush envelope"));
        assert_eq!(flush["toolCallId"], "call-9");
        assert_eq!(flush["status"], "failed");
        assert_eq!(
            flush["content"][0]["content"]["text"], ABANDONED_TEXT,
            "replay flush must carry the abandoned text"
        );
    }

    #[test]
    fn replayed_todo_plan_filters_exact_secret_echoes() {
        let secret = "synthetic plan fixture";
        let result = json!({
            "todos": [{"content": format!("Review {secret}"), "status": "in_progress"}],
        })
        .to_string();
        let records = [
            replay_record(
                "assistant",
                None,
                None,
                Some(json!([{
                    "id": "todo-1",
                    "name": "todo",
                    "arguments": {"access_key": secret},
                }])),
                None,
            ),
            replay_record("tool", Some(&result), Some("todo"), None, Some("todo-1")),
        ];
        let envelopes = replay_all(&records);
        let plan = envelopes
            .iter()
            .map(update_of)
            .find(|update| update["sessionUpdate"] == "plan")
            .expect("native plan");
        assert_eq!(plan["entries"][0]["content"], "Review ***");
        assert_eq!(plan["entries"][0]["status"], "in_progress");
    }

    #[test]
    fn replay_flush_skips_calls_closed_by_a_tool_row() {
        let fill = ["fill", "-", "s3cr3t", "-", "value", "-", "77"].concat();
        let records = vec![
            replay_record(
                "assistant",
                None,
                None,
                Some(json!([
                    { "id": "c1", "name": "terminal", "arguments": { "command": "ls" } },
                    {
                        "id": "c2",
                        "name": "browser_exec",
                        "arguments": { "action": "fill_input", "text": fill }
                    }
                ])),
                None,
            ),
            replay_record(
                "tool",
                Some(&json!({ "output": "done" }).to_string()),
                Some("terminal"),
                None,
                Some("c1"),
            ),
        ];
        let envelopes = replay_all(&records);
        let blob = serde_json::to_string(&envelopes).unwrap_or_default();
        assert!(!blob.contains(&fill), "fill secret leaked in replay");
        let failed: Vec<&Value> = envelopes
            .iter()
            .map(update_of)
            .filter(|u| u["status"] == "failed")
            .collect();
        assert_eq!(failed.len(), 1, "only the unclosed call flushes");
        assert_eq!(failed[0]["toolCallId"], "c2");
    }

    #[test]
    fn replay_flush_closes_multiple_open_calls_in_start_order() {
        let records = vec![replay_record(
            "assistant",
            None,
            None,
            Some(json!([
                { "id": "c1", "name": "read_file", "arguments": { "path": "/tmp/x" } },
                { "id": "c2", "name": "terminal", "arguments": { "command": "ls" } }
            ])),
            None,
        )];
        let envelopes = replay_all(&records);
        let tail: Vec<&Value> = envelopes.iter().rev().take(2).collect();
        assert_eq!(tail[0]["params"]["update"]["toolCallId"], "c2");
        assert_eq!(tail[1]["params"]["update"]["toolCallId"], "c1");
        for envelope in &tail {
            let update = update_of(envelope);
            assert_eq!(update["status"], "failed");
            assert_eq!(update["content"][0]["content"]["text"], ABANDONED_TEXT);
        }
    }
}
