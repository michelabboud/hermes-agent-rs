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

use std::collections::HashMap;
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
use crate::responder::{AcpResponder, CancelToken, RespondRequest, short_error_detail};
use crate::types::{
    AgentCapabilities, AgentInfo, AgentMessageChunk, AuthenticateParams, CancelParams, ErrorCode,
    InitializeResult, JsonRpcError, LoadSessionParams, NewSessionParams, NewSessionResult,
    PROTOCOL_VERSION, PromptCapabilities, PromptParams, PromptResult, ResumeSessionCapabilities,
    ResumeSessionResult, SessionCapabilities, SessionUpdateParams, StopReason,
    TERMINAL_SETUP_AUTH_METHOD_ID, TextContent, UserMessageChunk, auth_methods_for,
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
        const REQUEST_METHODS: [&str; 6] = [
            "initialize",
            "session/new",
            "session/load",
            "session/resume",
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
            "session/new" | "session/load" | "session/resume" | "session/prompt"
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

        self.sessions.lock().await.insert(
            session_id.clone(),
            SessionState {
                cwd,
                active: None,
                generation: 0,
            },
        );

        let result = NewSessionResult { session_id };
        writer
            .reply_result(&id, serde_json::to_value(result).unwrap_or(Value::Null))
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
        // replacing the live entry.
        let became_busy = {
            let mut sessions = self.sessions.lock().await;
            if sessions
                .get(&params.session_id)
                .is_some_and(|s| s.active.is_some())
            {
                true
            } else {
                sessions.insert(
                    effective_id.clone(),
                    SessionState {
                        cwd: params.cwd.unwrap_or_else(|| ".".to_string()),
                        active: None,
                        generation: 0,
                    },
                );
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
            for record in records {
                if let Some(envelope) = replay_envelope(&effective_id, record) {
                    writer.write_value(&envelope).await?;
                }
            }
        }
        if resume {
            let result = ResumeSessionResult {
                session_id: effective_id,
            };
            writer
                .reply_result(&id, serde_json::to_value(result).unwrap_or(Value::Null))
                .await
        } else {
            writer.reply_result(&id, json!({})).await
        }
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
                Some((cancel, done, generation, state.cwd.clone()))
            }
        };
        let (cancel, done, generation, cwd) = match claimed {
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
    let (delta_tx, mut delta_rx) = mpsc::channel::<String>(32);
    let cancel = request.cancel.clone();

    let responder_task = tokio::spawn(async move { responder.respond(request, delta_tx).await });

    let message_id = uuid::Uuid::new_v4().to_string();
    let mut combined = String::new();
    let mut cancelled = false;

    loop {
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                cancelled = true;
                break;
            }
            piece = delta_rx.recv() => {
                match piece {
                    Some(text) => {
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
        return (StopReason::Cancelled, combined, None);
    }

    match responder_task.await {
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
    }
}

/// One stored message as a `session/update` replay envelope for
/// load/resume, or `None` for records this subset does not replay
/// (system seeds, tool rows, empty content).
fn replay_envelope(session_id: &str, record: &MessageRecord) -> Option<Value> {
    let text = record.content.as_deref().filter(|t| !t.is_empty())?;
    let message_id = uuid::Uuid::new_v4().to_string();
    let content = TextContent {
        kind: "text",
        text: text.to_owned(),
    };
    let update = match record.role.as_str() {
        "user" => serde_json::to_value(UserMessageChunk {
            session_update: "user_message_chunk",
            content,
            message_id,
        })
        .ok()?,
        "assistant" => serde_json::to_value(AgentMessageChunk {
            session_update: "agent_message_chunk",
            content,
            message_id,
        })
        .ok()?,
        _ => return None,
    };
    Some(json!({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": { "sessionId": session_id, "update": update },
    }))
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
