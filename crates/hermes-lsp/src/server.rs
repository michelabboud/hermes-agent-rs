//! Editor-facing LSP server: JSON-RPC dispatch over generic IO.
//!
//! Fast path (never awaits the language server): `initialize`,
//! `shutdown`, all `textDocument/did*` notifications, and
//! `textDocument/documentSymbol` (local parse cache, labelled
//! subset). Slow path: `hover`, `definition`, `references` are
//! forwarded to the spawned backend with a timeout; when no backend
//! is available they answer `null` ("no result") rather than an
//! error, mirroring the Python rule that no-verdict is not failure.
//!
//! Backend diagnostics arrive on the manager event channel, pass
//! through the debounce/version pipeline, and are published to the
//! client as `textDocument/publishDiagnostics` notifications.

use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::backend::{
    BackendError, BackendEvent, BackendManager, CommandSpec, DEFAULT_REQUEST_TIMEOUT, RestartPolicy,
};
use crate::diagnostics::{DEFAULT_DEBOUNCE, DiagnosticsPipeline, PendingPublish};
use crate::documents::{DocumentStore, local_document_symbols};
use crate::framing::{Frame, FrameReader, write_frame};
use crate::rpc::{self, Message, RpcError};
use crate::types::{TextDocumentContentChangeEvent, TextDocumentItem};

/// How the serve loop ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServeOutcome {
    /// `exit` received after `shutdown` (process exit code 0).
    ExitedAfterShutdown,
    /// `exit` received without `shutdown` (process exit code 1).
    ExitedWithoutShutdown,
    /// Client stream EOF without an `exit` notification.
    Eof,
}

impl ServeOutcome {
    /// LSP-specified process exit code for this outcome.
    pub fn exit_code(&self) -> i32 {
        match self {
            ServeOutcome::ExitedAfterShutdown => 0,
            _ => 1,
        }
    }
}

/// Configuration for [`LspServer`].
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Backend language-server command (fixed argv), if any.
    pub backend: Option<CommandSpec>,
    /// Workspace root URI advertised to the backend.
    pub root_uri: String,
    /// Diagnostics publish debounce.
    pub debounce: Duration,
    /// Timeout for forwarded hover/definition/references requests.
    pub request_timeout: Duration,
    /// Backend initialize handshake timeout.
    pub init_timeout: Duration,
    /// Backend restart policy.
    pub restart_policy: RestartPolicy,
}

impl ServerConfig {
    /// Config with a backend command and root URI, defaults elsewhere.
    pub fn new(backend: Option<CommandSpec>, root_uri: String) -> Self {
        Self {
            backend,
            root_uri,
            debounce: DEFAULT_DEBOUNCE,
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            init_timeout: Duration::from_secs(45),
            restart_policy: RestartPolicy::default(),
        }
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self::new(None, "file:///".to_string())
    }
}

/// Editor-facing LSP server over one connection.
pub struct LspServer<R, W> {
    reader: Option<FrameReader<R>>,
    writer: W,
    config: ServerConfig,
    docs: DocumentStore,
    pipeline: DiagnosticsPipeline,
    manager: Arc<BackendManager>,
    events_rx: Option<mpsc::Receiver<BackendEvent>>,
    initialized: bool,
    shutdown_seen: bool,
    spawn_task: Option<JoinHandle<()>>,
}

impl<R, W> LspServer<R, W>
where
    R: AsyncRead + Unpin + Send + 'static,
    W: AsyncWrite + Unpin + Send + 'static,
{
    /// Create a server bound to one client connection.
    pub fn new(reader: R, writer: W, config: ServerConfig) -> Self {
        let (manager, events_rx) = BackendManager::new(
            config.backend.clone(),
            config.root_uri.clone(),
            json!({}),
            config.restart_policy,
            config.init_timeout,
        );
        Self {
            reader: Some(FrameReader::new(reader)),
            writer,
            pipeline: DiagnosticsPipeline::new(config.debounce),
            config,
            docs: DocumentStore::new(),
            manager: Arc::new(manager),
            events_rx: Some(events_rx),
            initialized: false,
            shutdown_seen: false,
            spawn_task: None,
        }
    }

    /// The backend manager (spawn counts, running state, shutdown).
    pub fn manager(&self) -> &Arc<BackendManager> {
        &self.manager
    }

    /// Server capabilities advertised in the `initialize` result.
    pub fn capabilities() -> Value {
        json!({
            "textDocumentSync": {"openClose": true, "change": 2, "save": {"includeText": false}},
            "hoverProvider": true,
            "definitionProvider": true,
            "referencesProvider": true,
            "documentSymbolProvider": true,
            "positionEncoding": "utf-16",
            "positionEncodings": ["utf-16"]
        })
    }

    fn kick_spawn(&mut self) {
        let task_live = matches!(&self.spawn_task, Some(t) if !t.is_finished());
        if task_live || !self.manager.is_configured() {
            return;
        }
        let manager = self.manager.clone();
        self.spawn_task = Some(tokio::spawn(async move {
            let _ = manager.ensure_running().await;
        }));
    }

    async fn write_value(&mut self, value: &Value) -> bool {
        let Ok(body) = serde_json::to_vec(value) else {
            return true;
        };
        write_frame(&mut self.writer, &body).await.is_ok()
    }

    async fn respond(&mut self, response: rpc::RpcResponse) -> bool {
        let Ok(value) = serde_json::to_value(&response) else {
            return true;
        };
        self.write_value(&value).await
    }

    async fn publish(&mut self, publish: &PendingPublish) -> bool {
        let mut params = json!({
            "uri": publish.uri,
            "diagnostics": publish.diagnostics,
        });
        if let Some(version) = publish.version {
            params["version"] = json!(version);
        }
        self.write_value(&rpc::make_notification(
            "textDocument/publishDiagnostics",
            params,
        ))
        .await
    }

    async fn publish_ready(&mut self, now: Instant) -> bool {
        for publish in self.pipeline.take_ready(now) {
            if !self.publish(&publish).await {
                return false;
            }
        }
        true
    }

    async fn flush_diagnostics(&mut self) {
        for publish in self.pipeline.flush_all() {
            let _ = self.publish(&publish).await;
        }
    }

    /// Run the serve loop until `exit` or EOF. Consumes the reader
    /// and event receiver (the server is single-connection).
    pub async fn serve(&mut self) -> ServeOutcome {
        let reader = self.reader.take().expect("serve called twice");
        let mut events_rx = self.events_rx.take().expect("serve called twice");
        let (frame_tx, mut frame_rx) = mpsc::channel::<Result<Frame, ()>>(32);
        tokio::spawn(async move {
            let mut reader = reader;
            loop {
                match reader.read_frame().await {
                    Ok(frame) => {
                        let is_eof = frame == Frame::Eof;
                        if frame_tx.send(Ok(frame)).await.is_err() || is_eof {
                            break;
                        }
                    }
                    Err(_) => {
                        let _ = frame_tx.send(Err(())).await;
                        break;
                    }
                }
            }
        });

        let outcome = loop {
            let deadline = self.pipeline.next_deadline();
            tokio::select! {
                biased;
                maybe_frame = frame_rx.recv() => {
                    match maybe_frame {
                        Some(Ok(Frame::Eof)) | Some(Err(())) | None => {
                            break ServeOutcome::Eof;
                        }
                        Some(Ok(frame)) => {
                            match self.handle_frame(frame).await {
                                HandleStep::Continue => {}
                                HandleStep::Done(outcome) => break outcome,
                                HandleStep::BrokenPipe => break ServeOutcome::Eof,
                            }
                        }
                    }
                }
                Some(event) = events_rx.recv() => {
                    if let BackendEvent::Diagnostics(params) = event {
                        self.pipeline.ingest(
                            &params.uri,
                            params.version,
                            params.diagnostics,
                            Instant::now(),
                        );
                    }
                }
                _ = async {
                    match deadline {
                        Some(d) => tokio::time::sleep_until(tokio::time::Instant::from_std(d)).await,
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    if !self.publish_ready(Instant::now()).await {
                        break ServeOutcome::Eof;
                    }
                }
            }
        };

        self.flush_diagnostics().await;
        self.manager.shutdown().await;
        outcome
    }

    async fn handle_frame(&mut self, frame: Frame) -> HandleStep {
        let body = match frame {
            Frame::Body(b) => b,
            Frame::Malformed(reason) => {
                let ok = self
                    .respond(rpc::RpcResponse::err(
                        Value::Null,
                        RpcError::new(rpc::PARSE_ERROR, format!("malformed frame: {reason}")),
                    ))
                    .await;
                return if ok {
                    HandleStep::Continue
                } else {
                    HandleStep::BrokenPipe
                };
            }
            Frame::Eof => return HandleStep::Done(ServeOutcome::Eof),
        };
        let value: Value = match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => {
                let ok = self
                    .respond(rpc::RpcResponse::err(
                        Value::Null,
                        RpcError::new(rpc::PARSE_ERROR, format!("invalid JSON: {e}")),
                    ))
                    .await;
                return if ok {
                    HandleStep::Continue
                } else {
                    HandleStep::BrokenPipe
                };
            }
        };
        match rpc::classify(&value) {
            Message::Request { id, method, params } => {
                match self.dispatch_request(id.clone(), &method, params).await {
                    Ok(()) => HandleStep::Continue,
                    Err(()) => HandleStep::BrokenPipe,
                }
            }
            Message::Notification { method, params } => {
                if self.dispatch_notification(&method, params).await {
                    let outcome = if self.shutdown_seen {
                        ServeOutcome::ExitedAfterShutdown
                    } else {
                        ServeOutcome::ExitedWithoutShutdown
                    };
                    HandleStep::Done(outcome)
                } else {
                    HandleStep::Continue
                }
            }
            Message::Response { .. } => HandleStep::Continue,
            Message::Invalid(reason) => {
                let ok = self
                    .respond(rpc::RpcResponse::err(
                        Value::Null,
                        RpcError::new(rpc::INVALID_REQUEST, format!("invalid message: {reason}")),
                    ))
                    .await;
                if ok {
                    HandleStep::Continue
                } else {
                    HandleStep::BrokenPipe
                }
            }
        }
    }

    async fn dispatch_request(&mut self, id: Value, method: &str, params: Value) -> Result<(), ()> {
        let response = match method {
            "initialize" => {
                if self.initialized || self.shutdown_seen {
                    rpc::RpcResponse::err(
                        id,
                        RpcError::new(rpc::INVALID_REQUEST, "server already initialized"),
                    )
                } else {
                    self.initialized = true;
                    self.manager
                        .set_init_params(self.backend_init_params(&params))
                        .await;
                    self.kick_spawn();
                    rpc::RpcResponse::ok(
                        id,
                        json!({
                            "capabilities": Self::capabilities(),
                            "serverInfo": {"name": "hermes-lsp", "version": env!("CARGO_PKG_VERSION")},
                        }),
                    )
                }
            }
            "shutdown" => {
                if !self.initialized {
                    rpc::RpcResponse::err(
                        id,
                        RpcError::new(rpc::SERVER_NOT_INITIALIZED, "server not initialized"),
                    )
                } else {
                    self.shutdown_seen = true;
                    rpc::RpcResponse::ok(id, Value::Null)
                }
            }
            "textDocument/hover" | "textDocument/definition" | "textDocument/references" => {
                if !self.require_ready(id.clone()).await {
                    return Ok(());
                }
                self.forward_request(id, method, params).await
            }
            "textDocument/documentSymbol" => {
                if !self.require_ready(id.clone()).await {
                    return Ok(());
                }
                // Local parse cache first: never waits on the backend.
                let uri = params
                    .get("textDocument")
                    .and_then(|t| t.get("uri"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                match self.docs.get(&uri) {
                    Some(doc) => {
                        let symbols = local_document_symbols(doc);
                        rpc::RpcResponse::ok(
                            id,
                            serde_json::to_value(&symbols).unwrap_or(Value::Null),
                        )
                    }
                    None => self.forward_request(id, method, params).await,
                }
            }
            _ => {
                if !self.initialized {
                    rpc::RpcResponse::err(
                        id,
                        RpcError::new(rpc::SERVER_NOT_INITIALIZED, "server not initialized"),
                    )
                } else {
                    rpc::RpcResponse::err(
                        id,
                        RpcError::new(
                            rpc::METHOD_NOT_FOUND,
                            format!("unsupported method: {method}"),
                        ),
                    )
                }
            }
        };
        if self.respond(response).await {
            Ok(())
        } else {
            Err(())
        }
    }

    /// Check initialized-and-not-shutdown; writes the error response
    /// and returns false when the request must not proceed.
    async fn require_ready(&mut self, id: Value) -> bool {
        if !self.initialized {
            let _ = self
                .respond(rpc::RpcResponse::err(
                    id,
                    RpcError::new(rpc::SERVER_NOT_INITIALIZED, "server not initialized"),
                ))
                .await;
            false
        } else if self.shutdown_seen {
            let _ = self
                .respond(rpc::RpcResponse::err(
                    id,
                    RpcError::new(rpc::INVALID_REQUEST, "server shut down"),
                ))
                .await;
            false
        } else {
            true
        }
    }

    async fn forward_request(&self, id: Value, method: &str, params: Value) -> rpc::RpcResponse {
        match self
            .manager
            .request(method, params, self.config.request_timeout)
            .await
        {
            Ok(result) => rpc::RpcResponse::ok(id, result),
            Err(BackendError::Remote { code, message }) => {
                rpc::RpcResponse::err(id, RpcError::new(code, message))
            }
            // No backend / backend down: "no result", never an error
            // presented as a verdict (Python no-verdict != clean).
            Err(_) => rpc::RpcResponse::ok(id, Value::Null),
        }
    }

    fn backend_init_params(&self, client_params: &Value) -> Value {
        let init_options = client_params
            .get("initializationOptions")
            .cloned()
            .unwrap_or(Value::Null);
        json!({
            "processId": null,
            "rootUri": self.config.root_uri,
            "capabilities": {
                "textDocument": {
                    "publishDiagnostics": {"versionSupport": true, "relatedInformation": false},
                    "synchronization": {"didSave": true},
                    "hover": {"contentFormat": ["markdown", "plaintext"]},
                    "definition": {"linkSupport": false},
                    "references": {},
                    "documentSymbol": {}
                },
                "workspace": {"configuration": true, "workspaceFolders": true}
            },
            "workspaceFolders": [{"uri": self.config.root_uri, "name": "hermes-workspace"}],
            "clientInfo": {"name": "hermes-lsp", "version": env!("CARGO_PKG_VERSION")},
            "initializationOptions": init_options,
        })
    }

    /// Dispatch a notification. Returns true when the loop must end
    /// (`exit` received).
    async fn dispatch_notification(&mut self, method: &str, params: Value) -> bool {
        match method {
            "exit" => return true,
            "initialized" => {}
            "textDocument/didOpen" => {
                if let Some(item) = params
                    .get("textDocument")
                    .and_then(|t| serde_json::from_value::<TextDocumentItem>(t.clone()).ok())
                {
                    if let Some(evicted) = self.docs.open(item) {
                        let _ = self
                            .manager
                            .notify(
                                "textDocument/didClose",
                                json!({"textDocument": {"uri": evicted}}),
                            )
                            .await;
                        self.pipeline.clear(&evicted);
                    }
                    self.manager.set_open_docs(self.docs.items()).await;
                    self.forward_or_kick("textDocument/didOpen", params).await;
                }
            }
            "textDocument/didChange" => {
                let uri = params
                    .get("textDocument")
                    .and_then(|t| t.get("uri"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let version = params
                    .get("textDocument")
                    .and_then(|t| t.get("version"))
                    .and_then(Value::as_i64)
                    .map(|v| v as i32);
                let events: Vec<TextDocumentContentChangeEvent> = params
                    .get("contentChanges")
                    .and_then(|c| serde_json::from_value(c.clone()).ok())
                    .unwrap_or_default();
                if self.docs.change(&uri, version, &events).is_ok() {
                    self.manager.set_open_docs(self.docs.items()).await;
                    self.forward_or_kick("textDocument/didChange", params).await;
                }
                // Stale/unopened/invalid changes drop silently.
            }
            "textDocument/didClose" => {
                let uri = params
                    .get("textDocument")
                    .and_then(|t| t.get("uri"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                self.docs.close(&uri);
                self.manager.set_open_docs(self.docs.items()).await;
                if self.pipeline.clear(&uri) {
                    let cleared = PendingPublish {
                        uri: uri.clone(),
                        diagnostics: Vec::new(),
                        version: None,
                    };
                    let _ = self.publish(&cleared).await;
                }
                self.forward_or_kick("textDocument/didClose", params).await;
            }
            "textDocument/didSave" => {
                let uri = params
                    .get("textDocument")
                    .and_then(|t| t.get("uri"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                if self.docs.save(&uri) {
                    // didSave is fire-and-forget: only forward to a
                    // live backend, never trigger a spawn for it.
                    let _ = self.manager.notify("textDocument/didSave", params).await;
                }
            }
            // $/cancelRequest is accepted and dropped: backend
            // request ids are manager-allocated, so a front cancel
            // cannot be mapped yet (recorded gap).
            _ => {}
        }
        false
    }

    async fn forward_or_kick(&mut self, method: &str, params: Value) {
        match self.manager.notify(method, params).await {
            Ok(()) => {}
            Err(_) => self.kick_spawn(),
        }
    }
}

enum HandleStep {
    Continue,
    Done(ServeOutcome),
    BrokenPipe,
}
