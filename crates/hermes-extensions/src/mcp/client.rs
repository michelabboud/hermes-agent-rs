//! rmcp-backed client session: stdio child-process transport, elicitation
//! handling with decline-by-default + timeout, and tool list/call.
//!
//! Only stdio is wired in this wave (fixed argv, no shell, no ports). The
//! [`AsyncRwTransport`] constructor is also exposed
//! ([`RmcpSession::from_duplex`]) so tests can pair a real rmcp client with
//! a fake in-process rmcp server over `tokio::io::duplex`.

use std::sync::Arc;
use std::time::Duration;

use rmcp::model::{
    CallToolRequestParams, ClientCapabilities, ClientConfig, ContentBlock, ElicitRequestParams,
    ElicitResult, ElicitationAction, Implementation, JsonObject, ProtocolVersion,
};
use rmcp::service::{RequestContext, RoleClient, RunningService};
use rmcp::transport::async_rw::AsyncRwTransport;
use rmcp::{ClientHandler, ErrorData as McpError};
use serde_json::Value;
use tokio::process::Command;

use super::elicitation::{
    ElicitationDecision, ElicitationField, ElicitationOutcome, ElicitationPolicy,
    ElicitationRecord, ElicitationRecorder, ElicitationRequest, outcome_of,
};
use super::{McpCallResult, McpSession, McpSessionFactory, McpToolInfo, ServerSpec};
use crate::error::{ExtensionError, Result};

/// Default ceiling on one elicitation decision. The timeout wrapper turns
/// an expired wait into a recorded decline, never a hang.
pub const DEFAULT_ELICITATION_TIMEOUT: Duration = Duration::from_secs(30);

/// rmcp client handler that routes server elicitation requests through a
/// local [`ElicitationPolicy`] (default: decline all) under a hard timeout,
/// recording every outcome.
pub struct HermesClientHandler {
    policy: Arc<dyn ElicitationPolicy>,
    recorder: ElicitationRecorder,
    server_name: Option<String>,
    timeout: Duration,
}

impl HermesClientHandler {
    /// Handler with the decline-all policy and the default timeout.
    pub fn new(recorder: ElicitationRecorder) -> Self {
        Self {
            policy: Arc::new(super::DeclineAllPolicy),
            recorder,
            server_name: None,
            timeout: DEFAULT_ELICITATION_TIMEOUT,
        }
    }

    /// Handler with a custom policy and timeout.
    pub fn with_policy(
        policy: Arc<dyn ElicitationPolicy>,
        recorder: ElicitationRecorder,
        timeout: Duration,
    ) -> Self {
        Self {
            policy,
            recorder,
            server_name: None,
            timeout,
        }
    }

    /// Tag records with the owning server name.
    pub fn with_server_name(mut self, name: impl Into<String>) -> Self {
        self.server_name = Some(name.into());
        self
    }

    fn distill(&self, request: &ElicitRequestParams) -> ElicitationRequest {
        match request {
            ElicitRequestParams::FormElicitationParams {
                message,
                requested_schema,
                ..
            } => {
                let required: Vec<String> = requested_schema.required.clone().unwrap_or_default();
                let fields = requested_schema
                    .properties
                    .iter()
                    .map(|(name, definition)| {
                        let label = serde_json::to_value(definition)
                            .ok()
                            .and_then(|v| {
                                v.get("title").and_then(Value::as_str).map(str::to_string)
                            })
                            .unwrap_or_else(|| name.clone());
                        ElicitationField {
                            name: name.clone(),
                            label,
                            required: required.iter().any(|r| r == name),
                        }
                    })
                    .collect();
                ElicitationRequest {
                    server: self.server_name.clone(),
                    message: message.clone(),
                    fields,
                    url: None,
                }
            }
            ElicitRequestParams::UrlElicitationParams { message, url, .. } => ElicitationRequest {
                server: self.server_name.clone(),
                message: message.clone(),
                fields: Vec::new(),
                url: Some(url.clone()),
            },
            // Future/non-exhaustive variants: distill to an empty request
            // (still declined by the default policy, still recorded).
            _ => ElicitationRequest {
                server: self.server_name.clone(),
                message: String::new(),
                fields: Vec::new(),
                url: None,
            },
        }
    }
}

impl ClientHandler for HermesClientHandler {
    async fn create_elicitation(
        &self,
        request: ElicitRequestParams,
        _context: RequestContext<RoleClient>,
    ) -> std::result::Result<ElicitResult, McpError> {
        let distilled = self.distill(&request);
        let decision =
            match tokio::time::timeout(self.timeout, self.policy.decide(&distilled)).await {
                Ok(decision) => decision,
                Err(_elapsed) => ElicitationDecision::Decline {
                    reason: "elicitation-timeout".to_string(),
                },
            };
        let (mut outcome, reason) = outcome_of(&decision);
        if reason == "elicitation-timeout" {
            outcome = ElicitationOutcome::TimedOut;
        }
        self.recorder.record(ElicitationRecord {
            server: distilled.server.clone(),
            message: distilled.message.clone(),
            outcome,
            reason: reason.clone(),
        });
        Ok(match decision {
            ElicitationDecision::Accept(content) => {
                let mut result = ElicitResult::new(ElicitationAction::Accept);
                result.content = Some(content);
                result
            }
            ElicitationDecision::Decline { .. } => ElicitResult::new(ElicitationAction::Decline),
            ElicitationDecision::Cancel { .. } => ElicitResult::new(ElicitationAction::Cancel),
        })
    }

    fn get_info(&self) -> ClientConfig {
        let mut config = ClientConfig::default();
        config.protocol_version = ProtocolVersion::LATEST;
        config.capabilities = ClientCapabilities::builder().enable_elicitation().build();
        config.client_info = Implementation::new("hermes-extensions", env!("CARGO_PKG_VERSION"));
        config
    }
}

/// A live rmcp client session behind the local [`McpSession`] trait.
pub struct RmcpSession {
    service: RunningService<RoleClient, HermesClientHandler>,
    /// Child process for stdio sessions (`kill_on_drop`); `None` for
    /// in-process duplex sessions.
    child: Option<tokio::process::Child>,
}

impl RmcpSession {
    /// Connect over a freshly spawned stdio child process (fixed argv).
    ///
    /// Wired directly over [`AsyncRwTransport`] (child stdout/stdin),
    /// because rmcp's `transport-child-process` feature currently
    /// requires the unpublished `process-wrap ^11` (see Cargo.toml note).
    /// Wire behaviour is identical: newline-delimited JSON-RPC over stdio.
    pub async fn connect_stdio(handler: HermesClientHandler, spec: &ServerSpec) -> Result<Self> {
        spec.validate()?;
        let mut command = Command::new(&spec.command);
        command
            .args(&spec.args)
            .envs(spec.env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true);
        if let Some(cwd) = &spec.cwd {
            command.current_dir(cwd);
        }
        let mut child = command
            .spawn()
            .map_err(|e| ExtensionError::Mcp(format!("spawn {:?} failed: {e}", spec.command)))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| ExtensionError::Mcp("child stdin missing".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| ExtensionError::Mcp("child stdout missing".to_string()))?;
        let transport = AsyncRwTransport::<RoleClient, _, _>::new_client(stdout, stdin);
        let service = rmcp::serve_client(handler, transport)
            .await
            .map_err(|e| ExtensionError::Mcp(format!("initialize failed: {e}")))?;
        Ok(Self {
            service,
            child: Some(child),
        })
    }

    /// Connect over an arbitrary async read/write pair (in-memory duplex
    /// in tests; pipes in-process otherwise). No ports involved.
    pub async fn from_duplex<R, W>(handler: HermesClientHandler, read: R, write: W) -> Result<Self>
    where
        R: tokio::io::AsyncRead + Unpin + Send + 'static,
        W: tokio::io::AsyncWrite + Unpin + Send + 'static,
    {
        let transport = AsyncRwTransport::<RoleClient, R, W>::new_client(read, write);
        let service = rmcp::serve_client(handler, transport)
            .await
            .map_err(|e| ExtensionError::Mcp(format!("initialize failed: {e}")))?;
        Ok(Self {
            service,
            child: None,
        })
    }

    /// Graceful shutdown of the underlying session.
    pub async fn close(mut self) -> Result<()> {
        let _ = self
            .service
            .close_with_timeout(Duration::from_secs(10))
            .await;
        if let Some(child) = &mut self.child {
            let _ = child.kill().await;
        }
        Ok(())
    }
}

#[async_trait::async_trait]
impl McpSession for RmcpSession {
    async fn list_tools(&self) -> Result<Vec<McpToolInfo>> {
        let merged = self
            .service
            .peer()
            .list_all_tools()
            .await
            .map_err(|e| ExtensionError::Mcp(format!("list_tools failed: {e}")))?;
        Ok(merged
            .into_iter()
            .map(|tool| {
                let schema = serde_json::to_value(&*tool.input_schema).unwrap_or(Value::Null);
                McpToolInfo {
                    name: tool.name.into_owned(),
                    description: tool.description.map(|d| d.into_owned()),
                    input_schema: schema,
                }
            })
            .collect())
    }

    async fn call_tool(&self, name: &str, arguments: Value) -> Result<McpCallResult> {
        let args_object: JsonObject = match arguments {
            Value::Object(map) => map,
            Value::Null => JsonObject::new(),
            other => {
                return Err(ExtensionError::InvalidSpec(format!(
                    "tool arguments must be a JSON object, got {other}"
                )));
            }
        };
        let params = CallToolRequestParams::new(name.to_string()).with_arguments(args_object);
        let result = self
            .service
            .call_tool(params)
            .await
            .map_err(|e| ExtensionError::Mcp(format!("call_tool {name} failed: {e}")))?;
        let mut content_text = String::new();
        for block in &result.content {
            if let ContentBlock::Text(text) = block {
                content_text.push_str(&text.text);
            }
        }
        Ok(McpCallResult {
            content_text,
            structured: result.structured_content,
            is_error: result.is_error.unwrap_or(false),
        })
    }

    fn is_closed(&self) -> bool {
        self.service.is_closed()
    }
}

/// [`McpSessionFactory`] that spawns stdio children. Each connection gets
/// a fresh handler sharing the factory's recorder (outcomes stay
/// attributable via the server-name tag).
pub struct StdioSessionFactory {
    recorder: ElicitationRecorder,
    policy: Arc<dyn ElicitationPolicy>,
    timeout: Duration,
}

impl StdioSessionFactory {
    /// Factory with the decline-all policy and default elicitation timeout.
    pub fn new(recorder: ElicitationRecorder) -> Self {
        Self {
            recorder,
            policy: Arc::new(super::DeclineAllPolicy),
            timeout: DEFAULT_ELICITATION_TIMEOUT,
        }
    }

    /// Factory with a custom policy/timeout.
    pub fn with_policy(
        policy: Arc<dyn ElicitationPolicy>,
        recorder: ElicitationRecorder,
        timeout: Duration,
    ) -> Self {
        Self {
            recorder,
            policy,
            timeout,
        }
    }
}

#[async_trait::async_trait]
impl McpSessionFactory for StdioSessionFactory {
    async fn connect(&self, spec: &ServerSpec) -> Result<Arc<dyn McpSession>> {
        let handler = HermesClientHandler::with_policy(
            self.policy.clone(),
            self.recorder.clone(),
            self.timeout,
        )
        .with_server_name(spec.name.clone());
        let session = RmcpSession::connect_stdio(handler, spec).await?;
        Ok(Arc::new(session))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp::TimeoutPolicy;
    use rmcp::ServerHandler;
    use rmcp::model::{
        CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ElicitationAction,
        ElicitationSchema, ListToolsResult, PaginatedRequestParams, ServerCapabilities, Tool,
    };
    use rmcp::service::RoleServer;
    use serde_json::json;

    /// Fake MCP server over the same rmcp stack: `echo` returns its text
    /// argument; `ask` elicits a form field and reports the action taken.
    struct FakeServer;

    fn object_schema() -> serde_json::Map<String, Value> {
        let mut map = serde_json::Map::new();
        map.insert("type".to_string(), json!("object"));
        map.insert(
            "properties".to_string(),
            json!({"text": {"type": "string"}}),
        );
        map
    }

    impl ServerHandler for FakeServer {
        async fn call_tool(
            &self,
            request: CallToolRequestParams,
            context: RequestContext<RoleServer>,
        ) -> std::result::Result<CallToolResponse, McpError> {
            match request.name.as_ref() {
                "echo" => {
                    let text = request
                        .arguments
                        .as_ref()
                        .and_then(|a| a.get("text"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    Ok(
                        CallToolResult::success(vec![ContentBlock::text(format!("echo:{text}"))])
                            .into(),
                    )
                }
                "ask" => {
                    let params = ElicitRequestParams::FormElicitationParams {
                        meta: None,
                        message: "what is your name?".to_string(),
                        requested_schema: ElicitationSchema::builder()
                            .required_string("name")
                            .build()
                            .expect("valid elicitation schema"),
                    };
                    let result = context.peer.create_elicitation(params).await;
                    let label = match result {
                        Ok(r) => match r.action {
                            ElicitationAction::Accept => "accepted",
                            ElicitationAction::Decline => "declined",
                            ElicitationAction::Cancel => "cancelled",
                            _ => "unknown",
                        },
                        Err(_) => "error",
                    };
                    Ok(CallToolResult::success(vec![ContentBlock::text(label)]).into())
                }
                other => Err(McpError::new(
                    rmcp::model::ErrorCode::INVALID_PARAMS,
                    format!("unknown fake tool {other}"),
                    None,
                )),
            }
        }

        async fn list_tools(
            &self,
            _request: Option<PaginatedRequestParams>,
            _context: RequestContext<RoleServer>,
        ) -> std::result::Result<ListToolsResult, McpError> {
            Ok(ListToolsResult {
                tools: vec![
                    Tool::new("echo", "echo the text argument", object_schema()),
                    Tool::new("ask", "elicit a name, then report", object_schema()),
                ],
                ..Default::default()
            })
        }

        fn get_info(&self) -> rmcp::model::ServerConfig {
            let mut config = rmcp::model::ServerConfig::new(
                ServerCapabilities::builder().enable_tools().build(),
            );
            config.server_info = Implementation::new("fake-mcp-server", "0.1.0");
            config
        }
    }

    /// Pair a real rmcp client (our handler) with the fake server over an
    /// in-memory duplex — no ports, no processes. Returns the client
    /// session plus the server task handle.
    async fn duplex_session(
        handler: HermesClientHandler,
    ) -> (RmcpSession, tokio::task::JoinHandle<()>) {
        let (client_io, server_io) = tokio::io::duplex(64 * 1024);
        let (client_read, client_write) = tokio::io::split(client_io);
        let (server_read, server_write) = tokio::io::split(server_io);
        let server_task = tokio::spawn(async move {
            let transport =
                AsyncRwTransport::<RoleServer, _, _>::new_server(server_read, server_write);
            if let Ok(service) = rmcp::serve_server(FakeServer, transport).await {
                let _ = service.waiting().await;
            }
        });
        let session = RmcpSession::from_duplex(handler, client_read, client_write)
            .await
            .expect("duplex initialize handshake");
        (session, server_task)
    }

    #[tokio::test]
    async fn list_and_call_over_duplex() {
        let recorder = ElicitationRecorder::new();
        let handler = HermesClientHandler::new(recorder).with_server_name("fake");
        let (session, server_task) = duplex_session(handler).await;

        let tools = session.list_tools().await.expect("list_tools");
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, vec!["echo", "ask"]);
        assert_eq!(
            tools[0].description.as_deref(),
            Some("echo the text argument")
        );

        let result = session
            .call_tool("echo", json!({"text": "hello"}))
            .await
            .expect("echo call");
        assert_eq!(result.content_text, "echo:hello");
        assert!(!result.is_error);

        session.close().await.expect("close");
        server_task.abort();
    }

    #[tokio::test]
    async fn elicitation_declines_by_default_and_is_recorded() {
        let recorder = ElicitationRecorder::new();
        let handler = HermesClientHandler::new(recorder.clone()).with_server_name("fake");
        let (session, server_task) = duplex_session(handler).await;

        let result = session
            .call_tool("ask", json!({}))
            .await
            .expect("ask call completes despite decline");
        assert_eq!(result.content_text, "declined");

        let records = recorder.records();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].server.as_deref(), Some("fake"));
        assert_eq!(records[0].message, "what is your name?");
        assert_eq!(records[0].outcome, ElicitationOutcome::Declined);
        assert_eq!(records[0].reason, "declined-by-default-policy");

        session.close().await.expect("close");
        server_task.abort();
    }

    /// A policy that never answers must still not block: the handler
    /// timeout converts it into a recorded timeout-decline.
    struct PendingPolicy;
    #[async_trait::async_trait]
    impl ElicitationPolicy for PendingPolicy {
        async fn decide(&self, _request: &ElicitationRequest) -> ElicitationDecision {
            std::future::pending().await
        }
    }

    #[tokio::test]
    async fn elicitation_timeout_declines_instead_of_blocking() {
        let recorder = ElicitationRecorder::new();
        let handler = HermesClientHandler::with_policy(
            Arc::new(PendingPolicy),
            recorder.clone(),
            Duration::from_millis(150),
        )
        .with_server_name("fake");
        let (session, server_task) = duplex_session(handler).await;

        let result =
            tokio::time::timeout(Duration::from_secs(5), session.call_tool("ask", json!({})))
                .await
                .expect("call must not hang")
                .expect("ask call completes");
        assert_eq!(result.content_text, "declined");

        let records = recorder.records();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].outcome, ElicitationOutcome::TimedOut);
        assert_eq!(records[0].reason, "elicitation-timeout");

        session.close().await.expect("close");
        server_task.abort();
    }

    #[tokio::test]
    async fn timeout_policy_wraps_pending_inner() {
        let policy = TimeoutPolicy::new(PendingPolicy, Duration::from_millis(50));
        let request = ElicitationRequest {
            server: Some("fake".to_string()),
            message: "hi".to_string(),
            fields: Vec::new(),
            url: None,
        };
        let decision = policy.decide(&request).await;
        assert_eq!(
            decision,
            ElicitationDecision::Decline {
                reason: "elicitation-timeout".to_string()
            }
        );
    }
}
