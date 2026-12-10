//! MCP host over rmcp 3.13: stdio client sessions, a server registry with
//! park/recycle lifecycle, tool routing into a ToolRegistry-shaped surface,
//! and decline-by-default elicitation.
//!
//! Stdio only in this wave: no ports are bound or hardcoded (MCP-over-HTTP
//! remains a later transport behind the same [`McpSession`] trait).

pub mod client;
pub mod elicitation;
pub mod registry;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use serde_json::Value;

pub use client::{HermesClientHandler, RmcpSession, StdioSessionFactory};
pub use elicitation::{
    DeclineAllPolicy, ElicitationDecision, ElicitationField, ElicitationOutcome, ElicitationPolicy,
    ElicitationRecord, ElicitationRecorder, ElicitationRequest, TimeoutPolicy,
};
pub use registry::{McpRegistry, McpToolBridge, ServerState};

use crate::error::Result;

/// One external MCP server to supervise. Fixed argv: the command is an
/// argv array, never a shell string, so config cannot inject shell syntax.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerSpec {
    /// Logical server name; used in `mcp__{server}__{tool}` tool names.
    pub name: String,
    /// Program to spawn (stdio transport).
    pub command: String,
    /// Fixed arguments for `command`.
    pub args: Vec<String>,
    /// Extra environment for the child (scrubbed by the caller, never the
    /// host's full environment with secrets unless explicitly listed).
    pub env: BTreeMap<String, String>,
    /// Working directory for the child.
    pub cwd: Option<PathBuf>,
    /// Disabled servers are skipped entirely (never connected).
    pub enabled: bool,
    /// Lazy servers connect on first use instead of at startup.
    pub lazy: bool,
}

impl ServerSpec {
    /// A minimal enabled, eager stdio spec.
    pub fn new(name: impl Into<String>, command: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            command: command.into(),
            args: Vec::new(),
            env: BTreeMap::new(),
            cwd: None,
            enabled: true,
            lazy: false,
        }
    }

    /// Validate before any spawn. Rejects empty names/commands and names
    /// that would corrupt the `mcp__server__tool` framing.
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(crate::error::ExtensionError::InvalidSpec(
                "mcp server name must not be empty".to_string(),
            ));
        }
        if self.name.contains("__") || self.name.contains(char::is_whitespace) {
            return Err(crate::error::ExtensionError::InvalidSpec(format!(
                "mcp server name {:?} must not contain '__' or whitespace",
                self.name
            )));
        }
        if self.command.trim().is_empty() {
            return Err(crate::error::ExtensionError::InvalidSpec(format!(
                "mcp server {:?} has an empty command",
                self.name
            )));
        }
        Ok(())
    }
}

/// One tool as listed by an MCP server, normalized for the tool surface.
#[derive(Debug, Clone, PartialEq)]
pub struct McpToolInfo {
    /// Raw tool name on the wire (unprefixed).
    pub name: String,
    /// Human/model-facing description, if any.
    pub description: Option<String>,
    /// JSON Schema for arguments, lightly normalized (see registry docs).
    pub input_schema: Value,
}

/// Result of one MCP tool call, flattened for the tool surface.
/// `content_text` concatenates text blocks; `structured` carries any
/// structuredContent payload verbatim.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct McpCallResult {
    /// Concatenated text content blocks.
    pub content_text: String,
    /// structuredContent payload, when the server sent one.
    pub structured: Option<Value>,
    /// True when the server reported a tool-level error (still a
    /// successful call at protocol level).
    pub is_error: bool,
}

/// A live MCP client session to one server. The registry owns sessions
/// behind this trait so lifecycle logic is testable with fakes; the real
/// implementation is [`RmcpSession`] over rmcp.
#[async_trait::async_trait]
pub trait McpSession: Send + Sync {
    /// List every tool the server advertises (all pages).
    async fn list_tools(&self) -> Result<Vec<McpToolInfo>>;

    /// Call one tool with a JSON-object argument map.
    async fn call_tool(&self, name: &str, arguments: Value) -> Result<McpCallResult>;

    /// True once the transport is closed (child died, EOF, shutdown).
    fn is_closed(&self) -> bool;
}

/// Factory that connects one [`ServerSpec`] into a live session. Real
/// spawns go through [`StdioSessionFactory`]; tests inject fakes. Sessions
/// are `Arc`-shared so the registry can hand one out per operation while
/// keeping the entry's handle.
#[async_trait::async_trait]
pub trait McpSessionFactory: Send + Sync {
    /// Connect (spawn + initialize handshake) or return a typed error.
    async fn connect(&self, spec: &ServerSpec) -> Result<std::sync::Arc<dyn McpSession>>;
}

/// ToolRegistry-shaped surface (local mirror of the frozen
/// `hermes-contracts::ToolRegistry` contract; the integrator wires the
/// bridge to the real trait at merge time as planned).
#[async_trait::async_trait]
pub trait ToolSink: Send + Sync {
    /// Register (or replace) one tool definition.
    fn register(&self, spec: ExtToolSpec) -> Result<()>;

    /// List every tool spec currently exposed.
    fn list(&self) -> Vec<ExtToolSpec>;

    /// Look up one spec by (possibly prefixed) name.
    fn describe(&self, name: &str) -> Option<ExtToolSpec>;

    /// Execute one call and return its result value.
    async fn dispatch(&self, call: ExtToolCall) -> Result<Value>;
}

/// Local stand-in for `hermes-contracts::ToolSpec`.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtToolSpec {
    /// Full dispatch name, e.g. `mcp__server__tool`.
    pub name: String,
    /// Human/model-facing purpose description.
    pub description: String,
    /// JSON Schema object describing the call arguments.
    pub parameters: Value,
}

/// Local stand-in for `hermes-contracts::ToolCall`.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtToolCall {
    /// Full dispatch name.
    pub name: String,
    /// Arguments object.
    pub arguments: Value,
}

/// Registry lifecycle knobs, mirroring Python constants
/// (`tools/mcp/models.py`): bounded restarts, geometric cooldown, idle
/// park. Defaults keep a crashing server from restart-looping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LifecyclePolicy {
    /// Max automatic restarts of a crashed server before parking it.
    pub max_restarts: u32,
    /// Idle time after which a connected server is parked (process exits).
    pub idle_park_after: Duration,
    /// Base backoff between restart attempts.
    pub restart_backoff: Duration,
    /// Max backoff between restart attempts.
    pub max_backoff: Duration,
}

impl Default for LifecyclePolicy {
    fn default() -> Self {
        Self {
            max_restarts: 3,
            idle_park_after: Duration::from_secs(300),
            restart_backoff: Duration::from_secs(1),
            max_backoff: Duration::from_secs(60),
        }
    }
}

/// Python naming rule: `mcp__{server}__{tool}`, clamped to 64 chars with a
/// hash suffix when the clamp would cut the tool name (provider limit).
pub fn prefixed_tool_name(server: &str, tool: &str) -> String {
    let full = format!("mcp__{server}__{tool}");
    if full.chars().count() <= 64 {
        return full;
    }
    // FNV-1a hash of the full name, 8 hex chars, keeps clamped names unique.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in full.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let suffix = format!("{:08x}", (hash & 0xffff_ffff) as u32);
    let keep = 64usize.saturating_sub(suffix.len());
    let mut clamped: String = full.chars().take(keep).collect();
    clamped.push_str(&suffix);
    clamped
}

/// Split a prefixed name back into `(server, tool)`. Returns `None` for
/// names outside the `mcp__` namespace. Note clamped (64-char) names are
/// ambiguous and intentionally do not round-trip; the registry keeps an
/// explicit alias map for those.
pub fn split_prefixed_name(name: &str) -> Option<(String, String)> {
    let rest = name.strip_prefix("mcp__")?;
    let (server, tool) = rest.split_once("__")?;
    if server.is_empty() || tool.is_empty() {
        return None;
    }
    Some((server.to_string(), tool.to_string()))
}
