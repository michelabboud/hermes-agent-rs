//! JSON-RPC envelope and ACP DTO shapes carried over the wire.
//!
//! Field names use ACP's camelCase wire convention (`protocolVersion`,
//! `sessionId`, `stopReason`, …), matching the Python `acp` SDK (0.9.0)
//! serialisation.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// ACP protocol version answered by `initialize`.
pub const PROTOCOL_VERSION: u64 = 1;

/// Terminal-setup auth method id (upstream `acp_adapter/auth.py`
/// `TERMINAL_SETUP_AUTH_METHOD_ID`): the client opens a terminal
/// running Hermes setup out-of-band; `authenticate` with this id
/// succeeds only once provider credentials resolve.
pub const TERMINAL_SETUP_AUTH_METHOD_ID: &str = "hermes-setup";

/// Auth methods advertised in `initialize`, mirroring upstream
/// `build_auth_methods`: the configured provider's runtime
/// credentials (when `provider` is `Some` — the caller resolves it
/// only when usable credentials exist) plus the always-advertised
/// terminal setup method. Method ids here are exactly the ids
/// `authenticate` accepts; anything else is an honest
/// `AuthRequired` error naming the unknown id.
pub fn auth_methods_for(provider: Option<&str>) -> Vec<Value> {
    let mut methods = Vec::new();
    if let Some(provider) = provider.map(str::trim).filter(|p| !p.is_empty()) {
        methods.push(json!({
            "id": provider,
            "name": format!("{provider} runtime credentials"),
            "description": format!(
                "Authenticate Hermes using the currently configured {provider} runtime credentials."
            ),
        }));
    }
    methods.push(json!({
        "id": TERMINAL_SETUP_AUTH_METHOD_ID,
        "name": "Configure Hermes provider",
        "type": "terminal",
        "args": ["--setup"],
        "description": "Open Hermes' interactive model/provider setup in a terminal. \
                        Use this when Hermes has not been configured on this machine yet.",
    }));
    methods
}

/// JSON-RPC 2.0 error codes used by this crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorCode {
    /// `-32700`: the frame body was not valid JSON (or framing was bad).
    ParseError,
    /// `-32600`: the value is not a well-formed JSON-RPC request.
    InvalidRequest,
    /// `-32601`: unknown method.
    MethodNotFound,
    /// `-32602`: params failed validation (missing/wrong-typed field,
    /// unknown session, …).
    InvalidParams,
    /// `-32603`: backing store / responder failure.
    InternalError,
    /// `-32000`: ACP `auth_required` — the `authenticate` method id is
    /// unknown, or no credentials are configured for it.
    AuthRequired,
    /// `-32002`: a session method arrived before `initialize`
    /// completed (JSON-RPC "server not initialized" convention).
    ServerNotInitialized,
    /// `-32003`: the session already has a prompt in flight; this
    /// server runs one active prompt per session. Implementation-
    /// defined within the JSON-RPC server-error range.
    SessionBusy,
}

impl ErrorCode {
    /// Numeric JSON-RPC code.
    pub fn code(self) -> i64 {
        match self {
            ErrorCode::ParseError => -32700,
            ErrorCode::InvalidRequest => -32600,
            ErrorCode::MethodNotFound => -32601,
            ErrorCode::InvalidParams => -32602,
            ErrorCode::InternalError => -32603,
            ErrorCode::AuthRequired => -32000,
            ErrorCode::ServerNotInitialized => -32002,
            ErrorCode::SessionBusy => -32003,
        }
    }

    /// Standard JSON-RPC message for the code.
    pub fn message(self) -> &'static str {
        match self {
            ErrorCode::ParseError => "Parse error",
            ErrorCode::InvalidRequest => "Invalid Request",
            ErrorCode::MethodNotFound => "Method not found",
            ErrorCode::InvalidParams => "Invalid params",
            ErrorCode::InternalError => "Internal error",
            ErrorCode::AuthRequired => "Authentication required",
            ErrorCode::ServerNotInitialized => "Server not initialized",
            ErrorCode::SessionBusy => "Session busy",
        }
    }
}

/// One JSON-RPC error object.
#[derive(Debug, Clone, PartialEq)]
pub struct JsonRpcError {
    /// One of the standard codes.
    pub code: ErrorCode,
    /// Human-readable detail (defaults to the standard message).
    pub message: String,
    /// Optional structured detail (`data` member).
    pub data: Option<Value>,
}

impl JsonRpcError {
    /// Error with the standard message for `code`.
    pub fn new(code: ErrorCode) -> Self {
        Self {
            code,
            message: code.message().to_string(),
            data: None,
        }
    }

    /// Error with a specific message.
    pub fn with_message(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            data: None,
        }
    }

    /// Serialise as a JSON-RPC `error` object.
    pub fn to_value(&self) -> Value {
        let mut obj = json!({
            "code": self.code.code(),
            "message": self.message,
        });
        if let Some(data) = &self.data {
            obj["data"] = data.clone();
        }
        obj
    }
}

/// Why a prompt turn stopped; serialises as ACP `stopReason`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// The turn completed normally.
    EndTurn,
    /// The turn was cancelled via `session/cancel`.
    Cancelled,
    /// The responder refused the prompt (Python in-process refusal path).
    Refusal,
    /// Output token budget exhausted (responder-reported).
    MaxTokens,
    /// Turn-request budget exhausted (responder-reported).
    MaxTurnRequests,
}

impl StopReason {
    /// Wire spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            StopReason::EndTurn => "end_turn",
            StopReason::Cancelled => "cancelled",
            StopReason::Refusal => "refusal",
            StopReason::MaxTokens => "max_tokens",
            StopReason::MaxTurnRequests => "max_turn_requests",
        }
    }
}

/// One content block of a `session/prompt` request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptBlock {
    /// Block kind (`"text"`, `"image"`, …). Missing on the wire is
    /// tolerated and treated as `"text"` when a `text` field is present.
    #[serde(rename = "type", default = "default_block_type")]
    pub kind: String,
    /// Text payload for text blocks.
    #[serde(default)]
    pub text: String,
}

fn default_block_type() -> String {
    "text".to_string()
}

/// Params of `session/new`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NewSessionParams {
    /// Working directory for the session; defaults to `"."`.
    #[serde(default)]
    pub cwd: Option<String>,
    /// Editor MCP servers offered by the client. Accepted and ignored in
    /// this subset (no MCP registration here).
    #[serde(default)]
    pub mcp_servers: Option<Value>,
}

/// Result of `session/new`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NewSessionResult {
    /// Fresh ACP session id handed to the client.
    pub session_id: String,
    /// Model picker state, present only when the responder knows a
    /// current model (see [`SessionModelState`]); omitted otherwise,
    /// never fabricated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub models: Option<SessionModelState>,
}

/// Params of `session/prompt`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromptParams {
    /// ACP session the prompt belongs to.
    pub session_id: String,
    /// Prompt content blocks in order.
    pub prompt: Vec<PromptBlock>,
}

/// Result of `session/prompt`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PromptResult {
    /// How the turn stopped.
    pub stop_reason: StopReason,
    /// Short failure detail (`kind: first-line status`, capped at
    /// 200 chars) when the turn failed in the responder or the
    /// provider/infrastructure layer and streamed text may not
    /// carry it. Additive extension over ACP v1's `stopReason`-only
    /// response; omitted unless a failure detail exists.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_detail: Option<String>,
}

/// Params of `session/cancel`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CancelParams {
    /// ACP session whose current turn should be cancelled.
    pub session_id: String,
}

/// Params of `session/load` and `session/resume` (same wire shape).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadSessionParams {
    /// Existing ACP session to load or resume.
    pub session_id: String,
    /// Working directory for the resumed session; defaults to `"."`.
    #[serde(default)]
    pub cwd: Option<String>,
    /// Editor MCP servers offered by the client. Accepted and
    /// ignored (no MCP registration in this crate).
    #[serde(default)]
    pub mcp_servers: Option<Value>,
}

/// Params of `authenticate`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AuthenticateParams {
    /// Auth method id from the `initialize` result's `authMethods`.
    pub method_id: String,
}

/// Result of `session/resume`: the session the client now owns —
/// the requested id when it existed, a fresh id otherwise
/// (upstream `resume_session` creates a new session for an
/// unknown id instead of failing).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ResumeSessionResult {
    /// ACP session id to continue prompting.
    pub session_id: String,
    /// Model picker state when a current model is known; omitted
    /// otherwise (see [`NewSessionResult::models`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub models: Option<SessionModelState>,
}

/// One `user_message_chunk` update, used only when replaying
/// history for `session/load` / `session/resume`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UserMessageChunk {
    /// Discriminator, always `"user_message_chunk"` here.
    pub session_update: &'static str,
    /// Delta content block.
    pub content: TextContent,
    /// Stable id for this replayed message.
    pub message_id: String,
}

/// `session/update` params carrying one streamed text delta.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionUpdateParams {
    /// Owning ACP session.
    pub session_id: String,
    /// The update object itself.
    pub update: AgentMessageChunk,
}

/// One `agent_message_chunk` update: a text delta of the assistant reply.
///
/// All deltas of one turn share one `message_id` (the Python adapter's
/// per-session allocator closes and reopens the id at message boundaries).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentMessageChunk {
    /// Discriminator, always `"agent_message_chunk"` here.
    pub session_update: &'static str,
    /// Delta content block.
    pub content: TextContent,
    /// Stable id shared by every delta of the same assistant message.
    pub message_id: String,
}

/// A text content block on the wire.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TextContent {
    /// Always `"text"`.
    #[serde(rename = "type")]
    pub kind: &'static str,
    /// The text itself.
    pub text: String,
}

/// Result of `initialize` (capability negotiation).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InitializeResult {
    /// Protocol version this agent speaks.
    pub protocol_version: u64,
    /// Agent identity.
    pub agent_info: AgentInfo,
    /// Advertised capabilities. This subset speaks plain text prompts and
    /// creates new sessions; `loadSession`/fork/list/resume are *not*
    /// implemented here and therefore not advertised.
    pub agent_capabilities: AgentCapabilities,
    /// Authentication methods (see [`auth_methods_for`]): the
    /// configured-provider method when credentials resolve, plus
    /// the terminal setup method, always.
    pub auth_methods: Vec<Value>,
}

/// `agentInfo` object.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentInfo {
    /// Agent name.
    pub name: String,
    /// Agent version (crate version).
    pub version: String,
}

/// `agentCapabilities` object (subset; unimplemented features are `false`
/// or omitted, never advertised).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentCapabilities {
    /// Whether `session/load` is implemented by the responder.
    pub load_session: bool,
    /// Prompt capabilities (text-only in this subset).
    pub prompt_capabilities: PromptCapabilities,
    /// Session capabilities actually implemented (see
    /// [`SessionCapabilities`]).
    pub session_capabilities: SessionCapabilities,
}

/// `promptCapabilities` object.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PromptCapabilities {
    /// Image blocks are not handled in this subset.
    pub image: bool,
    /// Audio blocks are not handled in this subset.
    pub audio: bool,
    /// Embedded resource blocks are not handled in this subset.
    pub embedded_context: bool,
}

/// `sessionCapabilities` object (subset): `resume` is advertised
/// exactly when the responder can load stored history; `fork` is
/// advertised exactly when a real fork seam exists (responder
/// factory or gateway store port); `list` is always advertised
/// because the server can always list the sessions registered on
/// this connection (a responder catalog, when provided, widens it
/// to stored sessions not registered here).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionCapabilities {
    /// Present (empty object) when `session/fork` is implemented.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fork: Option<ForkSessionCapabilities>,
    /// Present (empty object) — `session/list` is always served.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub list: Option<ListSessionCapabilities>,
    /// Present (empty object) when `session/resume` — and, with it,
    /// `session/load` — is implemented by the responder.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume: Option<ResumeSessionCapabilities>,
}

/// `sessionCapabilities.fork` object (no options yet).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ForkSessionCapabilities {}

/// `sessionCapabilities.list` object (no options yet).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ListSessionCapabilities {}

/// `sessionCapabilities.resume` object (no options yet).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ResumeSessionCapabilities {}

/// Params of `session/fork` (upstream `fork_session(cwd, session_id,
/// mcp_servers)` in `acp_adapter/server.py`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ForkSessionParams {
    /// Existing ACP session to fork.
    pub session_id: String,
    /// Working directory for the fork; defaults to the parent
    /// session's directory when omitted.
    #[serde(default)]
    pub cwd: Option<String>,
    /// Editor MCP servers offered by the client. Accepted and
    /// ignored (no MCP registration in this crate).
    #[serde(default)]
    pub mcp_servers: Option<Value>,
}

/// Result of `session/fork`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ForkSessionResult {
    /// Fresh ACP session id of the fork.
    pub session_id: String,
    /// Model picker state when a current model is known; omitted
    /// otherwise (see [`NewSessionResult::models`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub models: Option<SessionModelState>,
}

/// Params of `session/list` (upstream `list_sessions(cursor, cwd)`).
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ListSessionsParams {
    /// Pagination cursor: a `sessionId` returned as `nextCursor`;
    /// results resume after it. An unknown cursor yields an empty
    /// page, never the full list (upstream semantics).
    #[serde(default)]
    pub cursor: Option<String>,
    /// Only list sessions whose working directory matches.
    #[serde(default)]
    pub cwd: Option<String>,
}

/// One `session/list` entry (ACP `SessionInfo` subset): the fields
/// this server actually knows; `title`/`updatedAt` are omitted when
/// unknown rather than fabricated.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionInfoEntry {
    /// ACP session id.
    pub session_id: String,
    /// Session working directory as captured at creation.
    pub cwd: String,
    /// Session title, when the backing store reports one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Last-activity timestamp (ISO 8601), when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
}

/// Result of `session/list`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ListSessionsResult {
    /// One page of session entries, newest activity first.
    pub sessions: Vec<SessionInfoEntry>,
    /// Cursor for the next page (the last entry's id) when more
    /// sessions remain; omitted on the final page.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
}

/// Fixed `session/list` page size (upstream `_LIST_SESSIONS_PAGE_SIZE`
/// in `acp_adapter/server.py`).
pub const LIST_SESSIONS_PAGE_SIZE: usize = 50;

/// Params of `session/set_model` (upstream `set_session_model`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetModelParams {
    /// ACP session whose model should switch.
    pub session_id: String,
    /// Requested model id (may carry a `provider:` prefix on
    /// gateway-shaped clients; interpretation is the responder
    /// factory's).
    pub model_id: String,
}

/// Params of `session/set_config_option` (upstream
/// `set_config_option(config_id, session_id, value)`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetConfigOptionParams {
    /// ACP session to configure.
    pub session_id: String,
    /// Config option id (`"model"`, `"edit_approval_policy"`,
    /// `"reasoning_effort"`, `"service_tier"`, or a free-form id
    /// stored verbatim).
    pub config_id: String,
    /// Requested value. ACP sends a string for select options
    /// (and booleans for boolean options); scalars are stored as
    /// their string form, compound values are refused.
    #[serde(default)]
    pub value: Value,
}

/// `availableModels` entry of [`SessionModelState`].
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionModelOption {
    /// Model id to pass back to `session/set_model`.
    pub model_id: String,
    /// Display name.
    pub name: String,
}

/// `models` object on session responses when a current model is
/// known. This crate has no model catalog of its own, so the entry
/// list holds exactly the current model (the shape of upstream's
/// `fallback_model_state`); the field is omitted entirely when no
/// current model is known.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionModelState {
    /// Available models (just the current one — see type docs).
    pub available_models: Vec<SessionModelOption>,
    /// Model in force for the session.
    pub current_model_id: String,
}

/// ACP `ToolKind` for a hermes tool name, ported from upstream
/// `TOOL_KIND_MAP` (`acp_adapter/tools.py`); unlisted tools are
/// `"other"`.
pub fn tool_kind_for(tool_name: &str) -> &'static str {
    match tool_name {
        "read_file" | "skill_view" | "skills_list" | "browser_snapshot" | "browser_vision"
        | "browser_get_images" | "vision_analyze" => "read",
        "write_file" | "patch" | "skill_manage" => "edit",
        "search_files" => "search",
        "terminal" | "process" | "execute_code" | "browser_click" | "browser_type"
        | "browser_scroll" | "browser_press" | "browser_back" | "delegate_task"
        | "image_generate" | "text_to_speech" => "execute",
        "web_search" | "web_extract" | "browser_navigate" => "fetch",
        "_thinking" => "think",
        _ => "other",
    }
}

/// One file location attached to a tool call (ACP
/// `ToolCallLocation`): the `path` argument, plus a 1-based `line`
/// from `offset`/`line` when the call carried one.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCallLocation {
    /// File path.
    pub path: String,
    /// Line within the file, when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<u64>,
}

/// One content block of a tool call (ACP `ToolCallContent`): either
/// a wrapped content block (`{"type":"content","content":{...}}`,
/// upstream `tool_content(text_block(...))`) or a file diff
/// (`{"type":"diff","path":...,"oldText":...,"newText":...}`,
/// upstream `tool_diff_content(...)`). Diff blocks are part of the
/// wire shape but not yet populated — edit snapshot capture is a
/// named follow-on (see `crate::tool_render`).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type")]
pub enum ToolCallContent {
    /// Wrapped content block (`"content"`).
    #[serde(rename = "content")]
    Content {
        /// The wrapped block (a text block in this subset).
        content: TextContent,
    },
    /// File diff block (`"diff"`).
    #[serde(rename = "diff")]
    Diff {
        /// File path the diff applies to.
        path: String,
        /// Previous file text, when known.
        #[serde(rename = "oldText", skip_serializing_if = "Option::is_none")]
        old_text: Option<String>,
        /// New file text.
        #[serde(rename = "newText")]
        new_text: String,
    },
}

impl ToolCallContent {
    /// One wrapped text block (upstream `_text`).
    pub fn text(text: impl Into<String>) -> Self {
        ToolCallContent::Content {
            content: TextContent {
                kind: "text",
                text: text.into(),
            },
        }
    }
}

/// One `plan` update (ACP `AgentPlanUpdate`): the todo list state,
/// emitted when a `todo` tool call completes (upstream
/// `_build_plan_update_from_todo_result`).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentPlanUpdate {
    /// Discriminator, always `"plan"`.
    pub session_update: &'static str,
    /// Full replacement entry list.
    pub entries: Vec<PlanEntry>,
}

/// One entry of an [`AgentPlanUpdate`] (ACP `PlanEntry`).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PlanEntry {
    /// Task text.
    pub content: String,
    /// Always `"medium"` (upstream).
    pub priority: &'static str,
    /// `"pending"`, `"in_progress"`, or `"completed"`.
    pub status: &'static str,
}

/// One `tool_call` update (ACP `ToolCallStart`). On the live path
/// the observer seam fires the start before argument fragments
/// arrive, so `title` is the bare tool name and the rich fields
/// are omitted; the single `in_progress` update that follows once
/// arguments are complete carries the preview title, start
/// content, locations, and raw input (upstream `build_tool_start`
/// sends them on the start itself because its callback already
/// holds complete arguments). History replay knows the stored
/// arguments upfront and sends the rich start directly.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCallStart {
    /// Discriminator, always `"tool_call"`.
    pub session_update: &'static str,
    /// Adapter-minted tool-call id (`tc-<12 hex>`, upstream
    /// `make_tool_call_id` shape).
    pub tool_call_id: String,
    /// Display title (`<tool_name>: <preview>`, bare name when the
    /// arguments yield no preview).
    pub title: String,
    /// ACP tool kind (see [`tool_kind_for`]).
    pub kind: &'static str,
    /// Always `"pending"` at start.
    pub status: &'static str,
    /// Start content blocks, when the tool has start content
    /// (upstream `_START_CONTENT_BUILDERS` / polished args echo).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<Vec<ToolCallContent>>,
    /// File locations when the arguments carry a `path`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub locations: Option<Vec<ToolCallLocation>>,
    /// Parsed raw arguments (unknown tools only, upstream).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_input: Option<Value>,
}

/// One `tool_call_update` update (ACP `ToolCallProgress`): the
/// `in_progress` richness update once arguments are complete, or
/// the closing `completed`/`failed` update. Closing content and
/// `rawOutput` follow upstream `build_tool_complete` (see
/// `crate::tool_render`).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCallUpdate {
    /// Discriminator, always `"tool_call_update"`.
    pub session_update: &'static str,
    /// Id of the started call this updates.
    pub tool_call_id: String,
    /// `"in_progress"`, `"completed"`, or `"failed"`.
    pub status: &'static str,
    /// Display title (in-progress richness update only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// ACP tool kind.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<&'static str>,
    /// Formatted result (closing) or start content (in-progress).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<Vec<ToolCallContent>>,
    /// File locations (in-progress richness update only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub locations: Option<Vec<ToolCallLocation>>,
    /// Parsed raw arguments (in-progress update, unknown tools).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_input: Option<Value>,
    /// Raw result text (closing update, unpolished unstructured
    /// tools only — upstream suppression rule).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_output: Option<Value>,
}

/// The slash commands this ACP server handles locally in its prompt
/// path, as `(name, description)` — advertised via
/// `available_commands_update` so the list is never ahead of real
/// handling. Descriptions mirror upstream `acp_adapter/commands.py`
/// / `gateway_session_meta.py` for the same names.
pub const AVAILABLE_COMMANDS: [(&str, &str); 2] = [
    ("help", "List available commands"),
    ("version", "Show Hermes version"),
];

/// Text answered locally for a `/help` prompt: exactly the
/// advertised commands above, plus the fall-through rule (true in
/// this server: unrecognized `/commands` reach the model).
pub fn help_text() -> String {
    let mut out = String::from("Available commands:\n");
    for (name, description) in AVAILABLE_COMMANDS {
        out.push_str(&format!("\n  /{name:<10}{description}"));
    }
    out.push_str("\n\nUnrecognized /commands are sent to the model as normal messages.");
    out
}

/// ACP edit-approval mode ids (upstream `acp_adapter/modes.py`
/// `MODES`): id -> (edit approval policy, display name, description).
pub const SESSION_MODES: [(&str, &str, &str, &str); 3] = [
    ("default", "ask", "Default", "Ask before edits."),
    (
        "accept_edits",
        "workspace_session",
        "Accept Edits",
        "Auto-allow workspace and temp-dir edits; still asks for sensitive paths.",
    ),
    (
        "dont_ask",
        "session",
        "Don't Ask",
        "Auto-allow file edits for this session except sensitive paths.",
    ),
];

/// Config id carrying the edit approval policy in
/// `session/set_config_option` (upstream `EDIT_APPROVAL_POLICY_CONFIG_ID`).
pub const EDIT_APPROVAL_POLICY_CONFIG_ID: &str = "edit_approval_policy";

/// Mode id for an edit approval policy value (upstream
/// `EDIT_APPROVAL_POLICY_TO_MODE`, defaulting to `"default"`).
pub fn mode_for_edit_policy(policy: &str) -> &'static str {
    SESSION_MODES
        .iter()
        .find(|(_, p, _, _)| *p == policy)
        .map(|(id, _, _, _)| *id)
        .unwrap_or("default")
}

/// Edit approval policy for a mode id (upstream
/// `MODE_TO_EDIT_APPROVAL_POLICY`, defaulting to `"ask"`).
pub fn edit_policy_for_mode(mode: &str) -> &'static str {
    SESSION_MODES
        .iter()
        .find(|(id, _, _, _)| *id == mode)
        .map(|(_, p, _, _)| *p)
        .unwrap_or("ask")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_codes_match_jsonrpc() {
        assert_eq!(ErrorCode::ParseError.code(), -32700);
        assert_eq!(ErrorCode::InvalidRequest.code(), -32600);
        assert_eq!(ErrorCode::MethodNotFound.code(), -32601);
        assert_eq!(ErrorCode::InvalidParams.code(), -32602);
        assert_eq!(ErrorCode::InternalError.code(), -32603);
        assert_eq!(ErrorCode::ServerNotInitialized.code(), -32002);
        assert_eq!(ErrorCode::SessionBusy.code(), -32003);
    }

    #[test]
    fn stop_reason_wire_spellings() {
        assert_eq!(StopReason::EndTurn.as_str(), "end_turn");
        assert_eq!(StopReason::Cancelled.as_str(), "cancelled");
        assert_eq!(
            serde_json::to_string(&StopReason::EndTurn).unwrap(),
            "\"end_turn\""
        );
    }

    #[test]
    fn auth_methods_always_advertise_terminal_setup() {
        let methods = auth_methods_for(None);
        assert_eq!(methods.len(), 1);
        assert_eq!(methods[0]["id"], TERMINAL_SETUP_AUTH_METHOD_ID);
        assert_eq!(methods[0]["type"], "terminal");
        assert_eq!(methods[0]["args"], json!(["--setup"]));
    }

    #[test]
    fn auth_methods_prepend_the_configured_provider() {
        let methods = auth_methods_for(Some("anthropic"));
        assert_eq!(methods.len(), 2);
        assert_eq!(methods[0]["id"], "anthropic");
        assert_eq!(methods[1]["id"], TERMINAL_SETUP_AUTH_METHOD_ID);
        // A blank provider is no provider (never advertised).
        assert_eq!(auth_methods_for(Some("  ")).len(), 1);
    }

    #[test]
    fn session_capabilities_omit_resume_unless_advertised() {
        let bare = serde_json::to_value(SessionCapabilities::default()).unwrap();
        assert!(bare.get("resume").is_none(), "bare caps: {bare}");
        assert!(bare.get("fork").is_none(), "bare caps: {bare}");
        assert!(bare.get("list").is_none(), "bare caps: {bare}");
        let with_resume = serde_json::to_value(SessionCapabilities {
            resume: Some(ResumeSessionCapabilities {}),
            ..SessionCapabilities::default()
        })
        .unwrap();
        assert_eq!(with_resume["resume"], json!({}));
        let with_fork_list = serde_json::to_value(SessionCapabilities {
            fork: Some(ForkSessionCapabilities {}),
            list: Some(ListSessionCapabilities {}),
            ..SessionCapabilities::default()
        })
        .unwrap();
        assert_eq!(with_fork_list["fork"], json!({}));
        assert_eq!(with_fork_list["list"], json!({}));
    }

    #[test]
    fn tool_kind_matches_upstream_map() {
        assert_eq!(tool_kind_for("read_file"), "read");
        assert_eq!(tool_kind_for("write_file"), "edit");
        assert_eq!(tool_kind_for("search_files"), "search");
        assert_eq!(tool_kind_for("terminal"), "execute");
        assert_eq!(tool_kind_for("web_search"), "fetch");
        assert_eq!(tool_kind_for("todo"), "other");
        assert_eq!(tool_kind_for("something_new"), "other");
    }

    #[test]
    fn mode_policy_round_trip_and_defaults() {
        assert_eq!(mode_for_edit_policy("ask"), "default");
        assert_eq!(mode_for_edit_policy("session"), "dont_ask");
        assert_eq!(mode_for_edit_policy("bogus"), "default");
        assert_eq!(edit_policy_for_mode("accept_edits"), "workspace_session");
        assert_eq!(edit_policy_for_mode("bogus"), "ask");
    }

    #[test]
    fn prompt_block_type_defaults_to_text() {
        let block: PromptBlock = serde_json::from_str(r#"{"text":"hi"}"#).unwrap();
        assert_eq!(block.kind, "text");
        assert_eq!(block.text, "hi");
    }
}
