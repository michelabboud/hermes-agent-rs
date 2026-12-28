//! Tools crate for the Hermes Rust port.
//!
//! Implements [`hermes_contracts::ToolRegistry`] with Python's tool
//! pipeline order (coerce → unknown-tool error result → arg checks →
//! execute → `{content, is_error}` envelope; see `registry` module
//! docs). Registration is in-memory and thread-safe;
//! persistence-before-execute stays the caller's job via
//! `SessionPort` — this crate never touches a database.
//!
//! Wave 1 landed the registry plus `read_file`. Wave 2 (this crate's
//! current shape) adds, all host-filesystem implementations of the
//! Python tools' native-path semantics:
//!
//! - Batch execution (`executor`): concurrent runs capped at 8 with
//!   per-call deadlines and panic containment, and the segment
//!   planner that partitions mixed batches by each tool's
//!   registration-time `parallel_safe` flag.
//! - File tools (`file_write`, `search`): `write_file` (atomic
//!   temp-file+rename writes), `patch` (exact unique-match
//!   find-and-replace returning a unified diff), and `search_files`
//!   (ignore-aware walk + regex, Python pagination/output modes).
//! - `terminal` (`terminal` module): foreground shell execution
//!   plus `background=true` tracked processes (`process_registry`
//!   module, shared with the `process_manage` tool). No PTY.
//! - `clarify` (`clarify` module): structured user questions via
//!   an injected prompt surface; headless registration answers
//!   an honest `undelivered` error and never blocks.
//! - Tool-search catalog (`catalog`): BM25 search/describe/listing
//!   helpers over registered definitions, plus the read-only
//!   `tool_search` / `tool_describe` bridge over a scoped catalog.
//! - Result budgets (`spill`): per-tool thresholds, head/tail
//!   truncation, and spillover of oversized results into a
//!   caller-provided directory with a `<persisted-output>` preview,
//!   applied at the batch executors' commit point.
//!
//! Schema choice stays as Wave 1: hand-written `serde_json::json!`
//! schemas, since Python tools declare raw schema dicts and the
//! registry/coercion layers operate on those dicts. A derive would
//! invent a second schema source while arguments stay untyped JSON.
//!
//! Dependencies (all version-verified on crates.io): `tokio` (fs /
//! time / process / rt), `futures` (panic containment, ordered
//! buffering), `ignore` + `globset` + `regex` (search), `tempfile`
//! (atomic writes). `which` is deliberately not used: the terminal
//! tool resolves `$SHELL` directly.

/// `execute_code` tool name (registered by the CLI layer over a
/// fresh `python3 -c` subprocess; gated like `terminal` there).
pub const EXECUTE_CODE_NAME: &str = "execute_code";

mod browser_exec;
mod catalog;
mod clarify;
mod coerce;
pub mod computer_use;
pub mod computer_use_capture;
pub mod computer_use_input;
pub mod computer_use_output;
pub mod connections;
pub mod desktop_appearance;
pub mod desktop_preview;
pub mod desktop_ui;
mod discord;
mod execute_code;
mod executor;
mod file_read;
mod file_write;
mod image_generate;
mod kanban_tools;
mod mcp_tools;
mod process_registry;
mod registry;
mod search;
mod skills_manage;
mod skills_view;
pub mod speech_artifact;
pub mod speech_text;
mod spill;
mod terminal;
pub mod text_to_speech;
pub mod url_guard;
mod video_analyze;
mod video_generate;
mod vision_analyze;
mod web_extract;
mod web_search;

pub use browser_exec::vault::{
    BitwardenVaultBackend, CodeRequest, NoVaultPrompt, OnePasswordVaultBackend,
    PaymentConfirmationRequest, PreviewVaultCallback, PreviewVaultRequest, SaveLoginAnswer,
    SaveLoginRequest, UnlockRequest, VaultBackend, VaultPrompt, VaultPromptReply,
};
pub use browser_exec::{
    BROWSER_CDP_NAME, BROWSER_DIALOG_NAME, BROWSER_EXEC_NAME, BROWSER_VAULT_NAME,
    BrowserExecConfig, DEFAULT_DIALOG_TIMEOUT_SECS, DialogPolicy, SUPPORTED_ACTIONS,
    browser_cdp_handler, browser_cdp_spec, browser_dialog_handler, browser_dialog_spec,
    browser_exec_handler, browser_exec_spec, browser_vault_handler, browser_vault_spec,
};
pub use catalog::bridge::{read_tool_bridge, register_tool_search, resolve_tool_bridge_calls};
pub use catalog::{
    BRIDGE_TOOL_NAMES, CATALOG_SUMMARY_MAX_CHARS, CHARS_PER_TOKEN as CATALOG_CHARS_PER_TOKEN,
    CatalogEntry, TOOL_CALL_NAME, TOOL_DESCRIBE_NAME, TOOL_SEARCH_NAME, ToolSearchConfig,
    assemble_deferred, build_catalog, build_catalog_listing, describe_entry,
    required_term_coverage, search_catalog, search_catalog_scored, short_desc, tokenize,
};
pub use clarify::{
    CLARIFY_NAME, CLARIFY_TIMEOUT_SECS, ClarifyPrompt, ClarifyQuestion, ClarifyReply,
    MAX_CHOICE_CHARS, MAX_CHOICES, MAX_QUESTIONS, RECOMMENDED_LABEL, UndeliveredClarifyPrompt,
    clarify_handler, clarify_payload, clarify_result, clarify_spec, mark_recommended,
    normalize_questions, questions_to_json, strip_recommended,
};
pub use coerce::coerce_tool_args;
pub use computer_use::{
    COMPUTER_USE_NAME, ComputerUseCall, CuaConfig, CuaTransport, computer_use_spec,
};
pub use computer_use_capture::{
    Capture, CuaTarget, WindowInfo, capture, list, resolve_focus_target,
};
pub use computer_use_input::{action_payload, input};
pub use computer_use_output::CapturePresenter;
pub use connections::{
    ConnectionAction, ConnectionRequest, ConnectorGateway, HostedTarget, LocalMcpConnections,
    MANAGE_CATALOG_NAME, MANAGE_CONNECTIONS_NAME, manage_catalog_spec, manage_connections_spec,
    parse_connection_request, validate_manage_catalog,
};
pub use discord::{
    DiscordCapabilities, DiscordScope, DiscordTool, DiscordTools, discord_mutation_preview,
    is_known_action,
};
pub use execute_code::{
    EXECUTE_CODE_MAX_OUTPUT_CHARS, EXECUTE_CODE_TIMEOUT_SECS, ExecuteCodeConfig, ExecuteCodeKernel,
    cap_output, execute_code_handler, execute_code_spec, execute_code_tool_error,
};
pub use executor::{
    DEFAULT_PER_CALL_TIMEOUT, ExecutorOptions, MAX_PARALLEL, NEVER_PARALLEL_TOOLS, Segment,
    approval_call, execute_concurrent, execute_concurrent_with_limit, execute_segmented,
    plan_segments, run_concurrent, run_sequential,
};
pub use file_read::{
    DEFAULT_READ_LIMIT, FILE_READ_ALIAS, MAX_LINE_LENGTH, MAX_READ_CHARS, MAX_READ_LINES,
    READ_FILE_NAME, file_read_handler, read_file_spec,
};
pub use file_write::{
    PATCH_NAME, WRITE_FILE_NAME, file_patch_handler, file_patch_spec, file_write_handler,
    file_write_spec, unified_diff,
};
pub use image_generate::xai::{XaiStorageConfig, read_xai_imagine_storage_config};
pub use image_generate::{
    IMAGE_DOWNLOAD_TIMEOUT, IMAGE_GENERATE_NAME, IMPLEMENTED_IMAGE_PROVIDERS, ImageGenToolConfig,
    ProviderEndpoint, image_generate_handler, image_generate_spec, image_generate_spec_for,
};
pub use kanban_tools::{KANBAN_ATTACHMENT_MAX_BYTES, KanbanWorkerBoard, store_kanban_artifact};
pub use mcp_tools::{
    DEFAULT_MCP_TOOL_TIMEOUT_SECS, MCP_PROTOCOL_VERSION, McpElicitationSettings, McpHttpAuth,
    McpSamplingSettings, McpServerConfig, McpServerRequestInjection, McpServerRequests,
    mcp_prefixed_tool_name, sanitize_mcp_name_component,
};
pub use process_registry::{
    COMPLETION_OUTPUT_CHARS, DEFAULT_LOG_LINES, DEFAULT_WAIT_TIMEOUT_SECS, MAX_OUTPUT_CHARS,
    POLL_PREVIEW_CHARS, PROCESS_MANAGE_NAME, ProcessRegistry, ProcessSession,
    process_manage_handler, process_manage_payload, process_manage_spec,
};
pub use registry::{
    HandlerFuture, HermesToolRegistry, RegistrationOptions, ToolHandler, canonical_name,
    execute_sequential, handler_fn, tool_result_is_error,
};
pub use search::{
    DEFAULT_SEARCH_LIMIT, DEFAULT_SEARCH_OFFSET, MAX_SEARCH_FILE_BYTES, SEARCH_FILES_NAME,
    search_files_spec, search_handler,
};
pub use skills_manage::{
    SKILL_MANAGE_NAME, SKILLS_LIST_NAME, skill_manage_handler, skill_manage_payload,
    skill_manage_spec, skills_list_handler, skills_list_payload, skills_list_spec,
};
pub use skills_view::{
    SKILL_VIEW_NAME, resolve_skill_file_for, resolve_skill_pair_for, skill_file_for,
    skill_view_handler, skill_view_spec,
};
pub use spill::{
    BUDGET_TOOL_NAME, BudgetConfig, DEFAULT_MAX_BYTES, DEFAULT_MCP_RESULT_SIZE_CHARS,
    DEFAULT_PREVIEW_SIZE_CHARS, DEFAULT_RESULT_SIZE_CHARS, DEFAULT_TURN_BUDGET_CHARS, SpillConfig,
    SpillOutcome, Threshold, apply_spill_to_envelope, budget_for_context_window,
    enforce_turn_budget, generate_preview, head_tail_split, maybe_spill,
    maybe_spill_with_threshold, persisted_message, safe_result_filename, sha256_hex,
    truncate_head_tail, truncation_notice,
};
pub use terminal::{
    DEFAULT_TIMEOUT_SECS, FOREGROUND_MAX_TIMEOUT_SECS, TERMINAL_NAME, strip_ansi, terminal_handler,
    terminal_handler_with_processes, terminal_spec,
};
pub use video_analyze::{
    AUXILIARY_VIDEO_MODEL_ENV, VIDEO_ANALYZE_NAME, VIDEO_DOWNLOAD_ATTEMPTS,
    VIDEO_DOWNLOAD_TIMEOUT as VIDEO_ANALYZE_DOWNLOAD_TIMEOUT, VIDEO_MAX_BASE64_BYTES,
    VIDEO_MAX_DOWNLOAD_BYTES, VIDEO_MAX_REDIRECTS, VIDEO_SIZE_WARN_BYTES, VideoToolConfig,
    resolve_video_model, video_analyze_handler, video_analyze_spec, video_mime_for_extension,
};
pub use video_generate::{
    IMPLEMENTED_VIDEO_PROVIDERS, VIDEO_DOWNLOAD_TIMEOUT, VIDEO_GENERATE_NAME, VideoGenToolConfig,
    XAI_VIDEO_EDIT_NAME, XAI_VIDEO_EXTEND_NAME, video_generate_handler, video_generate_spec,
    video_generate_spec_for, xai_video_edit_handler, xai_video_edit_spec, xai_video_extend_handler,
    xai_video_extend_spec,
};
pub use vision_analyze::{
    AUXILIARY_VISION_MODEL_ENV, VISION_ANALYZE_NAME, VISION_DOWNLOAD_TIMEOUT,
    VISION_MAX_DOWNLOAD_BYTES, VisionToolConfig, resolve_vision_model, vision_analyze_handler,
    vision_analyze_spec,
};
pub use web_extract::{
    DEFAULT_EXTRACT_CHAR_LIMIT, EXTRACT_CHAR_LIMIT_CEILING, EXTRACT_CHAR_LIMIT_FLOOR,
    MAX_STORED_TEXT_CHARS, WEB_EXTRACT_MAX_BYTES, WEB_EXTRACT_MAX_REDIRECTS, WEB_EXTRACT_MAX_URLS,
    WEB_EXTRACT_NAME, WEB_EXTRACT_TIMEOUT, WebExtractConfig, web_extract_handler, web_extract_spec,
};
pub use web_search::{
    DEFAULT_WEB_SEARCH_LIMIT, MAX_WEB_SEARCH_LIMIT, MIN_WEB_SEARCH_LIMIT, WEB_SEARCH_NAME,
    web_search_handler, web_search_spec,
};
