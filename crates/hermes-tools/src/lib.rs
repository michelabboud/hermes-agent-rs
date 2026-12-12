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
//!   only — no PTY, no background tracking (later wave).
//! - Tool-search catalog (`catalog`): BM25 search/describe/listing
//!   helpers over registered definitions; the bridge wire tools are
//!   not registered yet.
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

mod catalog;
mod coerce;
mod executor;
mod file_read;
mod file_write;
mod registry;
mod search;
mod skills_manage;
mod skills_view;
mod spill;
mod terminal;

pub use catalog::{
    BRIDGE_TOOL_NAMES, CATALOG_SUMMARY_MAX_CHARS, CHARS_PER_TOKEN as CATALOG_CHARS_PER_TOKEN,
    CatalogEntry, TOOL_CALL_NAME, TOOL_DESCRIBE_NAME, TOOL_SEARCH_NAME, build_catalog,
    build_catalog_listing, describe_entry, required_term_coverage, search_catalog,
    search_catalog_scored, short_desc, tokenize,
};
pub use coerce::coerce_tool_args;
pub use executor::{
    DEFAULT_PER_CALL_TIMEOUT, ExecutorOptions, MAX_PARALLEL, NEVER_PARALLEL_TOOLS, Segment,
    execute_concurrent, execute_concurrent_with_limit, execute_segmented, plan_segments,
    run_concurrent, run_sequential,
};
pub use file_read::{
    DEFAULT_READ_LIMIT, FILE_READ_ALIAS, MAX_LINE_LENGTH, MAX_READ_CHARS, MAX_READ_LINES,
    READ_FILE_NAME, file_read_handler, read_file_spec,
};
pub use file_write::{
    PATCH_NAME, WRITE_FILE_NAME, file_patch_handler, file_patch_spec, file_write_handler,
    file_write_spec, unified_diff,
};
pub use registry::{
    HandlerFuture, HermesToolRegistry, RegistrationOptions, ToolHandler, execute_sequential,
    handler_fn, tool_result_is_error,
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
    terminal_spec,
};
