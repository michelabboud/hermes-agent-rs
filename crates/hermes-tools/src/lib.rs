//! Tools crate for the Hermes Rust port — Wave 1 skeleton.
//!
//! Implements [`hermes_contracts::ToolRegistry`] with Python's tool
//! pipeline order (coerce → unknown-tool error result → arg checks →
//! execute → `{content, is_error}` envelope; see `registry` module docs)
//! and exactly one real tool, `read_file` (`file_tools.py` read
//! semantics, host filesystem only). Registration is in-memory and
//! thread-safe; persistence-before-execute stays the caller's job via
//! `SessionPort` — this crate never touches a database.
//!
//! Schema choice: hand-written `serde_json::json!` schemas, not
//! `schemars`. Python tools declare raw schema dicts and the registry,
//! sanitizer and coercion layers all operate on those dicts; the
//! contracts `ToolSpec.parameters` is likewise a raw `Value`. A derive
//! would invent a second schema source for one tool and buy nothing
//! while arguments stay untyped JSON. Revisit when Wave 2 tools make
//! typed argument structs pay off.
//!
//! Dependencies are only what this skeleton uses: `tokio` for async file
//! I/O in `read_file`, `futures` for panic containment around handlers.
//! The matrix's `ignore`/`globset`/`regex` arrive with Wave 2's
//! `search_files`; including them now would be dead weight.

mod coerce;
mod file_read;
mod registry;

pub use coerce::coerce_tool_args;
pub use file_read::{
    DEFAULT_READ_LIMIT, FILE_READ_ALIAS, MAX_LINE_LENGTH, MAX_READ_CHARS, MAX_READ_LINES,
    READ_FILE_NAME, file_read_handler, read_file_spec,
};
pub use registry::{
    HandlerFuture, HermesToolRegistry, ToolHandler, execute_sequential, handler_fn,
};
