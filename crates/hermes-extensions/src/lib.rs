//! Extensions for the Hermes Rust port (Wave 4, package W4-C): MCP host,
//! wasm plugin sandbox, Python-plugin sidecar seam, and lifecycle hooks.
//!
//! Hard constraints honoured by construction:
//!
//! - **No databases.** This crate opens no DB file and owns no profile
//!   state; any foreign database name is refused by simply never being
//!   referenced or opened here.
//! - **No ports.** MCP is stdio only (fixed argv over piped stdio, and
//!   in-memory duplex in tests). No listener is ever bound and no port
//!   number is hardcoded; a future HTTP transport must use a
//!   kernel-assigned loopback port or a troll-leased component owned by
//!   another package.
//! - **Elicitation declines by default** (recorded, timeout-bounded) and
//!   **hooks deny by default** when unconsented. Nothing here blocks
//!   waiting for a human.
//! - **Plugin sandbox** runs caller-supplied wasm bytes under fuel and
//!   memory limits with a host-function allowlist; filesystem and network
//!   host functions do not exist unless a caller explicitly allows a
//!   provided one.
//!
//! Python semantics ported from `~/projects/hermes-agent` (`tools/mcp/*`,
//! `hermes_cli/plugins*.py`, `hermes_cli/lifecycle.py`,
//! `agent/shell_hooks.py`) and `docs/slices/13-mcp-plugins-hooks-extensions.md`.
//! Rust-idiomatic APIs: local traits (`McpSession`, `ToolSink`,
//! `ElicitationPolicy`, `ConsentGate`, `PluginProcess`) keep this crate
//! free of integrator wiring; the integrator binds them to
//! `hermes-contracts` shapes at merge time.

pub mod error;
pub mod hooks;
pub mod mcp;
pub mod sandbox;
pub mod sidecar;

pub use error::{ExtensionError, Result, TrapKind};
