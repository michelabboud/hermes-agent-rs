//! `hermes-lsp` — LSP service for the Hermes Rust port (Wave 4, W4-D).
//!
//! Two surfaces over one hand-rolled `Content-Length` framing layer
//! (the same pattern as the Wave 3 ACP crate; no framing dependency):
//!
//! - **Front**: [`server::LspServer`] is the editor-facing surface. It
//!   speaks LSP JSON-RPC to a client over generic async IO and answers
//!   `initialize`/`shutdown`/`exit`, tracks open documents, serves
//!   `textDocument/documentSymbol` from a local parse cache (labelled
//!   subset — see [`documents::local_document_symbols`]), and publishes
//!   `textDocument/publishDiagnostics` notifications to the client.
//! - **Back**: [`backend::BackendManager`] owns one spawned language
//!   server process (fixed argv from caller config; shell strings are
//!   rejected). It forwards hover/definition/references requests,
//!   replays open documents after a crash restart (bounded retries),
//!   and tolerates broken pipes. Diagnostics from the backend flow
//!   through [`diagnostics::DiagnosticsPipeline`], which debounces
//!   bursts and drops stale-version publishes before they reach the
//!   client.
//!
//! Latency contract (Python `agent/lsp` parity, sampled behaviours):
//! the front dispatch path never awaits the language server for
//! `initialize`, document lifecycle notifications, or
//! `documentSymbol`; the write-side inline budget in Python is 80 ms
//! and this crate keeps the same fast path by answering those locally
//! and spawning the backend in the background.
//!
//! Ownership: this crate opens no database file and binds no port.
//! The front surface is stdio-shaped generic IO; the backend is a
//! child process on pipes.
//!
//! Unsampled Python behaviours (server registry/install recipes,
//! trust gates, edit-check delta/deferred delivery rides, pull
//! diagnostics, incremental sync negotiation with arbitrary servers)
//! are listed as gaps in the crate-level Wave 4 evidence, not faked.

pub mod backend;
pub mod diagnostics;
pub mod documents;
pub mod framing;
pub mod install_catalog;
pub mod rpc;
pub mod server;
pub mod types;
