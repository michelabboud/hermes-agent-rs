//! `hermes-store`: sole owner of the Rust profile `state.db` (Wave 0).
//!
//! Wave 0 freezes the contracts and the holder skeleton only:
//!
//! - [`schema`]: the SCHEMA35 DDL frozen byte-faithfully from the Python
//!   store (`SCHEMA_SQL` plus the deferred/FTS/revision DDL an open applies).
//! - [`StoreHolder::open_own_db`]: opens *only* a caller-supplied owned path
//!   (tests use throwaway `tempfile::TempDir` databases), WAL +
//!   `foreign_keys=ON` + `busy_timeout=1000`, SCHEMA35 applied under
//!   `BEGIN IMMEDIATE`, schema-version stamping as in Python, one writer
//!   connection behind a mutex plus an `fd-lock` single-writer sidecar lock.
//! - [`SessionRepo`] / [`MessageRepo`] / [`LineageRepo`]: repository trait
//!   declarations with no implementations yet (Wave 1, `W1-A`).
//!
//! No repository verbs, column reconciliation, data migrations, read pool,
//! or OFD guard yet — see each module's Wave 1 notes.

pub mod holder;
pub mod repo;
pub mod schema;

mod error;

pub use error::{StoreError, StoreResult};
pub use holder::StoreHolder;
pub use repo::{LineageRepo, MessageRepo, SessionRepo};
