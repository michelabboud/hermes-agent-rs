//! `hermes-store`: sole owner of the Rust profile `state.db`.
//!
//! Wave 1 (`W1-A`) implements the store core on the Wave 0 skeleton:
//!
//! - [`schema`]: the SCHEMA35 DDL frozen byte-faithfully from the Python
//!   store (`SCHEMA_SQL` plus the deferred/FTS/revision DDL an open applies).
//! - [`StoreHolder::open_own_db`]: opens *only* a caller-supplied owned path
//!   (tests use throwaway `tempfile::TempDir` databases), WAL +
//!   `foreign_keys=ON` + `busy_timeout=1000`, SCHEMA35 applied under
//!   `BEGIN IMMEDIATE` with jittered lock-patience retry, in Python
//!   `_init_schema` order — declarative DDL, [`reconcile`] column
//!   reconciliation and PK heals, then deferred indexes — with
//!   schema-version stamping as in Python.
//! - [`SessionRepo`] / [`MessageRepo`] / [`LineageRepo`] on the holder,
//!   plus the async [`hermes_contracts::SessionPort`] implementation:
//!   create-or-return `ensure_session` (keep-existing upsert),
//!   atomic all-or-nothing `append_messages` batches (a refused batch
//!   lands nothing, so the caller can divert it, as Python's flush
//!   diverts to its transcript rescue), and transcript-order
//!   `load_messages`.
//! - [`StoreHolder::search_messages`]: current-layout `messages_fts`
//!   word-index search with Python's query sanitizer and shared
//!   filter predicates.
//! - [`ReadOnlyStore::open_read_only`]: the never-create reader door
//!   (`mode=ro`, errors when the file is absent).
//! - [`state_meta`]: the `hermes_goals::StateMetaStore` adapter over
//!   the `state_meta` table (atomic raw-text CAS via `run_write`),
//!   implemented for [`StoreHolder`], plus the cloneable [`state_meta::StateMetaHolder`] newtype for `GoalStore` call sites.
//!
//! Deferred past Wave 1 (documented at each site): the version-gated
//! data-migration ladder's row backfills, FTS rebuild/stale-detach and
//! legacy-FTS layout handling, trigram/LIKE search routes, hit context
//! windows, the bounded read pool and OFD WAL guard, session
//! parent-metadata inheritance and turn-lease write guards,
//! transcript repair/dedupe, and display-identity hashing.

pub mod auth_store;
pub mod holder;
pub mod portability;
pub mod read_only;
pub mod reconcile;
pub mod repo;
pub mod schema;
pub mod search;
pub mod state_meta;

mod conversation;
mod coordination;
mod error;
mod file_access;
mod readiness;

#[cfg(all(test, unix))]
mod shared_tests;

/// The connection type lent to [`StoreHolder::with_connection`] and
/// [`StoreHolder::write_transaction`] callbacks.
pub use rusqlite::Connection;

pub use conversation::{
    ConversationClaim, ConversationVersion, DeletedConversations, GoalDriverClaim,
    delete_conversation,
};
pub use coordination::{StoreLockState, StoreMaintenanceGuard, probe_store_lock};
pub use error::{StoreError, StoreResult};
pub use holder::{StoreHolder, WritePatience, guard_owned_db_path};
pub use portability::{
    ExportReport, ForeignImportOutcome, ForeignParseReport, ForeignSession, ForeignTurn,
    ImportReport, PortabilityError, PortabilityResult, WriterLease,
};
pub use read_only::{ReadOnlyStore, SessionSummary, TranscriptRow};
pub use repo::{LineageRepo, MessageRepo, SessionRepo};
pub use search::{MAX_SEARCH_QUERY_CHARS, MessageSearchFilter, MessageSearchHit, SearchSort};
