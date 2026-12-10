//! Repo CI tooling for the Hermes Rust port (Wave 5, W5-E).
//!
//! Four pieces, each a pure function over caller-provided inputs
//! (paths, structs, fixture directories) — this crate never
//! resolves a profile home, never opens a database file as
//! SQLite, and binds no port:
//!
//! - [`classify`]: changed-file classification. Maps a diff's
//!   paths to affected crates (with transitive dependents) and
//!   test shards; root-manifest and `.github/` changes select
//!   everything, docs-only diffs select nothing, unknown paths
//!   fail open to everything.
//! - [`nextest_config`], [`deny_config`], [`audit_config`]:
//!   builders that render the repo's tool configuration files
//!   as stable strings. Golden copies for the integrator live
//!   in this crate's `fixtures/` directory.
//! - [`wal_guard`]: `assert_db_layout` verifies, by reading
//!   header bytes only, that every `*.db`
//!   under a directory is WAL-mode and at an expected own-home
//!   location. Point it at profile homes or snapshot copies in
//!   temp/work dirs; it never opens SQLite.
//! - [`guards`]: repo guard scans as library functions —
//!   hardcoded port-literal scan and license-uniformity check
//!   over caller-provided directories.

pub mod audit_config;
pub mod classify;
pub mod deny_config;
pub mod error;
pub mod guards;
pub mod nextest_config;
pub mod wal_guard;

mod toml_util;

pub use audit_config::{AuditConfig, default_audit_config, render_audit_config};
pub use classify::{Classification, ClassifierConfig, CrateInfo, classify};
pub use deny_config::{AdvisoryIgnore, DenyConfig, default_deny_config, render_deny_config};
pub use error::{CiError, CiResult};
pub use guards::{
    EXPECTED_LICENSE, LicenseFinding, PortFinding, check_license_uniformity, scan_port_literals,
};
pub use nextest_config::{NextestConfig, default_nextest_config, render_nextest_config};
pub use wal_guard::{
    CheckedDb, DbHeader, DbLayoutReport, WalAssertError, WalViolation, assert_db_layout,
    expected_owner, parse_header,
};
