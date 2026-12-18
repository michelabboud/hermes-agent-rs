//! hermes-installer — installer + packaging logic (Wave 5 W5-B).
//!
//! What this crate is: pure service-unit renderers, a signed-bundle
//! install flow over injected transport/verifier seams with an
//! atomic-ish rename swap and rollback, a deterministic bundle
//! manifest, zip-slip-safe extraction, and a cargo-dist workspace
//! config builder. Python references: the Tauri bootstrap
//! installer's download/stage/swap discipline
//! (`apps/bootstrap-installer/src-tauri`), `gateway.py`'s systemd
//! generator, `gateway_launchd.py`'s plist generator, and the
//! docker s6-overlay run scripts (see `docs/slices/24-*`).
//!
//! Hard constraints honored here:
//! - **No database is ever opened.** Install receipts are this
//!   crate's own JSON files in caller-provided paths; the crate
//!   has no sqlite dependency and no path to `~/.hermes`.
//! - **No literal port numbers.** Units reference the env file
//!   that carries `PORT_GATEWAY` / `PORT_DASHBOARD` /
//!   `PORT_TUI_WS` / `PORT_A2A`; a test asserts none of the reserved-range port literals
//!   literal appears in any rendered unit.
//!
//! Honest scope notes:
//! - Signature verification is a trait seam by default. Real
//!   Ed25519 strict verification ships behind the
//!   `ed25519-verify` feature (`ed25519-dalek` 3.0.0).
//! - The Windows SCM registration module is `cfg(windows)`-gated
//!   with a target-gated `windows` 0.101 dependency; the pure
//!   definition + launcher renderer are tested on every platform,
//!   but the SCM calls themselves are not compiled on Linux.
//! - Generating `dist-workspace.toml` is in scope; running
//!   `cargo dist` publishing is operator tooling, not done here.

pub mod dist;
pub mod error;
pub mod extract;
pub mod install;
pub mod managed;
pub mod manifest;
pub mod native_bundle;
pub mod release;
// systemd and launchd only exist on Unix; the module leans on Unix
// inode identity to refuse symlinks and swapped files.
#[cfg(unix)]
pub mod service_files;
// launchd LaunchAgents: leans on `service_files`, which is Unix-only.
#[cfg(unix)]
pub mod service_launchd;
pub mod service_manager;
// systemd user units: leans on `service_files`, which is Unix-only.
#[cfg(unix)]
pub mod service_systemd;
pub mod service_windows;
pub mod transport;
pub mod units;

#[cfg(windows)]
pub mod windows_scm;

pub use error::{InstallerError, InstallerResult};
pub use service_windows::{WindowsStatus, windows_status};
