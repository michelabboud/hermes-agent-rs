//! hermes-update — self-update pipeline (Wave 5 W5-A).
//!
//! Everything lives in a caller-provided update directory and
//! owns only its own JSON files there (`receipts.jsonl`,
//! `latest.json`, `fleet.json`, the pending marker, the lock/pid
//! pair). Hard rules honored by construction:
//!
//! - **Database ownership (constraint 1):** this crate opens no
//!   database at all. Post-update maintenance is an injected trait
//!   applied only to a caller-provided `state.db` SNAPSHOT COPY
//!   inside a caller-provided work directory (see [`maintenance`]);
//!   live profile DBs are refused and never reached. Receipts are
//!   this crate's own JSON files. Nothing here touches `~/.hermes`.
//! - **Ports (constraint 2):** no servers, no listeners, no literal
//!   port numbers — service-unit concerns (W5-B) consume `PORT_*`
//!   env vars; this crate binds nothing.
//!
//! Surfaces:
//! - [`lock`]: `fd-lock` update lock (contention = typed error,
//!   stale-holder reporting, no unlink of the lock inode).
//! - [`receipt`]: receipt schema + append/atomic writes +
//!   torn-tolerant readers (partial last line reported, never panic).
//! - [`recovery`]: pending-marker handoff + boot recovery decision
//!   matrix (marker+no receipt → recover, marker+receipt →
//!   complete, no marker → noop).
//! - [`fleet`]: fleet registry JSON (add/touch/list, stale pruning).
//! - [`gitcustody`]: fixed-argv git templates behind [`gitcustody::GitRunner`]
//!   (fetch/checkout/describe/status; user args validated, no shell).
//! - [`gixinspect`]: read-only HEAD/describe via `gix` behind
//!   [`gixinspect::RepoInspector`], with a static fake for tests.
//! - [`bundle`]: ZIP extraction, zip-slip validation + size caps,
//!   two-pass (validate before any write), symlink rejection.
//! - [`maintenance`]: snapshot-copy guard + injected maintenance trait.
//! - [`version`]: version parsing/ordering + downgrade guard.
//!
//! Python refs: `hermes_cli/update_lock.py`, `update_receipt.py`,
//! `update_custody.py`, `update_handoff.py`, `_early_recovery.py`,
//! `update_cmd_zip.py`, `update_cmd_maint.py`,
//! `update_downgrade_guard.py` (see `docs/slices/17-gap-update-pipeline.md`).

pub mod bundle;
pub mod durable;
pub mod error;
pub mod fleet;
pub mod gitcustody;
pub mod gixinspect;
pub mod lock;
pub mod maintenance;
pub mod receipt;
pub mod recovery;
pub mod selfupdate;
pub mod version;

pub use error::{FORBIDDEN_DB_NAMES, UpdateError, UpdateResult};

use std::path::{Path, PathBuf};

/// Facade over one validated update directory.
#[derive(Debug, Clone)]
pub struct UpdateDir {
    root: PathBuf,
}

impl UpdateDir {
    /// Validate + create `root` as the update directory. Refuses
    /// when any path component names a sibling-owned database
    /// (`state.db` and friends — constraint 1), or when `root`
    /// exists as a non-directory.
    pub fn new(root: impl Into<PathBuf>) -> UpdateResult<Self> {
        let root = root.into();
        for component in root.components() {
            let name = component.as_os_str().to_string_lossy().into_owned();
            if FORBIDDEN_DB_NAMES.contains(&name.as_str()) {
                return Err(UpdateError::ForbiddenDbName { path: root, name });
            }
        }
        if root.exists() && !root.is_dir() {
            return Err(UpdateError::InvalidDir {
                path: root,
                reason: "update dir exists and is not a directory".into(),
            });
        }
        std::fs::create_dir_all(&root).map_err(|e| UpdateError::io(root.clone(), e))?;
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Acquire the update lock for this directory.
    pub fn lock(&self) -> UpdateResult<lock::UpdateLock> {
        lock::UpdateLock::acquire(&self.root)
    }

    /// Lock probe without acquiring.
    pub fn probe_lock(&self) -> lock::LockProbe {
        lock::probe_lock(&self.root)
    }

    /// Receipt store rooted here.
    pub fn receipts(&self) -> receipt::ReceiptStore {
        receipt::ReceiptStore::new(&self.root)
    }

    /// Handoff marker / recovery assessment for this directory.
    pub fn handoff(&self) -> recovery::Handoff {
        recovery::Handoff::new(&self.root)
    }

    /// Boot-time recovery decision for this directory.
    pub fn assess_recovery(&self) -> recovery::RecoveryDecision {
        self.handoff().assess()
    }

    /// Fleet registry in this directory.
    pub fn fleet(&self) -> fleet::FleetRegistry {
        fleet::FleetRegistry::in_dir(&self.root)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_dir_accepts_own_directory_and_exposes_stores() {
        let dir = tempfile::tempdir().expect("tempdir");
        let update = UpdateDir::new(dir.path().join("update")).expect("update dir");
        assert!(update.root().is_dir());
        let _lock = update.lock().expect("lock via dir");
        assert!(update.probe_lock().active);
        assert_eq!(
            update.receipts().history_path(),
            update.root().join(receipt::RECEIPTS_FILENAME)
        );
        assert_eq!(update.assess_recovery(), recovery::RecoveryDecision::Noop);
        assert!(update.fleet().list().expect("fleet").is_empty());
    }

    #[test]
    fn update_dir_refuses_foreign_db_names() {
        let dir = tempfile::tempdir().expect("tempdir");
        for name in [
            "state.db",
            "credentials.db",
            "cron.db",
            "metrics.db",
            "kanban.db",
        ] {
            let err = UpdateDir::new(dir.path().join(name)).expect_err("foreign db refused");
            assert!(
                matches!(err, UpdateError::ForbiddenDbName { .. }),
                "{name}: {err:?}"
            );
            let err =
                UpdateDir::new(dir.path().join(name).join("update")).expect_err("nested refused");
            assert!(
                matches!(err, UpdateError::ForbiddenDbName { .. }),
                "{name} nested: {err:?}"
            );
        }
    }

    #[test]
    fn update_dir_refuses_existing_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file = dir.path().join("a-file");
        std::fs::write(&file, "x").expect("seed file");
        let err = UpdateDir::new(&file).expect_err("file refused");
        assert!(matches!(err, UpdateError::InvalidDir { .. }), "{err:?}");
    }

    #[test]
    fn end_to_end_marker_receipt_fleet_flow() {
        // The W5-A story in one directory: lock, arm marker, record
        // begun + finished receipts, fleet add/touch, complete.
        let dir = tempfile::tempdir().expect("tempdir");
        let update = UpdateDir::new(dir.path().join("update")).expect("dir");
        let _lock = update.lock().expect("lock");
        let handoff = update.handoff();
        handoff
            .write_marker(&recovery::PendingMarker {
                pid: std::process::id(),
                started_at: "2026-12-10T01:00:00Z".into(),
                from_version: "1.2.3".into(),
                to_version: "1.3.0".into(),
            })
            .expect("arm marker");
        assert!(matches!(
            update.assess_recovery(),
            recovery::RecoveryDecision::Recover { .. }
        ));
        let mut done = receipt::Receipt::begun("1.2.3", "1.3.0", "2026-12-10T01:00:00Z");
        done.phase_results.push(receipt::PhaseResult::new(
            "checkout",
            receipt::PhaseStatus::Succeeded,
        ));
        done.finished_at = Some("2026-12-10T01:05:00Z".into());
        update.receipts().record(&done).expect("record receipt");
        assert_eq!(
            update.assess_recovery(),
            recovery::RecoveryDecision::Complete
        );
        handoff.clear_marker().expect("clear marker");
        update
            .fleet()
            .add(fleet::FleetInstance {
                id: "main".into(),
                home_path: dir.path().join("home"),
                version: "1.3.0".into(),
                last_seen_unix: 100,
            })
            .expect("fleet add");
        assert!(update.fleet().touch("main", 200).expect("touch"));
        let listed = update.fleet().list().expect("list");
        assert_eq!(listed[0].version, "1.3.0");
        assert_eq!(listed[0].last_seen_unix, 200);
    }
}
