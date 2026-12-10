//! Post-update maintenance seam (hard constraint 1).
//!
//! Python's `_run_post_update_maintenance` verifies/restores the
//! live `state.db` from a pre-update snapshot. In the Rust port
//! this crate NEVER opens any `state.db` — live or otherwise. The
//! caller (integrator/deploy layer) copies the Rust-owned
//! `state.db` into its own temp/work directory and hands this
//! crate that SNAPSHOT COPY path; maintenance itself is an
//! injected [`PostUpdateMaintenance`] trait impl (e.g. backed by
//! `hermes-store`'s read-only snapshot door in the integrating
//! binary, not here).
//!
//! [`validate_snapshot_copy`] makes the seam safe by construction:
//! the path must canonicalize under the caller-provided work root,
//! must be named `state.db`, and must not sit under the live
//! profile home (`~/.hermes` by default, or a caller-supplied
//! forbidden root). A refused path never reaches the trait impl.

use std::path::{Path, PathBuf};

use crate::error::{UpdateError, UpdateResult};

/// What a maintenance run reports back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaintenanceReport {
    pub detail: String,
}

/// Injected post-update maintenance, applied to a snapshot copy.
pub trait PostUpdateMaintenance {
    fn run(&self, snapshot_copy: &Path) -> UpdateResult<MaintenanceReport>;
}

/// The live Hermes home that must never be touched (`$HOME/.hermes`).
pub fn live_hermes_home() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    if home.is_empty() {
        return None;
    }
    Some(PathBuf::from(home).join(".hermes"))
}

/// Validate that `snapshot` is a disposable copy inside `work_root`
/// and not a live database. Returns the canonical snapshot path.
///
/// Checks, in order: work root canonicalizes; snapshot exists and
/// canonicalizes under the work root; file name is exactly
/// `state.db`; snapshot is not under `forbidden_root` (when given
/// and canonicalizable) — the live profile home.
pub fn validate_snapshot_copy(
    snapshot: &Path,
    work_root: &Path,
    forbidden_root: Option<&Path>,
) -> UpdateResult<PathBuf> {
    let canon_work = std::fs::canonicalize(work_root).map_err(|_| UpdateError::OutsideWorkDir {
        path: snapshot.to_path_buf(),
        work_root: work_root.to_path_buf(),
    })?;
    if !snapshot.is_file() {
        return Err(UpdateError::SnapshotMissing {
            path: snapshot.to_path_buf(),
        });
    }
    let canon =
        std::fs::canonicalize(snapshot).map_err(|e| UpdateError::io(snapshot.to_path_buf(), e))?;
    if !canon.starts_with(&canon_work) {
        return Err(UpdateError::OutsideWorkDir {
            path: snapshot.to_path_buf(),
            work_root: work_root.to_path_buf(),
        });
    }
    if canon.file_name().is_none_or(|n| n != "state.db") {
        return Err(UpdateError::NotSnapshotName {
            path: snapshot.to_path_buf(),
        });
    }
    if let Some(forbidden) = forbidden_root
        && let Ok(canon_forbidden) = std::fs::canonicalize(forbidden)
        && canon.starts_with(&canon_forbidden)
    {
        return Err(UpdateError::LiveDbRefused {
            path: snapshot.to_path_buf(),
            root: forbidden.to_path_buf(),
        });
    }
    Ok(canon)
}

/// Validate then run injected maintenance against the snapshot copy.
pub fn run_post_update_maintenance<M: PostUpdateMaintenance>(
    maintenance: &M,
    work_root: &Path,
    snapshot: &Path,
    forbidden_root: Option<&Path>,
) -> UpdateResult<MaintenanceReport> {
    let canon = validate_snapshot_copy(snapshot, work_root, forbidden_root)?;
    maintenance.run(&canon)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[derive(Debug, Default)]
    struct RecordingMaintenance {
        seen: RefCell<Vec<PathBuf>>,
        fail: bool,
    }

    impl PostUpdateMaintenance for RecordingMaintenance {
        fn run(&self, snapshot_copy: &Path) -> UpdateResult<MaintenanceReport> {
            self.seen.borrow_mut().push(snapshot_copy.to_path_buf());
            if self.fail {
                return Err(UpdateError::Maintenance {
                    path: snapshot_copy.to_path_buf(),
                    detail: "injected failure".into(),
                });
            }
            Ok(MaintenanceReport {
                detail: "verified snapshot copy".into(),
            })
        }
    }

    fn work_snapshot(dir: &Path) -> PathBuf {
        let work = dir.join("work");
        std::fs::create_dir_all(&work).expect("work dir");
        let snap = work.join("state.db");
        std::fs::write(&snap, b"throwaway sqlite bytes").expect("seed snapshot");
        snap
    }

    #[test]
    fn snapshot_copy_inside_work_root_reaches_maintenance() {
        let dir = tempfile::tempdir().expect("tempdir");
        let snap = work_snapshot(dir.path());
        let work = dir.path().join("work");
        let fake = RecordingMaintenance::default();
        let report =
            run_post_update_maintenance(&fake, &work, &snap, Some(&dir.path().join(".hermes")))
                .expect("run maintenance");
        assert_eq!(report.detail, "verified snapshot copy");
        let seen = fake.seen.borrow();
        assert_eq!(seen.len(), 1);
        assert!(seen[0].starts_with(std::fs::canonicalize(&work).expect("canon work")));
    }

    #[test]
    fn live_profile_db_is_refused_and_never_reaches_trait() {
        let dir = tempfile::tempdir().expect("tempdir");
        // A fake live home inside the work root's parent: snapshot
        // path that IS under the forbidden root must be refused
        // even though it is also under the work root.
        let live_home = dir.path().join(".hermes");
        std::fs::create_dir_all(&live_home).expect("live home");
        let live_db = live_home.join("state.db");
        std::fs::write(&live_db, b"live").expect("seed live db");
        let fake = RecordingMaintenance::default();
        let err = run_post_update_maintenance(&fake, dir.path(), &live_db, Some(&live_home))
            .expect_err("live db must be refused");
        assert!(matches!(err, UpdateError::LiveDbRefused { .. }), "{err:?}");
        assert!(fake.seen.borrow().is_empty(), "trait impl never invoked");
    }

    #[test]
    fn outside_work_root_and_wrong_name_and_missing_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let work = dir.path().join("work");
        std::fs::create_dir_all(&work).expect("work");
        let outside = dir.path().join("state.db");
        std::fs::write(&outside, b"x").expect("seed outside");
        let err = validate_snapshot_copy(&outside, &work, None).expect_err("outside");
        assert!(matches!(err, UpdateError::OutsideWorkDir { .. }), "{err:?}");

        let wrong_name = work.join("other.db");
        std::fs::write(&wrong_name, b"x").expect("seed wrong name");
        let err = validate_snapshot_copy(&wrong_name, &work, None).expect_err("wrong name");
        assert!(
            matches!(err, UpdateError::NotSnapshotName { .. }),
            "{err:?}"
        );

        let missing = work.join("state.db");
        let err = validate_snapshot_copy(&missing, &work, None).expect_err("missing");
        assert!(
            matches!(err, UpdateError::SnapshotMissing { .. }),
            "{err:?}"
        );

        let no_work = dir.path().join("absent-work");
        let err = validate_snapshot_copy(&outside, &no_work, None).expect_err("no work root");
        assert!(matches!(err, UpdateError::OutsideWorkDir { .. }), "{err:?}");
    }

    #[test]
    fn maintenance_failure_propagates_as_typed_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let snap = work_snapshot(dir.path());
        let fake = RecordingMaintenance {
            fail: true,
            ..Default::default()
        };
        let err = run_post_update_maintenance(&fake, &dir.path().join("work"), &snap, None)
            .expect_err("injected failure must surface");
        assert!(matches!(err, UpdateError::Maintenance { .. }), "{err:?}");
        assert_eq!(fake.seen.borrow().len(), 1);
    }
}
