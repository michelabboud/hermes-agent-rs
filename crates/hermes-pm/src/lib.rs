//! hermes-pm — project/package manager facade (Wave 4 W4-H).
//!
//! Own-directory facts only: everything lives under a
//! caller-provided pm home directory (facts JSONL, generations,
//! leases, selection, declined ledger). This crate owns **no
//! database** and refuses pm-home paths naming a sibling
//! component's DB (`state.db`, `credentials.db`, `cron.db`,
//! `metrics.db`) — hard constraint 1. It binds no ports and
//! hardcodes none — hard constraint 2 (stdio/process surface
//! only).
//!
//! Surfaces:
//! - [`facts`]: append + read-back fact records with
//!   fsync-before-ack durable writes; torn tail tolerated/reported.
//! - [`lock`]: per-home flock serializing mutations, with pid
//!   liveness / stale reporting (the Python `lock_fd` contract on
//!   the hermes-daemon fd-lock pattern).
//! - [`uv`]: fixed-template `uv` argv builders + runner (no shell,
//!   no free-form args; injected shapes are typed errors).
//! - [`generations`]: generation begin/publish/select, per-
//!   generation leases, keep-N GC of unleased generations.
//! - [`extras`]: extras catalog (Python ANCHORS ∪ pyproject
//!   optional-dependencies), platform gates, declined ledger, and
//!   the install-extras operation modeled last as ordered steps
//!   with per-step reporting.
//!
//! Known seams/gaps are labeled in [`extras`] (anchor probe) and
//! [`uv`] (no per-stage timeouts, no cache-recovery retries);
//! see the crate's integration notes for the full list.

pub mod durable;
pub mod error;
pub mod extras;
pub mod facts;
pub mod generations;
pub mod lock;
pub mod uv;

pub use error::{PmError, PmResult};

use std::path::{Path, PathBuf};

use error::FORBIDDEN_DB_NAMES;

/// A validated pm home directory. Construction refuses foreign
/// database names anywhere in the path and non-directory paths,
/// then creates the directory tree root.
#[derive(Debug, Clone)]
pub struct PmHome {
    root: PathBuf,
}

impl PmHome {
    /// Validate + create `root` as the pm home. Refuses when any
    /// path component is a sibling-owned DB file name, or when
    /// `root` exists as a non-directory.
    pub fn new(root: impl Into<PathBuf>) -> PmResult<Self> {
        let root = root.into();
        for component in root.components() {
            let name = component.as_os_str().to_string_lossy();
            if FORBIDDEN_DB_NAMES.contains(&name.as_ref()) {
                return Err(PmError::ForbiddenDbName { path: root });
            }
        }
        if root.exists() && !root.is_dir() {
            return Err(PmError::InvalidHome {
                path: root.clone(),
                reason: "pm home exists and is not a directory".into(),
            });
        }
        std::fs::create_dir_all(&root).map_err(|e| PmError::io(root.clone(), e))?;
        Ok(Self { root })
    }

    /// Root path.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Facts store rooted here.
    pub fn facts(&self) -> facts::FactsStore {
        facts::FactsStore::new(&self.root)
    }

    /// Generations root.
    pub fn generations_dir(&self) -> PathBuf {
        generations::generations_dir(&self.root)
    }

    /// Leases root.
    pub fn leases_dir(&self) -> PathBuf {
        generations::leases_dir(&self.root)
    }

    /// Acquire the pm lock for this home.
    pub fn lock(&self) -> PmResult<lock::PmLock> {
        lock::PmLock::acquire(&self.root)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pm_home_accepts_own_directory() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = PmHome::new(dir.path().join("pm")).expect("pm home");
        assert!(home.root().is_dir());
        assert_eq!(home.facts().path(), home.root().join("facts.jsonl"));
        let _lock = home.lock().expect("lock via home");
    }

    #[test]
    fn pm_home_refuses_foreign_db_names() {
        let dir = tempfile::tempdir().expect("tempdir");
        for name in ["state.db", "credentials.db", "cron.db", "metrics.db"] {
            let err = PmHome::new(dir.path().join(name)).expect_err("foreign db refused");
            assert!(
                matches!(err, PmError::ForbiddenDbName { .. }),
                "{name}: {err:?}"
            );
            // Also refused as an interior component.
            let err = PmHome::new(dir.path().join(name).join("pm")).expect_err("nested refused");
            assert!(
                matches!(err, PmError::ForbiddenDbName { .. }),
                "{name} nested: {err:?}"
            );
        }
    }

    #[test]
    fn pm_home_refuses_existing_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file = dir.path().join("a-file");
        std::fs::write(&file, "x").expect("seed file");
        let err = PmHome::new(&file).expect_err("file refused");
        assert!(matches!(err, PmError::InvalidHome { .. }), "{err:?}");
    }
}
