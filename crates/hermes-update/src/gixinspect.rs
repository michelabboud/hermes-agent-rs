//! Read-only repository inspection via `gix` (no git CLI, no
//! writes): open the repo, read HEAD, and `git describe`-style
//! version naming.
//!
//! This is the check path from Python `update_cmd_check.py`
//! ("pure git read path, no checkout mutation") ported to the
//! `gix` crate: [`GixRepoInspector`] calls only read APIs
//! (`open`, `head_id`, `head_commit`, `describe().try_format()`)
//! and never mutates the repository. Mutating operations stay in
//! [`crate::gitcustody`] (CLI templates under the caller's lock),
//! preserving credential/filter fidelity for fetch/checkout.

use std::path::Path;

use crate::error::{UpdateError, UpdateResult};

/// Read-only repo inspection seam.
pub trait RepoInspector {
    /// Full hex id HEAD points at.
    fn head_oid(&self, repo: &Path) -> UpdateResult<String>;
    /// Describe-style name for HEAD (`v1.3.0`, `v1.3.0-2-gabc1234`),
    /// or `None` when no tag names this commit's history.
    fn describe_version(&self, repo: &Path) -> UpdateResult<Option<String>>;
}

/// In-memory inspector for tests and dry runs: fixed answers, no I/O.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticRepoInspector {
    pub head_oid: String,
    pub describe: Option<String>,
}

impl RepoInspector for StaticRepoInspector {
    fn head_oid(&self, _repo: &Path) -> UpdateResult<String> {
        Ok(self.head_oid.clone())
    }
    fn describe_version(&self, _repo: &Path) -> UpdateResult<Option<String>> {
        Ok(self.describe.clone())
    }
}

/// Real read-only inspector backed by `gix` 0.91.
#[derive(Debug, Default, Clone, Copy)]
pub struct GixRepoInspector;

impl GixRepoInspector {
    fn open(&self, repo: &Path) -> UpdateResult<gix::Repository> {
        gix::open(repo).map_err(|e| UpdateError::RepoInspect {
            path: repo.to_path_buf(),
            detail: format!("open: {e}"),
        })
    }
}

impl RepoInspector for GixRepoInspector {
    fn head_oid(&self, repo: &Path) -> UpdateResult<String> {
        let repository = self.open(repo)?;
        repository
            .head_id()
            .map(|id| id.to_string())
            .map_err(|e| UpdateError::RepoInspect {
                path: repo.to_path_buf(),
                detail: format!("head_id: {e}"),
            })
    }

    fn describe_version(&self, repo: &Path) -> UpdateResult<Option<String>> {
        let repository = self.open(repo)?;
        let commit = repository
            .head_commit()
            .map_err(|e| UpdateError::RepoInspect {
                path: repo.to_path_buf(),
                detail: format!("head_commit: {e}"),
            })?;
        let format = commit
            .describe()
            .try_format()
            .map_err(|e| UpdateError::RepoInspect {
                path: repo.to_path_buf(),
                detail: format!("describe: {e}"),
            })?;
        Ok(format.map(|f| f.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_inspector_returns_fixed_answers() {
        let inspector = StaticRepoInspector {
            head_oid: "deadbeef".into(),
            describe: Some("v1.3.0".into()),
        };
        assert_eq!(
            inspector.head_oid(Path::new("/anywhere")).expect("head"),
            "deadbeef"
        );
        assert_eq!(
            inspector
                .describe_version(Path::new("/anywhere"))
                .expect("describe"),
            Some("v1.3.0".to_string())
        );
    }

    #[test]
    fn gix_inspector_reads_tempdir_repo_created_by_git_cli() {
        // Build a real repo with the git CLI in a tempdir, then read
        // it back through gix only. Skip-with-reason when git absent.
        let git_ok = std::process::Command::new("git")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !git_ok {
            eprintln!("SKIP: git CLI not available for gix inspection test");
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let repo_path = dir.path();
        let run = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .args(args)
                .current_dir(repo_path)
                .output()
                .expect("git spawn");
            assert!(
                out.status.success(),
                "git {args:?}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            out
        };
        run(&["init", "-q"]);
        run(&["config", "user.email", "test@example.invalid"]);
        run(&["config", "user.name", "Update Test"]);
        std::fs::write(repo_path.join("file.txt"), "one\n").expect("seed");
        run(&["add", "."]);
        run(&["commit", "-qm", "one"]);
        run(&["tag", "-a", "v1.2.3", "-m", "release"]);
        let expected_head = String::from_utf8_lossy(&run(&["rev-parse", "HEAD"]).stdout)
            .trim()
            .to_owned();

        let inspector = GixRepoInspector;
        let head = inspector.head_oid(repo_path).expect("gix head_oid");
        assert_eq!(head, expected_head);
        assert_eq!(head.len(), 40, "full sha1 hex");
        let described = inspector.describe_version(repo_path).expect("gix describe");
        assert_eq!(described.as_deref(), Some("v1.2.3"));

        // One commit past the tag: describe gains distance + hash.
        std::fs::write(repo_path.join("file.txt"), "two\n").expect("second");
        run(&["add", "."]);
        run(&["commit", "-qm", "two"]);
        let described2 = inspector
            .describe_version(repo_path)
            .expect("gix describe 2");
        assert!(
            described2
                .as_deref()
                .is_some_and(|d| d.starts_with("v1.2.3-1-g")),
            "describe after extra commit: {described2:?}"
        );
    }

    #[test]
    fn gix_inspector_on_non_repo_is_typed_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let inspector = GixRepoInspector;
        let err = inspector
            .head_oid(dir.path())
            .expect_err("non-repo must err");
        assert!(matches!(err, UpdateError::RepoInspect { .. }), "{err:?}");
    }
}
