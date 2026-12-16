//! Self-update: remote checkpoint-tag check and the apply pipeline
//! (clone/fetch tag -> `cargo build` -> atomic binary replace).
//!
//! Update source: this repo's GitHub remote (`checkpoint/<version>`
//! tags are the only release tags). The remote check runs a
//! fixed-argv `git ls-remote` through the [`GitRunner`] seam (see
//! [`crate::gitcustody`]); tests inject a fake runner and never touch
//! the network. The apply pipeline adds an injected
//! [`CommandRunner`] seam for `git clone` / `cargo build`, holds the
//! [`crate::lock`] update lock throughout, and appends a receipt via
//! [`crate::receipt`] on success and on failure. The built binary is
//! renamed over the target only after a successful build (temp copy
//! in the target's directory + rename), so a failed build leaves the
//! running binary untouched.
//!
//! The update directory (`<home>/update`) holds only this crate's own
//! JSON files plus the `checkout/` build tree. Nothing here opens a
//! database or binds a port.

use std::cmp::Ordering;
use std::path::{Path, PathBuf};

use crate::durable::now_iso8601;
use crate::error::{UpdateError, UpdateResult};
use crate::gitcustody::{GitRunner, validate_remote_target};
use crate::receipt::{PhaseResult, PhaseStatus, Receipt, RollbackInfo};
use crate::version::Version;

/// Default update source: this repo's GitHub remote over SSH (the
/// configured `origin`). Override with `HERMES_UPDATE_REMOTE`.
pub const DEFAULT_REMOTE_URL: &str = "git@github.com:michelabboud/hermes-agent-rs.git";
/// Environment override for the update remote (URL or local path).
pub const REMOTE_URL_ENV: &str = "HERMES_UPDATE_REMOTE";
/// Environment carrying the dashboard action id into a spawned run.
pub const ACTION_ID_ENV: &str = "HERMES_ACTION_ID";
/// Tag prefix of every release tag (`checkpoint/0.16.1`, ...).
pub const CHECKPOINT_PREFIX: &str = "checkpoint/";
/// `ls-remote` pattern listing every checkpoint tag.
pub const CHECKPOINT_PATTERN: &str = "refs/tags/checkpoint/*";
/// Ref prefix stripped from `ls-remote` output lines.
const TAG_REF_PREFIX: &str = "refs/tags/";

/// Workspace version from the root `VERSION` file, trimmed. This is
/// the running build's notion of "current version" for update
/// checks (crate `CARGO_PKG_VERSION`s are all `0.1.0`).
pub fn workspace_version() -> String {
    include_str!("../../../VERSION").trim().to_owned()
}

/// Effective update remote: `HERMES_UPDATE_REMOTE` when set and
/// non-blank, else [`DEFAULT_REMOTE_URL`].
pub fn remote_url() -> String {
    match std::env::var(REMOTE_URL_ENV) {
        Ok(value) if !value.trim().is_empty() => value.trim().to_owned(),
        _ => DEFAULT_REMOTE_URL.to_owned(),
    }
}

/// One remote `checkpoint/<version>` tag.
#[derive(Debug, Clone, PartialEq)]
pub struct RemoteTag {
    /// Full tag name, e.g. `checkpoint/0.17.0`.
    pub tag: String,
    /// Parsed version (`0.17.0`).
    pub version: Version,
    /// Object id from the `ls-remote` line (peeled line preferred
    /// when both are present).
    pub sha: String,
}

impl RemoteTag {
    /// Version string without the `checkpoint/` prefix.
    pub fn version_str(&self) -> String {
        self.tag
            .strip_prefix(CHECKPOINT_PREFIX)
            .unwrap_or(&self.tag)
            .to_owned()
    }
}

/// Parse `git ls-remote` output into checkpoint tags, sorted by
/// version ascending. Peeled annotated-tag lines (`^{}`) merge into
/// their base tag (their sha wins). Non-checkpoint refs and tags
/// whose suffix is not a valid version are skipped, never fatal.
pub fn parse_ls_remote_tags(output: &str) -> Vec<RemoteTag> {
    let mut tags: Vec<RemoteTag> = Vec::new();
    for line in output.lines() {
        let Some((sha, reference)) = line.trim().split_once(char::is_whitespace) else {
            continue;
        };
        let reference = reference.trim();
        let Some(rest) = reference.strip_prefix(TAG_REF_PREFIX) else {
            continue;
        };
        let (name, peeled) = match rest.strip_suffix("^{}") {
            Some(base) => (base, true),
            None => (rest, false),
        };
        let Some(version_text) = name.strip_prefix(CHECKPOINT_PREFIX) else {
            continue;
        };
        let Ok(version) = Version::parse(version_text) else {
            continue;
        };
        if let Some(existing) = tags.iter_mut().find(|t| t.tag == name) {
            if peeled {
                existing.sha = sha.to_owned();
            }
            continue;
        }
        tags.push(RemoteTag {
            tag: name.to_owned(),
            version,
            sha: sha.to_owned(),
        });
    }
    tags.sort_by(|a, b| a.version.cmp(&b.version).then_with(|| a.tag.cmp(&b.tag)));
    tags
}

/// Highest-version tag in a parsed list, if any.
pub fn pick_latest(tags: &[RemoteTag]) -> Option<RemoteTag> {
    tags.iter()
        .max_by(|a, b| a.version.cmp(&b.version))
        .cloned()
}

/// Count of tags strictly newer than `current` (tag-count semantics:
/// the SPA displays the number as "behind"; it is not a commit count).
pub fn behind_count(current: &Version, tags: &[RemoteTag]) -> usize {
    tags.iter().filter(|t| t.version > *current).count()
}

/// Result of a remote update check.
#[derive(Debug, Clone, PartialEq)]
pub struct UpdateCheck {
    pub current_version: String,
    pub latest: Option<RemoteTag>,
    /// Newer-tag count, or `None` when unreachable is reported by
    /// the caller (this struct is only built on a successful listing).
    pub behind: usize,
    pub update_available: bool,
    /// Current build is strictly newer than every remote tag.
    pub ahead_of_release: bool,
}

/// List remote checkpoint tags through the [`GitRunner`] seam.
pub fn list_remote_tags(remote: &str, runner: &dyn GitRunner) -> UpdateResult<Vec<RemoteTag>> {
    let output = runner.ls_remote(remote, CHECKPOINT_PATTERN)?;
    Ok(parse_ls_remote_tags(&output))
}

/// Remote check: list tags, pick the highest version, compare with
/// `current_version`. Errors when the listing fails or either
/// version is malformed. Downgrades are reported, never offered:
/// `update_available` is true only when the latest tag is strictly
/// newer than current.
pub fn check_for_update(
    current_version: &str,
    remote: &str,
    runner: &dyn GitRunner,
) -> UpdateResult<UpdateCheck> {
    let current = Version::parse(current_version)?;
    let tags = list_remote_tags(remote, runner)?;
    let behind = behind_count(&current, &tags);
    let latest = pick_latest(&tags);
    let (update_available, ahead_of_release) = match &latest {
        Some(tag) => (tag.version > current, tag.version < current),
        None => (false, false),
    };
    Ok(UpdateCheck {
        current_version: current_version.trim().to_owned(),
        latest,
        behind,
        update_available,
        ahead_of_release,
    })
}

/// Honest "can this install update itself": an update source is
/// configured and the target exists as a regular file (the atomic
/// rename replaces it in place).
pub fn can_apply(remote: &str, target_binary: &Path) -> bool {
    !remote.trim().is_empty()
        && validate_remote_target(remote).is_ok()
        && existing_binary_path(target_binary).is_some()
}

/// The binary path that currently exists on disk. After an atomic
/// replace, a still-running process reports its exe with a
/// ` (deleted)` suffix (Linux /proc); the replacement file at the
/// unsuffixed path is the apply target.
fn existing_binary_path(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        return Some(path.to_path_buf());
    }
    let text = path.to_string_lossy();
    let stripped = text.strip_suffix(" (deleted)")?;
    let candidate = Path::new(stripped);
    candidate.is_file().then(|| candidate.to_path_buf())
}

/// Outcome of one spawned command (the [`CommandRunner`] seam).
#[derive(Debug, Clone, PartialEq)]
pub struct CommandOutcome {
    pub success: bool,
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

impl CommandOutcome {
    pub fn ok(stdout: impl Into<String>) -> Self {
        Self {
            success: true,
            exit_code: Some(0),
            stdout: stdout.into(),
            stderr: String::new(),
        }
    }

    pub fn failed(exit_code: i32, stderr: impl Into<String>) -> Self {
        Self {
            success: false,
            exit_code: Some(exit_code),
            stdout: String::new(),
            stderr: stderr.into(),
        }
    }
}

/// Spawn seam for the apply pipeline (`git clone`, `cargo build`).
/// Production is [`LiveCommandRunner`] (direct `Command`, never a
/// shell); tests inject a fake so no real build runs.
pub trait CommandRunner: Send + Sync {
    fn run(
        &self,
        program: &str,
        args: &[String],
        cwd: Option<&Path>,
        env: &[(String, String)],
    ) -> UpdateResult<CommandOutcome>;
}

/// Real runner: spawns the program directly with argv (no shell).
#[derive(Debug, Default, Clone, Copy)]
pub struct LiveCommandRunner;

impl CommandRunner for LiveCommandRunner {
    fn run(
        &self,
        program: &str,
        args: &[String],
        cwd: Option<&Path>,
        env: &[(String, String)],
    ) -> UpdateResult<CommandOutcome> {
        let mut command = std::process::Command::new(program);
        command
            .args(args)
            .envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())));
        if let Some(dir) = cwd {
            command.current_dir(dir);
        }
        let output = command.output().map_err(|e| UpdateError::GitFailed {
            detail: format!("spawning {program}: {e}"),
        })?;
        Ok(CommandOutcome {
            success: output.status.success(),
            exit_code: output.status.code(),
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        })
    }
}

/// Inputs for one apply run.
#[derive(Debug, Clone, PartialEq)]
pub struct ApplyPlan {
    /// Running build version (workspace `VERSION`).
    pub current_version: String,
    /// Tag to apply (`checkpoint/0.17.0`); bare versions accepted.
    pub target_tag: String,
    /// Remote URL/path to clone from.
    pub remote_url: String,
    /// Binary replaced on success (the running executable path).
    pub target_binary: PathBuf,
    /// Update directory (`<home>/update`); lock, receipts and the
    /// `checkout/` build tree live here.
    pub update_dir: PathBuf,
    /// Reinstall the same version (downgrades are still refused).
    pub force: bool,
    /// Dashboard action id, recorded on the receipt when present.
    pub action_id: Option<String>,
}

impl ApplyPlan {
    /// Target version string (tag with the prefix stripped).
    pub fn target_version(&self) -> String {
        self.target_tag
            .strip_prefix(CHECKPOINT_PREFIX)
            .unwrap_or(&self.target_tag)
            .trim()
            .to_owned()
    }

    /// Normalized full tag name.
    pub fn tag_name(&self) -> String {
        let version = self.target_version();
        format!("{CHECKPOINT_PREFIX}{version}")
    }

    /// Build tree for this update dir (`<update_dir>/checkout`).
    pub fn checkout_dir(&self) -> PathBuf {
        self.update_dir.join("checkout")
    }
}

/// Successful apply result.
#[derive(Debug, Clone, PartialEq)]
pub struct ApplyOutcome {
    pub from_version: String,
    pub to_version: String,
    pub target_binary: PathBuf,
    pub receipt: Receipt,
}

/// Built binary file name inside the checkout's release dir.
pub fn built_binary_name() -> &'static str {
    if cfg!(windows) {
        "hermes-agent.exe"
    } else {
        "hermes-agent"
    }
}

fn git_failed(detail: String) -> UpdateError {
    UpdateError::GitFailed { detail }
}

fn outcome_detail(program: &str, outcome: &CommandOutcome) -> String {
    let stderr = outcome.stderr.trim();
    if stderr.is_empty() {
        format!("{program} exited with code {:?}", outcome.exit_code)
    } else {
        format!(
            "{program} exited with code {:?}: {}",
            outcome.exit_code,
            stderr.chars().take(500).collect::<String>()
        )
    }
}

/// Atomically replace `target` with the bytes at `built`: copy to a
/// temp file in the target's directory, fsync, rename over the
/// target, fsync the directory. The running inode is unaffected
/// until the rename; a replaced binary keeps its executed bit.
pub fn atomic_replace_binary(built: &Path, target: &Path) -> UpdateResult<()> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).map_err(|e| UpdateError::io(parent.to_path_buf(), e))?;
    let file_name = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "hermes-agent".to_owned());
    let tmp_path = parent.join(format!(
        ".{file_name}.hermes-update-tmp-{}",
        std::process::id()
    ));
    let result = (|| -> UpdateResult<()> {
        std::fs::copy(built, &tmp_path).map_err(|e| UpdateError::io(tmp_path.clone(), e))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(built)
                .map(|m| m.permissions().mode())
                .unwrap_or(0o755);
            std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(mode & 0o7777))
                .map_err(|e| UpdateError::io(tmp_path.clone(), e))?;
        }
        let file =
            std::fs::File::open(&tmp_path).map_err(|e| UpdateError::io(tmp_path.clone(), e))?;
        file.sync_all()
            .map_err(|e| UpdateError::io(tmp_path.clone(), e))?;
        drop(file);
        std::fs::rename(&tmp_path, target).map_err(|e| UpdateError::io(target.to_path_buf(), e))?;
        #[cfg(unix)]
        {
            let dir = std::fs::File::open(parent)
                .map_err(|e| UpdateError::io(parent.to_path_buf(), e))?;
            dir.sync_all()
                .map_err(|e| UpdateError::io(parent.to_path_buf(), e))?;
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    result
}

/// Outcome label for the dashboard receipt summary, derived from the
/// receipt's phases: `running` while unfinished, `failed` when any
/// phase failed before the replace, `success` when the replace phase
/// succeeded and nothing failed, else `partial`.
pub fn receipt_outcome(receipt: &Receipt) -> &'static str {
    if !receipt.is_finished() {
        return "running";
    }
    let any_failed = receipt
        .phase_results
        .iter()
        .any(|p| p.status == PhaseStatus::Failed);
    let replaced = receipt
        .phase_results
        .iter()
        .any(|p| p.name == "replace" && p.status == PhaseStatus::Succeeded);
    match (any_failed, replaced) {
        (false, true) => "success",
        (true, true) => "partial",
        (true, false) => "failed",
        (false, false) => "partial",
    }
}

fn record_failure(
    store: &crate::receipt::ReceiptStore,
    receipt: &mut Receipt,
    phase: &str,
    detail: String,
) {
    receipt.phase_results.push(PhaseResult::with_detail(
        phase.to_owned(),
        PhaseStatus::Failed,
        detail,
    ));
    receipt.finished_at = Some(now_iso8601());
    let _ = store.record(receipt);
}

/// Apply pipeline: acquire the update lock, then clone/fetch the tag
/// into `<update_dir>/checkout`, build `hermes-cli` there, and only
/// after a successful build atomically replace the target binary.
/// A receipt is recorded on success and on every failure after the
/// lock is taken (lock contention itself records nothing: no run
/// ever began). Downgrades are refused before any network or build
/// work; an equal-version reinstall needs `force`.
pub fn apply_update(
    plan: &ApplyPlan,
    git: &dyn GitRunner,
    cmd: &dyn CommandRunner,
) -> UpdateResult<ApplyOutcome> {
    validate_remote_target(&plan.remote_url)?;
    let current = Version::parse(plan.current_version.trim())?;
    let target_version_text = plan.target_version();
    let target = Version::parse(&target_version_text)?;
    let dir = crate::UpdateDir::new(&plan.update_dir)?;
    let _lock = dir.lock()?;
    let store = dir.receipts();

    let mut receipt = Receipt::begun(
        plan.current_version.trim().to_owned(),
        target_version_text.clone(),
        now_iso8601(),
    );
    receipt.action_id = plan.action_id.clone();
    store.record(&receipt)?;

    let refuse = |receipt: &mut Receipt, phase: &str, err: UpdateError| -> UpdateError {
        record_failure(&store, receipt, phase, err.to_string());
        err
    };

    // Downgrade guard (equal allowed only with force).
    match target.cmp(&current) {
        Ordering::Less => {
            return Err(refuse(
                &mut receipt,
                "fetch",
                UpdateError::DowngradeRefused {
                    current: plan.current_version.trim().to_owned(),
                    target: target_version_text.clone(),
                },
            ));
        }
        Ordering::Equal if !plan.force => {
            return Err(refuse(
                &mut receipt,
                "fetch",
                UpdateError::DowngradeRefused {
                    current: plan.current_version.trim().to_owned(),
                    target: target_version_text.clone(),
                },
            ));
        }
        _ => {}
    }

    // Fetch: clone once, then fetch + checkout the tag.
    let checkout = plan.checkout_dir();
    let tag = plan.tag_name();
    let fetch_result = (|| -> UpdateResult<String> {
        if checkout.join(".git").exists() {
            let fetched = git.fetch(&checkout, "origin")?;
            git.checkout(&checkout, &tag)?;
            Ok(fetched)
        } else if checkout.exists()
            && std::fs::read_dir(&checkout).is_ok_and(|mut e| e.next().is_some())
        {
            Err(git_failed(format!(
                "checkout dir {} exists without .git; refusing to clobber",
                checkout.display()
            )))
        } else {
            let args = vec![
                "clone".to_owned(),
                "--quiet".to_owned(),
                plan.remote_url.clone(),
                checkout.to_string_lossy().into_owned(),
            ];
            let outcome = cmd.run("git", &args, None, &[])?;
            if !outcome.success {
                return Err(git_failed(outcome_detail("git clone", &outcome)));
            }
            git.checkout(&checkout, &tag)?;
            Ok(outcome.stdout)
        }
    })();
    match fetch_result {
        Ok(_) => receipt
            .phase_results
            .push(PhaseResult::new("fetch", PhaseStatus::Succeeded)),
        Err(err) => return Err(refuse(&mut receipt, "fetch", err)),
    }

    // Build.
    let build_args: Vec<String> = ["build", "--release", "-p", "hermes-cli"]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    let built = checkout
        .join("target")
        .join("release")
        .join(built_binary_name());
    let build_result = (|| -> UpdateResult<()> {
        let outcome = cmd.run("cargo", &build_args, Some(&checkout), &[])?;
        if !outcome.success {
            return Err(git_failed(outcome_detail("cargo build", &outcome)));
        }
        if !built.is_file() {
            return Err(git_failed(format!(
                "cargo build reported success but {} is missing",
                built.display()
            )));
        }
        Ok(())
    })();
    match build_result {
        Ok(()) => receipt
            .phase_results
            .push(PhaseResult::new("build", PhaseStatus::Succeeded)),
        Err(err) => return Err(refuse(&mut receipt, "build", err)),
    }

    // Replace (only reached after a successful build).
    match atomic_replace_binary(&built, &plan.target_binary) {
        Ok(()) => receipt
            .phase_results
            .push(PhaseResult::new("replace", PhaseStatus::Succeeded)),
        Err(err) => return Err(refuse(&mut receipt, "replace", err)),
    }

    receipt.rollback = Some(RollbackInfo {
        available: true,
        target_ref: Some(format!(
            "{CHECKPOINT_PREFIX}{}",
            plan.current_version.trim()
        )),
        detail: None,
    });
    receipt.finished_at = Some(now_iso8601());
    store.record(&receipt)?;
    Ok(ApplyOutcome {
        from_version: plan.current_version.trim().to_owned(),
        to_version: target_version_text,
        target_binary: plan.target_binary.clone(),
        receipt,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gitcustody::{GitRunner, ls_remote_argv};
    use std::sync::Mutex;

    const FIXTURE_LS_REMOTE: &str = "\
a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1\trefs/tags/checkpoint/0.15.0\n\
b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2\trefs/tags/checkpoint/0.16.1\n\
c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3\trefs/tags/checkpoint/0.17.0\n\
c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3\trefs/tags/checkpoint/0.17.0^{}\n\
d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4\trefs/tags/checkpoint/0.9.0\n\
e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5\trefs/tags/v9.9.9\n\
f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6\trefs/tags/checkpoint/not-a-version\n\
07\n";

    #[derive(Debug, Default)]
    struct FakeGit {
        ls_output: Mutex<String>,
        calls: Mutex<Vec<Vec<String>>>,
    }

    impl FakeGit {
        fn with_output(output: &str) -> Self {
            Self {
                ls_output: Mutex::new(output.to_owned()),
                calls: Mutex::new(Vec::new()),
            }
        }
        fn calls(&self) -> Vec<Vec<String>> {
            self.calls.lock().expect("calls lock").clone()
        }
    }

    impl GitRunner for FakeGit {
        fn ls_remote(&self, target: &str, pattern: &str) -> UpdateResult<String> {
            self.calls
                .lock()
                .expect("calls lock")
                .push(ls_remote_argv(target, pattern)?);
            Ok(self.ls_output.lock().expect("output lock").clone())
        }
        fn fetch(&self, repo: &Path, remote: &str) -> UpdateResult<String> {
            self.calls.lock().expect("calls lock").push(vec![
                "git".into(),
                "-C".into(),
                repo.to_string_lossy().into_owned(),
                "fetch".into(),
                remote.to_owned(),
            ]);
            Ok(String::new())
        }
        fn checkout(&self, repo: &Path, target: &str) -> UpdateResult<String> {
            self.calls.lock().expect("calls lock").push(vec![
                "git".into(),
                "-C".into(),
                repo.to_string_lossy().into_owned(),
                "checkout".into(),
                target.to_owned(),
            ]);
            Ok(String::new())
        }
        fn describe(&self, _repo: &Path) -> UpdateResult<String> {
            Ok(String::new())
        }
        fn status(&self, _repo: &Path) -> UpdateResult<String> {
            Ok(String::new())
        }
    }

    /// Fake command runner: `git clone` creates the checkout dir;
    /// `cargo build` either writes the fake built binary or fails.
    struct FakeCmd {
        calls: Mutex<Vec<(String, Vec<String>)>>,
        build_fails: bool,
    }

    impl FakeCmd {
        fn new(build_fails: bool) -> Self {
            Self {
                calls: Mutex::new(Vec::new()),
                build_fails,
            }
        }
        fn programs(&self) -> Vec<String> {
            self.calls
                .lock()
                .expect("calls lock")
                .iter()
                .map(|(p, _)| p.clone())
                .collect()
        }
    }

    impl CommandRunner for FakeCmd {
        fn run(
            &self,
            program: &str,
            args: &[String],
            cwd: Option<&Path>,
            _env: &[(String, String)],
        ) -> UpdateResult<CommandOutcome> {
            self.calls
                .lock()
                .expect("calls lock")
                .push((program.to_owned(), args.to_owned()));
            if program == "git" && args.first().map(String::as_str) == Some("clone") {
                let dest = PathBuf::from(args.last().expect("clone dest"));
                std::fs::create_dir_all(dest.join(".git")).expect("fake clone .git");
                return Ok(CommandOutcome::ok(""));
            }
            if program == "cargo" {
                if self.build_fails {
                    return Ok(CommandOutcome::failed(101, "error: fake build failure"));
                }
                let dir = cwd.expect("build cwd");
                let built = dir.join("target/release").join(built_binary_name());
                std::fs::create_dir_all(built.parent().expect("built parent")).expect("built dir");
                let mut bytes = b"new-binary-bytes".to_vec();
                if cfg!(windows) {
                    bytes.push(b'\n');
                }
                std::fs::write(&built, bytes).expect("write built binary");
                return Ok(CommandOutcome::ok(""));
            }
            Ok(CommandOutcome::ok(""))
        }
    }

    fn plan(target: &Path, update_dir: &Path, current: &str, tag: &str) -> ApplyPlan {
        ApplyPlan {
            current_version: current.to_owned(),
            target_tag: tag.to_owned(),
            remote_url: DEFAULT_REMOTE_URL.to_owned(),
            target_binary: target.to_path_buf(),
            update_dir: update_dir.to_path_buf(),
            force: false,
            action_id: Some("a".repeat(32)),
        }
    }

    #[test]
    fn parse_ls_remote_selects_highest_checkpoint_and_merges_peeled() {
        let tags = parse_ls_remote_tags(FIXTURE_LS_REMOTE);
        let versions: Vec<String> = tags.iter().map(RemoteTag::version_str).collect();
        assert_eq!(versions, vec!["0.9.0", "0.15.0", "0.16.1", "0.17.0"]);
        let latest = pick_latest(&tags).expect("latest");
        assert_eq!(latest.tag, "checkpoint/0.17.0");
        assert_eq!(latest.sha, "c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3");
        // Non-checkpoint and malformed lines never enter the list.
        assert!(tags.iter().all(|t| t.tag.starts_with("checkpoint/")));
    }

    #[test]
    fn check_compares_against_current_and_counts_behind() {
        let fake = FakeGit::with_output(FIXTURE_LS_REMOTE);
        let check = check_for_update("0.16.1", DEFAULT_REMOTE_URL, &fake).expect("check");
        assert!(check.update_available);
        assert!(!check.ahead_of_release);
        assert_eq!(check.behind, 1);
        assert_eq!(check.latest.expect("latest").version_str(), "0.17.0");
        // Fixed argv through the seam: git ls-remote <remote> <pattern>.
        assert_eq!(
            fake.calls()[0],
            vec![
                "git",
                "ls-remote",
                DEFAULT_REMOTE_URL,
                "refs/tags/checkpoint/*"
            ]
        );

        let fake = FakeGit::with_output(FIXTURE_LS_REMOTE);
        let current = check_for_update("0.17.0", DEFAULT_REMOTE_URL, &fake).expect("check");
        assert!(!current.update_available);
        assert_eq!(current.behind, 0);

        let fake = FakeGit::with_output(FIXTURE_LS_REMOTE);
        let ahead = check_for_update("0.18.0", DEFAULT_REMOTE_URL, &fake).expect("check");
        assert!(!ahead.update_available);
        assert!(ahead.ahead_of_release);
    }

    #[test]
    fn check_malformed_current_version_is_typed_error() {
        let fake = FakeGit::with_output(FIXTURE_LS_REMOTE);
        let err = check_for_update("banana", DEFAULT_REMOTE_URL, &fake)
            .expect_err("malformed current must err");
        assert!(matches!(err, UpdateError::InvalidVersion { .. }), "{err:?}");
    }

    #[test]
    fn apply_success_replaces_target_and_records_success_receipt() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("hermes-agent");
        std::fs::write(&target, b"old-binary").expect("seed target");
        let update_dir = dir.path().join("update");
        let git = FakeGit::default();
        let cmd = FakeCmd::new(false);
        let outcome = apply_update(
            &plan(&target, &update_dir, "0.16.1", "checkpoint/0.17.0"),
            &git,
            &cmd,
        )
        .expect("apply succeeds");
        assert_eq!(outcome.to_version, "0.17.0");
        let replaced = std::fs::read(&target).expect("read target");
        assert!(
            replaced.starts_with(b"new-binary-bytes"),
            "target replaced with built bytes: {replaced:?}"
        );
        assert_eq!(cmd.programs(), vec!["git", "cargo"]);
        assert!(
            git.calls()
                .iter()
                .any(|c| c.contains(&"checkout".to_owned()))
        );
        let store = crate::receipt::ReceiptStore::new(&update_dir);
        let latest = store
            .read_latest()
            .expect("read latest")
            .expect("latest receipt");
        assert!(latest.is_finished());
        assert_eq!(receipt_outcome(&latest), "success");
        assert_eq!(latest.action_id.as_deref(), Some("a".repeat(32).as_str()));
        assert_eq!(
            latest.rollback.expect("rollback").target_ref.as_deref(),
            Some("checkpoint/0.16.1")
        );
        // Lock released with the run. Poll briefly: a child forked
        // by a parallel test can transiently inherit the lock fd
        // (see the lock.rs release test), so instant release is not
        // guaranteed under parallel test load.
        let probe_dir = crate::UpdateDir::new(&update_dir).expect("dir");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while probe_dir.probe_lock().active {
            assert!(
                std::time::Instant::now() < deadline,
                "lock still active 2s after apply returned"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    #[test]
    fn apply_build_failure_leaves_target_untouched_and_records_failure() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("hermes-agent");
        std::fs::write(&target, b"old-binary").expect("seed target");
        let update_dir = dir.path().join("update");
        let git = FakeGit::default();
        let cmd = FakeCmd::new(true);
        let err = apply_update(&plan(&target, &update_dir, "0.16.1", "0.17.0"), &git, &cmd)
            .expect_err("build failure must err");
        assert!(matches!(err, UpdateError::GitFailed { .. }), "{err:?}");
        assert_eq!(
            std::fs::read(&target).expect("read target"),
            b"old-binary",
            "target untouched on build failure"
        );
        let store = crate::receipt::ReceiptStore::new(&update_dir);
        let latest = store
            .read_latest()
            .expect("read latest")
            .expect("failure receipt recorded");
        assert!(latest.is_finished());
        assert_eq!(receipt_outcome(&latest), "failed");
        assert!(
            latest
                .phase_results
                .iter()
                .any(|p| p.name == "build" && p.status == PhaseStatus::Failed)
        );
    }

    #[test]
    fn apply_refuses_downgrade_and_equal_without_force() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("hermes-agent");
        std::fs::write(&target, b"old-binary").expect("seed target");
        let update_dir = dir.path().join("update");
        // A transient Locked{pid: None} is a fork-inherited lock fd
        // from a parallel test (see the lock.rs release test; our
        // own prior iteration released and removed its pid record),
        // so retry briefly instead of asserting instant reacquire.
        let apply_with_retry = |plan: &ApplyPlan| -> Result<ApplyOutcome, UpdateError> {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            loop {
                match apply_update(plan, &FakeGit::default(), &FakeCmd::new(false)) {
                    Err(UpdateError::Locked { pid: None, .. })
                        if std::time::Instant::now() < deadline =>
                    {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                    other => return other,
                }
            }
        };
        for tag in ["checkpoint/0.15.0", "checkpoint/0.16.1"] {
            let err = apply_with_retry(&plan(&target, &update_dir, "0.16.1", tag))
                .expect_err("downgrade/equal must refuse");
            assert!(
                matches!(err, UpdateError::DowngradeRefused { .. }),
                "{tag}: {err:?}"
            );
            assert_eq!(std::fs::read(&target).expect("read"), b"old-binary");
        }
        // Force permits the equal-version reinstall.
        let mut forced = plan(&target, &update_dir, "0.16.1", "0.16.1");
        forced.force = true;
        apply_with_retry(&forced).expect("forced equal reinstall succeeds");
    }

    #[test]
    fn apply_lock_contention_errors_without_touching_target() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("hermes-agent");
        std::fs::write(&target, b"old-binary").expect("seed target");
        let update_dir = dir.path().join("update");
        let holder = crate::UpdateDir::new(&update_dir)
            .expect("dir")
            .lock()
            .expect("hold lock");
        let err = apply_update(
            &plan(&target, &update_dir, "0.16.1", "0.17.0"),
            &FakeGit::default(),
            &FakeCmd::new(false),
        )
        .expect_err("contention must err");
        assert!(matches!(err, UpdateError::Locked { .. }), "{err:?}");
        assert_eq!(std::fs::read(&target).expect("read"), b"old-binary");
        drop(holder);
    }

    #[test]
    fn can_apply_requires_remote_and_existing_binary() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("hermes-agent");
        assert!(!can_apply(DEFAULT_REMOTE_URL, &target));
        std::fs::write(&target, b"x").expect("seed");
        assert!(can_apply(DEFAULT_REMOTE_URL, &target));
        // Running-process exe path after an atomic replace carries a
        // " (deleted)" suffix; the live replacement file still counts.
        let deleted_text = format!("{} (deleted)", target.display());
        let deleted = Path::new(&deleted_text);
        assert!(can_apply(DEFAULT_REMOTE_URL, deleted));
        assert!(!can_apply("", &target));
        assert!(!can_apply("-oProxyCommand=id", &target));
    }

    #[test]
    fn workspace_version_parses() {
        let version = workspace_version();
        assert!(Version::parse(&version).is_ok(), "VERSION {version:?}");
    }
}
