//! Owned per-task worker workspaces (K26w): the directory a claimed
//! kanban run's tools treat as their base, computed by the daemon
//! before the turn starts (upstream `kanban_db_workspace.resolve_workspace`,
//! `_resolve_worktree_workspace`, `_ensure_git_worktree`).
//!
//! Kinds (the card's validated `workspace_kind`):
//! - `scratch` → `<board.dir>/workspaces/<task-id>`, an owner-only
//!   directory created on first use. A path stored on the card is
//!   never reused as scratch.
//! - `dir` → the card's `workspace_path`, which must be an absolute,
//!   existing, non-symlink directory; returned canonical. There is no
//!   fallback to the daemon's working directory.
//! - `worktree` → a linked git worktree at
//!   `<board.dir>/workspaces/<task-id>` of the repository the card's
//!   `workspace_path` names. A missing target is created detached at
//!   the repository's `HEAD` (or on the card's existing local branch,
//!   exactly); an existing target is reused only when it is a linked
//!   worktree of the same repository (same git common dir). Nothing is
//!   fetched, no branch is created, moved or overwritten, and nothing
//!   that exists is ever removed — a target that fails validation is
//!   left as it is and the run is refused.
//!
//! Everything below the profile home on the way to the workspace is
//! inspected without following symlinks; a symlink anywhere there is
//! refused. Git runs with fixed argument vectors (no shell), with the
//! repository-redirecting environment removed, and the only
//! caller-derived arguments are validated absolute paths and a branch
//! name `git check-ref-format` accepted.
//!
//! Concurrency: the production worker calls this inside the board's
//! dispatch tick, while the driver holds the board's dispatch lock, so
//! two workers of one board never create the same workspace at once;
//! boards never share a workspace because each lives under its own
//! board directory.

use std::ffi::{OsStr, OsString};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Output, Stdio};

use hermes_kanban::Task;

use crate::kanban_boards::{BoardRef, DEFAULT_BOARD, Entry, ensure_private_dir, entry};

/// Per-board directory holding one owned workspace per task.
pub const WORKSPACES_DIR: &str = "workspaces";
/// `workspace_kind` values (validated by the kernel at create).
pub const WORKSPACE_KIND_SCRATCH: &str = "scratch";
pub const WORKSPACE_KIND_DIR: &str = "dir";
pub const WORKSPACE_KIND_WORKTREE: &str = "worktree";
/// Longest task id accepted as a workspace segment (matches the
/// dashboard's task-id segment bound).
const TASK_ID_SEGMENT_MAX: usize = 128;
/// Longest branch name accepted before asking git (git's own limit
/// is the filesystem's; a card branch longer than this is a mistake).
const BRANCH_NAME_MAX: usize = 255;
/// Longest git stderr excerpt carried into a refusal reason (the
/// kernel caps the stored failure excerpt anyway; this keeps one
/// noisy git from crowding the rest of the reason out).
const GIT_ERROR_EXCERPT_MAX: usize = 300;
/// Environment that would make git operate on a repository other than
/// the one the argument vector names, or prompt for input.
const GIT_REDIRECT_ENV: [&str; 10] = [
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
    "GIT_CEILING_DIRECTORIES",
    "GIT_DISCOVERY_ACROSS_FILESYSTEM",
    "GIT_PREFIX",
];

/// The owned workspace for one claimed task on one board. Creates the
/// scratch directory or the git worktree when absent; never removes or
/// overwrites anything. The `Err` text is a safe, operator-facing
/// reason (it names the card's own paths, never file contents).
pub(crate) fn resolve_worker_workspace(board: &BoardRef, task: &Task) -> Result<PathBuf, String> {
    if !is_safe_task_segment(&task.id) {
        return Err(format!(
            "task id {:?} is not a single safe path segment; no workspace computed",
            task.id
        ));
    }
    match task.workspace_kind.as_str() {
        WORKSPACE_KIND_SCRATCH => scratch_workspace(board, &task.id),
        WORKSPACE_KIND_DIR => existing_dir(task.workspace_path.as_deref(), "dir workspace"),
        WORKSPACE_KIND_WORKTREE => worktree_workspace(
            board,
            &task.id,
            task.workspace_path.as_deref(),
            task.branch_name.as_deref(),
        ),
        other => Err(format!(
            "task {} has unknown workspace kind {other:?}",
            task.id
        )),
    }
}

/// Plain ASCII letters, digits, `_` and `-`, bounded, so
/// `workspaces.join(id)` can only name one direct child.
fn is_safe_task_segment(task_id: &str) -> bool {
    !task_id.is_empty()
        && task_id.len() <= TASK_ID_SEGMENT_MAX
        && task_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// `<board.dir>/workspaces`, confined under the profile home: every
/// component from the home down is a real directory (symlinks
/// refused). The default board's directory is created on first use,
/// like its attachment store; a named board's directory must already
/// exist (an absent one means the board is gone, and creating it here
/// would leave an unpublished stray). `workspaces` itself is created
/// owner-only when absent.
fn workspaces_root(board: &BoardRef) -> Result<PathBuf, String> {
    let confined = || {
        format!(
            "kanban board '{}' directory is not confined under its profile home",
            board.slug
        )
    };
    if !board.home.is_absolute() || !board.dir.is_absolute() {
        return Err(confined());
    }
    let relative = board
        .dir
        .strip_prefix(&board.home)
        .map_err(|_| confined())?;
    let storage = |what: &str, path: &Path| {
        format!(
            "kanban board '{}' {what} {} is not a usable real directory",
            board.slug,
            path.display()
        )
    };
    if entry(&board.home).map_err(|_| storage("profile home", &board.home))? != Entry::Dir {
        return Err(storage("profile home", &board.home));
    }
    let mut current = board.home.clone();
    let parts: Vec<&OsStr> = relative
        .components()
        .map(|component| match component {
            Component::Normal(part) => Ok(part),
            _ => Err(confined()),
        })
        .collect::<Result<_, _>>()?;
    for (index, part) in parts.iter().enumerate() {
        current.push(part);
        let is_board_dir = index + 1 == parts.len();
        match entry(&current).map_err(|_| storage("directory", &current))? {
            Entry::Dir => {}
            Entry::Absent if is_board_dir && board.slug == DEFAULT_BOARD => {
                ensure_private_dir(&current).map_err(|_| storage("directory", &current))?;
            }
            _ => return Err(storage("directory", &current)),
        }
    }
    let root = board.dir.join(WORKSPACES_DIR);
    ensure_private_dir(&root).map_err(|_| storage("workspaces root", &root))?;
    Ok(root)
}

/// `<board.dir>/workspaces/<task-id>`, created owner-only when absent;
/// an existing real directory is reused, anything else refused.
fn scratch_workspace(board: &BoardRef, task_id: &str) -> Result<PathBuf, String> {
    let target = workspaces_root(board)?.join(task_id);
    ensure_private_dir(&target).map_err(|_| {
        format!(
            "scratch workspace {} is not a usable real directory",
            target.display()
        )
    })?;
    canonical(&target, "scratch workspace")
}

fn canonical(path: &Path, what: &str) -> Result<PathBuf, String> {
    std::fs::canonicalize(path)
        .map_err(|error| format!("{what} {} cannot be resolved: {error}", path.display()))
}

/// The card's stored path as an existing directory: absolute, no `..`
/// or `.` components, not itself a symlink, a directory; canonical.
fn existing_dir(raw: Option<&str>, what: &str) -> Result<PathBuf, String> {
    let raw = raw.filter(|value| !value.trim().is_empty()).ok_or_else(|| {
        format!("{what} has no workspace_path; refusing to fall back to the daemon's working directory")
    })?;
    let path = Path::new(raw);
    if !path.is_absolute() {
        return Err(format!("{what} path {raw:?} is not absolute"));
    }
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir | Component::CurDir))
    {
        return Err(format!("{what} path {raw:?} has a '.' or '..' component"));
    }
    let meta = std::fs::symlink_metadata(path)
        .map_err(|error| format!("{what} path {raw:?} cannot be inspected: {error}"))?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "{what} path {raw:?} is a symlink; refusing to follow it"
        ));
    }
    if !meta.is_dir() {
        return Err(format!("{what} path {raw:?} is not a directory"));
    }
    canonical(path, what)
}

/// A linked worktree of the card's repository at
/// `<board.dir>/workspaces/<task-id>`.
fn worktree_workspace(
    board: &BoardRef,
    task_id: &str,
    repo: Option<&str>,
    branch: Option<&str>,
) -> Result<PathBuf, String> {
    let repo = existing_dir(repo, "worktree repository")?;
    let common = git_common_dir(&repo)?;
    let branch = match branch.filter(|value| !value.is_empty()) {
        Some(name) => {
            validate_branch_name(&repo, name)?;
            local_branch_exists(&repo, name)?.then_some(name)
        }
        None => None,
    };
    let target = workspaces_root(board)?.join(task_id);
    let kind = entry(&target).map_err(|_| {
        format!(
            "worktree target {} is a symlink or cannot be inspected",
            target.display()
        )
    })?;
    match kind {
        Entry::Absent => {
            let mut args: Vec<OsString> = vec![
                "-C".into(),
                repo.clone().into(),
                "worktree".into(),
                "add".into(),
            ];
            match branch {
                // An existing local branch is checked out exactly: no
                // `-b`/`-B`, so nothing is created or moved.
                Some(name) => {
                    args.push(target.clone().into());
                    args.push(name.into());
                }
                None => {
                    args.push("--detach".into());
                    args.push(target.clone().into());
                    args.push("HEAD".into());
                }
            }
            let output = run_git(&args)?;
            if !output.status.success() {
                return Err(format!(
                    "git worktree add for {} failed: {}",
                    target.display(),
                    git_error_excerpt(&output)
                ));
            }
            verify_linked_worktree(&target, &common)
        }
        Entry::Dir => verify_linked_worktree(&target, &common),
        Entry::File | Entry::Other => Err(format!(
            "worktree target {} exists and is not a directory; leaving it untouched",
            target.display()
        )),
    }
}

/// `target` must be a linked worktree (its `.git` a regular file, not
/// a symlink or a repository directory) whose top level is `target`
/// itself and whose common dir is `expected_common`. Refusal leaves
/// the target exactly as it was.
fn verify_linked_worktree(target: &Path, expected_common: &Path) -> Result<PathBuf, String> {
    let not_ours = |why: &str| {
        format!(
            "existing workspace {} {why}; leaving it untouched",
            target.display()
        )
    };
    let canonical_target = canonical(target, "worktree workspace")?;
    match std::fs::symlink_metadata(canonical_target.join(".git")) {
        Ok(meta) if meta.file_type().is_file() => {}
        Ok(_) => return Err(not_ours("is not a linked git worktree")),
        Err(_) => return Err(not_ours("is not a git worktree")),
    }
    let toplevel = git_stdout(&canonical_target, &["rev-parse", "--show-toplevel"])
        .map_err(|error| not_ours(&format!("cannot be read as a git worktree ({error})")))?;
    if canonical(Path::new(&toplevel), "worktree top level")? != canonical_target {
        return Err(not_ours("is not the top level of its git worktree"));
    }
    if git_common_dir(&canonical_target)? != expected_common {
        return Err(not_ours("belongs to a different repository"));
    }
    Ok(canonical_target)
}

/// The repository identity: `git rev-parse --git-common-dir`, made
/// absolute against the directory it was asked from, canonical.
fn git_common_dir(dir: &Path) -> Result<PathBuf, String> {
    let raw = git_stdout(dir, &["rev-parse", "--git-common-dir"])
        .map_err(|error| format!("{} is not inside a git repository: {error}", dir.display()))?;
    let raw = PathBuf::from(raw);
    let absolute = if raw.is_absolute() {
        raw
    } else {
        dir.join(raw)
    };
    canonical(&absolute, "git common dir")
}

/// A card branch is accepted only when git accepts `refs/heads/<name>`
/// as a ref name (no `@{-N}` expansion: `--branch` is not used) and it
/// cannot be read as an option.
fn validate_branch_name(repo: &Path, name: &str) -> Result<(), String> {
    if name.starts_with('-') || name.len() > BRANCH_NAME_MAX || name.contains('\0') {
        return Err(format!("stored branch name {name:?} is not a valid branch"));
    }
    let args: Vec<OsString> = vec![
        "-C".into(),
        repo.into(),
        "check-ref-format".into(),
        format!("refs/heads/{name}").into(),
    ];
    let output = run_git(&args)?;
    if output.status.success() {
        Ok(())
    } else {
        Err(format!("stored branch name {name:?} is not a valid branch"))
    }
}

/// Whether `refs/heads/<name>` exists locally (`show-ref --verify`:
/// exit 1 is absent; anything else non-zero is a git failure).
fn local_branch_exists(repo: &Path, name: &str) -> Result<bool, String> {
    let args: Vec<OsString> = vec![
        "-C".into(),
        repo.into(),
        "show-ref".into(),
        "--verify".into(),
        "--quiet".into(),
        format!("refs/heads/{name}").into(),
    ];
    let output = run_git(&args)?;
    match output.status.code() {
        Some(0) => Ok(true),
        Some(1) => Ok(false),
        _ => Err(format!(
            "cannot look up branch {name:?}: {}",
            git_error_excerpt(&output)
        )),
    }
}

/// `git -C <dir> <args>` stdout, trimmed, or the stderr excerpt.
fn git_stdout(dir: &Path, args: &[&str]) -> Result<String, String> {
    let mut argv: Vec<OsString> = vec!["-C".into(), dir.into()];
    argv.extend(args.iter().map(OsString::from));
    let output = run_git(&argv)?;
    if output.status.success() {
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
    } else {
        Err(git_error_excerpt(&output))
    }
}

/// Run git with a fixed argument vector: no shell, no stdin, no
/// prompt, repository redirection removed from the environment.
fn run_git(args: &[OsString]) -> Result<Output, String> {
    let mut command = Command::new("git");
    command
        .args(args)
        .stdin(Stdio::null())
        .env("GIT_TERMINAL_PROMPT", "0");
    for name in GIT_REDIRECT_ENV {
        command.env_remove(name);
    }
    command
        .output()
        .map_err(|error| format!("cannot run git: {error}"))
}

fn git_error_excerpt(output: &Output) -> String {
    let text = String::from_utf8_lossy(&output.stderr);
    let text = text.trim();
    let mut excerpt: String = text.chars().take(GIT_ERROR_EXCERPT_MAX).collect();
    if text.chars().count() > GIT_ERROR_EXCERPT_MAX {
        excerpt.push('…');
    }
    if excerpt.is_empty() {
        format!("git exited with {}", output.status)
    } else {
        excerpt
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kanban_boards::BoardRef;
    use hermes_kanban::{CreateTask, KanbanDb, Task};
    use std::path::{Path, PathBuf};
    use std::process::Command;

    const TASK_ID: &str = "t_deadbeef";

    fn git(dir: &Path, args: &[&str]) -> String {
        let output = Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .output()
            .expect("git must be installed for the worktree fixture");
        assert!(
            output.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stdout).trim().to_owned()
    }

    fn init_repo(dir: &Path) -> PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        git(dir, &["init", "-q"]);
        git(
            dir,
            &[
                "-c",
                "user.name=fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                "init",
            ],
        );
        dir.canonicalize().unwrap()
    }

    fn common_dir(dir: &Path) -> PathBuf {
        let raw = PathBuf::from(git(dir, &["rev-parse", "--git-common-dir"]));
        let joined = if raw.is_absolute() {
            raw
        } else {
            dir.join(raw)
        };
        joined.canonicalize().unwrap()
    }

    /// A real stored task row, re-keyed to the shared fixture id.
    fn task(home: &Path, kind: &str, path: Option<&Path>, branch: Option<&str>) -> Task {
        let db = KanbanDb::open(&home.join("kanban.db")).unwrap();
        let created = db
            .create_task(
                &CreateTask {
                    title: "workspace card".to_owned(),
                    ..Default::default()
                },
                1_700_000_000,
            )
            .unwrap();
        let mut task = db.get_task(&created.id).unwrap().unwrap();
        task.id = TASK_ID.to_owned();
        task.workspace_kind = kind.to_owned();
        task.workspace_path = path.map(|p| p.to_string_lossy().into_owned());
        task.branch_name = branch.map(str::to_owned);
        task
    }

    fn default_board(home: &Path) -> BoardRef {
        BoardRef {
            home: home.to_path_buf(),
            slug: "default".to_owned(),
            dir: home.join("kanban"),
            db: home.join("kanban.db"),
        }
    }

    fn named_board(home: &Path, slug: &str) -> BoardRef {
        let dir = home.join("kanban").join("boards").join(slug);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("board.json"), "{}").unwrap();
        KanbanDb::open(&dir.join("kanban.db")).unwrap();
        BoardRef {
            home: home.to_path_buf(),
            slug: slug.to_owned(),
            dir: dir.clone(),
            db: dir.join("kanban.db"),
        }
    }

    #[test]
    fn kanban_workspaces_are_board_scoped() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().canonicalize().unwrap();
        let home = root.join("home");
        std::fs::create_dir_all(&home).unwrap();
        let alpha = default_board(&home);
        let beta = named_board(&home, "ops");
        let repo = init_repo(&root.join("repo"));

        // Scratch: the same task id on two boards gets two owned dirs,
        // each under its own board, and an explicit repo path on the
        // card is never reused as scratch.
        let scratch = task(&home, "scratch", Some(&repo), None);
        let a = resolve_worker_workspace(&alpha, &scratch).expect("alpha scratch");
        let b = resolve_worker_workspace(&beta, &scratch).expect("beta scratch");
        assert_ne!(a, b, "same task id on two boards must not share scratch");
        assert_eq!(a, alpha.dir.join("workspaces").join(TASK_ID));
        assert_eq!(b, beta.dir.join("workspaces").join(TASK_ID));
        assert!(a.is_dir() && b.is_dir());
        assert_ne!(a, repo, "scratch never reuses the card's repo path");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&a).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o700, "scratch dir is owner-only");
        }
        // Resolving again reuses the same owned dir.
        std::fs::write(a.join("keep.txt"), "kept").unwrap();
        assert_eq!(resolve_worker_workspace(&alpha, &scratch).unwrap(), a);
        assert!(a.join("keep.txt").exists());

        // Task id must be one safe segment.
        for bad in ["", "..", "a/b", "../escape", ".hidden", "t 1"] {
            let mut odd = scratch.clone();
            odd.id = bad.to_owned();
            assert!(
                resolve_worker_workspace(&alpha, &odd).is_err(),
                "task id {bad:?} must be refused"
            );
        }

        // Dir: the configured directory, canonical; no cwd fallback.
        let configured = root.join("configured");
        std::fs::create_dir_all(&configured).unwrap();
        let dir_task = task(&home, "dir", Some(&configured), None);
        assert_eq!(
            resolve_worker_workspace(&alpha, &dir_task).unwrap(),
            configured.canonicalize().unwrap()
        );
        let relative = task(&home, "dir", Some(Path::new("relative/dir")), None);
        assert!(resolve_worker_workspace(&alpha, &relative).is_err());
        let missing = task(&home, "dir", Some(&root.join("absent")), None);
        assert!(resolve_worker_workspace(&alpha, &missing).is_err());
        let unset = task(&home, "dir", None, None);
        assert!(
            resolve_worker_workspace(&alpha, &unset).is_err(),
            "no fallback to the daemon's working directory"
        );
        let dotted = task(
            &home,
            "dir",
            Some(&configured.join("..").join("configured")),
            None,
        );
        assert!(resolve_worker_workspace(&alpha, &dotted).is_err());
        let file = root.join("plain-file");
        std::fs::write(&file, "x").unwrap();
        let file_task = task(&home, "dir", Some(&file), None);
        assert!(resolve_worker_workspace(&alpha, &file_task).is_err());

        #[cfg(unix)]
        {
            let link = root.join("configured-link");
            std::os::unix::fs::symlink(&configured, &link).unwrap();
            let linked = task(&home, "dir", Some(&link), None);
            assert!(resolve_worker_workspace(&alpha, &linked).is_err());

            // A symlinked `workspaces` root is refused and nothing is
            // created through it.
            let elsewhere = root.join("elsewhere");
            std::fs::create_dir_all(&elsewhere).unwrap();
            let gamma = named_board(&home, "gamma");
            std::os::unix::fs::symlink(&elsewhere, gamma.dir.join("workspaces")).unwrap();
            assert!(resolve_worker_workspace(&gamma, &scratch).is_err());
            assert!(!elsewhere.join(TASK_ID).exists());

            // A symlinked per-task scratch dir is refused too.
            let delta = named_board(&home, "delta");
            std::fs::create_dir_all(delta.dir.join("workspaces")).unwrap();
            std::os::unix::fs::symlink(&elsewhere, delta.dir.join("workspaces").join(TASK_ID))
                .unwrap();
            assert!(resolve_worker_workspace(&delta, &scratch).is_err());
        }

        // Worktree: created under the board, owned by the card's repo,
        // reused on the next resolve.
        let theta = named_board(&home, "theta");
        let wt_task = task(&home, "worktree", Some(&repo), None);
        let wt = resolve_worker_workspace(&theta, &wt_task).expect("worktree created");
        assert_eq!(wt, theta.dir.join("workspaces").join(TASK_ID));
        assert_eq!(common_dir(&wt), common_dir(&repo));
        std::fs::write(wt.join("progress.txt"), "work").unwrap();
        assert_eq!(resolve_worker_workspace(&theta, &wt_task).unwrap(), wt);
        // The same card on a board whose target already holds this
        // task's scratch dir is refused, never converted.
        assert!(resolve_worker_workspace(&beta, &wt_task).is_err());
        assert!(b.is_dir() && !b.join(".git").exists());
        assert_eq!(
            std::fs::read_to_string(wt.join("progress.txt")).unwrap(),
            "work",
            "reuse keeps the worktree's contents"
        );

        // A worktree of a foreign repository at the target is refused
        // and left untouched.
        let foreign = init_repo(&root.join("foreign"));
        let epsilon = named_board(&home, "epsilon");
        std::fs::create_dir_all(epsilon.dir.join("workspaces")).unwrap();
        let foreign_target = epsilon.dir.join("workspaces").join(TASK_ID);
        git(
            &foreign,
            &[
                "worktree",
                "add",
                "-q",
                "--detach",
                foreign_target.to_str().unwrap(),
                "HEAD",
            ],
        );
        std::fs::write(foreign_target.join("theirs.txt"), "theirs").unwrap();
        assert!(resolve_worker_workspace(&epsilon, &wt_task).is_err());
        assert_eq!(
            std::fs::read_to_string(foreign_target.join("theirs.txt")).unwrap(),
            "theirs"
        );
        assert_eq!(common_dir(&foreign_target), common_dir(&foreign));

        // A plain directory at the target is not a worktree: refused, kept.
        let zeta = named_board(&home, "zeta");
        let plain = zeta.dir.join("workspaces").join(TASK_ID);
        std::fs::create_dir_all(&plain).unwrap();
        std::fs::write(plain.join("mine.txt"), "mine").unwrap();
        assert!(resolve_worker_workspace(&zeta, &wt_task).is_err());
        assert!(plain.join("mine.txt").exists());

        // Stored branch: an invalid name is refused; an existing local
        // branch is checked out exactly and never moved.
        let bad_branch = task(&home, "worktree", Some(&repo), Some("bad..name"));
        let eta = named_board(&home, "eta");
        assert!(resolve_worker_workspace(&eta, &bad_branch).is_err());
        assert!(!eta.dir.join("workspaces").join(TASK_ID).exists());
        let dashed = task(&home, "worktree", Some(&repo), Some("-x"));
        assert!(resolve_worker_workspace(&eta, &dashed).is_err());
        git(&repo, &["branch", "feature/k26w"]);
        let before = git(&repo, &["rev-parse", "refs/heads/feature/k26w"]);
        let branch_task = task(&home, "worktree", Some(&repo), Some("feature/k26w"));
        let on_branch = resolve_worker_workspace(&eta, &branch_task).expect("branch worktree");
        assert_eq!(
            git(&on_branch, &["symbolic-ref", "HEAD"]),
            "refs/heads/feature/k26w"
        );
        assert_eq!(
            git(&repo, &["rev-parse", "refs/heads/feature/k26w"]),
            before
        );
        // The repo itself is never a worktree target substitute.
        let no_repo = task(&home, "worktree", None, None);
        assert!(resolve_worker_workspace(&zeta, &no_repo).is_err());
    }
}
