//! Git custody: fixed-argv `git` command templates behind the
//! [`GitRunner`] trait.
//!
//! Writes (fetch/checkout) happen ONLY through these templates:
//! no shell, no free-form user args. Every caller-supplied value
//! (remote name, checkout target) is validated against a strict
//! charset before it can reach argv — leading `-` (flag injection),
//! `..`, whitespace/control characters, shell metacharacters, and
//! path separators in remote names are all typed errors
//! ([`UpdateError::InvalidGitArg`]). Port of the custody principle
//! in Python `update_custody.py` (`run_git` under the checkout
//! lock); the lock itself is [`crate::lock`], held by the caller.
//!
//! The argv builders are pure functions so tests can assert the
//! exact template without spawning git. [`CommandGitRunner`] is
//! the real runner; read-only inspection that does not need the
//! CLI lives in [`crate::gixinspect`].

use std::path::Path;

use crate::error::{UpdateError, UpdateResult};

/// The operations the updater may perform through custody.
pub trait GitRunner {
    /// `git ls-remote <target> <pattern>`; returns stdout. Used to
    /// list remote checkpoint tags without a local checkout.
    fn ls_remote(&self, target: &str, pattern: &str) -> UpdateResult<String>;
    /// `git -C <repo> fetch --quiet <remote>`; returns stdout.
    fn fetch(&self, repo: &Path, remote: &str) -> UpdateResult<String>;
    /// `git -C <repo> checkout --quiet <target>`; returns stdout.
    /// No `--force`: refusing to clobber local work is deliberate.
    fn checkout(&self, repo: &Path, target: &str) -> UpdateResult<String>;
    /// `git -C <repo> describe --tags --always`; returns stdout.
    fn describe(&self, repo: &Path) -> UpdateResult<String>;
    /// `git -C <repo> status --porcelain=v1 --untracked-files=no`.
    fn status(&self, repo: &Path) -> UpdateResult<String>;
}

fn invalid_arg(arg: &str, reason: &str) -> UpdateError {
    UpdateError::InvalidGitArg {
        arg: arg.to_owned(),
        reason: reason.to_owned(),
    }
}

/// Validate a checkout target (branch, tag, or commit id).
/// Charset: ASCII alphanumerics plus `.`, `_`, `-`, `/`.
/// Rejects flag injection, traversal, whitespace, and ref-format
/// violations git itself would refuse (empty/dot components,
/// trailing `.lock`, `//`, leading `/` or `.`).
pub fn validate_ref(value: &str) -> UpdateResult<()> {
    if value.is_empty() {
        return Err(invalid_arg(value, "ref must not be empty"));
    }
    if value.len() > 255 {
        return Err(invalid_arg(value, "ref exceeds 255 characters"));
    }
    if value.starts_with('-') {
        return Err(invalid_arg(
            value,
            "ref must not start with '-' (flag injection)",
        ));
    }
    if value.starts_with('/') || value.starts_with('.') {
        return Err(invalid_arg(value, "ref must not start with '/' or '.'"));
    }
    if value.ends_with('/') || value.ends_with('.') {
        return Err(invalid_arg(value, "ref must not end with '/' or '.'"));
    }
    if value.contains("..") || value.contains("//") || value.contains("@{") {
        return Err(invalid_arg(value, "ref contains '..', '//' or '@{'"));
    }
    for ch in value.chars() {
        if !(ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-' | '/')) {
            return Err(invalid_arg(
                value,
                "ref contains a character outside [A-Za-z0-9._-/]",
            ));
        }
    }
    for component in value.split('/') {
        if component.is_empty() || component.starts_with('.') || component.ends_with(".lock") {
            return Err(invalid_arg(
                value,
                "ref has an empty, dot-led, or .lock component",
            ));
        }
    }
    Ok(())
}

/// Validate a remote name. Charset: ASCII alphanumerics plus `.`,
/// `_`, `-` (no separators, no leading `-`).
pub fn validate_remote(value: &str) -> UpdateResult<()> {
    if value.is_empty() {
        return Err(invalid_arg(value, "remote must not be empty"));
    }
    if value.len() > 128 {
        return Err(invalid_arg(value, "remote exceeds 128 characters"));
    }
    if value.starts_with('-') {
        return Err(invalid_arg(
            value,
            "remote must not start with '-' (flag injection)",
        ));
    }
    for ch in value.chars() {
        if !(ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-')) {
            return Err(invalid_arg(
                value,
                "remote contains a character outside [A-Za-z0-9._-]",
            ));
        }
    }
    Ok(())
}

fn repo_arg(repo: &Path) -> String {
    repo.as_os_str().to_string_lossy().into_owned()
}

/// Validate an `ls-remote` target (remote name or URL/path). Rejects
/// flag injection and whitespace/control characters; the value is
/// passed as a single argv element (never a shell), so URL
/// punctuation (`@`, `:`, `/`) is safe here.
pub fn validate_remote_target(value: &str) -> UpdateResult<()> {
    if value.is_empty() {
        return Err(invalid_arg(value, "remote target must not be empty"));
    }
    if value.len() > 512 {
        return Err(invalid_arg(value, "remote target exceeds 512 characters"));
    }
    if value.starts_with('-') {
        return Err(invalid_arg(
            value,
            "remote target must not start with '-' (flag injection)",
        ));
    }
    for ch in value.chars() {
        if ch.is_whitespace() || ch.is_control() {
            return Err(invalid_arg(
                value,
                "remote target contains whitespace or control characters",
            ));
        }
    }
    Ok(())
}

/// Validate an `ls-remote` ref pattern. Charset: alphanumerics plus
/// `.`, `_`, `-`, `/`, `*` (the single glob axis `ls-remote` needs).
pub fn validate_ls_remote_pattern(value: &str) -> UpdateResult<()> {
    if value.is_empty() {
        return Err(invalid_arg(value, "ls-remote pattern must not be empty"));
    }
    if value.len() > 255 {
        return Err(invalid_arg(
            value,
            "ls-remote pattern exceeds 255 characters",
        ));
    }
    if value.starts_with('-') {
        return Err(invalid_arg(
            value,
            "ls-remote pattern must not start with '-' (flag injection)",
        ));
    }
    for ch in value.chars() {
        if !(ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-' | '/' | '*')) {
            return Err(invalid_arg(
                value,
                "ls-remote pattern contains a character outside [A-Za-z0-9._-/*]",
            ));
        }
    }
    Ok(())
}

/// Pure argv template: `git ls-remote <target> <pattern>`.
pub fn ls_remote_argv(target: &str, pattern: &str) -> UpdateResult<Vec<String>> {
    validate_remote_target(target)?;
    validate_ls_remote_pattern(pattern)?;
    Ok(vec![
        "git".into(),
        "ls-remote".into(),
        target.to_owned(),
        pattern.to_owned(),
    ])
}

/// Pure argv template: fetch.
pub fn fetch_argv(repo: &Path, remote: &str) -> UpdateResult<Vec<String>> {
    validate_remote(remote)?;
    Ok(vec![
        "git".into(),
        "-C".into(),
        repo_arg(repo),
        "fetch".into(),
        "--quiet".into(),
        remote.to_owned(),
    ])
}

/// Pure argv template: checkout.
pub fn checkout_argv(repo: &Path, target: &str) -> UpdateResult<Vec<String>> {
    validate_ref(target)?;
    Ok(vec![
        "git".into(),
        "-C".into(),
        repo_arg(repo),
        "checkout".into(),
        "--quiet".into(),
        target.to_owned(),
    ])
}

/// Pure argv template: describe.
pub fn describe_argv(repo: &Path) -> Vec<String> {
    vec![
        "git".into(),
        "-C".into(),
        repo_arg(repo),
        "describe".into(),
        "--tags".into(),
        "--always".into(),
    ]
}

/// Pure argv template: status (tracked files only).
pub fn status_argv(repo: &Path) -> Vec<String> {
    vec![
        "git".into(),
        "-C".into(),
        repo_arg(repo),
        "status".into(),
        "--porcelain=v1".into(),
        "--untracked-files=no".into(),
    ]
}

/// Real runner: spawns `git` directly (never a shell) with the
/// fixed templates above.
#[derive(Debug, Default, Clone, Copy)]
pub struct CommandGitRunner;

impl CommandGitRunner {
    fn run(&self, argv: &[String]) -> UpdateResult<String> {
        let (program, args) = argv.split_first().ok_or_else(|| UpdateError::GitFailed {
            detail: "empty argv".into(),
        })?;
        let output = std::process::Command::new(program)
            .args(args)
            .output()
            .map_err(|e| UpdateError::GitFailed {
                detail: format!("spawning {program}: {e}"),
            })?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(UpdateError::GitFailed {
                detail: format!(
                    "{} failed ({}): {}",
                    argv.join(" "),
                    output.status,
                    stderr.trim()
                ),
            });
        }
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
    }
}

impl GitRunner for CommandGitRunner {
    fn ls_remote(&self, target: &str, pattern: &str) -> UpdateResult<String> {
        self.run(&ls_remote_argv(target, pattern)?)
    }
    fn fetch(&self, repo: &Path, remote: &str) -> UpdateResult<String> {
        self.run(&fetch_argv(repo, remote)?)
    }
    fn checkout(&self, repo: &Path, target: &str) -> UpdateResult<String> {
        self.run(&checkout_argv(repo, target)?)
    }
    fn describe(&self, repo: &Path) -> UpdateResult<String> {
        self.run(&describe_argv(repo))
    }
    fn status(&self, repo: &Path) -> UpdateResult<String> {
        self.run(&status_argv(repo))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// Records every (operation, argv) pair instead of running git.
    #[derive(Debug, Default)]
    struct FakeGitRunner {
        calls: RefCell<Vec<Vec<String>>>,
    }

    impl FakeGitRunner {
        fn record(&self, argv: Vec<String>) -> UpdateResult<String> {
            self.calls.borrow_mut().push(argv);
            Ok("fake".into())
        }
        fn calls(&self) -> Vec<Vec<String>> {
            self.calls.borrow().clone()
        }
    }

    impl GitRunner for FakeGitRunner {
        fn ls_remote(&self, target: &str, pattern: &str) -> UpdateResult<String> {
            self.record(ls_remote_argv(target, pattern)?)
        }
        fn fetch(&self, repo: &Path, remote: &str) -> UpdateResult<String> {
            self.record(fetch_argv(repo, remote)?)
        }
        fn checkout(&self, repo: &Path, target: &str) -> UpdateResult<String> {
            self.record(checkout_argv(repo, target)?)
        }
        fn describe(&self, repo: &Path) -> UpdateResult<String> {
            self.record(describe_argv(repo))
        }
        fn status(&self, repo: &Path) -> UpdateResult<String> {
            self.record(status_argv(repo))
        }
    }

    #[test]
    fn argv_templates_are_fixed_and_exact() {
        let repo = Path::new("/tmp/checkout");
        assert_eq!(
            fetch_argv(repo, "origin").expect("fetch argv"),
            vec!["git", "-C", "/tmp/checkout", "fetch", "--quiet", "origin"]
        );
        assert_eq!(
            checkout_argv(repo, "v1.3.0").expect("checkout argv"),
            vec![
                "git",
                "-C",
                "/tmp/checkout",
                "checkout",
                "--quiet",
                "v1.3.0"
            ]
        );
        assert_eq!(
            describe_argv(repo),
            vec![
                "git",
                "-C",
                "/tmp/checkout",
                "describe",
                "--tags",
                "--always"
            ]
        );
        assert_eq!(
            status_argv(repo),
            vec![
                "git",
                "-C",
                "/tmp/checkout",
                "status",
                "--porcelain=v1",
                "--untracked-files=no"
            ]
        );
    }

    #[test]
    fn fake_runner_records_argv_in_order() {
        let repo = Path::new("/tmp/checkout");
        let fake = FakeGitRunner::default();
        fake.fetch(repo, "origin").expect("fetch");
        fake.checkout(repo, "main").expect("checkout");
        fake.describe(repo).expect("describe");
        fake.status(repo).expect("status");
        let calls = fake.calls();
        assert_eq!(calls.len(), 4);
        assert_eq!(calls[0][3], "fetch");
        assert_eq!(calls[1][3], "checkout");
        assert_eq!(calls[1][5], "main");
        assert_eq!(calls[2][3], "describe");
        assert_eq!(calls[3][3], "status");
    }

    #[test]
    fn injection_shapes_are_rejected_before_any_call() {
        let repo = Path::new("/tmp/checkout");
        let fake = FakeGitRunner::default();
        let bad_refs = [
            "--upload-pack=touch /tmp/pwn",
            "-f",
            "--force",
            "main; rm -rf /",
            "a b",
            "a|b",
            "a&&b",
            "$(id)",
            "`id`",
            "../escape",
            "a/../b",
            "/absolute",
            "a//b",
            "a.",
            ".hidden",
            "a.lock",
            "a@{1}",
            "a:b",
            "",
        ];
        for bad in bad_refs {
            let err = fake.checkout(repo, bad).expect_err("injection must refuse");
            assert!(
                matches!(err, UpdateError::InvalidGitArg { .. }),
                "{bad:?}: {err:?}"
            );
        }
        let bad_remotes = ["-oProxyCommand=id", "a/b", "a b", "a;id", ""];
        for bad in bad_remotes {
            let err = fake.fetch(repo, bad).expect_err("bad remote must refuse");
            assert!(
                matches!(err, UpdateError::InvalidGitArg { .. }),
                "{bad:?}: {err:?}"
            );
        }
        assert!(
            fake.calls().is_empty(),
            "no rejected input may reach the runner"
        );
    }

    #[test]
    fn legitimate_refs_and_remotes_pass() {
        for good in [
            "main",
            "v1.3.0",
            "release/2026.12",
            "a-b_c.1",
            "deadbeefcafe",
        ] {
            assert!(validate_ref(good).is_ok(), "{good}");
        }
        for good in ["origin", "upstream-1", "my_remote.example"] {
            assert!(validate_remote(good).is_ok(), "{good}");
        }
    }

    #[test]
    fn command_runner_real_git_roundtrip_when_available() {
        // Integration with the real git CLI in a tempdir repo.
        // Skips with reason when git is absent (see gixinspect too).
        let git_ok = std::process::Command::new("git")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !git_ok {
            eprintln!("SKIP: git CLI not available for custody integration test");
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let repo = dir.path();
        let run = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .args(args)
                .current_dir(repo)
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
        std::fs::write(repo.join("file.txt"), "one\n").expect("seed file");
        run(&["add", "."]);
        run(&["commit", "-qm", "one"]);
        run(&["tag", "-a", "v1.0.0", "-m", "release"]);
        std::fs::write(repo.join("file.txt"), "two\n").expect("second version");
        run(&["add", "."]);
        run(&["commit", "-qm", "two"]);

        let runner = CommandGitRunner;
        let described = runner.describe(repo).expect("describe via custody");
        assert!(described.contains("v1.0.0"), "describe: {described}");
        let status = runner.status(repo).expect("status via custody");
        assert!(status.is_empty(), "clean tree status: {status:?}");
        runner
            .checkout(repo, "v1.0.0")
            .expect("checkout tag via custody");
        assert_eq!(
            std::fs::read_to_string(repo.join("file.txt")).expect("read"),
            "one\n"
        );
    }
}
