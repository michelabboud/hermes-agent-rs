//! Fixed-template `uv` runner. Every operation is a typed builder
//! producing an exact argv vector; there is no shell anywhere and
//! no free-form extra-args surface. User-shaped values (extras,
//! package names, paths) are validated against allowlist shapes
//! before they can reach an argv slot, so `--extra=...; rm` style
//! injection is a typed error, not a command.
//!
//! Templates mirror `pm/environment.py`:
//! - `create`: `uv venv --relocatable --no-project --no-config
//!   --python <py> <dest>`
//! - `sync`: `uv sync --frozen|--locked --all-packages --python
//!   <py> [--compile-bytecode] [--extra <e>...] [--group <g>...]`
//! - `lock`: `uv lock --python <py> [--upgrade-package <p>...]`
//! - `check_lock`: `uv lock --check --python <py>`
//! - `pip install`: `uv pip install --no-config --python <exe>
//!   --requirements <file> [--no-index --only-binary :all:
//!   --find-links <dir>]`
//! - `pip check`: `uv pip check --no-config --color never
//!   --python <exe>`
//! - `export`: `uv export --frozen --python <py>
//!   --no-default-groups --no-emit-project --no-hashes
//!   --no-annotate --no-header --format requirements-txt
//!   --output-file <out> [--extra <e>...]`
//! - `cache prune`: `uv cache prune --no-config [--ci --force]`
//! - `cache clean`: `uv cache clean <names...>`
//!
//! Child environment mirrors Python `_run`: inherited `PYTHON*`,
//! `VIRTUAL_ENV` and ambient `UV_*` are stripped; the runner forces
//! `UV_PYTHON_DOWNLOADS=never` plus configured python/cache. A
//! configured passthrough list (exact key names) is the only way
//! extra env reaches the child.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::error::{PmError, PmResult};

/// One ready-to-exec argv (excluding the uv executable itself) plus
/// the working directory. Rendered only by the typed builders here.
#[derive(Debug, Clone, PartialEq)]
pub struct CommandSpec {
    /// Arguments after the uv executable.
    pub argv: Vec<String>,
    /// Working directory for the child.
    pub cwd: PathBuf,
}

/// Captured result of one uv run (tails, Python-style).
#[derive(Debug, Clone, PartialEq)]
pub struct RunOutput {
    /// Exit code, or -1 when killed by a signal.
    pub status: i32,
    /// Last 600 chars of stdout.
    pub stdout_tail: String,
    /// Last 600 chars of stderr.
    pub stderr_tail: String,
}

/// Runner configuration: the fixed uv path and forced env inputs.
/// The uv path comes from the caller (config), never from PATH
/// search inside this crate, so tests point it at a fake script.
#[derive(Debug, Clone)]
pub struct UvConfig {
    /// Absolute path of the uv executable.
    pub uv_path: PathBuf,
    /// Forced `UV_PYTHON` value, when the caller pins an interpreter.
    pub python: Option<PathBuf>,
    /// Forced `UV_CACHE_DIR` value, when the caller pins a cache.
    pub cache_dir: Option<PathBuf>,
    /// Exact env key names allowed through to the child in addition
    /// to PATH/HOME/TMPDIR (test seam for fake-uv scripts).
    pub env_passthrough: Vec<String>,
}

impl UvConfig {
    /// Config with only the uv path set.
    pub fn new(uv_path: impl Into<PathBuf>) -> Self {
        Self {
            uv_path: uv_path.into(),
            python: None,
            cache_dir: None,
            env_passthrough: Vec::new(),
        }
    }
}

/// PEP 685-ish canonical extra name: lowercase, runs of `[-_.]`
/// collapsed to `-`. Returns the canonical spelling.
pub fn canonical_extra_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut last_dash = true; // also suppresses a leading dash
    for ch in name.chars() {
        if matches!(ch, '-' | '_' | '.') {
            if !last_dash {
                out.push('-');
                last_dash = true;
            }
        } else {
            out.push(ch.to_ascii_lowercase());
            last_dash = false;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

/// Validate an extra name against the allowlist shape
/// (`[a-z0-9]+(-[a-z0-9]+)*`, after canonicalization). Anything
/// carrying shell metacharacters, whitespace, slashes, a leading
/// dash, or `=` is rejected.
pub fn validate_extra(name: &str) -> PmResult<String> {
    let canonical = canonical_extra_name(name);
    let reason = |r: &str| PmError::InvalidExtra {
        name: name.to_owned(),
        reason: r.to_owned(),
    };
    if name.starts_with('-') {
        // Option-injection shape: "-web" canonicalizes to "web",
        // so the raw spelling is refused before canonicalizing can
        // launder it into an argv slot.
        return Err(reason("must not start with '-'"));
    }
    if canonical.is_empty() || canonical.len() > 64 {
        return Err(reason(
            "empty or longer than 64 chars after canonicalization",
        ));
    }
    for segment in canonical.split('-') {
        if segment.is_empty()
            || !segment
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        {
            return Err(reason(
                "must be lowercase alnum segments joined by single dashes",
            ));
        }
    }
    // Reject spellings whose canonical form hides payload characters
    // the caller supplied (e.g. "a_b" canonicalizes cleanly but the
    // raw form is what other tools see).
    if name.chars().any(|c| {
        c == '_'
            || c == '.'
            || c.is_whitespace()
            || matches!(
                c,
                ';' | '&' | '|' | '$' | '`' | '"' | '\'' | '/' | '\\' | '=' | '(' | ')'
            )
            || c.is_control()
    }) {
        return Err(reason("contains characters outside [a-z0-9-]"));
    }
    Ok(canonical)
}

/// Validate a `--upgrade-package` / cache-clean package name:
/// `[A-Za-z0-9][A-Za-z0-9._-]*`, no leading dash/dot, no `..`.
pub fn validate_package_name(name: &str) -> PmResult<String> {
    let reason = |r: &str| PmError::InvalidPackageName {
        name: name.to_owned(),
        reason: r.to_owned(),
    };
    if name.is_empty() || name.len() > 128 {
        return Err(reason("empty or longer than 128 chars"));
    }
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphanumeric() => {}
        _ => return Err(reason("must start with an alphanumeric")),
    }
    if name.contains("..")
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    {
        return Err(reason("must match [A-Za-z0-9._-]+ without \"..\""));
    }
    Ok(name.to_owned())
}

/// Validate a path that will occupy an argv slot: absolute, UTF-8,
/// no control characters, not dash-led (option-injection guard).
pub fn validate_path_arg(path: &Path, label: &'static str) -> PmResult<String> {
    let rendered = path.to_string_lossy().into_owned();
    let reason = |r: &str| PmError::InvalidPath {
        label,
        path: rendered.clone(),
        reason: r.to_owned(),
    };
    if path.as_os_str().to_str().is_none() {
        return Err(reason("path is not valid UTF-8"));
    }
    if !path.is_absolute() {
        return Err(reason("path must be absolute"));
    }
    if rendered.starts_with('-') {
        return Err(reason("path must not start with '-'"));
    }
    if rendered.chars().any(|c| c.is_control()) {
        return Err(reason("path contains control characters"));
    }
    Ok(rendered)
}

fn validated_extras(extras: &[String]) -> PmResult<Vec<String>> {
    let mut set = BTreeSet::new();
    for extra in extras {
        set.insert(validate_extra(extra)?);
    }
    Ok(set.into_iter().collect())
}

fn validated_groups(groups: &[String]) -> PmResult<Vec<String>> {
    let mut set = BTreeSet::new();
    for group in groups {
        // Groups share the extra-name shape in uv's CLI.
        set.insert(validate_extra(group).map_err(|e| match e {
            PmError::InvalidExtra { reason, .. } => PmError::InvalidExtra {
                name: group.clone(),
                reason: format!("group: {reason}"),
            },
            other => other,
        })?);
    }
    Ok(set.into_iter().collect())
}

/// Sync flavor: Python default is `--frozen` (never re-resolve
/// against an existing lock silently); `--locked` asserts the lock
/// satisfies the manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncMode {
    /// `uv sync --frozen ...`
    Frozen,
    /// `uv sync --locked ...`
    Locked,
}

/// Typed argv builders. Each validates every caller-shaped slot.
pub mod templates {
    use super::*;

    /// `uv venv --relocatable --no-project --no-config --python
    /// <python> <dest>` (cwd = dest parent, Python parity).
    pub fn venv(dest: &Path, python: &Path) -> PmResult<CommandSpec> {
        let dest_s = validate_path_arg(dest, "venv destination")?;
        let python_s = validate_path_arg(python, "venv python")?;
        let cwd = dest
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from("/"));
        Ok(CommandSpec {
            argv: vec![
                "venv".into(),
                "--relocatable".into(),
                "--no-project".into(),
                "--no-config".into(),
                "--python".into(),
                python_s,
                dest_s,
            ],
            cwd,
        })
    }

    /// `uv sync --frozen|--locked --all-packages --python <python>
    /// [--compile-bytecode] [--extra <e>]... [--group <g>]...`
    pub fn sync(
        source: &Path,
        python: &Path,
        extras: &[String],
        groups: &[String],
        mode: SyncMode,
        compile_bytecode: bool,
    ) -> PmResult<CommandSpec> {
        let source_s = validate_path_arg(source, "sync source")?;
        let python_s = validate_path_arg(python, "sync python")?;
        let _ = source_s;
        let mut argv = vec![
            "sync".to_string(),
            match mode {
                SyncMode::Frozen => "--frozen".to_string(),
                SyncMode::Locked => "--locked".to_string(),
            },
            "--all-packages".into(),
            "--python".into(),
            python_s,
        ];
        if compile_bytecode {
            argv.push("--compile-bytecode".into());
        }
        for extra in validated_extras(extras)? {
            argv.push("--extra".into());
            argv.push(extra);
        }
        for group in validated_groups(groups)? {
            argv.push("--group".into());
            argv.push(group);
        }
        Ok(CommandSpec {
            argv,
            cwd: source.to_path_buf(),
        })
    }

    /// `uv lock --python <python> [--upgrade-package <p>]...`
    pub fn lock(python: &Path, upgrade_packages: &[String], cwd: &Path) -> PmResult<CommandSpec> {
        validate_path_arg(cwd, "lock cwd")?;
        let python_s = validate_path_arg(python, "lock python")?;
        let mut argv = vec!["lock".to_string(), "--python".into(), python_s];
        for pkg in upgrade_packages {
            argv.push("--upgrade-package".into());
            argv.push(validate_package_name(pkg)?);
        }
        Ok(CommandSpec {
            argv,
            cwd: cwd.to_path_buf(),
        })
    }

    /// `uv lock --check --python <python>`
    pub fn lock_check(python: &Path, cwd: &Path) -> PmResult<CommandSpec> {
        validate_path_arg(cwd, "lock-check cwd")?;
        let python_s = validate_path_arg(python, "lock-check python")?;
        Ok(CommandSpec {
            argv: vec!["lock".into(), "--check".into(), "--python".into(), python_s],
            cwd: cwd.to_path_buf(),
        })
    }

    /// `uv pip install --no-config --python <exe> --requirements
    /// <file> [--no-index --only-binary :all: --find-links <dir>]`
    pub fn pip_install_requirements(
        python_exe: &Path,
        requirements_file: &Path,
        wheelhouse: Option<&Path>,
        cwd: &Path,
    ) -> PmResult<CommandSpec> {
        let exe_s = validate_path_arg(python_exe, "pip python")?;
        let req_s = validate_path_arg(requirements_file, "pip requirements file")?;
        validate_path_arg(cwd, "pip cwd")?;
        let mut argv = vec![
            "pip".to_string(),
            "install".into(),
            "--no-config".into(),
            "--python".into(),
            exe_s,
            "--requirements".into(),
            req_s,
        ];
        if let Some(dir) = wheelhouse {
            let dir_s = validate_path_arg(dir, "pip wheelhouse")?;
            argv.push("--no-index".into());
            argv.push("--only-binary".into());
            argv.push(":all:".into());
            argv.push("--find-links".into());
            argv.push(dir_s);
        }
        Ok(CommandSpec {
            argv,
            cwd: cwd.to_path_buf(),
        })
    }

    /// `uv pip check --no-config --color never --python <exe>`
    pub fn pip_check(python_exe: &Path, cwd: &Path) -> PmResult<CommandSpec> {
        let exe_s = validate_path_arg(python_exe, "pip-check python")?;
        validate_path_arg(cwd, "pip-check cwd")?;
        Ok(CommandSpec {
            argv: vec![
                "pip".to_string(),
                "check".into(),
                "--no-config".into(),
                "--color".into(),
                "never".into(),
                "--python".into(),
                exe_s,
            ],
            cwd: cwd.to_path_buf(),
        })
    }

    /// `uv export --frozen --python <python> --no-default-groups
    /// --no-emit-project --no-hashes --no-annotate --no-header
    /// --format requirements-txt --output-file <out> [--extra..]`
    pub fn export_requirements(
        source: &Path,
        python: &Path,
        out: &Path,
        extras: &[String],
    ) -> PmResult<CommandSpec> {
        validate_path_arg(source, "export source")?;
        let python_s = validate_path_arg(python, "export python")?;
        let out_s = validate_path_arg(out, "export output file")?;
        let mut argv = vec![
            "export".to_string(),
            "--frozen".into(),
            "--python".into(),
            python_s,
            "--no-default-groups".into(),
            "--no-emit-project".into(),
            "--no-hashes".into(),
            "--no-annotate".into(),
            "--no-header".into(),
            "--format".into(),
            "requirements-txt".into(),
            "--output-file".into(),
            out_s,
        ];
        for extra in validated_extras(extras)? {
            argv.push("--extra".into());
            argv.push(extra);
        }
        Ok(CommandSpec {
            argv,
            cwd: source.to_path_buf(),
        })
    }

    /// `uv cache prune --no-config [--ci --force]`
    pub fn cache_prune(ci: bool, cwd: &Path) -> PmResult<CommandSpec> {
        validate_path_arg(cwd, "cache-prune cwd")?;
        let mut argv = vec!["cache".to_string(), "prune".into(), "--no-config".into()];
        if ci {
            argv.push("--ci".into());
            argv.push("--force".into());
        }
        Ok(CommandSpec {
            argv,
            cwd: cwd.to_path_buf(),
        })
    }

    /// `uv cache clean <name>...` (at least one validated name).
    pub fn cache_clean(names: &[String], cwd: &Path) -> PmResult<CommandSpec> {
        validate_path_arg(cwd, "cache-clean cwd")?;
        if names.is_empty() {
            return Err(PmError::InvalidPackageName {
                name: String::new(),
                reason: "cache clean needs at least one package name".into(),
            });
        }
        let mut argv = vec!["cache".to_string(), "clean".into()];
        for name in names {
            argv.push(validate_package_name(name)?);
        }
        Ok(CommandSpec {
            argv,
            cwd: cwd.to_path_buf(),
        })
    }

    /// `uv --version`
    pub fn version(cwd: &Path) -> PmResult<CommandSpec> {
        validate_path_arg(cwd, "version cwd")?;
        Ok(CommandSpec {
            argv: vec!["--version".into()],
            cwd: cwd.to_path_buf(),
        })
    }
}

/// Last `max` chars of `text` (char-boundary safe).
pub fn tail_chars(text: &str, max: usize) -> String {
    let count = text.chars().count();
    if count <= max {
        return text.to_owned();
    }
    text.chars().skip(count - max).collect()
}

/// The sanitized child environment: PATH/HOME/TMPDIR plus configured
/// passthrough keys survive; `PYTHON*`, `VIRTUAL_ENV`, `PYTHONHOME`
/// and ambient `UV_*` are stripped; forced keys are applied last.
pub fn child_env(config: &UvConfig) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for (key, value) in std::env::vars_os() {
        let (Some(key_s), Some(value_s)) = (key.to_str(), value.to_str()) else {
            continue;
        };
        let upper = key_s.to_ascii_uppercase();
        let keep = matches!(upper.as_str(), "PATH" | "HOME" | "TMPDIR")
            || config.env_passthrough.iter().any(|k| k == key_s);
        if keep
            && !upper.starts_with("PYTHON")
            && upper != "VIRTUAL_ENV"
            && !upper.starts_with("UV_")
        {
            out.push((key_s.to_owned(), value_s.to_owned()));
        }
    }
    out.push(("UV_PYTHON_DOWNLOADS".into(), "never".into()));
    if let Some(python) = &config.python {
        out.push(("UV_PYTHON".into(), python.to_string_lossy().into_owned()));
    }
    if let Some(cache) = &config.cache_dir {
        out.push(("UV_CACHE_DIR".into(), cache.to_string_lossy().into_owned()));
    }
    out
}

/// Execute one fixed-template spec against the configured uv.
/// Spawn failure is [`PmError::UvNotFound`]; the child never sees a
/// shell. Note: no timeout is applied (Python applies per-stage
/// timeouts); callers needing one must bound the process externally
/// — recorded as a known gap.
pub fn run(config: &UvConfig, spec: &CommandSpec) -> PmResult<RunOutput> {
    let mut command = std::process::Command::new(&config.uv_path);
    command.args(&spec.argv).current_dir(&spec.cwd);
    // env_clear makes the sanitization total: only child_env keys
    // (PATH/HOME/TMPDIR, configured passthrough, forced UV_*) reach
    // the child; ambient PYTHON*/VIRTUAL_ENV/UV_* cannot leak.
    command.env_clear();
    for (key, value) in child_env(config) {
        command.env(key, value);
    }
    let output = command.output().map_err(|e| PmError::UvNotFound {
        path: config.uv_path.clone(),
        source: e,
    })?;
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    Ok(RunOutput {
        status: output.status.code().unwrap_or(-1),
        stdout_tail: tail_chars(&stdout, 600),
        stderr_tail: tail_chars(&stderr, 600),
    })
}

/// Run and require exit 0; non-zero becomes [`PmError::UvFailed`]
/// with the full argv and stderr tail (stdout when stderr empty),
/// mirroring Python's `classify_uv_failure` tail reporting minus
/// its cache-recovery retries (gap, recorded).
pub fn run_checked(config: &UvConfig, spec: &CommandSpec) -> PmResult<RunOutput> {
    let out = run(config, spec)?;
    if out.status != 0 {
        let mut argv = vec![config.uv_path.to_string_lossy().into_owned()];
        argv.extend(spec.argv.iter().cloned());
        let detail = if out.stderr_tail.is_empty() {
            out.stdout_tail.clone()
        } else {
            out.stderr_tail.clone()
        };
        return Err(PmError::UvFailed {
            argv,
            status: out.status,
            stderr_tail: detail,
        });
    }
    Ok(out)
}

/// `uv --version` first line with the `uv ` prefix stripped, when
/// the binary answers. `None` on any failure (best-effort probe).
pub fn uv_version(config: &UvConfig, cwd: &Path) -> Option<String> {
    let spec = templates::version(cwd).ok()?;
    let out = run(config, &spec).ok()?;
    if out.status != 0 {
        return None;
    }
    let first = out.stdout_tail.lines().next()?.trim();
    let version = first.strip_prefix("uv ").unwrap_or(first).trim();
    if version.is_empty() {
        None
    } else {
        Some(version.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    fn test_config(dir: &Path) -> UvConfig {
        UvConfig::new(dir.join("uv"))
    }

    /// Write an executable fake-uv script recording argv (one per
    /// line) to `argv_file`. `tail` runs after the recording.
    #[cfg(unix)]
    fn write_fake_uv(dir: &Path, tail: &str) -> (PathBuf, PathBuf) {
        let argv_file = dir.join("fake-uv-argv.txt");
        let script = dir.join("uv");
        let body = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"{}\"\n{}\n",
            argv_file.display(),
            tail
        );
        std::fs::write(&script, body).expect("write fake uv");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod fake uv");
        (script, argv_file)
    }

    #[cfg(unix)]
    fn read_lines(path: &Path) -> Vec<String> {
        std::fs::read_to_string(path)
            .expect("read argv file")
            .lines()
            .map(str::to_owned)
            .collect()
    }

    #[test]
    fn venv_template_matches_python_exactly() {
        let dir = tempfile::tempdir().expect("tempdir");
        let dest = dir.path().join("generations").join("gen-x").join("venv");
        let python = dir.path().join("python3.14");
        let spec = templates::venv(&dest, &python).expect("venv spec");
        assert_eq!(
            spec.argv,
            vec![
                "venv",
                "--relocatable",
                "--no-project",
                "--no-config",
                "--python",
                python.to_string_lossy().as_ref(),
                dest.to_string_lossy().as_ref(),
            ]
        );
        assert_eq!(spec.cwd, dest.parent().expect("parent").to_path_buf());
    }

    #[test]
    fn sync_template_sorts_dedups_extras_and_groups() {
        let dir = tempfile::tempdir().expect("tempdir");
        let source = dir.path().to_path_buf();
        let python = dir.path().join("python");
        let extras = vec!["web".to_string(), "matrix".to_string(), "web".to_string()];
        let spec = templates::sync(&source, &python, &extras, &[], SyncMode::Frozen, false)
            .expect("sync spec");
        assert_eq!(
            spec.argv,
            vec![
                "sync",
                "--frozen",
                "--all-packages",
                "--python",
                python.to_string_lossy().as_ref(),
                "--extra",
                "matrix",
                "--extra",
                "web",
            ]
        );
        let locked = templates::sync(&source, &python, &extras, &[], SyncMode::Locked, true)
            .expect("locked sync");
        assert_eq!(locked.argv[1], "--locked");
        assert!(locked.argv.contains(&"--compile-bytecode".to_string()));
    }

    #[test]
    fn other_templates_render_expected_argv() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let python = root.join("python");
        let lock = templates::lock(&python, &["requests".into()], root).expect("lock");
        assert_eq!(
            lock.argv,
            vec![
                "lock",
                "--python",
                python.to_string_lossy().as_ref(),
                "--upgrade-package",
                "requests"
            ]
        );
        let check = templates::lock_check(&python, root).expect("lock_check");
        assert_eq!(
            check.argv,
            vec![
                "lock",
                "--check",
                "--python",
                python.to_string_lossy().as_ref()
            ]
        );
        let pip = templates::pip_install_requirements(
            &root.join("venv-python"),
            &root.join("requirements.txt"),
            Some(&root.join("wheelhouse")),
            root,
        )
        .expect("pip");
        assert_eq!(
            pip.argv,
            vec![
                "pip",
                "install",
                "--no-config",
                "--python",
                root.join("venv-python").to_string_lossy().as_ref(),
                "--requirements",
                root.join("requirements.txt").to_string_lossy().as_ref(),
                "--no-index",
                "--only-binary",
                ":all:",
                "--find-links",
                root.join("wheelhouse").to_string_lossy().as_ref(),
            ]
        );
        let pip_check = templates::pip_check(&root.join("venv-python"), root).expect("pip_check");
        assert_eq!(
            pip_check.argv,
            vec![
                "pip",
                "check",
                "--no-config",
                "--color",
                "never",
                "--python",
                root.join("venv-python").to_string_lossy().as_ref(),
            ]
        );
        let export =
            templates::export_requirements(root, &python, &root.join("out.txt"), &["web".into()])
                .expect("export");
        assert!(export.argv[0] == "export" && export.argv[1] == "--frozen");
        assert!(export.argv.contains(&"--format".to_string()));
        assert_eq!(export.argv.last().map(String::as_str), Some("web"));
        let prune = templates::cache_prune(true, root).expect("prune");
        assert_eq!(
            prune.argv,
            vec!["cache", "prune", "--no-config", "--ci", "--force"]
        );
        let clean = templates::cache_clean(&["requests".into()], root).expect("clean");
        assert_eq!(clean.argv, vec!["cache", "clean", "requests"]);
        assert!(
            templates::cache_clean(&[], root).is_err(),
            "empty clean refused"
        );
    }

    #[test]
    fn injection_shapes_are_rejected_in_every_slot() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let python = root.join("python");
        for bad in [
            "--extra=web",
            "web;rm -rf /",
            "web && id",
            "$(id)",
            "a b",
            "a/b",
            "..",
            "-web",
            "",
            "web|cat",
            "web`id`",
        ] {
            let err = templates::sync(
                root,
                &python,
                &[bad.to_string()],
                &[],
                SyncMode::Frozen,
                false,
            )
            .expect_err("injection must be refused");
            assert!(
                matches!(err, PmError::InvalidExtra { .. }),
                "{bad:?} -> {err:?}"
            );
        }
        // Package-name slot.
        let err = templates::lock(&python, &["../evil".into()], root).expect_err("bad pkg");
        assert!(matches!(err, PmError::InvalidPackageName { .. }), "{err:?}");
        let err = templates::lock(&python, &["-rf".into()], root).expect_err("dash pkg");
        assert!(matches!(err, PmError::InvalidPackageName { .. }), "{err:?}");
        // Relative and dash-led paths.
        let err = templates::venv(Path::new("relative/venv"), &python).expect_err("relative dest");
        assert!(matches!(err, PmError::InvalidPath { .. }), "{err:?}");
        let err = templates::sync(
            root,
            Path::new("-python"),
            &[],
            &[],
            SyncMode::Frozen,
            false,
        )
        .expect_err("dash python");
        assert!(matches!(err, PmError::InvalidPath { .. }), "{err:?}");
    }

    #[test]
    fn canonicalization_rules() {
        assert_eq!(canonical_extra_name("Matrix_E2EE"), "matrix-e2ee");
        assert_eq!(canonical_extra_name("foo..bar"), "foo-bar");
        assert_eq!(canonical_extra_name("--Web--"), "web");
        assert_eq!(validate_extra("matrix-e2ee").expect("ok"), "matrix-e2ee");
    }

    #[cfg(unix)]
    #[test]
    fn fake_uv_records_exact_argv_and_forced_env() {
        let dir = tempfile::tempdir().expect("tempdir");
        let tail = "printf 'UV_PYTHON_DOWNLOADS=%s\\n' \"$UV_PYTHON_DOWNLOADS\" >> \"ENVFILE\"\n\
                    printf 'PYTHONPATH=%s\\n' \"${PYTHONPATH:-}\" >> \"ENVFILE\"\n\
                    if [ \"$1\" = \"--version\" ]; then echo \"uv 0.9.42\"; fi";
        let (script, argv_file) = write_fake_uv(
            dir.path(),
            &tail.replace("ENVFILE", &dir.path().join("env.txt").to_string_lossy()),
        );
        let config = UvConfig::new(script);
        let root = dir.path().to_path_buf();
        let spec = templates::sync(
            &root,
            &root.join("python"),
            &["web".into()],
            &[],
            SyncMode::Frozen,
            false,
        )
        .expect("spec");
        let out = run_checked(&config, &spec).expect("fake run ok");
        assert_eq!(out.status, 0);
        let argv = read_lines(&argv_file);
        assert_eq!(argv[0], "sync");
        assert!(argv.contains(&"--extra".to_string()));
        assert!(argv.contains(&"web".to_string()));
        let env_text = std::fs::read_to_string(dir.path().join("env.txt")).expect("env file");
        assert!(env_text.contains("UV_PYTHON_DOWNLOADS=never"), "{env_text}");
        assert!(
            env_text.contains("PYTHONPATH=\n"),
            "ambient PYTHONPATH stripped: {env_text}"
        );
        // Version probe strips the "uv " prefix.
        let version = uv_version(&config, &root).expect("version");
        assert_eq!(version, "0.9.42");
    }

    #[cfg(unix)]
    #[test]
    fn fake_uv_failure_is_typed_with_argv_and_tail() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (script, _argv) = write_fake_uv(dir.path(), "echo something-broke >&2\nexit 3");
        let config = UvConfig::new(script.clone());
        let root = dir.path().to_path_buf();
        let spec = templates::venv(&root.join("venv"), &root.join("python")).expect("spec");
        let err = run_checked(&config, &spec).expect_err("non-zero exit");
        match err {
            PmError::UvFailed {
                argv,
                status,
                stderr_tail,
            } => {
                assert_eq!(status, 3);
                assert_eq!(argv[0], script.to_string_lossy().as_ref());
                assert_eq!(argv[1], "venv");
                assert!(stderr_tail.contains("something-broke"), "{stderr_tail}");
            }
            other => panic!("expected UvFailed, got {other:?}"),
        }
    }

    #[test]
    fn missing_uv_is_typed_not_found() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = test_config(dir.path()); // never written
        let spec = templates::version(dir.path()).expect("spec");
        let err = run(&config, &spec).expect_err("spawn must fail typed");
        match err {
            PmError::UvNotFound { path, .. } => {
                assert_eq!(path, dir.path().join("uv"));
            }
            other => panic!("expected UvNotFound, got {other:?}"),
        }
        assert!(uv_version(&config, dir.path()).is_none());
    }

    #[test]
    fn stdout_tail_truncates_to_600_chars() {
        let long = "x".repeat(700);
        let tail = tail_chars(&long, 600);
        assert_eq!(tail.chars().count(), 600);
        assert_eq!(tail_chars("abc", 600), "abc");
    }
}
