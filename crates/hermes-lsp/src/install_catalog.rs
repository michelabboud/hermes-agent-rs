//! Built-in LSP server install catalog (upstream
//! `agent/lsp/install.py::INSTALL_RECIPES`, `try_install`).
//!
//! Immutable registry of npm/pip/go/manual recipes plus a bounded
//! argv executor that installs into `<profile>/lsp/bin` and verifies
//! the resolved executable before claiming success. Resolution is
//! by registry ID only; caller data selects from the table.
//!
//! Two deliberate deviations from the Python upstream: the `pip`
//! strategy installs with `pip install --target` into the staging
//! tree (there is no Rust PM-managed venv store), and installer
//! children inherit the process environment (no Rust env scrubber
//! exists yet; every Rust subprocess spawn currently inherits).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// How a recipe's package is fetched (upstream `strategy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstallStrategy {
    Npm,
    Pip,
    Go,
    Manual,
}

/// One immutable install recipe (upstream `INSTALL_RECIPES`
/// entry): registry ID, strategy, pinned package spec, expected
/// binary name, and sibling packages that must land in the same
/// tree (`extra_pkgs`, npm only). `package` is empty for manual.
#[derive(Debug)]
pub struct InstallRecipe {
    pub id: &'static str,
    pub strategy: InstallStrategy,
    pub package: &'static str,
    pub binary: &'static str,
    pub extra_packages: &'static [&'static str],
}

/// TypeScript 7+ is the Go-native port and ships no SDK the
/// JS-based servers can load; pin the last 6.x SDK.
const TYPESCRIPT_SDK_PKG: &str = "typescript@6.0.3";

/// The built-in registry in SERVERS order restricted to
/// recipe-bearing entries (the `install-all` display order).
/// Every installer spec is an exact version: auto-install
/// fetches from the registry on first use, so a bare name
/// takes whatever upstream published last.
static RECIPES: &[InstallRecipe] = &[
    InstallRecipe {
        id: "ty",
        strategy: InstallStrategy::Pip,
        package: "ty==0.0.112",
        binary: "ty",
        extra_packages: &[],
    },
    InstallRecipe {
        id: "pyright",
        strategy: InstallStrategy::Npm,
        package: "pyright@1.1.414",
        binary: "pyright-langserver",
        extra_packages: &[],
    },
    InstallRecipe {
        id: "tsrs",
        strategy: InstallStrategy::Npm,
        package: "tsrs@7.1.0-beta.tsrs3",
        binary: "tsrs",
        extra_packages: &[],
    },
    InstallRecipe {
        id: "typescript-language-server",
        strategy: InstallStrategy::Npm,
        package: "typescript-language-server@6.0.2",
        binary: "typescript-language-server",
        extra_packages: &[TYPESCRIPT_SDK_PKG],
    },
    // 3.x never publishes diagnostics through a generic client;
    // 2.x self-hosts TypeScript from the bundled SDK.
    InstallRecipe {
        id: "@vue/language-server",
        strategy: InstallStrategy::Npm,
        package: "@vue/language-server@2.2.12",
        binary: "vue-language-server",
        extra_packages: &[TYPESCRIPT_SDK_PKG],
    },
    InstallRecipe {
        id: "svelte-language-server",
        strategy: InstallStrategy::Npm,
        package: "svelte-language-server@0.18.5",
        binary: "svelteserver",
        extra_packages: &[],
    },
    InstallRecipe {
        id: "@astrojs/language-server",
        strategy: InstallStrategy::Npm,
        package: "@astrojs/language-server@2.17.3",
        binary: "astro-ls",
        extra_packages: &[],
    },
    InstallRecipe {
        id: "gopls",
        strategy: InstallStrategy::Go,
        package: "golang.org/x/tools/gopls@v0.24.0",
        binary: "gopls",
        extra_packages: &[],
    },
    // Manual: rust-analyzer (via rustup) and clangd (ships with
    // LLVM) are far too heavy to bootstrap; LuaLS is
    // platform-specific release binaries.
    InstallRecipe {
        id: "rust-analyzer",
        strategy: InstallStrategy::Manual,
        package: "",
        binary: "rust-analyzer",
        extra_packages: &[],
    },
    InstallRecipe {
        id: "clangd",
        strategy: InstallStrategy::Manual,
        package: "",
        binary: "clangd",
        extra_packages: &[],
    },
    InstallRecipe {
        id: "bash-language-server",
        strategy: InstallStrategy::Npm,
        package: "bash-language-server@5.8.1",
        binary: "bash-language-server",
        extra_packages: &[],
    },
    InstallRecipe {
        id: "yaml-language-server",
        strategy: InstallStrategy::Npm,
        package: "yaml-language-server@2.0.0",
        binary: "yaml-language-server",
        extra_packages: &[],
    },
    InstallRecipe {
        id: "lua-language-server",
        strategy: InstallStrategy::Manual,
        package: "",
        binary: "lua-language-server",
        extra_packages: &[],
    },
    // Ships via composer, not npm.
    InstallRecipe {
        id: "laravel-lsp",
        strategy: InstallStrategy::Manual,
        package: "",
        binary: "laravel-lsp",
        extra_packages: &[],
    },
    InstallRecipe {
        id: "intelephense",
        strategy: InstallStrategy::Npm,
        package: "intelephense@1.18.5",
        binary: "intelephense",
        extra_packages: &[],
    },
    InstallRecipe {
        id: "dockerfile-language-server-nodejs",
        strategy: InstallStrategy::Npm,
        package: "dockerfile-language-server-nodejs@0.15.0",
        binary: "docker-langserver",
        extra_packages: &[],
    },
    // Release-zip bundle driven by pwsh; probed only.
    InstallRecipe {
        id: "powershell",
        strategy: InstallStrategy::Manual,
        package: "",
        binary: "pwsh",
        extra_packages: &[],
    },
];

/// Look up a recipe by registry ID only.
pub fn install_recipe(id: &str) -> Option<&'static InstallRecipe> {
    RECIPES.iter().find(|r| r.id == id)
}

/// Every recipe in `install-all` display order.
pub fn install_recipes() -> &'static [InstallRecipe] {
    RECIPES
}

/// Node package manager for the npm strategy (upstream
/// `lsp.package_manager`, npm default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodePm {
    Npm,
    Pnpm,
    Yarn,
}

/// Parse the configured manager; unknown values fail closed
/// (`None`) so a typo never silently runs a different manager.
pub fn parse_node_pm(value: &str) -> Option<NodePm> {
    match value.trim().to_ascii_lowercase().as_str() {
        "npm" => Some(NodePm::Npm),
        "pnpm" => Some(NodePm::Pnpm),
        "yarn" => Some(NodePm::Yarn),
        _ => None,
    }
}

/// Execution environment for probing and installing.
/// `path_dirs` replaces the process PATH so tests stay hermetic;
/// production callers pass the split process PATH.
#[derive(Debug)]
pub struct InstallEnv {
    pub profile_home: PathBuf,
    pub path_dirs: Vec<PathBuf>,
    pub node_pm: Option<NodePm>,
}

impl InstallEnv {
    /// `<profile>/lsp`, the Hermes-owned staging tree.
    pub fn staging_dir(&self) -> PathBuf {
        self.profile_home.join("lsp")
    }

    /// `<profile>/lsp/bin`, where installs land.
    pub fn bin_dir(&self) -> PathBuf {
        self.staging_dir().join("bin")
    }
}

const WINDOWS_WRAPPER_SUFFIXES: [&str; 3] = [".cmd", ".exe", ".bat"];

/// Platform-native executable candidates for a staged binary,
/// most runnable first. On Windows the wrappers come before
/// the bare name: npm writes a POSIX shim under the bare name
/// that `CreateProcess` cannot run. `is_windows` is a parameter
/// so the Windows order is testable as data on every lane.
pub fn binary_candidates(base: &Path, is_windows: bool) -> Vec<PathBuf> {
    if !is_windows {
        return vec![base.to_owned()];
    }
    let stem = base
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_owned();
    let mut out: Vec<PathBuf> = WINDOWS_WRAPPER_SUFFIXES
        .iter()
        .map(|suffix| base.with_file_name(format!("{stem}{suffix}")))
        .collect();
    out.push(base.to_owned());
    out.dedup_by(|a, b| {
        a.to_string_lossy()
            .eq_ignore_ascii_case(&b.to_string_lossy())
    });
    out
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.is_file()
        && std::fs::metadata(path)
            .map(|m| m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
}

#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}

fn probe_dirs(name: &str, dirs: &[PathBuf], is_windows: bool) -> Option<PathBuf> {
    for dir in dirs {
        for candidate in binary_candidates(&dir.join(name), is_windows) {
            if is_executable(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

/// Probe the staging dir (plus npm's own bin dir on Windows,
/// where `.cmd` wrappers only work in place) then the path
/// dirs for a binary named `name`.
pub fn existing_binary(env: &InstallEnv, name: &str) -> Option<PathBuf> {
    let is_windows = cfg!(windows);
    let mut staged = vec![env.bin_dir()];
    if is_windows {
        staged.push(env.staging_dir().join("node_modules").join(".bin"));
    }
    if let Some(found) = probe_dirs(name, &staged, is_windows) {
        return Some(found);
    }
    probe_dirs(name, &env.path_dirs, is_windows)
}

/// `installed`, `missing`, or `manual-only` (spawns nothing).
/// Unknown IDs probe the path only, never `manual-only`.
pub fn detect_status(env: &InstallEnv, recipe_id: &str) -> &'static str {
    let bin = install_recipe(recipe_id)
        .map(|r| r.binary)
        .unwrap_or(recipe_id);
    if existing_binary(env, bin).is_some() {
        return "installed";
    }
    match install_recipe(recipe_id) {
        Some(recipe) if recipe.strategy == InstallStrategy::Manual => "manual-only",
        _ => "missing",
    }
}

/// Try to install `recipe_id`; return the verified binary path
/// or `None`. Unknown IDs probe the path only (best effort).
/// Manual recipes probe only, never spawn. An already present
/// binary short-circuits before any spawn.
pub fn try_install(env: &InstallEnv, recipe_id: &str) -> Option<PathBuf> {
    let Some(recipe) = install_recipe(recipe_id) else {
        return probe_dirs(recipe_id, &env.path_dirs, cfg!(windows));
    };
    if let Some(existing) = existing_binary(env, recipe.binary) {
        return Some(existing);
    }
    match recipe.strategy {
        InstallStrategy::Manual => None,
        InstallStrategy::Npm => install_npm(env, recipe),
        InstallStrategy::Go => install_go(env, recipe),
        InstallStrategy::Pip => install_pip(env, recipe),
    }
}

/// Run one bounded installer subprocess: fixed argv, piped
/// output, null stdin, killed past `timeout`. Returns the
/// failure detail (stderr, else stdout, truncated) on error.
fn run_installer(
    program: &Path,
    args: &[String],
    env_extra: &[(&str, &str)],
    timeout: Duration,
) -> Result<(), String> {
    let mut child = Command::new(program)
        .args(args)
        .envs(env_extra.iter().copied())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait().map_err(|e| e.to_string())? {
            Some(status) => {
                if status.success() {
                    return Ok(());
                }
                let mut detail = String::new();
                if let Some(mut stderr) = child.stderr.take() {
                    use std::io::Read;
                    let _ = stderr.read_to_string(&mut detail);
                }
                if detail.trim().is_empty()
                    && let Some(mut stdout) = child.stdout.take()
                {
                    use std::io::Read;
                    let _ = stdout.read_to_string(&mut detail);
                }
                let mut detail = detail.trim().to_owned();
                detail.truncate(500);
                return Err(detail);
            }
            None => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err("timed out".to_owned());
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }
}

/// Symlink (or copy, where symlinks fail) `target` into the
/// bin dir and return the path to use.
fn link_into_bin(env: &InstallEnv, target: &Path) -> PathBuf {
    let link = env.bin_dir().join(target.file_name().unwrap_or_default());
    if !link.exists() {
        #[cfg(unix)]
        let linked = std::os::unix::fs::symlink(target, &link).is_ok();
        #[cfg(not(unix))]
        let linked = std::os::windows::fs::symlink_file(target, &link).is_ok();
        if !linked && std::fs::copy(target, &link).is_err() {
            return target.to_owned();
        }
    }
    if link.exists() {
        link
    } else {
        target.to_owned()
    }
}

fn npm_bin_name(pm: NodePm) -> &'static str {
    match pm {
        NodePm::Npm => "npm",
        NodePm::Pnpm => "pnpm",
        NodePm::Yarn => "yarn",
    }
}

/// Manager argv that installs into the staging tree (never the
/// user's project or global tree).
fn node_pm_argv(pm: NodePm, staging: &Path) -> Vec<String> {
    let staging = staging.to_string_lossy().into_owned();
    match pm {
        NodePm::Npm => vec![
            "install".to_owned(),
            "--prefix".to_owned(),
            staging,
            "--silent".to_owned(),
            "--no-fund".to_owned(),
            "--no-audit".to_owned(),
        ],
        NodePm::Pnpm => vec!["add".to_owned(), "--dir".to_owned(), staging],
        NodePm::Yarn => vec!["--cwd".to_owned(), staging, "add".to_owned()],
    }
}

fn install_npm(env: &InstallEnv, recipe: &InstallRecipe) -> Option<PathBuf> {
    let pm = env.node_pm?;
    let tool = probe_dirs(npm_bin_name(pm), &env.path_dirs, cfg!(windows))?;
    let staging = env.staging_dir();
    if std::fs::create_dir_all(env.bin_dir()).is_err() {
        return None;
    }
    let mut args = node_pm_argv(pm, &staging);
    args.push(recipe.package.to_owned());
    args.extend(recipe.extra_packages.iter().map(|s| s.to_string()));
    run_installer(&tool, &args, &[], Duration::from_secs(300)).ok()?;
    let found = probe_dirs(
        recipe.binary,
        &[staging.join("node_modules").join(".bin")],
        cfg!(windows),
    )?;
    // npm's Windows wrappers resolve their payload relative to
    // their own dir, so a link elsewhere points at nothing; use
    // them where npm put them.
    if cfg!(windows)
        && matches!(
            found
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("cmd") | Some("bat")
        )
    {
        return Some(found);
    }
    let linked = link_into_bin(env, &found);
    is_executable(&linked).then_some(linked)
}

fn install_go(env: &InstallEnv, recipe: &InstallRecipe) -> Option<PathBuf> {
    let go = probe_dirs("go", &env.path_dirs, cfg!(windows))?;
    let bin_dir = env.bin_dir();
    if std::fs::create_dir_all(&bin_dir).is_err() {
        return None;
    }
    let gobin = bin_dir.to_string_lossy().into_owned();
    run_installer(
        &go,
        &[String::from("install"), recipe.package.to_owned()],
        &[("GOBIN", gobin.as_str())],
        Duration::from_secs(600),
    )
    .ok()?;
    let base = bin_dir.join(recipe.binary);
    #[cfg(windows)]
    let base = base.with_extension("exe");
    is_executable(&base).then_some(base)
}

fn install_pip(env: &InstallEnv, recipe: &InstallRecipe) -> Option<PathBuf> {
    // No Rust PM-managed venv store exists, so the pip strategy
    // installs with `--target` into the Hermes-owned staging
    // tree; nothing touches the user's global toolchain.
    let pip = probe_dirs("pip", &env.path_dirs, cfg!(windows))
        .or_else(|| probe_dirs("pip3", &env.path_dirs, cfg!(windows)))?;
    let staging = env.staging_dir();
    let target = staging.join("pylibs");
    if std::fs::create_dir_all(env.bin_dir()).is_err() {
        return None;
    }
    run_installer(
        &pip,
        &[
            String::from("install"),
            String::from("--target"),
            target.to_string_lossy().into_owned(),
            recipe.package.to_owned(),
        ],
        &[],
        Duration::from_secs(300),
    )
    .ok()?;
    #[cfg(windows)]
    let script_dirs = vec![target.join("Scripts")];
    #[cfg(not(windows))]
    let script_dirs = vec![target.join("bin")];
    let found = probe_dirs(recipe.binary, &script_dirs, cfg!(windows))?;
    let linked = link_into_bin(env, &found);
    is_executable(&linked).then_some(linked)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TAG: AtomicU64 = AtomicU64::new(0);

    /// std-only temp dir (this crate takes no dev-dependencies).
    struct TempHome {
        path: std::path::PathBuf,
    }

    impl TempHome {
        fn new(tag: &str) -> Self {
            let id = NEXT_TAG.fetch_add(1, Ordering::SeqCst);
            let path =
                std::env::temp_dir().join(format!("hermes-lsp-{}-{tag}-{id}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn path(&self) -> &std::path::Path {
            &self.path
        }
    }

    impl Drop for TempHome {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn write_executable(path: &std::path::Path, body: &str) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, body).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
    }

    fn hermetic_env(home: &std::path::Path, path_dirs: Vec<std::path::PathBuf>) -> InstallEnv {
        InstallEnv {
            profile_home: home.to_owned(),
            path_dirs,
            node_pm: Some(NodePm::Npm),
        }
    }

    #[test]
    fn install_catalog_registry_resolves_by_id_only() {
        let pyright = install_recipe("pyright").expect("pyright recipe");
        assert_eq!(pyright.id, "pyright");
        assert_eq!(pyright.strategy, InstallStrategy::Npm);
        assert_eq!(pyright.package, "pyright@1.1.414");
        assert_eq!(pyright.binary, "pyright-langserver");
        assert!(pyright.extra_packages.is_empty());

        let ts = install_recipe("typescript-language-server").expect("ts recipe");
        assert_eq!(ts.strategy, InstallStrategy::Npm);
        assert_eq!(ts.extra_packages, &["typescript@6.0.3"]);

        let ty = install_recipe("ty").expect("ty recipe");
        assert_eq!(ty.strategy, InstallStrategy::Pip);
        assert_eq!(ty.package, "ty==0.0.112");

        let gopls = install_recipe("gopls").expect("gopls recipe");
        assert_eq!(gopls.strategy, InstallStrategy::Go);

        let ra = install_recipe("rust-analyzer").expect("rust-analyzer recipe");
        assert_eq!(ra.strategy, InstallStrategy::Manual);
        assert!(ra.package.is_empty());

        assert!(install_recipe("no-such-server").is_none());
        assert!(install_recipe("").is_none());
        // Registry order follows SERVERS order restricted to
        // recipe-bearing entries (install-all display order).
        let ids: Vec<&str> = install_recipes().iter().map(|r| r.id).collect();
        assert_eq!(
            ids,
            vec![
                "ty",
                "pyright",
                "tsrs",
                "typescript-language-server",
                "@vue/language-server",
                "svelte-language-server",
                "@astrojs/language-server",
                "gopls",
                "rust-analyzer",
                "clangd",
                "bash-language-server",
                "yaml-language-server",
                "lua-language-server",
                "laravel-lsp",
                "intelephense",
                "dockerfile-language-server-nodejs",
                "powershell",
            ]
        );
    }

    #[test]
    fn install_catalog_detect_status_reports_installed_missing_manual() {
        let home = TempHome::new("status");
        let bin = home.path().join("lsp").join("bin");
        write_executable(&bin.join("pyright-langserver"), "#!/bin/sh\n");
        let env = hermetic_env(home.path(), Vec::new());
        assert_eq!(detect_status(&env, "pyright"), "installed");
        assert_eq!(detect_status(&env, "gopls"), "missing");
        assert_eq!(detect_status(&env, "rust-analyzer"), "manual-only");
        // Unknown IDs probe the path only, never manual-only.
        assert_eq!(detect_status(&env, "no-such-server"), "missing");
    }

    #[test]
    fn install_catalog_try_install_skips_existing_binary() {
        let home = TempHome::new("skip");
        let staged = home.path().join("lsp").join("bin").join("gopls");
        write_executable(&staged, "#!/bin/sh\n");
        // Empty path dirs: any spawn attempt would fail, so a
        // `Some` proves the existing binary short-circuited.
        let env = hermetic_env(home.path(), Vec::new());
        assert_eq!(try_install(&env, "gopls"), Some(staged));
    }

    #[test]
    fn install_catalog_manual_recipe_never_spawns() {
        let home = TempHome::new("manual");
        let env = hermetic_env(home.path(), Vec::new());
        assert_eq!(try_install(&env, "rust-analyzer"), None);
    }

    #[test]
    fn install_catalog_unknown_recipe_probes_path_only() {
        let home = TempHome::new("unknown");
        let tools = home.path().join("tools");
        write_executable(&tools.join("custom-ls"), "#!/bin/sh\n");
        let env = hermetic_env(home.path(), vec![tools]);
        assert!(try_install(&env, "custom-ls").is_some());
        let env = hermetic_env(home.path(), Vec::new());
        assert_eq!(try_install(&env, "custom-ls"), None);
    }

    #[test]
    fn install_catalog_windows_wrapper_candidates_first() {
        let base = std::path::PathBuf::from("/x/lsp/bin/pyright-langserver");
        let win: Vec<String> = binary_candidates(&base, true)
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            win,
            vec![
                "/x/lsp/bin/pyright-langserver.cmd",
                "/x/lsp/bin/pyright-langserver.exe",
                "/x/lsp/bin/pyright-langserver.bat",
                "/x/lsp/bin/pyright-langserver",
            ]
        );
        let unix = binary_candidates(&base, false);
        assert_eq!(unix, vec![base]);
    }

    #[cfg(unix)]
    #[test]
    fn install_catalog_npm_install_links_and_verifies_binary() {
        let home = TempHome::new("npm-ok");
        let tools = home.path().join("tools");
        write_executable(
            &tools.join("npm"),
            "#!/bin/sh\nstaging=\"\"\nprev=\"\"\nfor a in \"$@\"; do\n  if [ \"$prev\" = \"--prefix\" ]; then staging=\"$a\"; fi\n  prev=\"$a\"\ndone\nmkdir -p \"$staging/node_modules/.bin\"\ntouch \"$staging/node_modules/.bin/pyright-langserver\"\nchmod +x \"$staging/node_modules/.bin/pyright-langserver\"\n",
        );
        let env = hermetic_env(home.path(), vec![tools]);
        let installed = try_install(&env, "pyright").expect("npm install");
        assert_eq!(
            installed,
            home.path()
                .join("lsp")
                .join("bin")
                .join("pyright-langserver")
        );
        assert!(installed.is_file());
    }

    #[cfg(unix)]
    #[test]
    fn install_catalog_npm_failure_returns_none() {
        let home = TempHome::new("npm-fail");
        let tools = home.path().join("tools");
        write_executable(&tools.join("npm"), "#!/bin/sh\nexit 1\n");
        let env = hermetic_env(home.path(), vec![tools]);
        assert_eq!(try_install(&env, "pyright"), None);
    }

    #[test]
    fn install_catalog_unknown_package_manager_fails_closed() {
        let home = TempHome::new("pm-closed");
        let tools = home.path().join("tools");
        write_executable(&tools.join("npm"), "#!/bin/sh\nexit 0\n");
        let env = InstallEnv {
            profile_home: home.path().to_owned(),
            path_dirs: vec![tools],
            node_pm: parse_node_pm("bundled-typo"),
        };
        assert_eq!(try_install(&env, "pyright"), None);
        assert_eq!(parse_node_pm("pnpm"), Some(NodePm::Pnpm));
        assert_eq!(parse_node_pm(" YARN "), Some(NodePm::Yarn));
    }

    #[cfg(unix)]
    #[test]
    fn install_catalog_go_install_uses_gobin() {
        let home = TempHome::new("go-ok");
        let tools = home.path().join("tools");
        write_executable(
            &tools.join("go"),
            "#!/bin/sh\ntouch \"$GOBIN/gopls\"\nchmod +x \"$GOBIN/gopls\"\n",
        );
        let env = hermetic_env(home.path(), vec![tools]);
        let installed = try_install(&env, "gopls").expect("go install");
        assert_eq!(installed, home.path().join("lsp").join("bin").join("gopls"));
    }

    #[cfg(unix)]
    #[test]
    fn install_catalog_pip_install_uses_target_tree() {
        let home = TempHome::new("pip-ok");
        let tools = home.path().join("tools");
        write_executable(
            &tools.join("pip"),
            "#!/bin/sh\ntarget=\"\"\nprev=\"\"\nfor a in \"$@\"; do\n  if [ \"$prev\" = \"--target\" ]; then target=\"$a\"; fi\n  prev=\"$a\"\ndone\nmkdir -p \"$target/bin\"\ntouch \"$target/bin/ty\"\nchmod +x \"$target/bin/ty\"\n",
        );
        let env = hermetic_env(home.path(), vec![tools]);
        let installed = try_install(&env, "ty").expect("pip install");
        assert_eq!(installed, home.path().join("lsp").join("bin").join("ty"));
    }
}
