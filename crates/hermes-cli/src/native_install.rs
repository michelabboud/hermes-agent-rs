//! `hermes-agent install` and the managed-release side of `update`.
//!
//! A *managed* installation is one owned prefix holding immutable,
//! verified native releases (see `hermes_installer::managed`). This
//! module wires three user verbs onto that machinery:
//!
//! - `install --bundle PATH --sha256 HEX [--prefix PATH]` stages a
//!   local bundle and selects it.
//! - `update [--check] [--force]` compares the selected release with
//!   the latest published GitHub Release and, when newer, fetches,
//!   stages and selects it.
//! - `update --rollback` swaps the selection back to the previous
//!   release without any network access.
//!
//! Routing: [`update_command`] asks `managed_prefix` about the running
//! executable *before* the checkout updater runs. Outside the managed
//! layout the existing checkout dispatch runs unchanged; a managed
//! layout that fails validation is an error and never falls back to
//! Git.
//!
//! Safety properties kept here:
//! - the version decision ([`managed_update_decision`]) never
//!   downgrades, with or without `--force`;
//! - `--check` reads the selection and the release metadata only: it
//!   takes no lock, downloads no archive and writes nothing;
//! - a mutation re-reads the selection and repeats the comparison
//!   under the exclusive prefix lock before it stages anything;
//! - `--rollback` has no HTTP path at all.

use std::cmp::Ordering;
use std::ffi::OsString;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use hermes_installer::managed::{ManagedInstall, launcher_path, managed_prefix, read_selection};
use hermes_installer::manifest::is_sha256_hex;
use hermes_installer::release::{ReleaseOffer, fetch_bundle, latest_release, native_target};

use super::{EffectivePaths, InstallArgs, UpdateArgs};

/// Largest local bundle `install` reads: the same 512 MiB cap the
/// release fetch applies to a downloaded archive.
const BUNDLE_CAP_BYTES: u64 = 512 * 1024 * 1024;

/// What a managed `update --background` answers: a managed release is
/// replaced from a terminal, never by a detached dashboard job.
pub(crate) const BACKGROUND_UNSUPPORTED: &str =
    "Run hermes-agent update from a terminal for a managed release";

/// The error a source checkout gives `update --rollback`.
pub(crate) const ROLLBACK_NEEDS_MANAGED: &str = "rollback requires a managed native installation";

/// Default prefix below `$HOME` on Unix.
const UNIX_DEFAULT_PREFIX: &str = ".local/share/hermes-agent-rs";
/// Default prefix below `%LOCALAPPDATA%` on Windows.
const WINDOWS_DEFAULT_PREFIX: &str = "HermesAgentRs";

/// What `update` should do about one pair of versions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UpdateDecision {
    /// The offered release replaces the selected one.
    Apply,
    /// Already on the offered release; nothing to do.
    Current,
    /// The offered release is older than the selected one.
    Ahead,
}

/// Compare the selected version with the offered one.
///
/// Newer applies. Equal applies only with `force` (a reinstall).
/// Older is [`UpdateDecision::Ahead`] whatever `force` says: a regular
/// update never downgrades.
pub(crate) fn managed_update_decision(
    current: &str,
    offered: &str,
    force: bool,
) -> Result<UpdateDecision, String> {
    let ordering = hermes_update::version::cmp_versions(offered, current)
        .map_err(|error| format!("cannot compare versions {current} and {offered}: {error}"))?;
    Ok(match ordering {
        Ordering::Greater => UpdateDecision::Apply,
        Ordering::Equal if force => UpdateDecision::Apply,
        Ordering::Equal => UpdateDecision::Current,
        Ordering::Less => UpdateDecision::Ahead,
    })
}

/// The release feed `update` consults; a seam so the flow runs without
/// a network.
trait ReleaseSource {
    /// The native target triple this binary updates to.
    fn target(&self) -> Result<String, String>;
    /// The latest published release for `target`.
    async fn latest(&self, target: &str) -> Result<ReleaseOffer, String>;
    /// The offered bundle's bytes and their lowercase hex SHA-256,
    /// verified against the release's published checksums.
    async fn fetch(&self, offer: &ReleaseOffer) -> Result<(Vec<u8>, String), String>;
}

/// GitHub Releases through `hermes_installer::release`.
struct GithubReleases;

impl ReleaseSource for GithubReleases {
    fn target(&self) -> Result<String, String> {
        native_target()
            .map(str::to_owned)
            .map_err(|error| error.to_string())
    }

    async fn latest(&self, target: &str) -> Result<ReleaseOffer, String> {
        latest_release(target)
            .await
            .map_err(|error| error.to_string())
    }

    async fn fetch(&self, offer: &ReleaseOffer) -> Result<(Vec<u8>, String), String> {
        fetch_bundle(offer).await.map_err(|error| error.to_string())
    }
}

/// `hermes-agent update`: managed releases when the running executable
/// lives in a managed prefix, the checkout updater otherwise.
pub(crate) async fn update_command(args: &UpdateArgs, profile: &str) -> ExitCode {
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(error) => {
            eprintln!("hermes-agent update: cannot locate the running executable: {error}");
            return ExitCode::FAILURE;
        }
    };
    match managed_prefix(&exe) {
        Err(error) => {
            // A malformed managed tree is never a Git checkout.
            eprintln!("hermes-agent update: managed installation is not usable: {error}");
            ExitCode::FAILURE
        }
        Ok(None) if args.rollback => {
            eprintln!("hermes-agent update: {ROLLBACK_NEEDS_MANAGED}");
            ExitCode::FAILURE
        }
        Ok(None) => super::run_update(args, profile),
        Ok(Some(prefix)) => {
            let resolver = super::HomeResolver::<super::ProcessEnv>::process();
            let paths = match super::effective_profile_paths(&resolver, profile) {
                Ok(paths) => paths,
                Err(error) => {
                    eprintln!("hermes-agent update: {error}");
                    return ExitCode::FAILURE;
                }
            };
            match run_managed_update(&prefix, &paths, args).await {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("hermes-agent update: {error}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}

/// Run `update` against the managed `prefix`, with Hermes data under
/// `paths.root`. Exit 0 maps to `Ok`; a refusal or an operational
/// error is the `Err` line for the caller to print before exiting 1.
pub(crate) async fn run_managed_update(
    prefix: &Path,
    paths: &EffectivePaths,
    args: &UpdateArgs,
) -> Result<(), String> {
    update_with(
        &GithubReleases,
        prefix,
        &paths.root,
        args,
        &mut std::io::stdout(),
    )
    .await
}

/// The managed update flow over an injected release feed and output.
async fn update_with<S: ReleaseSource>(
    source: &S,
    prefix: &Path,
    data_root: &Path,
    args: &UpdateArgs,
    out: &mut dyn Write,
) -> Result<(), String> {
    let unsupported: [(&str, bool); 3] = [
        ("--branch", args.branch.is_some()),
        ("--channel", args.channel.is_some()),
        ("--yes", args.yes),
    ];
    for (flag, present) in unsupported {
        if present {
            return Err(format!(
                "{flag} is not supported for a managed native release: releases come from the published GitHub Release and the updater never prompts. Nothing was changed."
            ));
        }
    }
    if args.background {
        return Err(BACKGROUND_UNSUPPORTED.to_owned());
    }
    if args.rollback {
        return rollback(prefix, data_root, out);
    }
    if args.check {
        return check(source, prefix, out).await;
    }
    apply(source, prefix, data_root, args.force, out).await
}

/// `update --check`: read-only. No lock, no archive, no write.
async fn check<S: ReleaseSource>(
    source: &S,
    prefix: &Path,
    out: &mut dyn Write,
) -> Result<(), String> {
    let current = selected_version(prefix)?;
    let target = source.target()?;
    let offer = source.latest(&target).await?;
    emit(out, &format!("current version: {current}"))?;
    emit(out, &format!("latest version: {}", offer.version))?;
    match managed_update_decision(&current, &offer.version, false)? {
        UpdateDecision::Apply => emit(
            out,
            &format!(
                "update available: {} (run `hermes-agent update` to apply)",
                offer.version
            ),
        ),
        UpdateDecision::Current => emit(out, "you're on the latest version"),
        UpdateDecision::Ahead => emit(out, "this build is ahead of the latest published release"),
    }
}

/// `update [--force]`: fetch outside the lock, decide again inside it.
async fn apply<S: ReleaseSource>(
    source: &S,
    prefix: &Path,
    data_root: &Path,
    force: bool,
    out: &mut dyn Write,
) -> Result<(), String> {
    let target = source.target()?;
    let before = selected_version(prefix)?;
    let offer = source.latest(&target).await?;
    if !proceed(&before, &offer.version, force, out)? {
        return Ok(());
    }
    // The archive is downloaded before the lock so a slow network never
    // holds the prefix; the decision is repeated under the lock.
    let (bytes, sha256) = source.fetch(&offer).await?;
    let install = ManagedInstall::lock(prefix, data_root).map_err(|error| error.to_string())?;
    let old = selected_version(install.prefix())?;
    if !proceed(&old, &offer.version, force, out)? {
        return Ok(());
    }
    let generation = install
        .stage(bytes, &sha256, Some(&offer.version), &target, unix_now()?)
        .map_err(|error| error.to_string())?;
    let selection = install
        .activate(&generation)
        .map_err(|error| error.to_string())?;
    emit(
        out,
        &format!(
            "Updated Hermes Agent {old} -> {}",
            selection.current.version
        ),
    )
}

/// Apply the version decision for a mutating update: `Ok(true)` to go
/// on, `Ok(false)` when already current (message printed), `Err` for a
/// refused downgrade.
fn proceed(current: &str, offered: &str, force: bool, out: &mut dyn Write) -> Result<bool, String> {
    match managed_update_decision(current, offered, force)? {
        UpdateDecision::Apply => Ok(true),
        UpdateDecision::Current => {
            emit(out, &format!("you're on the latest version ({current})"))?;
            Ok(false)
        }
        UpdateDecision::Ahead => Err(format!(
            "refusing to downgrade Hermes Agent {current} to {offered}; a regular update never downgrades (use `hermes-agent update --rollback` to return to the previous release)"
        )),
    }
}

/// `update --rollback`: swap the selection back. No network.
fn rollback(prefix: &Path, data_root: &Path, out: &mut dyn Write) -> Result<(), String> {
    let install = ManagedInstall::lock(prefix, data_root).map_err(|error| error.to_string())?;
    let old = selected_version(install.prefix())?;
    let selection = install.rollback().map_err(|error| error.to_string())?;
    emit(
        out,
        &format!(
            "Rolled back Hermes Agent {old} -> {}",
            selection.current.version
        ),
    )
}

/// `hermes-agent install`: argument-level checks, then the install.
pub(crate) fn install_command(args: &InstallArgs, profile: &str) -> ExitCode {
    let resolver = super::HomeResolver::<super::ProcessEnv>::process();
    let paths = match super::effective_profile_paths(&resolver, profile) {
        Ok(paths) => paths,
        Err(error) => {
            eprintln!("hermes-agent install: {error}");
            return ExitCode::FAILURE;
        }
    };
    let default_env = |key: &str| std::env::var_os(key);
    match run_install(args, &paths.root, &default_env, &mut std::io::stdout()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("hermes-agent install: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Stage the local bundle into the prefix and select it.
fn run_install(
    args: &InstallArgs,
    data_root: &Path,
    env: &dyn Fn(&str) -> Option<OsString>,
    out: &mut dyn Write,
) -> Result<(), String> {
    let prefix = match &args.prefix {
        Some(prefix) if prefix.is_absolute() => prefix.clone(),
        Some(prefix) => {
            return Err(format!(
                "--prefix {} must be an absolute path",
                prefix.display()
            ));
        }
        None => default_prefix(cfg!(windows), env)?,
    };
    if !is_sha256_hex(&args.sha256) {
        return Err(format!(
            "--sha256 {:?} is not 64 hexadecimal characters",
            args.sha256
        ));
    }
    let target = native_target().map_err(|error| error.to_string())?;
    // Read once, capped; the same immutable bytes go to the stage.
    let bytes = read_capped(&args.bundle, BUNDLE_CAP_BYTES)?;
    let install = ManagedInstall::lock(&prefix, data_root).map_err(|error| error.to_string())?;
    let generation = install
        .stage(bytes, &args.sha256, None, target, unix_now()?)
        .map_err(|error| error.to_string())?;
    install
        .activate(&generation)
        .map_err(|error| error.to_string())?;
    emit(
        out,
        &format!("Installed Hermes Agent {}", generation.version),
    )?;
    let bin = launcher_path(install.prefix())
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| "the launcher path has no parent directory".to_owned())?;
    emit(
        out,
        &format!("Add this directory to PATH: {}", bin.display()),
    )
}

/// The default managed prefix: `$HOME/.local/share/hermes-agent-rs`, or
/// `%LOCALAPPDATA%\HermesAgentRs` on Windows. The base must be absolute.
fn default_prefix(
    windows: bool,
    env: &dyn Fn(&str) -> Option<OsString>,
) -> Result<PathBuf, String> {
    let (var, tail) = if windows {
        ("LOCALAPPDATA", WINDOWS_DEFAULT_PREFIX)
    } else {
        ("HOME", UNIX_DEFAULT_PREFIX)
    };
    let base = env(var)
        .map(PathBuf::from)
        .filter(|base| base.is_absolute())
        .ok_or_else(|| {
            format!("{var} is not an absolute path; pass --prefix to choose the install location")
        })?;
    Ok(base.join(tail))
}

/// Read a regular file once, refusing anything over `cap` bytes both by
/// its advertised size and by the bytes actually read.
fn read_capped(path: &Path, cap: u64) -> Result<Vec<u8>, String> {
    let describe = |what: &str| format!("bundle {}: {what}", path.display());
    let file = File::open(path).map_err(|error| describe(&format!("cannot open: {error}")))?;
    let meta = file
        .metadata()
        .map_err(|error| describe(&format!("cannot stat: {error}")))?;
    if !meta.is_file() {
        return Err(describe("is not a regular file"));
    }
    if meta.len() > cap {
        return Err(describe(&format!(
            "is {} bytes, over the {cap}-byte limit",
            meta.len()
        )));
    }
    let mut bytes = Vec::new();
    file.take(cap + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| describe(&format!("cannot read: {error}")))?;
    if bytes.len() as u64 > cap {
        return Err(describe(&format!(
            "grew past the {cap}-byte limit while read"
        )));
    }
    Ok(bytes)
}

/// The selected release's version in `prefix`.
fn selected_version(prefix: &Path) -> Result<String, String> {
    match read_selection(prefix).map_err(|error| error.to_string())? {
        Some(selection) => Ok(selection.current.version),
        None => Err(format!(
            "{} has no selected release; run hermes-agent install first",
            prefix.display()
        )),
    }
}

fn unix_now() -> Result<i64, String> {
    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| format!("system clock is before the Unix epoch: {error}"))?;
    i64::try_from(elapsed.as_secs()).map_err(|error| format!("system clock out of range: {error}"))
}

fn emit(out: &mut dyn Write, line: &str) -> Result<(), String> {
    writeln!(out, "{line}").map_err(|error| format!("cannot write output: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::fs;

    const SHA_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const SHA_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const TARGET: &str = "x86_64-unknown-linux-gnu";

    /// A feed that counts calls; `fetch` must never run in the tests
    /// that use it, so it fails loudly.
    struct FakeSource {
        version: String,
        latest_calls: Cell<u32>,
        fetch_calls: Cell<u32>,
    }

    impl FakeSource {
        fn offering(version: &str) -> Self {
            Self {
                version: version.to_owned(),
                latest_calls: Cell::new(0),
                fetch_calls: Cell::new(0),
            }
        }
    }

    impl ReleaseSource for FakeSource {
        fn target(&self) -> Result<String, String> {
            Ok(TARGET.to_owned())
        }

        async fn latest(&self, target: &str) -> Result<ReleaseOffer, String> {
            self.latest_calls.set(self.latest_calls.get() + 1);
            let asset = format!("hermes-agent-rs-{}-{target}.zip", self.version);
            let url = |name: &str| {
                reqwest::Url::parse(&format!(
                    "https://github.com/michelabboud/hermes-agent-rs/releases/download/checkpoint/{}/{name}",
                    self.version
                ))
                .expect("fixture url")
            };
            Ok(ReleaseOffer {
                version: self.version.clone(),
                asset_name: asset.clone(),
                bundle_url: url(&asset),
                sums_url: url("SHA256SUMS"),
            })
        }

        async fn fetch(&self, _offer: &ReleaseOffer) -> Result<(Vec<u8>, String), String> {
            self.fetch_calls.set(self.fetch_calls.get() + 1);
            Err("fixture refuses to download".to_owned())
        }
    }

    /// An owned prefix with a selection and a separate data root.
    struct Fixture {
        prefix: tempfile::TempDir,
        data: tempfile::TempDir,
    }

    impl Fixture {
        fn selecting(current: &str, previous: Option<&str>) -> Self {
            let prefix = tempfile::tempdir().expect("prefix");
            let data = tempfile::tempdir().expect("data");
            fs::write(
                prefix.path().join("owner.json"),
                r#"{"schema":1,"owner":"hermes-agent-rs"}"#,
            )
            .expect("marker");
            let previous = match previous {
                Some(version) => {
                    format!(r#"{{"version":"{version}","sha256":"{SHA_B}"}}"#)
                }
                None => "null".to_owned(),
            };
            fs::write(
                prefix.path().join("selection.json"),
                format!(
                    r#"{{"schema":1,"current":{{"version":"{current}","sha256":"{SHA_A}"}},"previous":{previous}}}"#
                ),
            )
            .expect("selection");
            Self { prefix, data }
        }

        fn listing(&self) -> Vec<String> {
            let mut names: Vec<String> = fs::read_dir(self.prefix.path())
                .expect("read prefix")
                .map(|entry| {
                    entry
                        .expect("entry")
                        .file_name()
                        .to_string_lossy()
                        .into_owned()
                })
                .collect();
            names.sort();
            names
        }
    }

    fn run_update_args(
        source: &FakeSource,
        fixture: &Fixture,
        args: &UpdateArgs,
    ) -> (Result<(), String>, String) {
        let mut out = Vec::new();
        let result = futures_block(update_with(
            source,
            fixture.prefix.path(),
            fixture.data.path(),
            args,
            &mut out,
        ));
        (result, String::from_utf8(out).expect("utf8 output"))
    }

    fn futures_block<F: std::future::Future>(future: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime")
            .block_on(future)
    }

    #[test]
    fn managed_update_decision_refuses_implicit_downgrade() {
        use UpdateDecision::{Ahead, Apply, Current};
        // later
        assert_eq!(managed_update_decision("1.2.3", "1.2.4", false), Ok(Apply));
        assert_eq!(managed_update_decision("1.2.3", "2.0.0", false), Ok(Apply));
        assert_eq!(managed_update_decision("1.9.0", "1.10.0", false), Ok(Apply));
        // equal: a no-op unless forced
        assert_eq!(
            managed_update_decision("1.2.3", "1.2.3", false),
            Ok(Current)
        );
        assert_eq!(managed_update_decision("1.2.3", "1.2.3", true), Ok(Apply));
        // older: never, forced or not
        assert_eq!(managed_update_decision("1.2.3", "1.2.2", false), Ok(Ahead));
        assert_eq!(managed_update_decision("1.2.3", "1.2.2", true), Ok(Ahead));
        assert_eq!(managed_update_decision("1.10.0", "1.9.0", true), Ok(Ahead));
        // a version that cannot be compared is an error, not a guess
        assert!(managed_update_decision("1.2.3", "not-a-version", false).is_err());
    }

    #[test]
    fn check_reports_versions_without_locking_fetching_or_writing() {
        let fixture = Fixture::selecting("1.0.0", None);
        let before = fixture.listing();
        let source = FakeSource::offering("1.1.0");
        let args = UpdateArgs {
            check: true,
            ..UpdateArgs::default()
        };
        let (result, out) = run_update_args(&source, &fixture, &args);
        assert_eq!(result, Ok(()));
        assert!(out.contains("current version: 1.0.0"), "{out}");
        assert!(out.contains("latest version: 1.1.0"), "{out}");
        assert!(out.contains("update available: 1.1.0"), "{out}");
        assert_eq!(source.fetch_calls.get(), 0);
        assert_eq!(fixture.listing(), before, "check must not write or lock");
        assert!(!fixture.listing().contains(&".install.lock".to_owned()));
    }

    #[test]
    fn check_wording_for_current_and_ahead() {
        let fixture = Fixture::selecting("1.1.0", None);
        let args = UpdateArgs {
            check: true,
            ..UpdateArgs::default()
        };
        let (result, out) = run_update_args(&FakeSource::offering("1.1.0"), &fixture, &args);
        assert_eq!(result, Ok(()));
        assert!(out.contains("you're on the latest version"), "{out}");
        let (result, out) = run_update_args(&FakeSource::offering("1.0.0"), &fixture, &args);
        assert_eq!(result, Ok(()), "an ahead build is not a check failure");
        assert!(
            out.contains("ahead of the latest published release"),
            "{out}"
        );
    }

    #[test]
    fn update_refuses_downgrade_even_forced_without_fetch_or_lock() {
        let fixture = Fixture::selecting("2.0.0", None);
        let before = fixture.listing();
        for force in [false, true] {
            let source = FakeSource::offering("1.9.0");
            let args = UpdateArgs {
                force,
                ..UpdateArgs::default()
            };
            let (result, _out) = run_update_args(&source, &fixture, &args);
            let error = result.expect_err("a downgrade must be refused");
            assert!(error.contains("refusing to downgrade"), "{error}");
            assert_eq!(source.fetch_calls.get(), 0, "force={force}");
            assert_eq!(fixture.listing(), before, "force={force}");
        }
    }

    #[test]
    fn update_to_the_same_release_is_a_quiet_success() {
        let fixture = Fixture::selecting("1.0.0", None);
        let before = fixture.listing();
        let source = FakeSource::offering("1.0.0");
        let (result, out) = run_update_args(&source, &fixture, &UpdateArgs::default());
        assert_eq!(result, Ok(()));
        assert!(
            out.contains("you're on the latest version (1.0.0)"),
            "{out}"
        );
        assert_eq!(source.fetch_calls.get(), 0);
        assert_eq!(fixture.listing(), before);
    }

    #[test]
    fn newer_release_fetch_failure_changes_nothing_on_disk() {
        let fixture = Fixture::selecting("1.0.0", None);
        let before = fixture.listing();
        let source = FakeSource::offering("1.1.0");
        let (result, _out) = run_update_args(&source, &fixture, &UpdateArgs::default());
        let error = result.expect_err("fetch fails");
        assert!(error.contains("fixture refuses to download"), "{error}");
        assert_eq!(source.fetch_calls.get(), 1);
        assert_eq!(fixture.listing(), before, "fetch precedes the lock");
    }

    #[test]
    fn unsupported_flags_are_named_and_stop_before_any_work() {
        let fixture = Fixture::selecting("1.0.0", None);
        let cases = [
            (
                "--branch",
                UpdateArgs {
                    branch: Some("main".to_owned()),
                    ..UpdateArgs::default()
                },
            ),
            (
                "--channel",
                UpdateArgs {
                    channel: Some("stable".to_owned()),
                    ..UpdateArgs::default()
                },
            ),
            (
                "--yes",
                UpdateArgs {
                    yes: true,
                    ..UpdateArgs::default()
                },
            ),
        ];
        for (flag, args) in cases {
            let source = FakeSource::offering("9.9.9");
            let (result, _out) = run_update_args(&source, &fixture, &args);
            let error = result.expect_err("flag refused");
            assert!(error.starts_with(flag), "{flag}: {error}");
            assert_eq!(source.latest_calls.get(), 0);
        }
        let source = FakeSource::offering("9.9.9");
        let args = UpdateArgs {
            background: true,
            ..UpdateArgs::default()
        };
        let (result, _out) = run_update_args(&source, &fixture, &args);
        assert_eq!(result, Err(BACKGROUND_UNSUPPORTED.to_owned()));
        assert_eq!(source.latest_calls.get(), 0);
    }

    #[test]
    fn rollback_without_a_previous_release_errors_and_never_touches_the_network() {
        let fixture = Fixture::selecting("1.0.0", None);
        let source = FakeSource::offering("9.9.9");
        let args = UpdateArgs {
            rollback: true,
            ..UpdateArgs::default()
        };
        let (result, _out) = run_update_args(&source, &fixture, &args);
        let error = result.expect_err("nothing to roll back to");
        assert!(
            error.contains(hermes_installer::managed::NO_PREVIOUS_RELEASE),
            "{error}"
        );
        assert_eq!(source.latest_calls.get(), 0);
        assert_eq!(source.fetch_calls.get(), 0);
    }

    #[test]
    fn selection_is_required_before_update() {
        let prefix = tempfile::tempdir().expect("prefix");
        let data = tempfile::tempdir().expect("data");
        let source = FakeSource::offering("1.0.0");
        let mut out = Vec::new();
        let error = futures_block(update_with(
            &source,
            prefix.path(),
            data.path(),
            &UpdateArgs::default(),
            &mut out,
        ))
        .expect_err("no selection");
        assert!(error.contains("no selected release"), "{error}");
        assert_eq!(source.latest_calls.get(), 0);
    }

    #[test]
    fn default_prefix_follows_the_platform_home_and_must_be_absolute() {
        let env = |key: &str| match key {
            "HOME" => Some(OsString::from("/home/ada")),
            "LOCALAPPDATA" => Some(OsString::from("/appdata")),
            _ => None,
        };
        assert_eq!(
            default_prefix(false, &env),
            Ok(PathBuf::from("/home/ada/.local/share/hermes-agent-rs"))
        );
        assert_eq!(
            default_prefix(true, &env),
            Ok(PathBuf::from("/appdata/HermesAgentRs"))
        );
        let relative = |_: &str| Some(OsString::from("relative"));
        assert!(default_prefix(false, &relative).is_err());
        assert!(default_prefix(false, &|_: &str| None).is_err());
    }

    #[test]
    fn install_refuses_relative_prefix_and_bad_digest_before_reading_the_bundle() {
        let data = tempfile::tempdir().expect("data");
        let env = |_: &str| None;
        let mut out = Vec::new();
        let relative = InstallArgs {
            bundle: PathBuf::from("/definitely/missing.zip"),
            sha256: SHA_A.to_owned(),
            prefix: Some(PathBuf::from("relative/prefix")),
        };
        let error = run_install(&relative, data.path(), &env, &mut out).expect_err("relative");
        assert!(error.contains("must be an absolute path"), "{error}");
        let prefix = tempfile::tempdir().expect("prefix");
        let bad_digest = InstallArgs {
            bundle: PathBuf::from("/definitely/missing.zip"),
            sha256: "xyz".to_owned(),
            prefix: Some(prefix.path().join("p")),
        };
        let error = run_install(&bad_digest, data.path(), &env, &mut out).expect_err("digest");
        assert!(error.contains("--sha256"), "{error}");
        assert!(!prefix.path().join("p").exists(), "nothing may be created");
    }

    #[test]
    fn install_reads_the_bundle_before_creating_the_prefix() {
        let data = tempfile::tempdir().expect("data");
        let holder = tempfile::tempdir().expect("holder");
        let prefix = holder.path().join("prefix");
        let args = InstallArgs {
            bundle: holder.path().join("missing.zip"),
            sha256: SHA_A.to_owned(),
            prefix: Some(prefix.clone()),
        };
        let env = |_: &str| None;
        let mut out = Vec::new();
        let result = run_install(&args, data.path(), &env, &mut out);
        // Unsupported hosts fail earlier on the target; supported ones
        // fail on the missing file. Neither may create the prefix.
        assert!(result.is_err());
        assert!(!prefix.exists());
    }

    #[test]
    fn read_capped_enforces_the_limit_and_requires_a_regular_file() {
        let dir = tempfile::tempdir().expect("dir");
        let file = dir.path().join("b.zip");
        fs::write(&file, [7u8; 10]).expect("write");
        assert_eq!(read_capped(&file, 10), Ok(vec![7u8; 10]));
        let error = read_capped(&file, 9).expect_err("over cap");
        assert!(error.contains("limit"), "{error}");
        let error = read_capped(dir.path(), 10).expect_err("directory");
        assert!(
            error.contains("regular file") || error.contains("cannot"),
            "{error}"
        );
        assert!(read_capped(&dir.path().join("none"), 10).is_err());
    }
}
