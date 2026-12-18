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
//!
//! Uninstall (I14a): `uninstall` previews by default and mutates only
//! with `--yes`; see [`uninstall_with`].
//!
//! Restarts (I13a): changing the selection alone leaves running login
//! services on their old binaries. Under the prefix lock, before the
//! selection changes, the owned services running this prefix's stable
//! launcher are snapshotted; after the switch exactly those are
//! restarted and must prove the new release (loopback `/health` with
//! the exact version, a live TUI socket) before success is printed. A
//! failure reselects the exact prior selection and restarts the
//! original running set; both reasons are kept when recovery fails
//! too. With nothing running, the user is told to restart foreground
//! processes.

use std::cmp::Ordering;
use std::ffi::OsString;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use hermes_installer::install::InstallReceipt;
use hermes_installer::managed::{
    Generation, LAUNCHER_DIGEST_NAME, ManagedInstall, OWNER_MARKER, PAYLOAD_NAME, RECEIPT_NAME,
    RELEASES_DIR, REMOVE_JOURNAL_NAME, Selection, generation_path, launcher_path, launcher_target,
    managed_prefix, preview_remove, read_selection, retained_entries,
};
use hermes_installer::manifest::is_sha256_hex;
use hermes_installer::native_bundle::verify_native_bundle;
use hermes_installer::release::{ReleaseOffer, fetch_bundle, latest_release, native_target};
use hermes_installer::transport::sha256_hex_io;

use super::native_service::{self, OwnedServiceSnapshot};
use super::{DoctorCheck, DoctorVerdict, EffectivePaths, InstallArgs, REPO_VERSION, UpdateArgs};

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

/// The owned login services an update restarts; a seam so the flow
/// runs against a scripted service manager.
trait ServiceRestarts {
    /// The owned services of `prefix` and which of them run, captured
    /// before the selection changes.
    fn snapshot(&self, prefix: &Path) -> Result<Option<OwnedServiceSnapshot>, String>;
    /// Restart the components running in `snapshot` and prove they
    /// now run `expected`.
    async fn restart(&self, snapshot: &OwnedServiceSnapshot, expected: &str) -> Result<(), String>;
}

/// This host's service manager through `native_service`.
struct HostServices;

impl ServiceRestarts for HostServices {
    fn snapshot(&self, prefix: &Path) -> Result<Option<OwnedServiceSnapshot>, String> {
        native_service::owned_service_snapshot(prefix)
    }

    async fn restart(&self, snapshot: &OwnedServiceSnapshot, expected: &str) -> Result<(), String> {
        native_service::restart_owned_services(snapshot, expected).await
    }
}

/// The owned login services an uninstall removes; a seam so the flow
/// runs against a scripted service manager.
trait ServiceRemoval {
    /// The owned services of `prefix` (the group whose receipt names its
    /// exact stable launcher), or `None` when there are none.
    fn owned(&self, prefix: &Path) -> Result<Option<OwnedServiceSnapshot>, String>;
    /// Uninstall exactly that group.
    fn uninstall(&self, snapshot: &OwnedServiceSnapshot) -> Result<(), String>;
}

impl ServiceRemoval for HostServices {
    fn owned(&self, prefix: &Path) -> Result<Option<OwnedServiceSnapshot>, String> {
        native_service::owned_service_removal_snapshot(prefix)
    }

    fn uninstall(&self, snapshot: &OwnedServiceSnapshot) -> Result<(), String> {
        native_service::uninstall_owned_services(snapshot)
    }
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
        &HostServices,
        prefix,
        &paths.root,
        args,
        &mut std::io::stdout(),
    )
    .await
}

/// The managed update flow over an injected release feed, service
/// manager and output.
async fn update_with<S: ReleaseSource, R: ServiceRestarts>(
    source: &S,
    services: &R,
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
        return rollback(services, prefix, data_root, out).await;
    }
    if args.check {
        return check(source, prefix, out).await;
    }
    apply(source, services, prefix, data_root, args.force, out).await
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
async fn apply<S: ReleaseSource, R: ServiceRestarts>(
    source: &S,
    services: &R,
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
    let original = selected(install.prefix())?;
    let old = original.current.version.clone();
    if !proceed(&old, &offer.version, force, out)? {
        return Ok(());
    }
    let generation = install
        .stage(bytes, &sha256, Some(&offer.version), &target, unix_now()?)
        .map_err(|error| error.to_string())?;
    // What runs now, captured under the lock before the switch.
    let snapshot = services.snapshot(install.prefix())?;
    let selection = install
        .activate(&generation)
        .map_err(|error| error.to_string())?;
    let new = selection.current.version;
    settle(
        services,
        &install,
        &original,
        snapshot,
        Switch {
            new: &new,
            done: format!("Updated Hermes Agent {old} -> {new}"),
            failed: "Update failed",
        },
        out,
    )
    .await
}

/// The selection change [`settle`] finishes.
struct Switch<'a> {
    /// The version now selected.
    new: &'a str,
    /// Printed once the switch is complete.
    done: String,
    /// Prefix of the line printed after a successful recovery.
    failed: &'a str,
}

/// After the selection changed: restart and verify the services that
/// were running, then print success. When verification fails,
/// reselect exactly `original`, restart the original running set, and
/// report `<failed>; restored Hermes Agent <old>` only once that
/// recovery has itself verified. The returned error keeps the update's
/// failure and, when recovery fails too, the recovery's.
async fn settle<R: ServiceRestarts>(
    services: &R,
    install: &ManagedInstall,
    original: &Selection,
    snapshot: Option<OwnedServiceSnapshot>,
    switch: Switch<'_>,
    out: &mut dyn Write,
) -> Result<(), String> {
    let Some(snapshot) = snapshot.filter(|snapshot| !snapshot.is_idle()) else {
        emit(out, &switch.done)?;
        return emit(
            out,
            &format!(
                "Restart any foreground Hermes processes to use {}",
                switch.new
            ),
        );
    };
    let failure = match services.restart(&snapshot, switch.new).await {
        Ok(()) => return emit(out, &switch.done),
        Err(reason) => format!(
            "Hermes Agent {} failed verification after it was selected: {reason}",
            switch.new
        ),
    };
    let old = &original.current.version;
    if let Err(error) = install.restore_selection(original) {
        return Err(format!(
            "{failure}; recovery also failed: could not reselect Hermes Agent {old}: {error}"
        ));
    }
    if let Err(error) = services.restart(&snapshot, old).await {
        return Err(format!(
            "{failure}; recovery also failed: Hermes Agent {old} is selected again, but its services did not verify: {error}"
        ));
    }
    emit(
        out,
        &format!("{}; restored Hermes Agent {old}", switch.failed),
    )?;
    Err(failure)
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

/// `update --rollback`: swap the selection back, then restart and
/// verify like an update. No network beyond the loopback health check.
async fn rollback<R: ServiceRestarts>(
    services: &R,
    prefix: &Path,
    data_root: &Path,
    out: &mut dyn Write,
) -> Result<(), String> {
    let install = ManagedInstall::lock(prefix, data_root).map_err(|error| error.to_string())?;
    let original = selected(install.prefix())?;
    let old = original.current.version.clone();
    let snapshot = services.snapshot(install.prefix())?;
    let selection = install.rollback().map_err(|error| error.to_string())?;
    let new = selection.current.version;
    settle(
        services,
        &install,
        &original,
        snapshot,
        Switch {
            new: &new,
            done: format!("Rolled back Hermes Agent {old} -> {new}"),
            failed: "Rollback failed",
        },
        out,
    )
    .await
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

/// The line that ends an `uninstall` preview.
const UNINSTALL_RUN_LINE: &str = "Run hermes-agent uninstall --yes to remove these files";

/// Everything one `uninstall` run is asked to do.
struct UninstallRequest<'a> {
    /// `--prefix`, when given.
    prefix: Option<&'a Path>,
    /// `--yes`: without it the run only previews.
    yes: bool,
    /// The running executable, which names its own managed prefix.
    exe: &'a Path,
    /// Environment lookup for the default prefix.
    env: &'a dyn Fn(&str) -> Option<OsString>,
    /// The effective Hermes root (user data) of the invoking profile.
    data_root: &'a Path,
    /// Windows cannot delete a running executable.
    windows: bool,
}

/// `hermes-agent uninstall [--prefix PATH] [--yes]`.
pub(crate) fn uninstall_command(prefix: Option<&Path>, yes: bool, profile: &str) -> ExitCode {
    let fail = |error: String| {
        eprintln!("hermes-agent uninstall: {error}");
        ExitCode::FAILURE
    };
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(error) => return fail(format!("cannot locate the running executable: {error}")),
    };
    let resolver = super::HomeResolver::<super::ProcessEnv>::process();
    let paths = match super::effective_profile_paths(&resolver, profile) {
        Ok(paths) => paths,
        Err(error) => return fail(error),
    };
    let env = |key: &str| std::env::var_os(key);
    let request = UninstallRequest {
        prefix,
        yes,
        exe: &exe,
        env: &env,
        data_root: &paths.root,
        windows: cfg!(windows),
    };
    match uninstall_with(&HostServices, &request, &mut std::io::stdout()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => fail(error),
    }
}

/// The prefix an uninstall acts on: `--prefix`, else the managed prefix
/// of the running executable, else the default. A managed layout that
/// fails validation is an error, never a fallback to the default.
fn uninstall_prefix(request: &UninstallRequest<'_>) -> Result<PathBuf, String> {
    if let Some(prefix) = request.prefix {
        if !prefix.is_absolute() {
            return Err(format!(
                "--prefix {} must be an absolute path",
                prefix.display()
            ));
        }
        return Ok(prefix.to_path_buf());
    }
    match managed_prefix(request.exe) {
        Ok(Some(prefix)) => Ok(prefix),
        Ok(None) => default_prefix(request.windows, request.env),
        Err(error) => Err(format!("managed installation is not usable: {error}")),
    }
}

/// True when `prefix` carries the owner marker: only then is it ours to
/// preview or lock. A missing prefix, a source checkout and any other
/// directory without the marker are not, and are never touched.
fn has_owner_marker(prefix: &Path) -> Result<bool, String> {
    match std::fs::symlink_metadata(prefix.join(OWNER_MARKER)) {
        Ok(_) => Ok(true),
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            Ok(false)
        }
        Err(error) => Err(format!("cannot inspect {}: {error}", prefix.display())),
    }
}

/// Whether `exe` runs from inside `prefix`. Unresolvable paths count as
/// inside: the caller only uses this to refuse.
fn exe_inside_prefix(exe: &Path, prefix: &Path) -> bool {
    match (std::fs::canonicalize(exe), std::fs::canonicalize(prefix)) {
        (Ok(exe), Ok(prefix)) => exe.starts_with(prefix),
        _ => true,
    }
}

/// `uninstall`: preview, or remove with `--yes`.
///
/// Without `--yes` it prints what would go and changes nothing: it takes
/// no lock and touches no registration. With `--yes`, and only for a
/// prefix that already carries the owner marker, under the prefix lock:
///
/// 1. the owned service group — the units whose receipt names this
///    prefix's exact stable launcher, identified and uninstalled with
///    the home root recorded in that receipt — is removed first, and a
///    manager failure stops here with the payload untouched;
/// 2. a gateway that still holds the lock of the recorded home or of
///    the effective root refuses the removal;
/// 3. only then the proven-owned payload goes
///    ([`ManagedInstall::remove`]); user data and units of other
///    installs are never touched.
fn uninstall_with<S: ServiceRemoval>(
    services: &S,
    request: &UninstallRequest<'_>,
    out: &mut dyn Write,
) -> Result<(), String> {
    let prefix = uninstall_prefix(request)?;
    if !has_owner_marker(&prefix)? {
        return Err(format!(
            "no managed Hermes Agent installation found at {}; nothing was removed (a source checkout is never touched)",
            prefix.display()
        ));
    }
    // Read-only: refuses a prefix that is not ours, a link below it, or an
    // owned file whose bytes changed, before anything else happens.
    let files = preview_remove(&prefix, request.data_root).map_err(|error| error.to_string())?;
    if !request.yes {
        return preview(services, request, &prefix, &files, out);
    }
    if request.windows && exe_inside_prefix(request.exe, &prefix) {
        return Err(format!(
            "this executable runs from inside {prefix}, and Windows cannot delete a running program; run install.ps1 -Uninstall -Prefix {prefix} from outside that directory",
            prefix = prefix.display()
        ));
    }

    let install =
        ManagedInstall::lock(&prefix, request.data_root).map_err(|error| error.to_string())?;
    let prefix = install.prefix().to_path_buf();
    // Identified under the lock, so no update changes the answer.
    let group = services.owned(&prefix)?;
    let home = group
        .as_ref()
        .map_or(request.data_root, OwnedServiceSnapshot::home)
        .to_path_buf();
    let mut homes = vec![home.clone()];
    if home != request.data_root {
        homes.push(request.data_root.to_path_buf());
        // The recorded home must not overlap the prefix either.
        preview_remove(&prefix, &home).map_err(|error| error.to_string())?;
    }
    // Everything the removal will refuse, refused before the first side
    // effect: the payload is checked again under the lock.
    preview_remove(&prefix, request.data_root).map_err(|error| error.to_string())?;

    // A gateway nothing of ours runs is a foreground one: refuse now,
    // before any service is touched. A running owned service holds the
    // lock itself and is checked after it is uninstalled.
    if group.as_ref().is_none_or(OwnedServiceSnapshot::is_idle)
        && let Some(busy) = active_gateway_home(&homes)
    {
        return Err(gateway_running(busy, false));
    }
    if let Some(group) = &group {
        services.uninstall(group).map_err(|error| {
            format!(
                "could not uninstall the login services: {error}; the Hermes Agent files in {} were not touched",
                prefix.display()
            )
        })?;
    }
    if let Some(busy) = active_gateway_home(&homes) {
        return Err(gateway_running(busy, group.is_some()));
    }

    install.remove().map_err(|error| error.to_string())?;
    for kept in retained_entries(&prefix).map_err(|error| error.to_string())? {
        emit(
            out,
            &format!("Kept {} (Hermes Agent did not install it)", kept.display()),
        )?;
    }
    emit(
        out,
        &format!(
            "Removed Hermes Agent binaries. User data remains at {}.",
            home.display()
        ),
    )
}

/// The `uninstall` preview: the files, a note when login services would
/// go too, and the run line last. Read-only.
fn preview<S: ServiceRemoval>(
    services: &S,
    request: &UninstallRequest<'_>,
    prefix: &Path,
    files: &[PathBuf],
    out: &mut dyn Write,
) -> Result<(), String> {
    emit(
        out,
        &format!(
            "Hermes Agent files that would be removed from {}:",
            prefix.display()
        ),
    )?;
    for file in files {
        emit(out, &format!("  {}", file.display()))?;
    }
    match services.owned(prefix) {
        Ok(Some(group)) => emit(
            out,
            &format!(
                "The login services installed for {} would be uninstalled first.",
                group.home().display()
            ),
        )?,
        Ok(None) => {}
        Err(error) => emit(
            out,
            &format!("Login services could not be inspected: {error}"),
        )?,
    }
    emit(
        out,
        &format!(
            "User data under {} is not removed.",
            request.data_root.display()
        ),
    )?;
    if let Some(explicit) = request.prefix {
        emit(
            out,
            &format!("Add --prefix {} to the command below.", explicit.display()),
        )?;
    }
    emit(out, UNINSTALL_RUN_LINE)
}

/// The first of `homes` whose gateway lock some process holds.
fn active_gateway_home(homes: &[PathBuf]) -> Option<&Path> {
    homes
        .iter()
        .map(PathBuf::as_path)
        .find(|home| hermes_daemon::pid_lock::is_lock_active(home))
}

/// The refusal for a gateway that still runs. `services_removed` says
/// whether the login services were already uninstalled.
fn gateway_running(home: &Path, services_removed: bool) -> String {
    let state = if services_removed {
        "the login services were uninstalled, but the Hermes Agent files are untouched"
    } else {
        "nothing was changed"
    };
    format!(
        "a Hermes gateway is still running for {} (it holds the gateway lock); {state}. Stop it with hermes-agent gateway stop, then run uninstall again",
        home.display()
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

/// The `doctor` row this module owns.
const DOCTOR_CHECK_NAME: &str = "native_install";

/// What `doctor` says when a removal journal is still on disk.
const DOCTOR_INCOMPLETE_UNINSTALL: &str =
    "uninstall incomplete; rerun hermes-agent uninstall --yes";

/// The only receipt schema `hermes_installer::managed` writes and accepts;
/// that module keeps the constant private.
const DOCTOR_RECEIPT_SCHEMA: u32 = 1;

/// Receipts hold a handful of fields; the installer reads them with the
/// same bound.
const DOCTOR_RECEIPT_MAX_BYTES: u64 = 64 * 1024;

/// `launcher.sha256` is 64 hex characters and a newline.
const DOCTOR_DIGEST_MAX_BYTES: u64 = 128;

/// `doctor`'s managed-install row for the running executable `exe`.
///
/// SKIP when `exe` is not inside a managed prefix (a source build), FAIL
/// when the owned install is unusable or an uninstall was interrupted,
/// PASS with the current and rollback versions otherwise. Read-only: it
/// takes no lock, writes nothing and never touches the network.
pub(crate) fn doctor_native_install(exe: &Path) -> DoctorCheck {
    doctor_native_install_with(exe, REPO_VERSION.trim())
}

/// [`doctor_native_install`] with the running version supplied.
fn doctor_native_install_with(exe: &Path, running: &str) -> DoctorCheck {
    let (verdict, detail) = match inspect_native_install(exe, running) {
        Ok(None) => (
            DoctorVerdict::Skip,
            format!(
                "{} is not inside a managed native install; skipped",
                exe.display()
            ),
        ),
        Ok(Some(detail)) => (DoctorVerdict::Pass, detail),
        Err(detail) => (DoctorVerdict::Fail, detail),
    };
    DoctorCheck {
        name: DOCTOR_CHECK_NAME,
        verdict,
        detail,
    }
}

/// `Ok(None)` for a source build, `Ok(Some(detail))` for a usable install,
/// `Err(detail)` for an owned install that is not usable.
fn inspect_native_install(exe: &Path, running: &str) -> Result<Option<String>, String> {
    // A removal that stopped half way may have deleted the very files the
    // checks below need, so its journal is looked for first and by layout.
    let resolved = std::fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
    let layout = layout_prefix(&resolved);
    if let Some(prefix) = &layout
        && uninstall_interrupted(prefix)?
    {
        return Err(DOCTOR_INCOMPLETE_UNINSTALL.to_owned());
    }
    let prefix = match managed_prefix(exe) {
        Ok(Some(prefix)) => prefix,
        Ok(None) => return Ok(None),
        Err(error) => {
            let missing = matches!(
                std::fs::symlink_metadata(exe),
                Err(ref e) if e.kind() == std::io::ErrorKind::NotFound
            );
            return Err(if missing && layout.is_some() {
                format!(
                    "the running executable {} is missing from its managed installation",
                    exe.display()
                )
            } else {
                format!("managed installation is not usable: {error}")
            });
        }
    };
    let selection = read_selection(&prefix)
        .map_err(|error| error.to_string())?
        .ok_or_else(|| format!("{} has no selected release", prefix.display()))?;
    check_launcher(&prefix)?;
    let target = native_target().map_err(|error| error.to_string())?;

    // The selected generation: owner marker, selection, receipt and an
    // ordinary executable agent, then every payload file against its manifest.
    launcher_target(&launcher_path(&prefix)).map_err(|error| {
        format!(
            "selected release {} is not usable: {error}",
            selection.current.version
        )
    })?;
    check_generation(&prefix, &selection.current, target).map_err(|error| {
        format!(
            "selected release {} is not usable: {error}",
            selection.current.version
        )
    })?;
    let previous = match &selection.previous {
        Some(previous) => {
            check_generation(&prefix, previous, target).map_err(|error| {
                format!(
                    "rollback release {} is not usable: {error}",
                    previous.version
                )
            })?;
            previous.version.as_str()
        }
        None => "none",
    };
    let mut detail = format!(
        "managed install at {}: current {}, previous {previous}",
        prefix.display(),
        selection.current.version
    );
    if selection.current.version != running {
        detail.push_str(&format!(
            "; this process runs {running} but {} is selected: restart hermes-agent to use it",
            selection.current.version
        ));
    }
    Ok(Some(detail))
}

/// The prefix `exe` would belong to by its path alone:
/// `<prefix>/releases/<generation>/payload/bin/<file>`.
fn layout_prefix(exe: &Path) -> Option<PathBuf> {
    let named = |path: &Path, name: &str| path.file_name().is_some_and(|n| n == name);
    let bin = exe.parent()?;
    let payload = bin.parent()?;
    let generation = payload.parent()?;
    let releases = generation.parent()?;
    let prefix = releases.parent()?;
    (named(bin, "bin") && named(payload, PAYLOAD_NAME) && named(releases, RELEASES_DIR))
        .then(|| prefix.to_path_buf())
}

/// Whether an owned `prefix` still holds a removal journal. A prefix
/// without the owner marker is not ours and never reported.
fn uninstall_interrupted(prefix: &Path) -> Result<bool, String> {
    if !has_owner_marker(prefix)? {
        return Ok(false);
    }
    match std::fs::symlink_metadata(prefix.join(REMOVE_JOURNAL_NAME)) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(format!(
            "cannot inspect {} in {}: {error}",
            REMOVE_JOURNAL_NAME,
            prefix.display()
        )),
    }
}

/// An ordinary file at `path`, never a link.
fn doctor_regular_file(path: &Path, what: &str) -> Result<(), String> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => Ok(()),
        Ok(_) => Err(format!("{what} {} is not a regular file", path.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            Err(format!("{what} {} is missing", path.display()))
        }
        Err(error) => Err(format!("cannot inspect {what} {}: {error}", path.display())),
    }
}

/// The stable launcher is the one `launcher.sha256` recorded.
fn check_launcher(prefix: &Path) -> Result<(), String> {
    let digest_path = prefix.join(LAUNCHER_DIGEST_NAME);
    doctor_regular_file(&digest_path, LAUNCHER_DIGEST_NAME)?;
    let bytes = read_capped(&digest_path, DOCTOR_DIGEST_MAX_BYTES)?;
    let text = String::from_utf8_lossy(&bytes);
    let recorded = text.strip_suffix('\n').unwrap_or(&text);
    if !is_sha256_hex(recorded) || recorded != recorded.to_ascii_lowercase() {
        return Err(format!(
            "{LAUNCHER_DIGEST_NAME} in {} is malformed",
            prefix.display()
        ));
    }
    let launcher = launcher_path(prefix);
    doctor_regular_file(&launcher, "launcher")?;
    let mut file = File::open(&launcher)
        .map_err(|error| format!("cannot open launcher {}: {error}", launcher.display()))?;
    let actual = sha256_hex_io(&mut file)
        .map_err(|error| format!("cannot read launcher {}: {error}", launcher.display()))?;
    if actual != recorded {
        return Err(format!(
            "launcher {} has digest {actual} but {LAUNCHER_DIGEST_NAME} records {recorded}",
            launcher.display()
        ));
    }
    Ok(())
}

/// One installed generation: a plain directory whose receipt records its
/// digest, and a payload that verifies against its own manifest for this
/// host and exactly this version.
fn check_generation(prefix: &Path, generation: &Generation, target: &str) -> Result<(), String> {
    let dest = generation_path(prefix, generation).map_err(|error| error.to_string())?;
    match std::fs::symlink_metadata(&dest) {
        Ok(meta) if meta.is_dir() => {}
        Ok(_) => return Err(format!("{} is not a plain directory", dest.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(format!("{} is not installed", dest.display()));
        }
        Err(error) => return Err(format!("cannot inspect {}: {error}", dest.display())),
    }
    let receipt_path = dest.join(RECEIPT_NAME);
    doctor_regular_file(&receipt_path, RECEIPT_NAME)?;
    let bytes = read_capped(&receipt_path, DOCTOR_RECEIPT_MAX_BYTES)?;
    let receipt: InstallReceipt = serde_json::from_slice(&bytes)
        .map_err(|error| format!("{RECEIPT_NAME} in {} is malformed: {error}", dest.display()))?;
    if receipt.schema_version != DOCTOR_RECEIPT_SCHEMA {
        return Err(format!(
            "{RECEIPT_NAME} in {} has unsupported schema {}",
            dest.display(),
            receipt.schema_version
        ));
    }
    if receipt.sha256 != generation.sha256 {
        return Err(format!(
            "{RECEIPT_NAME} in {} records digest {} but the generation is {}",
            dest.display(),
            receipt.sha256,
            generation.sha256
        ));
    }
    let payload = dest.join(PAYLOAD_NAME);
    match std::fs::symlink_metadata(&payload) {
        Ok(meta) if meta.is_dir() => {}
        Ok(_) => return Err(format!("{} is not a plain directory", payload.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(format!("payload {} is missing", payload.display()));
        }
        Err(error) => return Err(format!("cannot inspect {}: {error}", payload.display())),
    }
    verify_native_bundle(&payload, Some(&generation.version), target)
        .map(|_| ())
        .map_err(|error| error.to_string())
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
    selected(prefix).map(|selection| selection.current.version)
}

/// The whole selection in `prefix`; an error when none is selected.
fn selected(prefix: &Path) -> Result<Selection, String> {
    read_selection(prefix)
        .map_err(|error| error.to_string())?
        .ok_or_else(|| {
            format!(
                "{} has no selected release; run hermes-agent install first",
                prefix.display()
            )
        })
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

    /// No login services at all: the snapshot is always empty, so a
    /// restart can never be asked for.
    struct NoServices;

    impl ServiceRestarts for NoServices {
        fn snapshot(&self, _prefix: &Path) -> Result<Option<OwnedServiceSnapshot>, String> {
            Ok(None)
        }

        async fn restart(
            &self,
            _snapshot: &OwnedServiceSnapshot,
            _expected: &str,
        ) -> Result<(), String> {
            Err("NoServices never restarts anything".to_owned())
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
            &NoServices,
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
            &NoServices,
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

    /// Update + restart against a real managed prefix (real bundles,
    /// real selection and launcher), a scripted systemd user manager,
    /// and a loopback fake gateway `/health`. Nothing here reaches a
    /// real service manager or any non-loopback network.
    #[cfg(unix)]
    mod restarts {
        use super::super::*;
        use crate::native_service::{self, OwnedServiceSnapshot, RestartPolicy, UnixPlatform};
        use hermes_installer::extract::{BundleEntry, write_bundle_zip};
        use hermes_installer::managed::{
            SELECTION_NAME, Selection, generation_path, preview_remove,
        };
        use hermes_installer::manifest::{BundleManifest, ManifestFile};
        use hermes_installer::service_files::ServiceFiles;
        use hermes_installer::service_manager::{Manager, ManagerOutput};
        use hermes_installer::transport::sha256_hex;
        use hermes_installer::units::{
            NATIVE_DASHBOARD_SOCKET, NATIVE_GATEWAY_SERVICE, NATIVE_TUI_GATEWAY_SERVICE,
            NativeServices, ServicePlatform,
        };
        use hermes_installer::{InstallerError, InstallerResult};
        use std::collections::BTreeMap;
        use std::fs;
        use std::net::{SocketAddr, TcpListener, TcpStream};
        use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
        use std::sync::{Arc, Mutex};
        use std::time::Duration;

        const V1: &str = "0.19.37";
        const V2: &str = "0.19.38";
        const EXE: &str = if cfg!(windows) { ".exe" } else { "" };
        const GATEWAY_PID: u32 = 4100;
        const TUI_PID: u32 = 4200;
        /// Short budgets so a failing health check gives up quickly.
        const TEST_POLICY: RestartPolicy = RestartPolicy {
            deadline: Duration::from_millis(900),
            interval: Duration::from_millis(20),
            request_timeout: Duration::from_millis(300),
        };

        /// How the first (or every) gateway restart misbehaves.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Fault {
            /// `/health` keeps answering the old release's version.
            StaleVersion,
            /// `/health` answers 200 for a different product.
            WrongOwner,
            /// The job is left stopped by the manager.
            StoppedJob,
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Faults {
            None,
            /// Only the update's restart fails; recovery works.
            Once(Fault),
            /// Every restart fails, recovery included.
            Always(Fault),
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Tui {
            Running,
            Stopped,
            /// Running, but loaded from a unit file outside the managed
            /// directory: someone else's unit under our name.
            Foreign,
        }

        #[derive(Clone, Debug)]
        struct Unit {
            fragment: String,
            active: String,
            pid: u32,
        }

        /// Everything the fakes share.
        struct World {
            prefix: PathBuf,
            units: BTreeMap<String, Unit>,
            status: String,
            platform: String,
            version: String,
            faults: Faults,
            gateway_restarts: u32,
            /// The manager verb (`stop`, `disable`, ...) that exits 1.
            manager_fail: Option<&'static str>,
            /// Whether the stable launcher still existed at each `stop`.
            launcher_at_stop: Vec<bool>,
            /// The directory the owned unit files live in.
            units_dir: PathBuf,
            calls: Vec<String>,
            health_requests: Vec<String>,
        }

        impl World {
            fn restart(&mut self, unit: &str) -> i32 {
                if unit == NATIVE_TUI_GATEWAY_SERVICE {
                    let tui = self.units.get_mut(unit).expect("tui unit");
                    tui.active = "active".into();
                    tui.pid += 100;
                    return 0;
                }
                if unit != NATIVE_GATEWAY_SERVICE {
                    return 1;
                }
                self.gateway_restarts += 1;
                // The launcher starts whatever is selected right now.
                let selected = hermes_installer::managed::read_selection(&self.prefix)
                    .expect("selection")
                    .expect("selected")
                    .current
                    .version;
                let fault = match self.faults {
                    Faults::None => None,
                    Faults::Once(fault) if self.gateway_restarts == 1 => Some(fault),
                    Faults::Once(_) => None,
                    Faults::Always(fault) => Some(fault),
                };
                let gateway = self.units.get_mut(unit).expect("gateway unit");
                gateway.active = "active".into();
                gateway.pid = GATEWAY_PID + 100 * self.gateway_restarts;
                self.status = "ok".into();
                self.platform = "hermes-agent".into();
                match fault {
                    None => self.version = selected,
                    Some(Fault::StaleVersion) => {}
                    Some(Fault::WrongOwner) => {
                        self.platform = "hermes-dashboard".into();
                        self.version = selected;
                    }
                    Some(Fault::StoppedJob) => {
                        gateway.active = "failed".into();
                        gateway.pid = 0;
                    }
                }
                0
            }

            fn health_body(&self) -> String {
                serde_json::json!({
                    "status": self.status,
                    "platform": self.platform,
                    "version": self.version,
                })
                .to_string()
            }

            fn restarts_of(&self, unit: &str) -> usize {
                let call = format!("systemctl --user restart {unit}");
                self.calls.iter().filter(|c| **c == call).count()
            }
        }

        /// A scripted systemd user manager over the shared world.
        #[derive(Clone)]
        struct FakeSystemd(Arc<Mutex<World>>);

        impl Manager for FakeSystemd {
            fn run(
                &self,
                program: &str,
                args: &[&str],
                _timeout: Duration,
            ) -> InstallerResult<ManagerOutput> {
                let mut world = self.0.lock().expect("world");
                world.calls.push(format!("{program} {}", args.join(" ")));
                let output = |code: i32, stdout: String| Ok(ManagerOutput { code, stdout });
                match (program, args) {
                    ("id", ["-u"]) => output(0, "1000\n".into()),
                    ("systemctl", ["--user", "--no-pager", "show", unit, _properties]) => {
                        let text = match world.units.get(*unit) {
                            Some(state) => format!(
                                "LoadState=loaded\nActiveState={}\nSubState=running\nMainPID={}\nFragmentPath={}\n",
                                state.active, state.pid, state.fragment
                            ),
                            None => "LoadState=not-found\nActiveState=inactive\nSubState=dead\nMainPID=0\nFragmentPath=\n".into(),
                        };
                        output(0, text)
                    }
                    ("systemctl", ["--user", "restart", unit]) => {
                        let code = world.restart(unit);
                        output(code, String::new())
                    }
                    (
                        "systemctl",
                        [
                            "--user",
                            verb @ ("stop" | "disable" | "daemon-reload"),
                            names @ ..,
                        ],
                    ) => {
                        if world.manager_fail == Some(*verb) {
                            return output(1, String::new());
                        }
                        match *verb {
                            "stop" => {
                                let present = launcher_path(&world.prefix).is_file();
                                world.launcher_at_stop.push(present);
                                for name in names {
                                    if let Some(unit) = world.units.get_mut(*name) {
                                        unit.active = "inactive".into();
                                        unit.pid = 0;
                                    }
                                }
                            }
                            "daemon-reload" => {
                                // A reload forgets managed units whose
                                // file is gone.
                                let dir = world.units_dir.clone();
                                world.units.retain(|_, unit| {
                                    let fragment = Path::new(&unit.fragment);
                                    !fragment.starts_with(&dir) || fragment.exists()
                                });
                            }
                            _ => {}
                        }
                        output(0, String::new())
                    }
                    _ => Err(InstallerError::Io(std::io::Error::other(format!(
                        "unexpected manager command {program} {args:?}"
                    )))),
                }
            }
        }

        /// A blocking loopback HTTP server answering every request with
        /// the world's current `/health` body.
        struct HealthServer {
            addr: SocketAddr,
            stop: Arc<AtomicBool>,
        }

        impl HealthServer {
            fn start(world: Arc<Mutex<World>>) -> Self {
                let listener = TcpListener::bind("127.0.0.1:0").expect("bind health");
                let addr = listener.local_addr().expect("addr");
                let stop = Arc::new(AtomicBool::new(false));
                let flag = Arc::clone(&stop);
                std::thread::spawn(move || {
                    for stream in listener.incoming() {
                        if flag.load(AtomicOrdering::SeqCst) {
                            return;
                        }
                        let Ok(mut stream) = stream else { continue };
                        let mut request = Vec::new();
                        let mut chunk = [0u8; 1024];
                        while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                            match stream.read(&mut chunk) {
                                Ok(0) | Err(_) => break,
                                Ok(n) => request.extend_from_slice(&chunk[..n]),
                            }
                        }
                        let line = String::from_utf8_lossy(&request)
                            .lines()
                            .next()
                            .unwrap_or_default()
                            .to_owned();
                        let body = {
                            let mut world = world.lock().expect("world");
                            world.health_requests.push(line);
                            world.health_body()
                        };
                        let response = format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(response.as_bytes());
                    }
                });
                Self { addr, stop }
            }
        }

        impl Drop for HealthServer {
            fn drop(&mut self) {
                self.stop.store(true, AtomicOrdering::SeqCst);
                // Wake the accept loop so the thread sees the flag.
                let _ = TcpStream::connect(self.addr);
            }
        }

        /// The services seam backed by the real snapshot and restart
        /// logic over the fakes.
        struct FakeServices {
            manager: FakeSystemd,
            units: PathBuf,
        }

        impl ServiceRestarts for FakeServices {
            fn snapshot(&self, prefix: &Path) -> Result<Option<OwnedServiceSnapshot>, String> {
                native_service::snapshot_with(
                    &self.manager,
                    UnixPlatform::Systemd,
                    &self.units,
                    prefix,
                )
            }

            async fn restart(
                &self,
                snapshot: &OwnedServiceSnapshot,
                expected: &str,
            ) -> Result<(), String> {
                native_service::restart_with(&self.manager, snapshot, expected, &TEST_POLICY).await
            }
        }

        impl ServiceRemoval for FakeServices {
            fn owned(&self, prefix: &Path) -> Result<Option<OwnedServiceSnapshot>, String> {
                native_service::removal_snapshot_with(
                    &self.manager,
                    UnixPlatform::Systemd,
                    &self.units,
                    prefix,
                )
            }

            fn uninstall(&self, snapshot: &OwnedServiceSnapshot) -> Result<(), String> {
                native_service::uninstall_with(&self.manager, snapshot)
            }
        }

        /// A valid native bundle for this host.
        pub(super) fn host_bundle(version: &str) -> Vec<u8> {
            let target = hermes_installer::release::native_target().expect("supported host");
            let release =
                format!("{{\"schema\":1,\"version\":\"{version}\",\"target\":\"{target}\"}}");
            let files: Vec<(String, Vec<u8>, bool)> = vec![
                (
                    format!("bin/hermes-agent{EXE}"),
                    format!("\x7fELF agent {version}").into_bytes(),
                    true,
                ),
                (
                    format!("bin/hermes-launcher{EXE}"),
                    b"\x7fELF stable launcher".to_vec(),
                    true,
                ),
                ("lib/.keep".into(), Vec::new(), false),
                (
                    "share/LICENSE".into(),
                    b"MIT OR Apache-2.0\n".to_vec(),
                    false,
                ),
                ("share/release.json".into(), release.into_bytes(), false),
            ];
            let mut manifest = BundleManifest::new();
            for (path, data, executable) in &files {
                manifest.files.push(ManifestFile {
                    path: path.clone(),
                    sha256: sha256_hex(data),
                    size: data.len() as u64,
                    executable: cfg!(unix) && *executable,
                });
            }
            manifest.files.sort_by(|a, b| a.path.cmp(&b.path));
            let mut entries: Vec<BundleEntry> = files
                .into_iter()
                .map(|(name, data, executable)| BundleEntry {
                    name,
                    data,
                    executable,
                })
                .collect();
            entries.push(BundleEntry {
                name: "share/manifest.json".into(),
                data: manifest.render_json().expect("render").into_bytes(),
                executable: false,
            });
            write_bundle_zip(&entries).expect("zip")
        }

        /// Offers `V2` and serves its real bundle.
        struct BundleSource;

        impl ReleaseSource for BundleSource {
            fn target(&self) -> Result<String, String> {
                hermes_installer::release::native_target()
                    .map(str::to_owned)
                    .map_err(|error| error.to_string())
            }

            async fn latest(&self, target: &str) -> Result<ReleaseOffer, String> {
                let asset = format!("hermes-agent-rs-{V2}-{target}.zip");
                let url = |name: &str| {
                    reqwest::Url::parse(&format!(
                        "https://github.com/michelabboud/hermes-agent-rs/releases/download/checkpoint/{V2}/{name}"
                    ))
                    .expect("fixture url")
                };
                Ok(ReleaseOffer {
                    version: V2.to_owned(),
                    asset_name: asset.clone(),
                    bundle_url: url(&asset),
                    sums_url: url("SHA256SUMS"),
                })
            }

            async fn fetch(&self, _offer: &ReleaseOffer) -> Result<(Vec<u8>, String), String> {
                let bytes = host_bundle(V2);
                let digest = sha256_hex(&bytes);
                Ok((bytes, digest))
            }
        }

        struct Scene {
            _tmp: tempfile::TempDir,
            /// The scene's canonical root: prefix, data, units, home.
            base: PathBuf,
            /// The Hermes root the owned units were installed for.
            home: PathBuf,
            /// An executable that is not in any managed prefix.
            checkout: PathBuf,
            prefix: PathBuf,
            data: PathBuf,
            world: Arc<Mutex<World>>,
            services: FakeServices,
            _health: HealthServer,
            _tui: TcpListener,
            _dashboard: TcpListener,
        }

        impl Scene {
            /// A prefix selecting `V1`, owned units whose receipt runs
            /// `exec` (the prefix's stable launcher unless overridden),
            /// a listening dashboard socket, and the given job states.
            fn new(gateway_running: bool, tui: Tui, exec: Option<PathBuf>, faults: Faults) -> Self {
                let tmp = tempfile::tempdir().expect("tempdir");
                let base = fs::canonicalize(tmp.path()).expect("canonical");
                let prefix = base.join("managed");
                let data = base.join("data");
                let units = base.join("units");
                fs::create_dir_all(&units).expect("units");
                {
                    let install = ManagedInstall::lock(&prefix, &data).expect("lock");
                    let bytes = host_bundle(V1);
                    let digest = sha256_hex(&bytes);
                    let target =
                        hermes_installer::release::native_target().expect("supported host");
                    let generation = install
                        .stage(bytes, &digest, Some(V1), target, 100)
                        .expect("stage v1");
                    install.activate(&generation).expect("activate v1");
                }
                let world = Arc::new(Mutex::new(World {
                    prefix: prefix.clone(),
                    units: BTreeMap::new(),
                    status: "ok".into(),
                    platform: "hermes-agent".into(),
                    version: V1.into(),
                    faults,
                    gateway_restarts: 0,
                    manager_fail: None,
                    launcher_at_stop: Vec::new(),
                    units_dir: units.clone(),
                    calls: Vec::new(),
                    health_requests: Vec::new(),
                }));
                let health = HealthServer::start(Arc::clone(&world));
                let tui_listener = TcpListener::bind("127.0.0.1:0").expect("bind tui");
                let dashboard = TcpListener::bind("127.0.0.1:0").expect("bind dashboard");
                let home = base.join("home");
                let checkout = base.join("checkout").join(format!("hermes-agent{EXE}"));
                fs::create_dir_all(checkout.parent().expect("parent")).expect("checkout dir");
                fs::write(&checkout, b"\x7fELF checkout build").expect("checkout exe");
                let spec = NativeServices {
                    exec: exec.unwrap_or_else(|| launcher_path(&prefix)),
                    home: home.clone(),
                    gateway: health.addr,
                    dashboard: dashboard.local_addr().expect("addr"),
                    tui: tui_listener.local_addr().expect("addr"),
                };
                ServiceFiles::lock(&units, ServicePlatform::Systemd)
                    .expect("lock units")
                    .install(&spec, false)
                    .expect("publish owned units");
                {
                    let ours = |name: &str| units.join(name).display().to_string();
                    let mut world = world.lock().expect("world");
                    world.units.insert(
                        NATIVE_DASHBOARD_SOCKET.into(),
                        Unit {
                            fragment: ours(NATIVE_DASHBOARD_SOCKET),
                            active: "active".into(),
                            pid: 0,
                        },
                    );
                    world.units.insert(
                        NATIVE_GATEWAY_SERVICE.into(),
                        Unit {
                            fragment: ours(NATIVE_GATEWAY_SERVICE),
                            active: if gateway_running {
                                "active"
                            } else {
                                "inactive"
                            }
                            .into(),
                            pid: if gateway_running { GATEWAY_PID } else { 0 },
                        },
                    );
                    let (fragment, active, pid) = match tui {
                        Tui::Running => (ours(NATIVE_TUI_GATEWAY_SERVICE), "active", TUI_PID),
                        Tui::Stopped => (ours(NATIVE_TUI_GATEWAY_SERVICE), "inactive", 0),
                        Tui::Foreign => (
                            format!("/etc/xdg/systemd/user/{NATIVE_TUI_GATEWAY_SERVICE}"),
                            "active",
                            TUI_PID,
                        ),
                    };
                    world.units.insert(
                        NATIVE_TUI_GATEWAY_SERVICE.into(),
                        Unit {
                            fragment,
                            active: active.into(),
                            pid,
                        },
                    );
                }
                let services = FakeServices {
                    manager: FakeSystemd(Arc::clone(&world)),
                    units,
                };
                Self {
                    _tmp: tmp,
                    base,
                    home,
                    checkout,
                    prefix,
                    data,
                    world,
                    services,
                    _health: health,
                    _tui: tui_listener,
                    _dashboard: dashboard,
                }
            }

            fn update(&self, args: &UpdateArgs) -> (Result<(), String>, String) {
                let mut out = Vec::new();
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("runtime");
                let result = runtime.block_on(update_with(
                    &BundleSource,
                    &self.services,
                    &self.prefix,
                    &self.data,
                    args,
                    &mut out,
                ));
                (result, String::from_utf8(out).expect("utf8 output"))
            }

            fn selection(&self) -> Selection {
                hermes_installer::managed::read_selection(&self.prefix)
                    .expect("read")
                    .expect("selected")
            }

            fn selection_bytes(&self) -> Vec<u8> {
                fs::read(self.prefix.join(SELECTION_NAME)).expect("selection")
            }

            fn world(&self) -> std::sync::MutexGuard<'_, World> {
                self.world.lock().expect("world")
            }

            /// No manager call ever starts, stops, restarts or reloads
            /// the dashboard socket: its listener stays open.
            fn assert_socket_untouched(&self) {
                let world = self.world();
                for call in &world.calls {
                    assert!(
                        !call.contains(NATIVE_DASHBOARD_SOCKET) || call.contains(" show "),
                        "socket was acted on: {call}"
                    );
                }
            }
        }

        #[test]
        fn managed_update_restarts_running_owned_units_and_checks_version() {
            // Gateway and TUI both running: both restart, the gateway
            // reports the new exact version over loopback /health, and
            // the TUI comes back with a new manager pid.
            let scene = Scene::new(true, Tui::Running, None, Faults::None);
            let (result, out) = scene.update(&UpdateArgs::default());
            assert_eq!(result, Ok(()), "{out}");
            assert!(
                out.contains(&format!("Updated Hermes Agent {V1} -> {V2}")),
                "{out}"
            );
            assert!(!out.contains("Restart any foreground"), "{out}");
            assert_eq!(scene.selection().current.version, V2);
            {
                let world = scene.world();
                assert_eq!(world.restarts_of(NATIVE_GATEWAY_SERVICE), 1);
                assert_eq!(world.restarts_of(NATIVE_TUI_GATEWAY_SERVICE), 1);
                assert_eq!(world.version, V2, "the gateway now runs the new release");
                assert!(
                    world
                        .health_requests
                        .iter()
                        .all(|line| line == "GET /health HTTP/1.1"),
                    "{:?}",
                    world.health_requests
                );
                assert!(!world.health_requests.is_empty());
                let tui = &world.units[NATIVE_TUI_GATEWAY_SERVICE];
                assert_eq!(tui.pid, TUI_PID + 100);
            }
            scene.assert_socket_untouched();

            // An explicit rollback restarts and verifies the same way.
            let (result, out) = scene.update(&UpdateArgs {
                rollback: true,
                ..UpdateArgs::default()
            });
            assert_eq!(result, Ok(()), "{out}");
            assert!(
                out.contains(&format!("Rolled back Hermes Agent {V2} -> {V1}")),
                "{out}"
            );
            assert_eq!(scene.selection().current.version, V1);
            {
                let world = scene.world();
                assert_eq!(world.restarts_of(NATIVE_GATEWAY_SERVICE), 2);
                assert_eq!(world.restarts_of(NATIVE_TUI_GATEWAY_SERVICE), 2);
                assert_eq!(world.version, V1);
            }
            scene.assert_socket_untouched();

            // Gateway running, TUI stopped: only the gateway restarts
            // and the TUI stays stopped.
            let scene = Scene::new(true, Tui::Stopped, None, Faults::None);
            let (result, out) = scene.update(&UpdateArgs::default());
            assert_eq!(result, Ok(()), "{out}");
            {
                let world = scene.world();
                assert_eq!(world.restarts_of(NATIVE_GATEWAY_SERVICE), 1);
                assert_eq!(world.restarts_of(NATIVE_TUI_GATEWAY_SERVICE), 0);
                let tui = &world.units[NATIVE_TUI_GATEWAY_SERVICE];
                assert_eq!((tui.active.as_str(), tui.pid), ("inactive", 0));
                assert_eq!(world.version, V2);
            }
            scene.assert_socket_untouched();

            // Nothing running (a listening socket is not a running
            // service): no restart, and the foreground hint.
            let scene = Scene::new(false, Tui::Stopped, None, Faults::None);
            let (result, out) = scene.update(&UpdateArgs::default());
            assert_eq!(result, Ok(()), "{out}");
            assert!(
                out.contains(&format!("Updated Hermes Agent {V1} -> {V2}")),
                "{out}"
            );
            assert!(
                out.contains(&format!(
                    "Restart any foreground Hermes processes to use {V2}"
                )),
                "{out}"
            );
            {
                let world = scene.world();
                assert_eq!(world.restarts_of(NATIVE_GATEWAY_SERVICE), 0);
                assert_eq!(world.restarts_of(NATIVE_TUI_GATEWAY_SERVICE), 0);
                assert!(world.health_requests.is_empty());
            }
            scene.assert_socket_untouched();
        }

        #[test]
        fn managed_restart_failure_reselects_original_without_touching_unmanaged_service() {
            let reasons = [
                (Fault::StaleVersion, format!("version {V1:?}")),
                (
                    Fault::WrongOwner,
                    "platform \"hermes-dashboard\"".to_owned(),
                ),
                (Fault::StoppedJob, "stopped".to_owned()),
            ];
            for (fault, reason) in &reasons {
                // The TUI under our name is loaded from a foreign unit
                // file: it is never in the snapshot, never restarted.
                let scene = Scene::new(true, Tui::Foreign, None, Faults::Once(*fault));
                let original = scene.selection();
                let original_bytes = scene.selection_bytes();
                let (result, out) = scene.update(&UpdateArgs::default());
                let error = result.expect_err("a failed verification fails the update");
                assert!(error.contains(reason.as_str()), "{fault:?}: {error}");
                assert!(
                    out.contains(&format!("Update failed; restored Hermes Agent {V1}")),
                    "{fault:?}: {out}"
                );
                assert!(!out.contains("Updated Hermes Agent"), "{fault:?}: {out}");
                // The exact prior selection is back, byte for byte.
                assert_eq!(scene.selection(), original, "{fault:?}");
                assert_eq!(scene.selection_bytes(), original_bytes, "{fault:?}");
                let world = scene.world();
                // Update restart + recovery restart of the original set.
                assert_eq!(world.restarts_of(NATIVE_GATEWAY_SERVICE), 2, "{fault:?}");
                assert_eq!(world.version, V1, "{fault:?}: old release answers again");
                assert_eq!(world.platform, "hermes-agent", "{fault:?}");
                assert_eq!(
                    world.restarts_of(NATIVE_TUI_GATEWAY_SERVICE),
                    0,
                    "{fault:?}"
                );
                assert_eq!(
                    world.units[NATIVE_TUI_GATEWAY_SERVICE].pid, TUI_PID,
                    "{fault:?}: the foreign unit is untouched"
                );
                drop(world);
                scene.assert_socket_untouched();
            }

            // Recovery fails too: both failure reasons are kept, the
            // prior selection is still back, and nothing claims a
            // restored release.
            let scene = Scene::new(true, Tui::Stopped, None, Faults::Always(Fault::WrongOwner));
            let original_bytes = scene.selection_bytes();
            let (result, out) = scene.update(&UpdateArgs::default());
            let error = result.expect_err("update and recovery both fail");
            assert!(
                error.contains(&format!("{V2} failed verification")),
                "{error}"
            );
            assert!(error.contains("recovery also failed"), "{error}");
            assert_eq!(
                error.matches("platform \"hermes-dashboard\"").count(),
                2,
                "both reasons are preserved: {error}"
            );
            assert!(!out.contains("restored"), "{out}");
            assert_eq!(scene.selection_bytes(), original_bytes);
            assert_eq!(scene.world().restarts_of(NATIVE_GATEWAY_SERVICE), 2);

            // A running unit set whose receipt does not run this
            // prefix's stable launcher (a checkout install) is not
            // ours to restart: no manager action, the foreground hint.
            let scene = Scene::new(
                true,
                Tui::Running,
                Some(PathBuf::from("/opt/checkout/target/release/hermes-agent")),
                Faults::None,
            );
            let (result, out) = scene.update(&UpdateArgs::default());
            assert_eq!(result, Ok(()), "{out}");
            assert!(
                out.contains(&format!(
                    "Restart any foreground Hermes processes to use {V2}"
                )),
                "{out}"
            );
            let world = scene.world();
            assert!(
                world
                    .calls
                    .iter()
                    .all(|call| !call.starts_with("systemctl --user restart")),
                "{:?}",
                world.calls
            );
            assert_eq!(world.units[NATIVE_GATEWAY_SERVICE].pid, GATEWAY_PID);
            assert_eq!(world.units[NATIVE_TUI_GATEWAY_SERVICE].pid, TUI_PID);
        }

        /// Every entry below `root` without following links: file
        /// bytes, `None` for a directory.
        fn tree(root: &Path) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
            let mut out = BTreeMap::new();
            let mut pending = vec![root.to_path_buf()];
            while let Some(dir) = pending.pop() {
                for entry in fs::read_dir(&dir).expect("read_dir") {
                    let path = entry.expect("entry").path();
                    let meta = fs::symlink_metadata(&path).expect("meta");
                    if meta.is_dir() {
                        out.insert(path.clone(), None);
                        pending.push(path);
                    } else {
                        out.insert(path.clone(), Some(fs::read(&path).expect("read")));
                    }
                }
            }
            out
        }

        /// Manager calls that change something (everything but `show`
        /// and `id`).
        fn mutating_calls(world: &World) -> Vec<String> {
            world
                .calls
                .iter()
                .filter(|call| call.starts_with("systemctl --user ") && !call.contains(" show "))
                .cloned()
                .collect()
        }

        impl Scene {
            /// The scene's `uninstall`, with `$HOME` pointing at a
            /// directory that holds no install (the default prefix).
            fn uninstall(
                &self,
                prefix: Option<&Path>,
                exe: &Path,
                yes: bool,
                windows: bool,
            ) -> (Result<(), String>, String) {
                let home = self.base.join("nohome");
                let env = |key: &str| (key == "HOME").then(|| home.clone().into_os_string());
                let mut out = Vec::new();
                let request = UninstallRequest {
                    prefix,
                    yes,
                    exe,
                    env: &env,
                    data_root: &self.data,
                    windows,
                };
                let result = uninstall_with(&self.services, &request, &mut out);
                (result, String::from_utf8(out).expect("utf8 output"))
            }

            /// `<prefix>/releases/<v>-<sha>/payload/bin/hermes-agent`:
            /// the running executable of a managed install.
            fn managed_exe(&self) -> PathBuf {
                generation_path(&self.prefix, &self.selection().current)
                    .expect("generation path")
                    .join("payload")
                    .join("bin")
                    .join(format!("hermes-agent{EXE}"))
            }
        }

        const RUN_LINE: &str = "Run hermes-agent uninstall --yes to remove these files";

        #[test]
        fn uninstall_requires_yes_to_mutate() {
            let scene = Scene::new(true, Tui::Running, None, Faults::None);
            let managed_exe = scene.managed_exe();
            let before = tree(&scene.base);
            let owned = preview_remove(&scene.prefix, &scene.data).expect("owned files");
            assert!(!owned.is_empty());

            // Without --yes: the paths and the run line, for each way of
            // choosing the prefix, and nothing changes on disk or in the
            // manager.
            let by_explicit = scene.uninstall(Some(&scene.prefix), &scene.checkout, false, false);
            // No prefix argument: the running executable's own prefix.
            let by_exe = scene.uninstall(None, &managed_exe, false, false);
            for (label, (result, out)) in [("--prefix", by_explicit), ("exe", by_exe)] {
                assert_eq!(result, Ok(()), "{label}: {out}");
                for path in &owned {
                    assert!(
                        out.contains(&path.display().to_string()),
                        "{label}: {path:?} missing from {out}"
                    );
                }
                assert_eq!(out.lines().last(), Some(RUN_LINE), "{label}: {out}");
                assert!(!out.contains("Removed Hermes Agent"), "{label}: {out}");
            }
            assert_eq!(tree(&scene.base), before, "a preview wrote something");
            assert!(
                !scene.base.join("nohome").exists(),
                "a preview created the default prefix"
            );
            assert_eq!(mutating_calls(&scene.world()), Vec::<String>::new());
            assert_eq!(scene.world().units.len(), 3, "registration changed");

            // A preview takes no lock: it runs while another installer
            // holds the prefix, and only --yes is turned away.
            {
                let _held = ManagedInstall::lock(&scene.prefix, &scene.data).expect("hold lock");
                let (result, out) =
                    scene.uninstall(Some(&scene.prefix), &scene.checkout, false, false);
                assert_eq!(result, Ok(()), "{out}");
                let (result, _) =
                    scene.uninstall(Some(&scene.prefix), &scene.checkout, true, false);
                let error = result.expect_err("the lock is held");
                assert!(error.contains("locked by another installer"), "{error}");
                assert_eq!(tree(&scene.base), before);
            }

            // Prefix order: explicit beats the executable's prefix, which
            // beats the default. Each loser is never looked at.
            let elsewhere = scene.base.join("elsewhere");
            let (result, _) = scene.uninstall(Some(&elsewhere), &managed_exe, false, false);
            let error = result.expect_err("explicit prefix has no install");
            assert!(error.contains(&elsewhere.display().to_string()), "{error}");
            let (result, _) = scene.uninstall(None, &scene.checkout, false, false);
            let error = result.expect_err("default prefix has no install");
            assert!(
                error.contains(
                    &scene
                        .base
                        .join("nohome/.local/share/hermes-agent-rs")
                        .display()
                        .to_string()
                ),
                "{error}"
            );
            let (result, _) =
                scene.uninstall(Some(Path::new("relative")), &managed_exe, true, false);
            assert!(result.expect_err("relative").contains("absolute"));
            assert_eq!(tree(&scene.base), before, "a refusal wrote something");
            assert!(!elsewhere.exists());

            // A failing manager aborts before any payload is touched.
            let prefix_before = tree(&scene.prefix);
            let units_before = tree(&scene.base.join("units"));
            for verb in ["stop", "disable", "daemon-reload"] {
                scene.world().manager_fail = Some(verb);
                let (result, out) =
                    scene.uninstall(Some(&scene.prefix), &scene.checkout, true, false);
                let error = result.expect_err("the manager failed");
                assert!(
                    error.contains(&format!("systemctl --user {verb}")),
                    "{verb}: {error}"
                );
                assert!(error.contains("were not touched"), "{verb}: {error}");
                assert!(!out.contains("Removed Hermes Agent"), "{verb}: {out}");
                assert_eq!(
                    tree(&scene.prefix),
                    prefix_before,
                    "{verb}: payload touched"
                );
                assert!(launcher_path(&scene.prefix).is_file(), "{verb}");
                if verb != "daemon-reload" {
                    assert_eq!(
                        tree(&scene.base.join("units")),
                        units_before,
                        "{verb}: unit files removed"
                    );
                }
            }
            scene.world().manager_fail = None;

            // A unit loaded from somebody else's file under our name:
            // the backend refuses, nothing is stopped, the payload stays.
            let foreign = Scene::new(true, Tui::Foreign, None, Faults::None);
            let prefix_before = tree(&foreign.prefix);
            let (result, out) =
                foreign.uninstall(Some(&foreign.prefix), &foreign.checkout, true, false);
            let error = result.expect_err("a foreign unit blocks the removal");
            assert!(error.contains("belongs to another installation"), "{error}");
            assert!(!out.contains("Removed Hermes Agent"), "{out}");
            assert_eq!(tree(&foreign.prefix), prefix_before);
            assert_eq!(mutating_calls(&foreign.world()), Vec::<String>::new());
            assert_eq!(
                foreign.world().units[NATIVE_TUI_GATEWAY_SERVICE].pid,
                TUI_PID
            );

            // A whole unit set for another executable is not ours: it is
            // left exactly as it is while the prefix's own files go.
            let other = Scene::new(
                true,
                Tui::Running,
                Some(PathBuf::from("/opt/checkout/target/release/hermes-agent")),
                Faults::None,
            );
            let units_before = tree(&other.base.join("units"));
            let (result, out) = other.uninstall(Some(&other.prefix), &other.checkout, true, false);
            assert_eq!(result, Ok(()), "{out}");
            assert_eq!(
                out.lines().last().map(str::to_owned),
                Some(format!(
                    "Removed Hermes Agent binaries. User data remains at {}.",
                    other.data.display()
                ))
            );
            assert_eq!(tree(&other.base.join("units")), units_before);
            assert_eq!(mutating_calls(&other.world()), Vec::<String>::new());
            assert_eq!(other.world().units.len(), 3);
            assert!(!launcher_path(&other.prefix).exists());
        }

        #[test]
        fn uninstall_removes_owned_services_before_the_payload() {
            let scene = Scene::new(true, Tui::Running, None, Faults::None);
            fs::create_dir_all(&scene.data).expect("data dir");
            let profile = scene.data.join("config.yaml");
            fs::write(&profile, b"user data\n").expect("user data");
            let note = scene.prefix.join("notes.txt");
            fs::write(&note, b"mine\n").expect("note");
            let owned = preview_remove(&scene.prefix, &scene.data).expect("owned files");

            let (result, out) = scene.uninstall(Some(&scene.prefix), &scene.checkout, true, false);
            assert_eq!(result, Ok(()), "{out}");
            let last = out.lines().last().expect("output");
            assert_eq!(
                last,
                format!(
                    "Removed Hermes Agent binaries. User data remains at {}.",
                    scene.home.display()
                ),
                "{out}"
            );
            assert!(
                out.contains(&note.display().to_string()),
                "kept note: {out}"
            );
            for path in &owned {
                assert!(!path.exists(), "{path:?} survived");
            }
            // The services went first: the launcher still existed when
            // the manager stopped them, and their files are gone.
            assert_eq!(scene.world().launcher_at_stop, vec![true]);
            let calls = mutating_calls(&scene.world());
            let position = |verb: &str| {
                calls
                    .iter()
                    .position(|call| call.starts_with(&format!("systemctl --user {verb}")))
                    .unwrap_or_else(|| panic!("no {verb} in {calls:?}"))
            };
            assert!(position("stop") < position("disable"), "{calls:?}");
            assert!(position("disable") < position("daemon-reload"), "{calls:?}");
            assert!(
                !calls
                    .iter()
                    .any(|call| call.contains(NATIVE_DASHBOARD_SOCKET)
                        && !call.contains(" stop ")
                        && !call.contains(" disable ")),
                "{calls:?}"
            );
            let left: Vec<_> = fs::read_dir(scene.base.join("units"))
                .expect("units")
                .map(|entry| entry.expect("entry").file_name())
                .collect();
            // Only the directory's own lock file may remain.
            assert_eq!(
                left,
                vec![std::ffi::OsString::from(".hermes-rs-services.lock")],
                "owned unit files survived"
            );
            // Data and files nobody installed stay; the marker keeps the
            // prefix an owned (empty) install.
            assert_eq!(fs::read(&profile).expect("user data"), b"user data\n");
            assert_eq!(fs::read(&note).expect("note"), b"mine\n");
            assert!(scene.prefix.join("owner.json").is_file());

            // Again: nothing left to remove, still a success.
            let (result, out) = scene.uninstall(Some(&scene.prefix), &scene.checkout, true, false);
            assert_eq!(result, Ok(()), "{out}");
        }

        #[test]
        fn uninstall_refuses_while_a_gateway_holds_the_lock() {
            // Services idle: the lock belongs to a foreground gateway, so
            // nothing at all is touched.
            let scene = Scene::new(false, Tui::Stopped, None, Faults::None);
            fs::create_dir_all(&scene.home).expect("home");
            let gateway =
                hermes_daemon::pid_lock::PidLock::acquire(&scene.home).expect("gateway lock");
            let held = tree(&scene.base);
            let (result, out) = scene.uninstall(Some(&scene.prefix), &scene.checkout, true, false);
            let error = result.expect_err("a live gateway");
            assert!(error.contains("hermes-agent gateway stop"), "{error}");
            assert!(error.contains(&scene.home.display().to_string()), "{error}");
            assert!(!out.contains("Removed Hermes Agent"), "{out}");
            assert_eq!(tree(&scene.base), held, "the refusal changed something");
            assert_eq!(mutating_calls(&scene.world()), Vec::<String>::new());
            drop(gateway);
            let (result, out) = scene.uninstall(Some(&scene.prefix), &scene.checkout, true, false);
            assert_eq!(result, Ok(()), "{out}");
            assert!(!launcher_path(&scene.prefix).exists());

            // Services running: they are uninstalled (that stops them),
            // and a lock that is still held afterwards keeps the
            // payload in place.
            let scene = Scene::new(true, Tui::Running, None, Faults::None);
            fs::create_dir_all(&scene.home).expect("home");
            let _gateway =
                hermes_daemon::pid_lock::PidLock::acquire(&scene.home).expect("gateway lock");
            let prefix_before = tree(&scene.prefix);
            let (result, out) = scene.uninstall(Some(&scene.prefix), &scene.checkout, true, false);
            let error = result.expect_err("the gateway outlived its service");
            assert!(error.contains("hermes-agent gateway stop"), "{error}");
            assert!(!out.contains("Removed Hermes Agent"), "{out}");
            assert_eq!(tree(&scene.prefix), prefix_before, "payload touched");
            assert!(
                mutating_calls(&scene.world())
                    .iter()
                    .any(|c| c.contains(" stop "))
            );
        }

        #[test]
        fn uninstall_without_a_managed_install_changes_nothing() {
            let scene = Scene::new(true, Tui::Running, None, Faults::None);
            // A source checkout: files, but no owner marker.
            let checkout = scene.base.join("src-checkout");
            fs::create_dir_all(checkout.join("target")).expect("checkout");
            fs::write(checkout.join("Cargo.toml"), b"[workspace]\n").expect("manifest");
            let missing = scene.base.join("missing");
            let before = tree(&scene.base);
            for prefix in [&checkout, &missing] {
                let (result, out) =
                    scene.uninstall(Some(prefix.as_path()), &scene.checkout, true, false);
                let error = result.expect_err("no managed install");
                assert!(
                    error.contains("no managed Hermes Agent installation"),
                    "{error}"
                );
                assert!(error.contains(&prefix.display().to_string()), "{error}");
                assert!(!out.contains("Removed Hermes Agent"), "{out}");
                let (result, _) =
                    scene.uninstall(Some(prefix.as_path()), &scene.checkout, false, false);
                assert!(result.is_err());
            }
            assert_eq!(
                tree(&scene.base),
                before,
                "nothing may be created or deleted"
            );
            assert!(!missing.exists());
            assert!(!checkout.join(".install.lock").exists());
            assert_eq!(mutating_calls(&scene.world()), Vec::<String>::new());
        }

        #[test]
        fn uninstall_refuses_on_windows_when_the_executable_is_inside_the_prefix() {
            let scene = Scene::new(true, Tui::Running, None, Faults::None);
            let managed_exe = scene.managed_exe();
            let before = tree(&scene.base);
            assert!(exe_inside_prefix(&managed_exe, &scene.prefix));
            assert!(!exe_inside_prefix(&scene.checkout, &scene.prefix));
            let (result, out) = scene.uninstall(None, &managed_exe, true, true);
            let error = result.expect_err("a running executable cannot be deleted on Windows");
            assert!(
                error.contains(&format!(
                    "install.ps1 -Uninstall -Prefix {}",
                    scene.prefix.display()
                )),
                "{error}"
            );
            assert!(!out.contains("Removed Hermes Agent"), "{out}");
            assert_eq!(tree(&scene.base), before);
            assert_eq!(mutating_calls(&scene.world()), Vec::<String>::new());
            // From outside the prefix the same request goes through.
            let (result, out) = scene.uninstall(Some(&scene.prefix), &scene.checkout, true, true);
            assert_eq!(result, Ok(()), "{out}");
        }
    }
    /// `doctor_native_install`: the read-only managed-install check.
    mod doctor {
        use super::super::*;
        use super::restarts::host_bundle;
        use hermes_installer::managed::{
            Generation, LAUNCHER_DIGEST_NAME, REMOVE_JOURNAL_NAME, generation_path,
        };
        use hermes_installer::transport::sha256_hex;
        use std::fs;

        const V1: &str = "0.19.37";
        const V2: &str = "0.19.38";
        const EXE: &str = if cfg!(windows) { ".exe" } else { "" };

        /// An owned prefix with `V1` rolled forward to `V2`.
        struct Installed {
            _tmp: tempfile::TempDir,
            prefix: PathBuf,
            old: Generation,
            new: Generation,
        }

        impl Installed {
            fn new() -> Self {
                let tmp = tempfile::tempdir().expect("tempdir");
                let base = fs::canonicalize(tmp.path()).expect("canonical");
                let prefix = base.join("managed");
                let target = native_target().expect("supported host");
                let install = ManagedInstall::lock(&prefix, &base.join("data")).expect("lock");
                let stage = |version: &str| {
                    let bytes = host_bundle(version);
                    let digest = sha256_hex(&bytes);
                    install
                        .stage(bytes, &digest, Some(version), target, 100)
                        .expect("stage")
                };
                let old = stage(V1);
                let new = stage(V2);
                install.activate(&old).expect("activate old");
                install.activate(&new).expect("activate new");
                drop(install);
                Self {
                    _tmp: tmp,
                    prefix,
                    old,
                    new,
                }
            }

            fn dir(&self, generation: &Generation) -> PathBuf {
                generation_path(&self.prefix, generation).expect("generation path")
            }

            fn agent(&self, generation: &Generation) -> PathBuf {
                self.dir(generation)
                    .join("payload")
                    .join("bin")
                    .join(format!("hermes-agent{EXE}"))
            }

            /// Every entry under the prefix with its size, to prove the
            /// check wrote nothing.
            fn tree(&self) -> Vec<(PathBuf, u64)> {
                fn walk(dir: &Path, out: &mut Vec<(PathBuf, u64)>) {
                    for entry in fs::read_dir(dir).expect("read dir") {
                        let entry = entry.expect("entry");
                        let meta = fs::symlink_metadata(entry.path()).expect("metadata");
                        out.push((entry.path(), meta.len()));
                        if meta.is_dir() {
                            walk(&entry.path(), out);
                        }
                    }
                }
                let mut out = Vec::new();
                walk(&self.prefix, &mut out);
                out.sort();
                out
            }
        }

        #[test]
        fn doctor_native_install_detects_missing_payload_and_rollback() {
            // Valid selection: PASS, naming the current and rollback versions.
            let valid = Installed::new();
            let check = doctor_native_install_with(&valid.agent(&valid.new), V2);
            assert_eq!(check.name, "native_install");
            assert_eq!(check.verdict, DoctorVerdict::Pass, "{}", check.detail);
            assert!(check.detail.contains(V2), "{}", check.detail);
            assert!(check.detail.contains(V1), "{}", check.detail);

            // Absent executable: FAIL.
            let absent = Installed::new();
            let agent = absent.agent(&absent.new);
            fs::remove_file(&agent).expect("remove agent");
            let check = doctor_native_install_with(&agent, V2);
            assert_eq!(check.verdict, DoctorVerdict::Fail, "{}", check.detail);

            // Bad receipt: FAIL.
            let bad = Installed::new();
            fs::write(bad.dir(&bad.new).join("receipt.json"), b"{}").expect("corrupt receipt");
            let check = doctor_native_install_with(&bad.agent(&bad.new), V2);
            assert_eq!(check.verdict, DoctorVerdict::Fail, "{}", check.detail);
            assert!(check.detail.contains("receipt"), "{}", check.detail);

            // A source-style path is not a managed install: SKIP.
            let tmp = tempfile::tempdir().expect("tempdir");
            let source = tmp.path().join("target").join("debug").join("hermes-agent");
            fs::create_dir_all(source.parent().expect("parent")).expect("dirs");
            fs::write(&source, b"\x7fELF source build").expect("source exe");
            let check = doctor_native_install_with(&source, V2);
            assert_eq!(check.verdict, DoctorVerdict::Skip, "{}", check.detail);
        }

        #[test]
        fn native_doctor_reports_a_restart_only_when_the_running_version_differs() {
            let scene = Installed::new();
            let agent = scene.agent(&scene.new);
            let same = doctor_native_install_with(&agent, V2);
            assert_eq!(same.verdict, DoctorVerdict::Pass, "{}", same.detail);
            assert!(!same.detail.contains("restart"), "{}", same.detail);
            // Running the previous release while V2 is selected.
            let behind = doctor_native_install_with(&scene.agent(&scene.old), V1);
            assert_eq!(behind.verdict, DoctorVerdict::Pass, "{}", behind.detail);
            assert!(behind.detail.contains("restart"), "{}", behind.detail);
        }

        #[test]
        fn native_doctor_fails_on_a_selected_payload_that_is_gone_and_on_a_broken_rollback() {
            let gone = Installed::new();
            fs::remove_file(gone.agent(&gone.new)).expect("remove selected agent");
            // Even when the process runs the previous release.
            let check = doctor_native_install_with(&gone.agent(&gone.old), V1);
            assert_eq!(check.verdict, DoctorVerdict::Fail, "{}", check.detail);

            let tampered = Installed::new();
            let lib = tampered.dir(&tampered.old).join("payload/share/LICENSE");
            fs::write(&lib, b"changed\n").expect("tamper previous payload");
            let check = doctor_native_install_with(&tampered.agent(&tampered.new), V2);
            assert_eq!(check.verdict, DoctorVerdict::Fail, "{}", check.detail);
            assert!(check.detail.contains(V1), "{}", check.detail);
        }

        #[test]
        fn native_doctor_fails_on_a_launcher_that_differs_from_its_recorded_digest() {
            let scene = Installed::new();
            fs::write(launcher_path(&scene.prefix), b"\x7fELF replaced launcher")
                .expect("replace launcher");
            let check = doctor_native_install_with(&scene.agent(&scene.new), V2);
            assert_eq!(check.verdict, DoctorVerdict::Fail, "{}", check.detail);
            assert!(check.detail.contains("launcher"), "{}", check.detail);

            let missing = Installed::new();
            fs::remove_file(missing.prefix.join(LAUNCHER_DIGEST_NAME)).expect("remove digest");
            let check = doctor_native_install_with(&missing.agent(&missing.new), V2);
            assert_eq!(check.verdict, DoctorVerdict::Fail, "{}", check.detail);
            assert!(
                check.detail.contains(LAUNCHER_DIGEST_NAME),
                "{}",
                check.detail
            );
        }

        #[test]
        fn native_doctor_names_an_interrupted_uninstall_exactly() {
            let scene = Installed::new();
            fs::write(
                scene.prefix.join(REMOVE_JOURNAL_NAME),
                br#"{"schema":1,"entries":[]}"#,
            )
            .expect("journal");
            let check = doctor_native_install_with(&scene.agent(&scene.new), V2);
            assert_eq!(check.verdict, DoctorVerdict::Fail);
            assert_eq!(
                check.detail,
                "uninstall incomplete; rerun hermes-agent uninstall --yes"
            );
            // Still named when the payload the journal was removing is gone.
            fs::remove_file(scene.agent(&scene.new)).expect("remove agent");
            let check = doctor_native_install_with(&scene.agent(&scene.new), V2);
            assert_eq!(
                check.detail,
                "uninstall incomplete; rerun hermes-agent uninstall --yes"
            );
        }

        #[test]
        fn native_doctor_is_read_only() {
            let scene = Installed::new();
            let before = scene.tree();
            let check = doctor_native_install_with(&scene.agent(&scene.new), V2);
            assert_eq!(check.verdict, DoctorVerdict::Pass, "{}", check.detail);
            assert_eq!(scene.tree(), before);
        }
    }
}
