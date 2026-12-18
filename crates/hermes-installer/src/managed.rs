//! Managed install prefix: one owned directory that holds immutable,
//! verified native releases side by side.
//!
//! Layout under the prefix:
//!
//! | Path | What |
//! |---|---|
//! | `owner.json` | `{"schema":1,"owner":"hermes-agent-rs"}` — the ownership marker |
//! | `.install.lock` | persistent lock file; one writer at a time via `File::try_lock` |
//! | `releases/<version>-<sha256>/payload/` | a verified native bundle (see [`crate::native_bundle`]) |
//! | `releases/<version>-<sha256>/receipt.json` | the [`InstallReceipt`] written while staging |
//! | `.stage-*` | a private staging directory, present only while a stage runs |
//! | `selection.json` | `{"schema":1,"current":{..},"previous":{..}\|null}` — the active release |
//! | `bin/hermes-agent[.exe]` | the stable launcher, copied once from the first activated release |
//! | `launcher.sha256` | lowercase sha256 of the stable launcher, recorded before it is installed |
//! | `remove.json` | the removal journal, present only while a removal runs or was interrupted |
//!
//! Safety model:
//! - [`ManagedInstall::lock`] refuses relative prefixes, `..`
//!   components, filesystem roots, any overlap with the data root in
//!   either direction (compared after canonicalizing every existing
//!   ancestor, so an aliasing symlink cannot hide it), links or
//!   Windows reparse points anywhere below the prefix, and a
//!   non-empty prefix that does not carry our marker. All of that is
//!   checked before the first write.
//! - Only a newly created or empty prefix is initialized; it is made
//!   private (Unix `0700`) and marked through an exclusive temp file
//!   renamed into place without clobbering.
//! - The lock is taken with `try_lock`, never blocking; under it the
//!   paths, links and marker are checked again.
//! - [`ManagedInstall::stage`] verifies the digest before touching
//!   disk, installs into a private temp directory inside the prefix,
//!   verifies the native bundle, and only then publishes the whole
//!   directory by rename. An existing generation is re-verified
//!   (marker, receipt, and every file hash bound to the bundle's own
//!   manifest) and reused — never overwritten. Any failure discards
//!   only the new temp directory.
//!
//! The rename publish relies on the exclusive lock for its
//! no-overwrite guarantee: Linux `rename(2)` would replace an empty
//! directory, so the destination is checked absent under the lock
//! immediately before the rename.
//!
//! Selection and launch:
//! - [`ManagedInstall::activate`] and [`ManagedInstall::rollback`]
//!   fully re-verify the generation they are about to select (exact
//!   directory entries, receipt digest, and every payload file against
//!   its manifest) and the stable launcher against `launcher.sha256`,
//!   and only then publish `selection.json` — last, through an
//!   exclusive same-directory temp file, `fsync`, and an atomic
//!   rename, followed on Unix by an `fsync` of the prefix. An
//!   interrupted activation therefore leaves the previous selection,
//!   which still boots.
//! - The first activation installs the launcher once: its digest is
//!   taken from the verified payload manifest, the copy is hashed
//!   while it is written and must match, the digest is recorded, and
//!   the launcher is renamed into place without clobbering. A crash
//!   between recording and renaming is recovered by the next
//!   activation from a release carrying the same launcher. Later
//!   activations only verify it.
//! - [`launcher_target`] is what the launcher binary runs at every
//!   start: owner marker, a strictly parsed selection (version and
//!   digest grammar, so no path can be smuggled in), the exact
//!   generation directory and receipt, and an ordinary executable
//!   file. It does not re-hash the payload on every start; activation
//!   is the integrity gate, and the prefix is private to its owner.
//! - Selections hold only generation identities; old generations are
//!   retained until uninstall.
//!
//! Removal (`managed_remove.rs`, see [`preview_remove`] and
//! [`ManagedInstall::remove`]) deletes only files it can prove are
//! ours — known prefix files and the files listed by each generation's
//! own manifest, every one hash-checked — journaled in `remove.json`
//! so an interrupted removal resumes. While that journal exists,
//! staging, activation and rollback refuse. Unknown files, edited
//! files and the data root are never deleted; `owner.json` and the
//! lock file stay as the empty-install marker.

use crate::error::{InstallerError, InstallerResult};
use crate::install::{InstallPlan, InstallReceipt, install};
use crate::manifest::{BundleManifest, is_sha256_hex};
use crate::native_bundle::{
    MANIFEST_PATH, RELEASE_METADATA_PATH, ReleaseMeta, target_is_windows, valid_release_version,
    verify_native_bundle,
};
use crate::transport::{HttpTransport, sha256_hex};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};

// Removal lives beside the locked install state it must respect.
#[path = "managed_remove.rs"]
mod remove;
pub use remove::{REMOVE_JOURNAL_MAX_BYTES, preview_remove, retained_entries};

/// Ownership marker file name, directly under the prefix.
pub const OWNER_MARKER: &str = "owner.json";
/// Persistent lock file name, directly under the prefix.
pub const LOCK_NAME: &str = ".install.lock";
/// Directory holding published generations.
pub const RELEASES_DIR: &str = "releases";
/// Verified bundle directory inside a generation.
pub const PAYLOAD_NAME: &str = "payload";
/// Install receipt inside a generation.
pub const RECEIPT_NAME: &str = "receipt.json";
/// Name prefix of the private staging directories.
pub const STAGE_PREFIX: &str = ".stage-";
/// Directory holding the stable launcher.
pub const BIN_DIR: &str = "bin";
/// The active-release pointer, directly under the prefix.
pub const SELECTION_NAME: &str = "selection.json";
/// Largest `selection.json` accepted; two generation identities
/// render to well under a quarter of this.
pub const SELECTION_MAX_BYTES: u64 = 4096;
/// The only selection schema this module writes or accepts.
pub const SELECTION_SCHEMA: u32 = 1;
/// Recorded digest of the stable launcher, directly under the prefix.
pub const LAUNCHER_DIGEST_NAME: &str = "launcher.sha256";
/// The removal journal, directly under the prefix; present only while
/// a removal runs or after one was interrupted.
pub const REMOVE_JOURNAL_NAME: &str = "remove.json";
/// The exact error text when there is nothing to roll back to.
pub const NO_PREVIOUS_RELEASE: &str = "no previous managed release";

/// The owner value our marker carries.
const OWNER_NAME: &str = "hermes-agent-rs";
/// The only marker schema this module writes or accepts.
const OWNER_SCHEMA: u32 = 1;
/// The only receipt schema `install::install` writes.
const RECEIPT_SCHEMA: u32 = 1;
/// Backup directory name handed to `install::install`; it never
/// exists because the staging target is always fresh.
const BACKUP_NAME: &str = "backup";
/// URL the owned transport answers; the bytes never touch a network.
const STAGE_URL: &str = "managed-stage:bundle";
/// Marker temp-file affixes (same directory as the marker).
const MARKER_TEMP_PREFIX: &str = ".owner.json.";
const MARKER_TEMP_SUFFIX: &str = ".tmp";
/// Selection temp-file prefix (same directory as the selection).
const SELECTION_TEMP_PREFIX: &str = ".selection.json.";
/// Launcher-digest temp-file prefix (same directory as the digest).
const DIGEST_TEMP_PREFIX: &str = ".launcher.sha256.";
/// Launcher temp-file prefix (inside `bin/`, beside the launcher).
const LAUNCHER_TEMP_PREFIX: &str = ".hermes-agent.";
/// Suffix shared by every temp file this module creates.
const TEMP_SUFFIX: &str = ".tmp";
/// Binary stems; the host's executable suffix is appended.
const AGENT_STEM: &str = "hermes-agent";
const LAUNCHER_STEM: &str = "hermes-launcher";
/// 64 hex characters plus a newline; anything longer is not ours.
const MAX_DIGEST_FILE_BYTES: u64 = 128;
/// Same bound the native verifier applies to release metadata.
const MAX_RELEASE_BYTES: u64 = 64 * 1024;
/// Streaming hash/copy buffer.
const HASH_BUF_BYTES: usize = 64 * 1024;
/// A two-field marker is tiny; anything near this is hostile.
const MAX_MARKER_BYTES: u64 = 4 * 1024;
/// Receipts are a handful of fields.
const MAX_RECEIPT_BYTES: u64 = 64 * 1024;
/// Same bound the native verifier applies to the manifest.
const MAX_MANIFEST_BYTES: u64 = 1024 * 1024;
/// Upper bound on entries walked while refusing links, so a hostile
/// tree cannot make every lock or stage arbitrarily slow.
const MAX_PREFIX_ENTRIES: usize = 65_536;
/// `FILE_ATTRIBUTE_REPARSE_POINT` (winnt.h).
#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;

/// One published release: `<prefix>/releases/<version>-<sha256>`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Generation {
    /// Release version, `MAJOR.MINOR.PATCH`.
    pub version: String,
    /// Lowercase hex sha256 of the bundle bytes.
    pub sha256: String,
}

/// `<prefix>/selection.json`: which generation the launcher runs, and
/// the one a rollback returns to. Holds generation identities only.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Selection {
    /// Always [`SELECTION_SCHEMA`].
    pub schema: u32,
    /// The generation the launcher starts.
    pub current: Generation,
    /// The generation a rollback selects; never equal to `current`.
    pub previous: Option<Generation>,
}

impl Selection {
    /// Schema, both identities' grammar, and distinct pointers.
    fn validate(&self, path: &Path) -> InstallerResult<()> {
        if self.schema != SELECTION_SCHEMA {
            return Err(refuse_selection(
                path,
                format!("has schema {}, expected {SELECTION_SCHEMA}", self.schema),
            ));
        }
        self.current
            .dir_name()
            .map_err(|e| refuse_selection(path, format!("names a bad current release: {e}")))?;
        if let Some(previous) = &self.previous {
            previous.dir_name().map_err(|e| {
                refuse_selection(path, format!("names a bad previous release: {e}"))
            })?;
            if previous == &self.current {
                return Err(refuse_selection(
                    path,
                    "names the same release as current and previous",
                ));
            }
        }
        Ok(())
    }
}

impl Generation {
    /// Parse a `<version>-<sha256>` directory name; `None` when the
    /// name is not a valid generation name. Versions carry no `-`.
    fn from_dir_name(name: &str) -> Option<Self> {
        let (version, sha256) = name.split_once('-')?;
        let generation = Self {
            version: version.to_owned(),
            sha256: sha256.to_owned(),
        };
        generation.dir_name().ok()?;
        Some(generation)
    }

    /// Validated directory name `<version>-<sha256>`.
    fn dir_name(&self) -> InstallerResult<String> {
        if !valid_release_version(&self.version) {
            return Err(InstallerError::InvalidPlan(format!(
                "generation version {:?} is not MAJOR.MINOR.PATCH",
                self.version
            )));
        }
        if !is_lower_sha256(&self.sha256) {
            return Err(InstallerError::InvalidPlan(format!(
                "generation digest {:?} is not 64 lowercase hex characters",
                self.sha256
            )));
        }
        Ok(format!("{}-{}", self.version, self.sha256))
    }
}

/// `<prefix>/bin/hermes-agent[.exe]` — the stable launcher path.
pub fn launcher_path(prefix: &Path) -> PathBuf {
    prefix.join(BIN_DIR).join(host_exe(AGENT_STEM))
}

/// `<prefix>/releases/<version>-<sha256>`. The version and the
/// lowercase digest are validated before any path is derived.
pub fn generation_path(prefix: &Path, generation: &Generation) -> InstallerResult<PathBuf> {
    let name = generation.dir_name()?;
    Ok(prefix.join(RELEASES_DIR).join(name))
}

/// Read `<prefix>/selection.json`. `Ok(None)` when no release has
/// been activated yet; a link, an oversized or malformed file, a
/// wrong schema, an unknown field, or a generation identity outside
/// the version/digest grammar is an error.
pub fn read_selection(prefix: &Path) -> InstallerResult<Option<Selection>> {
    let path = prefix.join(SELECTION_NAME);
    match fs::symlink_metadata(&path) {
        Ok(meta) if !meta.is_file() || is_link(&meta) => {
            return Err(refuse_selection(&path, "is not a regular file"));
        }
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(InstallerError::Io(e)),
    }
    let bytes = read_capped(&path, SELECTION_MAX_BYTES)?;
    let selection: Selection = serde_json::from_slice(&bytes)
        .map_err(|e| refuse_selection(&path, format!("is malformed: {e}")))?;
    selection.validate(&path)?;
    Ok(Some(selection))
}

/// The managed prefix an agent executable was started from.
///
/// Only the exact layout
/// `<prefix>/releases/<version>-<sha256>/payload/bin/hermes-agent[.exe]`
/// (after canonicalizing `exe`) is managed. Within that layout a
/// prefix without our owner marker, a generation directory that is
/// not exactly `payload` + `receipt.json`, a receipt for another
/// digest, or an agent that is not an ordinary executable file is a
/// malformed managed tree and an error. Any other location is a
/// source build: `Ok(None)`.
pub fn managed_prefix(exe: &Path) -> InstallerResult<Option<PathBuf>> {
    let exe = fs::canonicalize(exe).map_err(InstallerError::Io)?;
    let Some((prefix, generation)) = agent_layout(&exe) else {
        return Ok(None);
    };
    require_owner(&prefix)?;
    let dest = check_generation_dir(&prefix, &generation)?;
    let bin = dest.join(PAYLOAD_NAME).join(BIN_DIR);
    require_plain_dir(&dest.join(PAYLOAD_NAME))?;
    require_plain_dir(&bin)?;
    check_binary(&exe)?;
    Ok(Some(prefix))
}

/// What the stable launcher at `launcher` must run: the selected
/// generation's `payload/bin/hermes-agent[.exe]`.
///
/// `launcher` (canonicalized) must be exactly
/// `<prefix>/bin/hermes-agent[.exe]` of a prefix carrying our owner
/// marker, with a valid selection whose current generation directory
/// is exact and whose receipt matches, and an ordinary executable
/// agent file. Every component on the way is checked to be a plain
/// directory, never a link.
pub fn launcher_target(launcher: &Path) -> InstallerResult<PathBuf> {
    let exe = fs::canonicalize(launcher).map_err(InstallerError::Io)?;
    let prefix = exe
        .parent()
        .and_then(Path::parent)
        .filter(|p| p.parent().is_some())
        .ok_or_else(|| InstallerError::InvalidPlan(format!("{exe:?} is not a managed launcher")))?
        .to_path_buf();
    if !is_within(&exe, &launcher_path(&prefix)) || !is_within(&launcher_path(&prefix), &exe) {
        return Err(InstallerError::InvalidPlan(format!(
            "{exe:?} is not a managed launcher (expected {:?})",
            launcher_path(&prefix)
        )));
    }
    require_owner(&prefix)?;
    let selection =
        read_selection(&prefix)?.ok_or_else(|| refuse(&prefix, "has no selected release"))?;
    let dest = check_generation_dir(&prefix, &selection.current)?;
    let payload = dest.join(PAYLOAD_NAME);
    let bin = payload.join(BIN_DIR);
    require_plain_dir(&payload)?;
    require_plain_dir(&bin)?;
    let binary = bin.join(host_exe(AGENT_STEM));
    check_binary(&binary)?;
    Ok(binary)
}

/// An owned, exclusively locked managed prefix. The lock is held for
/// the life of the value and released on drop.
#[derive(Debug)]
pub struct ManagedInstall {
    /// Canonical prefix.
    prefix: PathBuf,
    /// The data root as given (absolute); re-resolved on every check.
    data_root: PathBuf,
    /// Holds the exclusive lock on `.install.lock`.
    _lock: fs::File,
}

/// What a prefix holds, for the initialize-only-when-empty rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefixState {
    /// Carries our marker.
    Owned,
    /// Empty, or only our lock file (a crashed initialization).
    Initializable,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OwnerMarker {
    schema: u32,
    owner: String,
}

/// The injected transport: owns the one bundle and hands it out once,
/// so the bundle is moved, never cloned.
struct OwnedBundle {
    body: RefCell<Option<Vec<u8>>>,
}

impl HttpTransport for OwnedBundle {
    fn get(&self, url: &str) -> InstallerResult<Vec<u8>> {
        if url != STAGE_URL {
            return Err(InstallerError::Transport {
                url: url.to_owned(),
                reason: "the managed stage transport serves only its own bundle".into(),
            });
        }
        self.body
            .borrow_mut()
            .take()
            .ok_or_else(|| InstallerError::Transport {
                url: url.to_owned(),
                reason: "bundle bytes were already consumed".into(),
            })
    }
}

impl ManagedInstall {
    /// Validate, create or adopt, and exclusively lock `prefix`.
    ///
    /// Refuses (before any write) a relative prefix or data root, a
    /// `..` component, a filesystem root, an overlap with `data_root`
    /// in either direction, links or reparse points below the prefix,
    /// and a non-empty prefix without our marker. A missing prefix is
    /// created private; an empty one is initialized. A lock held by
    /// anyone else refuses immediately rather than blocking.
    pub fn lock(prefix: &Path, data_root: &Path) -> InstallerResult<Self> {
        let resolved = resolve_prefix(prefix, data_root)?;
        match fs::symlink_metadata(&resolved) {
            Ok(meta) => {
                if !meta.is_dir() {
                    return Err(refuse(&resolved, "is not a directory"));
                }
                classify(&resolved)?;
                refuse_links_below(&resolved)?;
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if let Some(parent) = resolved.parent() {
                    fs::create_dir_all(parent).map_err(InstallerError::Io)?;
                }
                match create_private_dir(&resolved) {
                    Ok(()) => {}
                    // Raced with another creator: the locked recheck
                    // below decides whether it is adoptable.
                    Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                    Err(e) => return Err(InstallerError::Io(e)),
                }
            }
            Err(e) => return Err(InstallerError::Io(e)),
        }
        let canonical = fs::canonicalize(&resolved).map_err(InstallerError::Io)?;
        if canonical != resolved {
            return Err(refuse(
                &resolved,
                &format!("resolved to {canonical:?} after creation; an ancestor changed"),
            ));
        }

        let lock = open_lock_file(&resolved)?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => {
                return Err(refuse(
                    &resolved,
                    "is locked by another installer; try again once it finishes",
                ));
            }
            Err(fs::TryLockError::Error(e)) => return Err(InstallerError::Io(e)),
        }
        let managed = Self {
            prefix: resolved,
            data_root: data_root.to_path_buf(),
            _lock: lock,
        };

        // Under the lock: everything again, then the marker.
        managed.recheck_paths()?;
        if classify(&managed.prefix)? == PrefixState::Initializable {
            set_private(&managed.prefix).map_err(InstallerError::Io)?;
            write_marker(&managed.prefix)?;
            if classify(&managed.prefix)? != PrefixState::Owned {
                return Err(refuse(
                    &managed.prefix,
                    "owner marker did not verify after it was written",
                ));
            }
        }
        Ok(managed)
    }

    /// The canonical prefix this value owns and has locked.
    pub fn prefix(&self) -> &Path {
        &self.prefix
    }

    /// Verify `bytes` against `sha256`, stage them as a native bundle
    /// for `target` (and `version`, when given), and publish the
    /// result as an immutable generation. Re-staging an existing
    /// generation verifies and reuses it without writing.
    pub fn stage(
        &self,
        bytes: Vec<u8>,
        sha256: &str,
        version: Option<&str>,
        target: &str,
        now: i64,
    ) -> InstallerResult<Generation> {
        if !is_sha256_hex(sha256) {
            return Err(InstallerError::InvalidPlan(format!(
                "bundle digest {sha256:?} is not 64 hex characters"
            )));
        }
        let digest = sha256.to_ascii_lowercase();
        if let Some(version) = version
            && !valid_release_version(version)
        {
            return Err(InstallerError::InvalidPlan(format!(
                "requested version {version:?} is not MAJOR.MINOR.PATCH"
            )));
        }
        // Digest first: a wrong bundle never causes a write.
        let actual = sha256_hex(&bytes);
        if actual != digest {
            return Err(InstallerError::HashMismatch {
                expected: digest,
                actual,
            });
        }

        self.recheck_owned()?;
        let releases = self.ensure_releases_dir()?;

        // Known version: an existing generation is reused without
        // extracting anything.
        if let Some(version) = version {
            let generation = Generation {
                version: version.to_owned(),
                sha256: digest.clone(),
            };
            let dest = generation_path(&self.prefix, &generation)?;
            if path_exists(&dest)? {
                let manifest = bundle_manifest_bytes(&bytes)?;
                verify_generation(&dest, &generation, target, &manifest)?;
                return Ok(generation);
            }
        }

        let staging = tempfile::Builder::new()
            .prefix(STAGE_PREFIX)
            .tempdir_in(&self.prefix)
            .map_err(InstallerError::Io)?;
        set_private(staging.path()).map_err(InstallerError::Io)?;
        let payload = staging.path().join(PAYLOAD_NAME);
        let plan = InstallPlan {
            bundle_url: STAGE_URL.to_owned(),
            expected_sha256: digest.clone(),
            signature: None,
            target_dir: payload.clone(),
            backup_dir: staging.path().join(BACKUP_NAME),
            receipt_path: staging.path().join(RECEIPT_NAME),
        };
        let transport = OwnedBundle {
            body: RefCell::new(Some(bytes)),
        };
        let receipt = install(&plan, &transport, None, now)?;
        drop(transport);
        if receipt.sha256 != digest {
            return Err(InstallerError::HashMismatch {
                expected: digest,
                actual: receipt.sha256,
            });
        }

        let meta = verify_native_bundle(&payload, version, target)?;
        require_generation_entries(staging.path())?;
        let generation = Generation {
            version: meta.version,
            sha256: digest,
        };
        let dest = generation_path(&self.prefix, &generation)?;
        if path_exists(&dest)? {
            let manifest = read_capped(&payload.join(MANIFEST_PATH), MAX_MANIFEST_BYTES)?;
            verify_generation(&dest, &generation, target, &manifest)?;
            // `staging` drops here and is removed; nothing published.
            return Ok(generation);
        }

        // Last look under the lock, then publish the whole directory.
        self.recheck_owned()?;
        if path_exists(&dest)? {
            return Err(InstallerError::SwapFailed {
                reason: format!(
                    "generation {dest:?} appeared while staging; refusing to replace it"
                ),
            });
        }
        fs::rename(staging.path(), &dest).map_err(|e| InstallerError::SwapFailed {
            reason: format!("publishing generation {dest:?} failed: {e}"),
        })?;
        // Published: the temp path no longer exists, so stop the
        // guard from trying to remove it.
        let _published_from = staging.keep();
        sync_dir(&releases).map_err(InstallerError::Io)?;
        Ok(generation)
    }

    /// Paths (canonical, not a root, no overlap) and links, again.
    fn recheck_paths(&self) -> InstallerResult<()> {
        let resolved = resolve_prefix(&self.prefix, &self.data_root)?;
        if resolved != self.prefix {
            return Err(refuse(
                &self.prefix,
                &format!("now resolves to {resolved:?}; refusing to continue"),
            ));
        }
        let meta = fs::symlink_metadata(&self.prefix).map_err(InstallerError::Io)?;
        if !meta.is_dir() {
            return Err(refuse(&self.prefix, "is not a directory"));
        }
        refuse_links_below(&self.prefix)
    }

    /// [`Self::recheck_marker`], and no removal in progress: staging,
    /// activation and rollback refuse while `remove.json` exists, so
    /// nothing is published into a prefix that is being taken apart.
    fn recheck_owned(&self) -> InstallerResult<()> {
        self.recheck_marker()?;
        if path_exists(&self.prefix.join(REMOVE_JOURNAL_NAME))? {
            return Err(refuse(
                &self.prefix,
                &format!(
                    "has a removal in progress ({REMOVE_JOURNAL_NAME}); finish the removal \
                     before staging or activating a release"
                ),
            ));
        }
        Ok(())
    }

    /// [`Self::recheck_paths`] plus a marker that still names us.
    fn recheck_marker(&self) -> InstallerResult<()> {
        self.recheck_paths()?;
        match classify(&self.prefix)? {
            PrefixState::Owned => Ok(()),
            PrefixState::Initializable => Err(refuse(
                &self.prefix,
                &format!("lost its {OWNER_MARKER} marker"),
            )),
        }
    }

    /// `<prefix>/releases`, created private when missing.
    fn ensure_releases_dir(&self) -> InstallerResult<PathBuf> {
        let releases = self.prefix.join(RELEASES_DIR);
        match fs::symlink_metadata(&releases) {
            Ok(meta) if meta.is_dir() && !is_link(&meta) => Ok(releases),
            Ok(_) => Err(refuse(
                &self.prefix,
                &format!("{RELEASES_DIR} is not a plain directory"),
            )),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                create_private_dir(&releases).map_err(InstallerError::Io)?;
                sync_dir(&self.prefix).map_err(InstallerError::Io)?;
                Ok(releases)
            }
            Err(e) => Err(InstallerError::Io(e)),
        }
    }

    /// Select `candidate` as the running release.
    ///
    /// The existing selection must parse; the candidate is fully
    /// re-verified and the stable launcher installed (first time) or
    /// verified before `selection.json` is published, last. Selecting
    /// the current release again changes nothing; selecting another
    /// makes the old current the rollback target.
    pub fn activate(&self, candidate: &Generation) -> InstallerResult<Selection> {
        self.recheck_owned()?;
        let existing = read_selection(&self.prefix)?;
        let payload = verify_installed(&self.prefix, candidate)?;
        self.ensure_launcher(&payload)?;
        let next = match existing {
            Some(selection) if &selection.current == candidate => return Ok(selection),
            Some(selection) => Selection {
                schema: SELECTION_SCHEMA,
                current: candidate.clone(),
                previous: Some(selection.current),
            },
            None => Selection {
                schema: SELECTION_SCHEMA,
                current: candidate.clone(),
                previous: None,
            },
        };
        self.publish_selection(&next)?;
        Ok(next)
    }

    /// Swap current and previous. The previous release is fully
    /// re-verified, and the launcher checked, before the swap is
    /// published. Errors with [`NO_PREVIOUS_RELEASE`] when there is
    /// nothing to return to.
    pub fn rollback(&self) -> InstallerResult<Selection> {
        self.recheck_owned()?;
        let no_previous = || InstallerError::RollbackFailed {
            reason: NO_PREVIOUS_RELEASE.to_owned(),
        };
        let selection = read_selection(&self.prefix)?.ok_or_else(no_previous)?;
        let previous = selection.previous.ok_or_else(no_previous)?;
        let payload = verify_installed(&self.prefix, &previous)?;
        self.ensure_launcher(&payload)?;
        let next = Selection {
            schema: SELECTION_SCHEMA,
            current: previous,
            previous: Some(selection.current),
        };
        self.publish_selection(&next)?;
        Ok(next)
    }

    /// Put back exactly `original` — current *and* previous — after a
    /// switch whose new release failed to come up. Unlike
    /// [`Self::rollback`] this is not a swap: the release that failed
    /// is not recorded as the rollback target.
    ///
    /// Same gate as [`Self::activate`]: the existing selection must
    /// parse, `original` must be well formed, its current release is
    /// fully re-verified and the launcher checked, and a previous
    /// release must still be an exact generation directory. Only then
    /// is `selection.json` published, atomically and last. On any
    /// refusal the selection on disk is left as it was.
    pub fn restore_selection(&self, original: &Selection) -> InstallerResult<()> {
        self.recheck_owned()?;
        original.validate(&self.prefix.join(SELECTION_NAME))?;
        read_selection(&self.prefix)?;
        let payload = verify_installed(&self.prefix, &original.current)?;
        self.ensure_launcher(&payload)?;
        if let Some(previous) = &original.previous {
            check_generation_dir(&self.prefix, previous)?;
        }
        self.publish_selection(original)
    }

    /// Install the stable launcher from the verified `payload` when
    /// none is recorded yet; otherwise prove the installed one is the
    /// recorded one. Never replaces an installed launcher.
    fn ensure_launcher(&self, payload: &Path) -> InstallerResult<()> {
        let launcher = launcher_path(&self.prefix);
        let recorded = read_launcher_digest(&self.prefix)?;
        let installed = match fs::symlink_metadata(&launcher) {
            Ok(meta) if !meta.is_file() || is_link(&meta) => {
                return Err(refuse(
                    &self.prefix,
                    &format!("has a launcher {launcher:?} that is not a regular file"),
                ));
            }
            Ok(_) => true,
            Err(e) if e.kind() == io::ErrorKind::NotFound => false,
            Err(e) => return Err(InstallerError::Io(e)),
        };
        match (recorded, installed) {
            (Some(recorded), true) => {
                let actual = hash_file(&launcher)?;
                if actual != recorded {
                    return Err(refuse(
                        &self.prefix,
                        &format!(
                            "has a launcher {launcher:?} with digest {actual} but \
                             {LAUNCHER_DIGEST_NAME} records {recorded}"
                        ),
                    ));
                }
                Ok(())
            }
            (None, true) => Err(refuse(
                &self.prefix,
                &format!(
                    "has a launcher {launcher:?} without {LAUNCHER_DIGEST_NAME}; it was not installed here"
                ),
            )),
            (Some(recorded), false) => {
                // A first install stopped between recording the digest
                // and renaming the launcher: finish it, but only with
                // the very launcher that was recorded.
                let expected = manifest_launcher_digest(payload)?;
                if expected != recorded {
                    return Err(refuse(
                        &self.prefix,
                        &format!(
                            "is missing its launcher; {LAUNCHER_DIGEST_NAME} records {recorded} \
                             but this release carries {expected}"
                        ),
                    ));
                }
                self.install_launcher(payload, &expected, false)
            }
            (None, false) => {
                let expected = manifest_launcher_digest(payload)?;
                self.install_launcher(payload, &expected, true)
            }
        }
    }

    /// Copy `payload`'s launcher to [`launcher_path`], hashing while
    /// writing; the copy must equal `expected`. With `record`, the
    /// digest is made durable before the launcher is renamed in.
    fn install_launcher(
        &self,
        payload: &Path,
        expected: &str,
        record: bool,
    ) -> InstallerResult<()> {
        let source = payload.join(BIN_DIR).join(host_exe(LAUNCHER_STEM));
        let source_meta = fs::symlink_metadata(&source).map_err(InstallerError::Io)?;
        if !source_meta.is_file() || is_link(&source_meta) {
            return Err(refuse_generation(
                payload,
                format!("launcher {source:?} is not a regular file"),
            ));
        }
        let bin = self.prefix.join(BIN_DIR);
        match fs::symlink_metadata(&bin) {
            Ok(meta) if meta.is_dir() && !is_link(&meta) => {}
            Ok(_) => {
                return Err(refuse(
                    &self.prefix,
                    &format!("{BIN_DIR} is not a plain directory"),
                ));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                create_private_dir(&bin).map_err(InstallerError::Io)?;
                sync_dir(&self.prefix).map_err(InstallerError::Io)?;
            }
            Err(e) => return Err(InstallerError::Io(e)),
        }

        let mut tmp = tempfile::Builder::new()
            .prefix(LAUNCHER_TEMP_PREFIX)
            .suffix(TEMP_SUFFIX)
            .tempfile_in(&bin)
            .map_err(InstallerError::Io)?;
        let mut input = fs::File::open(&source).map_err(InstallerError::Io)?;
        let actual = copy_hashing(&mut input, tmp.as_file_mut()).map_err(InstallerError::Io)?;
        if actual != expected {
            return Err(InstallerError::HashMismatch {
                expected: expected.to_owned(),
                actual,
            });
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            tmp.as_file()
                .set_permissions(fs::Permissions::from_mode(0o755))
                .map_err(InstallerError::Io)?;
        }
        tmp.as_file().sync_all().map_err(InstallerError::Io)?;
        if record {
            write_launcher_digest(&self.prefix, expected)?;
        }
        self.recheck_owned()?;
        tmp.persist_noclobber(launcher_path(&self.prefix))
            .map_err(|e| InstallerError::Io(e.error))?;
        sync_dir(&bin).map_err(InstallerError::Io)
    }

    /// Publish `selection` atomically: exclusive same-directory temp,
    /// `fsync`, rename over `selection.json`, then (Unix) `fsync` of
    /// the prefix so the rename itself is durable.
    fn publish_selection(&self, selection: &Selection) -> InstallerResult<()> {
        let path = self.prefix.join(SELECTION_NAME);
        selection.validate(&path)?;
        let mut bytes = serde_json::to_vec(selection)
            .map_err(|e| refuse_selection(&path, format!("could not be rendered: {e}")))?;
        bytes.push(b'\n');
        if bytes.len() as u64 > SELECTION_MAX_BYTES {
            return Err(refuse_selection(
                &path,
                format!("would exceed {SELECTION_MAX_BYTES} bytes"),
            ));
        }
        let mut tmp = tempfile::Builder::new()
            .prefix(SELECTION_TEMP_PREFIX)
            .suffix(TEMP_SUFFIX)
            .tempfile_in(&self.prefix)
            .map_err(InstallerError::Io)?;
        tmp.write_all(&bytes).map_err(InstallerError::Io)?;
        tmp.as_file().sync_all().map_err(InstallerError::Io)?;
        // Last look under the lock before the one visible change.
        self.recheck_owned()?;
        match fs::symlink_metadata(&path) {
            Ok(meta) if !meta.is_file() || is_link(&meta) => {
                return Err(refuse_selection(&path, "is not a regular file"));
            }
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(InstallerError::Io(e)),
        }
        tmp.persist(&path)
            .map_err(|e| InstallerError::Io(e.error))?;
        sync_dir(&self.prefix).map_err(InstallerError::Io)
    }
}

fn refuse(prefix: &Path, why: &str) -> InstallerError {
    InstallerError::InvalidPlan(format!("managed prefix {prefix:?} {why}"))
}

fn refuse_generation(dest: &Path, why: impl Into<String>) -> InstallerError {
    InstallerError::InvalidBundle(format!("managed generation {dest:?}: {}", why.into()))
}

fn refuse_selection(path: &Path, why: impl Into<String>) -> InstallerError {
    InstallerError::InvalidPlan(format!("managed selection {path:?} {}", why.into()))
}

/// `stem` with this host's executable suffix.
fn host_exe(stem: &str) -> String {
    if cfg!(windows) {
        format!("{stem}.exe")
    } else {
        stem.to_owned()
    }
}

fn has_name(path: &Path, name: &str) -> bool {
    path.file_name()
        .is_some_and(|n| same_component(n, std::ffi::OsStr::new(name)))
}

/// `(prefix, generation)` when the canonical `exe` sits exactly at
/// `<prefix>/releases/<generation>/payload/bin/hermes-agent[.exe]`
/// below a non-root prefix; `None` otherwise.
fn agent_layout(exe: &Path) -> Option<(PathBuf, Generation)> {
    if !has_name(exe, &host_exe(AGENT_STEM)) {
        return None;
    }
    let bin = exe.parent().filter(|p| has_name(p, BIN_DIR))?;
    let payload = bin.parent().filter(|p| has_name(p, PAYLOAD_NAME))?;
    let dest = payload.parent()?;
    let generation = Generation::from_dir_name(dest.file_name()?.to_str()?)?;
    let releases = dest.parent().filter(|p| has_name(p, RELEASES_DIR))?;
    let prefix = releases.parent().filter(|p| p.parent().is_some())?;
    Some((prefix.to_path_buf(), generation))
}

/// The prefix must be a plain directory carrying our owner marker.
fn require_owner(prefix: &Path) -> InstallerResult<()> {
    require_plain_dir(prefix)?;
    let marker = prefix.join(OWNER_MARKER);
    match fs::symlink_metadata(&marker) {
        Ok(meta) => check_marker(prefix, &marker, &meta),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Err(refuse(
            prefix,
            &format!("has no {OWNER_MARKER} marker; it is not a managed prefix"),
        )),
        Err(e) => Err(InstallerError::Io(e)),
    }
}

/// An existing marker must be a regular file naming us.
fn check_marker(prefix: &Path, marker: &Path, meta: &fs::Metadata) -> InstallerResult<()> {
    if !meta.is_file() || is_link(meta) {
        return Err(refuse(
            prefix,
            &format!("has an owner marker {OWNER_MARKER} that is not a regular file"),
        ));
    }
    let bytes = read_capped(marker, MAX_MARKER_BYTES)?;
    match serde_json::from_slice::<OwnerMarker>(&bytes) {
        Ok(m) if m.schema == OWNER_SCHEMA && m.owner == OWNER_NAME => Ok(()),
        _ => Err(refuse(
            prefix,
            &format!("has an owner marker {OWNER_MARKER} that does not name {OWNER_NAME}"),
        )),
    }
}

/// `path` exists and is a directory, not a link or reparse point.
fn require_plain_dir(path: &Path) -> InstallerResult<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() && !is_link(&meta) => Ok(()),
        Ok(_) => Err(InstallerError::InvalidBundle(format!(
            "{path:?} is not a plain directory"
        ))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Err(InstallerError::InvalidBundle(
            format!("{path:?} is missing"),
        )),
        Err(e) => Err(InstallerError::Io(e)),
    }
}

/// The installed generation directory for `generation`: `releases`
/// and the generation are plain directories, the generation holds
/// exactly `payload` + `receipt.json`, and the receipt records this
/// digest. Does not hash the payload.
fn check_generation_dir(prefix: &Path, generation: &Generation) -> InstallerResult<PathBuf> {
    let dest = generation_path(prefix, generation)?;
    require_plain_dir(&prefix.join(RELEASES_DIR))?;
    match fs::symlink_metadata(&dest) {
        Ok(meta) if meta.is_dir() && !is_link(&meta) => {}
        Ok(_) => return Err(refuse_generation(&dest, "is not a plain directory")),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return Err(refuse_generation(&dest, "is not installed"));
        }
        Err(e) => return Err(InstallerError::Io(e)),
    }
    require_generation_entries(&dest)?;
    verify_receipt(&dest, generation)?;
    Ok(dest)
}

/// An ordinary, non-empty file (executable on Unix) that can be run.
fn check_binary(path: &Path) -> InstallerResult<()> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return Err(InstallerError::InvalidBundle(format!(
                "release image {path:?} is missing"
            )));
        }
        Err(e) => return Err(InstallerError::Io(e)),
    };
    if !meta.is_file() || is_link(&meta) {
        return Err(InstallerError::InvalidBundle(format!(
            "release image {path:?} is not a regular file"
        )));
    }
    if meta.len() == 0 {
        return Err(InstallerError::InvalidBundle(format!(
            "release image {path:?} is empty"
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o111 == 0 {
            return Err(InstallerError::InvalidBundle(format!(
                "release image {path:?} is not executable"
            )));
        }
    }
    Ok(())
}

/// Full re-verification of an installed generation before it is
/// selected: [`check_generation_dir`], release metadata for this
/// host's executable family, and every payload file against its
/// manifest via [`verify_native_bundle`]. Returns the payload path.
fn verify_installed(prefix: &Path, generation: &Generation) -> InstallerResult<PathBuf> {
    let dest = check_generation_dir(prefix, generation)?;
    let payload = dest.join(PAYLOAD_NAME);
    require_plain_dir(&payload)?;
    let release_bytes = read_capped(&payload.join(RELEASE_METADATA_PATH), MAX_RELEASE_BYTES)?;
    let claimed: ReleaseMeta = serde_json::from_slice(&release_bytes).map_err(|e| {
        refuse_generation(&dest, format!("{RELEASE_METADATA_PATH} is malformed: {e}"))
    })?;
    if target_is_windows(&claimed.target) != cfg!(windows) {
        return Err(refuse_generation(
            &dest,
            format!(
                "is built for {}, which this host cannot run",
                claimed.target
            ),
        ));
    }
    let release = verify_native_bundle(&payload, Some(&generation.version), &claimed.target)?;
    if release.version != generation.version || release.target != claimed.target {
        return Err(refuse_generation(
            &dest,
            format!(
                "payload is release {:?} for {:?}, generation names {:?}",
                release.version, release.target, generation.version
            ),
        ));
    }
    Ok(payload)
}

/// The receipt is a regular, bounded `install::install` receipt of
/// schema 1 recording exactly this generation's digest.
fn verify_receipt(dest: &Path, generation: &Generation) -> InstallerResult<()> {
    let receipt_bytes = read_capped(&dest.join(RECEIPT_NAME), MAX_RECEIPT_BYTES)?;
    let receipt: InstallReceipt = serde_json::from_slice(&receipt_bytes)
        .map_err(|e| refuse_generation(dest, format!("{RECEIPT_NAME} is malformed: {e}")))?;
    if receipt.schema_version != RECEIPT_SCHEMA {
        return Err(refuse_generation(
            dest,
            format!(
                "{RECEIPT_NAME} schema {} is unsupported",
                receipt.schema_version
            ),
        ));
    }
    if receipt.sha256 != generation.sha256 {
        return Err(refuse_generation(
            dest,
            format!(
                "{RECEIPT_NAME} records digest {} but the generation is {}",
                receipt.sha256, generation.sha256
            ),
        ));
    }
    Ok(())
}

/// The launcher's lowercase sha256 as listed in the (just verified)
/// payload manifest.
fn manifest_launcher_digest(payload: &Path) -> InstallerResult<String> {
    let bytes = read_capped(&payload.join(MANIFEST_PATH), MAX_MANIFEST_BYTES)?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|e| InstallerError::Manifest(format!("{MANIFEST_PATH} is not UTF-8: {e}")))?;
    let manifest = BundleManifest::parse_json(text)?;
    let wanted = format!("{BIN_DIR}/{}", host_exe(LAUNCHER_STEM));
    let entry = manifest
        .files
        .iter()
        .find(|f| f.path == wanted)
        .ok_or_else(|| InstallerError::Manifest(format!("manifest does not list {wanted}")))?;
    let digest = entry.sha256.to_ascii_lowercase();
    if !is_lower_sha256(&digest) {
        return Err(InstallerError::Manifest(format!(
            "manifest digest for {wanted} is not 64 hex characters"
        )));
    }
    Ok(digest)
}

/// `<prefix>/launcher.sha256`: `None` when absent; a link, an
/// oversized file, or anything but 64 lowercase hex characters
/// (optionally newline-terminated) is an error.
fn read_launcher_digest(prefix: &Path) -> InstallerResult<Option<String>> {
    let path = prefix.join(LAUNCHER_DIGEST_NAME);
    match fs::symlink_metadata(&path) {
        Ok(meta) if !meta.is_file() || is_link(&meta) => {
            return Err(refuse(
                prefix,
                &format!("has a {LAUNCHER_DIGEST_NAME} that is not a regular file"),
            ));
        }
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(InstallerError::Io(e)),
    }
    let bytes = read_capped(&path, MAX_DIGEST_FILE_BYTES)?;
    let text = std::str::from_utf8(&bytes).unwrap_or("");
    let digest = text.strip_suffix('\n').unwrap_or(text);
    if !is_lower_sha256(digest) {
        return Err(refuse(
            prefix,
            &format!("has a malformed {LAUNCHER_DIGEST_NAME}"),
        ));
    }
    Ok(Some(digest.to_owned()))
}

/// Record the launcher digest through an exclusive same-directory
/// temp file renamed into place without clobbering.
fn write_launcher_digest(prefix: &Path, digest: &str) -> InstallerResult<()> {
    let mut tmp = tempfile::Builder::new()
        .prefix(DIGEST_TEMP_PREFIX)
        .suffix(TEMP_SUFFIX)
        .tempfile_in(prefix)
        .map_err(InstallerError::Io)?;
    tmp.write_all(format!("{digest}\n").as_bytes())
        .map_err(InstallerError::Io)?;
    tmp.as_file().sync_all().map_err(InstallerError::Io)?;
    tmp.persist_noclobber(prefix.join(LAUNCHER_DIGEST_NAME))
        .map_err(|e| InstallerError::Io(e.error))?;
    sync_dir(prefix).map_err(InstallerError::Io)
}

/// Lowercase hex sha256 of a regular file, streamed.
fn hash_file(path: &Path) -> InstallerResult<String> {
    let mut file = fs::File::open(path).map_err(InstallerError::Io)?;
    copy_hashing(&mut file, &mut io::sink()).map_err(InstallerError::Io)
}

/// Copy `input` to `output`, returning the lowercase hex sha256 of
/// exactly the bytes written.
fn copy_hashing(input: &mut impl Read, output: &mut impl Write) -> io::Result<String> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; HASH_BUF_BYTES];
    loop {
        let n = match input.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        hasher.update(&buf[..n]);
        output.write_all(&buf[..n])?;
    }
    output.flush()?;
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

fn is_lower_sha256(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Validate both inputs and return the prefix with every existing
/// ancestor canonicalized. Nothing is written.
fn resolve_prefix(prefix: &Path, data_root: &Path) -> InstallerResult<PathBuf> {
    for (label, path) in [("prefix", prefix), ("data root", data_root)] {
        if !path.is_absolute() {
            return Err(InstallerError::InvalidPlan(format!(
                "managed {label} {path:?} must be an absolute path"
            )));
        }
        if path.components().any(|c| c == Component::ParentDir) {
            return Err(InstallerError::InvalidPlan(format!(
                "managed {label} {path:?} must not contain `..`"
            )));
        }
    }
    let resolved = resolve_existing_ancestors(prefix)?;
    if resolved.parent().is_none() {
        return Err(refuse(&resolved, "is a filesystem root"));
    }
    let data = resolve_existing_ancestors(data_root)?;
    if is_within(&resolved, &data) || is_within(&data, &resolved) {
        return Err(refuse(
            &resolved,
            &format!("overlaps the data root {data:?}"),
        ));
    }
    Ok(resolved)
}

/// Canonicalize the longest existing ancestor of `path` and re-append
/// the missing tail. `path` is absolute and free of `..`.
fn resolve_existing_ancestors(path: &Path) -> InstallerResult<PathBuf> {
    let mut existing = path.to_path_buf();
    let mut tail = Vec::new();
    loop {
        match fs::symlink_metadata(&existing) {
            Ok(_) => break,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                let (Some(name), Some(parent)) = (existing.file_name(), existing.parent()) else {
                    return Err(InstallerError::InvalidPlan(format!(
                        "no existing ancestor of {path:?}"
                    )));
                };
                tail.push(name.to_os_string());
                existing = parent.to_path_buf();
            }
            Err(e) => return Err(InstallerError::Io(e)),
        }
    }
    let mut out = fs::canonicalize(&existing).map_err(InstallerError::Io)?;
    for name in tail.iter().rev() {
        out.push(name);
    }
    Ok(out)
}

/// True iff `inner` equals `outer` or lies below it, by component.
fn is_within(inner: &Path, outer: &Path) -> bool {
    let mut inner_parts = inner.components();
    outer.components().all(|o| {
        inner_parts
            .next()
            .is_some_and(|i| same_component(i.as_os_str(), o.as_os_str()))
    })
}

#[cfg(windows)]
fn same_component(a: &std::ffi::OsStr, b: &std::ffi::OsStr) -> bool {
    // NTFS names compare case-insensitively.
    a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase()
}

#[cfg(not(windows))]
fn same_component(a: &std::ffi::OsStr, b: &std::ffi::OsStr) -> bool {
    a == b
}

fn is_link(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
    }
    #[cfg(not(windows))]
    {
        false
    }
}

fn path_exists(path: &Path) -> InstallerResult<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(InstallerError::Io(e)),
    }
}

/// Walk everything below `root` without following links; refuse the
/// first link or reparse point. An entry that vanishes mid-walk (a
/// staging directory another locked writer just published) is not a
/// link and is skipped.
fn refuse_links_below(root: &Path) -> InstallerResult<()> {
    let mut pending = vec![root.to_path_buf()];
    let mut seen = 0usize;
    while let Some(dir) = pending.pop() {
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound && dir != root => continue,
            Err(e) => return Err(InstallerError::Io(e)),
        };
        for entry in entries {
            let entry = entry.map_err(InstallerError::Io)?;
            seen += 1;
            if seen > MAX_PREFIX_ENTRIES {
                return Err(refuse(
                    root,
                    &format!("holds more than {MAX_PREFIX_ENTRIES} entries"),
                ));
            }
            let path = entry.path();
            let meta = match fs::symlink_metadata(&path) {
                Ok(meta) => meta,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(InstallerError::Io(e)),
            };
            if is_link(&meta) {
                return Err(refuse(
                    root,
                    &format!("contains a link or reparse point at {path:?}"),
                ));
            }
            if meta.is_dir() {
                pending.push(path);
            }
        }
    }
    Ok(())
}

/// Owned (valid marker), initializable (empty or only our lock), or
/// refused as foreign.
fn classify(prefix: &Path) -> InstallerResult<PrefixState> {
    let marker = prefix.join(OWNER_MARKER);
    match fs::symlink_metadata(&marker) {
        Ok(meta) => {
            check_marker(prefix, &marker, &meta)?;
            Ok(PrefixState::Owned)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            for entry in fs::read_dir(prefix).map_err(InstallerError::Io)? {
                let entry = entry.map_err(InstallerError::Io)?;
                if entry.file_name() != LOCK_NAME {
                    return Err(refuse(
                        prefix,
                        &format!(
                            "is not managed by {OWNER_NAME} and is not empty (found {:?})",
                            entry.file_name()
                        ),
                    ));
                }
            }
            Ok(PrefixState::Initializable)
        }
        Err(e) => Err(InstallerError::Io(e)),
    }
}

/// Install the marker through an exclusive same-directory temp file
/// renamed into place without clobbering.
fn write_marker(prefix: &Path) -> InstallerResult<()> {
    let marker = OwnerMarker {
        schema: OWNER_SCHEMA,
        owner: OWNER_NAME.to_owned(),
    };
    let bytes = serde_json::to_vec(&marker)
        .map_err(|e| InstallerError::InvalidPlan(format!("owner marker: {e}")))?;
    let mut tmp = tempfile::Builder::new()
        .prefix(MARKER_TEMP_PREFIX)
        .suffix(MARKER_TEMP_SUFFIX)
        .tempfile_in(prefix)
        .map_err(InstallerError::Io)?;
    tmp.write_all(&bytes).map_err(InstallerError::Io)?;
    tmp.as_file().sync_all().map_err(InstallerError::Io)?;
    tmp.persist_noclobber(prefix.join(OWNER_MARKER))
        .map_err(|e| InstallerError::Io(e.error))?;
    sync_dir(prefix).map_err(InstallerError::Io)
}

/// Open (creating if needed) the lock file, refusing anything but a
/// regular file and, on Unix, a file swapped between check and open.
fn open_lock_file(prefix: &Path) -> InstallerResult<fs::File> {
    let path = prefix.join(LOCK_NAME);
    match fs::symlink_metadata(&path) {
        Ok(meta) if !meta.is_file() || is_link(&meta) => {
            return Err(refuse(
                prefix,
                &format!("has a {LOCK_NAME} that is not a regular file"),
            ));
        }
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(InstallerError::Io(e)),
    }
    let mut options = fs::OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options.open(&path).map_err(InstallerError::Io)?;
    let link_meta = fs::symlink_metadata(&path).map_err(InstallerError::Io)?;
    if !link_meta.is_file() || is_link(&link_meta) {
        return Err(refuse(
            prefix,
            &format!("has a {LOCK_NAME} that is not a regular file"),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let open_meta = file.metadata().map_err(InstallerError::Io)?;
        if (open_meta.dev(), open_meta.ino()) != (link_meta.dev(), link_meta.ino()) {
            return Err(refuse(
                prefix,
                &format!("had its {LOCK_NAME} replaced while opening it"),
            ));
        }
    }
    Ok(file)
}

fn create_private_dir(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new().mode(0o700).create(path)?;
    }
    #[cfg(not(unix))]
    fs::create_dir(path)?;
    set_private(path)
}

/// Owner-only directory on Unix (the umask can only have narrowed
/// the creation mode, so this states the intent exactly).
fn set_private(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Ok(())
    }
}

/// Make a directory's entries durable (a no-op where directories
/// cannot be opened for sync).
fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        fs::File::open(dir)?.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Ok(())
    }
}

/// Read a regular file whole, refusing anything over `cap` bytes.
fn read_capped(path: &Path, cap: u64) -> InstallerResult<Vec<u8>> {
    let meta = fs::symlink_metadata(path).map_err(InstallerError::Io)?;
    if !meta.is_file() {
        return Err(InstallerError::InvalidBundle(format!(
            "{path:?} is not a regular file"
        )));
    }
    let mut bytes = Vec::new();
    fs::File::open(path)
        .map_err(InstallerError::Io)?
        .take(cap.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(InstallerError::Io)?;
    if bytes.len() as u64 > cap {
        return Err(InstallerError::InvalidBundle(format!(
            "{path:?} exceeds {cap} bytes"
        )));
    }
    Ok(bytes)
}

/// The `share/manifest.json` bytes inside the (already digest-checked)
/// bundle archive: what an existing generation's files must match.
fn bundle_manifest_bytes(bytes: &[u8]) -> InstallerResult<Vec<u8>> {
    let mut archive = zip::ZipArchive::new(io::Cursor::new(bytes))?;
    let entry = archive.by_name(MANIFEST_PATH).map_err(|e| {
        InstallerError::InvalidBundle(format!("bundle has no {MANIFEST_PATH}: {e}"))
    })?;
    let mut out = Vec::new();
    entry
        .take(MAX_MANIFEST_BYTES.saturating_add(1))
        .read_to_end(&mut out)
        .map_err(InstallerError::Io)?;
    if out.len() as u64 > MAX_MANIFEST_BYTES {
        return Err(InstallerError::InvalidBundle(format!(
            "bundle {MANIFEST_PATH} exceeds {MAX_MANIFEST_BYTES} bytes"
        )));
    }
    Ok(out)
}

/// A generation directory holds exactly `payload` and `receipt.json`.
fn require_generation_entries(dir: &Path) -> InstallerResult<()> {
    let mut names = Vec::new();
    for entry in fs::read_dir(dir).map_err(InstallerError::Io)? {
        let entry = entry.map_err(InstallerError::Io)?;
        names.push(entry.file_name());
    }
    names.sort();
    if names != [PAYLOAD_NAME, RECEIPT_NAME] {
        return Err(refuse_generation(
            dir,
            format!("holds {names:?}, expected exactly [{PAYLOAD_NAME:?}, {RECEIPT_NAME:?}]"),
        ));
    }
    Ok(())
}

/// Re-verify a published generation before reusing it: plain
/// directory, exact entries, a receipt for this digest, a manifest
/// byte-identical to the bundle's, and every file's size, hash and
/// mode against it. Never writes.
fn verify_generation(
    dest: &Path,
    generation: &Generation,
    target: &str,
    bundle_manifest: &[u8],
) -> InstallerResult<()> {
    let meta = fs::symlink_metadata(dest).map_err(InstallerError::Io)?;
    if !meta.is_dir() || is_link(&meta) {
        return Err(refuse_generation(dest, "is not a plain directory"));
    }
    require_generation_entries(dest)?;
    verify_receipt(dest, generation)?;

    let payload = dest.join(PAYLOAD_NAME);
    let on_disk = read_capped(&payload.join(MANIFEST_PATH), MAX_MANIFEST_BYTES)?;
    if on_disk != bundle_manifest {
        return Err(refuse_generation(
            dest,
            format!("{MANIFEST_PATH} differs from the bundle's"),
        ));
    }
    let release = verify_native_bundle(&payload, Some(&generation.version), target)?;
    if release.version != generation.version {
        return Err(refuse_generation(
            dest,
            format!(
                "payload is release {:?}, generation names {:?}",
                release.version, generation.version
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extract::{BundleEntry, write_bundle_zip};
    use crate::install::InstallReceipt;
    use crate::manifest::{BundleManifest, ManifestFile};
    use crate::transport::sha256_hex;
    use std::fs;
    use std::path::Path;

    const LINUX: &str = "x86_64-unknown-linux-gnu";
    const VERSION: &str = "0.19.37";

    /// Zip bytes of a complete, valid native Linux bundle.
    fn good_bundle_bytes(version: &str) -> Vec<u8> {
        let release = format!("{{\"schema\":1,\"version\":\"{version}\",\"target\":\"{LINUX}\"}}");
        let files: Vec<(&str, Vec<u8>, bool)> = vec![
            ("bin/hermes-agent", b"\x7fELF agent".to_vec(), true),
            ("bin/hermes-launcher", b"\x7fELF launcher".to_vec(), true),
            ("lib/.keep", Vec::new(), false),
            ("share/LICENSE", b"MIT OR Apache-2.0\n".to_vec(), false),
            ("share/release.json", release.into_bytes(), false),
        ];
        let mut manifest = BundleManifest::new();
        for (path, data, executable) in &files {
            manifest.files.push(ManifestFile {
                path: (*path).to_owned(),
                sha256: sha256_hex(data),
                size: data.len() as u64,
                executable: cfg!(unix) && *executable,
            });
        }
        manifest.files.sort_by(|a, b| a.path.cmp(&b.path));
        let mut entries: Vec<BundleEntry> = files
            .into_iter()
            .map(|(name, data, executable)| BundleEntry {
                name: name.to_owned(),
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

    /// Zip bytes that pass the generic layout check but are not a
    /// native bundle (no manifest, no release metadata).
    fn invalid_bundle_bytes() -> Vec<u8> {
        write_bundle_zip(&[
            BundleEntry {
                name: "bin/hermes-agent".into(),
                data: b"agent".to_vec(),
                executable: true,
            },
            BundleEntry {
                name: "lib/.keep".into(),
                data: Vec::new(),
                executable: false,
            },
            BundleEntry {
                name: "share/LICENSE".into(),
                data: b"x".to_vec(),
                executable: false,
            },
        ])
        .expect("zip")
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut out: Vec<String> = fs::read_dir(dir)
            .expect("read_dir")
            .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
            .collect();
        out.sort();
        out
    }

    fn refused_with(result: InstallerResult<ManagedInstall>, needle: &str) {
        match result {
            Err(err) => {
                let text = err.to_string();
                assert!(text.contains(needle), "expected {needle:?} in {text:?}");
            }
            Ok(_) => panic!("expected refusal containing {needle:?}"),
        }
    }

    #[test]
    fn managed_stage_refuses_foreign_or_overlapping_prefix() {
        let root = tempfile::tempdir().expect("tempdir");
        let base = fs::canonicalize(root.path()).expect("canonical");
        let data = base.join("data");
        fs::create_dir(&data).expect("mkdir data");

        // Non-absolute and filesystem-root prefixes.
        refused_with(
            ManagedInstall::lock(Path::new("relative/prefix"), &data),
            "absolute",
        );
        let fs_root = base.ancestors().last().expect("root").to_path_buf();
        refused_with(ManagedInstall::lock(&fs_root, &data), "filesystem root");
        refused_with(ManagedInstall::lock(&base.join("a/../b"), &data), "..");

        // Overlap in either direction, and equality.
        refused_with(ManagedInstall::lock(&data, &data), "overlaps");
        refused_with(ManagedInstall::lock(&data.join("inner"), &data), "overlaps");
        let outer = base.join("outer");
        refused_with(
            ManagedInstall::lock(&outer, &outer.join("data")),
            "overlaps",
        );
        assert!(!outer.exists(), "refusal must not create the prefix");
        assert!(!data.join("inner").exists());

        // Overlap hidden behind a symlinked ancestor is still caught.
        #[cfg(unix)]
        {
            let alias = base.join("alias");
            std::os::unix::fs::symlink(&data, &alias).expect("symlink");
            refused_with(ManagedInstall::lock(&alias.join("x"), &data), "overlaps");
            assert!(!data.join("x").exists());
        }

        // An existing user file makes the prefix foreign; untouched.
        let user = base.join("user-prefix");
        fs::create_dir(&user).expect("mkdir");
        fs::write(user.join("notes.txt"), b"mine").expect("write");
        refused_with(ManagedInstall::lock(&user, &data), "not managed");
        assert_eq!(names(&user), vec!["notes.txt".to_owned()]);
        assert_eq!(fs::read(user.join("notes.txt")).expect("read"), b"mine");

        // A foreign owner marker is refused and left alone.
        let foreign = base.join("foreign-prefix");
        fs::create_dir(&foreign).expect("mkdir");
        let foreign_marker = br#"{"schema":1,"owner":"someone-else"}"#;
        fs::write(foreign.join(OWNER_MARKER), foreign_marker).expect("write");
        refused_with(ManagedInstall::lock(&foreign, &data), "owner");
        assert_eq!(
            fs::read(foreign.join(OWNER_MARKER)).expect("read"),
            foreign_marker
        );
        assert_eq!(names(&foreign), vec![OWNER_MARKER.to_owned()]);

        // A regular file as prefix is refused.
        let file_prefix = base.join("file-prefix");
        fs::write(&file_prefix, b"x").expect("write");
        refused_with(ManagedInstall::lock(&file_prefix, &data), "not a directory");

        // A fresh prefix initializes: private, marked, locked.
        let prefix = base.join("managed");
        let managed = ManagedInstall::lock(&prefix, &data).expect("fresh prefix");
        assert_eq!(managed.prefix(), prefix.as_path());
        let marker: serde_json::Value =
            serde_json::from_slice(&fs::read(prefix.join(OWNER_MARKER)).expect("marker"))
                .expect("json");
        assert_eq!(
            marker,
            serde_json::json!({"schema": 1, "owner": "hermes-agent-rs"})
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&prefix).expect("meta").permissions().mode();
            assert_eq!(mode & 0o777, 0o700, "prefix mode {mode:o}");
        }
        drop(managed);

        // An empty existing prefix initializes too.
        let empty = base.join("empty-prefix");
        fs::create_dir(&empty).expect("mkdir");
        drop(ManagedInstall::lock(&empty, &data).expect("empty prefix"));
        assert!(empty.join(OWNER_MARKER).is_file());

        // A symlink anywhere below the canonical prefix is refused,
        // and an owned prefix re-locks once it is gone.
        #[cfg(unix)]
        {
            let outside = base.join("outside");
            fs::create_dir(&outside).expect("mkdir");
            let link = prefix.join(RELEASES_DIR);
            std::os::unix::fs::symlink(&outside, &link).expect("symlink");
            refused_with(ManagedInstall::lock(&prefix, &data), "link");
            fs::remove_file(&link).expect("unlink");
            fs::create_dir(&link).expect("mkdir releases");
            std::os::unix::fs::symlink(&outside, link.join("deep")).expect("symlink");
            refused_with(ManagedInstall::lock(&prefix, &data), "link");
            fs::remove_file(link.join("deep")).expect("unlink");
        }
        drop(ManagedInstall::lock(&prefix, &data).expect("owned prefix re-locks"));
    }

    #[test]
    fn managed_stage_does_not_publish_bad_bundle() {
        let root = tempfile::tempdir().expect("tempdir");
        let base = fs::canonicalize(root.path()).expect("canonical");
        let data = base.join("data");
        let prefix = base.join("managed");
        let managed = ManagedInstall::lock(&prefix, &data).expect("lock");

        // A good generation first, so "untouched" is observable.
        let good = good_bundle_bytes(VERSION);
        let digest = sha256_hex(&good);
        let first = managed
            .stage(good, &digest, Some(VERSION), LINUX, 100)
            .expect("good stage");
        let gen_dir = generation_path(&prefix, &first).expect("path");
        let receipt_before = fs::read(gen_dir.join(RECEIPT_NAME)).expect("receipt");
        let agent_before = fs::read(gen_dir.join("payload/bin/hermes-agent")).expect("agent");
        let snapshot = names(&prefix);
        let releases = names(&prefix.join(RELEASES_DIR));

        // Wrong checksum: refused before anything is written.
        let other = good_bundle_bytes("0.19.38");
        let wrong = sha256_hex(b"not the bundle");
        match managed.stage(other.clone(), &wrong, Some("0.19.38"), LINUX, 200) {
            Err(InstallerError::HashMismatch { .. }) => {}
            other => panic!("expected HashMismatch, got {other:?}"),
        }
        // Malformed digest and version are refused too.
        assert!(
            managed
                .stage(other.clone(), "ABC", None, LINUX, 200)
                .is_err()
        );
        assert!(
            managed
                .stage(other.clone(), &sha256_hex(&other), Some("1.2"), LINUX, 200)
                .is_err()
        );
        // Version mismatch against release.json.
        assert!(
            managed
                .stage(
                    other.clone(),
                    &sha256_hex(&other),
                    Some("0.19.39"),
                    LINUX,
                    200
                )
                .is_err()
        );
        // Target mismatch.
        assert!(
            managed
                .stage(
                    other.clone(),
                    &sha256_hex(&other),
                    None,
                    "aarch64-apple-darwin",
                    200
                )
                .is_err()
        );

        // Not a native bundle: refused after staging, nothing published.
        let bad = invalid_bundle_bytes();
        let bad_digest = sha256_hex(&bad);
        match managed.stage(bad, &bad_digest, None, LINUX, 300) {
            Err(InstallerError::InvalidBundle(_) | InstallerError::Manifest(_)) => {}
            other => panic!("expected a bundle refusal, got {other:?}"),
        }

        // No temp dir left, no new generation, old one byte-identical.
        assert_eq!(names(&prefix), snapshot);
        assert_eq!(names(&prefix.join(RELEASES_DIR)), releases);
        assert_eq!(
            fs::read(gen_dir.join(RECEIPT_NAME)).expect("receipt"),
            receipt_before
        );
        assert_eq!(
            fs::read(gen_dir.join("payload/bin/hermes-agent")).expect("agent"),
            agent_before
        );
    }

    #[test]
    fn managed_stage_reuses_verified_generation() {
        let root = tempfile::tempdir().expect("tempdir");
        let base = fs::canonicalize(root.path()).expect("canonical");
        let data = base.join("data");
        let prefix = base.join("managed");
        let managed = ManagedInstall::lock(&prefix, &data).expect("lock");

        let bytes = good_bundle_bytes(VERSION);
        let digest = sha256_hex(&bytes);
        let first = managed
            .stage(bytes.clone(), &digest.to_uppercase(), None, LINUX, 100)
            .expect("first stage");
        assert_eq!(
            first,
            Generation {
                version: VERSION.into(),
                sha256: digest.clone()
            }
        );
        let gen_dir = generation_path(&prefix, &first).expect("path");
        assert_eq!(
            gen_dir,
            prefix
                .join(RELEASES_DIR)
                .join(format!("{VERSION}-{digest}"))
        );
        assert_eq!(
            names(&gen_dir),
            vec![PAYLOAD_NAME.to_owned(), RECEIPT_NAME.to_owned()]
        );
        let receipt: InstallReceipt =
            serde_json::from_slice(&fs::read(gen_dir.join(RECEIPT_NAME)).expect("read"))
                .expect("receipt json");
        assert_eq!(receipt.installed_at_unix, 100);
        assert_eq!(receipt.sha256, digest);

        // Same digest and version again: reused, not rewritten — with
        // and without the version known up front.
        let second = managed
            .stage(bytes.clone(), &digest, Some(VERSION), LINUX, 999)
            .expect("reuse with version");
        assert_eq!(second, first);
        let third = managed
            .stage(bytes.clone(), &digest, None, LINUX, 999)
            .expect("reuse without version");
        assert_eq!(third, first);
        let receipt: InstallReceipt =
            serde_json::from_slice(&fs::read(gen_dir.join(RECEIPT_NAME)).expect("read"))
                .expect("receipt json");
        assert_eq!(receipt.installed_at_unix, 100, "receipt was overwritten");
        assert_eq!(names(&prefix.join(RELEASES_DIR)).len(), 1);
        assert!(
            names(&prefix).iter().all(|n| !n.starts_with(STAGE_PREFIX)),
            "staging dir left behind: {:?}",
            names(&prefix)
        );

        // A tampered generation is refused and never overwritten.
        let agent = gen_dir.join("payload/bin/hermes-agent");
        fs::write(&agent, b"\x7fELF tamper").expect("tamper");
        assert!(
            managed
                .stage(bytes.clone(), &digest, Some(VERSION), LINUX, 1000)
                .is_err()
        );
        assert!(managed.stage(bytes, &digest, None, LINUX, 1000).is_err());
        assert_eq!(fs::read(&agent).expect("read"), b"\x7fELF tamper");
    }

    #[test]
    fn managed_stage_lock_excludes_second_writer() {
        let root = tempfile::tempdir().expect("tempdir");
        let base = fs::canonicalize(root.path()).expect("canonical");
        let data = base.join("data");
        let prefix = base.join("managed");

        let first = ManagedInstall::lock(&prefix, &data).expect("first lock");
        refused_with(ManagedInstall::lock(&prefix, &data), "locked");
        drop(first);

        // A lock held by any other handle (another process's
        // installer) also refuses, without blocking.
        let held = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(prefix.join(LOCK_NAME))
            .expect("open lock");
        held.try_lock().expect("hold lock");
        refused_with(ManagedInstall::lock(&prefix, &data), "locked");
        drop(held);

        let again = ManagedInstall::lock(&prefix, &data).expect("lock after release");
        let bytes = good_bundle_bytes(VERSION);
        let digest = sha256_hex(&bytes);
        again
            .stage(bytes, &digest, None, LINUX, 1)
            .expect("stage under lock");
    }

    /// A target whose binary names match this host's, so the stable
    /// launcher and the launch path line up on every platform.
    #[cfg(windows)]
    pub(super) const HOST_TARGET: &str = "x86_64-pc-windows-msvc";
    #[cfg(not(windows))]
    pub(super) const HOST_TARGET: &str = LINUX;
    pub(super) const EXE: &str = if cfg!(windows) { ".exe" } else { "" };
    pub(super) const V1: &str = "0.19.37";
    pub(super) const V2: &str = "0.19.38";

    /// A valid native bundle for this host with chosen binary bytes.
    pub(super) fn host_bundle(version: &str, agent: &[u8], launcher: &[u8]) -> Vec<u8> {
        let release =
            format!("{{\"schema\":1,\"version\":\"{version}\",\"target\":\"{HOST_TARGET}\"}}");
        let files: Vec<(String, Vec<u8>, bool)> = vec![
            (format!("bin/hermes-agent{EXE}"), agent.to_vec(), true),
            (format!("bin/hermes-launcher{EXE}"), launcher.to_vec(), true),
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

    pub(super) fn stage_host(
        managed: &ManagedInstall,
        version: &str,
        agent: &[u8],
        launcher: &[u8],
    ) -> Generation {
        let bytes = host_bundle(version, agent, launcher);
        let digest = sha256_hex(&bytes);
        managed
            .stage(bytes, &digest, Some(version), HOST_TARGET, 100)
            .expect("stage host bundle")
    }

    pub(super) fn agent_of(prefix: &Path, generation: &Generation) -> PathBuf {
        generation_path(prefix, generation)
            .expect("generation path")
            .join(PAYLOAD_NAME)
            .join(BIN_DIR)
            .join(format!("hermes-agent{EXE}"))
    }

    pub(super) fn err_text<T: std::fmt::Debug>(result: InstallerResult<T>) -> String {
        match result {
            Err(err) => err.to_string(),
            Ok(value) => panic!("expected an error, got {value:?}"),
        }
    }

    pub(super) fn fresh_prefix() -> (tempfile::TempDir, PathBuf, PathBuf) {
        let root = tempfile::tempdir().expect("tempdir");
        let base = fs::canonicalize(root.path()).expect("canonical");
        let data = base.join("data");
        let prefix = base.join("managed");
        (root, data, prefix)
    }

    #[test]
    fn managed_selection_activates_and_swaps_back() {
        let (_root, data, prefix) = fresh_prefix();
        let managed = ManagedInstall::lock(&prefix, &data).expect("lock");
        let gen1 = stage_host(&managed, V1, b"\x7fELF agent one", b"\x7fELF launcher one");
        let gen2 = stage_host(&managed, V2, b"\x7fELF agent two", b"\x7fELF launcher two");
        assert_eq!(read_selection(&prefix).expect("read"), None);
        let launcher = launcher_path(&prefix);
        assert!(!launcher.exists(), "staging must not install a launcher");

        // First activation installs the launcher once, from gen1.
        let first = managed.activate(&gen1).expect("activate gen1");
        assert_eq!(
            first,
            Selection {
                schema: 1,
                current: gen1.clone(),
                previous: None
            }
        );
        let launcher_bytes = fs::read(&launcher).expect("launcher");
        assert_eq!(launcher_bytes, b"\x7fELF launcher one");
        let recorded = fs::read_to_string(prefix.join(LAUNCHER_DIGEST_NAME)).expect("digest");
        assert_eq!(recorded.trim_end(), sha256_hex(b"\x7fELF launcher one"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&launcher).expect("meta").permissions().mode();
            assert_ne!(mode & 0o111, 0, "launcher not executable: {mode:o}");
        }

        // New activation: old current becomes previous; launcher stays.
        let second = managed.activate(&gen2).expect("activate gen2");
        assert_eq!(second.current, gen2);
        assert_eq!(second.previous, Some(gen1.clone()));
        assert_eq!(read_selection(&prefix).expect("read"), Some(second.clone()));
        assert_eq!(fs::read(&launcher).expect("launcher"), launcher_bytes);
        assert_eq!(
            launcher_target(&launcher).expect("launch target"),
            fs::canonicalize(agent_of(&prefix, &gen2)).expect("canonical agent")
        );

        // Repeat activation of the current generation keeps previous.
        let again = managed.activate(&gen2).expect("re-activate gen2");
        assert_eq!(again, second);

        // Rollback swaps current and previous, both ways.
        let back = managed.rollback().expect("rollback");
        assert_eq!(back.current, gen1);
        assert_eq!(back.previous, Some(gen2.clone()));
        assert_eq!(read_selection(&prefix).expect("read"), Some(back.clone()));
        assert_eq!(
            launcher_target(&launcher).expect("launch target"),
            fs::canonicalize(agent_of(&prefix, &gen1)).expect("canonical agent")
        );
        let forth = managed.rollback().expect("rollback again");
        assert_eq!(forth.current, gen2);
        assert_eq!(forth.previous, Some(gen1.clone()));
        assert_eq!(fs::read(&launcher).expect("launcher"), launcher_bytes);

        // The selection carries only generation identities.
        let raw: serde_json::Value =
            serde_json::from_slice(&fs::read(prefix.join(SELECTION_NAME)).expect("selection"))
                .expect("json");
        let mut keys: Vec<&String> = raw.as_object().expect("object").keys().collect();
        keys.sort();
        assert_eq!(keys, ["current", "previous", "schema"]);
        // Old generations are retained; no temp files are left.
        assert_eq!(names(&prefix.join(RELEASES_DIR)).len(), 2);
        assert!(
            names(&prefix).iter().all(|n| !n.ends_with(".tmp")),
            "temp file left behind: {:?}",
            names(&prefix)
        );

        // The installed agent is recognized as managed; anything
        // outside the exact layout is a source build.
        assert_eq!(
            managed_prefix(&agent_of(&prefix, &gen1)).expect("managed"),
            Some(prefix.clone())
        );
        let source_build = data.join("target/debug").join(format!("hermes-agent{EXE}"));
        fs::create_dir_all(source_build.parent().expect("parent")).expect("mkdir");
        fs::write(&source_build, b"dev build").expect("write");
        assert_eq!(managed_prefix(&source_build).expect("source build"), None);
        assert_eq!(
            managed_prefix(&launcher).expect("launcher is not an agent"),
            None
        );
        drop(managed);

        // A prefix with one release has nothing to roll back to.
        let (_root2, data2, prefix2) = fresh_prefix();
        let single = ManagedInstall::lock(&prefix2, &data2).expect("lock");
        let text = err_text(single.rollback());
        assert!(text.contains("no previous managed release"), "{text}");
        let only = stage_host(&single, V1, b"\x7fELF agent", b"\x7fELF launcher");
        single.activate(&only).expect("activate");
        let before = fs::read(prefix2.join(SELECTION_NAME)).expect("selection");
        let text = err_text(single.rollback());
        assert!(text.contains("no previous managed release"), "{text}");
        assert_eq!(
            fs::read(prefix2.join(SELECTION_NAME)).expect("selection"),
            before
        );
    }

    #[test]
    fn managed_selection_survives_invalid_candidate() {
        let (_root, data, prefix) = fresh_prefix();
        let managed = ManagedInstall::lock(&prefix, &data).expect("lock");

        // A corrupt candidate on a fresh prefix installs nothing.
        let bad_first = stage_host(&managed, V2, b"\x7fELF agent two", b"\x7fELF launcher two");
        fs::write(agent_of(&prefix, &bad_first), b"\x7fELF tampered").expect("tamper");
        assert!(managed.activate(&bad_first).is_err());
        assert!(!launcher_path(&prefix).exists());
        assert!(!prefix.join(LAUNCHER_DIGEST_NAME).exists());
        assert_eq!(read_selection(&prefix).expect("read"), None);

        let gen1 = stage_host(&managed, V1, b"\x7fELF agent one", b"\x7fELF launcher one");
        managed.activate(&gen1).expect("activate gen1");
        let selection_before = fs::read(prefix.join(SELECTION_NAME)).expect("selection");
        let launcher_before = fs::read(launcher_path(&prefix)).expect("launcher");
        let gen1_target = launcher_target(&launcher_path(&prefix)).expect("boots");

        let refused = |candidate: &Generation| {
            assert!(
                managed.activate(candidate).is_err(),
                "candidate {candidate:?} was activated"
            );
            assert_eq!(
                fs::read(prefix.join(SELECTION_NAME)).expect("selection"),
                selection_before,
                "selection changed after refusing {candidate:?}"
            );
            assert_eq!(
                fs::read(launcher_path(&prefix)).expect("launcher"),
                launcher_before
            );
            assert_eq!(
                launcher_target(&launcher_path(&prefix)).expect("previous still boots"),
                gen1_target
            );
        };

        // Modified binary (manifest hash drift).
        refused(&bad_first);
        // Modified receipt.
        let gen3 = stage_host(
            &managed,
            "0.19.39",
            b"\x7fELF agent 3",
            b"\x7fELF launcher 3",
        );
        let gen3_dir = generation_path(&prefix, &gen3).expect("path");
        fs::write(gen3_dir.join(RECEIPT_NAME), b"{not json").expect("corrupt receipt");
        refused(&gen3);
        // An extra file in the generation directory.
        let gen4 = stage_host(
            &managed,
            "0.19.40",
            b"\x7fELF agent 4",
            b"\x7fELF launcher 4",
        );
        let gen4_dir = generation_path(&prefix, &gen4).expect("path");
        fs::write(gen4_dir.join("extra"), b"x").expect("extra");
        refused(&gen4);
        // An extra file inside the payload.
        let gen5 = stage_host(
            &managed,
            "0.19.41",
            b"\x7fELF agent 5",
            b"\x7fELF launcher 5",
        );
        let gen5_payload = generation_path(&prefix, &gen5)
            .expect("path")
            .join(PAYLOAD_NAME);
        fs::write(gen5_payload.join("bin/surprise"), b"x").expect("extra");
        refused(&gen5);
        // A generation that was never staged, and malformed names.
        refused(&Generation {
            version: "9.9.9".into(),
            sha256: gen1.sha256.clone(),
        });
        refused(&Generation {
            version: "../0.19.37".into(),
            sha256: gen1.sha256.clone(),
        });
        refused(&Generation {
            version: V1.into(),
            sha256: gen1.sha256.to_uppercase(),
        });
        // A generation directory whose digest name disagrees with
        // its receipt (renamed onto another digest).
        let gen6 = stage_host(
            &managed,
            "0.19.42",
            b"\x7fELF agent 6",
            b"\x7fELF launcher 6",
        );
        let forged = Generation {
            version: gen6.version.clone(),
            sha256: "0".repeat(64),
        };
        fs::rename(
            generation_path(&prefix, &gen6).expect("path"),
            generation_path(&prefix, &forged).expect("path"),
        )
        .expect("rename");
        refused(&forged);

        // An interrupted publish leaves only a temp file beside the
        // selection; the previous selection still boots.
        fs::write(prefix.join(".selection.json.crash.tmp"), b"{\"schema\":1,").expect("tmp");
        assert_eq!(
            fs::read(prefix.join(SELECTION_NAME)).expect("selection"),
            selection_before
        );
        assert_eq!(
            launcher_target(&launcher_path(&prefix)).expect("boots"),
            gen1_target
        );
        assert!(gen1_target.is_file());
    }

    #[test]
    fn managed_selection_rejects_traversal_and_wrong_launcher() {
        let (_root, data, prefix) = fresh_prefix();
        let managed = ManagedInstall::lock(&prefix, &data).expect("lock");
        let gen1 = stage_host(&managed, V1, b"\x7fELF agent one", b"\x7fELF launcher one");
        let gen2 = stage_host(&managed, V2, b"\x7fELF agent two", b"\x7fELF launcher two");
        managed.activate(&gen1).expect("activate");
        let selection_path = prefix.join(SELECTION_NAME);
        let good = fs::read(&selection_path).expect("selection");
        let launcher = launcher_path(&prefix);
        let sha = gen1.sha256.clone();

        let entry = |version: &str, sha256: &str| {
            format!(r#"{{"version":"{version}","sha256":"{sha256}"}}"#)
        };
        let forgeries: Vec<String> = vec![
            format!(
                r#"{{"schema":1,"current":{},"previous":null}}"#,
                entry("../../etc", &sha)
            ),
            format!(
                r#"{{"schema":1,"current":{},"previous":null}}"#,
                entry("/bin/sh", &sha)
            ),
            format!(
                r#"{{"schema":1,"current":{},"previous":null}}"#,
                entry(V1, "../../../../bin/sh")
            ),
            format!(
                r#"{{"schema":1,"current":{},"previous":null}}"#,
                entry(V1, &sha.to_uppercase())
            ),
            format!(
                r#"{{"schema":1,"current":{},"previous":{}}}"#,
                entry(V1, &sha),
                entry("1.2", &sha)
            ),
            format!(
                r#"{{"schema":1,"current":{},"previous":{}}}"#,
                entry(V1, &sha),
                entry(V1, &sha)
            ),
            format!(
                r#"{{"schema":2,"current":{},"previous":null}}"#,
                entry(V1, &sha)
            ),
            format!(
                r#"{{"schema":1,"current":{},"previous":null,"path":"/bin/sh"}}"#,
                entry(V1, &sha)
            ),
            format!(
                r#"{{"schema":1,"current":{{"version":"{V1}","sha256":"{sha}","path":"/bin/sh"}},"previous":null}}"#
            ),
            format!(
                r#"{{"schema":1,"current":{},"previous":null}}{}"#,
                entry(V1, &sha),
                " ".repeat(SELECTION_MAX_BYTES as usize)
            ),
            "not json".to_owned(),
        ];
        for forged in &forgeries {
            fs::write(&selection_path, forged).expect("forge");
            assert!(
                read_selection(&prefix).is_err(),
                "read_selection accepted {forged}"
            );
            assert!(
                launcher_target(&launcher).is_err(),
                "launcher accepted {forged}"
            );
            assert!(
                managed.activate(&gen2).is_err(),
                "activation proceeded over {forged}"
            );
            assert_eq!(fs::read(&selection_path).expect("read"), forged.as_bytes());
        }

        // Well formed but naming a generation that is not installed.
        let missing = format!(
            r#"{{"schema":1,"current":{},"previous":null}}"#,
            entry("7.7.7", &sha)
        );
        fs::write(&selection_path, &missing).expect("forge");
        assert!(read_selection(&prefix).expect("parses").is_some());
        let text = err_text(launcher_target(&launcher));
        assert!(text.contains("7.7.7"), "{text}");

        // A selection that is a link is refused.
        #[cfg(unix)]
        {
            let elsewhere = prefix.join("..").join("elsewhere.json");
            fs::write(&elsewhere, &good).expect("write");
            fs::remove_file(&selection_path).expect("unlink");
            std::os::unix::fs::symlink(&elsewhere, &selection_path).expect("symlink");
            assert!(read_selection(&prefix).is_err());
            assert!(launcher_target(&launcher).is_err());
            fs::remove_file(&selection_path).expect("unlink");
        }
        fs::write(&selection_path, &good).expect("restore");
        assert!(launcher_target(&launcher).is_ok());

        // The launcher only resolves from its own stable path.
        assert!(launcher_target(&agent_of(&prefix, &gen1)).is_err());

        // Wrong launcher digest: activation refused, nothing changes.
        let digest_path = prefix.join(LAUNCHER_DIGEST_NAME);
        let digest_good = fs::read(&digest_path).expect("digest");
        fs::write(&digest_path, format!("{}\n", "a".repeat(64))).expect("forge digest");
        assert!(managed.activate(&gen2).is_err());
        fs::write(&digest_path, b"../not-a-digest\n").expect("forge digest");
        assert!(managed.activate(&gen2).is_err());
        fs::write(&digest_path, &digest_good).expect("restore digest");
        // A replaced launcher is refused too.
        let launcher_good = fs::read(&launcher).expect("launcher");
        fs::write(&launcher, b"\x7fELF imposter").expect("replace launcher");
        assert!(managed.activate(&gen2).is_err());
        fs::write(&launcher, &launcher_good).expect("restore launcher");
        // A launcher without its digest is not ours.
        fs::remove_file(&digest_path).expect("remove digest");
        assert!(managed.activate(&gen2).is_err());
        fs::write(&digest_path, &digest_good).expect("restore digest");
        assert_eq!(fs::read(&selection_path).expect("read"), good);
        // Everything restored: activation works again.
        managed.activate(&gen2).expect("activate after restore");
        drop(managed);

        // A foreign layout without our marker is a malformed managed
        // tree; a directory that is not a generation is a source build.
        let fake = data.join("fake");
        let fake_agent = fake
            .join(RELEASES_DIR)
            .join(format!("{V1}-{sha}"))
            .join(PAYLOAD_NAME)
            .join(BIN_DIR)
            .join(format!("hermes-agent{EXE}"));
        fs::create_dir_all(fake_agent.parent().expect("parent")).expect("mkdir");
        fs::write(&fake_agent, b"x").expect("write");
        assert!(managed_prefix(&fake_agent).is_err());
        let not_gen = data
            .join("other/releases/latest/payload/bin")
            .join(format!("hermes-agent{EXE}"));
        fs::create_dir_all(not_gen.parent().expect("parent")).expect("mkdir");
        fs::write(&not_gen, b"x").expect("write");
        assert_eq!(managed_prefix(&not_gen).expect("source build"), None);

        // A wrong-owner prefix is refused by both entry points.
        let agent = agent_of(&prefix, &gen1);
        assert!(managed_prefix(&agent).expect("managed").is_some());
        fs::write(
            prefix.join(OWNER_MARKER),
            br#"{"schema":1,"owner":"someone-else"}"#,
        )
        .expect("foreign owner");
        assert!(managed_prefix(&agent).is_err());
        assert!(launcher_target(&launcher).is_err());
    }

    #[test]
    fn managed_restore_selection_reselects_the_exact_prior_selection() {
        let (_root, data, prefix) = fresh_prefix();
        let managed = ManagedInstall::lock(&prefix, &data).expect("lock");
        let gen1 = stage_host(&managed, V1, b"\x7fELF agent one", b"\x7fELF launcher one");
        let gen2 = stage_host(&managed, V2, b"\x7fELF agent two", b"\x7fELF launcher two");
        let gen3 = stage_host(
            &managed,
            "0.19.39",
            b"\x7fELF agent 3",
            b"\x7fELF launcher 3",
        );
        managed.activate(&gen1).expect("activate gen1");
        let original = managed.activate(&gen2).expect("activate gen2");
        let original_bytes = fs::read(prefix.join(SELECTION_NAME)).expect("selection");
        let launcher = launcher_path(&prefix);

        // A failed update selected gen3; restoring puts back exactly
        // {gen2, previous gen1} — not the rollback swap {gen2, gen3}.
        managed.activate(&gen3).expect("activate gen3");
        managed.restore_selection(&original).expect("restore");
        assert_eq!(
            read_selection(&prefix).expect("read"),
            Some(original.clone())
        );
        assert_eq!(
            fs::read(prefix.join(SELECTION_NAME)).expect("selection"),
            original_bytes
        );
        assert_eq!(
            launcher_target(&launcher).expect("boots"),
            fs::canonicalize(agent_of(&prefix, &gen2)).expect("canonical agent")
        );
        assert!(
            names(&prefix).iter().all(|n| !n.ends_with(".tmp")),
            "temp file left behind: {:?}",
            names(&prefix)
        );
        // Restoring the selection already in place changes nothing.
        managed.restore_selection(&original).expect("idempotent");
        assert_eq!(
            fs::read(prefix.join(SELECTION_NAME)).expect("selection"),
            original_bytes
        );

        // The same verification as activation: a tampered current
        // release is refused and the selection is left as it was.
        managed.activate(&gen3).expect("activate gen3 again");
        let after_gen3 = fs::read(prefix.join(SELECTION_NAME)).expect("selection");
        fs::write(agent_of(&prefix, &gen2), b"\x7fELF tampered").expect("tamper");
        assert!(managed.restore_selection(&original).is_err());
        assert_eq!(
            fs::read(prefix.join(SELECTION_NAME)).expect("selection"),
            after_gen3
        );

        // A previous generation that is not installed is refused too.
        let ghost_previous = Selection {
            schema: SELECTION_SCHEMA,
            current: gen1.clone(),
            previous: Some(Generation {
                version: "7.7.7".into(),
                sha256: gen1.sha256.clone(),
            }),
        };
        let text = err_text(managed.restore_selection(&ghost_previous));
        assert!(text.contains("7.7.7"), "{text}");
        // A malformed selection never reaches disk.
        let same_twice = Selection {
            schema: SELECTION_SCHEMA,
            current: gen1.clone(),
            previous: Some(gen1.clone()),
        };
        assert!(managed.restore_selection(&same_twice).is_err());
        assert_eq!(
            fs::read(prefix.join(SELECTION_NAME)).expect("selection"),
            after_gen3
        );
    }
}
