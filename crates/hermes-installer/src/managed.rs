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

use crate::error::{InstallerError, InstallerResult};
use crate::install::{InstallPlan, InstallReceipt, install};
use crate::manifest::is_sha256_hex;
use crate::native_bundle::{MANIFEST_PATH, valid_release_version, verify_native_bundle};
use crate::transport::{HttpTransport, sha256_hex};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};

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
pub struct Generation {
    /// Release version, `MAJOR.MINOR.PATCH`.
    pub version: String,
    /// Lowercase hex sha256 of the bundle bytes.
    pub sha256: String,
}

impl Generation {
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
    let name = if cfg!(windows) {
        "hermes-agent.exe"
    } else {
        "hermes-agent"
    };
    prefix.join(BIN_DIR).join(name)
}

/// `<prefix>/releases/<version>-<sha256>`. The version and the
/// lowercase digest are validated before any path is derived.
pub fn generation_path(prefix: &Path, generation: &Generation) -> InstallerResult<PathBuf> {
    let name = generation.dir_name()?;
    Ok(prefix.join(RELEASES_DIR).join(name))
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

    /// [`Self::recheck_paths`] plus a marker that still names us.
    fn recheck_owned(&self) -> InstallerResult<()> {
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
}

fn refuse(prefix: &Path, why: &str) -> InstallerError {
    InstallerError::InvalidPlan(format!("managed prefix {prefix:?} {why}"))
}

fn refuse_generation(dest: &Path, why: impl Into<String>) -> InstallerError {
    InstallerError::InvalidBundle(format!("managed generation {dest:?}: {}", why.into()))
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
            if !meta.is_file() {
                return Err(refuse(
                    prefix,
                    &format!("has an owner marker {OWNER_MARKER} that is not a regular file"),
                ));
            }
            let bytes = read_capped(&marker, MAX_MARKER_BYTES)?;
            match serde_json::from_slice::<OwnerMarker>(&bytes) {
                Ok(m) if m.schema == OWNER_SCHEMA && m.owner == OWNER_NAME => {
                    Ok(PrefixState::Owned)
                }
                _ => Err(refuse(
                    prefix,
                    &format!("has an owner marker {OWNER_MARKER} that does not name {OWNER_NAME}"),
                )),
            }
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
}
