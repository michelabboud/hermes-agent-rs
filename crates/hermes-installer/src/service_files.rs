//! Ownership guard for the native `hermes-rs-*` service definitions
//! that [`crate::units::native_service_files`] renders.
//!
//! The renderers are pure; they cannot tell whether a unit file already
//! sitting in the user's unit directory is ours. This module answers
//! that question with a receipt, `.hermes-rs-services.json`, kept beside
//! the units:
//!
//! ```json
//! {"schema":1,"spec":<NativeServices>,"files":{"<fixed name>":"<sha256>"},
//!  "pending":{"spec":<NativeServices>,"files":{"<fixed name>":"<sha256>"}}}
//! ```
//!
//! `pending` is present only while a publication is in flight. The
//! rules, after upstream `gateway.py` `_systemd_unit_belongs_to_current_home`
//! and `gateway_launchd.py` `launchd_uninstall`:
//!
//! - Only the platform's exact file names are managed, and only as
//!   ordinary files in a canonical directory. A symlink, a directory or
//!   a FIFO at a managed name is never followed, written or deleted.
//! - A managed name present with no receipt belongs to someone else and
//!   is a conflict for install, remove and status alike. `force` never
//!   overrides that, nor a file whose hash matches no recorded
//!   publication, nor an installation that belongs to another home.
//! - Publishing records the new hashes as `pending` first, then renames
//!   each unit into place from an exclusive same-directory temp, then
//!   finalizes the receipt. An identical retry of an interrupted
//!   publication resumes it; any other request is refused with
//!   [`INTERRUPTED_INSTALL`].
//! - Removal deletes only verified definitions, then the receipt; it is
//!   idempotent and never removes a directory or the lock file.
//!
//! Caller contract (backend wiring lives elsewhere): call
//! [`ServiceFiles::install`] before reloading the service manager, and
//! [`ServiceFiles::remove`] only after a successful stop/unregister. If
//! the manager fails after publication, keep the receipt — the next
//! invocation retries against it.
//!
//! Known limit: a file swapped for a FIFO between the `lstat` and the
//! `open` of an inspection would block the open. The swap is detected
//! for every other file type by comparing inode identity.

use crate::error::{InstallerError, InstallerResult};
use crate::transport::{sha256_hex, sha256_hex_reader};
use crate::units::{
    NATIVE_DASHBOARD_SOCKET, NATIVE_GATEWAY_LABEL, NATIVE_GATEWAY_SERVICE,
    NATIVE_TUI_GATEWAY_LABEL, NATIVE_TUI_GATEWAY_SERVICE, NativeServices, ServicePlatform,
    native_service_files,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, Metadata, OpenOptions, Permissions, TryLockError};
use std::io::{self, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

/// Advisory lock file serializing installers on one unit directory.
/// Created on first use and never unlinked: unlinking a lock file lets
/// two processes hold locks on two different inodes.
pub const SERVICE_FILES_LOCK: &str = ".hermes-rs-services.lock";
/// Ownership receipt beside the managed units.
pub const SERVICE_FILES_RECEIPT: &str = ".hermes-rs-services.json";
/// The refusal for any request other than an identical retry while a
/// publication is pending.
pub const INTERRUPTED_INSTALL: &str = "finish the interrupted gateway install";

/// Receipt format version this module reads and writes.
const RECEIPT_SCHEMA: u32 = 1;
/// A receipt is a few hundred bytes; anything past this is not ours.
const MAX_RECEIPT_BYTES: u64 = 64 * 1024;
/// Unit files are read by the user's service manager only; they carry
/// paths and loopback addresses, no secrets.
const UNIT_MODE: u32 = 0o644;
/// Lock file mode: nothing but the owner needs it.
const LOCK_MODE: u32 = 0o600;
/// Exclusive temp names: a leading dot keeps systemd and launchd from
/// reading a half-written file as a unit.
const TEMP_PREFIX: &str = ".hermes-rs-";
const TEMP_SUFFIX: &str = ".tmp";
/// Length of a lowercase hex sha256 digest.
const SHA256_HEX_LEN: usize = 64;

/// One set of unit hashes and the spec that rendered them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Publication {
    spec: NativeServices,
    files: BTreeMap<String, String>,
}

/// The on-disk receipt. `files` is empty only for a first install whose
/// publication is still pending: nothing is committed yet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema: u32,
    spec: NativeServices,
    files: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pending: Option<Publication>,
}

/// What [`service_files_status`] found in a unit directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServiceFilesStatus {
    /// No receipt and no managed file.
    Absent,
    /// Every managed file is present and matches the receipt.
    Installed(NativeServices),
    /// Owned, but some managed files are missing; install repairs it.
    Incomplete {
        spec: NativeServices,
        missing: Vec<String>,
    },
    /// A publication was interrupted; only an identical install of
    /// `pending` may resume it.
    Interrupted { pending: NativeServices },
}

/// An ordinary file seen at a managed name, with the identity that a
/// later unlink re-checks.
#[derive(Debug, Clone)]
struct Seen {
    hash: String,
    dev: u64,
    ino: u64,
}

/// One read-only pass over a unit directory.
struct Observed {
    receipt: Option<(Receipt, Seen)>,
    present: BTreeMap<String, Seen>,
}

/// Exclusive hold on one unit directory for one platform. The lock is
/// released when this value drops.
#[derive(Debug)]
pub struct ServiceFiles {
    dir: PathBuf,
    platform: ServicePlatform,
    _lock: File,
}

impl ServiceFiles {
    /// Lock `dir` (absolute, canonical, an existing directory) for
    /// `platform`. Another holder is reported, never waited on.
    pub fn lock(dir: &Path, platform: ServicePlatform) -> InstallerResult<Self> {
        let Some(dir) = canonical_unit_dir(dir)? else {
            return Err(InstallerError::InvalidPlan(format!(
                "service directory {} does not exist; create it before installing",
                dir.display()
            )));
        };
        let path = dir.join(SERVICE_FILES_LOCK);
        let lock = open_lock_file(&path)?;
        match lock.try_lock() {
            Ok(()) => Ok(Self {
                dir,
                platform,
                _lock: lock,
            }),
            Err(TryLockError::WouldBlock) => Err(InstallerError::InvalidPlan(format!(
                "another hermes-rs installer holds {}; wait for it to finish",
                path.display()
            ))),
            Err(TryLockError::Error(e)) => Err(InstallerError::Io(e)),
        }
    }

    /// The locked unit directory.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Status of the locked directory; see [`service_files_status`].
    pub fn status(&self) -> InstallerResult<ServiceFilesStatus> {
        service_files_status(&self.dir, self.platform)
    }

    /// Publish `spec`'s units. A first install needs no managed file
    /// present. Over an existing receipt the home must match; a changed
    /// exec or configuration needs `force`. Missing owned files are
    /// repaired. `force` never overrides foreign, modified or symlinked
    /// files, another home, or an interrupted publication.
    pub fn install(&self, spec: &NativeServices, force: bool) -> InstallerResult<()> {
        let rendered = native_service_files(spec, self.platform)?;
        let names = managed_names(self.platform);
        if !rendered.keys().cloned().eq(names.iter().cloned()) {
            return Err(InstallerError::InvalidSpec(format!(
                "renderer produced {:?}, expected the managed names {:?}",
                rendered.keys().collect::<Vec<_>>(),
                names
            )));
        }
        let new_files: BTreeMap<String, String> = rendered
            .iter()
            .map(|(name, body)| (name.clone(), sha256_hex(body.as_bytes())))
            .collect();

        // Preflight: every managed path, and the receipt, is inspected
        // and judged before anything is written.
        let observed = observe(&self.dir, self.platform)?;
        let in_flight = match &observed.receipt {
            None => {
                refuse_unowned(&self.dir, &observed)?;
                Receipt {
                    schema: RECEIPT_SCHEMA,
                    spec: spec.clone(),
                    files: BTreeMap::new(),
                    pending: Some(Publication {
                        spec: spec.clone(),
                        files: new_files.clone(),
                    }),
                }
            }
            Some((receipt, _)) => match &receipt.pending {
                Some(pending) => {
                    if pending.spec != *spec {
                        return Err(InstallerError::InvalidPlan(INTERRUPTED_INSTALL.into()));
                    }
                    verify_owned(&self.dir, &observed, receipt)?;
                    if pending.files != new_files {
                        return Err(InstallerError::InvalidPlan(format!(
                            "{INTERRUPTED_INSTALL}: this hermes build renders the units \
                             differently from the build that started it; rerun the install \
                             with that build"
                        )));
                    }
                    receipt.clone()
                }
                None => {
                    check_identity(&receipt.spec, spec, force)?;
                    let missing = verify_owned(&self.dir, &observed, receipt)?;
                    if receipt.spec != *spec && !force {
                        return Err(InstallerError::InvalidPlan(
                            "the installed gateway services use a different configuration; \
                             pass force to replace it"
                                .into(),
                        ));
                    }
                    if receipt.spec == *spec && missing.is_empty() && receipt.files == new_files {
                        return Ok(());
                    }
                    Receipt {
                        pending: Some(Publication {
                            spec: spec.clone(),
                            files: new_files.clone(),
                        }),
                        ..receipt.clone()
                    }
                }
            },
        };
        if observed.receipt.as_ref().map(|(r, _)| r) != Some(&in_flight) {
            write_receipt(&self.dir, &in_flight)?;
        }

        for (name, body) in &rendered {
            let current = observed.present.get(name).map(|seen| &seen.hash);
            if current != new_files.get(name) {
                publish(&self.dir, name, body.as_bytes(), UNIT_MODE)?;
            }
        }
        sync_dir(&self.dir)?;

        write_receipt(
            &self.dir,
            &Receipt {
                schema: RECEIPT_SCHEMA,
                spec: spec.clone(),
                files: new_files,
                pending: None,
            },
        )
    }

    /// Delete the verified definitions of the installation `spec`
    /// names (same home, same exec), then the receipt. Absent owned
    /// files are skipped, and removing nothing is success. Directories
    /// and the lock file are never removed.
    pub fn remove(&self, spec: &NativeServices) -> InstallerResult<()> {
        spec.validate()?;
        let observed = observe(&self.dir, self.platform)?;
        let Some((receipt, receipt_seen)) = &observed.receipt else {
            return refuse_unowned(&self.dir, &observed);
        };
        if receipt.pending.is_some() {
            return Err(InstallerError::InvalidPlan(INTERRUPTED_INSTALL.into()));
        }
        check_identity(&receipt.spec, spec, false)?;
        verify_owned(&self.dir, &observed, receipt)?;

        for (name, seen) in &observed.present {
            unlink_verified(&self.dir.join(name), seen)?;
        }
        sync_dir(&self.dir)?;
        unlink_verified(&self.dir.join(SERVICE_FILES_RECEIPT), receipt_seen)?;
        sync_dir(&self.dir)
    }
}

/// Read-only status of `dir` for `platform`, without taking the lock.
/// A missing directory is [`ServiceFilesStatus::Absent`]. Foreign,
/// modified or non-ordinary managed files are errors.
pub fn service_files_status(
    dir: &Path,
    platform: ServicePlatform,
) -> InstallerResult<ServiceFilesStatus> {
    let Some(dir) = canonical_unit_dir(dir)? else {
        return Ok(ServiceFilesStatus::Absent);
    };
    let observed = observe(&dir, platform)?;
    let Some((receipt, _)) = &observed.receipt else {
        refuse_unowned(&dir, &observed)?;
        return Ok(ServiceFilesStatus::Absent);
    };
    let missing = verify_owned(&dir, &observed, receipt)?;
    Ok(match &receipt.pending {
        Some(pending) => ServiceFilesStatus::Interrupted {
            pending: pending.spec.clone(),
        },
        None if missing.is_empty() => ServiceFilesStatus::Installed(receipt.spec.clone()),
        None => ServiceFilesStatus::Incomplete {
            spec: receipt.spec.clone(),
            missing,
        },
    })
}

/// The installed spec, `None` when nothing is installed. An incomplete
/// or interrupted installation is an error naming the repair.
pub fn inspect_service_files(
    dir: &Path,
    platform: ServicePlatform,
) -> InstallerResult<Option<NativeServices>> {
    match service_files_status(dir, platform)? {
        ServiceFilesStatus::Absent => Ok(None),
        ServiceFilesStatus::Installed(spec) => Ok(Some(spec)),
        ServiceFilesStatus::Incomplete { missing, .. } => {
            Err(InstallerError::InvalidPlan(format!(
                "the hermes-rs gateway services are incomplete (missing {}); rerun install to repair",
                missing.join(", ")
            )))
        }
        ServiceFilesStatus::Interrupted { .. } => {
            Err(InstallerError::InvalidPlan(INTERRUPTED_INSTALL.into()))
        }
    }
}

/// The exact file names this module manages for `platform`, matching
/// the keys of [`native_service_files`].
fn managed_names(platform: ServicePlatform) -> BTreeSet<String> {
    match platform {
        ServicePlatform::Systemd => [
            NATIVE_GATEWAY_SERVICE,
            NATIVE_DASHBOARD_SOCKET,
            NATIVE_TUI_GATEWAY_SERVICE,
        ]
        .into_iter()
        .map(str::to_owned)
        .collect(),
        ServicePlatform::Launchd => [NATIVE_GATEWAY_LABEL, NATIVE_TUI_GATEWAY_LABEL]
            .into_iter()
            .map(|label| format!("{label}.plist"))
            .collect(),
    }
}

/// `Some(dir)` when `dir` is an absolute, canonical, real directory;
/// `None` when it does not exist. A symlinked or non-canonical path is
/// refused: the managed files must be the ones the manager reads.
fn canonical_unit_dir(dir: &Path) -> InstallerResult<Option<PathBuf>> {
    if !dir.is_absolute() {
        return Err(InstallerError::InvalidPlan(format!(
            "service directory {} must be absolute",
            dir.display()
        )));
    }
    let meta = match fs::symlink_metadata(dir) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(InstallerError::Io(e)),
    };
    if !meta.is_dir() {
        return Err(InstallerError::InvalidPlan(format!(
            "service directory {} is a {}, not a directory",
            dir.display(),
            describe(&meta)
        )));
    }
    let canonical = fs::canonicalize(dir)?;
    if canonical != dir {
        return Err(InstallerError::InvalidPlan(format!(
            "service directory {} is not canonical (it resolves to {})",
            dir.display(),
            canonical.display()
        )));
    }
    Ok(Some(canonical))
}

/// Open the lock file without following a symlink at its name.
fn open_lock_file(path: &Path) -> InstallerResult<File> {
    // O_EXCL creation never follows a symlink: it fails on one.
    match OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(LOCK_MODE)
        .open(path)
    {
        Ok(file) => return Ok(file),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(InstallerError::Io(e)),
    }
    let Some(meta) = lstat_ordinary(path)? else {
        return Err(InstallerError::InvalidPlan(format!(
            "lock file {} vanished while it was being opened; retry",
            path.display()
        )));
    };
    let file = OpenOptions::new().read(true).write(true).open(path)?;
    ensure_same_file(path, &meta, &file)?;
    Ok(file)
}

/// `lstat` a path that must be an ordinary file when present.
fn lstat_ordinary(path: &Path) -> InstallerResult<Option<Metadata>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_file() => Ok(Some(meta)),
        Ok(meta) => Err(InstallerError::InvalidPlan(format!(
            "{} is a {}, not an ordinary file; refusing to touch it",
            path.display(),
            describe(&meta)
        ))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(InstallerError::Io(e)),
    }
}

fn describe(meta: &Metadata) -> &'static str {
    let kind = meta.file_type();
    if kind.is_symlink() {
        "symlink"
    } else if kind.is_dir() {
        "directory"
    } else if kind.is_file() {
        "file"
    } else {
        "special file"
    }
}

/// Refuse when the opened file is not the ordinary file `lstat` saw,
/// i.e. the name was swapped (for a symlink, say) in between.
fn ensure_same_file(path: &Path, seen: &Metadata, file: &File) -> InstallerResult<()> {
    let opened = file.metadata()?;
    if !opened.file_type().is_file() || opened.dev() != seen.dev() || opened.ino() != seen.ino() {
        return Err(InstallerError::InvalidPlan(format!(
            "{} changed while it was being inspected; refusing to touch it",
            path.display()
        )));
    }
    Ok(())
}

/// Open an ordinary file seen by `lstat`, never through a symlink.
fn open_ordinary(path: &Path, seen: &Metadata) -> InstallerResult<File> {
    let file = File::open(path)?;
    ensure_same_file(path, seen, &file)?;
    Ok(file)
}

/// Inspect the receipt and every managed name. Read-only.
fn observe(dir: &Path, platform: ServicePlatform) -> InstallerResult<Observed> {
    let receipt_path = dir.join(SERVICE_FILES_RECEIPT);
    let receipt = match lstat_ordinary(&receipt_path)? {
        None => None,
        Some(meta) => {
            let file = open_ordinary(&receipt_path, &meta)?;
            let mut bytes = Vec::new();
            file.take(MAX_RECEIPT_BYTES + 1).read_to_end(&mut bytes)?;
            if bytes.len() as u64 > MAX_RECEIPT_BYTES {
                return Err(InstallerError::InvalidPlan(format!(
                    "receipt {} exceeds {MAX_RECEIPT_BYTES} bytes; it is not a hermes-rs receipt",
                    receipt_path.display()
                )));
            }
            let receipt: Receipt = serde_json::from_slice(&bytes).map_err(|e| {
                InstallerError::InvalidPlan(format!(
                    "receipt {} is malformed: {e}",
                    receipt_path.display()
                ))
            })?;
            validate_receipt(&receipt, platform).map_err(|reason| {
                InstallerError::InvalidPlan(format!(
                    "receipt {} is invalid: {reason}",
                    receipt_path.display()
                ))
            })?;
            let seen = Seen {
                hash: sha256_hex(&bytes),
                dev: meta.dev(),
                ino: meta.ino(),
            };
            Some((receipt, seen))
        }
    };

    let mut present = BTreeMap::new();
    for name in managed_names(platform) {
        let path = dir.join(&name);
        if let Some(meta) = lstat_ordinary(&path)? {
            let mut file = open_ordinary(&path, &meta)?;
            let hash = sha256_hex_reader(&mut file)?;
            present.insert(
                name,
                Seen {
                    hash,
                    dev: meta.dev(),
                    ino: meta.ino(),
                },
            );
        }
    }
    Ok(Observed { receipt, present })
}

/// Structural checks a parsed receipt must pass for `platform`.
fn validate_receipt(receipt: &Receipt, platform: ServicePlatform) -> Result<(), String> {
    if receipt.schema != RECEIPT_SCHEMA {
        return Err(format!(
            "schema {} is not supported (expected {RECEIPT_SCHEMA})",
            receipt.schema
        ));
    }
    let names = managed_names(platform);
    receipt.spec.validate().map_err(|e| format!("spec: {e}"))?;
    let committed_ok = if receipt.files.is_empty() {
        receipt.pending.is_some()
    } else {
        receipt.files.keys().cloned().eq(names.iter().cloned())
    };
    if !committed_ok {
        return Err(format!(
            "files {:?} are not this platform's managed set {names:?}",
            receipt.files.keys().collect::<Vec<_>>()
        ));
    }
    validate_hashes("files", &receipt.files)?;
    if let Some(pending) = &receipt.pending {
        pending
            .spec
            .validate()
            .map_err(|e| format!("pending spec: {e}"))?;
        if !pending.files.keys().cloned().eq(names.iter().cloned()) {
            return Err(format!(
                "pending files {:?} are not this platform's managed set {names:?}",
                pending.files.keys().collect::<Vec<_>>()
            ));
        }
        validate_hashes("pending files", &pending.files)?;
    }
    Ok(())
}

fn validate_hashes(field: &str, files: &BTreeMap<String, String>) -> Result<(), String> {
    for (name, hash) in files {
        let well_formed = hash.len() == SHA256_HEX_LEN
            && hash
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        if !well_formed {
            return Err(format!(
                "{field}[{name}] is not a lowercase sha256 hex digest"
            ));
        }
    }
    Ok(())
}

/// A managed name present without a receipt is someone else's file.
fn refuse_unowned(dir: &Path, observed: &Observed) -> InstallerResult<()> {
    match observed.present.keys().next() {
        None => Ok(()),
        Some(name) => Err(InstallerError::InvalidPlan(format!(
            "{} exists without a hermes-rs receipt ({SERVICE_FILES_RECEIPT}); it belongs to \
             another installation and is left alone",
            dir.join(name).display()
        ))),
    }
}

/// Every present managed file must hash to a recorded publication
/// (committed, or pending while one is in flight). Returns the managed
/// names that are missing.
fn verify_owned(
    dir: &Path,
    observed: &Observed,
    receipt: &Receipt,
) -> InstallerResult<Vec<String>> {
    let mut missing = Vec::new();
    for name in receipt
        .pending
        .as_ref()
        .map(|p| &p.files)
        .unwrap_or(&receipt.files)
        .keys()
    {
        let Some(seen) = observed.present.get(name) else {
            missing.push(name.clone());
            continue;
        };
        let recorded = |files: &BTreeMap<String, String>| files.get(name) == Some(&seen.hash);
        let owned = recorded(&receipt.files)
            || receipt
                .pending
                .as_ref()
                .is_some_and(|pending| recorded(&pending.files));
        if !owned {
            return Err(InstallerError::InvalidPlan(format!(
                "{} was modified outside hermes-rs (its sha256 matches no recorded \
                 publication); restore or remove it by hand",
                dir.join(name).display()
            )));
        }
    }
    Ok(missing)
}

/// The installation `requested` names must live in the same canonical
/// home as the installed one; its exec may differ only with `force`.
fn check_identity(
    installed: &NativeServices,
    requested: &NativeServices,
    allow_exec_change: bool,
) -> InstallerResult<()> {
    if !same_path(&installed.home, &requested.home) {
        return Err(InstallerError::InvalidPlan(format!(
            "the installed gateway services belong to home {}, not {}; refusing to touch \
             another installation",
            installed.home.display(),
            requested.home.display()
        )));
    }
    if !allow_exec_change && !same_path(&installed.exec, &requested.exec) {
        return Err(InstallerError::InvalidPlan(format!(
            "the installed gateway services run exec {}, not {}; an install may replace \
             it only with force",
            installed.exec.display(),
            requested.exec.display()
        )));
    }
    Ok(())
}

/// Equal as written, or equal once both resolve. A path that no longer
/// resolves compares by its text only.
fn same_path(a: &Path, b: &Path) -> bool {
    a == b
        || matches!(
            (fs::canonicalize(a), fs::canonicalize(b)),
            (Ok(x), Ok(y)) if x == y
        )
}

/// Write `bytes` to an exclusive temp in `dir`, sync it, and rename it
/// over `name`. A rename replaces a directory entry; it never writes
/// through a symlink.
fn publish(dir: &Path, name: &str, bytes: &[u8], mode: u32) -> io::Result<()> {
    let mut tmp = tempfile::Builder::new()
        .prefix(TEMP_PREFIX)
        .suffix(TEMP_SUFFIX)
        .tempfile_in(dir)?;
    tmp.as_file()
        .set_permissions(Permissions::from_mode(mode))?;
    tmp.write_all(bytes)?;
    tmp.as_file().sync_all()?;
    tmp.persist(dir.join(name)).map_err(|e| e.error)?;
    Ok(())
}

fn write_receipt(dir: &Path, receipt: &Receipt) -> InstallerResult<()> {
    let mut text = serde_json::to_string_pretty(receipt)
        .map_err(|e| InstallerError::ReceiptWrite(e.to_string()))?;
    text.push('\n');
    publish(dir, SERVICE_FILES_RECEIPT, text.as_bytes(), UNIT_MODE).map_err(|e| {
        InstallerError::ReceiptWrite(format!(
            "{}: {e}",
            dir.join(SERVICE_FILES_RECEIPT).display()
        ))
    })?;
    sync_dir(dir)
}

/// Unlink `path` only if it is still the ordinary file observed.
/// Already gone is success.
fn unlink_verified(path: &Path, seen: &Seen) -> InstallerResult<()> {
    let Some(meta) = lstat_ordinary(path)? else {
        return Ok(());
    };
    if meta.dev() != seen.dev || meta.ino() != seen.ino {
        return Err(InstallerError::InvalidPlan(format!(
            "{} changed while it was being removed; refusing to delete it",
            path.display()
        )));
    }
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(InstallerError::Io(e)),
    }
}

/// Make renames and unlinks in `dir` durable.
fn sync_dir(dir: &Path) -> InstallerResult<()> {
    File::open(dir)?.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::sha256_hex;
    use crate::units::{NATIVE_GATEWAY_SERVICE, native_service_files};
    use std::collections::BTreeMap;
    use std::fs;
    use std::os::unix::fs::symlink;

    const SYSTEMD: ServicePlatform = ServicePlatform::Systemd;

    struct Fixture {
        _root: tempfile::TempDir,
        units: PathBuf,
        home_a: PathBuf,
        home_b: PathBuf,
        outside: PathBuf,
    }

    fn fixture() -> Fixture {
        let root = tempfile::tempdir().expect("tempdir");
        let base = fs::canonicalize(root.path()).expect("canonical tempdir");
        let units = base.join("systemd-user");
        let home_a = base.join("home-a");
        let home_b = base.join("home-b");
        let outside = base.join("outside");
        for dir in [&units, &home_a, &home_b, &outside] {
            fs::create_dir(dir).expect("mkdir");
        }
        Fixture {
            _root: root,
            units,
            home_a,
            home_b,
            outside,
        }
    }

    fn spec(home: &Path, gateway_port: u16) -> NativeServices {
        NativeServices {
            exec: PathBuf::from("/opt/hermes/bin/hermes"),
            home: home.to_path_buf(),
            gateway: format!("127.0.0.1:{gateway_port}").parse().expect("addr"),
            dashboard: "127.0.0.1:18802".parse().expect("addr"),
            tui: "[::1]:18803".parse().expect("addr"),
        }
    }

    fn rendered(spec: &NativeServices) -> BTreeMap<String, String> {
        native_service_files(spec, SYSTEMD).expect("render")
    }

    fn hashes(files: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        files
            .iter()
            .map(|(name, body)| (name.clone(), sha256_hex(body.as_bytes())))
            .collect()
    }

    fn read(dir: &Path, name: &str) -> String {
        fs::read_to_string(dir.join(name)).expect("read unit")
    }

    fn unit_dir_snapshot(dir: &Path) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        for entry in fs::read_dir(dir).expect("read_dir") {
            let entry = entry.expect("entry");
            let name = entry.file_name().to_string_lossy().into_owned();
            let meta = fs::symlink_metadata(entry.path()).expect("lstat");
            let value = if meta.file_type().is_symlink() {
                format!(
                    "symlink -> {}",
                    fs::read_link(entry.path()).expect("readlink").display()
                )
            } else {
                fs::read_to_string(entry.path()).unwrap_or_default()
            };
            out.insert(name, value);
        }
        out
    }

    fn err_text(result: InstallerResult<impl std::fmt::Debug>) -> String {
        match result {
            Ok(v) => panic!("expected an error, got Ok({v:?})"),
            Err(e) => e.to_string(),
        }
    }

    fn write_receipt_json(dir: &Path, value: &serde_json::Value) {
        fs::write(
            dir.join(SERVICE_FILES_RECEIPT),
            serde_json::to_string_pretty(value).expect("json"),
        )
        .expect("write receipt");
    }

    #[test]
    fn service_files_refuse_unowned_or_modified_unit_even_with_force() {
        let fx = fixture();
        let spec_a = spec(&fx.home_a, 18801);

        // 1. A fixed-name file with no receipt is foreign: refused even
        //    with force, conflicting in status, and left untouched.
        fs::write(fx.units.join(NATIVE_GATEWAY_SERVICE), "[Unit]\nmine\n").expect("seed");
        let guard = ServiceFiles::lock(&fx.units, SYSTEMD).expect("lock");
        let msg = err_text(guard.install(&spec_a, true));
        assert!(msg.contains(NATIVE_GATEWAY_SERVICE), "{msg}");
        let msg = err_text(inspect_service_files(&fx.units, SYSTEMD));
        assert!(msg.contains("receipt"), "{msg}");
        assert!(err_text(guard.remove(&spec_a)).contains(NATIVE_GATEWAY_SERVICE));
        assert_eq!(read(&fx.units, NATIVE_GATEWAY_SERVICE), "[Unit]\nmine\n");
        assert!(!fx.units.join(SERVICE_FILES_RECEIPT).exists());
        fs::remove_file(fx.units.join(NATIVE_GATEWAY_SERVICE)).expect("cleanup seed");

        // 2. A symlink at a fixed name is never followed or replaced.
        let target = fx.outside.join("victim.service");
        fs::write(&target, "victim\n").expect("victim");
        symlink(&target, fx.units.join(NATIVE_GATEWAY_SERVICE)).expect("symlink");
        let msg = err_text(guard.install(&spec_a, true));
        assert!(msg.contains(NATIVE_GATEWAY_SERVICE), "{msg}");
        assert!(
            fs::symlink_metadata(fx.units.join(NATIVE_GATEWAY_SERVICE))
                .expect("lstat")
                .file_type()
                .is_symlink()
        );
        assert_eq!(fs::read_to_string(&target).expect("victim"), "victim\n");
        fs::remove_file(fx.units.join(NATIVE_GATEWAY_SERVICE)).expect("cleanup link");

        // 3. An owned install whose unit was edited: install --force and
        //    remove both refuse, and every file survives.
        guard.install(&spec_a, false).expect("install");
        assert_eq!(
            inspect_service_files(&fx.units, SYSTEMD).expect("status"),
            Some(spec_a.clone())
        );
        let edited = format!("{}# local edit\n", read(&fx.units, NATIVE_GATEWAY_SERVICE));
        fs::write(fx.units.join(NATIVE_GATEWAY_SERVICE), &edited).expect("edit");
        let before = unit_dir_snapshot(&fx.units);
        assert!(err_text(guard.install(&spec_a, true)).contains("modified"));
        assert!(err_text(guard.install(&spec(&fx.home_a, 18811), true)).contains("modified"));
        assert!(err_text(guard.remove(&spec_a)).contains("modified"));
        assert!(err_text(inspect_service_files(&fx.units, SYSTEMD)).contains("modified"));
        assert_eq!(unit_dir_snapshot(&fx.units), before);

        // 4. An owned unit replaced by a symlink is refused the same way.
        fs::remove_file(fx.units.join(NATIVE_GATEWAY_SERVICE)).expect("drop edited");
        symlink(&target, fx.units.join(NATIVE_GATEWAY_SERVICE)).expect("symlink");
        assert!(err_text(guard.install(&spec_a, true)).contains(NATIVE_GATEWAY_SERVICE));
        assert!(err_text(guard.remove(&spec_a)).contains(NATIVE_GATEWAY_SERVICE));
        assert_eq!(fs::read_to_string(&target).expect("victim"), "victim\n");
        assert!(fx.units.join(SERVICE_FILES_RECEIPT).exists());
    }

    #[test]
    fn service_files_refuse_foreign_home() {
        let fx = fixture();
        let spec_a = spec(&fx.home_a, 18801);
        let spec_b = spec(&fx.home_b, 18801);
        let guard = ServiceFiles::lock(&fx.units, SYSTEMD).expect("lock");
        guard.install(&spec_a, false).expect("install a");
        let before = unit_dir_snapshot(&fx.units);

        for force in [false, true] {
            let msg = err_text(guard.install(&spec_b, force));
            assert!(msg.contains("home"), "{msg}");
        }
        assert!(err_text(guard.remove(&spec_b)).contains("home"));

        // A different exec is not the same installation either.
        let mut other_exec = spec_a.clone();
        other_exec.exec = PathBuf::from("/opt/other/bin/hermes");
        assert!(err_text(guard.remove(&other_exec)).contains("exec"));
        assert!(err_text(guard.install(&other_exec, false)).contains("exec"));

        assert_eq!(unit_dir_snapshot(&fx.units), before);
        assert_eq!(
            inspect_service_files(&fx.units, SYSTEMD).expect("status"),
            Some(spec_a.clone())
        );

        // The same home spelled through a symlink is the same home.
        let alias = fx.outside.join("home-a-link");
        symlink(&fx.home_a, &alias).expect("alias");
        guard
            .remove(&spec(&alias, 18801))
            .expect("remove via alias");
        assert_eq!(
            inspect_service_files(&fx.units, SYSTEMD).expect("status"),
            None
        );
    }

    #[test]
    fn service_files_recover_matching_partial_install() {
        let fx = fixture();
        let spec_a = spec(&fx.home_a, 18801);
        let spec_b = spec(&fx.home_a, 18811);
        let files_a = rendered(&spec_a);
        let files_b = rendered(&spec_b);

        // Fresh install interrupted after one unit was published.
        write_receipt_json(
            &fx.units,
            &serde_json::json!({
                "schema": 1,
                "spec": spec_a,
                "files": {},
                "pending": {"spec": spec_a, "files": hashes(&files_a)},
            }),
        );
        fs::write(
            fx.units.join(NATIVE_GATEWAY_SERVICE),
            &files_a[NATIVE_GATEWAY_SERVICE],
        )
        .expect("partial publish");

        let guard = ServiceFiles::lock(&fx.units, SYSTEMD).expect("lock");
        assert_eq!(
            err_text(inspect_service_files(&fx.units, SYSTEMD)),
            format!("invalid install plan: {INTERRUPTED_INSTALL}")
        );
        assert_eq!(
            err_text(guard.install(&spec_b, true)),
            format!("invalid install plan: {INTERRUPTED_INSTALL}")
        );
        assert_eq!(
            err_text(guard.remove(&spec_a)),
            format!("invalid install plan: {INTERRUPTED_INSTALL}")
        );
        guard
            .install(&spec_a, false)
            .expect("identical retry resumes");
        for (name, body) in &files_a {
            assert_eq!(&read(&fx.units, name), body);
        }
        assert_eq!(
            inspect_service_files(&fx.units, SYSTEMD).expect("status"),
            Some(spec_a.clone())
        );

        // An update interrupted half way: old and new hashes both accepted
        // on the identical retry.
        write_receipt_json(
            &fx.units,
            &serde_json::json!({
                "schema": 1,
                "spec": spec_a,
                "files": hashes(&files_a),
                "pending": {"spec": spec_b, "files": hashes(&files_b)},
            }),
        );
        fs::write(
            fx.units.join(NATIVE_GATEWAY_SERVICE),
            &files_b[NATIVE_GATEWAY_SERVICE],
        )
        .expect("partial update");
        assert_eq!(
            err_text(guard.install(&spec_a, true)),
            format!("invalid install plan: {INTERRUPTED_INSTALL}")
        );
        guard.install(&spec_b, false).expect("resume update");
        for (name, body) in &files_b {
            assert_eq!(&read(&fx.units, name), body);
        }
        assert_eq!(
            inspect_service_files(&fx.units, SYSTEMD).expect("status"),
            Some(spec_b.clone())
        );

        // A tampered file during a pending publication blocks the resume.
        write_receipt_json(
            &fx.units,
            &serde_json::json!({
                "schema": 1,
                "spec": spec_b,
                "files": hashes(&files_b),
                "pending": {"spec": spec_a, "files": hashes(&files_a)},
            }),
        );
        fs::write(fx.units.join(NATIVE_GATEWAY_SERVICE), "tampered\n").expect("tamper");
        assert!(err_text(guard.install(&spec_a, false)).contains("modified"));
        assert_eq!(read(&fx.units, NATIVE_GATEWAY_SERVICE), "tampered\n");
    }

    #[test]
    fn service_files_repair_missing_unit_and_repeat_removal() {
        let fx = fixture();
        let spec_a = spec(&fx.home_a, 18801);
        let guard = ServiceFiles::lock(&fx.units, SYSTEMD).expect("lock");
        guard.install(&spec_a, false).expect("install");
        guard.install(&spec_a, false).expect("idempotent reinstall");

        fs::remove_file(fx.units.join(NATIVE_GATEWAY_SERVICE)).expect("lose a unit");
        let msg = err_text(inspect_service_files(&fx.units, SYSTEMD));
        assert!(
            msg.contains("incomplete") && msg.contains(NATIVE_GATEWAY_SERVICE),
            "{msg}"
        );
        guard.install(&spec_a, false).expect("repair");
        assert_eq!(
            inspect_service_files(&fx.units, SYSTEMD).expect("status"),
            Some(spec_a.clone())
        );

        // Changing the spec of an owned install needs force.
        let spec_b = spec(&fx.home_a, 18811);
        assert!(err_text(guard.install(&spec_b, false)).contains("force"));
        guard.install(&spec_b, true).expect("replace with force");
        assert_eq!(
            inspect_service_files(&fx.units, SYSTEMD).expect("status"),
            Some(spec_b.clone())
        );

        // Removal tolerates an already-missing owned file, is repeatable,
        // leaves foreign files, the lock file and the directory alone.
        fs::write(fx.units.join("other.service"), "foreign\n").expect("foreign");
        fs::remove_file(fx.units.join(NATIVE_GATEWAY_SERVICE)).expect("lose a unit");
        guard.remove(&spec_b).expect("remove");
        guard.remove(&spec_b).expect("repeat remove");
        assert_eq!(
            inspect_service_files(&fx.units, SYSTEMD).expect("status"),
            None
        );
        let left: Vec<String> = unit_dir_snapshot(&fx.units).into_keys().collect();
        assert_eq!(left, [SERVICE_FILES_LOCK, "other.service"]);
    }

    #[test]
    fn service_files_lock_reports_contention_and_launchd_names() {
        let fx = fixture();
        let guard = ServiceFiles::lock(&fx.units, SYSTEMD).expect("lock");
        let msg = err_text(ServiceFiles::lock(&fx.units, SYSTEMD).map(|_| ()));
        assert!(msg.contains("another"), "{msg}");
        drop(guard);
        let guard = ServiceFiles::lock(&fx.units, ServicePlatform::Launchd).expect("relock");

        // A launchd receipt is not a systemd receipt.
        let spec_a = spec(&fx.home_a, 18801);
        guard.install(&spec_a, false).expect("launchd install");
        assert!(fx.units.join("ai.hermes-rs.gateway.plist").exists());
        assert_eq!(
            inspect_service_files(&fx.units, ServicePlatform::Launchd).expect("status"),
            Some(spec_a.clone())
        );
        assert!(inspect_service_files(&fx.units, SYSTEMD).is_err());

        // A relative or non-canonical directory is refused.
        assert!(ServiceFiles::lock(Path::new("relative"), SYSTEMD).is_err());
        let alias = fx.outside.join("units-link");
        symlink(&fx.units, &alias).expect("alias");
        assert!(ServiceFiles::lock(&alias, SYSTEMD).is_err());
        assert!(inspect_service_files(&alias, SYSTEMD).is_err());
    }

    #[test]
    fn service_files_managed_names_match_renderer() {
        let fx = fixture();
        let spec_a = spec(&fx.home_a, 18801);
        for platform in [ServicePlatform::Systemd, ServicePlatform::Launchd] {
            let rendered = native_service_files(&spec_a, platform).expect("render");
            let names: Vec<&String> = rendered.keys().collect();
            let managed = managed_names(platform);
            assert_eq!(names, managed.iter().collect::<Vec<_>>());
        }
    }

    #[test]
    fn service_files_reject_malformed_or_symlinked_receipt() {
        let fx = fixture();
        let spec_a = spec(&fx.home_a, 18801);
        let guard = ServiceFiles::lock(&fx.units, SYSTEMD).expect("lock");
        guard.install(&spec_a, false).expect("install");
        let receipt = fx.units.join(SERVICE_FILES_RECEIPT);
        let good = fs::read_to_string(&receipt).expect("receipt");
        let parsed: serde_json::Value = serde_json::from_str(&good).expect("json");
        assert_eq!(parsed["schema"], 1);
        assert!(parsed.get("pending").is_none());

        fs::write(&receipt, good.replace("\"schema\": 1", "\"schema\": 2")).expect("tamper");
        assert!(err_text(guard.install(&spec_a, true)).contains("schema"));
        let before = unit_dir_snapshot(&fx.units);
        assert!(guard.remove(&spec_a).is_err());
        assert_eq!(unit_dir_snapshot(&fx.units), before);

        fs::remove_file(&receipt).expect("drop receipt");
        let elsewhere = fx.outside.join("receipt.json");
        fs::write(&elsewhere, &good).expect("copy");
        symlink(&elsewhere, &receipt).expect("symlink receipt");
        assert!(err_text(inspect_service_files(&fx.units, SYSTEMD)).contains("symlink"));
        assert!(guard.remove(&spec_a).is_err());
        assert_eq!(fs::read_to_string(&elsewhere).expect("copy"), good);
    }
}
