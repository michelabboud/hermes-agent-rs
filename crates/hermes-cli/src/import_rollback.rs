//! File rollback ledger for forced imports (plan-11 11.07b).
//!
//! [`ImportRollback`] snapshots one live target (plus a database's
//! `-wal`, `-shm` and `-journal` siblings) into private,
//! owner-only, uniquely named preimages on the same filesystem
//! before a forced import mutates anything. If any member publish
//! fails, the caller restores attempted entries in reverse:
//! existing originals are replaced atomically with former
//! permissions restored, and newly published paths whose preimage
//! recorded absence are removed. Removal is restricted to files
//! this publish could have created: capture runs under the import
//! locks before the first mutation, so a path that was absent at
//! capture and exists at restore belongs to this publish — except
//! the first-board leaf, which the caller skips when a
//! non-cooperating board appeared there (see the 11.07b
//! If-clause). Copies are preserved until rollback succeeds;
//! [`ImportRollback::discard`] removes them after a commit (warn
//! only) and they are deliberately kept when a rollback fails, so
//! the operator can recover manually from the reported paths.

use std::path::{Path, PathBuf};

/// Siblings snapshotted alongside a database main file.
const DB_SIBLING_SUFFIXES: [&str; 3] = ["-wal", "-shm", "-journal"];

/// Distinctive infix for rollback preimages. The names also carry a
/// random suffix, so they never collide with real files, archive
/// members, `.import-old*` sidecars or database suffixes.
const ROLLBACK_COPY_INFIX: &str = ".hermes-rollback-";

/// One snapshotted live path: `copy` is `None` exactly when the
/// path was absent at capture (recorded explicitly).
struct Preimage {
    live: PathBuf,
    copy: Option<PathBuf>,
    mode: Option<u32>,
}

/// Rollback ledger for one publish target. Created by
/// [`ImportRollback::capture`] before the target's first mutation.
pub(crate) struct ImportRollback {
    target: PathBuf,
    preimages: Vec<Preimage>,
}

fn sibling_copy_path(live: &Path) -> PathBuf {
    let mut name = live.as_os_str().to_os_string();
    name.push(format!(
        "{ROLLBACK_COPY_INFIX}{}",
        hermes_contracts::Uuid::new_v4().simple()
    ));
    PathBuf::from(name)
}

fn create_exclusive_0600(path: &Path) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    options.open(path)
}

#[cfg(unix)]
fn sync_parent_dir(path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::File::open(parent)?.sync_all()?;
    }
    Ok(())
}

/// Remove the copies recorded so far (best-effort: this runs on an
/// already-failing path) and return the original error. Only
/// preimages created by this capture are ever removed.
fn abandon_partial(preimages: &[Preimage], error: String) -> String {
    for preimage in preimages {
        if let Some(copy) = &preimage.copy {
            let _ = std::fs::remove_file(copy);
        }
    }
    error
}

impl ImportRollback {
    /// Snapshot `target` (plus database siblings when `db`) into
    /// private 0600 preimages. Only `NotFound` reads as absence; any
    /// other read error, a non-regular live path, or a copy failure
    /// discards this run's preimages and refuses before publishing.
    pub(crate) fn capture(target: &Path, db: bool) -> Result<Self, String> {
        let mut paths = vec![target.to_path_buf()];
        if db {
            for suffix in DB_SIBLING_SUFFIXES {
                let mut sibling = target.as_os_str().to_os_string();
                sibling.push(suffix);
                paths.push(PathBuf::from(sibling));
            }
        }
        let mut preimages = Vec::new();
        for live in paths {
            let meta = match std::fs::symlink_metadata(&live) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    preimages.push(Preimage {
                        live,
                        copy: None,
                        mode: None,
                    });
                    continue;
                }
                Err(e) => {
                    return Err(abandon_partial(
                        &preimages,
                        format!("cannot inspect rollback source {}: {e}", live.display()),
                    ));
                }
                Ok(meta) => meta,
            };
            if !meta.is_file() {
                return Err(abandon_partial(
                    &preimages,
                    format!(
                        "cannot snapshot rollback source {}: not a regular file",
                        live.display()
                    ),
                ));
            }
            #[cfg(unix)]
            let mode = {
                use std::os::unix::fs::PermissionsExt as _;
                Some(meta.permissions().mode() & 0o777)
            };
            #[cfg(not(unix))]
            let mode: Option<u32> = None;
            let bytes = match std::fs::read(&live) {
                Ok(bytes) => bytes,
                Err(e) => {
                    return Err(abandon_partial(
                        &preimages,
                        format!("cannot read rollback source {}: {e}", live.display()),
                    ));
                }
            };
            let copy = sibling_copy_path(&live);
            let write = (|| -> std::io::Result<()> {
                use std::io::Write as _;
                let mut file = create_exclusive_0600(&copy)?;
                file.write_all(&bytes)?;
                file.sync_all()?;
                drop(file);
                #[cfg(unix)]
                sync_parent_dir(&copy)?;
                Ok(())
            })();
            if let Err(e) = write {
                let _ = std::fs::remove_file(&copy);
                return Err(abandon_partial(
                    &preimages,
                    format!("cannot stage rollback copy {}: {e}", copy.display()),
                ));
            }
            preimages.push(Preimage {
                live,
                copy: Some(copy),
                mode,
            });
        }
        Ok(Self {
            target: target.to_path_buf(),
            preimages,
        })
    }

    /// Restore every recorded path: existing originals are replaced
    /// atomically with former permissions restored; paths whose
    /// preimage recorded absence are removed (they can only have
    /// been created by this publish — capture ran under the import
    /// locks before the first mutation). Every path is attempted
    /// even after failures, so the error reports all unrestored
    /// paths with their usable copies. Copies are kept either way;
    /// the caller discards them after a successful rollback and
    /// leaves them for manual recovery otherwise.
    pub(crate) fn restore(&self) -> Result<(), String> {
        let mut unrestored = Vec::new();
        for preimage in self.preimages.iter().rev() {
            if let Err(e) = Self::restore_one(preimage) {
                let copy = preimage
                    .copy
                    .as_ref()
                    .map(|path| path.display().to_string())
                    .unwrap_or_else(|| "no copy (was absent at capture)".to_owned());
                unrestored.push(format!(
                    "{} ({e}; usable copy {copy})",
                    preimage.live.display()
                ));
            }
        }
        if unrestored.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "rollback is INCOMPLETE for {}: unrestored paths {}; recover them manually before restarting Hermes processes",
                self.target.display(),
                unrestored.join("; ")
            ))
        }
    }

    fn restore_one(preimage: &Preimage) -> Result<(), String> {
        let Some(copy) = &preimage.copy else {
            // Absent at capture: remove only what this publish
            // created. A directory (or anything unremovable) is left
            // alone and reported rather than force-removed.
            match std::fs::symlink_metadata(&preimage.live) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
                Err(e) => {
                    return Err(format!("cannot inspect {}: {e}", preimage.live.display()));
                }
                Ok(meta) if meta.is_dir() => {
                    return Err(format!(
                        "directory at {}; refusing to remove",
                        preimage.live.display()
                    ));
                }
                Ok(_) => {}
            }
            return std::fs::remove_file(&preimage.live)
                .map_err(|e| format!("cannot remove {}: {e}", preimage.live.display()));
        };
        let bytes = std::fs::read(copy)
            .map_err(|e| format!("cannot read rollback copy {}: {e}", copy.display()))?;
        // Atomic replace through a fresh unique sibling (never the
        // preimage itself: it stays usable if this rename fails).
        let tmp = sibling_copy_path(&preimage.live);
        let install = (|| -> Result<(), String> {
            use std::io::Write as _;
            let mut file = create_exclusive_0600(&tmp)
                .map_err(|e| format!("cannot stage {}: {e}", tmp.display()))?;
            file.write_all(&bytes)
                .map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
            file.sync_all()
                .map_err(|e| format!("cannot sync {}: {e}", tmp.display()))?;
            drop(file);
            #[cfg(unix)]
            if let Some(mode) = preimage.mode {
                use std::os::unix::fs::PermissionsExt as _;
                std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(mode))
                    .map_err(|e| format!("cannot restore permissions on {}: {e}", tmp.display()))?;
            }
            std::fs::rename(&tmp, &preimage.live)
                .map_err(|e| format!("cannot restore {}: {e}", preimage.live.display()))?;
            #[cfg(unix)]
            sync_parent_dir(&preimage.live)
                .map_err(|e| format!("cannot sync {}: {e}", preimage.live.display()))?;
            Ok(())
        })();
        if install.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        install
    }

    /// Captured prior bytes for one member, read back from its
    /// private preimage copy (never the live file). `None` when the
    /// member was absent at capture.
    fn captured_old_member(member: &ImportRollback) -> Result<Option<(Vec<u8>, u32)>, String> {
        let Some(preimage) = member.preimages.first() else {
            return Err("pair rollback is missing a captured member".to_owned());
        };
        let Some(copy) = &preimage.copy else {
            return Ok(None);
        };
        let bytes = std::fs::read(copy)
            .map_err(|e| format!("cannot read rollback copy {}: {e}", copy.display()))?;
        Ok(Some((bytes, preimage.mode.unwrap_or(0o600))))
    }

    /// Remove this entry's preimage copies after its rollback
    /// succeeded (post-commit cleanup warns only). Missing copies
    /// are already gone and read as success.
    pub(crate) fn discard(self) -> Result<(), String> {
        let mut failures = Vec::new();
        for preimage in &self.preimages {
            if let Some(copy) = &preimage.copy {
                match std::fs::remove_file(copy) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => failures.push(format!("{} ({e})", copy.display())),
                }
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "cannot remove rollback copies for {}: {}",
                self.target.display(),
                failures.join(", ")
            ))
        }
    }
}

/// Grouped rollback ledger for one journaled settings pair
/// (`.env` + `config.yaml`) at a profile home (plan-11 11.07c).
/// Both members snapshot exactly like single entries (never
/// databases, so no siblings). Which rollback the caller runs
/// depends on what existed at capture: both old files present
/// means the pair republishes journaled through its retained
/// guard; partial or absent means exact-presence restore from
/// these preimages under that guard.
pub(crate) struct PairRollback {
    home: PathBuf,
    members: [ImportRollback; 2],
}

impl PairRollback {
    /// Snapshot both pair files. A second-member capture failure
    /// discards the first member's copies before refusing, so no
    /// preimage leaks past a refused capture.
    pub(crate) fn capture(home: &Path) -> Result<Self, String> {
        let env = ImportRollback::capture(&home.join(".env"), false)?;
        match ImportRollback::capture(&home.join("config.yaml"), false) {
            Ok(config) => Ok(Self {
                home: home.to_path_buf(),
                members: [env, config],
            }),
            Err(error) => {
                if let Err(warning) = env.discard() {
                    return Err(format!("{error}; {warning}"));
                }
                Err(error)
            }
        }
    }

    /// Whether both old files existed at capture (journaled
    /// republish path) as opposed to partial or absent
    /// (exact-presence ledger path).
    pub(crate) fn both_old_present(&self) -> bool {
        self.members.iter().all(|member| {
            member
                .preimages
                .iter()
                .all(|preimage| preimage.copy.is_some())
        })
    }

    /// Captured prior bytes and modes in (`.env`, `config.yaml`)
    /// order, for journaled republish. Errors when either member
    /// was absent at capture (the caller takes the ledger path
    /// instead) or a copy is unreadable.
    pub(crate) fn captured_old_pair(&self) -> Result<[(Vec<u8>, u32); 2], String> {
        let mut olds = Vec::with_capacity(2);
        for member in &self.members {
            match ImportRollback::captured_old_member(member)? {
                Some(old) => olds.push(old),
                None => {
                    return Err(format!(
                        "no preimage for {}: it was absent at capture",
                        member.target.display()
                    ));
                }
            }
        }
        olds.try_into().map_err(|_| {
            format!(
                "pair rollback for {} captured an unexpected member count",
                self.home.display()
            )
        })
    }

    /// Exact-presence restore of both members (partial/absent
    /// path): existing originals regain bytes and modes, newly
    /// published paths are removed. Every path is attempted even
    /// after failures. Copies are kept either way.
    pub(crate) fn restore(&self) -> Result<(), String> {
        let mut unrestored = Vec::new();
        for member in self.members.iter().rev() {
            for preimage in member.preimages.iter().rev() {
                if let Err(e) = ImportRollback::restore_one(preimage) {
                    let copy = preimage
                        .copy
                        .as_ref()
                        .map(|path| path.display().to_string())
                        .unwrap_or_else(|| "no copy (was absent at capture)".to_owned());
                    unrestored.push(format!(
                        "{} ({e}; usable copy {copy})",
                        preimage.live.display()
                    ));
                }
            }
        }
        if unrestored.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "rollback is INCOMPLETE for {}: unrestored paths {}; recover them manually before restarting Hermes processes",
                self.home.display(),
                unrestored.join("; ")
            ))
        }
    }

    /// Remove both members' copies after a successful rollback or
    /// commit (warn only). Missing copies read as success.
    pub(crate) fn discard(self) -> Result<(), String> {
        let [env, config] = self.members;
        let mut failures = Vec::new();
        for member in [env, config] {
            if let Err(e) = member.discard() {
                failures.push(e);
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(failures.join("; "))
        }
    }
}
