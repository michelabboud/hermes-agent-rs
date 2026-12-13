//! Curator snapshots + rollback (upstream
//! `agent/curator_backup.py`): before a mutating curator pass (and
//! before any rollback), the whole skills tree is archived to
//! `<skills>/.curator_backups/<id>/skills.tar.gz` with a
//! `manifest.json` (`{id, reason, created_at, archive,
//! archive_bytes, skill_files}` — upstream keys).
//!
//! Deviations from upstream, all deliberate:
//! - The tar payload is the hand-rolled [`crate::tar`] subset,
//!   gzip-wrapped via flate2 (already locked; see
//!   `docs/reports/flate2-edge-vetting.md`) with MTIME=0 for
//!   determinism. Python `tarfile` reads/writes the same gzip
//!   framing; legacy plain `skills.tar` snapshots remain
//!   listable and rollable forever.
//! - No `cron-jobs.json` copy: Rust cron state is `cron.db`, not
//!   the Python `jobs.json`, and no cron-rewrite seam exists yet.
//! - Rollback validates the target archive (checksums, member
//!   types, names) BEFORE taking the safety snapshot, so a hostile
//!   or corrupt snapshot changes nothing at all. Upstream stages
//!   first; the safety snapshot still precedes any live mutation.
//! - Only the newest `keep` snapshots are retained (default
//!   [`DEFAULT_BACKUP_KEEP`]); the rollback target and its safety
//!   snapshot are protected from pruning during a rollback.
//! - Snapshot creation, retention pruning, and rollback/restore
//!   serialize on ONE shared advisory lock
//!   (`<skills>/.curator_backups/.backup.lock`, std exclusive file
//!   lock): a retention sweep that finds the lock held skips
//!   `.rollback-staging-*` entirely instead of deleting a live
//!   restore's only staged copies. Staging dirs are created
//!   exclusively (never reused), and the backups root must
//!   resolve canonically under the skills root.

use std::collections::HashSet;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::ledger::format_iso;
use crate::profile_file_lock::ProfileFileLock;
use crate::tar;

/// Default snapshots retained (`curator.backup.keep` default 2,
/// minimum 1, upstream `agent/curator_backup.py`).
pub const DEFAULT_BACKUP_KEEP: usize = 2;

/// Snapshot archive file name (upstream `_ARCHIVE_NAME`).
pub const SNAPSHOT_ARCHIVE_NAME: &str = "skills.tar.gz";
/// Pre-gzip snapshot archive name; still listed and rolled back.
pub const LEGACY_SNAPSHOT_ARCHIVE_NAME: &str = "skills.tar";

const USAGE_FILE_NAME: &str = ".usage.json";
const USAGE_LOCK_NAME: &str = ".usage.json.lock";

/// Top-level names never archived (upstream
/// `_EXCLUDE_TOP_LEVEL`): recovery state must survive a rollback.
const EXCLUDED_TOP_LEVEL: &[&str] = &[
    ".curator_backups",
    ".hub",
    ".locks",
    ".git",
    ".archive",
    ".curator_ledger.jsonl",
    USAGE_LOCK_NAME,
];

/// Directory components treated as transient anywhere in the tree
/// (upstream `TRANSIENT_DIRS`).
const TRANSIENT_DIRS: &[&str] = &[
    ".venv",
    "venv",
    "env",
    ".env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".git",
];

fn is_excluded_rel(root: &Path, rel: &Path) -> bool {
    let comps: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    if comps.is_empty() {
        return false;
    }
    // Excluded state at ANY depth (R3 spec): a nested `.git`,
    // `.locks`, or `.archive` never enters a snapshot.
    if comps
        .iter()
        .any(|c| EXCLUDED_TOP_LEVEL.contains(&c.as_str()))
    {
        return true;
    }
    // Transient dirs: any directory component (a trailing file
    // named e.g. "env" is content, not a venv).
    let last = comps.len() - 1;
    let is_last_dir = root.join(rel).is_dir();
    comps
        .iter()
        .enumerate()
        .any(|(i, c)| TRANSIENT_DIRS.contains(&c.as_str()) && (i < last || is_last_dir))
}

/// `<skills_root>/.curator_backups`.
pub fn backups_root(skills_root: &Path) -> PathBuf {
    skills_root.join(".curator_backups")
}

/// Shared backup lock file name inside the backups root.
const BACKUP_LOCK_FILE: &str = ".backup.lock";
/// How long snapshot/restore poll for the shared backup lock
/// before refusing honestly (naming the holder when stamped).
const BACKUP_LOCK_TIMEOUT: Duration = Duration::from_secs(10);
/// Poll interval while waiting for the shared backup lock.
const BACKUP_LOCK_POLL: Duration = Duration::from_millis(50);

fn backup_lock_path(skills_root: &Path) -> PathBuf {
    backups_root(skills_root).join(BACKUP_LOCK_FILE)
}

/// Stamp this process's PID into the lock file (best-effort,
/// the lock is already held) so a contender can name the holder.
fn stamp_lock_pid(file: &std::fs::File) {
    let mut view: &std::fs::File = file;
    if view.seek(SeekFrom::Start(0)).is_ok() {
        let _ = view.set_len(0);
        let _ = write!(view, "{}", std::process::id());
    }
}

/// Read the holder PID stamped in the lock file, if parsable.
fn read_lock_pid(lock_path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(lock_path).ok()?;
    let pid = text.split_whitespace().next()?;
    pid.parse::<u32>().ok()?;
    Some(pid.to_owned())
}

fn open_lock_file(lock_path: &Path) -> Result<std::fs::File, String> {
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)
        .map_err(|e| format!("cannot open backup lock {}: {e}", lock_path.display()))
}

/// Owned guard for the ONE shared backup lock. Holding it
/// serializes snapshot creation/publish, retention pruning,
/// and rollback/restore across processes. `Drop` unlocks;
/// the lock file itself is never unlinked, and the kernel
/// releases the lock when the holder process dies.
struct BackupLockGuard {
    file: std::fs::File,
}

impl Drop for BackupLockGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// Single non-blocking attempt at the shared backup lock.
/// `Ok(None)` means another process holds it (callers that
/// cannot safely proceed — the retention sweep — skip).
/// The backups root must already exist.
fn try_acquire_backup_lock(skills_root: &Path) -> Result<Option<BackupLockGuard>, String> {
    let path = backup_lock_path(skills_root);
    let file = open_lock_file(&path)?;
    match file.try_lock() {
        Ok(()) => {
            stamp_lock_pid(&file);
            Ok(Some(BackupLockGuard { file }))
        }
        Err(std::fs::TryLockError::WouldBlock) => Ok(None),
        Err(std::fs::TryLockError::Error(e)) => Err(format!("cannot lock {}: {e}", path.display())),
    }
}

/// Acquire the shared backup lock, polling until
/// [`BACKUP_LOCK_TIMEOUT`]. On refusal the error names the
/// lock file and stamped holder PID and states nothing was
/// changed. The backups root must already exist.
fn acquire_backup_lock(skills_root: &Path) -> Result<BackupLockGuard, String> {
    let path = backup_lock_path(skills_root);
    let file = open_lock_file(&path)?;
    let started = Instant::now();
    loop {
        match file.try_lock() {
            Ok(()) => {
                stamp_lock_pid(&file);
                return Ok(BackupLockGuard { file });
            }
            Err(std::fs::TryLockError::WouldBlock) => {
                if started.elapsed() >= BACKUP_LOCK_TIMEOUT {
                    let holder = read_lock_pid(&path)
                        .map(|pid| format!(" (held by pid {pid})"))
                        .unwrap_or_default();
                    return Err(format!(
                        "skills backup lock {} is held by another process{holder}; \
                         wait for it to finish and retry — nothing was changed",
                        path.display()
                    ));
                }
                std::thread::sleep(BACKUP_LOCK_POLL);
            }
            Err(std::fs::TryLockError::Error(e)) => {
                return Err(format!("cannot lock {}: {e}", path.display()));
            }
        }
    }
}

/// Resolve the backups root and refuse when it already exists
/// in a form whose canonical target escapes the skills root
/// (a symlinked `.curator_backups` must never redirect
/// snapshot writes outside the profile). Creates the root
/// when absent, then re-checks containment after creation.
fn ensure_backups_root_contained(skills_root: &Path) -> Result<PathBuf, String> {
    let backups = backups_root(skills_root);
    let canon_root = skills_root
        .canonicalize()
        .map_err(|e| format!("cannot resolve {}: {e}", skills_root.display()))?;
    let check = |backups: &Path| -> Result<(), String> {
        let canon = backups
            .canonicalize()
            .map_err(|e| format!("cannot resolve {}: {e}", backups.display()))?;
        if !canon.starts_with(&canon_root) {
            return Err(format!(
                "refusing to use backup destination {}: it resolves to {} \
                 outside the skills root {} — nothing was changed",
                backups.display(),
                canon.display(),
                canon_root.display()
            ));
        }
        Ok(())
    };
    if backups.symlink_metadata().is_ok() {
        check(&backups)?;
    }
    std::fs::create_dir_all(&backups)
        .map_err(|e| format!("cannot create {}: {e}", backups.display()))?;
    check(&backups)?;
    Ok(backups)
}

/// Create a staging directory EXCLUSIVELY under `parent` with
/// a `{prefix}-{pid}-{n}` name, retrying the next suffix when
/// a name is taken. A pre-existing directory with a colliding
/// name (a live sibling's staging, or a planted entry) is
/// never reused, emptied, or deleted.
fn create_staging_dir_exclusive(parent: &Path, prefix: &str) -> Result<PathBuf, String> {
    for attempt in 0..100u32 {
        let candidate = parent.join(format!("{prefix}-{}-{attempt}", std::process::id()));
        match std::fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(format!(
                    "cannot create staging {}: {e}",
                    candidate.display()
                ));
            }
        }
    }
    Err(format!(
        "cannot create a unique staging directory under {}: every candidate name is taken",
        parent.display()
    ))
}

/// Snapshot id for `now_epoch`: `YYYY-MM-DDTHH-MM-SSZ` (upstream
/// uses dashes so ids are filename-safe on every filesystem).
pub fn snapshot_id(now_epoch: i64) -> String {
    format_iso(now_epoch).replace(':', "-")
}

/// One snapshot on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotInfo {
    pub id: String,
    pub dir: PathBuf,
    pub archive: PathBuf,
    pub reason: String,
    pub created_at: String,
    pub archive_bytes: u64,
    pub skill_files: usize,
}

fn sync_file(path: &Path) -> Result<(), String> {
    let f = std::fs::File::open(path)
        .map_err(|e| format!("cannot open {} to sync: {e}", path.display()))?;
    f.sync_all()
        .map_err(|e| format!("cannot sync {}: {e}", path.display()))
}

/// Snapshot the skills tree. `Ok(None)` when `skills_root` does not
/// exist (upstream parity: nothing to back up). On any failure the
/// partial staging dir is removed and `Err` returned — a snapshot
/// either lands whole or not at all. Retention keeps the newest
/// `keep` ids plus any in `protect`.
pub fn snapshot_skills(
    skills_root: &Path,
    reason: &str,
    keep: usize,
    now_epoch: i64,
) -> Result<Option<SnapshotInfo>, String> {
    snapshot_skills_protected(skills_root, reason, keep, now_epoch, &[])
}

fn snapshot_skills_protected(
    skills_root: &Path,
    reason: &str,
    keep: usize,
    now_epoch: i64,
    protect: &[String],
) -> Result<Option<SnapshotInfo>, String> {
    if !skills_root.is_dir() {
        return Ok(None);
    }
    // Serialize against a concurrent rollback/restore and other
    // snapshot writers for the whole archive+publish, so the
    // tree being archived can never be mid-restore staging.
    ensure_backups_root_contained(skills_root)?;
    let lock = acquire_backup_lock(skills_root)?;
    let result = snapshot_skills_locked(skills_root, reason, now_epoch);
    let info = match result {
        Ok(Some(info)) => info,
        Ok(None) => return Ok(None),
        Err(e) => return Err(e),
    };
    // Prune only after releasing the lock, through the
    // detecting sweep: if a restore claimed the lock in the
    // gap, the sweep skips entirely (its staging dirs may
    // hold the only copies of omitted live files).
    drop(lock);
    prune_snapshots(skills_root, keep.max(1), protect);
    Ok(Some(info))
}

/// Archive + publish one snapshot. The caller must hold the
/// shared backup lock (see [`acquire_backup_lock`]); retention
/// pruning is the caller's job after releasing it.
fn snapshot_skills_locked(
    skills_root: &Path,
    reason: &str,
    now_epoch: i64,
) -> Result<Option<SnapshotInfo>, String> {
    if !skills_root.is_dir() {
        return Ok(None);
    }
    let root = skills_root.to_path_buf();
    let bytes = tar::archive_tree(skills_root, &|rel| is_excluded_rel(&root, rel))?;
    let members = tar::parse_archive(&bytes)?;
    let skill_files = members
        .iter()
        .filter(|m| !m.is_dir && m.name.ends_with("SKILL.md"))
        .count();
    let backups = backups_root(skills_root);
    std::fs::create_dir_all(&backups)
        .map_err(|e| format!("cannot create {}: {e}", backups.display()))?;
    let base_id = snapshot_id(now_epoch);
    let mut id = base_id.clone();
    let mut suffix = 0u32;
    while backups.join(&id).exists() {
        suffix += 1;
        id = format!("{base_id}-{suffix:02}");
    }
    let staging = create_staging_dir_exclusive(&backups, &format!(".tmp-{id}"))?;
    let dest_dir = backups.join(&id);
    let gz_bytes = tar::gzip_bytes(&bytes)?;
    let result = (|| -> Result<SnapshotInfo, String> {
        let archive_path = staging.join(SNAPSHOT_ARCHIVE_NAME);
        {
            let mut f = std::fs::File::create(&archive_path)
                .map_err(|e| format!("cannot create {}: {e}", archive_path.display()))?;
            f.write_all(&gz_bytes)
                .map_err(|e| format!("cannot write {}: {e}", archive_path.display()))?;
            f.sync_all()
                .map_err(|e| format!("cannot sync {}: {e}", archive_path.display()))?;
        }
        let created_at = format_iso(now_epoch);
        let manifest = serde_json::json!({
            "id": id,
            "reason": reason,
            "created_at": created_at,
            "archive": SNAPSHOT_ARCHIVE_NAME,
            "archive_bytes": gz_bytes.len(),
            "skill_files": skill_files,
        });
        let manifest_path = staging.join("manifest.json");
        std::fs::write(
            &manifest_path,
            format!(
                "{}\n",
                serde_json::to_string_pretty(&manifest).unwrap_or_default()
            ),
        )
        .map_err(|e| format!("cannot write {}: {e}", manifest_path.display()))?;
        sync_file(&manifest_path)?;
        if let Ok(d) = std::fs::File::open(&staging) {
            let _ = d.sync_all();
        }
        if dest_dir.symlink_metadata().is_ok() {
            return Err(format!(
                "cannot publish snapshot {}: destination {} already exists",
                staging.display(),
                dest_dir.display()
            ));
        }
        std::fs::rename(&staging, &dest_dir).map_err(|e| {
            format!(
                "cannot publish snapshot {} -> {}: {e}",
                staging.display(),
                dest_dir.display()
            )
        })?;
        Ok(SnapshotInfo {
            id: id.clone(),
            dir: dest_dir.clone(),
            archive: dest_dir.join(SNAPSHOT_ARCHIVE_NAME),
            reason: reason.to_owned(),
            created_at,
            archive_bytes: gz_bytes.len() as u64,
            skill_files,
        })
    })();
    if let Err(e) = &result {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(e.clone());
    }
    Ok(Some(result?))
}

/// Retention sweep entry point: detect an active
/// snapshot/restore through the shared backup lock and skip
/// the sweep ENTIRELY while it is held — in particular never
/// remove `.rollback-staging-*` dirs, which may hold the only
/// staged copies of live files a restore has moved aside.
/// When the lock is free, sweep under a freshly held guard.
fn prune_snapshots(skills_root: &Path, keep: usize, protect: &[String]) {
    match try_acquire_backup_lock(skills_root) {
        Ok(Some(_guard)) => prune_snapshots_locked(skills_root, keep, protect),
        Ok(None) => {}
        Err(_) => {}
    }
}

fn prune_snapshots_locked(skills_root: &Path, keep: usize, protect: &[String]) {
    let protect: HashSet<&str> = protect.iter().map(String::as_str).collect();
    let snapshots = list_snapshots(skills_root); // newest first
    let mut kept = 0usize;
    for snap in snapshots {
        if protect.contains(snap.id.as_str()) {
            continue;
        }
        kept += 1;
        if kept > keep {
            let _ = std::fs::remove_dir_all(&snap.dir);
        }
    }
    // Stale staging dirs from interrupted snapshots are never
    // restorable; `.rollback-unrestored-*` is user recovery state
    // and is kept.
    if let Ok(rd) = std::fs::read_dir(backups_root(skills_root)) {
        for ent in rd.flatten() {
            let name = ent.file_name().to_string_lossy().into_owned();
            if name.starts_with(".tmp-") || name.starts_with(".rollback-staging-") {
                let _ = std::fs::remove_dir_all(ent.path());
            }
        }
    }
}

/// All restorable snapshots (dir + `skills.tar.gz` present, or a
/// legacy plain `skills.tar`), newest first by id.
pub fn list_snapshots(skills_root: &Path) -> Vec<SnapshotInfo> {
    let backups = backups_root(skills_root);
    let Ok(rd) = std::fs::read_dir(&backups) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for ent in rd.flatten() {
        let dir = ent.path();
        if !dir.is_dir() {
            continue;
        }
        let gz = dir.join(SNAPSHOT_ARCHIVE_NAME);
        let legacy = dir.join(LEGACY_SNAPSHOT_ARCHIVE_NAME);
        let archive = if gz.is_file() {
            gz
        } else if legacy.is_file() {
            legacy
        } else {
            continue;
        };
        let id = ent.file_name().to_string_lossy().into_owned();
        let manifest: serde_json::Value = std::fs::read_to_string(dir.join("manifest.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_else(|| serde_json::json!({}));
        out.push(SnapshotInfo {
            archive_bytes: manifest
                .get("archive_bytes")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or_else(|| std::fs::metadata(&archive).map(|m| m.len()).unwrap_or(0)),
            dir,
            archive,
            id,
            reason: manifest
                .get("reason")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_owned(),
            created_at: manifest
                .get("created_at")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_owned(),
            skill_files: manifest
                .get("skill_files")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0) as usize,
        });
    }
    out.sort_by(|a, b| b.id.cmp(&a.id));
    out
}

/// Outcome of a successful rollback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RollbackOutcome {
    pub restored_from: String,
    pub safety_snapshot: String,
}

fn validate_snapshot_id(id: &str) -> Result<(), String> {
    if id.is_empty()
        || id.contains('/')
        || id.contains('\\')
        || id.contains("..")
        || id.starts_with('.')
    {
        return Err(format!("invalid snapshot id {id:?}"));
    }
    Ok(())
}

/// Move excluded subtrees (transient dirs, `.git`, …) from the
/// staged pre-rollback tree back into the restored tree, only
/// where the restored tree has no such path.
fn carry_excluded_back(staging_top: &Path, dest_top: &Path, root: &Path) {
    fn walk(staging: &Path, dest: &Path, root: &Path, rel: &Path) {
        let Ok(rd) = std::fs::read_dir(staging) else {
            return;
        };
        let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
        entries.sort();
        for path in entries {
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let child_rel = rel.join(&name);
            let excluded = EXCLUDED_TOP_LEVEL.contains(&name.as_str())
                || TRANSIENT_DIRS.contains(&name.as_str());
            let target = dest.join(&name);
            if excluded && !target.exists() {
                let _ = crate::curator::move_dir_pub(&path, &target);
                continue;
            }
            if path.is_dir() && !path.is_symlink() && target.is_dir() {
                walk(&path, &target, root, &child_rel);
            }
        }
        let _ = root;
    }
    walk(staging_top, dest_top, root, Path::new(""));
}

/// Roll the skills tree back to snapshot `id` (newest when `None`).
///
/// Order: resolve + validate the target archive (parse, checksum,
/// member types and names — a bad archive changes nothing); take a
/// safety snapshot (`pre-rollback to <id>`, target protected from
/// pruning; failure aborts with nothing changed); stage current
/// non-excluded top-level entries under `.rollback-staging-<id>`;
/// extract; carry excluded subtrees back where absent. On
/// extraction failure the staged tree is moved back (or kept as
/// `.rollback-unrestored-<id>` with the error naming it).
pub fn rollback_snapshot(
    skills_root: &Path,
    id: Option<&str>,
    now_epoch: i64,
) -> Result<RollbackOutcome, String> {
    if !skills_root.is_dir() {
        return Err("no curator snapshots to roll back to".to_string());
    }
    // Hold the shared backup lock for the whole restore
    // (validate, safety snapshot, staging, extract) so a
    // concurrent snapshot/retention sweep can neither archive
    // a half-staged tree nor delete the staging copies below.
    ensure_backups_root_contained(skills_root)?;
    let lock = acquire_backup_lock(skills_root)?;
    let outcome = {
        // Rollback takes the backup lock before the ledger lock.
        let _usage_lock = ProfileFileLock::acquire(&skills_root.join(USAGE_FILE_NAME))
            .map_err(|error| error.to_string())?;
        rollback_snapshot_locked(skills_root, id, now_epoch, &lock)
    };
    match outcome {
        Ok(out) => {
            // Retention runs only after the lock drops, through
            // the detecting sweep, protecting target + safety.
            drop(lock);
            prune_snapshots(
                skills_root,
                DEFAULT_BACKUP_KEEP,
                &[out.restored_from.clone(), out.safety_snapshot.clone()],
            );
            Ok(out)
        }
        Err(e) => Err(e),
    }
}

fn usage_name_eq(name: &std::ffi::OsStr, expected: &str) -> bool {
    if cfg!(windows) {
        name.to_string_lossy()
            .trim_end_matches(['.', ' '])
            .eq_ignore_ascii_case(expected)
    } else {
        name == expected
    }
}

fn rollback_snapshot_locked(
    skills_root: &Path,
    id: Option<&str>,
    now_epoch: i64,
    _lock: &BackupLockGuard,
) -> Result<RollbackOutcome, String> {
    let snapshots = list_snapshots(skills_root);
    let target = match id {
        Some(want) => {
            validate_snapshot_id(want)?;
            snapshots
                .iter()
                .find(|s| s.id == want)
                .ok_or_else(|| format!("no curator snapshot {want:?}"))?
                .clone()
        }
        None => snapshots
            .first()
            .cloned()
            .ok_or_else(|| "no curator snapshots to roll back to".to_string())?,
    };
    let stored = std::fs::read(&target.archive)
        .map_err(|e| format!("cannot read {}: {e}", target.archive.display()))?;
    let bytes = tar::maybe_gunzip(&stored)?;
    // Validate everything before any snapshot/write churn.
    let mut members = tar::parse_archive(&bytes)?;
    for member in &members {
        tar::validate_member_name(&member.name)?;
    }
    let mut usage = None;
    let mut invalid_usage = false;
    members.retain_mut(|member| {
        let rel = Path::new(&member.name);
        let mut components = rel.components().filter_map(|part| match part {
            std::path::Component::Normal(name) => Some(name),
            _ => None,
        });
        let Some(top) = components.next() else {
            return true;
        };
        if usage_name_eq(top, USAGE_LOCK_NAME) {
            return false;
        }
        if usage_name_eq(top, USAGE_FILE_NAME) {
            if member.is_dir || components.next().is_some() || usage.is_some() {
                invalid_usage = true;
            } else {
                usage = Some(std::mem::take(&mut member.data));
            }
            return false;
        }
        true
    });
    if invalid_usage {
        return Err(
            "snapshot has more than one usage ledger or stores it as a directory".to_owned(),
        );
    }
    let safety = snapshot_skills_locked(
        skills_root,
        &format!("pre-rollback to {}", target.id),
        now_epoch,
    )?
    .ok_or_else(|| {
        format!(
            "safety snapshot failed (skills root {} missing); rollback aborted, nothing was changed",
            skills_root.display()
        )
    })?;

    let backups = backups_root(skills_root);
    // Exclusive staging: never reuse or delete a pre-existing
    // `.rollback-staging-<id>` entry (under the lock it can
    // only be a crashed restore's leftovers, which retention
    // — not this restore — owns).
    let staging =
        create_staging_dir_exclusive(&backups, &format!(".rollback-staging-{}", target.id))?;

    // Stage current top-level entries (except excluded state).
    let mut staged_tops: Vec<String> = Vec::new();
    let entries: Vec<PathBuf> = std::fs::read_dir(skills_root)
        .map_err(|e| format!("cannot read {}: {e}", skills_root.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    for path in entries {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if EXCLUDED_TOP_LEVEL.contains(&name.as_str())
            || usage_name_eq(path.file_name().unwrap_or_default(), USAGE_FILE_NAME)
            || usage_name_eq(path.file_name().unwrap_or_default(), USAGE_LOCK_NAME)
        {
            continue;
        }
        crate::curator::move_dir_pub(&path, &staging.join(&name)).map_err(|e| {
            format!("rollback staging failed for {name}: {e}; live tree may be partial — staged copy at {}", staging.display())
        })?;
        staged_tops.push(name);
    }

    let publish = tar::extract_members(&members, skills_root).and_then(|_| {
        let path = skills_root.join(USAGE_FILE_NAME);
        if let Some(data) = usage {
            crate::atomic_write(&path, &data).map_err(|error| error.to_string())
        } else {
            match std::fs::remove_file(&path) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Err(error) => Err(format!(
                    "cannot restore absence of {}: {error}",
                    path.display()
                )),
            }
        }
    });
    match publish {
        Ok(()) => {
            for name in &staged_tops {
                carry_excluded_back(&staging.join(name), &skills_root.join(name), skills_root);
            }
            let _ = std::fs::remove_dir_all(&staging);
            Ok(RollbackOutcome {
                restored_from: target.id.clone(),
                safety_snapshot: safety.id,
            })
        }
        Err(e) => {
            // Remove whatever was extracted (member top-levels),
            // then move the staged originals back.
            for m in &members {
                let top = m.name.trim_end_matches('/').split('/').next().unwrap_or("");
                if !top.is_empty() && !EXCLUDED_TOP_LEVEL.contains(&top) {
                    let p = skills_root.join(top);
                    if p.is_dir() {
                        let _ = std::fs::remove_dir_all(&p);
                    } else {
                        let _ = std::fs::remove_file(&p);
                    }
                }
            }
            let mut unrestored = false;
            for name in &staged_tops {
                let from = staging.join(name);
                if from.exists()
                    && crate::curator::move_dir_pub(&from, &skills_root.join(name)).is_err()
                {
                    unrestored = true;
                }
            }
            if unrestored {
                let mut keep = backups.join(format!(".rollback-unrestored-{}", target.id));
                let mut attempt = 0u32;
                while keep.symlink_metadata().is_ok() {
                    attempt += 1;
                    keep = backups.join(format!(".rollback-unrestored-{}-{attempt}", target.id));
                }
                match std::fs::rename(&staging, &keep) {
                    Ok(()) => Err(format!(
                        "rollback extraction failed ({e}); some originals could not be moved back and are preserved at {}",
                        keep.display()
                    )),
                    Err(rename_err) => Err(format!(
                        "rollback extraction failed ({e}); some originals could not be moved back and could not be preserved either (rename to {} failed: {rename_err}); the staged originals remain at {}",
                        keep.display(),
                        staging.display()
                    )),
                }
            } else {
                let _ = std::fs::remove_dir_all(&staging);
                Err(format!(
                    "rollback extraction failed ({e}); the pre-rollback tree was restored"
                ))
            }
        }
    }
}

/// Restore one archived skill (`<skills>/.archive/<name>` or the
/// newest `<name>-<14 digits>` collision sibling) to
/// `<skills_root>/<name>`. Refuses when the destination exists.
pub fn restore_single_skill(
    skills_root: &Path,
    name: &str,
    now_epoch: i64,
) -> Result<PathBuf, String> {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name == ".." || name == "." {
        return Err(format!("invalid skill name {name:?}"));
    }
    // Serialize against snapshot/rollback churn on the same
    // shared backup lock.
    ensure_backups_root_contained(skills_root)?;
    let _lock = acquire_backup_lock(skills_root)?;
    let archive_root = skills_root.join(".archive");
    let exact = archive_root.join(name);
    let src = if exact.is_dir() {
        exact
    } else {
        let prefix = format!("{name}-");
        let mut best: Option<(String, PathBuf)> = None;
        if let Ok(rd) = std::fs::read_dir(&archive_root) {
            for ent in rd.flatten() {
                let entry_name = ent.file_name().to_string_lossy().into_owned();
                if let Some(stamp) = entry_name.strip_prefix(&prefix)
                    && stamp.len() == 14
                    && stamp.bytes().all(|b| b.is_ascii_digit())
                    && ent.path().is_dir()
                {
                    let replace = best.as_ref().is_none_or(|(s, _)| stamp > s.as_str());
                    if replace {
                        best = Some((stamp.to_owned(), ent.path()));
                    }
                }
            }
        }
        best.map(|(_, p)| p).ok_or_else(|| {
            format!(
                "no archived skill named {name} under {}",
                archive_root.display()
            )
        })?
    };
    let dest = skills_root.join(name);
    if dest.exists() {
        return Err(format!(
            "cannot restore {name}: {} already exists",
            dest.display()
        ));
    }
    crate::curator::move_dir_pub(&src, &dest)?;
    let _ = now_epoch;
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: i64 = 1_800_000_000;

    fn write(p: &Path, body: &str) {
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("parent");
        }
        std::fs::write(p, body).expect("write");
    }

    #[cfg(unix)]
    #[test]
    fn rollback_restores_usage_without_replacing_its_lock_inode() {
        use std::os::unix::fs::MetadataExt as _;

        let dir = tempfile::tempdir().unwrap();
        let skills = dir.path().join("skills");
        let path = skills.join(USAGE_FILE_NAME);
        let lock = crate::profile_file_lock::lock_path(&path);
        let mut ledger = crate::UsageLedger::load(&path).unwrap();
        ledger.bump_use("one").unwrap();
        let inode = lock.metadata().unwrap().ino();
        let snapshot = snapshot_skills(&skills, "test", 2, NOW).unwrap().unwrap();
        let bytes = tar::maybe_gunzip(&std::fs::read(&snapshot.archive).unwrap()).unwrap();
        assert!(
            !tar::parse_archive(&bytes)
                .unwrap()
                .iter()
                .any(|member| member.name == USAGE_LOCK_NAME)
        );
        ledger.bump_use("one").unwrap();
        rollback_snapshot(&skills, Some(&snapshot.id), NOW + 60).unwrap();
        assert_eq!(lock.metadata().unwrap().ino(), inode);
        assert_eq!(
            crate::UsageLedger::load(&path)
                .unwrap()
                .get("one")
                .unwrap()
                .use_count,
            1
        );
    }

    #[test]
    fn snapshot_rollback_round_trip_with_exclusions() {
        let dir = tempfile::tempdir().expect("tempdir");
        let skills = dir.path().join("skills");
        write(&skills.join("alpha/SKILL.md"), "v1");
        write(&skills.join("alpha/.locks/held"), "x");
        write(&skills.join("alpha/node_modules/pkg/i.js"), "x");
        write(&skills.join(".archive/old/SKILL.md"), "archived");

        let snap = snapshot_skills(&skills, "test", 2, NOW)
            .expect("snapshot")
            .expect("some");
        let stored = std::fs::read(&snap.archive).expect("archive bytes");
        assert_eq!(stored[..2], [0x1f, 0x8b], "snapshot must be gzip");
        assert_eq!(snap.archive_bytes, stored.len() as u64);
        let members =
            tar::parse_archive(&tar::maybe_gunzip(&stored).expect("gunzip")).expect("parse");
        let names: Vec<&str> = members.iter().map(|m| m.name.as_str()).collect();
        assert!(names.contains(&"alpha/SKILL.md"), "{names:?}");
        assert!(!names.iter().any(|n| n.contains(".locks")), "{names:?}");
        assert!(
            !names.iter().any(|n| n.contains("node_modules")),
            "{names:?}"
        );
        assert!(
            !names.iter().any(|n| n.starts_with(".archive")),
            "{names:?}"
        );
        assert!(snap.dir.join("manifest.json").exists());

        // Mutate live tree: change alpha, add beta.
        write(&skills.join("alpha/SKILL.md"), "v2");
        write(&skills.join("beta/SKILL.md"), "new");
        let out = rollback_snapshot(&skills, Some(&snap.id), NOW + 60).expect("rollback");
        assert_eq!(out.restored_from, snap.id);
        assert_ne!(out.safety_snapshot, snap.id);
        assert_eq!(
            std::fs::read_to_string(skills.join("alpha/SKILL.md")).expect("alpha"),
            "v1"
        );
        assert!(!skills.join("beta").exists(), "post-snapshot skill removed");
        // Excluded state survives: .archive and nested .locks.
        assert!(skills.join(".archive/old/SKILL.md").exists());
        assert!(
            skills.join("alpha/.locks/held").exists(),
            "excluded carried back"
        );
        // Safety snapshot exists alongside the target.
        assert_eq!(list_snapshots(&skills).len(), 2);
    }

    #[test]
    fn traversal_snapshot_refused_and_missing_root_none() {
        let dir = tempfile::tempdir().expect("tempdir");
        let skills = dir.path().join("skills");
        write(&skills.join("alpha/SKILL.md"), "v1");
        assert!(
            snapshot_skills(&dir.path().join("nope"), "x", 2, NOW)
                .expect("missing root")
                .is_none()
        );
        // Hand-craft a hostile snapshot.
        let evil = tar::build_archive(&[tar::TarEntrySpec {
            name: "../evil.txt".to_owned(),
            mode: 0o644,
            mtime: NOW,
            is_dir: false,
            data: b"x".to_vec(),
        }])
        .expect("evil archive");
        let snap_dir = backups_root(&skills).join("2099-01-01T00-00-00Z");
        std::fs::create_dir_all(&snap_dir).expect("snap dir");
        std::fs::write(snap_dir.join("skills.tar"), &evil).expect("evil tar");
        std::fs::write(
            snap_dir.join("manifest.json"),
            serde_json::json!({"id":"2099-01-01T00-00-00Z","reason":"evil","created_at":"2099-01-01T00:00:00Z","archive":"skills.tar","archive_bytes":evil.len(),"skill_files":0})
                .to_string(),
        )
        .expect("manifest");
        let err = rollback_snapshot(&skills, Some("2099-01-01T00-00-00Z"), NOW + 60)
            .expect_err("must refuse");
        assert!(err.contains("refusing"), "{err}");
        assert_eq!(
            std::fs::read_to_string(skills.join("alpha/SKILL.md")).expect("alpha intact"),
            "v1"
        );
        assert!(!dir.path().join("evil.txt").exists());
    }

    #[test]
    fn retention_and_single_skill_restore() {
        let dir = tempfile::tempdir().expect("tempdir");
        let skills = dir.path().join("skills");
        write(&skills.join("alpha/SKILL.md"), "v1");
        snapshot_skills(&skills, "one", 1, NOW).expect("snap1");
        write(&skills.join("alpha/SKILL.md"), "v2");
        let second = snapshot_skills(&skills, "two", 1, NOW + 60)
            .expect("snap2")
            .expect("some");
        let snaps = list_snapshots(&skills);
        assert_eq!(snaps.len(), 1, "keep=1 retains newest only");
        assert_eq!(snaps[0].id, second.id);

        // Single-skill restore from .archive, dest-exists refusal.
        write(&skills.join(".archive/gamma/SKILL.md"), "restored");
        let dest = restore_single_skill(&skills, "gamma", NOW + 120).expect("restore gamma");
        assert_eq!(
            std::fs::read_to_string(dest.join("SKILL.md")).expect("gamma"),
            "restored"
        );
        write(&skills.join(".archive/gamma/SKILL.md"), "again");
        let err = restore_single_skill(&skills, "gamma", NOW + 180).expect_err("dest exists");
        assert!(err.contains("already exists"), "{err}");
    }

    #[test]
    fn legacy_plain_tar_snapshot_lists_and_rolls_back() {
        let dir = tempfile::tempdir().expect("tempdir");
        let skills = dir.path().join("skills");
        write(&skills.join("alpha/SKILL.md"), "legacy-v1");
        // Hand-build a legacy plain-tar snapshot exactly as pre-gzip
        // builds wrote it.
        let plain = tar::build_archive(&[tar::TarEntrySpec {
            name: "alpha/SKILL.md".to_owned(),
            mode: 0o644,
            mtime: NOW,
            is_dir: false,
            data: b"legacy-v1".to_vec(),
        }])
        .expect("plain tar");
        let snap_dir = backups_root(&skills).join("2099-02-02T00-00-00Z");
        std::fs::create_dir_all(&snap_dir).expect("snap dir");
        std::fs::write(snap_dir.join(LEGACY_SNAPSHOT_ARCHIVE_NAME), &plain).expect("legacy tar");
        std::fs::write(
            snap_dir.join("manifest.json"),
            serde_json::json!({"id":"2099-02-02T00-00-00Z","reason":"legacy","created_at":"2099-02-02T00:00:00Z","archive":"skills.tar","archive_bytes":plain.len(),"skill_files":1})
                .to_string(),
        )
        .expect("manifest");
        let listed = list_snapshots(&skills);
        assert_eq!(listed.len(), 1, "{listed:?}");
        assert_eq!(
            listed[0].archive,
            snap_dir.join(LEGACY_SNAPSHOT_ARCHIVE_NAME)
        );
        write(&skills.join("alpha/SKILL.md"), "changed");
        let out = rollback_snapshot(&skills, Some("2099-02-02T00-00-00Z"), NOW + 60)
            .expect("legacy rollback");
        assert_eq!(out.restored_from, "2099-02-02T00-00-00Z");
        assert_eq!(
            std::fs::read_to_string(skills.join("alpha/SKILL.md")).expect("alpha"),
            "legacy-v1"
        );
    }

    #[test]
    fn corrupt_gzip_snapshot_refused_tree_unchanged() {
        let dir = tempfile::tempdir().expect("tempdir");
        let skills = dir.path().join("skills");
        write(&skills.join("alpha/SKILL.md"), "live-v1");
        let snap = snapshot_skills(&skills, "test", 2, NOW)
            .expect("snapshot")
            .expect("some");
        let stored = std::fs::read(&snap.archive).expect("gz bytes");
        let truncated = &stored[..stored.len() / 2];
        std::fs::write(&snap.archive, truncated).expect("truncate");
        let err = rollback_snapshot(&skills, Some(&snap.id), NOW + 60)
            .expect_err("corrupt gzip must refuse");
        assert!(err.contains("gzip snapshot corrupt"), "{err}");
        assert_eq!(
            std::fs::read_to_string(skills.join("alpha/SKILL.md")).expect("alpha intact"),
            "live-v1"
        );
    }

    #[test]
    fn retention_skips_rollback_staging_while_backup_lock_held() {
        let dir = tempfile::tempdir().expect("tempdir");
        let skills = dir.path().join("skills");
        write(&skills.join("alpha/SKILL.md"), "v1");
        snapshot_skills(&skills, "test", 2, NOW).expect("snapshot");
        // Simulate a live restore's staging dir holding the
        // only staged copies of moved-aside live files.
        let staging = backups_root(&skills).join(".rollback-staging-live");
        write(&staging.join("alpha/SKILL.md"), "staged-only-copy");
        let lock = acquire_backup_lock(&skills).expect("hold backup lock");
        prune_snapshots(&skills, 2, &[]);
        assert_eq!(
            std::fs::read_to_string(staging.join("alpha/SKILL.md")).expect("staging alive"),
            "staged-only-copy",
            "retention must skip .rollback-staging-* while the shared lock is held"
        );
        drop(lock);
        prune_snapshots(&skills, 2, &[]);
        assert!(
            !staging.exists(),
            "stale staging is swept once no restore holds the lock"
        );
    }

    #[test]
    fn snapshot_staging_created_exclusively_never_reuses_tmp_name() {
        let dir = tempfile::tempdir().expect("tempdir");
        let skills = dir.path().join("skills");
        write(&skills.join("alpha/SKILL.md"), "v1");
        // Plant a regular FILE at the pre-fix staging path
        // (`.tmp-{id}-{pid}`): create_dir_all reuse failed on
        // it; exclusive creation must sidestep it entirely.
        let backups = backups_root(&skills);
        std::fs::create_dir_all(&backups).expect("backups");
        let planted = backups.join(format!(".tmp-{}-{}", snapshot_id(NOW), std::process::id()));
        std::fs::write(&planted, "planted").expect("planted file");
        let snap = snapshot_skills(&skills, "test", 2, NOW)
            .expect("snapshot over planted staging name")
            .expect("some");
        assert_eq!(
            std::fs::read_to_string(&planted).expect("planted intact"),
            "planted",
            "pre-existing staging-name entry is never reused or removed"
        );
        let mut entries: Vec<String> = std::fs::read_dir(&snap.dir)
            .expect("snap dir")
            .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
            .collect();
        entries.sort();
        assert_eq!(
            entries,
            vec!["manifest.json".to_owned(), SNAPSHOT_ARCHIVE_NAME.to_owned()],
            "published snapshot contains only archive + manifest"
        );
    }

    #[test]
    fn rollback_staging_created_exclusively_never_reuses_staging_name() {
        let dir = tempfile::tempdir().expect("tempdir");
        let skills = dir.path().join("skills");
        write(&skills.join("alpha/SKILL.md"), "v1");
        let snap = snapshot_skills(&skills, "test", 2, NOW)
            .expect("snapshot")
            .expect("some");
        // Plant a regular FILE at the pre-fix rollback staging
        // path (`.rollback-staging-{id}`): remove_dir_all +
        // create_dir_all reuse failed on it and could delete a
        // live sibling's staging; exclusive creation sidesteps.
        let planted = backups_root(&skills).join(format!(".rollback-staging-{}", snap.id));
        std::fs::write(&planted, "planted").expect("planted file");
        write(&skills.join("alpha/SKILL.md"), "v2");
        let out = rollback_snapshot(&skills, Some(&snap.id), NOW + 60)
            .expect("rollback over planted staging name");
        assert_eq!(out.restored_from, snap.id);
        assert_eq!(
            std::fs::read_to_string(skills.join("alpha/SKILL.md")).expect("alpha"),
            "v1"
        );
        assert_eq!(
            std::fs::read_to_string(&planted).expect("planted intact"),
            "planted",
            "pre-existing staging-name entry is never reused or removed"
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_backups_root_escaping_skills_root_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let skills = dir.path().join("skills");
        write(&skills.join("alpha/SKILL.md"), "v1");
        let outside = tempfile::tempdir().expect("outside tempdir");
        std::os::unix::fs::symlink(outside.path(), backups_root(&skills)).expect("symlink");
        let err = snapshot_skills(&skills, "test", 2, NOW)
            .expect_err("symlinked backup root escaping the profile must refuse");
        assert!(err.contains("outside the skills root"), "{err}");
        assert!(
            std::fs::read_dir(outside.path())
                .expect("outside list")
                .next()
                .is_none(),
            "nothing may be written through the escaping symlink"
        );
    }
}
