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

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::ledger::format_iso;
use crate::tar;

/// Default snapshots retained (`curator.backup.keep` default 2,
/// minimum 1, upstream `agent/curator_backup.py`).
pub const DEFAULT_BACKUP_KEEP: usize = 2;

/// Snapshot archive file name (upstream `_ARCHIVE_NAME`).
pub const SNAPSHOT_ARCHIVE_NAME: &str = "skills.tar.gz";
/// Pre-gzip snapshot archive name; still listed and rolled back.
pub const LEGACY_SNAPSHOT_ARCHIVE_NAME: &str = "skills.tar";

/// Top-level names never archived (upstream
/// `_EXCLUDE_TOP_LEVEL`): recovery state must survive a rollback.
const EXCLUDED_TOP_LEVEL: &[&str] = &[
    ".curator_backups",
    ".hub",
    ".locks",
    ".git",
    ".archive",
    ".curator_ledger.jsonl",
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
    let staging = backups.join(format!(".tmp-{id}-{}", std::process::id()));
    let dest_dir = backups.join(&id);
    let gz_bytes = tar::gzip_bytes(&bytes)?;
    let result = (|| -> Result<SnapshotInfo, String> {
        std::fs::create_dir_all(&staging)
            .map_err(|e| format!("cannot create {}: {e}", staging.display()))?;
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
    let info = result?;
    prune_snapshots(skills_root, keep.max(1), protect);
    Ok(Some(info))
}

fn prune_snapshots(skills_root: &Path, keep: usize, protect: &[String]) {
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
    let members = tar::parse_archive(&bytes)?;
    for m in &members {
        tar::validate_member_name(&m.name)?;
    }
    let safety = snapshot_skills_protected(
        skills_root,
        &format!("pre-rollback to {}", target.id),
        DEFAULT_BACKUP_KEEP,
        now_epoch,
        std::slice::from_ref(&target.id),
    )?
    .ok_or_else(|| {
        format!(
            "safety snapshot failed (skills root {} missing); rollback aborted, nothing was changed",
            skills_root.display()
        )
    })?;

    let backups = backups_root(skills_root);
    let staging = backups.join(format!(".rollback-staging-{}", target.id));
    if staging.exists() {
        let _ = std::fs::remove_dir_all(&staging);
    }
    std::fs::create_dir_all(&staging)
        .map_err(|e| format!("cannot create staging {}: {e}", staging.display()))?;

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
        if EXCLUDED_TOP_LEVEL.contains(&name.as_str()) {
            continue;
        }
        crate::curator::move_dir_pub(&path, &staging.join(&name)).map_err(|e| {
            format!("rollback staging failed for {name}: {e}; live tree may be partial — staged copy at {}", staging.display())
        })?;
        staged_tops.push(name);
    }

    match tar::extract_archive(&bytes, skills_root) {
        Ok(_) => {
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
                let keep = backups.join(format!(".rollback-unrestored-{}", target.id));
                let _ = std::fs::rename(&staging, &keep);
                Err(format!(
                    "rollback extraction failed ({e}); some originals could not be moved back and are preserved at {}",
                    keep.display()
                ))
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
}
