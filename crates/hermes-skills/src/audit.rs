//! Append-only curator mutation audit ledger
//! (`<profile>/logs/curator/audit.jsonl`, one JSON object per line:
//! `ts`, `actor`, `action`, `skill`, `detail`, `evidence`).
//!
//! Every curator mutation path (automatic transitions, manual
//! archive/restore/prune/purge, consolidation apply, snapshot
//! rollback) appends here. The ledger is telemetry, not a gate:
//! callers surface append failures in their run outcome instead of
//! pretending the entry landed. Malformed lines are skipped on
//! read (append-only files get torn tails on crash; refusing the
//! whole ledger would lose the history).
//!
//! Deviation from upstream `tools/skill_ledger.py`: upstream keeps
//! `<skills>/.curator_ledger.jsonl` with content blobs for
//! entry-level rollback, gated on a sha2 direct dependency. This
//! build has no new-dependency budget for that; snapshot rollback
//! (see `backup`) carries recovery instead. Entry shape stays a
//! compatible subset (`ts`/`actor`/`action`/`skill`/`evidence`).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::ledger::format_iso;

/// One audit line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditEntry {
    pub ts: String,
    pub actor: String,
    pub action: String,
    pub skill: String,
    pub detail: String,
    #[serde(default)]
    pub evidence: serde_json::Value,
}

/// `<profile_home>/logs/curator/audit.jsonl`.
pub fn audit_path(profile_home: &Path) -> PathBuf {
    profile_home
        .join("logs")
        .join("curator")
        .join("audit.jsonl")
}

/// Append one entry (creating `logs/curator/`). Returns the entry
/// written. Errors are the caller's to surface — never swallowed
/// here.
pub fn append_audit(
    profile_home: &Path,
    actor: &str,
    action: &str,
    skill: &str,
    detail: &str,
    evidence: serde_json::Value,
    now_epoch: i64,
) -> Result<AuditEntry, String> {
    let entry = AuditEntry {
        ts: format_iso(now_epoch),
        actor: actor.to_owned(),
        action: action.to_owned(),
        skill: skill.to_owned(),
        detail: detail.to_owned(),
        evidence,
    };
    let path = audit_path(profile_home);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let line = serde_json::to_string(&entry).map_err(|e| e.to_string())?;
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("cannot open audit ledger {}: {e}", path.display()))?;
    file.write_all(line.as_bytes())
        .and_then(|()| file.write_all(b"\n"))
        .map_err(|e| format!("cannot append to audit ledger {}: {e}", path.display()))?;
    Ok(entry)
}

/// Read all parseable entries, oldest first. Missing file → empty.
pub fn list_audit(profile_home: &Path) -> Vec<AuditEntry> {
    let path = audit_path(profile_home);
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Vec::new();
    };
    text.lines()
        .filter_map(|line| serde_json::from_str::<AuditEntry>(line).ok())
        .collect()
}

/// Sorted `(relative path, md5 hex)` for every regular file under
/// `dir` (evidence hashes; `manifest::file_md5_hex` is this crate's
/// existing hash, reused rather than adding sha2). Missing dir →
/// empty. Unreadable files are skipped.
pub fn capture_hashes(dir: &Path) -> Vec<(String, String)> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(String, String)>) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        let mut paths: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
        paths.sort();
        for p in paths {
            if p.is_dir() && !p.is_symlink() {
                walk(root, &p, out);
            } else if p.is_file()
                && let Ok(hash) = crate::manifest::file_md5_hex(&p)
            {
                let rel = p
                    .strip_prefix(root)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .replace('\\', "/");
                out.push((rel, hash));
            }
        }
    }
    let mut out = Vec::new();
    if dir.is_dir() {
        walk(dir, dir, &mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn append_list_and_hashes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        append_audit(
            home,
            "curator",
            "archive",
            "s1",
            "moved",
            serde_json::json!({}),
            100,
        )
        .expect("append1");
        append_audit(
            home,
            "user",
            "restore",
            "s2",
            "back",
            serde_json::json!({"from": "snap"}),
            200,
        )
        .expect("append2");
        let entries = list_audit(home);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].action, "archive");
        assert_eq!(entries[0].ts, format_iso(100));
        assert_eq!(entries[1].evidence["from"], "snap");

        std::fs::create_dir_all(home.join("s1/sub")).expect("dirs");
        std::fs::write(home.join("s1/sub/f.txt"), b"x").expect("file");
        let hashes = capture_hashes(&home.join("s1"));
        assert_eq!(hashes.len(), 1);
        assert_eq!(hashes[0].0, "sub/f.txt");
        assert!(!hashes[0].1.is_empty());
    }
}
