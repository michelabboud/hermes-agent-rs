//! Append-only audit JSONL at a caller-injected path.
//!
//! Mirrors Python `hermes_cli/dashboard_auth/audit.py`: one JSON object
//! per line (`ts`, `kind`, `detail`), detail redacted before it reaches
//! disk and bounded to 256 chars with a `...[truncated]` marker,
//! size-based rotation to `.1`/`.2`/`.3` names at 5 MiB (best-effort,
//! like Python's check-and-rename under a lock). Unlike Python, writes
//! return errors to the caller instead of swallowing them; callers that
//! must never fail because of audit can ignore the `Result`.
//!
//! This module owns no database and resolves no home directory: the
//! caller injects the path (tests use a `tempfile::TempDir`).

use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::scan::{RegexSecretScanner, SecretScanner};

/// Python `_MAX_FIELD_LENGTH`.
pub const MAX_DETAIL_CHARS: usize = 256;
const TRUNCATION_MARKER: &str = "...[truncated]";

#[derive(Debug, thiserror::Error)]
pub enum AuditError {
    #[error("audit io error: {0}")]
    Io(#[from] io::Error),
    #[error("invalid audit entry: {0}")]
    InvalidData(String),
    #[error("invalid audit kind: {0}")]
    InvalidKind(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditEntry {
    pub ts: String,
    pub kind: String,
    pub detail: String,
}

fn bound_detail(detail: &str) -> String {
    if detail.chars().count() <= MAX_DETAIL_CHARS {
        return detail.to_string();
    }
    let keep = MAX_DETAIL_CHARS - TRUNCATION_MARKER.len();
    let head: String = detail.chars().take(keep).collect();
    format!("{head}{TRUNCATION_MARKER}")
}

fn rotated_path(path: &Path, index: u32) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".{index}"));
    path.with_file_name(name)
}

/// Append-only JSONL audit writer for one injected file path.
#[derive(Debug)]
pub struct AuditWriter {
    path: PathBuf,
    fsync_on_append: bool,
    max_bytes: u64,
    backup_count: u32,
    lock: Mutex<()>,
}

impl AuditWriter {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        AuditWriter {
            path: path.into(),
            fsync_on_append: false,
            max_bytes: 5 * 1024 * 1024,
            backup_count: 3,
            lock: Mutex::new(()),
        }
    }

    pub fn with_fsync(mut self, fsync_on_append: bool) -> Self {
        self.fsync_on_append = fsync_on_append;
        self
    }

    pub fn with_rotation(mut self, max_bytes: u64, backup_count: u32) -> Self {
        self.max_bytes = max_bytes;
        self.backup_count = backup_count;
        self
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn rotate_if_needed(&self, pending_bytes: u64) {
        if self.max_bytes == 0 || self.backup_count == 0 {
            return;
        }
        let Ok(meta) = std::fs::metadata(&self.path) else {
            return;
        };
        if meta.len() + pending_bytes < self.max_bytes {
            return;
        }
        // Best-effort, mirroring Python: a log that cannot be rotated is
        // still a working (if overlong) log.
        for i in (1..self.backup_count).rev() {
            let src = rotated_path(&self.path, i);
            if src.exists() {
                let _ = std::fs::rename(&src, rotated_path(&self.path, i + 1));
            }
        }
        let _ = std::fs::rename(&self.path, rotated_path(&self.path, 1));
    }

    /// Redact + bound `detail`, then append one JSONL entry.
    pub fn record(&self, kind: &str, detail: &str) -> Result<(), AuditError> {
        if kind.trim().is_empty() {
            return Err(AuditError::InvalidKind(
                "kind must be non-empty".to_string(),
            ));
        }
        let redacted = RegexSecretScanner::new().redact_text(detail);
        let entry = AuditEntry {
            ts: jiff::Timestamp::now().to_string(),
            kind: kind.to_string(),
            detail: bound_detail(&redacted),
        };
        let mut line =
            serde_json::to_string(&entry).map_err(|e| AuditError::InvalidData(e.to_string()))?;
        line.push('\n');
        let _guard = self.lock.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        self.rotate_if_needed(line.len() as u64);
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        file.write_all(line.as_bytes())?;
        if self.fsync_on_append {
            file.sync_all()?;
        }
        Ok(())
    }
}

/// Read back all entries from an audit JSONL file written by
/// [`AuditWriter`]. Blank lines are skipped; malformed lines error with
/// their 1-based line number.
pub fn read_entries(path: &Path) -> Result<Vec<AuditEntry>, AuditError> {
    let content = std::fs::read_to_string(path)?;
    let mut entries = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let entry: AuditEntry = serde_json::from_str(line)
            .map_err(|e| AuditError::InvalidData(format!("line {}: {e}", idx + 1)))?;
        entries.push(entry);
    }
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bound_truncates_to_256() {
        let long = "a".repeat(300);
        let bounded = bound_detail(&long);
        assert_eq!(bounded.chars().count(), 256);
        assert!(bounded.ends_with("...[truncated]"));
    }
}
