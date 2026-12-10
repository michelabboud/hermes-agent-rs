//! Facts store: append-only JSON-lines fact records under the pm
//! home (`facts.jsonl`). Own-dir facts only; never any shared DB.
//!
//! Semantics (port of the Python facts/durable_write contract):
//! - Append is read-modify-write through [`durable_write_bytes`]:
//!   temp file, fsync, atomic rename, fsync directory, all before
//!   the append is acknowledged (fsync-before-ack).
//! - Mutations are serialized by the pm file lock ([`PmLock`]).
//! - A crash can tear the tail line (partial last line). Read-back
//!   tolerates exactly that: complete records before it are
//!   returned and the torn tail is *reported*, never panicked on.
//!   An invalid interior line is a hard [`PmError::CorruptFacts`].
//! - The next append drops the torn tail (reporting it in the
//!   outcome) so the file self-heals.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::durable::durable_write_bytes;
use crate::error::{PmError, PmResult};
use crate::lock::PmLock;

/// Facts file name inside the pm home.
pub const FACTS_FILENAME: &str = "facts.jsonl";

/// One fact record. Mirrors the additive Python facts row shape
/// (`name`, `version`, `entry`, `stamp`, `extras`, plus free-form
/// `data` for caller-defined fields); older-shaped rows read back
/// with `None`/empty defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactRecord {
    /// Fact key (package name, `"extras"`, `"venv"`, ...).
    pub name: String,
    /// Pinned version, when the fact describes an installed entry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Store entry name, when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry: Option<String>,
    /// Environment stamp (Python `record_state` parity), when the
    /// fact commits an environment selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stamp: Option<String>,
    /// Extras the recorded environment/state carries.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extras: Vec<String>,
    /// Caller-defined extra fields (JSON object expected).
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub data: serde_json::Value,
}

impl FactRecord {
    /// Minimal fact: a name and a JSON payload.
    pub fn new(name: impl Into<String>, data: serde_json::Value) -> Self {
        Self {
            name: name.into(),
            version: None,
            entry: None,
            stamp: None,
            extras: Vec::new(),
            data,
        }
    }

    /// State fact committing an environment: stamp + extras.
    pub fn state(name: impl Into<String>, stamp: impl Into<String>, extras: Vec<String>) -> Self {
        Self {
            name: name.into(),
            version: None,
            entry: None,
            stamp: Some(stamp.into()),
            extras,
            data: serde_json::Value::Null,
        }
    }
}

/// A crash-torn final line: reported, never fatal.
#[derive(Debug, Clone, PartialEq)]
pub struct TornTail {
    /// 1-based line number of the torn line.
    pub line_number: usize,
    /// Byte length of the torn line (without newline).
    pub byte_len: usize,
    /// Lossy preview of the torn bytes (at most 80 chars).
    pub preview: String,
}

/// Result of reading the facts file back.
#[derive(Debug, Clone, PartialEq)]
pub struct FactsRead {
    /// Complete records in file order.
    pub records: Vec<FactRecord>,
    /// Present when the final line was torn/invalid and dropped.
    pub torn_tail: Option<TornTail>,
}

/// Result of an acknowledged append.
#[derive(Debug, Clone, PartialEq)]
pub struct AppendOutcome {
    /// Records in the file after the append (including the new one).
    pub records_after: usize,
    /// Torn tail dropped by this append, when one was present.
    pub torn_tail_dropped: Option<TornTail>,
}

/// Facts store rooted at one pm home directory.
#[derive(Debug, Clone)]
pub struct FactsStore {
    home: PathBuf,
}

impl FactsStore {
    /// Store for `home` (the directory is created on first append;
    /// reads of a missing file return empty).
    pub fn new(home: impl Into<PathBuf>) -> Self {
        Self { home: home.into() }
    }

    /// Facts file path.
    pub fn path(&self) -> PathBuf {
        self.home.join(FACTS_FILENAME)
    }

    /// Read all complete records plus any torn-tail report.
    /// Missing file reads as empty. Never panics on garbage bytes.
    pub fn read(&self) -> PmResult<FactsRead> {
        let path = self.path();
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(FactsRead {
                    records: Vec::new(),
                    torn_tail: None,
                });
            }
            Err(e) => return Err(PmError::io(path, e)),
        };
        parse_facts_bytes(&bytes)
    }

    /// Append one record under the pm lock (acquired here).
    pub fn append(&self, record: FactRecord) -> PmResult<AppendOutcome> {
        let _lock = PmLock::acquire(&self.home)?;
        self.append_locked(record)
    }

    /// Append one record while the caller already holds the pm lock
    /// for this home. Used by multi-step operations (extras install)
    /// that hold the lock across several mutations.
    pub fn append_locked(&self, record: FactRecord) -> PmResult<AppendOutcome> {
        let current = self.read()?;
        let mut records = current.records;
        records.push(record);
        let mut content: Vec<u8> = Vec::new();
        for existing in &records {
            let line = serde_json::to_string(existing).map_err(|e| PmError::InvalidData {
                detail: format!("fact serialize: {e}"),
            })?;
            content.extend_from_slice(line.as_bytes());
            content.push(b'\n');
        }
        durable_write_bytes(&self.path(), &content)?;
        Ok(AppendOutcome {
            records_after: records.len(),
            torn_tail_dropped: current.torn_tail,
        })
    }
}

/// Parse JSONL bytes. The last non-empty line failing to parse is a
/// torn tail (crash mid-write shape); any earlier failure is an error.
pub fn parse_facts_bytes(bytes: &[u8]) -> PmResult<FactsRead> {
    let text = String::from_utf8_lossy(bytes);
    let lines: Vec<&str> = text.lines().collect();
    // Index of the last non-empty line, for torn-tail detection.
    let last_nonempty = lines.iter().rposition(|l| !l.trim().is_empty());
    let mut records = Vec::new();
    let mut torn_tail = None;
    for (idx, line) in lines.iter().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<FactRecord>(line) {
            Ok(record) => records.push(record),
            Err(e) => {
                if Some(idx) == last_nonempty {
                    torn_tail = Some(TornTail {
                        line_number: idx + 1,
                        byte_len: line.len(),
                        preview: line.chars().take(80).collect(),
                    });
                } else {
                    return Err(PmError::CorruptFacts {
                        line: idx + 1,
                        detail: format!("{e}"),
                    });
                }
            }
        }
    }
    Ok(FactsRead { records, torn_tail })
}

/// Path helper: facts file for a pm home.
pub fn facts_path(home: &Path) -> PathBuf {
    home.join(FACTS_FILENAME)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fact(name: &str, version: &str) -> FactRecord {
        FactRecord {
            name: name.to_owned(),
            version: Some(version.to_owned()),
            entry: Some(format!("entry-{name}")),
            stamp: None,
            extras: Vec::new(),
            data: serde_json::json!({"k": 1}),
        }
    }

    #[test]
    fn missing_file_reads_empty() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = FactsStore::new(dir.path());
        let read = store.read().expect("read missing");
        assert!(read.records.is_empty());
        assert!(read.torn_tail.is_none());
    }

    #[test]
    fn append_roundtrip_preserves_order_and_fields() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = FactsStore::new(dir.path());
        let first = store
            .append(fact("anthropic", "0.125.0"))
            .expect("append 1");
        assert_eq!(first.records_after, 1);
        assert!(first.torn_tail_dropped.is_none());
        store.append(fact("boto3", "1.43.115")).expect("append 2");
        store
            .append(FactRecord::state("venv", "stamp-abc", vec!["web".into()]))
            .expect("append 3");
        let read = store.read().expect("read back");
        assert_eq!(read.records.len(), 3);
        assert_eq!(read.records[0].name, "anthropic");
        assert_eq!(read.records[0].version.as_deref(), Some("0.125.0"));
        assert_eq!(read.records[1].entry.as_deref(), Some("entry-boto3"));
        assert_eq!(read.records[2].stamp.as_deref(), Some("stamp-abc"));
        assert_eq!(read.records[2].extras, vec!["web".to_string()]);
        assert!(read.torn_tail.is_none());
        // No temp files survive an acknowledged append.
        let names: Vec<String> = std::fs::read_dir(dir.path())
            .expect("readdir")
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            !names.iter().any(|n| n.starts_with(".publish-")),
            "{names:?}"
        );
    }

    #[test]
    fn torn_tail_is_reported_and_good_records_survive() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = FactsStore::new(dir.path());
        store.append(fact("one", "1")).expect("append 1");
        store.append(fact("two", "2")).expect("append 2");
        // Simulate a crash mid-write: partial last line, no newline.
        let path = store.path();
        let mut bytes = std::fs::read(&path).expect("read raw");
        bytes.extend_from_slice(b"{\"name\":\"tor");
        std::fs::write(&path, &bytes).expect("seed torn tail");

        let read = store.read().expect("torn tail must not error");
        assert_eq!(read.records.len(), 2);
        let torn = read.torn_tail.expect("torn reported");
        assert_eq!(torn.line_number, 3);
        assert_eq!(torn.byte_len, "{\"name\":\"tor".len());

        // Next append drops the torn tail and reports it.
        let outcome = store.append(fact("three", "3")).expect("append heals");
        assert_eq!(outcome.records_after, 3);
        assert!(outcome.torn_tail_dropped.is_some());
        let healed = store.read().expect("read healed");
        assert_eq!(healed.records.len(), 3);
        assert!(healed.torn_tail.is_none());
        assert_eq!(healed.records[2].name, "three");
    }

    #[test]
    fn garbage_interior_line_is_hard_error_never_panic() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = FactsStore::new(dir.path());
        store.append(fact("one", "1")).expect("append 1");
        let path = store.path();
        let mut text = std::fs::read_to_string(&path).expect("read");
        text.push_str("not json at all\n");
        let line = serde_json::to_string(&fact("two", "2")).expect("ser");
        text.push_str(&line);
        text.push('\n');
        std::fs::write(&path, text).expect("seed corrupt");
        let err = store.read().expect_err("interior corruption errors");
        match err {
            PmError::CorruptFacts { line, .. } => assert_eq!(line, 2),
            other => panic!("expected CorruptFacts, got {other:?}"),
        }
        // Binary garbage also never panics.
        std::fs::write(&path, [0xffu8, 0xfe, 0x00, 0x7b]).expect("seed binary");
        let read = store.read().expect("binary tail tolerated");
        assert!(read.records.is_empty());
        assert!(read.torn_tail.is_some());
    }

    #[test]
    fn append_refuses_while_lock_is_held_elsewhere() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = FactsStore::new(dir.path());
        let _lock = PmLock::acquire(dir.path()).expect("hold lock");
        let err = store
            .append(fact("x", "1"))
            .expect_err("append under foreign lock");
        assert!(matches!(err, PmError::Locked { .. }), "got {err:?}");
        // append_locked is the caller's responsibility while holding.
        let outcome = store
            .append_locked(fact("x", "1"))
            .expect("locked append by holder");
        assert_eq!(outcome.records_after, 1);
    }
}
