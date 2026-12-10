//! Update receipts: the durable JSON record of one update run.
//!
//! Schema (port of Python `update_receipt.py` / `update_contract.py`
//! field contract, reduced to the Wave-5 core):
//!
//! ```json
//! {
//!   "from_version": "1.2.3",
//!   "to_version": "1.3.0",
//!   "started_at": "2026-12-10T01:00:00Z",
//!   "finished_at": "2026-12-10T01:05:00Z",
//!   "phase_results": [
//!     {"name": "fetch", "status": "succeeded", "detail": null}
//!   ],
//!   "rollback": {"available": true, "target_ref": "v1.2.3", "detail": null}
//! }
//! ```
//!
//! Storage in the caller-provided update directory:
//! - `receipts.jsonl` — append-only history, one receipt per line,
//!   fsynced per append. Readers are torn-tail tolerant: a partial
//!   last line (crash mid-append) is *reported*, never panics and
//!   never hides the intact receipts before it.
//! - `latest.json` — the most recent receipt, written atomically
//!   (temp + rename + fsync). A torn `latest.json` is a typed
//!   [`UpdateError::TornReceipt`].

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::durable::{durable_append_bytes, durable_write_bytes};
use crate::error::{UpdateError, UpdateResult};

/// Append-only receipt history file name inside the update dir.
pub const RECEIPTS_FILENAME: &str = "receipts.jsonl";
/// Latest-receipt pointer file name inside the update dir.
pub const LATEST_FILENAME: &str = "latest.json";

/// Outcome of one pipeline phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseStatus {
    Pending,
    Running,
    Succeeded,
    Failed,
    Skipped,
}

impl PhaseStatus {
    /// Stable wire spelling.
    pub fn as_str(&self) -> &'static str {
        match self {
            PhaseStatus::Pending => "pending",
            PhaseStatus::Running => "running",
            PhaseStatus::Succeeded => "succeeded",
            PhaseStatus::Failed => "failed",
            PhaseStatus::Skipped => "skipped",
        }
    }

    /// True for terminal states (run is over for this phase).
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            PhaseStatus::Succeeded | PhaseStatus::Failed | PhaseStatus::Skipped
        )
    }
}

/// Recorded result of one phase of an update run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhaseResult {
    pub name: String,
    pub status: PhaseStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

impl PhaseResult {
    pub fn new(name: impl Into<String>, status: PhaseStatus) -> Self {
        Self {
            name: name.into(),
            status,
            detail: None,
        }
    }

    pub fn with_detail(
        name: impl Into<String>,
        status: PhaseStatus,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            status,
            detail: Some(detail.into()),
        }
    }
}

/// Rollback availability recorded at finalize time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RollbackInfo {
    pub available: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// One update run's receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Receipt {
    pub from_version: String,
    pub to_version: String,
    pub started_at: String,
    /// `None` while the run is still in flight.
    #[serde(default)]
    pub finished_at: Option<String>,
    #[serde(default)]
    pub phase_results: Vec<PhaseResult>,
    #[serde(default)]
    pub rollback: Option<RollbackInfo>,
    /// Dashboard action id (`HERMES_ACTION_ID`) when the run was
    /// spawned by the dashboard; `None` for terminal runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_id: Option<String>,
}

impl Receipt {
    /// A freshly begun (unfinished) receipt.
    pub fn begun(
        from_version: impl Into<String>,
        to_version: impl Into<String>,
        started_at: impl Into<String>,
    ) -> Self {
        Self {
            from_version: from_version.into(),
            to_version: to_version.into(),
            started_at: started_at.into(),
            finished_at: None,
            phase_results: Vec::new(),
            rollback: None,
            action_id: None,
        }
    }

    /// True once `finished_at` is set.
    pub fn is_finished(&self) -> bool {
        self.finished_at.is_some()
    }

    /// True when every recorded phase is terminal (or none recorded
    /// but the run finished).
    pub fn is_terminal(&self) -> bool {
        self.is_finished() && self.phase_results.iter().all(|p| p.status.is_terminal())
    }
}

/// Result of a torn-tolerant `receipts.jsonl` read.
#[derive(Debug, Clone, PartialEq)]
pub struct ReceiptRead {
    pub receipts: Vec<Receipt>,
    /// Partial last line (crash mid-append), when present.
    pub torn_tail: Option<String>,
    /// 1-based line numbers of other malformed lines.
    pub malformed_lines: Vec<usize>,
}

/// Receipt store rooted at one caller-provided update directory.
#[derive(Debug, Clone)]
pub struct ReceiptStore {
    dir: PathBuf,
}

impl ReceiptStore {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn history_path(&self) -> PathBuf {
        self.dir.join(RECEIPTS_FILENAME)
    }

    pub fn latest_path(&self) -> PathBuf {
        self.dir.join(LATEST_FILENAME)
    }

    /// Append one receipt line durably (fsync-before-ack).
    pub fn append(&self, receipt: &Receipt) -> UpdateResult<()> {
        let line = serde_json::to_string(receipt).map_err(|e| UpdateError::MalformedData {
            path: self.history_path(),
            detail: format!("receipt serialize: {e}"),
        })?;
        durable_append_bytes(&self.history_path(), format!("{line}\n").as_bytes())
    }

    /// Atomically replace `latest.json` with this receipt.
    pub fn write_latest(&self, receipt: &Receipt) -> UpdateResult<()> {
        let json =
            serde_json::to_string_pretty(receipt).map_err(|e| UpdateError::MalformedData {
                path: self.latest_path(),
                detail: format!("receipt serialize: {e}"),
            })?;
        durable_write_bytes(&self.latest_path(), format!("{json}\n").as_bytes())
    }

    /// Append to history and update `latest.json` in one call.
    pub fn record(&self, receipt: &Receipt) -> UpdateResult<()> {
        self.append(receipt)?;
        self.write_latest(receipt)
    }

    /// Torn-tolerant history read: intact receipts plus a report of
    /// any malformed lines. Missing file reads as empty.
    pub fn read_history(&self) -> UpdateResult<ReceiptRead> {
        read_receipts_jsonl(&self.history_path())
    }

    /// Read `latest.json`: `Ok(None)` when absent/empty, typed
    /// [`UpdateError::TornReceipt`] when present but unparseable.
    pub fn read_latest(&self) -> UpdateResult<Option<Receipt>> {
        read_receipt_file(&self.latest_path())
    }

    /// The newest finished receipt in history, if any.
    pub fn latest_finished(&self) -> UpdateResult<Option<Receipt>> {
        Ok(self
            .read_history()?
            .receipts
            .into_iter()
            .rev()
            .find(|r| r.is_finished()))
    }

    /// Compact history to the newest `keep` receipts (atomic
    /// rewrite; malformed lines are dropped and counted in the
    /// return value). Returns `(kept, dropped_malformed)`.
    pub fn prune_history(&self, keep: usize) -> UpdateResult<(usize, usize)> {
        let read = self.read_history()?;
        let dropped = read.malformed_lines.len() + usize::from(read.torn_tail.is_some());
        let total = read.receipts.len();
        let skip = total.saturating_sub(keep);
        let kept: Vec<&Receipt> = read.receipts.iter().skip(skip).collect();
        let mut out = String::new();
        for receipt in &kept {
            let line = serde_json::to_string(receipt).map_err(|e| UpdateError::MalformedData {
                path: self.history_path(),
                detail: format!("receipt serialize: {e}"),
            })?;
            out.push_str(&line);
            out.push('\n');
        }
        durable_write_bytes(&self.history_path(), out.as_bytes())?;
        Ok((kept.len(), dropped))
    }
}

/// Torn-tolerant JSONL receipt reader over one file.
pub fn read_receipts_jsonl(path: &Path) -> UpdateResult<ReceiptRead> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(ReceiptRead {
                receipts: Vec::new(),
                torn_tail: None,
                malformed_lines: Vec::new(),
            });
        }
        Err(e) => return Err(UpdateError::io(path.to_path_buf(), e)),
    };
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    let last_data_idx = lines.iter().rposition(|l| !l.trim().is_empty());
    let mut receipts = Vec::new();
    let mut torn_tail = None;
    let mut malformed_lines = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<Receipt>(line) {
            Ok(receipt) => receipts.push(receipt),
            Err(_) if Some(idx) == last_data_idx => {
                torn_tail = Some((*line).to_owned());
            }
            Err(_) => malformed_lines.push(idx + 1),
        }
    }
    Ok(ReceiptRead {
        receipts,
        torn_tail,
        malformed_lines,
    })
}

/// Single-file receipt reader (`latest.json` semantics).
pub fn read_receipt_file(path: &Path) -> UpdateResult<Option<Receipt>> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(UpdateError::io(path.to_path_buf(), e)),
    };
    let text = String::from_utf8_lossy(&bytes);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    match serde_json::from_str::<Receipt>(trimmed) {
        Ok(receipt) => Ok(Some(receipt)),
        Err(e) => Err(UpdateError::TornReceipt {
            path: path.to_path_buf(),
            detail: e.to_string(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Receipt {
        Receipt {
            from_version: "1.2.3".into(),
            to_version: "1.3.0".into(),
            started_at: "2026-12-10T01:00:00Z".into(),
            finished_at: Some("2026-12-10T01:05:00Z".into()),
            phase_results: vec![
                PhaseResult::new("fetch", PhaseStatus::Succeeded),
                PhaseResult::with_detail(
                    "maintenance",
                    PhaseStatus::Skipped,
                    "no snapshot copy supplied",
                ),
            ],
            rollback: Some(RollbackInfo {
                available: true,
                target_ref: Some("v1.2.3".into()),
                detail: None,
            }),
            action_id: None,
        }
    }

    #[test]
    fn receipt_roundtrip_json_schema() {
        let receipt = sample();
        let json = serde_json::to_string(&receipt).expect("serialize");
        let parsed: Receipt = serde_json::from_str(&json).expect("parse");
        assert_eq!(parsed, receipt);
        // Spec field names on the wire.
        let value: serde_json::Value = serde_json::from_str(&json).expect("value");
        for field in [
            "from_version",
            "to_version",
            "started_at",
            "finished_at",
            "phase_results",
            "rollback",
        ] {
            assert!(value.get(field).is_some(), "missing field {field}");
        }
        assert_eq!(value["phase_results"][0]["name"], "fetch");
        assert_eq!(value["phase_results"][0]["status"], "succeeded");
        assert_eq!(value["rollback"]["target_ref"], "v1.2.3");
        assert!(receipt.is_terminal());
    }

    #[test]
    fn appended_history_and_latest_roundtrip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = ReceiptStore::new(dir.path());
        let mut first = sample();
        first.finished_at = None;
        store.record(&first).expect("record begun");
        store.record(&sample()).expect("record finished");
        let read = store.read_history().expect("history");
        assert_eq!(read.receipts.len(), 2);
        assert!(!read.receipts[0].is_finished());
        assert_eq!(read.torn_tail, None);
        assert!(read.malformed_lines.is_empty());
        assert_eq!(store.read_latest().expect("latest"), Some(sample()));
        assert_eq!(store.latest_finished().expect("finished"), Some(sample()));
    }

    #[test]
    fn torn_last_line_reported_intact_receipts_kept() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = ReceiptStore::new(dir.path());
        store.append(&sample()).expect("append good");
        // Simulate a crash mid-append: partial JSON, no newline.
        let path = store.history_path();
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .expect("open hist");
        use std::io::Write;
        f.write_all(b"{\"from_version\":\"1.3.0\",\"to_ve")
            .expect("torn write");
        drop(f);
        let read = store.read_history().expect("tolerant read");
        assert_eq!(read.receipts.len(), 1, "intact receipt survives");
        assert_eq!(read.receipts[0], sample());
        assert_eq!(
            read.torn_tail.as_deref(),
            Some("{\"from_version\":\"1.3.0\",\"to_ve")
        );
        assert!(read.malformed_lines.is_empty());
    }

    #[test]
    fn malformed_middle_line_reported_by_number() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join(RECEIPTS_FILENAME);
        let good = serde_json::to_string(&sample()).expect("ser");
        std::fs::write(&path, format!("{good}\nnot json\n{good}\n")).expect("seed");
        let read = read_receipts_jsonl(&path).expect("read");
        assert_eq!(read.receipts.len(), 2);
        assert_eq!(read.malformed_lines, vec![2]);
        assert_eq!(read.torn_tail, None);
    }

    #[test]
    fn torn_latest_is_typed_error_never_panic() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join(LATEST_FILENAME);
        std::fs::write(&path, "{\"from_version\":").expect("seed torn");
        let err = read_receipt_file(&path).expect_err("torn must err");
        assert!(matches!(err, UpdateError::TornReceipt { .. }), "{err:?}");
        // Missing and empty are fine.
        let missing = dir.path().join("absent.json");
        assert_eq!(read_receipt_file(&missing).expect("missing"), None);
        std::fs::write(&path, "  \n").expect("seed empty");
        assert_eq!(read_receipt_file(&path).expect("empty"), None);
    }

    #[test]
    fn missing_history_reads_empty() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = ReceiptStore::new(dir.path().join("nope"));
        let read = store.read_history().expect("missing ok");
        assert!(read.receipts.is_empty());
        assert_eq!(store.read_latest().expect("missing latest"), None);
    }

    #[test]
    fn prune_history_keeps_newest_and_drops_torn() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = ReceiptStore::new(dir.path());
        for v in ["1.0.0", "1.1.0", "1.2.0"] {
            let mut r = sample();
            r.from_version = v.into();
            store.append(&r).expect("append");
        }
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(store.history_path())
            .expect("open");
        f.write_all(b"{\"torn\":").expect("torn");
        drop(f);
        let (kept, dropped) = store.prune_history(2).expect("prune");
        assert_eq!(kept, 2);
        assert_eq!(dropped, 1);
        let read = store.read_history().expect("read after prune");
        assert_eq!(read.receipts.len(), 2);
        assert_eq!(read.receipts[0].from_version, "1.1.0");
        assert_eq!(read.receipts[1].from_version, "1.2.0");
        assert_eq!(read.torn_tail, None);
    }

    #[test]
    fn unfinished_receipt_is_not_terminal() {
        let mut r = Receipt::begun("1.0.0", "1.1.0", "2026-12-10T00:00:00Z");
        assert!(!r.is_finished());
        assert!(!r.is_terminal());
        r.phase_results
            .push(PhaseResult::new("fetch", PhaseStatus::Running));
        r.finished_at = Some("2026-12-10T00:01:00Z".into());
        assert!(!r.is_terminal(), "running phase blocks terminal");
        r.phase_results[0].status = PhaseStatus::Succeeded;
        assert!(r.is_terminal());
    }
}
