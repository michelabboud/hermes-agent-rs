//! Handoff pending marker + early-recovery decision.
//!
//! Protocol (Python `update_lock.py` marker + `update_handoff.py` +
//! `_early_recovery.py`, reduced to the Wave-5 core): before any
//! mutating phase, the updater durably writes a pending marker in
//! the update directory. At boot, recovery is decided purely from
//! (marker present?, finished receipt present?):
//!
//! | marker | finished receipt | decision |
//! |---|---|
//! | no   | any              | `Noop` — nothing in flight |
//! | yes  | yes              | `Complete` — run finished; clear marker |
//! | yes  | no               | `Recover` — roll back the journal/torn tree |
//!
//! A present-but-unparseable marker counts as present (conservative:
//! recover). This crate only *decides*; the journal rollback itself
//! stays with the caller (git custody / ZIP journal owners).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::durable::durable_write_bytes;
use crate::error::UpdateResult;
use crate::receipt::ReceiptStore;

/// Pending marker file name inside the update directory.
pub const MARKER_FILENAME: &str = ".hermes-update-pending";

/// Written before mutating phases; cleared after finalize.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingMarker {
    pub pid: u32,
    pub started_at: String,
    pub from_version: String,
    pub to_version: String,
}

/// Boot-time recovery decision.
#[derive(Debug, Clone, PartialEq)]
pub enum RecoveryDecision {
    /// No marker: no update was in flight.
    Noop,
    /// Marker + finished receipt: the run completed; the caller
    /// clears the marker and proceeds normally.
    Complete,
    /// Marker without a finished receipt: an update died mid-flight;
    /// the caller rolls back its journal before doing anything else.
    /// `marker` is `None` only when the marker file was unparseable.
    Recover { marker: Option<PendingMarker> },
}

/// Pure decision matrix (fully unit-tested below).
pub fn decide(marker_present: bool, has_finished_receipt: bool) -> RecoveryDecision {
    match (marker_present, has_finished_receipt) {
        (false, _) => RecoveryDecision::Noop,
        (true, true) => RecoveryDecision::Complete,
        (true, false) => RecoveryDecision::Recover { marker: None },
    }
}

/// Handoff/recovery surface over one update directory.
#[derive(Debug, Clone)]
pub struct Handoff {
    dir: PathBuf,
}

impl Handoff {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn marker_path(&self) -> PathBuf {
        self.dir.join(MARKER_FILENAME)
    }

    /// Arm the pending marker durably. Call before mutating phases.
    pub fn write_marker(&self, marker: &PendingMarker) -> UpdateResult<()> {
        let json = serde_json::to_string_pretty(marker).map_err(|e| {
            crate::error::UpdateError::MalformedData {
                path: self.marker_path(),
                detail: format!("marker serialize: {e}"),
            }
        })?;
        durable_write_bytes(&self.marker_path(), format!("{json}\n").as_bytes())
    }

    /// Read the marker: `Ok(None)` when absent; unparseable content
    /// also yields `None` here (presence is tracked separately by
    /// [`Handoff::marker_present`]). Never panics.
    pub fn read_marker(&self) -> Option<PendingMarker> {
        let raw = std::fs::read_to_string(self.marker_path()).ok()?;
        serde_json::from_str(raw.trim()).ok()
    }

    /// True when a marker file exists, parseable or not.
    pub fn marker_present(&self) -> bool {
        self.marker_path().is_file()
    }

    /// Whether history holds any finished receipt.
    pub fn has_finished_receipt(&self) -> bool {
        ReceiptStore::new(&self.dir)
            .latest_finished()
            .ok()
            .flatten()
            .is_some()
    }

    /// Clear the marker after finalize / completed recovery.
    /// Idempotent: a missing marker is not an error.
    pub fn clear_marker(&self) -> UpdateResult<()> {
        match std::fs::remove_file(self.marker_path()) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(crate::error::UpdateError::io(self.marker_path(), e)),
        }
    }

    /// Boot-time assessment for this directory.
    pub fn assess(&self) -> RecoveryDecision {
        let present = self.marker_present();
        if !present {
            return RecoveryDecision::Noop;
        }
        if self.has_finished_receipt() {
            RecoveryDecision::Complete
        } else {
            RecoveryDecision::Recover {
                marker: self.read_marker(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receipt::{PhaseResult, PhaseStatus, Receipt};

    fn marker() -> PendingMarker {
        PendingMarker {
            pid: std::process::id(),
            started_at: "2026-12-10T01:00:00Z".into(),
            from_version: "1.2.3".into(),
            to_version: "1.3.0".into(),
        }
    }

    fn finished_receipt() -> Receipt {
        let mut r = Receipt::begun("1.2.3", "1.3.0", "2026-12-10T01:00:00Z");
        r.phase_results
            .push(PhaseResult::new("checkout", PhaseStatus::Succeeded));
        r.finished_at = Some("2026-12-10T01:05:00Z".into());
        r
    }

    #[test]
    fn decision_matrix_is_total() {
        assert_eq!(decide(false, false), RecoveryDecision::Noop);
        assert_eq!(decide(false, true), RecoveryDecision::Noop);
        assert_eq!(decide(true, true), RecoveryDecision::Complete);
        assert_eq!(
            decide(true, false),
            RecoveryDecision::Recover { marker: None }
        );
    }

    #[test]
    fn no_marker_is_noop_even_with_receipts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let handoff = Handoff::new(dir.path());
        assert_eq!(handoff.assess(), RecoveryDecision::Noop);
        ReceiptStore::new(dir.path())
            .record(&finished_receipt())
            .expect("record");
        assert_eq!(
            handoff.assess(),
            RecoveryDecision::Noop,
            "receipt without marker is just history"
        );
    }

    #[test]
    fn marker_without_finished_receipt_recovers_with_payload() {
        let dir = tempfile::tempdir().expect("tempdir");
        let handoff = Handoff::new(dir.path());
        handoff.write_marker(&marker()).expect("write marker");
        assert_eq!(
            handoff.assess(),
            RecoveryDecision::Recover {
                marker: Some(marker())
            }
        );
        // An unfinished (begun-only) receipt does not complete it.
        let begun = Receipt::begun("1.2.3", "1.3.0", "2026-12-10T01:00:00Z");
        ReceiptStore::new(dir.path())
            .record(&begun)
            .expect("record begun");
        assert_eq!(
            handoff.assess(),
            RecoveryDecision::Recover {
                marker: Some(marker())
            }
        );
    }

    #[test]
    fn marker_with_finished_receipt_completes_then_clears() {
        let dir = tempfile::tempdir().expect("tempdir");
        let handoff = Handoff::new(dir.path());
        handoff.write_marker(&marker()).expect("write marker");
        ReceiptStore::new(dir.path())
            .record(&finished_receipt())
            .expect("record finished");
        assert_eq!(handoff.assess(), RecoveryDecision::Complete);
        handoff.clear_marker().expect("clear");
        assert_eq!(handoff.assess(), RecoveryDecision::Noop);
        // Clearing again is a no-op, not an error.
        handoff.clear_marker().expect("clear idempotent");
    }

    #[test]
    fn malformed_marker_counts_as_present_and_recovers() {
        let dir = tempfile::tempdir().expect("tempdir");
        let handoff = Handoff::new(dir.path());
        std::fs::write(handoff.marker_path(), b"{\"pid\":").expect("seed torn marker");
        assert!(handoff.marker_present());
        assert_eq!(handoff.read_marker(), None);
        assert_eq!(handoff.assess(), RecoveryDecision::Recover { marker: None });
    }

    #[test]
    fn marker_roundtrip_through_disk() {
        let dir = tempfile::tempdir().expect("tempdir");
        let handoff = Handoff::new(dir.path());
        handoff.write_marker(&marker()).expect("write");
        assert_eq!(handoff.read_marker(), Some(marker()));
    }
}
