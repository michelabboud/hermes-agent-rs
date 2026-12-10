//! Status/doctor data helpers: pure collection, no printing.
//!
//! Ports the data half of Python `hermes_cli/status.py` +
//! `hermes doctor`: gather profile paths (injected strings), DB
//! sizes (filesystem metadata only), and usage counts (own
//! `metrics.db` queries) into a [`StatusSnapshot`]. Rendering is
//! the CLI's job (Wave 3); nothing here prints.
//!
//! Ownership: `state.db` is measured with `metadata()` only — never
//! opened. `metrics.db` is this crate's own DB and is opened
//! read-write for counts (schema ensured). A missing `metrics.db`
//! yields `None` counts and is NOT created by status collection.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::error::ObserveResult;
use crate::metrics::{MetricsStore, ModelTotals};

/// Injected inputs for [`collect_status`]. All paths are supplied
/// by the caller (profile resolution lives in `hermes-home` /
/// the CLI); this crate never reads `HERMES_HOME` itself.
#[derive(Debug, Clone)]
pub struct StatusInputs {
    /// Profile name (display string, e.g. `default`).
    pub profile: String,
    /// Profile home directory.
    pub profile_home: PathBuf,
    /// Logs root directory (`<profile_home>/logs` by convention).
    pub logs_dir: PathBuf,
    /// Store-owned `state.db` path — metadata only, never opened.
    pub state_db_path: PathBuf,
    /// Observe-owned `metrics.db` path.
    pub metrics_db_path: PathBuf,
}

/// Collected status data. `None` means "not present / not measured".
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StatusSnapshot {
    pub profile: String,
    pub profile_home: PathBuf,
    pub profile_home_exists: bool,
    pub logs_dir: PathBuf,
    pub logs_dir_exists: bool,
    pub state_db_path: PathBuf,
    pub state_db_size_bytes: Option<u64>,
    pub metrics_db_path: PathBuf,
    pub metrics_db_size_bytes: Option<u64>,
    /// `Some(0)` when no metrics DB exists yet (nothing recorded);
    /// `None` only when the DB exists but could not be read is
    /// impossible — collection errors propagate instead. Kept
    /// optional for forward-compatible snapshot shapes.
    pub usage_event_count: Option<i64>,
    /// Per-model totals from `metrics.db`; empty when no DB/rows.
    pub model_totals: Vec<ModelTotals>,
    /// Total recorded cost across all models, micro-USD.
    pub total_cost_microusd: i64,
}

fn file_size(path: &std::path::Path) -> Option<u64> {
    std::fs::metadata(path).ok().map(|m| m.len())
}

/// Collect a [`StatusSnapshot`] from injected paths. Pure apart
/// from filesystem metadata and reads of the crate's own
/// `metrics.db`.
pub fn collect_status(inputs: &StatusInputs) -> ObserveResult<StatusSnapshot> {
    let metrics_exists = inputs.metrics_db_path.exists();
    let (usage_event_count, model_totals) = if metrics_exists {
        let store = MetricsStore::open(&inputs.metrics_db_path)?;
        let count = store.event_count()?;
        let totals = store.totals_by_model()?;
        (Some(count), totals)
    } else {
        (Some(0), Vec::new())
    };
    let total_cost_microusd = model_totals.iter().map(|t| t.cost_microusd).sum();
    Ok(StatusSnapshot {
        profile: inputs.profile.clone(),
        profile_home_exists: inputs.profile_home.exists(),
        profile_home: inputs.profile_home.clone(),
        logs_dir: inputs.logs_dir.clone(),
        logs_dir_exists: inputs.logs_dir.exists(),
        state_db_path: inputs.state_db_path.clone(),
        state_db_size_bytes: file_size(&inputs.state_db_path),
        metrics_db_path: inputs.metrics_db_path.clone(),
        metrics_db_size_bytes: file_size(&inputs.metrics_db_path),
        usage_event_count,
        model_totals,
        total_cost_microusd,
    })
}

/// One doctor check result (data only; the CLI renders it).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoctorCheck {
    pub name: String,
    pub ok: bool,
    pub detail: String,
}

/// Derive doctor checks from a snapshot. Pure function.
pub fn doctor_checks(snapshot: &StatusSnapshot) -> Vec<DoctorCheck> {
    let mut checks = Vec::new();
    checks.push(DoctorCheck {
        name: "profile_home".to_owned(),
        ok: snapshot.profile_home_exists,
        detail: if snapshot.profile_home_exists {
            format!("{} exists", snapshot.profile_home.display())
        } else {
            format!("{} missing", snapshot.profile_home.display())
        },
    });
    checks.push(DoctorCheck {
        name: "logs_dir".to_owned(),
        ok: snapshot.logs_dir_exists,
        detail: if snapshot.logs_dir_exists {
            format!("{} exists", snapshot.logs_dir.display())
        } else {
            format!(
                "{} missing (created on first log)",
                snapshot.logs_dir.display()
            )
        },
    });
    checks.push(DoctorCheck {
        name: "state_db".to_owned(),
        ok: snapshot.state_db_size_bytes.is_some(),
        detail: match snapshot.state_db_size_bytes {
            Some(n) => format!("state.db present ({n} bytes, metadata only)"),
            None => "state.db absent (store has not run yet)".to_owned(),
        },
    });
    checks.push(DoctorCheck {
        name: "metrics_db".to_owned(),
        ok: snapshot.metrics_db_size_bytes.is_some(),
        detail: match (snapshot.metrics_db_size_bytes, snapshot.usage_event_count) {
            (Some(n), Some(c)) => format!("metrics.db present ({n} bytes, {c} usage events)"),
            _ => "metrics.db absent (no usage recorded yet)".to_owned(),
        },
    });
    checks
}
