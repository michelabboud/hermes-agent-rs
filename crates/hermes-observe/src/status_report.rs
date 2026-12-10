//! Dual-subsystem status report (Wave 5 W5-E).
//!
//! Python has two unrelated things named `status_report` (see
//! `docs/slices/32-deep-tests-ci-observability.md`): the
//! `/status` display fields shared by CLI/gateway/TUI, and the
//! gateway deployment heartbeat. This module combines the two
//! data halves the Rust port actually needs into one report:
//!
//! - the *store* side reuses this crate's existing
//!   [`StatusSnapshot`](crate::status::StatusSnapshot) (profile
//!   paths, `state.db` size by metadata only, own `metrics.db`
//!   usage counts) behind the [`StoreStatus`] trait;
//! - the *gateway* side is a small [`GatewayStatus`] trait
//!   returning the allowlisted deployment shape (running flag,
//!   lifecycle state, exit reason, per-platform state codes,
//!   version) — the same cut Python's
//!   `gateway/status_report/payload.py` makes, minus transport.
//!
//! [`build_status_report`] merges both behind one
//! [`CombinedStatusReport`]. Each subsystem is isolated: a
//! failing store read does not lose the gateway half (and vice
//! versa); failures land in `errors` as strings naming the
//! subsystem. Nothing here prints, binds a port, or opens any
//! database beyond what [`collect_status`](crate::status::collect_status)
//! already opens (this crate's own `metrics.db`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::ObserveResult;
use crate::status::{StatusInputs, StatusSnapshot, collect_status};

/// Store-side status source. `hermes-store` data reaches this
/// trait only as the metadata [`StatusSnapshot`] carries;
/// observe never opens `state.db`.
pub trait StoreStatus {
    fn store_status(&self) -> ObserveResult<StoreStatusReport>;
}

/// Gateway-side status source: the allowlisted deployment
/// status of the gateway subsystem.
pub trait GatewayStatus {
    fn gateway_status(&self) -> ObserveResult<GatewayStatusReport>;
}

/// [`StoreStatus`] adapter over the existing
/// [`collect_status`] inputs. This is the production-shaped
/// implementation; tests may fake either trait freely.
pub struct SnapshotStoreStatus<'a> {
    pub inputs: &'a StatusInputs,
}

impl StoreStatus for SnapshotStoreStatus<'_> {
    fn store_status(&self) -> ObserveResult<StoreStatusReport> {
        Ok(StoreStatusReport {
            snapshot: collect_status(self.inputs)?,
        })
    }
}

/// Store half of a [`CombinedStatusReport`]: the reused
/// observe [`StatusSnapshot`], unchanged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoreStatusReport {
    pub snapshot: StatusSnapshot,
}

/// One platform's public status entry: lifecycle state and a
/// bounded error code. Message text is deliberately excluded,
/// mirroring the Python public projection.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GatewayPlatformStatus {
    pub state: Option<String>,
    pub error_code: Option<String>,
}

/// Gateway half of a [`CombinedStatusReport`]: the allowlisted
/// deployment status (running flag, lifecycle state, exit
/// reason, per-platform entries, version).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GatewayStatusReport {
    pub running: bool,
    pub state: Option<String>,
    pub exit_reason: Option<String>,
    pub platforms: BTreeMap<String, GatewayPlatformStatus>,
    pub version: Option<String>,
}

impl GatewayStatusReport {
    /// A gateway that is up, in `running` state, with no
    /// platform reporting an error.
    pub fn healthy(&self) -> bool {
        self.running
            && self.state.as_deref() == Some("running")
            && self.platforms.values().all(|p| p.error_code.is_none())
    }
}

/// One combined report over both subsystems. A `None` half
/// means that subsystem's read failed; see `errors`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CombinedStatusReport {
    pub store: Option<StoreStatusReport>,
    pub gateway: Option<GatewayStatusReport>,
    /// One entry per failed subsystem, `"store: …"` or
    /// `"gateway: …"`. Empty when both reads succeeded.
    pub errors: Vec<String>,
}

impl CombinedStatusReport {
    /// True when both subsystems read cleanly and the gateway
    /// (when present) reports healthy.
    pub fn healthy(&self) -> bool {
        self.errors.is_empty() && self.gateway.as_ref().is_none_or(|g| g.healthy())
    }
}

/// Build the combined report. Never fails as a whole: each
/// subsystem's error is recorded and the other half is still
/// returned.
pub fn build_status_report(
    store: &dyn StoreStatus,
    gateway: &dyn GatewayStatus,
) -> CombinedStatusReport {
    let mut errors: Vec<String> = Vec::new();
    let store_report = match store.store_status() {
        Ok(report) => Some(report),
        Err(e) => {
            errors.push(format!("store: {e}"));
            None
        }
    };
    let gateway_report = match gateway.gateway_status() {
        Ok(report) => Some(report),
        Err(e) => {
            errors.push(format!("gateway: {e}"));
            None
        }
    };
    CombinedStatusReport {
        store: store_report,
        gateway: gateway_report,
        errors,
    }
}
