//! Wave 5 W5-E status_report tests: fake store/gateway traits,
//! per-subsystem failure isolation, and the production-shaped
//! `SnapshotStoreStatus` adapter over the existing
//! `collect_status` (reused `StatusSnapshot` type).

use std::collections::BTreeMap;

use hermes_observe::{
    CombinedStatusReport, GatewayPlatformStatus, GatewayStatus, GatewayStatusReport, ObserveError,
    ObserveResult, SnapshotStoreStatus, StatusInputs, StatusSnapshot, StoreStatus,
    StoreStatusReport, build_status_report,
};

fn sample_snapshot() -> StatusSnapshot {
    StatusSnapshot {
        profile: "default".to_owned(),
        profile_home: std::path::PathBuf::from("/tmp/hermes-test-home"),
        profile_home_exists: true,
        logs_dir: std::path::PathBuf::from("/tmp/hermes-test-home/logs"),
        logs_dir_exists: true,
        state_db_path: std::path::PathBuf::from("/tmp/hermes-test-home/state.db"),
        state_db_size_bytes: Some(4096),
        metrics_db_path: std::path::PathBuf::from("/tmp/hermes-test-home/metrics.db"),
        metrics_db_size_bytes: None,
        usage_event_count: Some(0),
        model_totals: Vec::new(),
        total_cost_microusd: 0,
    }
}

fn sample_gateway() -> GatewayStatusReport {
    let mut platforms = BTreeMap::new();
    platforms.insert(
        "telegram".to_owned(),
        GatewayPlatformStatus {
            state: Some("connected".to_owned()),
            error_code: None,
        },
    );
    GatewayStatusReport {
        running: true,
        state: Some("running".to_owned()),
        exit_reason: None,
        platforms,
        version: Some("0.6.0".to_owned()),
    }
}

struct FakeStoreOk;

impl StoreStatus for FakeStoreOk {
    fn store_status(&self) -> ObserveResult<StoreStatusReport> {
        Ok(StoreStatusReport {
            snapshot: sample_snapshot(),
        })
    }
}

struct FakeStoreErr;

impl StoreStatus for FakeStoreErr {
    fn store_status(&self) -> ObserveResult<StoreStatusReport> {
        Err(ObserveError::InvalidProfile {
            profile: "bad profile".to_owned(),
            reason: "fake failure".to_owned(),
        })
    }
}

struct FakeGatewayOk;

impl GatewayStatus for FakeGatewayOk {
    fn gateway_status(&self) -> ObserveResult<GatewayStatusReport> {
        Ok(sample_gateway())
    }
}

struct FakeGatewayErr;

impl GatewayStatus for FakeGatewayErr {
    fn gateway_status(&self) -> ObserveResult<GatewayStatusReport> {
        Err(ObserveError::InvalidProfile {
            profile: "bad gateway".to_owned(),
            reason: "fake failure".to_owned(),
        })
    }
}

#[test]
fn combined_report_merges_both_subsystems() {
    let report = build_status_report(&FakeStoreOk, &FakeGatewayOk);
    assert!(report.errors.is_empty());
    let store = report.store.as_ref().expect("store half present");
    assert_eq!(store.snapshot.profile, "default");
    assert_eq!(store.snapshot.state_db_size_bytes, Some(4096));
    let gateway = report.gateway.as_ref().expect("gateway half present");
    assert!(gateway.running);
    assert_eq!(gateway.version.as_deref(), Some("0.6.0"));
    assert!(report.healthy());
}

#[test]
fn store_failure_does_not_lose_gateway_half() {
    let report = build_status_report(&FakeStoreErr, &FakeGatewayOk);
    assert!(report.store.is_none());
    assert!(report.gateway.is_some());
    assert_eq!(report.errors.len(), 1);
    assert!(
        report.errors[0].starts_with("store:"),
        "{:?}",
        report.errors
    );
    assert!(!report.healthy());
}

#[test]
fn gateway_failure_does_not_lose_store_half() {
    let report = build_status_report(&FakeStoreOk, &FakeGatewayErr);
    assert!(report.store.is_some());
    assert!(report.gateway.is_none());
    assert_eq!(report.errors.len(), 1);
    assert!(
        report.errors[0].starts_with("gateway:"),
        "{:?}",
        report.errors
    );
    assert!(!report.healthy());
}

#[test]
fn unhealthy_gateway_makes_combined_report_unhealthy() {
    struct DrainingGateway;
    impl GatewayStatus for DrainingGateway {
        fn gateway_status(&self) -> ObserveResult<GatewayStatusReport> {
            Ok(GatewayStatusReport {
                running: false,
                state: Some("draining".to_owned()),
                exit_reason: Some("shutdown".to_owned()),
                platforms: BTreeMap::new(),
                version: None,
            })
        }
    }
    let report = build_status_report(&FakeStoreOk, &DrainingGateway);
    assert!(report.errors.is_empty());
    assert!(!report.healthy());
}

#[test]
fn snapshot_adapter_reuses_collect_status() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().to_path_buf();
    let inputs = StatusInputs {
        profile: "default".to_owned(),
        logs_dir: home.join("logs"),
        state_db_path: home.join("state.db"),
        metrics_db_path: home.join("metrics.db"),
        profile_home: home,
    };
    let adapter = SnapshotStoreStatus { inputs: &inputs };
    let report = build_status_report(&adapter, &FakeGatewayOk);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let store = report.store.as_ref().expect("store half present");
    assert_eq!(store.snapshot.usage_event_count, Some(0));
    assert_eq!(store.snapshot.state_db_size_bytes, None);
    assert!(report.healthy());
}

#[test]
fn combined_report_serializes_to_json() {
    let report: CombinedStatusReport = build_status_report(&FakeStoreOk, &FakeGatewayOk);
    let text = serde_json::to_string(&report).expect("serialize");
    assert!(text.contains("\"gateway\""));
    assert!(text.contains("\"telegram\""));
    let back: CombinedStatusReport = serde_json::from_str(&text).expect("deserialize");
    assert_eq!(back, report);
}
