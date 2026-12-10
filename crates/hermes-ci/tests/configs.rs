//! Config renderer tests: golden equality against the
//! `fixtures/` copies the integrator will place at the repo
//! root, plus builder validation and custom-value rendering.

use hermes_ci::{
    AdvisoryIgnore, AuditConfig, CiError, DenyConfig, NextestConfig, default_audit_config,
    default_deny_config, default_nextest_config, render_audit_config, render_deny_config,
    render_nextest_config,
};

#[test]
fn nextest_default_matches_golden_fixture() {
    assert_eq!(
        default_nextest_config(),
        include_str!("../fixtures/nextest.toml")
    );
}

#[test]
fn deny_default_matches_golden_fixture() {
    assert_eq!(default_deny_config(), include_str!("../fixtures/deny.toml"));
}

#[test]
fn audit_default_matches_golden_fixture() {
    assert_eq!(
        default_audit_config(),
        include_str!("../fixtures/audit.toml")
    );
}

#[test]
fn nextest_default_shape_has_profiles_and_slow_timeouts() {
    let text = default_nextest_config();
    assert!(text.contains("[profile.default]"));
    assert!(text.contains("[profile.ci]"));
    assert!(text.contains("slow-timeout"));
    assert!(text.contains("test(wal)"));
    assert!(text.ends_with('\n'));
}

#[test]
fn nextest_custom_values_render_and_empty_is_rejected() {
    let custom = NextestConfig {
        slow_period: "45s".to_owned(),
        terminate_after: 2,
        ..NextestConfig::default()
    };
    let text = render_nextest_config(&custom).expect("custom renders");
    assert!(text.contains("period = \"45s\", terminate-after = 2"));
    let bad = NextestConfig {
        slow_period: String::new(),
        ..NextestConfig::default()
    };
    assert!(matches!(
        render_nextest_config(&bad),
        Err(CiError::EmptyConfigField {
            field: "slow_period"
        })
    ));
}

#[test]
fn deny_allows_only_project_licenses_by_default() {
    let text = default_deny_config();
    assert!(text.contains("allow = [\"MIT\", \"Apache-2.0\"]"));
    assert!(text.contains("version = 2"));
    assert!(!text.contains("default = \"deny\""));
    assert!(text.contains("ignore = []"));
}

#[test]
fn deny_advisory_ignore_renders_id_and_reason() {
    let config = DenyConfig {
        advisory_ignores: vec![AdvisoryIgnore {
            id: "RUSTSEC-2024-1234".to_owned(),
            reason: "unmaintained, no fix released".to_owned(),
        }],
        ..DenyConfig::default()
    };
    let text = render_deny_config(&config).expect("renders");
    assert!(text.contains("id = \"RUSTSEC-2024-1234\""));
    assert!(text.contains("reason = \"unmaintained, no fix released\""));
}

#[test]
fn deny_rejects_malformed_advisory_id() {
    let config = DenyConfig {
        advisory_ignores: vec![AdvisoryIgnore {
            id: "CVE-2024-1234".to_owned(),
            reason: "wrong scheme".to_owned(),
        }],
        ..DenyConfig::default()
    };
    assert!(matches!(
        render_deny_config(&config),
        Err(CiError::InvalidAdvisoryId { .. })
    ));
}

#[test]
fn audit_ignores_render_as_id_list() {
    let config = AuditConfig {
        ignores: vec![
            "RUSTSEC-2020-0001".to_owned(),
            "RUSTSEC-2023-0018".to_owned(),
        ],
        ..AuditConfig::default()
    };
    let text = render_audit_config(&config).expect("renders");
    assert!(text.contains("ignore = [\"RUSTSEC-2020-0001\", \"RUSTSEC-2023-0018\"]"));
    assert!(text.contains("deny = [\"warnings\"]"));
}

#[test]
fn audit_rejects_malformed_ignore_id() {
    let config = AuditConfig {
        ignores: vec!["not-an-id".to_owned()],
        ..AuditConfig::default()
    };
    assert!(matches!(
        render_audit_config(&config),
        Err(CiError::InvalidAdvisoryId { .. })
    ));
}

#[test]
fn audit_without_deny_warnings_renders_empty_deny() {
    let config = AuditConfig {
        deny_warnings: false,
        ..AuditConfig::default()
    };
    let text = render_audit_config(&config).expect("renders");
    assert!(text.contains("deny = []"));
}
