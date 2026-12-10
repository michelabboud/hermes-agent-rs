//! Repo guard tests over tempdir fixtures: hardcoded port
//! literals and license uniformity. Fixture port strings are
//! assembled at runtime so this test file itself carries no
//! literal port for the guard to find.

use std::path::Path;

use hermes_ci::{EXPECTED_LICENSE, LicenseFinding, check_license_uniformity, scan_port_literals};

#[test]
fn port_scan_flags_host_port_and_port_assignments() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    let bad_host = format!("{}:{}", "127.0.0.1", 80_80);
    let bad_port = format!("{}", 90_90);
    std::fs::write(root.join("a.rs"), format!("let addr = \"{bad_host}\";\n")).expect("fixture a");
    std::fs::write(root.join("b.toml"), format!("port = {bad_port}\n")).expect("fixture b");

    let findings = scan_port_literals(root).expect("scan runs");
    assert_eq!(findings.len(), 2, "{findings:?}");
    let literals: Vec<&str> = findings.iter().map(|f| f.literal.as_str()).collect();
    assert!(literals.contains(&"8080"), "{literals:?}");
    assert!(literals.contains(&"9090"), "{literals:?}");
    assert!(findings.iter().all(|f| f.line == 1));
}

#[test]
fn port_scan_allows_port_zero_and_env_names() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    std::fs::write(root.join("ok.rs"), "let addr = \"127.0.0.1:0\";\n").expect("fixture");
    std::fs::write(
        root.join("env.rs"),
        "let p = std::env::var(\"PORT_GATEWAY\").expect(\"PORT_GATEWAY\");\n\
         let q = std::env::var(\"PORT_DASHBOARD\");\n",
    )
    .expect("fixture");
    std::fs::write(root.join("cfg.toml"), "port = 0\n").expect("fixture");

    let findings = scan_port_literals(root).expect("scan runs");
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn port_scan_skips_pure_comment_lines() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    let host_port = format!("{}:{}", "localhost", 70_70);
    let commented = format!("// bind {host_port} later\n");
    std::fs::write(root.join("c.rs"), commented).expect("fixture");
    let findings = scan_port_literals(root).expect("scan runs");
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn port_scan_ignores_unscanned_extensions() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    let noted = format!("see {}:{}\n", "127.0.0.1", 88_88);
    std::fs::write(root.join("notes.md"), noted).expect("fixture");
    let findings = scan_port_literals(root).expect("scan runs");
    assert!(findings.is_empty(), "{findings:?}");
}

fn write_crate(root: &Path, name: &str, license: Option<&str>) {
    let dir = root.join(name);
    std::fs::create_dir_all(&dir).expect("crate dir");
    let license_line = match license {
        Some(value) => format!("license = \"{value}\"\n"),
        None => String::new(),
    };
    std::fs::write(
        dir.join("Cargo.toml"),
        format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n{license_line}"),
    )
    .expect("manifest fixture");
}

#[test]
fn license_uniformity_passes_when_all_match() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_crate(dir.path(), "cr-a", Some(EXPECTED_LICENSE));
    write_crate(dir.path(), "cr-b", Some("MIT OR Apache-2.0"));
    let findings = check_license_uniformity(dir.path(), EXPECTED_LICENSE).expect("check runs");
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn license_uniformity_flags_mismatch_and_missing() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_crate(dir.path(), "cr-ok", Some(EXPECTED_LICENSE));
    write_crate(dir.path(), "cr-gpl", Some("GPL-3.0-only"));
    write_crate(dir.path(), "cr-none", None);
    let findings = check_license_uniformity(dir.path(), EXPECTED_LICENSE).expect("check runs");
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(findings.iter().any(|f| matches!(
        f,
        LicenseFinding::Mismatch { found, .. } if found == "GPL-3.0-only"
    )));
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, LicenseFinding::MissingLicense { .. }))
    );
}
