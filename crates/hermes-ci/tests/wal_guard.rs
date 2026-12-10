//! WAL-guard tests over tempdir fixtures. Fixtures are plain
//! byte files with hand-built SQLite headers — no SQLite engine
//! is involved anywhere in this crate.

use std::path::{Path, PathBuf};

use hermes_ci::{WalViolation, assert_db_layout, expected_owner, parse_header};

/// Build a 100-byte header fixture with the given
/// read/write version bytes.
fn header_bytes(read_version: u8, write_version: u8) -> Vec<u8> {
    let mut bytes = vec![0u8; 100];
    bytes[0..16].copy_from_slice(b"SQLite format 3\x00");
    bytes[18] = read_version;
    bytes[19] = write_version;
    bytes
}

fn write_db(path: &Path, read_version: u8, write_version: u8) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("parent dir");
    }
    std::fs::write(path, header_bytes(read_version, write_version)).expect("write fixture");
}

fn violations(report: &hermes_ci::WalAssertError) -> Vec<String> {
    report
        .violations
        .iter()
        .map(|v| match v {
            WalViolation::NotWal { read_version, .. } => format!("not-wal:{read_version}"),
            WalViolation::ForeignLocation { relative_path, .. } => {
                format!("foreign:{}", relative_path.display())
            }
            WalViolation::RollbackJournalSidecar { .. } => "journal-sidecar".to_owned(),
            WalViolation::HeaderTooShort { .. } => "too-short".to_owned(),
            WalViolation::BadMagic { .. } => "bad-magic".to_owned(),
            WalViolation::MissingHome { .. } => "missing-home".to_owned(),
            WalViolation::Symlink { .. } => "symlink".to_owned(),
            WalViolation::Io { message, .. } => format!("io:{message}"),
        })
        .collect()
}

#[test]
fn parse_header_accepts_wal_and_rejects_malformed() {
    let wal = parse_header(&header_bytes(2, 2)).expect("wal header");
    assert!(wal.is_wal());
    let rollback = parse_header(&header_bytes(1, 1)).expect("rollback header parses");
    assert!(!rollback.is_wal());
    assert!(parse_header(&[0u8; 10]).is_none());
    let mut bad_magic = header_bytes(2, 2);
    bad_magic[0] = b'X';
    assert!(parse_header(&bad_magic).is_none());
    assert!(parse_header(&[]).is_none());
}

#[test]
fn expected_owner_maps_owned_locations() {
    assert_eq!(expected_owner(Path::new("state.db")), Some("hermes-store"));
    assert_eq!(
        expected_owner(Path::new("metrics.db")),
        Some("hermes-observe")
    );
    assert_eq!(
        expected_owner(Path::new("cron/cron.db")),
        Some("hermes-cron")
    );
    assert_eq!(
        expected_owner(Path::new("api/responses.db")),
        Some("hermes-gateway")
    );
    assert_eq!(expected_owner(Path::new("backup/state.db")), None);
    assert_eq!(expected_owner(Path::new("evil.db")), None);
}

#[test]
fn wal_home_passes_with_owned_locations() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_db(&dir.path().join("state.db"), 2, 2);
    write_db(&dir.path().join("metrics.db"), 2, 2);
    write_db(&dir.path().join("cron/cron.db"), 2, 2);
    write_db(&dir.path().join("api/responses.db"), 2, 2);
    // WAL sidecars are expected companions, not violations.
    std::fs::write(dir.path().join("state.db-wal"), b"frames").expect("wal sidecar");
    std::fs::write(dir.path().join("state.db-shm"), b"shm").expect("shm sidecar");

    let report = assert_db_layout(dir.path()).expect("layout passes");
    let owners: Vec<&str> = report.checked.iter().map(|c| c.owner.as_str()).collect();
    assert_eq!(owners.len(), 4);
    assert!(owners.contains(&"hermes-store"));
    assert!(owners.contains(&"hermes-cron"));
    assert!(owners.contains(&"hermes-gateway"));
    assert!(report.checked.iter().all(|c| c.header.is_wal()));
}

#[test]
fn rollback_journal_header_is_flagged() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_db(&dir.path().join("state.db"), 1, 1);
    let err = assert_db_layout(dir.path()).expect_err("rollback must fail");
    assert_eq!(violations(&err), vec!["not-wal:1".to_owned()]);
}

#[test]
fn rollback_journal_sidecar_is_flagged() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_db(&dir.path().join("state.db"), 2, 2);
    std::fs::write(dir.path().join("state.db-journal"), b"hot journal").expect("journal");
    let err = assert_db_layout(dir.path()).expect_err("journal sidecar must fail");
    assert_eq!(violations(&err), vec!["journal-sidecar".to_owned()]);
}

#[test]
fn foreign_location_is_flagged_even_when_wal() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_db(&dir.path().join("evil.db"), 2, 2);
    let err = assert_db_layout(dir.path()).expect_err("foreign db must fail");
    assert_eq!(violations(&err), vec!["foreign:evil.db".to_owned()]);
}

#[test]
fn nested_copy_of_owned_name_is_foreign() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_db(&dir.path().join("backup/state.db"), 2, 2);
    let err = assert_db_layout(dir.path()).expect_err("nested copy must fail");
    assert!(violations(&err).iter().any(|v| v.starts_with("foreign:")));
}

#[test]
fn short_and_non_sqlite_files_are_flagged_without_panic() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("state.db"), b"tiny").expect("short fixture");
    std::fs::write(dir.path().join("metrics.db"), vec![b'A'; 100]).expect("bad magic fixture");
    let err = assert_db_layout(dir.path()).expect_err("malformed must fail");
    let found = violations(&err);
    assert!(found.contains(&"too-short".to_owned()), "{found:?}");
    assert!(found.contains(&"bad-magic".to_owned()), "{found:?}");
}

#[test]
fn missing_home_is_flagged() {
    let missing: PathBuf = std::env::temp_dir().join("hermes-ci-no-such-home-xyz");
    let err = assert_db_layout(&missing).expect_err("missing home must fail");
    assert_eq!(violations(&err), vec!["missing-home".to_owned()]);
}

#[test]
fn empty_home_passes_with_nothing_checked() {
    let dir = tempfile::tempdir().expect("tempdir");
    let report = assert_db_layout(dir.path()).expect("empty home passes");
    assert!(report.checked.is_empty());
}

#[test]
fn all_violations_are_collected_in_one_pass() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_db(&dir.path().join("state.db"), 1, 1);
    write_db(&dir.path().join("evil.db"), 2, 2);
    let err = assert_db_layout(dir.path()).expect_err("both must fail");
    let found = violations(&err);
    assert_eq!(found.len(), 2, "{found:?}");
}
