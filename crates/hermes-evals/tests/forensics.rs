//! Forensics tests over throwaway tempdir databases built with
//! rusqlite in-test. Read-only proof: FNV-1a hash of the snapshot
//! bytes before/after, plus absence of SQLite sidecar files.

use std::path::{Path, PathBuf};

use hermes_evals::{ForensicsError, copy_snapshot, extract_forensics, validate_snapshot_path};
use rusqlite::Connection;

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn file_hash(path: &Path) -> u64 {
    fnv1a(&std::fs::read(path).unwrap())
}

/// Build a snapshot DB with the full optional-column shape.
fn build_full_db(path: &Path) {
    let conn = Connection::open(path).unwrap();
    conn.execute_batch(
        "CREATE TABLE sessions (
             id TEXT PRIMARY KEY, source TEXT, started_at REAL,
             parent_session_id TEXT
         );
         CREATE TABLE messages (session_id TEXT, role TEXT);",
    )
    .unwrap();
    conn.execute("INSERT INTO sessions VALUES ('s1', 'cli', 10.0, NULL)", [])
        .unwrap();
    conn.execute(
        "INSERT INTO sessions VALUES ('s2', 'subagent', 20.0, 's1')",
        [],
    )
    .unwrap();
    conn.execute("INSERT INTO sessions VALUES ('s3', 'cli', 30.0, NULL)", [])
        .unwrap();
    for (session_id, role) in [
        ("s1", Some("user")),
        ("s1", Some("user")),
        ("s1", Some("assistant")),
        ("s1", Some("tool")),
        ("s2", Some("user")),
        ("s2", None),
        ("ghost", Some("user")),
        ("ghost", Some("assistant")),
    ] {
        conn.execute(
            "INSERT INTO messages VALUES (?1, ?2)",
            rusqlite::params![session_id, role],
        )
        .unwrap();
    }
    drop(conn);
}

#[test]
fn extract_counts_histograms_and_proves_read_only() {
    let work = tempfile::tempdir().unwrap();
    let snap_dir = work.path().join("snap");
    std::fs::create_dir_all(&snap_dir).unwrap();
    let db_path = snap_dir.join("state.db");
    build_full_db(&db_path);

    // The builder must leave no sidecars behind (default journal).
    for suffix in ["-wal", "-shm", "-journal"] {
        assert!(!snap_dir.join(format!("state.db{suffix}")).exists());
    }
    let before = file_hash(&db_path);

    let report = extract_forensics(&db_path, work.path()).unwrap();
    assert_eq!(report.snapshot_file_name, "state.db");
    assert_eq!(report.total_sessions, 3);
    assert_eq!(report.total_messages, 8);
    assert_eq!(report.orphan_messages, 2);
    assert_eq!(report.sessions.len(), 3);

    let s1 = &report.sessions[0];
    assert_eq!(s1.session_id, "s1");
    assert_eq!(s1.source.as_deref(), Some("cli"));
    assert_eq!(s1.started_at, Some(10.0));
    assert_eq!(s1.parent_session_id, None);
    assert_eq!(s1.message_count, 4);
    assert_eq!(s1.role_histogram.get("user"), Some(&2));
    assert_eq!(s1.role_histogram.get("assistant"), Some(&1));
    assert_eq!(s1.role_histogram.get("tool"), Some(&1));

    let s2 = &report.sessions[1];
    assert_eq!(s2.session_id, "s2");
    assert_eq!(s2.parent_session_id.as_deref(), Some("s1"));
    assert_eq!(s2.message_count, 2);
    assert_eq!(s2.role_histogram.get("user"), Some(&1));
    assert_eq!(s2.role_histogram.get("(null)"), Some(&1));

    let s3 = &report.sessions[2];
    assert_eq!(s3.session_id, "s3");
    assert_eq!(s3.message_count, 0);
    assert!(s3.role_histogram.is_empty());

    // Read-only proof: bytes unchanged, no sidecars created.
    assert_eq!(file_hash(&db_path), before);
    for suffix in ["-wal", "-shm", "-journal"] {
        assert!(
            !snap_dir.join(format!("state.db{suffix}")).exists(),
            "sidecar {suffix} created by read-only open"
        );
    }
}

#[test]
fn minimal_schema_without_optional_columns_works() {
    let work = tempfile::tempdir().unwrap();
    let db_path = work.path().join("snap.db");
    let conn = Connection::open(&db_path).unwrap();
    conn.execute_batch(
        "CREATE TABLE sessions (id TEXT PRIMARY KEY);
         CREATE TABLE messages (session_id TEXT, role TEXT);
         INSERT INTO sessions VALUES ('only');
         INSERT INTO messages VALUES ('only', 'user');",
    )
    .unwrap();
    drop(conn);

    let report = extract_forensics(&db_path, work.path()).unwrap();
    assert_eq!(report.total_sessions, 1);
    assert_eq!(report.total_messages, 1);
    assert_eq!(report.sessions[0].source, None);
    assert_eq!(report.sessions[0].started_at, None);
    assert_eq!(report.sessions[0].message_count, 1);
}

#[test]
fn refuses_live_profile_paths() {
    let work = tempfile::tempdir().unwrap();
    let hermes = work.path().join(".hermes");
    std::fs::create_dir_all(&hermes).unwrap();
    let live = hermes.join("state.db");
    std::fs::write(&live, b"").unwrap();
    assert!(matches!(
        validate_snapshot_path(&live, work.path()),
        Err(ForensicsError::LiveProfileDatabase { .. })
    ));

    let profile = hermes.join("profiles").join("coder");
    std::fs::create_dir_all(&profile).unwrap();
    let live_profile = profile.join("state.db");
    std::fs::write(&live_profile, b"").unwrap();
    assert!(matches!(
        validate_snapshot_path(&live_profile, work.path()),
        Err(ForensicsError::LiveProfileDatabase { .. })
    ));

    let other = hermes.join("other.db");
    std::fs::write(&other, b"").unwrap();
    assert!(matches!(
        validate_snapshot_path(&other, work.path()),
        Err(ForensicsError::InsideProfileHome { .. })
    ));

    // extract_forensics applies the same refusal.
    assert!(matches!(
        extract_forensics(&live, work.path()),
        Err(ForensicsError::LiveProfileDatabase { .. })
    ));
}

#[test]
fn refuses_outside_work_dir() {
    let work = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let db_path: PathBuf = outside.path().join("snap.db");
    build_full_db(&db_path);
    assert!(matches!(
        validate_snapshot_path(&db_path, work.path()),
        Err(ForensicsError::OutsideWorkDir { .. })
    ));
    assert!(matches!(
        extract_forensics(&db_path, work.path()),
        Err(ForensicsError::OutsideWorkDir { .. })
    ));
}

#[cfg(unix)]
#[test]
fn refuses_symlink_escaping_work_dir() {
    let work = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let target = outside.path().join("snap.db");
    build_full_db(&target);
    let link = work.path().join("link.db");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    assert!(matches!(
        validate_snapshot_path(&link, work.path()),
        Err(ForensicsError::OutsideWorkDir { .. })
    ));
}

#[test]
fn missing_schema_and_garbage_files_error_without_panicking() {
    let work = tempfile::tempdir().unwrap();

    let partial = work.path().join("partial.db");
    let conn = Connection::open(&partial).unwrap();
    conn.execute_batch("CREATE TABLE sessions (id TEXT PRIMARY KEY);")
        .unwrap();
    drop(conn);
    match extract_forensics(&partial, work.path()) {
        Err(ForensicsError::MissingSchema { missing }) => {
            assert!(missing.iter().any(|m| m == "messages"), "{missing:?}");
        }
        other => panic!("expected MissingSchema, got {other:?}"),
    }

    let garbage = work.path().join("garbage.db");
    std::fs::write(&garbage, b"this is not a sqlite database at all").unwrap();
    let result = extract_forensics(&garbage, work.path());
    assert!(
        matches!(
            result,
            Err(ForensicsError::Sqlite(_)) | Err(ForensicsError::MissingSchema { .. })
        ),
        "got {result:?}"
    );

    let absent = work.path().join("absent.db");
    assert!(matches!(
        validate_snapshot_path(&absent, work.path()),
        Err(ForensicsError::NotFound { .. })
    ));
}

#[test]
fn copy_snapshot_copies_bytes_into_work_dir() {
    let source_dir = tempfile::tempdir().unwrap();
    let source = source_dir.path().join("source.db");
    build_full_db(&source);
    let source_before = file_hash(&source);

    let work = tempfile::tempdir().unwrap();
    let dest = copy_snapshot(&source, work.path(), "snapshot-copy.db").unwrap();
    assert_eq!(dest.file_name().unwrap(), "snapshot-copy.db");
    assert!(dest.starts_with(work.path()));
    // The source file is untouched (plain copy; never SQLite-opened).
    assert_eq!(file_hash(&source), source_before);

    let report = extract_forensics(&dest, work.path()).unwrap();
    assert_eq!(report.total_sessions, 3);
    assert_eq!(report.total_messages, 8);
}

#[test]
fn copy_snapshot_refusals() {
    let source_dir = tempfile::tempdir().unwrap();
    let source = source_dir.path().join("source.db");
    build_full_db(&source);
    let work = tempfile::tempdir().unwrap();

    assert!(matches!(
        copy_snapshot(&source, work.path(), "../evil.db"),
        Err(ForensicsError::InvalidDestName { .. })
    ));
    assert!(matches!(
        copy_snapshot(&source, work.path(), "nested/evil.db"),
        Err(ForensicsError::InvalidDestName { .. })
    ));
    assert!(matches!(
        copy_snapshot(&source, work.path(), ""),
        Err(ForensicsError::InvalidDestName { .. })
    ));

    // Work dir inside a .hermes home is refused.
    let hermes_work = work.path().join(".hermes").join("work");
    assert!(matches!(
        copy_snapshot(&source, &hermes_work, "snap.db"),
        Err(ForensicsError::InsideProfileHome { .. })
    ));

    // Same-path copy is refused.
    let dest = copy_snapshot(&source, work.path(), "snap.db").unwrap();
    assert!(matches!(
        copy_snapshot(&dest, work.path(), "snap.db"),
        Err(ForensicsError::SamePath { .. })
    ));
}
