//! Wave 4 store-portability tests (`W4-G`): snapshot export/import,
//! the retired-session fence, the schema-version gate, the
//! writer-lease export guard, and Claude Code / Codex foreign
//! import.
//!
//! Every database opened here is a throwaway file inside a
//! `tempfile::TempDir` (named `state.db` for the owned store under
//! test, `snapshot.db` / `subtree.db` for export targets — never a
//! sibling component's database name except in the refusal test,
//! where the named path is asserted refused *before* any access and
//! no file is created). Foreign fixtures are JSONL text, never
//! SQLite.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc;

use hermes_contracts::{AppendMessagesRequest, EnsureSessionRequest, MessageRecord, SessionId};
use hermes_store::StoreHolder;
use hermes_store::portability::{
    PortabilityError, acquire_writer_lease, export_snapshot, export_subtree,
    import_foreign_session, import_snapshot, parse_claude_session_str, parse_codex_session_str,
    parse_foreign_file, parse_iso8601_epoch,
};
use hermes_store::repo::{MessageRepo, SessionRepo};

fn db_in(dir: &Path, name: &str) -> PathBuf {
    let path = dir.join(name);
    assert!(
        !path
            .components()
            .any(|c| c.as_os_str().to_string_lossy().contains(".hermes")),
        "tests must never open a .hermes path"
    );
    path
}

fn ensure(holder: &StoreHolder, id: &str, source: &str, parent: Option<&str>) {
    holder
        .ensure_session(&EnsureSessionRequest {
            session_id: SessionId::new(id),
            source: source.to_owned(),
            parent_session_id: parent.map(SessionId::new),
            model: None,
            user_id: None,
            session_key: None,
        })
        .expect("ensure session");
}

fn append(holder: &StoreHolder, session_id: &str, messages: Vec<MessageRecord>) {
    holder
        .append_messages(&AppendMessagesRequest {
            session_id: SessionId::new(session_id),
            messages,
        })
        .expect("append messages");
}

fn msg(role: &str, content: &str, timestamp: f64) -> MessageRecord {
    MessageRecord {
        role: role.to_owned(),
        content: Some(content.to_owned()),
        tool_name: None,
        tool_calls: None,
        tool_call_id: None,
        timestamp,
        message_uid: None,
    }
}

/// Logical message tuples (role, content, timestamp) in transcript
/// order — the roundtrip-equality surface.
fn message_tuples(holder: &StoreHolder, session_id: &str) -> Vec<(String, String, f64)> {
    holder
        .load_messages(&SessionId::new(session_id))
        .expect("load messages")
        .iter()
        .map(|m| {
            (
                m.role.clone(),
                m.content.clone().unwrap_or_default(),
                m.timestamp,
            )
        })
        .collect()
}

/// FNV-1a hash of a file's bytes (plus the bytes themselves in
/// assertions): the atomicity proof compares the destination file
/// byte-for-byte across a refused import.
fn file_hash(path: &Path) -> (u64, Vec<u8>) {
    let bytes = fs::read(path).expect("read db file");
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in &bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (hash, bytes)
}

fn checkpoint(holder: &StoreHolder) {
    holder
        .with_connection(|conn| {
            conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)")?;
            Ok(())
        })
        .expect("checkpoint");
}

#[test]
fn whole_snapshot_export_import_roundtrip_equality() {
    let dir_a = tempfile::TempDir::new().expect("tempdir");
    let holder_a = StoreHolder::open_own_db(&db_in(dir_a.path(), "state.db")).expect("open a");
    ensure(&holder_a, "root-1", "cli", None);
    ensure(&holder_a, "child-1", "cli", Some("root-1"));
    append(
        &holder_a,
        "root-1",
        vec![
            msg("user", "hello", 1_700_000_000.5),
            msg("assistant", "hi there", 1_700_000_001.5),
        ],
    );
    append(
        &holder_a,
        "child-1",
        vec![msg("user", "branch question", 1_700_000_002.5)],
    );

    let snapshot = db_in(dir_a.path(), "snapshot.db");
    let report = export_snapshot(&holder_a, &snapshot).expect("export snapshot");
    assert_eq!(report.session_count, 2);
    assert_eq!(report.message_count, 3);
    assert_eq!(report.schema_version, 35);

    let dir_b = tempfile::TempDir::new().expect("tempdir");
    let holder_b = StoreHolder::open_own_db(&db_in(dir_b.path(), "state.db")).expect("open b");
    let imported = import_snapshot(&holder_b, &snapshot).expect("import snapshot");
    assert_eq!(imported.imported_sessions, 2);
    assert_eq!(imported.imported_messages, 3);
    assert_eq!(imported.skipped_sessions, 0);
    assert_eq!(imported.detached, 0);

    let child = holder_b
        .load_session(&SessionId::new("child-1"))
        .expect("load child")
        .expect("child exists in b");
    assert_eq!(child.parent_session_id, Some(SessionId::new("root-1")));
    assert_eq!(
        message_tuples(&holder_b, "root-1"),
        message_tuples(&holder_a, "root-1")
    );
    assert_eq!(
        message_tuples(&holder_b, "child-1"),
        message_tuples(&holder_a, "child-1")
    );

    // Re-importing the same snapshot skips everything already present.
    let again = import_snapshot(&holder_b, &snapshot).expect("re-import");
    assert_eq!(again.imported_sessions, 0);
    assert_eq!(again.skipped_sessions, 2);
    assert_eq!(message_tuples(&holder_b, "root-1").len(), 2);
}

#[test]
fn subtree_export_contains_only_the_subtree() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let holder = StoreHolder::open_own_db(&db_in(dir.path(), "state.db")).expect("open");
    ensure(&holder, "root", "cli", None);
    ensure(&holder, "child", "cli", Some("root"));
    ensure(&holder, "grandchild", "cli", Some("child"));
    ensure(&holder, "unrelated", "cli", None);
    append(&holder, "child", vec![msg("user", "in subtree", 42.0)]);
    append(
        &holder,
        "unrelated",
        vec![msg("user", "not exported", 43.0)],
    );

    let out = db_in(dir.path(), "subtree.db");
    let report = export_subtree(&holder, &SessionId::new("root"), &out).expect("export subtree");
    assert_eq!(report.session_count, 3);
    assert_eq!(report.message_count, 1);

    let exported = StoreHolder::open_own_db(&out).expect("open subtree export");
    for present in ["root", "child", "grandchild"] {
        assert!(
            exported
                .load_session(&SessionId::new(present))
                .expect("load")
                .is_some(),
            "{present} must be in the subtree export"
        );
    }
    assert!(
        exported
            .load_session(&SessionId::new("unrelated"))
            .expect("load")
            .is_none(),
        "unrelated session must not be exported"
    );
    assert_eq!(
        message_tuples(&exported, "child"),
        message_tuples(&holder, "child")
    );

    // Missing root refuses without creating the output.
    let missing_out = db_in(dir.path(), "missing.db");
    let err = export_subtree(&holder, &SessionId::new("nope"), &missing_out)
        .expect_err("missing root must refuse");
    assert!(
        matches!(err, PortabilityError::SessionNotFound { .. }),
        "{err:?}"
    );
    assert!(!missing_out.exists());
}

#[test]
fn forced_failure_import_rolls_back_byte_identical() {
    // Source snapshot carrying an orphaned message (session_id with
    // no sessions row): its foreign key fails mid-transaction, after
    // the session row has already inserted — only a real rollback
    // keeps the destination byte-identical.
    let dir_src = tempfile::TempDir::new().expect("tempdir");
    let src_path = db_in(dir_src.path(), "snapshot.db");
    let source = StoreHolder::open_own_db(&src_path).expect("open source");
    ensure(&source, "real-1", "cli", None);
    append(&source, "real-1", vec![msg("user", "real message", 10.0)]);
    source
        .with_connection(|conn| {
            conn.execute_batch(
                "PRAGMA foreign_keys=OFF;\
                 INSERT INTO messages (session_id, role, content, timestamp) \
                 VALUES ('no-such-session', 'user', 'orphan', 11.0);\
                 PRAGMA foreign_keys=ON;",
            )?;
            Ok(())
        })
        .expect("craft orphaned source");
    drop(source);

    let dir_dst = tempfile::TempDir::new().expect("tempdir");
    let dst_path = db_in(dir_dst.path(), "state.db");
    let dest = StoreHolder::open_own_db(&dst_path).expect("open dest");
    ensure(&dest, "dest-1", "cli", None);
    append(&dest, "dest-1", vec![msg("user", "mine", 1.0)]);
    checkpoint(&dest);
    let (hash_before, bytes_before) = file_hash(&dst_path);

    let err = import_snapshot(&dest, &src_path).expect_err("orphan import must fail");
    assert!(
        matches!(err, PortabilityError::Store(_)),
        "expected store failure, got {err:?}"
    );

    let (hash_after, bytes_after) = file_hash(&dst_path);
    assert_eq!(
        hash_before, hash_after,
        "dest hash changed across failed import"
    );
    assert_eq!(
        bytes_before, bytes_after,
        "dest bytes changed across failed import"
    );
    assert!(
        dest.load_session(&SessionId::new("real-1"))
            .expect("load")
            .is_none(),
        "rolled-back session must not be visible"
    );
    assert_eq!(message_tuples(&dest, "dest-1").len(), 1);
}

#[test]
fn retired_session_fence_refuses_whole_import() {
    let dir_src = tempfile::TempDir::new().expect("tempdir");
    let src_path = db_in(dir_src.path(), "snapshot.db");
    let source = StoreHolder::open_own_db(&src_path).expect("open source");
    ensure(&source, "ghost-1", "cli", None);
    append(&source, "ghost-1", vec![msg("user", "was deleted", 5.0)]);
    drop(source);

    let dir_dst = tempfile::TempDir::new().expect("tempdir");
    let dst_path = db_in(dir_dst.path(), "state.db");
    let dest = StoreHolder::open_own_db(&dst_path).expect("open dest");
    dest.with_connection(|conn| {
        conn.execute(
            "INSERT INTO state_meta (key, value) VALUES (?1, '1')",
            ["gateway.retired_session.v1.ghost-1"],
        )?;
        Ok(())
    })
    .expect("retire ghost-1");
    checkpoint(&dest);
    let (hash_before, _) = file_hash(&dst_path);

    let err = import_snapshot(&dest, &src_path).expect_err("retired import must refuse");
    match err {
        PortabilityError::RetiredSession { session_id } => {
            assert_eq!(session_id, "ghost-1");
        }
        other => panic!("expected RetiredSession, got {other:?}"),
    }
    let (hash_after, _) = file_hash(&dst_path);
    assert_eq!(hash_before, hash_after);
    assert!(
        dest.load_session(&SessionId::new("ghost-1"))
            .expect("load")
            .is_none()
    );
}

#[test]
fn schema_version_gate_refuses_newer_dbs() {
    let dir_src = tempfile::TempDir::new().expect("tempdir");
    let src_path = db_in(dir_src.path(), "snapshot.db");
    let source = StoreHolder::open_own_db(&src_path).expect("open source");
    ensure(&source, "future-1", "cli", None);
    source
        .with_connection(|conn| {
            conn.execute("UPDATE schema_version SET version = 999", [])?;
            Ok(())
        })
        .expect("tamper schema version");
    drop(source);

    let dir_dst = tempfile::TempDir::new().expect("tempdir");
    let dest = StoreHolder::open_own_db(&db_in(dir_dst.path(), "state.db")).expect("open dest");
    let err = import_snapshot(&dest, &src_path).expect_err("newer schema must refuse");
    match err {
        PortabilityError::UnsupportedSchemaVersion { found, supported } => {
            assert_eq!(found, 999);
            assert_eq!(supported, hermes_store::schema::SCHEMA_VERSION);
        }
        other => panic!("expected UnsupportedSchemaVersion, got {other:?}"),
    }
    assert!(
        dest.load_session(&SessionId::new("future-1"))
            .expect("load")
            .is_none()
    );
}

#[test]
fn import_skips_existing_and_detaches_missing_parents() {
    let dir_src = tempfile::TempDir::new().expect("tempdir");
    let src_path = db_in(dir_src.path(), "snapshot.db");
    let source = StoreHolder::open_own_db(&src_path).expect("open source");
    ensure(&source, "parent-p", "cli", None);
    ensure(&source, "child-c", "cli", Some("parent-p"));
    ensure(&source, "orphan-x", "cli", None);
    // Craft the dangling parent edge directly (the ensure verb
    // rightly refuses a missing parent); the snapshot under test is
    // a store whose parent row is absent.
    source
        .with_connection(|conn| {
            conn.execute_batch(
                "PRAGMA foreign_keys=OFF;\
                 UPDATE sessions SET parent_session_id = 'missing-parent' WHERE id = 'orphan-x';\
                 PRAGMA foreign_keys=ON;",
            )?;
            Ok(())
        })
        .expect("craft dangling parent");
    append(&source, "child-c", vec![msg("user", "child words", 7.0)]);
    drop(source);

    let dir_dst = tempfile::TempDir::new().expect("tempdir");
    let dest = StoreHolder::open_own_db(&db_in(dir_dst.path(), "state.db")).expect("open dest");
    ensure(&dest, "parent-p", "cli", None);

    let report = import_snapshot(&dest, &src_path).expect("merge import");
    assert_eq!(report.skipped_ids, ["parent-p"]);
    assert_eq!(report.imported_sessions, 2);
    assert_eq!(report.detached, 1);
    let child = dest
        .load_session(&SessionId::new("child-c"))
        .expect("load child")
        .expect("child imported");
    assert_eq!(child.parent_session_id, Some(SessionId::new("parent-p")));
    let orphan = dest
        .load_session(&SessionId::new("orphan-x"))
        .expect("load orphan")
        .expect("orphan imported detached");
    assert_eq!(orphan.parent_session_id, None);
    assert_eq!(message_tuples(&dest, "child-c").len(), 1);
}

#[test]
fn writer_lease_guard_blocks_export_until_released() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let db_path = db_in(dir.path(), "state.db");
    let holder = StoreHolder::open_own_db(&db_path).expect("open");
    ensure(&holder, "s-1", "cli", None);
    let out = db_in(dir.path(), "snapshot.db");

    let (held_tx, held_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let lease_path = db_path.clone();
    let worker = std::thread::spawn(move || {
        let _lease = acquire_writer_lease(&lease_path);
        held_tx.send(()).expect("signal lease held");
        release_rx.recv().expect("wait for release");
    });
    held_rx.recv().expect("lease held signal");

    let err = export_snapshot(&holder, &out).expect_err("export must refuse under lease");
    assert!(
        matches!(err, PortabilityError::WriterLeaseHeld { .. }),
        "expected WriterLeaseHeld, got {err:?}"
    );
    assert!(!out.exists(), "refused export must not publish a file");

    release_tx.send(()).expect("signal release");
    worker.join().expect("lease worker");

    let report = export_snapshot(&holder, &out).expect("export after lease release");
    assert_eq!(report.session_count, 1);
    assert!(out.exists());
}

#[test]
fn refused_paths_never_touch_other_component_dbs() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let holder = StoreHolder::open_own_db(&db_in(dir.path(), "state.db")).expect("open");
    ensure(&holder, "s-1", "cli", None);

    for name in ["credentials.db", "cron.db", "metrics.db"] {
        let out = db_in(dir.path(), name);
        let err = export_snapshot(&holder, &out).expect_err("foreign db name must refuse");
        assert!(
            matches!(err, PortabilityError::RefusedPath { .. }),
            "{name} export: {err:?}"
        );
        assert!(!out.exists(), "{name} must not be created");

        let src = db_in(dir.path(), name);
        let err = import_snapshot(&holder, &src).expect_err("foreign db source must refuse");
        assert!(
            matches!(err, PortabilityError::RefusedPath { .. }),
            "{name} import: {err:?}"
        );
    }

    // Export onto the live database itself, and onto an existing file.
    let err = export_snapshot(&holder, holder.path()).expect_err("self-export must refuse");
    assert!(
        matches!(err, PortabilityError::RefusedPath { .. }),
        "{err:?}"
    );
    let existing = db_in(dir.path(), "already.db");
    fs::write(&existing, b"precious").expect("seed existing file");
    let err = export_snapshot(&holder, &existing).expect_err("existing output must refuse");
    assert!(
        matches!(err, PortabilityError::OutputExists { .. }),
        "{err:?}"
    );
    assert_eq!(fs::read(&existing).expect("read back"), b"precious");

    // Import from the live database itself, and a missing source.
    let err = import_snapshot(&holder, holder.path()).expect_err("self-import must refuse");
    assert!(
        matches!(err, PortabilityError::RefusedPath { .. }),
        "{err:?}"
    );
    let err = import_snapshot(&holder, &db_in(dir.path(), "absent.db"))
        .expect_err("missing source must refuse");
    assert!(
        matches!(err, PortabilityError::InvalidSnapshot { .. }),
        "{err:?}"
    );

    // Foreign file reads refuse other-component database names too.
    let err = parse_foreign_file("claude", &db_in(dir.path(), "credentials.db"))
        .expect_err("foreign read must refuse");
    assert!(
        matches!(err, PortabilityError::RefusedPath { .. }),
        "{err:?}"
    );
}

#[test]
fn iso8601_epoch_known_values() {
    assert_eq!(parse_iso8601_epoch("1970-01-01T00:00:00Z"), Some(0.0));
    assert_eq!(
        parse_iso8601_epoch("2000-01-01T00:00:00Z"),
        Some(946_684_800.0)
    );
    // Offset form denotes the same instant as the UTC form.
    assert_eq!(
        parse_iso8601_epoch("2026-01-01T11:00:00+01:00"),
        parse_iso8601_epoch("2026-01-01T10:00:00Z")
    );
    let base = parse_iso8601_epoch("2026-01-01T10:00:00Z").expect("base instant");
    let frac = parse_iso8601_epoch("2026-01-01T10:00:30.500Z").expect("fractional instant");
    assert!(((frac - base) - 30.5).abs() < 1e-9);
    assert_eq!(parse_iso8601_epoch("2026-13-01T00:00:00Z"), None);
    assert_eq!(parse_iso8601_epoch("not-a-date"), None);
    assert_eq!(parse_iso8601_epoch("2026-01-01"), None);
    assert_eq!(parse_iso8601_epoch(""), None);
}

const CLAUDE_FIXTURE: &str = concat!(
    "{\"type\":\"summary\",\"summary\":\"Fix the flaky test\",\"sessionId\":\"claude-abc\",\"cwd\":\"/work/proj\"}\n",
    "{\"type\":\"user\",\"sessionId\":\"claude-abc\",\"cwd\":\"/work/proj\",\"timestamp\":\"2026-01-01T10:00:00Z\",\"message\":{\"role\":\"user\",\"content\":\"hello there\"}}\n",
    "{\"type\":\"assistant\",\"sessionId\":\"claude-abc\",\"timestamp\":\"2026-01-01T10:00:30.500Z\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"text\",\"text\":\"hi\"},{\"type\":\"tool_use\",\"name\":\"Bash\"},{\"type\":\"thinking\",\"thinking\":\"secret\"},{\"type\":\"image\"}]}}\n",
    "{not json at all\n",
    "{\"type\":\"user\",\"isSidechain\":true,\"message\":{\"role\":\"user\",\"content\":\"sidechain noise\"}}\n",
    "{\"type\":\"user\",\"timestamp\":\"2026-01-01T10:01:00Z\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"<system-reminder>ignore me</system-reminder>\"}]}}\n",
    "[1,2,3]\n",
    "\n",
    "{\"type\":\"assistant\",\"timestamp\":\"2026-01-01T10:02:00+01:00\",\"message\":{\"role\":\"assistant\",\"content\":\"second reply\"}}\n",
);

#[test]
fn foreign_claude_fixture_mapping_and_malformed_accounting() {
    let parsed = parse_claude_session_str(CLAUDE_FIXTURE);
    assert_eq!(parsed.report.total_lines, 9);
    assert_eq!(parsed.report.blank_lines, 1);
    assert_eq!(parsed.report.malformed_line_numbers, [4, 7]);
    assert_eq!(parsed.report.meta_lines, 1);
    assert_eq!(parsed.report.wrapper_filtered_lines, 1);
    assert_eq!(parsed.report.non_turn_lines, 1); // the sidechain row
    assert_eq!(parsed.cwd.as_deref(), Some("/work/proj"));
    assert_eq!(parsed.foreign_session_id.as_deref(), Some("claude-abc"));
    assert_eq!(parsed.title_guess.as_deref(), Some("Fix the flaky test"));

    assert_eq!(parsed.turns.len(), 2);
    let user = &parsed.turns[0];
    assert_eq!(user.role, "user");
    assert_eq!(user.content, "hello there");
    let expected_user_ts = parse_iso8601_epoch("2026-01-01T10:00:00Z").expect("ts");
    assert_eq!(user.timestamp, Some(expected_user_ts));

    let assistant = &parsed.turns[1];
    assert_eq!(assistant.role, "assistant");
    // tool_use renders inline, thinking drops, image becomes a token;
    // the later same-role reply merges into this turn.
    assert_eq!(
        assistant.content,
        "hi\n\n[ran tool: Bash]\n\n[image]\n\nsecond reply"
    );
    let expected_asst_ts = parse_iso8601_epoch("2026-01-01T10:00:30.500Z").expect("ts");
    assert_eq!(assistant.timestamp, Some(expected_asst_ts));

    // Import maps into hermes messages with timestamps preserved,
    // and a re-import dedupes on provenance.
    let dir = tempfile::TempDir::new().expect("tempdir");
    let holder = StoreHolder::open_own_db(&db_in(dir.path(), "state.db")).expect("open");
    let outcome = import_foreign_session(&holder, &parsed).expect("foreign import");
    assert!(!outcome.already_imported);
    assert_eq!(outcome.imported_turns, 2);
    let stored = message_tuples(&holder, outcome.session_id.as_str());
    assert_eq!(
        stored,
        vec![
            (
                "user".to_string(),
                "hello there".to_string(),
                expected_user_ts
            ),
            (
                "assistant".to_string(),
                "hi\n\n[ran tool: Bash]\n\n[image]\n\nsecond reply".to_string(),
                expected_asst_ts,
            ),
        ]
    );
    let again = import_foreign_session(&holder, &parsed).expect("re-import dedupes");
    assert!(again.already_imported);
    assert_eq!(again.session_id, outcome.session_id);
    assert_eq!(
        message_tuples(&holder, outcome.session_id.as_str()).len(),
        2
    );
}

const CODEX_FIXTURE: &str = concat!(
    "{\"type\":\"session_meta\",\"timestamp\":\"2026-02-01T09:00:00Z\",\"payload\":{\"id\":\"codex-1\",\"cwd\":\"/work/codex\"}}\n",
    "{\"type\":\"response_item\",\"timestamp\":\"2026-02-01T09:00:05Z\",\"payload\":{\"type\":\"message\",\"role\":\"developer\",\"content\":[{\"type\":\"input_text\",\"text\":\"sys\"}]}}\n",
    "{\"type\":\"response_item\",\"timestamp\":\"2026-02-01T09:00:06Z\",\"payload\":{\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"first question\"}]}}\n",
    "{\"type\":\"response_item\",\"timestamp\":\"2026-02-01T09:00:07Z\",\"payload\":{\"type\":\"function_call\",\"name\":\"shell\",\"arguments\":\"{}\"}}\n",
    "{\"type\":\"response_item\",\"timestamp\":\"2026-02-01T09:00:08Z\",\"payload\":{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"the answer\"}]}}\n",
    "garbage{\n",
    "{\"type\":\"event_msg\",\"payload\":{\"type\":\"user_message\",\"message\":\"hi\"}}\n",
);

#[test]
fn foreign_codex_fixture_mapping_and_import() {
    let parsed = parse_codex_session_str(CODEX_FIXTURE);
    assert_eq!(parsed.report.total_lines, 7);
    assert_eq!(parsed.report.malformed_line_numbers, [6]);
    assert_eq!(parsed.report.meta_lines, 1);
    assert_eq!(parsed.report.non_turn_lines, 2); // developer payload + event_msg
    assert_eq!(parsed.cwd.as_deref(), Some("/work/codex"));
    assert_eq!(parsed.foreign_session_id.as_deref(), Some("codex-1"));
    assert_eq!(parsed.title_guess.as_deref(), Some("first question"));

    assert_eq!(parsed.turns.len(), 2);
    assert_eq!(parsed.turns[0].role, "user");
    assert_eq!(parsed.turns[0].content, "first question");
    assert_eq!(parsed.turns[1].role, "assistant");
    assert_eq!(parsed.turns[1].content, "[ran tool: shell]\n\nthe answer");

    let dir = tempfile::TempDir::new().expect("tempdir");
    let holder = StoreHolder::open_own_db(&db_in(dir.path(), "state.db")).expect("open");
    let outcome = import_foreign_session(&holder, &parsed).expect("codex import");
    assert_eq!(outcome.imported_turns, 2);
    let stored = message_tuples(&holder, outcome.session_id.as_str());
    assert_eq!(stored[0].0, "user");
    assert_eq!(stored[0].1, "first question");
    assert_eq!(
        stored[0].2,
        parse_iso8601_epoch("2026-02-01T09:00:06Z").expect("ts")
    );
    assert_eq!(stored[1].1, "[ran tool: shell]\n\nthe answer");
    // Provenance + source land on the session row.
    let (source, origin_json) = holder
        .with_connection(|conn| {
            Ok(conn.query_row(
                "SELECT source, origin_json FROM sessions WHERE id = ?1",
                [outcome.session_id.as_str()],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, Option<String>>(1)?)),
            )?)
        })
        .expect("read provenance");
    assert_eq!(source, "codex-cli");
    let origin = origin_json.expect("origin_json present");
    assert!(origin.contains("\"codex-cli\""), "{origin}");
    assert!(origin.contains("codex-1"), "{origin}");
}

#[test]
fn foreign_garbage_never_panics_and_empty_import_refuses() {
    for garbage in ["", "   \n\n", "{{{[[[", "\u{0}\u{1}\u{2}", "{\"unclosed\":"] {
        let claude = parse_claude_session_str(garbage);
        let codex = parse_codex_session_str(garbage);
        assert_eq!(claude.turns.len(), 0, "garbage {garbage:?} claude turns");
        assert_eq!(codex.turns.len(), 0, "garbage {garbage:?} codex turns");
    }
    // Deeply nested JSON exceeds serde_json's recursion limit and is
    // counted malformed rather than crashing the parser.
    let nested = "[".repeat(500) + &"]".repeat(500);
    let parsed = parse_claude_session_str(&nested);
    assert_eq!(parsed.report.malformed_line_numbers, [1]);
    assert!(parsed.turns.is_empty());

    let dir = tempfile::TempDir::new().expect("tempdir");
    let holder = StoreHolder::open_own_db(&db_in(dir.path(), "state.db")).expect("open");
    let empty = parse_codex_session_str("garbage{\n");
    let err = import_foreign_session(&holder, &empty).expect_err("no turns must refuse");
    assert!(
        matches!(err, PortabilityError::ForeignNoTurns { .. }),
        "{err:?}"
    );

    // File-based parse: missing file refuses typed; unknown source refuses typed.
    let err = parse_foreign_file("claude", &db_in(dir.path(), "absent.jsonl"))
        .expect_err("missing foreign file must refuse");
    assert!(
        matches!(err, PortabilityError::InvalidSnapshot { .. }),
        "{err:?}"
    );
    let err = parse_foreign_file("gemini", &db_in(dir.path(), "x.jsonl"))
        .expect_err("unknown source must refuse");
    assert!(
        matches!(err, PortabilityError::UnknownForeignSource { .. }),
        "{err:?}"
    );
}

#[test]
fn foreign_file_roundtrip_through_disk() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let fixture = db_in(dir.path(), "session.jsonl");
    fs::write(&fixture, CLAUDE_FIXTURE).expect("write fixture");
    let parsed = parse_foreign_file("claude", &fixture).expect("parse fixture file");
    assert_eq!(parsed.path.as_deref(), Some(fixture.as_path()));
    assert_eq!(parsed.turns.len(), 2);

    let holder = StoreHolder::open_own_db(&db_in(dir.path(), "state.db")).expect("open");
    let outcome = import_foreign_session(&holder, &parsed).expect("import from file");
    assert_eq!(outcome.imported_turns, 2);
    let again = import_foreign_session(&holder, &parsed).expect("dedupe from file");
    assert!(again.already_imported);
    assert_eq!(again.session_id, outcome.session_id);
}
