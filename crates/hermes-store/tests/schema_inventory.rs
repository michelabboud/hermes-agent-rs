//! SCHEMA35 fresh-open inventory goldens.
//!
//! Every test opens only a throwaway database inside a `tempfile::TempDir`.
//! No path under any real or Python profile home is ever touched.
//!
//! The golden list below is the full `sqlite_master` inventory (type, name)
//! of a fresh Python store after `_init_schema`'s fresh path, captured from
//! the Python DDL constants rendered with `HERMES_HOME` pointed at a temp
//! directory. It must stay in lockstep with `crate::schema`.

use hermes_store::StoreHolder;
use hermes_store::schema::SCHEMA_VERSION;
use std::collections::BTreeSet;
use std::path::PathBuf;

const EXPECTED_INVENTORY: &[(&str, &str)] = &[
    ("index", "idx_async_delegations_delivery"),
    ("index", "idx_compression_locks_expires"),
    ("index", "idx_messages_active_null"),
    ("index", "idx_messages_assistant_calls_by_session"),
    ("index", "idx_messages_display_backfill"),
    ("index", "idx_messages_display_identity"),
    ("index", "idx_messages_display_page"),
    ("index", "idx_messages_platform_msg_id"),
    ("index", "idx_messages_session"),
    ("index", "idx_messages_session_active"),
    ("index", "idx_messages_session_id"),
    ("index", "idx_messages_session_uid"),
    ("index", "idx_session_admissions_cron_request"),
    ("index", "idx_session_model_usage_model"),
    ("index", "idx_session_model_usage_session"),
    ("index", "idx_session_turn_leases_expires"),
    ("index", "idx_sessions_effective_activity"),
    ("index", "idx_sessions_gateway_peer"),
    ("index", "idx_sessions_handoff_state"),
    ("index", "idx_sessions_local_created_started"),
    ("index", "idx_sessions_model_config_key_live"),
    ("index", "idx_sessions_parent"),
    ("index", "idx_sessions_project_id"),
    ("index", "idx_sessions_session_key"),
    ("index", "idx_sessions_source"),
    ("index", "idx_sessions_source_id"),
    ("index", "idx_sessions_started"),
    ("index", "idx_sessions_system_prompt_hash"),
    ("index", "idx_sessions_title_unique"),
    ("index", "idx_sessions_tool_names"),
    ("index", "idx_state_meta_local_lineage"),
    ("index", "idx_state_meta_local_policy_target"),
    ("index", "idx_state_meta_local_target"),
    ("index", "idx_worker_executions_session_status"),
    ("index", "session_admissions_pending"),
    ("index", "sqlite_autoindex_async_delegations_1"),
    ("index", "sqlite_autoindex_compression_locks_1"),
    ("index", "sqlite_autoindex_conversation_generations_1"),
    ("index", "sqlite_autoindex_gateway_heartbeats_1"),
    ("index", "sqlite_autoindex_gateway_hygiene_state_1"),
    ("index", "sqlite_autoindex_gateway_routing_1"),
    ("index", "sqlite_autoindex_resumable_subagents_1"),
    ("index", "sqlite_autoindex_session_admissions_1"),
    ("index", "sqlite_autoindex_session_admissions_2"),
    ("index", "sqlite_autoindex_session_model_usage_1"),
    ("index", "sqlite_autoindex_session_turn_leases_1"),
    ("index", "sqlite_autoindex_sessions_1"),
    ("index", "sqlite_autoindex_state_meta_1"),
    ("index", "sqlite_autoindex_system_prompts_1"),
    ("index", "sqlite_autoindex_worker_executions_1"),
    ("index", "sqlite_autoindex_worker_receipts_1"),
    ("table", "async_delegations"),
    ("table", "compression_locks"),
    ("table", "conversation_generations"),
    ("table", "gateway_heartbeats"),
    ("table", "gateway_hygiene_state"),
    ("table", "gateway_routing"),
    ("table", "messages"),
    ("table", "messages_fts"),
    ("table", "messages_fts_config"),
    ("table", "messages_fts_data"),
    ("table", "messages_fts_docsize"),
    ("table", "messages_fts_idx"),
    ("table", "messages_fts_trigram"),
    ("table", "messages_fts_trigram_config"),
    ("table", "messages_fts_trigram_data"),
    ("table", "messages_fts_trigram_docsize"),
    ("table", "messages_fts_trigram_idx"),
    ("table", "resumable_subagents"),
    ("table", "runtime_epoch"),
    ("table", "schema_version"),
    ("table", "session_admissions"),
    ("table", "session_model_usage"),
    ("table", "session_turn_leases"),
    ("table", "sessions"),
    ("table", "sqlite_sequence"),
    ("table", "state_meta"),
    ("table", "system_prompts"),
    ("table", "worker_executions"),
    ("table", "worker_receipts"),
    ("trigger", "messages_display_identity_delete"),
    ("trigger", "messages_display_identity_update"),
    ("trigger", "messages_display_order_insert"),
    ("trigger", "messages_display_revision_update"),
    ("trigger", "messages_display_visibility_update"),
    ("trigger", "messages_fts_delete"),
    ("trigger", "messages_fts_insert"),
    ("trigger", "messages_fts_trigram_delete"),
    ("trigger", "messages_fts_trigram_insert"),
    ("trigger", "messages_fts_trigram_update"),
    ("trigger", "messages_fts_update"),
    ("trigger", "messages_message_uid_insert"),
    ("trigger", "messages_transcript_revision_update"),
    ("trigger", "sessions_list_revision_delete"),
    ("trigger", "sessions_list_revision_insert"),
    ("trigger", "sessions_list_revision_update"),
    ("trigger", "sessions_runtime_ledger_delete_guard"),
    ("view", "messages_fts_src"),
    ("view", "messages_fts_trigram_src"),
];

fn throwaway_db_path() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::TempDir::new().expect("tempdir");
    // Deliberately a plain throwaway name: never any profile-home path.
    let path = dir.path().join("state.db");
    assert!(
        !path
            .components()
            .any(|c| c.as_os_str().to_string_lossy().contains(".hermes")),
        "tests must never open a .hermes path"
    );
    (dir, path)
}

fn inventory(holder: &StoreHolder) -> BTreeSet<(String, String)> {
    holder
        .with_connection(|conn| {
            let mut stmt =
                conn.prepare("SELECT type, name FROM sqlite_master ORDER BY type, name")?;
            let rows = stmt.query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?;
            let mut out = BTreeSet::new();
            for row in rows {
                out.insert(row?);
            }
            Ok(out)
        })
        .expect("inventory query")
}

fn expected() -> BTreeSet<(String, String)> {
    EXPECTED_INVENTORY
        .iter()
        .map(|(t, n)| (t.to_string(), n.to_string()))
        .collect()
}

#[test]
fn fresh_open_matches_golden_inventory() {
    let (_dir, path) = throwaway_db_path();
    let holder = StoreHolder::open_own_db(&path).expect("open fresh store");
    assert_eq!(inventory(&holder), expected());
    assert_eq!(holder.schema_version().unwrap(), SCHEMA_VERSION);
}

#[test]
fn reopen_is_idempotent() {
    let (_dir, path) = throwaway_db_path();
    {
        let holder = StoreHolder::open_own_db(&path).expect("first open");
        assert_eq!(inventory(&holder), expected());
    }
    let holder = StoreHolder::open_own_db(&path).expect("reopen");
    assert_eq!(inventory(&holder), expected());
    assert_eq!(holder.schema_version().unwrap(), SCHEMA_VERSION);
    let fts_stamp: String = holder
        .with_connection(|conn| {
            Ok(conn.query_row(
                "SELECT value FROM state_meta WHERE key = 'fts_storage_version'",
                [],
                |row| row.get(0),
            )?)
        })
        .expect("fts stamp");
    assert_eq!(fts_stamp, "3");
}

#[test]
fn fts_objects_exist() {
    let (_dir, path) = throwaway_db_path();
    let holder = StoreHolder::open_own_db(&path).expect("open fresh store");
    let inv = inventory(&holder);
    for name in [
        "messages_fts",
        "messages_fts_trigram",
        "messages_fts_src",
        "messages_fts_trigram_src",
    ] {
        assert!(
            inv.iter().any(|(_, n)| n == name),
            "missing FTS object {name}"
        );
    }
    for trigger in [
        "messages_fts_insert",
        "messages_fts_delete",
        "messages_fts_update",
        "messages_fts_trigram_insert",
        "messages_fts_trigram_delete",
        "messages_fts_trigram_update",
    ] {
        assert!(
            inv.iter().any(|(t, n)| t == "trigger" && n == trigger),
            "missing FTS trigger {trigger}"
        );
    }
}

#[test]
fn writer_pragmas_are_wal_fk_busy() {
    let (_dir, path) = throwaway_db_path();
    let holder = StoreHolder::open_own_db(&path).expect("open fresh store");
    holder
        .with_connection(|conn| {
            let mode: String = conn.query_row("PRAGMA journal_mode", [], |r| r.get(0))?;
            assert_eq!(mode, "wal");
            let fk: i64 = conn.query_row("PRAGMA foreign_keys", [], |r| r.get(0))?;
            assert_eq!(fk, 1);
            let busy: i64 = conn.query_row("PRAGMA busy_timeout", [], |r| r.get(0))?;
            assert_eq!(busy, 1000);
            Ok(())
        })
        .unwrap();
}

#[test]
fn refuses_python_live_default_db_path() {
    let path = PathBuf::from("/home/tester/.hermes/state.db");
    let err = match StoreHolder::open_own_db(&path) {
        Ok(_) => panic!("must refuse Python live DB"),
        Err(e) => e,
    };
    assert!(
        err.to_string().contains("Python live database"),
        "unexpected error: {err}"
    );
    assert!(!path.exists(), "guard must fire before creating anything");
}
