//! Wave 1 store-core tests (W1-A), ported from the Python
//! `tests/persistence_sqlite/conversation_store` subsets
//! (`test_append_messages_batch`, `test_session_messages`) and the
//! holder lock-patience behavior.
//!
//! Every test opens only a throwaway database inside a
//! `tempfile::TempDir`. No path under any real or Python profile home
//! is ever touched (the one `.hermes/state.db` path below is asserted
//! *refused before any filesystem access*, as in Wave 0).

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use hermes_contracts::{AppendMessagesRequest, EnsureSessionRequest, MessageRecord, SessionId};
// NOTE: `SessionPort` is deliberately not imported: its method names
// collide with the sync repo traits on `StoreHolder`. The async test
// reaches it through a fully qualified `dyn` type (trait-object
// methods need no trait import).
use hermes_store::repo::{LineageRepo, MessageRepo, SessionRepo};
use hermes_store::search::{MessageSearchFilter, SearchSort};
use hermes_store::{ReadOnlyStore, StoreError, StoreHolder};

fn throwaway_db_path() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let path = dir.path().join("state.db");
    assert!(
        !path
            .components()
            .any(|c| c.as_os_str().to_string_lossy().contains(".hermes")),
        "tests must never open a .hermes path"
    );
    (dir, path)
}

fn ensure(holder: &StoreHolder, id: &str, source: &str) -> hermes_store::StoreResult<bool> {
    Ok(holder
        .ensure_session(&EnsureSessionRequest {
            session_id: SessionId::new(id),
            source: source.to_owned(),
            parent_session_id: None,
            model: None,
            user_id: None,
            session_key: None,
        })?
        .created)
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

fn counters(holder: &StoreHolder, session_id: &str) -> (i64, i64) {
    holder
        .with_connection(|conn| {
            Ok(conn.query_row(
                "SELECT message_count, tool_call_count FROM sessions WHERE id = ?1",
                [session_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?)
        })
        .expect("counters")
}

/// Minimal poll loop for the sync-backed port (never pends), as in the
/// contracts crate's own tests.
fn block_on<F: std::future::Future>(future: F) -> F::Output {
    use std::task::{Context, Poll, Waker};
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut future = Box::pin(future);
    match future.as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("store SessionPort must never pend"),
    }
}

#[test]
fn create_append_load_roundtrip() {
    let (_dir, path) = throwaway_db_path();
    let holder = StoreHolder::open_own_db(&path).expect("open");
    assert!(
        ensure(&holder, "s1", "cli").expect("ensure"),
        "first ensure creates"
    );
    assert!(
        !ensure(&holder, "s1", "cli").expect("re-ensure"),
        "repeat ensure returns existing"
    );

    let mut assistant = msg("assistant", "let me check", 1_700_000_100.0);
    assistant.tool_calls = Some(serde_json::json!([{"id": "call_1", "name": "terminal"}]));
    let mut tool = msg("tool", "tool output", 1_700_000_101.0);
    tool.tool_name = Some("terminal".to_owned());
    tool.tool_call_id = Some("call_1".to_owned());
    let inserted = holder
        .append_messages(&AppendMessagesRequest {
            session_id: SessionId::new("s1"),
            messages: vec![msg("user", "question", 1_700_000_099.0), assistant, tool],
        })
        .expect("append batch");
    assert_eq!(inserted, 3);
    assert_eq!(counters(&holder, "s1"), (3, 1));

    let loaded = holder.load_messages(&SessionId::new("s1")).expect("load");
    assert_eq!(loaded.len(), 3);
    // Transcript order is insertion (id) order, never timestamp: the
    // out-of-order timestamps above still load in append order.
    assert_eq!(loaded[0].role, "user");
    assert_eq!(loaded[0].content.as_deref(), Some("question"));
    assert_eq!(loaded[0].timestamp, 1_700_000_099.0);
    assert_eq!(
        loaded[1].tool_calls,
        Some(serde_json::json!([{"id": "call_1", "name": "terminal"}]))
    );
    assert_eq!(loaded[2].tool_name.as_deref(), Some("terminal"));
    assert_eq!(loaded[2].tool_call_id.as_deref(), Some("call_1"));
    for record in &loaded {
        let uid = record.message_uid.as_deref().expect("store minted uid");
        assert_eq!(uid.len(), 32, "uid is uuid4 hex: {uid}");
        assert!(uid.chars().all(|c| c.is_ascii_hexdigit()));
    }
}

#[test]
fn ensure_keeps_existing_values() {
    let (_dir, path) = throwaway_db_path();
    let holder = StoreHolder::open_own_db(&path).expect("open");
    let sid = SessionId::new("s1");
    holder
        .ensure_session(&EnsureSessionRequest {
            session_id: sid.clone(),
            source: "cli".into(),
            parent_session_id: None,
            model: Some("m1".into()),
            user_id: None,
            session_key: None,
        })
        .expect("first ensure");
    // Python keep-existing upsert: a repeat never overwrites what an
    // earlier writer set, but NULLs fill.
    let again = holder
        .ensure_session(&EnsureSessionRequest {
            session_id: sid.clone(),
            source: "gateway".into(),
            parent_session_id: None,
            model: Some("m2".into()),
            user_id: Some("u1".into()),
            session_key: Some("key1".into()),
        })
        .expect("second ensure");
    assert!(!again.created);
    assert_eq!(again.source, "cli");
    let (model, user_id): (Option<String>, Option<String>) = holder
        .with_connection(|conn| {
            Ok(conn.query_row(
                "SELECT model, user_id FROM sessions WHERE id = 's1'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?)
        })
        .expect("stored row");
    assert_eq!(model.as_deref(), Some("m1"));
    assert_eq!(
        user_id.as_deref(),
        Some("u1"),
        "NULL user_id fills on repeat"
    );
    assert!(
        holder
            .load_session(&SessionId::new("missing"))
            .expect("load missing")
            .is_none()
    );
}

#[test]
fn batch_atomicity_on_bad_row() {
    let (_dir, path) = throwaway_db_path();
    let holder = StoreHolder::open_own_db(&path).expect("open");
    ensure(&holder, "s1", "cli").expect("ensure");

    let mut bad = msg("user", "boom", 1_700_000_001.0);
    bad.role = String::new();
    let err = holder
        .append_messages(&AppendMessagesRequest {
            session_id: SessionId::new("s1"),
            messages: vec![
                msg("user", "first", 1_700_000_000.0),
                bad,
                msg("assistant", "third", 1_700_000_002.0),
            ],
        })
        .expect_err("bad row must refuse the batch");
    assert!(
        err.to_string().contains("role must be non-empty"),
        "unexpected error: {err}"
    );
    assert!(
        holder
            .load_messages(&SessionId::new("s1"))
            .expect("load")
            .is_empty(),
        "atomic batch: nothing from a refused batch lands"
    );
    assert_eq!(counters(&holder, "s1"), (0, 0));

    // Empty batch is a no-op (even for a missing session, as in Python).
    assert_eq!(
        holder
            .append_messages(&AppendMessagesRequest {
                session_id: SessionId::new("ghost"),
                messages: vec![],
            })
            .expect("empty batch"),
        0
    );
    // A missing session refuses a non-empty batch typed as not-found.
    let err = holder
        .append_messages(&AppendMessagesRequest {
            session_id: SessionId::new("ghost"),
            messages: vec![msg("user", "hi", 1_700_000_000.0)],
        })
        .expect_err("missing session must refuse");
    assert!(
        err.to_string().contains("not found: session ghost"),
        "got: {err}"
    );
}

#[test]
fn compression_closed_session_refuses_append() {
    let (_dir, path) = throwaway_db_path();
    let holder = StoreHolder::open_own_db(&path).expect("open");
    ensure(&holder, "s1", "cli").expect("ensure");
    holder
        .with_connection(|conn| {
            conn.execute(
                "UPDATE sessions SET ended_at = 1.0, end_reason = 'compression' WHERE id = 's1'",
                [],
            )?;
            Ok(())
        })
        .expect("close by compression");

    let err = holder
        .append_messages(&AppendMessagesRequest {
            session_id: SessionId::new("s1"),
            messages: vec![msg("user", "hi", 1_700_000_000.0)],
        })
        .expect_err("compression-closed must refuse");
    assert!(
        matches!(err, StoreError::CompressionClosed { .. }),
        "expected CompressionClosed, got {err:?}"
    );
    assert!(
        holder
            .load_messages(&SessionId::new("s1"))
            .expect("load")
            .is_empty()
    );

    // At the async contract edge the same refusal classifies by its
    // compression_closed prefix, so the caller can adopt the tip or
    // divert the batch (Python CompressionClosed handling).
    let err = block_on(hermes_contracts::SessionPort::append_messages(
        &holder,
        AppendMessagesRequest {
            session_id: SessionId::new("s1"),
            messages: vec![msg("user", "hi", 1_700_000_000.0)],
        },
    ))
    .expect_err("port append must refuse");
    assert!(err.to_string().contains("compression_closed"), "got: {err}");
}

#[test]
fn session_port_async_roundtrip() {
    // The persist-before-execute surface end to end through the frozen
    // trait: ensure, atomic append, load — over a dyn trait object.
    let (_dir, path) = throwaway_db_path();
    let holder = StoreHolder::open_own_db(&path).expect("open");
    let port: Box<dyn hermes_contracts::SessionPort> = Box::new(holder);
    let sid = SessionId::new("s1");
    let record = block_on(port.ensure_session(EnsureSessionRequest {
        session_id: sid.clone(),
        source: "cli".into(),
        parent_session_id: None,
        model: None,
        user_id: None,
        session_key: None,
    }))
    .expect("port ensure");
    assert!(record.created);
    let inserted = block_on(port.append_messages(AppendMessagesRequest {
        session_id: sid.clone(),
        messages: vec![msg("user", "hi", 1_700_000_000.0)],
    }))
    .expect("port append");
    assert_eq!(inserted, 1);
    let loaded = block_on(port.load_messages(&sid)).expect("port load");
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].content.as_deref(), Some("hi"));
}

#[test]
fn reserved_prefix_content_roundtrips_verbatim() {
    // A literal string carrying the store's reserved `\x00json:` prefix
    // must read back verbatim, never decoded as structure (Python
    // `_encode_content` escaping rule).
    let (_dir, path) = throwaway_db_path();
    let holder = StoreHolder::open_own_db(&path).expect("open");
    ensure(&holder, "s1", "cli").expect("ensure");
    let crafted = "\u{0}json:{\"injected\": true}";
    holder
        .append_messages(&AppendMessagesRequest {
            session_id: SessionId::new("s1"),
            messages: vec![msg("user", crafted, 1_700_000_000.0)],
        })
        .expect("append");
    let loaded = holder.load_messages(&SessionId::new("s1")).expect("load");
    assert_eq!(loaded[0].content.as_deref(), Some(crafted));
}

#[test]
fn lineage_children_and_ancestors() {
    let (_dir, path) = throwaway_db_path();
    let holder = StoreHolder::open_own_db(&path).expect("open");
    let mk = |id: &str, parent: Option<&str>| {
        holder
            .ensure_session(&EnsureSessionRequest {
                session_id: SessionId::new(id),
                source: "cli".into(),
                parent_session_id: parent.map(SessionId::new),
                model: None,
                user_id: None,
                session_key: None,
            })
            .expect("ensure");
    };
    mk("root", None);
    mk("child", Some("root"));
    mk("grandchild", Some("child"));

    let children = holder.children(&SessionId::new("root")).expect("children");
    assert_eq!(children.len(), 1);
    assert_eq!(children[0].session_id.as_str(), "child");
    assert_eq!(
        children[0].parent_session_id.as_ref().map(|p| p.as_str()),
        Some("root")
    );

    let ancestors = holder
        .ancestors(&SessionId::new("grandchild"))
        .expect("ancestors");
    let ids: Vec<&str> = ancestors.iter().map(|r| r.session_id.as_str()).collect();
    assert_eq!(ids, ["child", "root"], "nearest parent first");
    assert!(
        holder
            .ancestors(&SessionId::new("root"))
            .expect("root ancestors")
            .is_empty()
    );
    assert!(
        holder
            .ancestors(&SessionId::new("ghost"))
            .expect("ghost ancestors")
            .is_empty()
    );
}

#[test]
fn fts_finds_appended_text() {
    let (_dir, path) = throwaway_db_path();
    let holder = StoreHolder::open_own_db(&path).expect("open");
    ensure(&holder, "s1", "cli").expect("ensure s1");
    ensure(&holder, "s2", "cron").expect("ensure s2");
    holder
        .append_messages(&AppendMessagesRequest {
            session_id: SessionId::new("s1"),
            messages: vec![
                msg("user", "the quick brown fox jumps", 1_000.0),
                msg("assistant", "slow turtle", 1_001.0),
            ],
        })
        .expect("append s1");
    holder
        .append_messages(&AppendMessagesRequest {
            session_id: SessionId::new("s2"),
            messages: vec![msg("user", "quick cron fox", 2_000.0)],
        })
        .expect("append s2");

    let hits = holder
        .search_messages(
            "quick",
            &MessageSearchFilter::default(),
            SearchSort::Relevance,
            20,
            0,
        )
        .expect("search quick");
    assert_eq!(hits.len(), 2, "hits: {hits:?}");
    assert!(
        hits.iter().all(|h| h.snippet.contains(">>>quick<<<")),
        "snippets: {hits:?}"
    );
    assert!(hits.iter().all(|h| h.role == "user"));

    let cli_only = MessageSearchFilter {
        source_filter: Some(vec!["cli".to_owned()]),
        ..Default::default()
    };
    let hits = holder
        .search_messages("quick", &cli_only, SearchSort::Relevance, 20, 0)
        .expect("search cli");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].session_id, "s1");
    assert_eq!(hits[0].source, "cli");

    // Timestamps order newest first on request.
    let hits = holder
        .search_messages(
            "fox",
            &MessageSearchFilter::default(),
            SearchSort::Newest,
            20,
            0,
        )
        .expect("search newest");
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].session_id, "s2", "ts 2000 before ts 1000");

    // Sanitizer edges: specials strip instead of erroring, blank and
    // still-invalid syntax match nothing.
    assert!(
        holder
            .search_messages(
                "quick:term",
                &MessageSearchFilter::default(),
                SearchSort::Relevance,
                20,
                0
            )
            .expect("search sanitized")
            .is_empty()
    );
    assert!(
        holder
            .search_messages(
                "",
                &MessageSearchFilter::default(),
                SearchSort::Relevance,
                20,
                0
            )
            .expect("search empty")
            .is_empty()
    );
    assert!(
        holder
            .search_messages(
                "a OR NOT b",
                &MessageSearchFilter::default(),
                SearchSort::Relevance,
                20,
                0
            )
            .expect("search invalid")
            .is_empty()
    );
    assert!(
        holder
            .search_messages(
                "absentword",
                &MessageSearchFilter::default(),
                SearchSort::Relevance,
                20,
                0
            )
            .expect("search absent")
            .is_empty()
    );
}

#[test]
fn ro_reader_refuses_missing_and_reads_existing() {
    let (_dir, path) = throwaway_db_path();
    let missing = path.with_file_name("missing.db");
    let err = ReadOnlyStore::open_read_only(&missing).expect_err("missing must refuse");
    assert!(
        matches!(
            err,
            StoreError::Contracts(hermes_contracts::ContractsError::NotFound { .. })
        ),
        "expected NotFound, got {err:?}"
    );
    assert!(!missing.exists(), "reader door must never create the file");

    let py_path = PathBuf::from("/home/tester/.hermes/state.db");
    let err = ReadOnlyStore::open_read_only(&py_path).expect_err("python live must refuse");
    assert!(
        err.to_string().contains("Python live database"),
        "got: {err}"
    );
    assert!(!py_path.exists());

    let holder = StoreHolder::open_own_db(&path).expect("open writer");
    ensure(&holder, "s1", "cli").expect("ensure");
    holder
        .append_messages(&AppendMessagesRequest {
            session_id: SessionId::new("s1"),
            messages: vec![msg("user", "readable fox", 1_700_000_000.0)],
        })
        .expect("append");

    let reader = ReadOnlyStore::open_read_only(&path).expect("ro open existing");
    assert_eq!(reader.schema_version().expect("ro version"), Some(35));
    let loaded = reader
        .load_messages(&SessionId::new("s1"))
        .expect("ro load");
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].content.as_deref(), Some("readable fox"));
    let hits = reader
        .search_messages(
            "readable",
            &MessageSearchFilter::default(),
            SearchSort::Relevance,
            20,
            0,
        )
        .expect("ro search");
    assert_eq!(hits.len(), 1);
}

/// Seed a reduced (legacy-shaped) store: base columns the SCHEMA_SQL
/// indexes reference exist; later columns do not. Legacy PK shapes for
/// `gateway_routing` (single-column) and `session_model_usage`
/// (5-column, no `task`) included so the heals must rebuild them.
fn seed_reduced_store(path: &PathBuf) {
    let conn = rusqlite::Connection::open(path).expect("seed conn");
    conn.execute_batch(
        "CREATE TABLE sessions (
             id TEXT PRIMARY KEY,
             source TEXT NOT NULL,
             parent_session_id TEXT,
             started_at REAL NOT NULL
         );
         CREATE TABLE messages (
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             session_id TEXT NOT NULL,
             role TEXT NOT NULL,
             content TEXT,
             tool_calls TEXT,
             tool_name TEXT,
             tool_call_id TEXT,
             timestamp REAL NOT NULL
         );
         CREATE TABLE gateway_routing (
             session_key TEXT PRIMARY KEY,
             entry_json TEXT NOT NULL,
             updated_at REAL NOT NULL
         );
         CREATE TABLE session_model_usage (
             session_id TEXT NOT NULL,
             model TEXT NOT NULL,
             billing_provider TEXT NOT NULL DEFAULT '',
             billing_base_url TEXT NOT NULL DEFAULT '',
             billing_mode TEXT NOT NULL DEFAULT '',
             api_call_count INTEGER NOT NULL DEFAULT 0,
             input_tokens INTEGER NOT NULL DEFAULT 0,
             output_tokens INTEGER NOT NULL DEFAULT 0,
             cache_read_tokens INTEGER NOT NULL DEFAULT 0,
             cache_write_tokens INTEGER NOT NULL DEFAULT 0,
             reasoning_tokens INTEGER NOT NULL DEFAULT 0,
             estimated_cost_usd REAL NOT NULL DEFAULT 0,
             actual_cost_usd REAL NOT NULL DEFAULT 0,
             cost_status TEXT,
             cost_source TEXT,
             first_seen REAL,
             last_seen REAL,
             PRIMARY KEY (session_id, model, billing_provider, billing_base_url, billing_mode)
         );
         CREATE TABLE schema_version (version INTEGER NOT NULL);
         INSERT INTO schema_version (version) VALUES (30);
         INSERT INTO sessions (id, source, started_at) VALUES ('seeded', 'cli', 100.0);
         INSERT INTO messages (session_id, role, content, timestamp)
             VALUES ('seeded', 'user', 'seeded hello', 101.0);
         INSERT INTO gateway_routing (session_key, entry_json, updated_at)
             VALUES ('peer1', '{}', 200.0);
         INSERT INTO session_model_usage (session_id, model, api_call_count)
             VALUES ('seeded', 'm1', 7);",
    )
    .expect("seed reduced schema");
}

fn table_columns(holder: &StoreHolder, table: &str) -> Vec<(String, i64, Option<String>)> {
    holder
        .with_connection(|conn| {
            let mut stmt = conn.prepare(&format!("PRAGMA table_info(\"{table}\")"))?;
            let rows = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, String>(1)?,
                    row.get::<_, i64>(3)?,
                    row.get::<_, Option<String>>(4)?,
                ))
            })?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            Ok(out)
        })
        .expect("pragma")
}

fn pk_columns(holder: &StoreHolder, table: &str) -> Vec<String> {
    holder
        .with_connection(|conn| {
            let mut stmt = conn.prepare(&format!("PRAGMA table_info(\"{table}\")"))?;
            let rows = stmt.query_map([], |row| {
                Ok((row.get::<_, String>(1)?, row.get::<_, i64>(5)?))
            })?;
            let mut pk: Vec<(i64, String)> = Vec::new();
            for row in rows {
                let (name, ord) = row?;
                if ord > 0 {
                    pk.push((ord, name));
                }
            }
            pk.sort_by_key(|(ord, _)| *ord);
            Ok(pk.into_iter().map(|(_, name)| name).collect())
        })
        .expect("pk pragma")
}

#[test]
fn reconcile_adds_missing_columns_and_heals_pks() {
    let (_dir, path) = throwaway_db_path();
    seed_reduced_store(&path);

    let holder = StoreHolder::open_own_db(&path).expect("open reduced store");
    assert_eq!(holder.schema_version().expect("version"), 35);

    let session_cols = table_columns(&holder, "sessions");
    let names: Vec<&str> = session_cols.iter().map(|(n, _, _)| n.as_str()).collect();
    for expected in [
        "project_id",
        "transcript_revision",
        "created_source",
        "model_config",
    ] {
        assert!(
            names.contains(&expected),
            "sessions missing {expected}: {names:?}"
        );
    }
    let message_cols = table_columns(&holder, "messages");
    let mnames: Vec<&str> = message_cols.iter().map(|(n, _, _)| n.as_str()).collect();
    for expected in ["active", "display_kind", "message_uid", "compacted"] {
        assert!(
            mnames.contains(&expected),
            "messages missing {expected}: {mnames:?}"
        );
    }
    let active = message_cols
        .iter()
        .find(|(n, _, _)| n == "active")
        .expect("active col");
    assert_eq!(active.1, 1, "reconciled active is NOT NULL");
    assert_eq!(
        active.2.as_deref(),
        Some("1"),
        "reconciled active defaults to 1"
    );

    // The seeded row survived reconciliation and reads as live.
    let seeded = holder
        .load_messages(&SessionId::new("seeded"))
        .expect("load seeded");
    assert_eq!(seeded.len(), 1);
    assert_eq!(seeded[0].content.as_deref(), Some("seeded hello"));

    // PK heals rebuilt both legacy shapes to the SCHEMA35 keys.
    assert_eq!(
        pk_columns(&holder, "gateway_routing"),
        ["scope", "session_key"]
    );
    assert_eq!(
        pk_columns(&holder, "session_model_usage"),
        [
            "session_id",
            "model",
            "billing_provider",
            "billing_base_url",
            "billing_mode",
            "task"
        ]
    );
    let usage_calls: i64 = holder
        .with_connection(|conn| {
            Ok(conn.query_row(
                "SELECT api_call_count FROM session_model_usage WHERE session_id = 'seeded'",
                [],
                |row| row.get(0),
            )?)
        })
        .expect("usage row preserved");

    let routing_scope: String = holder
        .with_connection(|conn| {
            Ok(conn.query_row(
                "SELECT scope FROM gateway_routing WHERE session_key = 'peer1'",
                [],
                |row| row.get(0),
            )?)
        })
        .expect("routing row preserved");
    assert_eq!(usage_calls, 7);
    assert_eq!(routing_scope, "");

    // Deferred indexes landed after reconciliation (they reference
    // reconciler-added columns), and the healed store writes normally.
    let has_deferred: i64 = holder
        .with_connection(|conn| {
            Ok(conn.query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' \
                 AND name IN ('idx_messages_session_active', 'idx_messages_session_uid')",
                [],
                |row| row.get(0),
            )?)
        })
        .expect("deferred indexes");
    assert_eq!(has_deferred, 2);
    ensure(&holder, "fresh", "cli").expect("ensure on healed store");
    holder
        .append_messages(&AppendMessagesRequest {
            session_id: SessionId::new("fresh"),
            messages: vec![msg("user", "after heal", 1_700_000_000.0)],
        })
        .expect("append on healed store");
}

#[test]
fn second_writer_lock_blocks_then_jittered_write_lands() {
    // A sibling raw connection holds BEGIN IMMEDIATE past the holder's
    // 1000ms busy timeout; the append must wait it out under jittered
    // retry and land intact (Python `_execute_write` patience), never
    // fail the turn or partially write.
    let (_dir, path) = throwaway_db_path();
    let holder = StoreHolder::open_own_db(&path).expect("open");
    ensure(&holder, "s1", "cli").expect("ensure");

    let (ready_tx, ready_rx) = mpsc::channel::<()>();
    let held_path = path.clone();
    let join = std::thread::spawn(move || {
        let conn = rusqlite::Connection::open(&held_path).expect("sibling conn");
        conn.execute_batch("PRAGMA busy_timeout=0; PRAGMA journal_mode=WAL;")
            .expect("sibling pragmas");
        conn.execute_batch("BEGIN IMMEDIATE")
            .expect("sibling takes write lock");
        ready_tx.send(()).expect("signal lock held");
        std::thread::sleep(Duration::from_millis(1300));
        conn.execute_batch("COMMIT").expect("sibling commits");
    });
    ready_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("sibling holds lock");

    let started = Instant::now();
    let inserted = holder
        .append_messages(&AppendMessagesRequest {
            session_id: SessionId::new("s1"),
            messages: vec![msg("user", "after the wait", 1_700_000_000.0)],
        })
        .expect("append waits out sibling lock");
    let elapsed = started.elapsed();
    assert_eq!(inserted, 1);
    assert!(
        elapsed >= Duration::from_millis(900),
        "append returned after {elapsed:?} without waiting out the lock"
    );
    join.join().expect("sibling thread");
    let loaded = holder.load_messages(&SessionId::new("s1")).expect("load");
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].content.as_deref(), Some("after the wait"));
}
