//! `count_empty` tests: the dashboard "Delete empty (N)" count
//! (Python `count_empty_sessions` / `_EMPTY_SWEEP_WHERE`).
//!
//! Every test opens only a throwaway database inside a
//! `tempfile::TempDir`, seeded with raw rows through the holder's
//! connection hook. Fixtures cover each leg of the sweep predicate:
//! ended, non-archived, unpinned (incl. the pinned compression tail),
//! `message_count = 0`, and zero `messages` rows.

use std::path::PathBuf;

use hermes_store::repo::SessionRepo;
use hermes_store::{ReadOnlyStore, StoreHolder, StoreResult};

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

/// One seeded session row; defaults model the counted shape
/// (ended, empty, non-archived, unpinned).
struct SessionFixture {
    ended_at: Option<f64>,
    message_count: i64,
    archived: i64,
    pinned: i64,
    parent_session_id: Option<String>,
    end_reason: Option<String>,
}

impl Default for SessionFixture {
    fn default() -> Self {
        Self {
            ended_at: Some(100.0),
            message_count: 0,
            archived: 0,
            pinned: 0,
            parent_session_id: None,
            end_reason: None,
        }
    }
}

fn insert_session(holder: &StoreHolder, id: &str, fx: &SessionFixture) -> StoreResult<()> {
    holder.with_connection(|conn| {
        conn.execute(
            "INSERT INTO sessions (id, source, started_at, ended_at, end_reason, \
             message_count, archived, pinned, parent_session_id) \
             VALUES (?1, 'test', 1.0, ?2, ?3, ?4, ?5, ?6, ?7)",
            rusqlite::params![
                id,
                fx.ended_at,
                fx.end_reason,
                fx.message_count,
                fx.archived,
                fx.pinned,
                fx.parent_session_id,
            ],
        )?;
        Ok(())
    })
}

fn insert_message(holder: &StoreHolder, session_id: &str) -> StoreResult<()> {
    holder.with_connection(|conn| {
        conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) \
             VALUES (?1, 'user', 'hello', 1.0)",
            [session_id],
        )?;
        Ok(())
    })
}

#[test]
fn count_empty_on_fresh_db_is_zero() {
    let (_dir, path) = throwaway_db_path();
    let holder = StoreHolder::open_own_db(&path).expect("open");
    assert_eq!(holder.count_empty().expect("count"), 0);
    drop(holder);
    let reader = ReadOnlyStore::open_read_only(&path).expect("open read-only");
    assert_eq!(reader.count_empty().expect("count"), 0);
}

#[test]
fn count_empty_counts_only_empty_ended_unarchived_unpinned() {
    let (_dir, path) = throwaway_db_path();
    let holder = StoreHolder::open_own_db(&path).expect("open");

    // The one counted shape: ended, zero counter, zero rows.
    insert_session(&holder, "empty-ended", &SessionFixture::default()).expect("insert");

    // Active (never ended): excluded — `ended_at` guards a fresh
    // session's first message.
    insert_session(
        &holder,
        "empty-active",
        &SessionFixture {
            ended_at: None,
            ..Default::default()
        },
    )
    .expect("insert");

    // Archived empty: excluded — the user explicitly kept those rows.
    insert_session(
        &holder,
        "empty-archived",
        &SessionFixture {
            archived: 1,
            ..Default::default()
        },
    )
    .expect("insert");

    // Ended with a real transcript: excluded.
    insert_session(
        &holder,
        "with-messages",
        &SessionFixture {
            message_count: 1,
            ..Default::default()
        },
    )
    .expect("insert");
    insert_message(&holder, "with-messages").expect("insert message");

    // Rewound/compacted drift: counter reads zero but a message row
    // is the only transcript copy: excluded by NOT EXISTS.
    insert_session(
        &holder,
        "drift-zero-count-with-row",
        &SessionFixture::default(),
    )
    .expect("insert");
    insert_message(&holder, "drift-zero-count-with-row").expect("insert message");

    // Counter drift the other way: counter nonzero, no rows: excluded
    // by the `message_count = 0` leg.
    insert_session(
        &holder,
        "drift-count-no-rows",
        &SessionFixture {
            message_count: 3,
            ..Default::default()
        },
    )
    .expect("insert");

    // Pinned empty: excluded — a pin is a durable keep flag.
    insert_session(
        &holder,
        "pinned-empty-ended",
        &SessionFixture {
            pinned: 1,
            ..Default::default()
        },
    )
    .expect("insert");

    // Pinned segment + its unpinned compression continuation: both
    // excluded (the child rides the pin through the tail walk).
    insert_session(
        &holder,
        "pinned-parent",
        &SessionFixture {
            pinned: 1,
            end_reason: Some("compression".to_owned()),
            message_count: 1,
            ..Default::default()
        },
    )
    .expect("insert");
    insert_message(&holder, "pinned-parent").expect("insert message");
    insert_session(
        &holder,
        "pinned-tail-child",
        &SessionFixture {
            parent_session_id: Some("pinned-parent".to_owned()),
            ..Default::default()
        },
    )
    .expect("insert");

    assert_eq!(holder.count_empty().expect("count"), 1);
    drop(holder);

    let reader = ReadOnlyStore::open_read_only(&path).expect("open read-only");
    assert_eq!(reader.count_empty().expect("read-only count"), 1);
}
