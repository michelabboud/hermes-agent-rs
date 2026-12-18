//! Notification subscriptions (`kanban_notify_subs`, K18): the
//! per-(task, platform, chat, thread) rows the gateway notifier tails,
//! ported from Python `kanban_db_notify.py` (`add_notify_sub` /
//! `list_notify_subs` / `remove_notify_sub`) and `_inherit_notify_subs`
//! in `kanban_db.py`.
//!
//! A subscription's `last_event_id` cursor starts caught up to its
//! own task's event stream, so subscribing — or inheriting a parent's
//! subscription onto a child that already has history — never replays
//! past events. Inheritance copies every routing/delivery column
//! (`user_id`, `user_id_alt`, `chat_type`, `notifier_profile`,
//! `delivery_mode`, `delivery_metadata`); dropping `chat_type` would
//! make a DM-originated completion wake a fresh group session instead
//! of the originating DM (Python issue #73030).

//!
//! Home delivery (K19b): [`KanbanDb::pending_home_events`] and
//! [`KanbanDb::pending_home_events_page`] read the undelivered
//! `(subscription, event)` pairs of one notifier profile's plain
//! `notify` rows, and [`KanbanDb::advance_home_cursor`] settles a row
//! by compare-and-swap on its exact key, owner and prior cursor. The
//! gateway-side driver (`hermes-daemon` `kanban_notify_driver`) moves a
//! cursor only past events it ignored or after the adapter's receipt,
//! so delivery is at-least-once across a crash.
//!
//! [`KanbanDb::pending_home_events`]: crate::KanbanDb::pending_home_events
//! [`KanbanDb::pending_home_events_page`]: crate::KanbanDb::pending_home_events_page
//! [`KanbanDb::advance_home_cursor`]: crate::KanbanDb::advance_home_cursor

use rusqlite::Transaction;
use serde::{Deserialize, Serialize};

use crate::db::load_task;
use crate::error::KanbanResult;
use crate::types::TaskEvent;

/// The only delivery mode home delivery serves. `notify+wake` rows
/// (session wake-ups) belong to another consumer and are never read.
pub const HOME_DELIVERY_MODE: &str = "notify";

/// Subscription columns qualified by the `s` alias, for the joined
/// home-delivery reads (`task_events` shares `task_id`/`created_at`).
const SUB_COLUMNS_QUALIFIED: &str = "s.task_id, s.platform, s.chat_id, s.thread_id, \
    s.user_id, s.user_id_alt, s.chat_type, s.notifier_profile, s.delivery_mode, \
    s.delivery_metadata, s.created_at, s.last_event_id, s.last_ping_event_id";

/// Event columns of the joined reads, aliased so they never collide
/// with the subscription's own column names.
const EVENT_COLUMNS_ALIASED: &str = "e.id AS ev_id, e.task_id AS ev_task_id, \
    e.run_id AS ev_run_id, e.kind AS ev_kind, e.payload AS ev_payload, \
    e.created_at AS ev_created_at";

/// The join every home-delivery read shares: one row per undelivered
/// event of a plain `notify` subscription owned by profile `?1`.
const PENDING_HOME_FROM: &str = "FROM kanban_notify_subs s \
     JOIN task_events e ON e.task_id = s.task_id \
     WHERE e.id > s.last_event_id \
       AND s.delivery_mode = 'notify' \
       AND s.notifier_profile = ?1";

fn pending_pair_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<(NotifySub, TaskEvent)> {
    let sub = notify_sub_from_row(row)?;
    let event = TaskEvent {
        id: row.get("ev_id")?,
        task_id: row.get("ev_task_id")?,
        run_id: row.get("ev_run_id")?,
        kind: row.get("ev_kind")?,
        payload: row.get("ev_payload")?,
        created_at: row.get("ev_created_at")?,
    };
    Ok((sub, event))
}

/// A caller's batch size as an SQL `LIMIT` (saturating; `usize` wider
/// than `i64` cannot be a real request).
fn sql_limit(limit: usize) -> i64 {
    i64::try_from(limit).unwrap_or(i64::MAX)
}

/// One `kanban_notify_subs` row. `delivery_metadata` stays the raw
/// stored JSON text (Python decodes it at its own call sites; this
/// kernel only carries the column).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NotifySub {
    pub task_id: String,
    pub platform: String,
    pub chat_id: String,
    pub thread_id: String,
    pub user_id: Option<String>,
    pub user_id_alt: Option<String>,
    pub chat_type: Option<String>,
    pub notifier_profile: Option<String>,
    pub delivery_mode: String,
    pub delivery_metadata: Option<String>,
    pub created_at: i64,
    pub last_event_id: i64,
    pub last_ping_event_id: i64,
}

const SUB_COLUMNS: &str = "task_id, platform, chat_id, thread_id, user_id, \
    user_id_alt, chat_type, notifier_profile, delivery_mode, \
    delivery_metadata, created_at, last_event_id, last_ping_event_id";

fn notify_sub_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<NotifySub> {
    Ok(NotifySub {
        task_id: row.get("task_id")?,
        platform: row.get("platform")?,
        chat_id: row.get("chat_id")?,
        thread_id: row
            .get::<_, Option<String>>("thread_id")?
            .unwrap_or_default(),
        user_id: row.get("user_id")?,
        user_id_alt: row.get("user_id_alt")?,
        chat_type: row.get("chat_type")?,
        notifier_profile: row.get("notifier_profile")?,
        delivery_mode: row
            .get::<_, Option<String>>("delivery_mode")?
            .unwrap_or_else(|| "notify".to_string()),
        delivery_metadata: row.get("delivery_metadata")?,
        created_at: row.get("created_at")?,
        last_event_id: row.get("last_event_id")?,
        last_ping_event_id: row.get("last_ping_event_id")?,
    })
}

impl crate::db::KanbanDb {
    /// All subscriptions for one task, or every row on the board when
    /// `task` is `None` (Python `list_notify_subs`).
    pub fn list_notify_subs(&self, task: Option<&str>) -> KanbanResult<Vec<NotifySub>> {
        self.with_connection(|conn| {
            let sql = format!(
                "SELECT {SUB_COLUMNS} FROM kanban_notify_subs \
                 WHERE (?1 IS NULL OR task_id = ?1) \
                 ORDER BY task_id ASC, platform ASC, chat_id ASC, thread_id ASC"
            );
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query([task])?;
            let mut out = Vec::new();
            while let Some(row) = rows.next()? {
                out.push(notify_sub_from_row(row)?);
            }
            Ok(out)
        })
    }

    /// Subscribe a task to a platform home channel, idempotently
    /// (Python dashboard `subscribe_home` over `add_notify_sub`).
    /// A new row starts caught up — cursor at this task's current max
    /// event id, `delivery_mode = 'notify'`. On conflict the existing
    /// cursor and routing survive untouched; only an unstamped
    /// `notifier_profile` is filled, and other delivery modes from
    /// existing rows are preserved. Returns `false` only when the
    /// task does not exist.
    pub fn subscribe_home(
        &self,
        task: &str,
        platform: &str,
        chat: &str,
        thread: &str,
        profile: &str,
        now: i64,
    ) -> KanbanResult<bool> {
        let profile_val: Option<&str> = (!profile.is_empty()).then_some(profile);
        self.write_txn(|tx| {
            if load_task(tx, task)?.is_none() {
                return Ok(false);
            }
            tx.execute(
                "INSERT OR IGNORE INTO kanban_notify_subs \
                    (task_id, platform, chat_id, thread_id, user_id, user_id_alt, \
                     chat_type, notifier_profile, delivery_mode, delivery_metadata, \
                     created_at, last_event_id, last_ping_event_id) \
                 VALUES (?1, ?2, ?3, ?4, NULL, NULL, 'dm', ?5, 'notify', NULL, ?6, \
                    COALESCE((SELECT MAX(id) FROM task_events WHERE task_id = ?1), 0), 0)",
                rusqlite::params![task, platform, chat, thread, profile_val, now],
            )?;
            if let Some(p) = profile_val {
                tx.execute(
                    "UPDATE kanban_notify_subs SET notifier_profile = ?1 \
                     WHERE task_id = ?2 AND platform = ?3 AND chat_id = ?4 \
                       AND thread_id = ?5 \
                       AND (notifier_profile IS NULL OR notifier_profile = '')",
                    rusqlite::params![p, task, platform, chat, thread],
                )?;
            }
            Ok(true)
        })
    }

    /// Remove the exact (task, platform, chat, thread) subscription;
    /// returns whether a row existed (Python `remove_notify_sub`).
    pub fn unsubscribe_home(
        &self,
        task: &str,
        platform: &str,
        chat: &str,
        thread: &str,
    ) -> KanbanResult<bool> {
        self.write_txn(|tx| {
            let n = tx.execute(
                "DELETE FROM kanban_notify_subs \
                 WHERE task_id = ?1 AND platform = ?2 AND chat_id = ?3 \
                   AND thread_id = ?4",
                rusqlite::params![task, platform, chat, thread],
            )?;
            Ok(n == 1)
        })
    }

    /// The next undelivered `(subscription, event)` pairs of profile
    /// `profile`, oldest event first (ties by the subscription key), at
    /// most `limit` of them. Only rows whose `delivery_mode` is exactly
    /// `notify` and whose `notifier_profile` equals `profile` exactly are
    /// read; an unstamped row belongs to no notifier. An event at or
    /// below a row's cursor is never returned, so a delivered or
    /// pre-subscription event cannot replay. Stable: the same database
    /// state yields the same batch.
    pub fn pending_home_events(
        &self,
        profile: &str,
        limit: usize,
    ) -> KanbanResult<Vec<(NotifySub, TaskEvent)>> {
        if limit == 0 || profile.is_empty() {
            return Ok(Vec::new());
        }
        self.with_connection(|conn| {
            let sql = format!(
                "SELECT {SUB_COLUMNS_QUALIFIED}, {EVENT_COLUMNS_ALIASED} {PENDING_HOME_FROM} \
                 ORDER BY e.id ASC, s.task_id ASC, s.platform ASC, s.chat_id ASC, \
                          s.thread_id ASC \
                 LIMIT ?2"
            );
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query(rusqlite::params![profile, sql_limit(limit)])?;
            let mut out = Vec::new();
            while let Some(row) = rows.next()? {
                out.push(pending_pair_from_row(row)?);
            }
            Ok(out)
        })
    }

    /// The same pairs as [`Self::pending_home_events`], grouped by
    /// target: ordered by the subscription key, then event id, and
    /// resumed strictly after `after` = `(row, event id)` (keyset
    /// paging). Passing `i64::MAX` as the event id skips the rest of
    /// that target, so a target that cannot be served right now (no
    /// adapter, refused route, failed send) costs one row per page
    /// instead of starving every target behind its backlog. Within a
    /// target, events still come oldest first.
    pub fn pending_home_events_page(
        &self,
        profile: &str,
        after: Option<(&NotifySub, i64)>,
        limit: usize,
    ) -> KanbanResult<Vec<(NotifySub, TaskEvent)>> {
        if limit == 0 || profile.is_empty() {
            return Ok(Vec::new());
        }
        self.with_connection(|conn| {
            let order = "ORDER BY s.task_id ASC, s.platform ASC, s.chat_id ASC, \
                         s.thread_id ASC, e.id ASC";
            let mut out = Vec::new();
            match after {
                None => {
                    let sql = format!(
                        "SELECT {SUB_COLUMNS_QUALIFIED}, {EVENT_COLUMNS_ALIASED} \
                         {PENDING_HOME_FROM} {order} LIMIT ?2"
                    );
                    let mut stmt = conn.prepare(&sql)?;
                    let mut rows = stmt.query(rusqlite::params![profile, sql_limit(limit)])?;
                    while let Some(row) = rows.next()? {
                        out.push(pending_pair_from_row(row)?);
                    }
                }
                Some((key, event_id)) => {
                    let sql = format!(
                        "SELECT {SUB_COLUMNS_QUALIFIED}, {EVENT_COLUMNS_ALIASED} \
                         {PENDING_HOME_FROM} \
                           AND (s.task_id, s.platform, s.chat_id, s.thread_id, e.id) \
                               > (?3, ?4, ?5, ?6, ?7) \
                         {order} LIMIT ?2"
                    );
                    let mut stmt = conn.prepare(&sql)?;
                    let mut rows = stmt.query(rusqlite::params![
                        profile,
                        sql_limit(limit),
                        key.task_id,
                        key.platform,
                        key.chat_id,
                        key.thread_id,
                        event_id,
                    ])?;
                    while let Some(row) = rows.next()? {
                        out.push(pending_pair_from_row(row)?);
                    }
                }
            }
            Ok(out)
        })
    }

    /// Move one home subscription's cursor from `prior` to `delivered`,
    /// by compare-and-swap: the update matches only the exact primary
    /// key of `sub`, its stamped `notifier_profile` (owner), delivery
    /// mode `notify`, and a stored cursor still equal to `prior`, and
    /// `delivered` must be a later event of the same task. Returns
    /// whether the row advanced; `false` means another notifier moved
    /// it, the row was removed or re-owned, or the arguments do not
    /// describe a forward step — the caller must re-read, never retry
    /// blindly. A row without an owner is never advanced.
    pub fn advance_home_cursor(
        &self,
        sub: &NotifySub,
        prior: i64,
        delivered: i64,
    ) -> KanbanResult<bool> {
        let Some(owner) = sub.notifier_profile.as_deref().filter(|p| !p.is_empty()) else {
            return Ok(false);
        };
        if delivered <= prior {
            return Ok(false);
        }
        self.write_txn(|tx| {
            let n = tx.execute(
                "UPDATE kanban_notify_subs SET last_event_id = ?1 \
                 WHERE task_id = ?2 AND platform = ?3 AND chat_id = ?4 \
                   AND thread_id = ?5 AND notifier_profile = ?6 \
                   AND delivery_mode = 'notify' AND last_event_id = ?7 \
                   AND EXISTS (SELECT 1 FROM task_events \
                               WHERE id = ?1 AND task_id = ?2)",
                rusqlite::params![
                    delivered,
                    sub.task_id,
                    sub.platform,
                    sub.chat_id,
                    sub.thread_id,
                    owner,
                    prior,
                ],
            )?;
            Ok(n == 1)
        })
    }
}

/// Copy every parent's subscriptions onto `child_id`, with the child
/// cursor parked at the child's current max event id so a late link
/// cannot replay the child's earlier events (Python
/// `_inherit_notify_subs`, the single owner for create/link/
/// decompose). Caller holds the write txn. Existing child rows win
/// (`INSERT OR IGNORE`); a freshly inherited row starts its ping
/// cursor at the column default 0, exactly as Python leaves it.
pub(crate) fn inherit_notify_subs(
    tx: &Transaction<'_>,
    child_id: &str,
    parent_ids: &[&str],
    created_at: i64,
) -> KanbanResult<()> {
    let mut parents: Vec<&str> = Vec::new();
    for p in parent_ids {
        if !p.is_empty() && !parents.contains(p) {
            parents.push(p);
        }
    }
    if parents.is_empty() {
        return Ok(());
    }
    let cursor: i64 = tx.query_row(
        "SELECT COALESCE(MAX(id), 0) FROM task_events WHERE task_id = ?1",
        [child_id],
        |row| row.get(0),
    )?;
    for parent_id in parents {
        tx.execute(
            "INSERT OR IGNORE INTO kanban_notify_subs \
                (task_id, platform, chat_id, thread_id, user_id, user_id_alt, \
                 chat_type, notifier_profile, delivery_mode, delivery_metadata, \
                 created_at, last_event_id) \
             SELECT ?1, platform, chat_id, thread_id, user_id, user_id_alt, \
                    COALESCE(chat_type, 'dm'), notifier_profile, \
                    COALESCE(delivery_mode, 'notify'), delivery_metadata, ?2, ?3 \
               FROM kanban_notify_subs \
              WHERE task_id = ?4",
            rusqlite::params![child_id, created_at, cursor, parent_id],
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::KanbanDb;
    use crate::notify::NotifySub;
    use crate::types::{CreateTask, DecomposedChild};

    const T0: i64 = 1_700_000_000;

    fn spec(title: &str) -> CreateTask {
        CreateTask {
            title: title.to_string(),
            ..Default::default()
        }
    }

    fn only(db: &KanbanDb, task: &str) -> NotifySub {
        let rows = db.list_notify_subs(Some(task)).expect("list subs");
        assert_eq!(rows.len(), 1, "subs for {task}: {rows:?}");
        rows.into_iter().next().expect("one row")
    }

    fn max_event(db: &KanbanDb, task: &str) -> i64 {
        db.list_events(task)
            .expect("list events")
            .last()
            .expect("at least the created event")
            .id
    }

    #[test]
    fn home_cursor_cas_and_pages_respect_owner_and_target() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db = KanbanDb::open(&dir.path().join("kanban.db")).expect("open");
        let a = db.create_task(&spec("a"), T0).expect("a");
        let b = db.create_task(&spec("b"), T0).expect("b");
        for (task, chat) in [(&a.id, "c1"), (&a.id, "c2"), (&b.id, "c1")] {
            assert!(
                db.subscribe_home(task, "telegram", chat, "", "default", T0)
                    .expect("subscribe")
            );
        }
        db.add_comment(&a.id, "op", "one", T0 + 1).expect("a1");
        let a_events: Vec<i64> = db
            .list_events(&a.id)
            .expect("events")
            .into_iter()
            .map(|e| e.id)
            .collect();
        db.add_comment(&b.id, "op", "bee", T0 + 2).expect("b1");
        let b_last = max_event(&db, &b.id);
        let a_last = *a_events.last().expect("a event");

        // Batches: id order, exact profile only, nothing at/below cursor.
        let batch = db.pending_home_events("default", 100).expect("batch");
        let ids: Vec<i64> = batch.iter().map(|(_, e)| e.id).collect();
        assert_eq!(ids, vec![a_last, a_last, b_last], "{batch:?}");
        assert!(
            db.pending_home_events("other", 100)
                .expect("other")
                .is_empty()
        );
        assert!(
            db.pending_home_events("default", 0)
                .expect("zero")
                .is_empty()
        );
        assert_eq!(db.pending_home_events("default", 1).expect("one").len(), 1);

        // Grouped pages resume strictly after the key; i64::MAX skips a
        // whole target.
        let first = db
            .pending_home_events_page("default", None, 1)
            .expect("page");
        assert_eq!(first.len(), 1);
        let (sub0, ev0) = &first[0];
        let next = db
            .pending_home_events_page("default", Some((sub0, ev0.id)), 100)
            .expect("next");
        assert_eq!(next.len(), 2);
        assert!(
            next.iter()
                .all(|(s, _)| (s.task_id.as_str(), s.chat_id.as_str())
                    > (sub0.task_id.as_str(), sub0.chat_id.as_str()))
        );
        let skipped = db
            .pending_home_events_page("default", Some((sub0, i64::MAX)), 100)
            .expect("skip");
        assert_eq!(skipped, next);

        // CAS: wrong prior, wrong owner, unowned, backwards, and another
        // task's event never advance; the exact step does, once.
        let row = only_where(&db, &a.id, "c1");
        let prior = row.last_event_id;
        assert!(
            !db.advance_home_cursor(&row, prior + 1, a_last)
                .expect("stale prior")
        );
        let mut foreign = row.clone();
        foreign.notifier_profile = Some("other".to_string());
        assert!(
            !db.advance_home_cursor(&foreign, prior, a_last)
                .expect("owner")
        );
        foreign.notifier_profile = None;
        assert!(
            !db.advance_home_cursor(&foreign, prior, a_last)
                .expect("unowned")
        );
        assert!(
            !db.advance_home_cursor(&row, prior, prior)
                .expect("not forward")
        );
        assert!(
            !db.advance_home_cursor(&row, prior, b_last)
                .expect("other task's event")
        );
        assert!(
            db.advance_home_cursor(&row, prior, a_last)
                .expect("advance")
        );
        assert!(
            !db.advance_home_cursor(&row, prior, a_last)
                .expect("replayed CAS")
        );
        assert_eq!(only_where(&db, &a.id, "c1").last_event_id, a_last);
        // Siblings untouched.
        assert_eq!(only_where(&db, &a.id, "c2").last_event_id, prior);
    }

    fn only_where(db: &KanbanDb, task: &str, chat: &str) -> NotifySub {
        db.list_notify_subs(Some(task))
            .expect("subs")
            .into_iter()
            .find(|s| s.chat_id == chat)
            .expect("row")
    }

    #[test]
    fn notify_rows_idempotently_inherit_without_replay() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db = KanbanDb::open(&dir.path().join("kanban.db")).expect("open");

        // Parent subscribes its home channel; cursor starts caught up
        // to the parent's own event stream (no historical delivery).
        let parent = db.create_task(&spec("parent"), T0).expect("parent");
        assert!(
            db.subscribe_home(&parent.id, "telegram", "chat1", "", "default", T0)
                .expect("subscribe parent")
        );
        let row = only(&db, &parent.id);
        assert_eq!(row.platform, "telegram");
        assert_eq!(row.chat_id, "chat1");
        assert_eq!(row.thread_id, "");
        assert_eq!(row.notifier_profile.as_deref(), Some("default"));
        assert_eq!(row.delivery_mode, "notify");
        assert_eq!(row.created_at, T0);
        assert_eq!(row.last_event_id, max_event(&db, &parent.id));
        assert_eq!(row.last_ping_event_id, 0);

        // A missing task is the only `false` from subscribe_home.
        assert!(
            !db.subscribe_home("t_missing", "telegram", "chat1", "", "default", T0)
                .expect("subscribe missing")
        );

        // Simulate notifier progress, then re-subscribe: cursor,
        // ping cursor, routing and a stamped profile all survive;
        // only an unstamped profile is filled.
        db.with_connection(|conn| {
            conn.execute(
                "UPDATE kanban_notify_subs SET last_event_id = 4242, \
                    last_ping_event_id = 4241 WHERE task_id = ?1",
                [parent.id.as_str()],
            )?;
            Ok(())
        })
        .expect("bump cursors");
        assert!(
            db.subscribe_home(&parent.id, "telegram", "chat1", "", "other", T0 + 1)
                .expect("re-subscribe")
        );
        let row = only(&db, &parent.id);
        assert_eq!(row.last_event_id, 4242);
        assert_eq!(row.last_ping_event_id, 4241);
        assert_eq!(row.notifier_profile.as_deref(), Some("default"));
        db.with_connection(|conn| {
            conn.execute(
                "UPDATE kanban_notify_subs SET notifier_profile = NULL, \
                    chat_type = 'group', user_id = 'u1', user_id_alt = 'u1alt', \
                    delivery_metadata = '{\"route\":1}', \
                    delivery_mode = 'notify+wake' WHERE task_id = ?1",
                [parent.id.as_str()],
            )?;
            Ok(())
        })
        .expect("scrub profile, rich routing");
        assert!(
            db.subscribe_home(&parent.id, "telegram", "chat1", "", "p2", T0 + 2)
                .expect("re-subscribe fills profile")
        );
        let row = only(&db, &parent.id);
        assert_eq!(row.notifier_profile.as_deref(), Some("p2"));
        assert_eq!(row.last_event_id, 4242);
        assert_eq!(row.delivery_mode, "notify+wake");

        // Late link: the child already has events. Inheritance copies
        // every routing column but parks the child cursor at the
        // child's own current max, so none of its history replays.
        let child = db.create_task(&spec("child"), T0 + 10).expect("child");
        db.add_comment(&child.id, "op", "preexisting", T0 + 11)
            .expect("child preexisting event");
        assert!(
            db.link_tasks_at(&parent.id, &child.id, T0 + 12)
                .expect("link")
        );
        let inherited = only(&db, &child.id);
        assert_eq!(inherited.platform, "telegram");
        assert_eq!(inherited.chat_id, "chat1");
        assert_eq!(inherited.thread_id, "");
        assert_eq!(inherited.user_id.as_deref(), Some("u1"));
        assert_eq!(inherited.user_id_alt.as_deref(), Some("u1alt"));
        assert_eq!(inherited.chat_type.as_deref(), Some("group"));
        assert_eq!(inherited.notifier_profile.as_deref(), Some("p2"));
        assert_eq!(inherited.delivery_mode, "notify+wake");
        assert_eq!(
            inherited.delivery_metadata.as_deref(),
            Some("{\"route\":1}")
        );
        assert_eq!(inherited.created_at, T0 + 12);
        assert_eq!(inherited.last_event_id, max_event(&db, &child.id));
        assert_eq!(inherited.last_ping_event_id, 0);
        assert_eq!(only(&db, &parent.id).last_event_id, 4242);

        // Create-with-parents inherits the same way.
        let mut gs = spec("grandchild");
        gs.parents = vec![parent.id.clone()];
        let grandchild = db.create_task(&gs, T0 + 20).expect("grandchild");
        let inherited = only(&db, &grandchild.id);
        assert_eq!(inherited.delivery_mode, "notify+wake");
        assert_eq!(inherited.last_event_id, max_event(&db, &grandchild.id));

        // Decompose: children inherit from the triage root.
        let mut rs = spec("root");
        rs.triage = true;
        let root = db.create_task(&rs, T0 + 30).expect("root");
        assert!(
            db.subscribe_home(&root.id, "slack", "c9", "t9", "default", T0 + 31)
                .expect("subscribe root")
        );
        let ids = db
            .decompose_triage_task(
                &root.id,
                None,
                &[
                    DecomposedChild {
                        title: "kid".to_string(),
                        body: None,
                        assignee: None,
                        parents: Vec::new(),
                    },
                    DecomposedChild {
                        title: "kid2".to_string(),
                        body: None,
                        assignee: None,
                        parents: vec![0],
                    },
                ],
                Some("op"),
                false,
                T0 + 32,
            )
            .expect("decompose")
            .expect("decomposed");
        let kid = only(&db, &ids[0]);
        assert_eq!(kid.platform, "slack");
        assert_eq!(kid.chat_id, "c9");
        assert_eq!(kid.thread_id, "t9");
        assert_eq!(kid.last_event_id, max_event(&db, &ids[0]));
        // A child with a sibling parent gains a linked event during
        // decompose; its inherited cursor must sit at its final max.
        let kid2 = only(&db, &ids[1]);
        assert_eq!(kid2.platform, "slack");
        assert_eq!(kid2.last_event_id, max_event(&db, &ids[1]));

        // Exact-PK unsubscribe: wrong thread misses, right key hits
        // once, then reports absence.
        let extra = db.create_task(&spec("extra"), T0 + 40).expect("extra");
        assert!(
            db.subscribe_home(&extra.id, "telegram", "chat1", "", "default", T0 + 41)
                .expect("subscribe extra")
        );
        assert!(
            !db.unsubscribe_home(&extra.id, "telegram", "chat1", "other-thread")
                .expect("unsubscribe wrong thread")
        );
        assert!(
            db.unsubscribe_home(&extra.id, "telegram", "chat1", "")
                .expect("unsubscribe extra")
        );
        assert!(
            db.list_notify_subs(Some(&extra.id))
                .expect("list")
                .is_empty()
        );
        assert!(
            !db.unsubscribe_home(&extra.id, "telegram", "chat1", "")
                .expect("unsubscribe again")
        );

        // Listing unfiltered sees the surviving rows.
        let all = db.list_notify_subs(None).expect("list all");
        assert!(all.iter().any(|r| r.task_id == parent.id), "{all:?}");
        assert!(all.iter().any(|r| r.task_id == grandchild.id), "{all:?}");

        // Delete removes a task's subscriptions with its relations.
        assert!(db.delete_task(&child.id, T0 + 50).expect("delete child"));
        assert!(
            db.list_notify_subs(Some(&child.id))
                .expect("list")
                .is_empty()
        );

        // Archive strips the archived task's subscriptions.
        assert!(db.archive_task(&grandchild.id, T0 + 51).expect("archive"));
        assert!(
            db.list_notify_subs(Some(&grandchild.id))
                .expect("list")
                .is_empty()
        );
    }
}
