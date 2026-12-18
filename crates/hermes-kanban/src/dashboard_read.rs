//! Dashboard board reads: one consistent snapshot of every card's
//! facts, the board's tenant list, and the event cursor.
//!
//! Mirrors what the upstream Python dashboard plugin's `get_board`
//! gathers for its card projection (`_task_dict` with links, comment
//! count, latest run summary and active run start), but in a fixed
//! number of aggregate queries — never one SQL call per card — and
//! inside one SQLite read transaction. The tenant list and the
//! `task_events` cursor come from the same snapshot as the cards, so
//! an update committed after the snapshot is always replayed to a
//! WebSocket that resumes from the returned cursor, and one committed
//! before it is always already reflected in the cards.

use serde_json::{Value, json};

use crate::db::{KanbanDb, TASK_COLUMNS, map_task_err, run_from_row, task_from_row};
use crate::error::KanbanResult;
use crate::types::{Task, TaskRun};

/// The `task_runs` columns [`run_from_row`] maps — the same list
/// `KanbanDb::list_runs` selects.
const RUN_COLUMNS: &str = "id, task_id, profile, step_key, status, claim_lock, claim_expires, \
     worker_pid, worker_started_at, max_runtime_seconds, last_heartbeat_at, \
     started_at, ended_at, outcome, summary, metadata, error";

/// Recorded active workers (upstream `list_active_workers`): open runs
/// with a recorded worker PID whose task is still `running`, oldest
/// first. The run-side fields come from the run row, not the task.
const ACTIVE_WORKERS_SQL: &str = "\
SELECT r.id AS run_id, r.task_id AS task_id, t.title AS task_title, \
       t.status AS task_status, t.assignee AS task_assignee, r.profile AS profile, \
       r.worker_pid AS worker_pid, r.started_at AS started_at, \
       r.claim_lock AS claim_lock, r.claim_expires AS claim_expires, \
       r.last_heartbeat_at AS last_heartbeat_at, \
       r.max_runtime_seconds AS max_runtime_seconds \
FROM task_runs r JOIN tasks t ON t.id = r.task_id \
WHERE r.ended_at IS NULL AND r.worker_pid IS NOT NULL AND t.status = 'running' \
ORDER BY r.started_at ASC, r.id ASC";

/// Which cards a board read returns. Every `Some` field is an exact
/// match on the task column of the same name; `None` matches all.
/// Archived tasks are excluded unless `include_archived`, independent
/// of the other filters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BoardFilter {
    pub tenant: Option<String>,
    pub workflow_template_id: Option<String>,
    pub current_step_key: Option<String>,
    pub include_archived: bool,
}

/// Everything the dashboard renders for one card, read in the same
/// snapshot as every other card of the board.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardFacts {
    pub task: Task,
    /// `tasks.workflow_template_id`, read beside the stable [`Task`].
    pub workflow_template_id: Option<String>,
    /// `tasks.current_step_key`, read beside the stable [`Task`].
    pub current_step_key: Option<String>,
    /// Full summary of the task's latest run with a non-empty summary
    /// (ordered by `COALESCE(ended_at, started_at)`, then run id);
    /// the wire projection truncates it.
    pub summary: Option<String>,
    /// `started_at` of the run named by `tasks.current_run_id`, when
    /// that run exists and belongs to this task.
    pub current_run_started_at: Option<i64>,
    /// Number of parent links (`task_links.child_id = task`).
    pub parents: i64,
    /// Number of child links (`task_links.parent_id = task`).
    pub children: i64,
    /// Linked children whose status is exactly `done`.
    pub children_done: i64,
    /// Number of `task_comments` rows.
    pub comments: i64,
}

/// One board snapshot: cards in dispatch order (`priority DESC,
/// created_at ASC, id ASC`, as `list_tasks`), facts rolled up by
/// task id. The filters are bound parameters (`?N IS NULL OR
/// column = ?N`), never interpolated text.
const CARD_FACTS_SQL: &str = "\
WITH latest_summary AS ( \
    SELECT task_id, summary FROM ( \
        SELECT task_id, summary, ROW_NUMBER() OVER ( \
            PARTITION BY task_id \
            ORDER BY COALESCE(ended_at, started_at) DESC, id DESC \
        ) AS rn \
        FROM task_runs WHERE summary IS NOT NULL AND summary <> '' \
    ) WHERE rn = 1 \
), parent_counts AS ( \
    SELECT child_id AS task_id, COUNT(*) AS n FROM task_links GROUP BY child_id \
), child_counts AS ( \
    SELECT l.parent_id AS task_id, COUNT(*) AS n, \
           COALESCE(SUM(CASE WHEN c.status = 'done' THEN 1 ELSE 0 END), 0) AS done \
    FROM task_links l LEFT JOIN tasks c ON c.id = l.child_id \
    GROUP BY l.parent_id \
), comment_counts AS ( \
    SELECT task_id, COUNT(*) AS n FROM task_comments GROUP BY task_id \
) \
SELECT {TASK_COLUMNS}, workflow_template_id, current_step_key, \
       fact_summary, fact_run_started_at, fact_parents, fact_children, \
       fact_children_done, fact_comments \
FROM ( \
    SELECT t.*, \
           ls.summary AS fact_summary, \
           r.started_at AS fact_run_started_at, \
           COALESCE(pc.n, 0) AS fact_parents, \
           COALESCE(cc.n, 0) AS fact_children, \
           COALESCE(cc.done, 0) AS fact_children_done, \
           COALESCE(cm.n, 0) AS fact_comments \
    FROM tasks t \
    LEFT JOIN latest_summary ls ON ls.task_id = t.id \
    LEFT JOIN task_runs r ON r.id = t.current_run_id AND r.task_id = t.id \
    LEFT JOIN parent_counts pc ON pc.task_id = t.id \
    LEFT JOIN child_counts cc ON cc.task_id = t.id \
    LEFT JOIN comment_counts cm ON cm.task_id = t.id \
    WHERE (?1 IS NULL OR t.tenant = ?1) \
      AND (?2 IS NULL OR t.workflow_template_id = ?2) \
      AND (?3 IS NULL OR t.current_step_key = ?3) \
      AND (?4 = 1 OR t.status <> 'archived') \
) \
ORDER BY priority DESC, created_at ASC, id ASC";

impl KanbanDb {
    /// Read the board in one SQLite read transaction: the filtered
    /// cards in dispatch order, every distinct non-null tenant on the
    /// board (archived tasks included, lexical order — the tenant
    /// picker is not narrowed by the filter it drives), and the
    /// board-wide event cursor `COALESCE(MAX(task_events.id), 0)`.
    pub fn card_facts(
        &self,
        filter: &BoardFilter,
    ) -> KanbanResult<(Vec<CardFacts>, Vec<String>, i64)> {
        self.with_connection(|conn| {
            // Deferred: the snapshot is fixed by the first read and
            // held until the transaction ends. Dropping it rolls back,
            // which for a read-only transaction just releases it.
            let tx = conn.unchecked_transaction()?;
            let sql = CARD_FACTS_SQL.replace("{TASK_COLUMNS}", TASK_COLUMNS);
            let mut cards = Vec::new();
            {
                let mut stmt = tx.prepare(&sql)?;
                let mut rows = stmt.query(rusqlite::params![
                    filter.tenant,
                    filter.workflow_template_id,
                    filter.current_step_key,
                    filter.include_archived,
                ])?;
                while let Some(row) = rows.next()? {
                    let task = task_from_row(row).map_err(|e| map_task_err("", e))?;
                    cards.push(CardFacts {
                        task,
                        workflow_template_id: row.get("workflow_template_id")?,
                        current_step_key: row.get("current_step_key")?,
                        summary: row.get("fact_summary")?,
                        current_run_started_at: row.get("fact_run_started_at")?,
                        parents: row.get("fact_parents")?,
                        children: row.get("fact_children")?,
                        children_done: row.get("fact_children_done")?,
                        comments: row.get("fact_comments")?,
                    });
                }
            }
            let mut tenants = Vec::new();
            {
                let mut stmt = tx.prepare(
                    "SELECT DISTINCT tenant FROM tasks WHERE tenant IS NOT NULL ORDER BY tenant",
                )?;
                let mut rows = stmt.query([])?;
                while let Some(row) = rows.next()? {
                    tenants.push(row.get(0)?);
                }
            }
            let cursor: i64 =
                tx.query_row("SELECT COALESCE(MAX(id), 0) FROM task_events", [], |row| {
                    row.get(0)
                })?;
            tx.commit()?;
            Ok((cards, tenants, cursor))
        })
    }

    /// One run by id, open or closed (upstream `_require_run`'s read);
    /// `None` when no run has that id.
    pub fn get_run(&self, run_id: i64) -> KanbanResult<Option<TaskRun>> {
        self.with_connection(|conn| {
            let sql = format!("SELECT {RUN_COLUMNS} FROM task_runs WHERE id = ?1");
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query([run_id])?;
            match rows.next()? {
                Some(row) => Ok(Some(run_from_row(row)?)),
                None => Ok(None),
            }
        })
    }

    /// The recorded active workers as dashboard rows with exactly the
    /// keys `run_id, task_id, task_title, task_status, task_assignee,
    /// profile, worker_pid, started_at, claim_lock, claim_expires,
    /// last_heartbeat_at, max_runtime_seconds`. This is what the board
    /// recorded, not a liveness probe: a crashed worker stays listed
    /// until its run is closed.
    pub fn active_worker_rows(&self) -> KanbanResult<Vec<Value>> {
        self.with_connection(|conn| {
            let mut stmt = conn.prepare(ACTIVE_WORKERS_SQL)?;
            let mut rows = stmt.query([])?;
            let mut out = Vec::new();
            while let Some(row) = rows.next()? {
                out.push(json!({
                    "run_id": row.get::<_, i64>("run_id")?,
                    "task_id": row.get::<_, String>("task_id")?,
                    "task_title": row.get::<_, String>("task_title")?,
                    "task_status": row.get::<_, String>("task_status")?,
                    "task_assignee": row.get::<_, Option<String>>("task_assignee")?,
                    "profile": row.get::<_, Option<String>>("profile")?,
                    "worker_pid": row.get::<_, i64>("worker_pid")?,
                    "started_at": row.get::<_, i64>("started_at")?,
                    "claim_lock": row.get::<_, Option<String>>("claim_lock")?,
                    "claim_expires": row.get::<_, Option<i64>>("claim_expires")?,
                    "last_heartbeat_at": row.get::<_, Option<i64>>("last_heartbeat_at")?,
                    "max_runtime_seconds": row.get::<_, Option<i64>>("max_runtime_seconds")?,
                }));
            }
            Ok(out)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{CreateTask, TaskStatus};

    fn create(
        db: &KanbanDb,
        title: &str,
        tenant: &str,
        priority: i64,
        parents: &[&str],
        now: i64,
    ) -> String {
        db.create_task(
            &CreateTask {
                title: title.into(),
                tenant: Some(tenant.into()),
                priority,
                parents: parents.iter().map(|p| (*p).to_string()).collect(),
                ..Default::default()
            },
            now,
        )
        .expect("create task")
        .id
    }

    fn insert_run(
        db: &KanbanDb,
        task_id: &str,
        started_at: i64,
        ended_at: Option<i64>,
        summary: Option<&str>,
    ) -> i64 {
        db.with_connection(|conn| {
            conn.execute(
                "INSERT INTO task_runs (task_id, status, started_at, ended_at, summary) \
                 VALUES (?1, 'completed', ?2, ?3, ?4)",
                rusqlite::params![task_id, started_at, ended_at, summary],
            )?;
            Ok(conn.last_insert_rowid())
        })
        .expect("insert run")
    }

    fn exec(db: &KanbanDb, sql: &str, params: impl rusqlite::Params) {
        db.with_connection(|conn| {
            conn.execute(sql, params)?;
            Ok(())
        })
        .expect("fixture statement");
    }

    fn ids(cards: &[CardFacts]) -> Vec<&str> {
        cards.iter().map(|c| c.task.id.as_str()).collect()
    }

    #[test]
    fn card_facts_filter_and_capture_cursor() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = KanbanDb::open(&dir.path().join("kanban.db")).expect("open");

        let parent = create(&db, "parent", "acme", 5, &[], 100);
        let other = create(&db, "other tenant", "beta", 1, &[], 90);
        let child = create(&db, "child", "acme", 1, &[&parent], 110);
        let archived = create(&db, "archived", "zeta", 9, &[], 80);
        assert!(db.archive_task(&archived, 120).expect("archive"));
        exec(
            &db,
            "UPDATE tasks SET status = 'done' WHERE id = ?1",
            [&child],
        );
        exec(
            &db,
            "UPDATE tasks SET workflow_template_id = 'wf-review', current_step_key = 'draft' \
             WHERE id = ?1",
            [&parent],
        );
        db.add_comment(&parent, "michel", "looks good", 130)
            .expect("comment");

        // Older run carries the summary; the newest run's summary is null.
        let earlier = insert_run(&db, &parent, 140, Some(150), Some("first pass summary"));
        let newest = insert_run(&db, &parent, 160, Some(170), None);
        exec(
            &db,
            "UPDATE tasks SET current_run_id = ?1 WHERE id = ?2",
            rusqlite::params![newest, parent],
        );
        // A current_run_id naming another task's run is no active run.
        exec(
            &db,
            "UPDATE tasks SET current_run_id = ?1 WHERE id = ?2",
            rusqlite::params![earlier, other],
        );

        let (cards, tenants, cursor) = db.card_facts(&BoardFilter::default()).expect("facts");
        // Dispatch order: priority DESC, then created_at ASC (`other` at
        // 90 precedes `child` at 110 within priority 1).
        assert_eq!(
            ids(&cards),
            vec![parent.as_str(), other.as_str(), child.as_str()]
        );
        assert_eq!(tenants, vec!["acme", "beta", "zeta"]);
        assert_eq!(cursor, db.latest_event_id().expect("latest"));
        assert!(cursor > 0);
        assert!(
            db.with_connection(|c| Ok(c.is_autocommit()))
                .expect("autocommit")
        );

        let p = &cards[0];
        assert_eq!(p.task.status, TaskStatus::Ready);
        assert_eq!(p.workflow_template_id.as_deref(), Some("wf-review"));
        assert_eq!(p.current_step_key.as_deref(), Some("draft"));
        assert_eq!(p.summary.as_deref(), Some("first pass summary"));
        assert_eq!(p.current_run_started_at, Some(160));
        assert_eq!(
            (p.parents, p.children, p.children_done, p.comments),
            (0, 1, 1, 1)
        );
        let c = &cards[2];
        assert_eq!(
            (c.parents, c.children, c.children_done, c.comments),
            (1, 0, 0, 0)
        );
        assert_eq!(c.summary, None);
        let o = &cards[1];
        assert_eq!(o.current_run_started_at, None);
        assert_eq!(o.workflow_template_id, None);

        let by_tenant = |tenant: &str, include_archived: bool| {
            let filter = BoardFilter {
                tenant: Some(tenant.into()),
                include_archived,
                ..Default::default()
            };
            db.card_facts(&filter).expect("filtered").0
        };
        assert_eq!(
            ids(&by_tenant("acme", false)),
            vec![parent.as_str(), child.as_str()]
        );
        assert!(by_tenant("zeta", false).is_empty());
        assert_eq!(ids(&by_tenant("zeta", true)), vec![archived.as_str()]);

        let all = db
            .card_facts(&BoardFilter {
                include_archived: true,
                ..Default::default()
            })
            .expect("all")
            .0;
        assert_eq!(
            ids(&all),
            vec![
                archived.as_str(),
                parent.as_str(),
                other.as_str(),
                child.as_str()
            ]
        );
        let workflow = db
            .card_facts(&BoardFilter {
                workflow_template_id: Some("wf-review".into()),
                current_step_key: Some("draft".into()),
                ..Default::default()
            })
            .expect("workflow")
            .0;
        assert_eq!(ids(&workflow), vec![parent.as_str()]);
        let wrong_step = db
            .card_facts(&BoardFilter {
                current_step_key: Some("ship".into()),
                ..Default::default()
            })
            .expect("step")
            .0;
        assert!(wrong_step.is_empty());

        // The cursor names exactly the events the snapshot already saw.
        assert!(db.events_after(cursor).expect("after").is_empty());
        db.add_comment(&other, "michel", "later", 200)
            .expect("comment");
        let (_, _, next) = db.card_facts(&BoardFilter::default()).expect("again");
        assert!(next > cursor);
        let replay = db.events_after(cursor).expect("replay");
        assert_eq!(replay.len(), 1);
        assert_eq!(replay[0].task_id, other);
    }
}
