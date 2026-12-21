//! Kanban board and task-drawer reads: `GET /board` (the upstream
//! Python plugin's `get_board_endpoint`) and `GET /tasks/{task_id}`
//! (`get_task`, with `_links_for` and `_link_tasks`).
//!
//! The board is one [`KanbanDb::card_facts`] snapshot split into the
//! fixed upstream column order; the drawer reads the task's history
//! through the kernel (`list_comments`, `list_events`,
//! `list_attachments`, `list_runs`, `parent_ids`, `child_ids`) and
//! takes every card fact — the task itself, its linked tasks, and the
//! children's full latest summaries — from one archived-inclusive
//! snapshot keyed by task id. Each read is its own snapshot: a drawer
//! opened after a board GET may show a later state than that board.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;

use axum::Json;
use axum::Router;
use axum::extract::rejection::{PathRejection, QueryRejection};
use axum::extract::{Path as AxPath, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use hermes_kanban::{
    BoardFilter, CardFacts, KanbanDb, Task, TaskComment, TaskRun, TaskStatus, now_unix,
};
use serde::Deserialize;
use serde_json::{Value, json};

use super::wire::{attachment_json, event_json, run_json, task_json};
use super::{KResult, bad_body, board_call, detail, path_params, query_params, storage_error};
use crate::cron_ticker::enumerate_profiles;
use crate::dashboard_api::DashboardState;

/// Full path of the board read.
const BOARD_PATH: &str = "/api/plugins/kanban/board";
/// Full path of the task drawer read.
const TASK_PATH: &str = "/api/plugins/kanban/tasks/{task_id}";

/// Board columns, in the order the dashboard renders them (upstream
/// `BOARD_COLUMNS`). `archived` follows only when requested.
const BOARD_COLUMNS: [TaskStatus; 8] = [
    TaskStatus::Triage,
    TaskStatus::Todo,
    TaskStatus::Scheduled,
    TaskStatus::Ready,
    TaskStatus::Running,
    TaskStatus::Blocked,
    TaskStatus::Review,
    TaskStatus::Done,
];

/// Detail when only one of the two run-state query parameters is set.
const RUN_STATE_PAIR_DETAIL: &str =
    "run_state_type and run_state_name must be passed together or omitted";
/// Detail for a run-state type other than `status` or `outcome`.
const RUN_STATE_TYPE_DETAIL: &str = "run_state_type must be 'status' or 'outcome'";

/// `GET /board` query. Unknown parameters are ignored.
#[derive(Debug, Default, Deserialize)]
struct BoardQuery {
    board: Option<String>,
    tenant: Option<String>,
    /// Pydantic-style boolean text; absent means `false`.
    include_archived: Option<String>,
    workflow_template_id: Option<String>,
    current_step_key: Option<String>,
}

/// `GET /tasks/{task_id}` query. Unknown parameters are ignored.
#[derive(Debug, Default, Deserialize)]
struct TaskQuery {
    board: Option<String>,
    run_state_type: Option<String>,
    run_state_name: Option<String>,
}

/// Which runs the drawer lists: exact match on one run column.
#[derive(Debug, Clone, PartialEq, Eq)]
enum RunFilter {
    Status(String),
    Outcome(String),
}

impl RunFilter {
    /// Validate the query pair: both absent is no filter, one absent
    /// or an unknown type is a 400.
    fn from_query(kind: Option<&str>, name: Option<&str>) -> KResult<Option<Self>> {
        match (kind, name) {
            (None, None) => Ok(None),
            (Some(kind), Some(name)) => match kind {
                "status" => Ok(Some(Self::Status(name.to_owned()))),
                "outcome" => Ok(Some(Self::Outcome(name.to_owned()))),
                _ => Err(detail(StatusCode::BAD_REQUEST, RUN_STATE_TYPE_DETAIL)),
            },
            _ => Err(detail(StatusCode::BAD_REQUEST, RUN_STATE_PAIR_DETAIL)),
        }
    }

    fn matches(&self, run: &TaskRun) -> bool {
        match self {
            Self::Status(name) => run.status == *name,
            Self::Outcome(name) => run.outcome.as_deref() == Some(name.as_str()),
        }
    }
}

/// Parse a boolean query value the way Pydantic does (case-insensitive
/// `1/0`, `true/false`, `t/f`, `yes/no`, `y/n`, `on/off`); anything
/// else is `None`, which the caller turns into a 422.
fn parse_query_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "t" | "yes" | "y" | "on" => Some(true),
        "0" | "false" | "f" | "no" | "n" | "off" => Some(false),
        _ => None,
    }
}

/// A blank filter value selects nothing, the same as an absent one
/// (the board selector treats a blank slug the same way).
fn non_blank(value: Option<String>) -> Option<String> {
    value.filter(|v| !v.trim().is_empty())
}

/// The task with `task_id`, or 404 `task <id> not found`.
pub fn require_task(db: &KanbanDb, task_id: &str) -> KResult<Task> {
    db.get_task(task_id)
        .map_err(storage_error)?
        .ok_or_else(|| task_not_found(task_id))
}

fn task_not_found(task_id: &str) -> Response {
    detail(StatusCode::NOT_FOUND, format!("task {task_id} not found"))
}

/// Names the dashboard offers as assignees: every installed profile
/// under `home` (the daemon root the dashboard serves: `default` plus
/// each valid `profiles/<name>`) and every assignee on a non-archived
/// card of `db`, deduplicated and sorted.
pub fn known_assignee_names(db: &KanbanDb, home: &Path) -> KResult<Vec<String>> {
    let mut names: BTreeSet<String> = enumerate_profiles(home, None)
        .into_iter()
        .map(|profile| profile.name)
        .collect();
    for task in db.list_tasks(None, None).map_err(storage_error)? {
        if task.status == TaskStatus::Archived {
            continue;
        }
        if let Some(assignee) = task.assignee.filter(|a| !a.is_empty()) {
            names.insert(assignee);
        }
    }
    Ok(names.into_iter().collect())
}

/// Split dispatch-ordered cards into the board columns. Queue lanes
/// keep the snapshot's order (priority DESC, created_at ASC); `done`
/// is re-sorted by `completed_at` DESC with nulls last, then id DESC.
/// Cards with a non-empty diagnostics entry gain `diagnostics` and
/// the `warnings` badge; archived cards carry none (the diagnostics
/// projection omits them, as upstream).
fn board_columns(
    cards: &[CardFacts],
    include_archived: bool,
    now: i64,
    diagnostics: &HashMap<String, Vec<hermes_kanban::Diagnostic>>,
) -> Vec<Value> {
    let mut statuses = BOARD_COLUMNS.to_vec();
    if include_archived {
        statuses.push(TaskStatus::Archived);
    }
    statuses
        .into_iter()
        .map(|status| {
            let mut lane: Vec<&CardFacts> =
                cards.iter().filter(|c| c.task.status == status).collect();
            if status == TaskStatus::Done {
                lane.sort_by(|a, b| {
                    // `Option` orders `None` first, so comparing b to a
                    // is descending with `None` last.
                    b.task
                        .completed_at
                        .cmp(&a.task.completed_at)
                        .then_with(|| b.task.id.cmp(&a.task.id))
                });
            }
            json!({
                "name": status.as_str(),
                "tasks": lane
                    .into_iter()
                    .map(|card| {
                        let mut rendered = task_json(card, now, true);
                        if let Some(diags) = diagnostics.get(&card.task.id) {
                            super::diagnostics::attach_diagnostics(&mut rendered, diags);
                        }
                        rendered
                    })
                    .collect::<Vec<_>>(),
            })
        })
        .collect()
}

/// `GET /api/plugins/kanban/board`.
async fn get_board(
    State(state): State<DashboardState>,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> Response {
    match board_response(state, query).await {
        Ok(body) => Json(body).into_response(),
        Err(response) => response,
    }
}

async fn board_response(
    state: DashboardState,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> KResult<Value> {
    let query = query_params(query)?;
    let include_archived = match query.include_archived.as_deref() {
        None => false,
        Some(raw) => parse_query_bool(raw).ok_or_else(bad_body)?,
    };
    let filter = BoardFilter {
        tenant: non_blank(query.tenant),
        workflow_template_id: non_blank(query.workflow_template_id),
        current_step_key: non_blank(query.current_step_key),
        include_archived,
    };
    board_call(state, query.board, move |board, db| {
        let (cards, tenants, latest_event_id) = db.card_facts(&filter).map_err(storage_error)?;
        let assignees = known_assignee_names(&db, &board.home)?;
        let now = now_unix();
        let diagnostics = super::diagnostics::board_diagnostics(&db, &board.home, now)?;
        Ok(json!({
            "columns": board_columns(&cards, filter.include_archived, now, &diagnostics),
            "tenants": tenants,
            "assignees": assignees,
            "latest_event_id": latest_event_id,
            "now": now,
        }))
    })
    .await
}

/// One comment (`{id, task_id, author, body, created_at}`).
fn comment_json(comment: &TaskComment) -> Value {
    json!({
        "id": comment.id,
        "task_id": comment.task_id,
        "author": comment.author,
        "body": comment.body,
        "created_at": comment.created_at,
    })
}

/// `GET /api/plugins/kanban/tasks/{task_id}`.
async fn get_task(
    State(state): State<DashboardState>,
    task_id: Result<AxPath<String>, PathRejection>,
    query: Result<Query<TaskQuery>, QueryRejection>,
) -> Response {
    match drawer_response(state, task_id, query).await {
        Ok(body) => Json(body).into_response(),
        Err(response) => response,
    }
}

async fn drawer_response(
    state: DashboardState,
    task_id: Result<AxPath<String>, PathRejection>,
    query: Result<Query<TaskQuery>, QueryRejection>,
) -> KResult<Value> {
    let task_id = path_params(task_id)?;
    let query = query_params(query)?;
    let run_filter = RunFilter::from_query(
        query.run_state_type.as_deref(),
        query.run_state_name.as_deref(),
    )?;
    board_call(state, query.board, move |board, db| {
        require_task(&db, &task_id)?;
        drawer_json(&db, &board.home, &task_id, run_filter.as_ref(), now_unix())
    })
    .await
}

/// The drawer body for an existing task.
fn drawer_json(
    db: &KanbanDb,
    home: &Path,
    task_id: &str,
    run_filter: Option<&RunFilter>,
    now: i64,
) -> KResult<Value> {
    let comments = db.list_comments(task_id).map_err(storage_error)?;
    let events = db.list_events(task_id).map_err(storage_error)?;
    let attachments = db.list_attachments(task_id).map_err(storage_error)?;
    let parents = db.parent_ids(task_id).map_err(storage_error)?;
    let children = db.child_ids(task_id).map_err(storage_error)?;
    let mut runs = db.list_runs(task_id).map_err(storage_error)?;
    if let Some(filter) = run_filter {
        runs.retain(|run| filter.matches(run));
    }
    runs.sort_by_key(|run| (run.started_at, run.id));

    // Archived rows included: an archived child still shows in the
    // drawer with its summary.
    let (cards, _, _) = db
        .card_facts(&BoardFilter {
            include_archived: true,
            ..BoardFilter::default()
        })
        .map_err(storage_error)?;
    let facts: HashMap<&str, &CardFacts> = cards
        .iter()
        .map(|card| (card.task.id.as_str(), card))
        .collect();
    // Deleted between the existence check and the snapshot.
    let card = facts.get(task_id).ok_or_else(|| task_not_found(task_id))?;

    let mut seen = HashSet::new();
    let link_tasks: Vec<Value> = parents
        .iter()
        .chain(children.iter())
        .filter(|id| seen.insert(id.as_str()))
        .filter_map(|id| facts.get(id.as_str()))
        .map(|linked| {
            json!({
                "id": linked.task.id,
                "title": linked.task.title,
                "status": linked.task.status.as_str(),
            })
        })
        .collect();
    let child_results: Vec<Value> = children
        .iter()
        .filter_map(|id| facts.get(id.as_str()))
        .map(|child| {
            json!({
                "id": child.task.id,
                "title": child.task.title,
                "status": child.task.status.as_str(),
                "latest_summary": child.summary,
                "result": child.task.result,
            })
        })
        .collect();

    let mut task_value = task_json(card, now, false);
    let diagnostics = super::diagnostics::task_diagnostics(db, home, task_id, now)?;
    super::diagnostics::attach_diagnostics(&mut task_value, &diagnostics);

    Ok(json!({
        "task": task_value,
        "comments": comments.iter().map(comment_json).collect::<Vec<_>>(),
        "events": events.iter().map(event_json).collect::<Vec<_>>(),
        "attachments": attachments.iter().map(attachment_json).collect::<Vec<_>>(),
        "links": { "parents": parents, "children": children },
        "link_tasks": link_tasks,
        "child_results": child_results,
        "runs": runs.iter().map(run_json).collect::<Vec<_>>(),
    }))
}

/// The board and drawer routes, by exact full path.
pub fn routes() -> Router<DashboardState> {
    Router::new()
        .route(BOARD_PATH, get(get_board))
        .route(TASK_PATH, get(get_task))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::RuntimeState;
    use hermes_kanban::{CreateTask, KanbanDb, StoreAttachment};
    use serde_json::{Value, json};
    use std::path::Path;
    use std::sync::Arc;

    /// Serve the whole kanban root router for `home` on an ephemeral
    /// loopback port and return its base URL.
    async fn serve(home: &Path) -> String {
        let state: DashboardState = Arc::new(RuntimeState::new(31337, home.to_path_buf()));
        let app = crate::dashboard_api_kanban::routes().with_state(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}/api/plugins/kanban")
    }

    async fn get(url: &str) -> (u16, Value) {
        let response = reqwest::get(url).await.expect("transport");
        let status = response.status().as_u16();
        let body = response.json::<Value>().await.unwrap_or(Value::Null);
        (status, body)
    }

    fn create(db: &KanbanDb, spec: CreateTask, now: i64) -> String {
        db.create_task(&spec, now).expect("create task").id
    }

    /// Run one fixture statement with one or two text parameters
    /// (rusqlite implements `Params` per array size, not generically).
    fn exec<const N: usize>(db: &KanbanDb, sql: &str, params: [&str; N]) {
        db.with_connection(|conn| {
            match params.as_slice() {
                [a] => conn.execute(sql, [*a])?,
                [a, b] => conn.execute(sql, [*a, *b])?,
                other => panic!("unsupported fixture arity {}", other.len()),
            };
            Ok(())
        })
        .expect("fixture statement");
    }

    fn column<'a>(board: &'a Value, name: &str) -> Vec<&'a str> {
        board["columns"]
            .as_array()
            .expect("columns")
            .iter()
            .find(|c| c["name"] == name)
            .unwrap_or_else(|| panic!("column {name}"))["tasks"]
            .as_array()
            .expect("tasks")
            .iter()
            .map(|t| t["id"].as_str().expect("id"))
            .collect()
    }

    fn column_names(board: &Value) -> Vec<&str> {
        board["columns"]
            .as_array()
            .expect("columns")
            .iter()
            .map(|c| c["name"].as_str().expect("name"))
            .collect()
    }

    fn sorted(mut ids: Vec<String>) -> Vec<String> {
        ids.sort();
        ids
    }

    #[tokio::test]
    async fn board_columns_and_drawer_wire() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::create_dir_all(home.join("profiles").join("zed")).expect("profile dir");
        let db = KanbanDb::open(&home.join("kanban.db")).expect("open default board");

        // A finished parent with a hub below it; the hub has an
        // archived child (with a long summary) and an open child.
        let parent = create(
            &db,
            CreateTask {
                title: "finished parent".into(),
                assignee: Some("alice".into()),
                priority: 1,
                ..Default::default()
            },
            100,
        );
        exec(
            &db,
            "UPDATE tasks SET status = 'done', completed_at = 300, result = 'parent shipped' \
             WHERE id = ?1",
            [&parent],
        );
        let hub = create(
            &db,
            CreateTask {
                title: "hub".into(),
                tenant: Some("acme".into()),
                priority: 3,
                parents: vec![parent.clone()],
                ..Default::default()
            },
            110,
        );
        exec(
            &db,
            "UPDATE tasks SET status = 'ready' WHERE id = ?1",
            [&hub],
        );
        let archived_child = create(
            &db,
            CreateTask {
                title: "archived child".into(),
                assignee: Some("ghost".into()),
                tenant: Some("zeta".into()),
                parents: vec![hub.clone()],
                ..Default::default()
            },
            120,
        );
        let long_summary = "s".repeat(250);
        exec(
            &db,
            "INSERT INTO task_runs (task_id, status, started_at, ended_at, outcome, summary) \
             VALUES (?1, 'done', 121, 122, 'completed', ?2)",
            [&archived_child, &long_summary],
        );
        assert!(db.archive_task(&archived_child, 130).expect("archive"));
        let open_child = create(
            &db,
            CreateTask {
                title: "open child".into(),
                parents: vec![hub.clone()],
                ..Default::default()
            },
            125,
        );

        // Queue lanes and the done lane.
        let ready_low = create(
            &db,
            CreateTask {
                title: "ready low".into(),
                tenant: Some("beta".into()),
                priority: 1,
                ..Default::default()
            },
            140,
        );
        let ready_high = create(
            &db,
            CreateTask {
                title: "ready high".into(),
                priority: 2,
                ..Default::default()
            },
            150,
        );
        let triage = create(
            &db,
            CreateTask {
                title: "triage".into(),
                triage: true,
                ..Default::default()
            },
            160,
        );
        let blocked = create(
            &db,
            CreateTask {
                title: "blocked".into(),
                initial_blocked: true,
                ..Default::default()
            },
            170,
        );
        let mut by_status = Vec::new();
        for (offset, status) in ["scheduled", "running", "review"].into_iter().enumerate() {
            let id = create(
                &db,
                CreateTask {
                    title: status.into(),
                    ..Default::default()
                },
                180 + offset as i64,
            );
            exec(
                &db,
                "UPDATE tasks SET status = ?1 WHERE id = ?2",
                [status, &id],
            );
            by_status.push(id);
        }
        let review = by_status[2].clone();
        exec(
            &db,
            "UPDATE tasks SET workflow_template_id = 'wf-review', current_step_key = 'draft' \
             WHERE id = ?1",
            [&review],
        );
        let mut done_late = Vec::new();
        for (offset, title) in ["done a", "done b"].into_iter().enumerate() {
            let id = create(
                &db,
                CreateTask {
                    title: title.into(),
                    ..Default::default()
                },
                190 + offset as i64,
            );
            exec(
                &db,
                "UPDATE tasks SET status = 'done', completed_at = 500 WHERE id = ?1",
                [&id],
            );
            done_late.push(id);
        }
        let done_null = create(
            &db,
            CreateTask {
                title: "done without completion time".into(),
                ..Default::default()
            },
            195,
        );
        exec(
            &db,
            "UPDATE tasks SET status = 'done', completed_at = NULL WHERE id = ?1",
            [&done_null],
        );

        // Drawer history on the hub: two comments, one attachment and
        // two runs whose id order differs from their start order.
        db.add_comment(&hub, "michel", "first", 200)
            .expect("comment");
        db.add_comment(&hub, "alice", "second", 210)
            .expect("comment");
        db.store_attachment(
            &hub,
            &StoreAttachment {
                filename: "log.txt",
                stored_path: "/boards/default/attachments/hub/log.txt",
                content_type: Some("text/plain"),
                size: 12,
                uploaded_by: Some("michel"),
            },
            220,
        )
        .expect("attachment");
        exec(
            &db,
            "INSERT INTO task_runs (task_id, status, started_at, ended_at, outcome, summary) \
             VALUES (?1, 'done', 400, 450, 'completed', 'hub done')",
            [&hub],
        );
        exec(
            &db,
            "INSERT INTO task_runs (task_id, status, started_at) VALUES (?1, 'running', 350)",
            [&hub],
        );
        let run_ids: Vec<i64> = db
            .list_runs(&hub)
            .expect("runs")
            .iter()
            .map(|r| r.id)
            .collect();
        let (completed_run, running_run) = (run_ids[0], run_ids[1]);

        let base = serve(home).await;

        // ---- Board ----
        let (status, board) = get(&format!("{base}/board?board=default")).await;
        assert_eq!(status, 200, "{board}");
        assert_eq!(
            column_names(&board),
            vec![
                "triage",
                "todo",
                "scheduled",
                "ready",
                "running",
                "blocked",
                "review",
                "done"
            ]
        );
        assert_eq!(column(&board, "triage"), vec![triage.as_str()]);
        assert_eq!(column(&board, "todo"), vec![open_child.as_str()]);
        assert_eq!(column(&board, "scheduled"), vec![by_status[0].as_str()]);
        // Queue lane: priority DESC, then created_at ASC.
        assert_eq!(
            column(&board, "ready"),
            vec![hub.as_str(), ready_high.as_str(), ready_low.as_str()]
        );
        assert_eq!(column(&board, "running"), vec![by_status[1].as_str()]);
        assert_eq!(column(&board, "blocked"), vec![blocked.as_str()]);
        assert_eq!(column(&board, "review"), vec![review.as_str()]);
        // Done: completed_at DESC with nulls last, then id DESC.
        let mut tied = done_late.clone();
        tied.sort_by(|a, b| b.cmp(a));
        let mut expected_done: Vec<&str> = tied.iter().map(String::as_str).collect();
        expected_done.push(&parent);
        expected_done.push(&done_null);
        assert_eq!(column(&board, "done"), expected_done);
        assert_eq!(board["tenants"], json!(["acme", "beta", "zeta"]));
        // Installed profiles plus assignees of non-archived cards.
        assert_eq!(board["assignees"], json!(["alice", "default", "zed"]));
        assert_eq!(
            board["latest_event_id"],
            json!(db.latest_event_id().expect("cursor"))
        );
        assert!(board["now"].as_i64().expect("now") > 0);
        let hub_card = board["columns"][3]["tasks"][0].clone();
        assert_eq!(hub_card["id"], json!(hub));
        assert_eq!(
            hub_card["link_counts"],
            json!({"parents": 1, "children": 2})
        );
        assert_eq!(hub_card["comment_count"], 2);
        assert_eq!(hub_card["progress"], json!({"done": 0, "total": 2}));
        assert_eq!(hub_card["latest_summary"], "hub done");

        let (status, with_archived) =
            get(&format!("{base}/board?board=default&include_archived=true")).await;
        assert_eq!(status, 200);
        assert_eq!(column_names(&with_archived).last(), Some(&"archived"));
        assert_eq!(column_names(&with_archived).len(), 9);
        assert_eq!(
            column(&with_archived, "archived"),
            vec![archived_child.as_str()]
        );

        let (status, beta) = get(&format!("{base}/board?board=default&tenant=beta")).await;
        assert_eq!(status, 200);
        assert_eq!(column(&beta, "ready"), vec![ready_low.as_str()]);
        assert!(column(&beta, "done").is_empty());
        assert_eq!(beta["tenants"], json!(["acme", "beta", "zeta"]));

        let (status, overview) = get(&format!(
            "{base}/board?board=default&workflow_template_id=wf-review&current_step_key=draft"
        ))
        .await;
        assert_eq!(status, 200);
        let shown: usize = overview["columns"]
            .as_array()
            .expect("columns")
            .iter()
            .map(|c| c["tasks"].as_array().expect("tasks").len())
            .sum();
        assert_eq!(shown, 1);
        assert_eq!(column(&overview, "review"), vec![review.as_str()]);

        let (status, body) = get(&format!(
            "{base}/board?board=default&include_archived=maybe"
        ))
        .await;
        assert_eq!(status, 422);
        assert_eq!(body, json!({"detail": "invalid request parameters"}));
        let (status, body) = get(&format!("{base}/board?board=ghost")).await;
        assert_eq!(status, 404);
        assert_eq!(body, json!({"detail": "board 'ghost' does not exist"}));

        // ---- Drawer ----
        let (status, drawer) = get(&format!("{base}/tasks/{hub}?board=default")).await;
        assert_eq!(status, 200, "{drawer}");
        let mut keys: Vec<&str> = drawer
            .as_object()
            .expect("drawer")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            vec![
                "attachments",
                "child_results",
                "comments",
                "events",
                "link_tasks",
                "links",
                "runs",
                "task"
            ]
        );
        assert_eq!(drawer["task"]["id"], json!(hub));
        assert_eq!(drawer["task"]["status"], "ready");
        assert!(drawer["task"].get("link_counts").is_none());
        assert_eq!(drawer["comments"][0]["body"], "first");
        assert_eq!(
            drawer["comments"][1],
            json!({
                "id": drawer["comments"][1]["id"],
                "task_id": hub,
                "author": "alice",
                "body": "second",
                "created_at": 210,
            })
        );
        let events = drawer["events"].as_array().expect("events");
        assert!(!events.is_empty());
        assert!(events.iter().all(|e| e["task_id"] == json!(hub)));
        assert_eq!(drawer["attachments"][0]["filename"], "log.txt");
        assert_eq!(drawer["attachments"][0]["size"], 12);
        let children = sorted(vec![archived_child.clone(), open_child.clone()]);
        assert_eq!(
            drawer["links"],
            json!({"parents": [parent], "children": children})
        );
        let title_of = |id: &str| {
            if id == archived_child {
                ("archived child", "archived")
            } else {
                ("open child", "todo")
            }
        };
        let mut expected_link_tasks =
            vec![json!({"id": parent, "title": "finished parent", "status": "done"})];
        for id in &children {
            let (title, status) = title_of(id);
            expected_link_tasks.push(json!({"id": id, "title": title, "status": status}));
        }
        assert_eq!(drawer["link_tasks"], json!(expected_link_tasks));
        let mut expected_results = Vec::new();
        for id in &children {
            let (title, status) = title_of(id);
            let summary = if *id == archived_child {
                json!(long_summary)
            } else {
                Value::Null
            };
            expected_results.push(json!({
                "id": id,
                "title": title,
                "status": status,
                "latest_summary": summary,
                "result": null,
            }));
        }
        assert_eq!(drawer["child_results"], json!(expected_results));
        // Runs: started_at ASC, so the later-inserted running run first.
        let run_order: Vec<i64> = drawer["runs"]
            .as_array()
            .expect("runs")
            .iter()
            .map(|r| r["id"].as_i64().expect("run id"))
            .collect();
        assert_eq!(run_order, vec![running_run, completed_run]);

        let (status, by_status) = get(&format!(
            "{base}/tasks/{hub}?board=default&run_state_type=status&run_state_name=running"
        ))
        .await;
        assert_eq!(status, 200);
        assert_eq!(by_status["runs"].as_array().expect("runs").len(), 1);
        assert_eq!(by_status["runs"][0]["id"], running_run);
        let (status, by_outcome) = get(&format!(
            "{base}/tasks/{hub}?board=default&run_state_type=outcome&run_state_name=completed"
        ))
        .await;
        assert_eq!(status, 200);
        assert_eq!(by_outcome["runs"].as_array().expect("runs").len(), 1);
        assert_eq!(by_outcome["runs"][0]["id"], completed_run);

        // The archived child's drawer still opens.
        let (status, archived) = get(&format!("{base}/tasks/{archived_child}?board=default")).await;
        assert_eq!(status, 200);
        assert_eq!(archived["task"]["status"], "archived");
        assert_eq!(archived["links"]["parents"], json!([hub]));

        // Invalid run filters and a missing task.
        let (status, body) = get(&format!(
            "{base}/tasks/{hub}?board=default&run_state_type=status"
        ))
        .await;
        assert_eq!(status, 400);
        assert_eq!(
            body,
            json!({"detail": "run_state_type and run_state_name must be passed together or omitted"})
        );
        let (status, body) = get(&format!(
            "{base}/tasks/{hub}?board=default&run_state_name=running"
        ))
        .await;
        assert_eq!(status, 400);
        assert_eq!(
            body["detail"],
            "run_state_type and run_state_name must be passed together or omitted"
        );
        let (status, body) = get(&format!(
            "{base}/tasks/{hub}?board=default&run_state_type=phase&run_state_name=x"
        ))
        .await;
        assert_eq!(status, 400);
        assert_eq!(
            body,
            json!({"detail": "run_state_type must be 'status' or 'outcome'"})
        );
        let (status, body) = get(&format!("{base}/tasks/t_missing?board=default")).await;
        assert_eq!(status, 404);
        assert_eq!(body, json!({"detail": "task t_missing not found"}));
        let (status, _) = get(&format!("{base}/tasks/{hub}?board=ghost")).await;
        assert_eq!(status, 404);
    }
}
