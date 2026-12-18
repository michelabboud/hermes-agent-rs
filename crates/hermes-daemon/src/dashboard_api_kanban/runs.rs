//! Kanban run and active-worker reads: `GET /runs/{run_id}` (the
//! upstream Python plugin's `_require_run` and `get_run_endpoint`),
//! `GET /workers/active` (`list_active_workers`) and
//! `GET /runs/{run_id}/inspect` (`inspect_run_endpoint`).
//!
//! Both read the board the optional `board` query selects (the
//! [`board_call`] semantics every kanban read shares). The workers list
//! is what the board recorded — open runs with a worker PID on running
//! tasks — and never probes a process: live status belongs to the run
//! inspection endpoint, which reads only the run's own recorded worker
//! and only after its start fingerprint matches
//! ([`crate::kanban_process_inspect`]).

use axum::Json;
use axum::Router;
use axum::extract::rejection::{PathRejection, QueryRejection};
use axum::extract::{Path as AxPath, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use hermes_kanban::{KanbanDb, TaskRun, now_unix};
use serde::Deserialize;
use serde_json::{Value, json};

use super::wire::run_json;
use super::{KResult, board_call, detail, path_params, query_params, storage_error};
use crate::dashboard_api::DashboardState;
use crate::kanban_process_inspect::inspect_worker;

/// Full path of the single-run read.
const RUN_PATH: &str = "/api/plugins/kanban/runs/{run_id}";
/// Full path of the recorded active-workers list.
const ACTIVE_WORKERS_PATH: &str = "/api/plugins/kanban/workers/active";
/// Full path of the recorded worker's live inspection.
const INSPECT_PATH: &str = "/api/plugins/kanban/runs/{run_id}/inspect";

/// Query of both reads: only the board selector. Unknown parameters
/// are ignored.
#[derive(Debug, Default, Deserialize)]
struct BoardQuery {
    board: Option<String>,
}

/// The run with `run_id`, or 404 `run <id> not found`.
fn require_run(db: &KanbanDb, run_id: i64) -> KResult<TaskRun> {
    db.get_run(run_id)
        .map_err(storage_error)?
        .ok_or_else(|| detail(StatusCode::NOT_FOUND, format!("run {run_id} not found")))
}

/// `GET /api/plugins/kanban/runs/{run_id}` → `{"run": Run}`.
async fn get_run(
    State(state): State<DashboardState>,
    run_id: Result<AxPath<i64>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> Response {
    match run_response(state, run_id, query).await {
        Ok(body) => Json(body).into_response(),
        Err(response) => response,
    }
}

async fn run_response(
    state: DashboardState,
    run_id: Result<AxPath<i64>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> KResult<Value> {
    let run_id = path_params(run_id)?;
    let query = query_params(query)?;
    board_call(state, query.board, move |_board, db| {
        let run = require_run(&db, run_id)?;
        Ok(json!({ "run": run_json(&run) }))
    })
    .await
}

/// `GET /api/plugins/kanban/workers/active` →
/// `{"workers": [row], "count": int, "checked_at": int}`.
async fn list_active_workers(
    State(state): State<DashboardState>,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> Response {
    match active_workers_response(state, query).await {
        Ok(body) => Json(body).into_response(),
        Err(response) => response,
    }
}

async fn active_workers_response(
    state: DashboardState,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> KResult<Value> {
    let query = query_params(query)?;
    board_call(state, query.board, move |_board, db| {
        let workers = db.active_worker_rows().map_err(storage_error)?;
        Ok(json!({
            "count": workers.len(),
            "workers": workers,
            "checked_at": now_unix(),
        }))
    })
    .await
}

/// `GET /api/plugins/kanban/runs/{run_id}/inspect` → always 200 with
/// the [`inspect_worker`] body; an unknown run is a 404.
async fn inspect_run(
    State(state): State<DashboardState>,
    run_id: Result<AxPath<i64>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> Response {
    match inspect_response(state, run_id, query).await {
        Ok(body) => Json(body).into_response(),
        Err(response) => response,
    }
}

async fn inspect_response(
    state: DashboardState,
    run_id: Result<AxPath<i64>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> KResult<Value> {
    let run_id = path_params(run_id)?;
    let query = query_params(query)?;
    // The `/proc` reads are blocking; they run inside the board call's
    // blocking task, after the run row is loaded.
    board_call(state, query.board, move |_board, db| {
        let run = require_run(&db, run_id)?;
        Ok(inspect_worker(&run))
    })
    .await
}

/// The run, inspection and active-worker routes, by exact full path.
pub fn routes() -> Router<DashboardState> {
    Router::new()
        .route(RUN_PATH, get(get_run))
        .route(INSPECT_PATH, get(inspect_run))
        .route(ACTIVE_WORKERS_PATH, get(list_active_workers))
}

#[cfg(test)]
mod tests {
    use crate::dashboard_api::DashboardState;
    use crate::state::RuntimeState;
    use hermes_kanban::{CreateTask, KanbanDb};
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

    fn create(db: &KanbanDb, title: &str, assignee: &str, now: i64) -> String {
        db.create_task(
            &CreateTask {
                title: title.into(),
                assignee: Some(assignee.into()),
                ..Default::default()
            },
            now,
        )
        .expect("create task")
        .id
    }

    fn set_status(db: &KanbanDb, task_id: &str, status: &str) {
        db.with_connection(|conn| {
            conn.execute(
                "UPDATE tasks SET status = ?1 WHERE id = ?2",
                [status, task_id],
            )?;
            Ok(())
        })
        .expect("set status");
    }

    /// SQL literal for an optional fixture integer.
    fn int_or_null(value: Option<i64>) -> String {
        value.map_or_else(|| "NULL".to_owned(), |v| v.to_string())
    }

    /// Insert one run row; `ended_at: None` leaves it open. Text values
    /// are bound; the fixture's own integers are inlined because this
    /// crate binds through `hermes-kanban` without naming `rusqlite`.
    fn insert_run(
        db: &KanbanDb,
        task_id: &str,
        pid: Option<i64>,
        started_at: i64,
        ended_at: Option<i64>,
        lock: &str,
    ) -> i64 {
        let (status, outcome) = match ended_at {
            Some(_) => ("completed", "completed"),
            None => ("running", ""),
        };
        let sql = format!(
            "INSERT INTO task_runs (task_id, profile, status, claim_lock, claim_expires, \
                 worker_pid, max_runtime_seconds, last_heartbeat_at, started_at, ended_at, \
                 outcome, metadata) \
             VALUES (?1, 'builder', ?2, ?3, {expires}, {pid}, 600, {heartbeat}, {started_at}, \
                 {ended}, NULLIF(?4, ''), '{{\"k\":1}}')",
            expires = started_at + 900,
            pid = int_or_null(pid),
            heartbeat = started_at + 5,
            ended = int_or_null(ended_at),
        );
        db.with_connection(|conn| {
            conn.execute(&sql, [task_id, status, lock, outcome])?;
            Ok(conn.last_insert_rowid())
        })
        .expect("insert run")
    }

    #[tokio::test]
    async fn active_workers_exclude_closed_and_run_lookup() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        let db = KanbanDb::open(&home.join("kanban.db")).expect("open default board");

        // Task A runs with a recorded worker; its earlier attempt ended.
        let a = create(&db, "worker task", "builder", 100);
        set_status(&db, &a, "running");
        let closed = insert_run(&db, &a, Some(1111), 110, Some(150), "lock-old");
        let open = insert_run(&db, &a, Some(4242), 200, None, "lock-a");
        // Task B runs but its open run never recorded a PID.
        let b = create(&db, "no pid task", "builder", 101);
        set_status(&db, &b, "running");
        insert_run(&db, &b, None, 190, None, "lock-b");
        // Task C has an open PID run but the task is no longer running.
        let c = create(&db, "stale task", "reviewer", 102);
        set_status(&db, &c, "ready");
        insert_run(&db, &c, Some(5151), 180, None, "lock-c");
        drop(db);

        let base = serve(&home).await;
        let before = hermes_kanban::now_unix();
        let (status, body) = get(&format!("{base}/workers/active")).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["count"], 1);
        let checked_at = body["checked_at"].as_i64().expect("checked_at");
        assert!(checked_at >= before);
        assert_eq!(
            body["workers"],
            json!([{
                "run_id": open,
                "task_id": a,
                "task_title": "worker task",
                "task_status": "running",
                "task_assignee": "builder",
                "profile": "builder",
                "worker_pid": 4242,
                "started_at": 200,
                "claim_lock": "lock-a",
                "claim_expires": 1100,
                "last_heartbeat_at": 205,
                "max_runtime_seconds": 600,
            }])
        );

        // Board selection applies: the default board by slug, and an
        // unknown board is a 404 from the selector.
        let (status, body) = get(&format!("{base}/workers/active?board=default")).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["count"], 1);
        let (status, _) = get(&format!("{base}/workers/active?board=nope")).await;
        assert_eq!(status, 404);

        // The closed run is still retrievable by id, in run_json shape.
        let (status, body) = get(&format!("{base}/runs/{closed}")).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["run"]["id"], closed);
        assert_eq!(body["run"]["task_id"], a.as_str());
        assert_eq!(body["run"]["ended_at"], 150);
        assert_eq!(body["run"]["worker_pid"], 1111);
        assert_eq!(body["run"]["outcome"], "completed");
        assert_eq!(body["run"]["metadata"], json!({ "k": 1 }));
        assert!(body["run"].get("worker_started_at").is_none());
        let (status, body) = get(&format!("{base}/runs/{open}?board=default")).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["run"]["ended_at"], Value::Null);

        // Unknown run: 404 with the upstream detail; a non-integer id is
        // a 422; an unknown board is a 404.
        let missing = open + 1000;
        let (status, body) = get(&format!("{base}/runs/{missing}")).await;
        assert_eq!(status, 404);
        assert_eq!(
            body,
            json!({ "detail": format!("run {missing} not found") })
        );
        let (status, body) = get(&format!("{base}/runs/abc")).await;
        assert_eq!(status, 422);
        assert_eq!(body, json!({ "detail": "invalid request parameters" }));
        let (status, _) = get(&format!("{base}/runs/{closed}?board=nope")).await;
        assert_eq!(status, 404);
    }

    #[tokio::test]
    async fn inspect_route_reports_recorded_worker_identity() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        let db = KanbanDb::open(&home.join("kanban.db")).expect("open default board");
        let task = create(&db, "inspect task", "builder", 100);
        set_status(&db, &task, "running");
        let ended = insert_run(&db, &task, Some(1111), 110, Some(150), "lock-old");
        let no_pid = insert_run(&db, &task, None, 190, None, "lock-b");
        // An open run whose worker never stamped a fingerprint.
        let unstamped = insert_run(&db, &task, Some(4242), 200, None, "lock-a");
        // This test process itself, stamped with its own fingerprint:
        // the only real PID the test ever inspects.
        let own_pid = std::process::id();
        let own = insert_run(&db, &task, Some(i64::from(own_pid)), 210, None, "lock-own");
        let own_start = crate::pid_lock::process_start_time(own_pid);
        if let Some(started) = own_start {
            let sql =
                format!("UPDATE task_runs SET worker_started_at = {started} WHERE id = {own}");
            db.with_connection(|conn| {
                conn.execute(&sql, [])?;
                Ok(())
            })
            .expect("stamp fingerprint");
        }
        drop(db);

        let base = serve(&home).await;
        let (status, body) = get(&format!("{base}/runs/{ended}/inspect")).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body,
            json!({"run_id": ended, "alive": false, "reason": "run already ended"})
        );
        let (status, body) = get(&format!("{base}/runs/{no_pid}/inspect?board=default")).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body,
            json!({"run_id": no_pid, "alive": false, "reason": "no worker_pid recorded"})
        );
        let (status, body) = get(&format!("{base}/runs/{unstamped}/inspect")).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body,
            json!({"run_id": unstamped, "alive": false, "pid": 4242,
                   "reason": "worker identity unavailable"})
        );

        let (status, body) = get(&format!("{base}/runs/{own}/inspect")).await;
        assert_eq!(status, 200, "{body}");
        if cfg!(target_os = "linux") {
            assert!(own_start.is_some(), "Linux yields a fingerprint");
            assert_eq!(body["alive"], true, "{body}");
            assert_eq!(body["pid"], i64::from(own_pid));
            assert_eq!(body["cmdline"], json!([]));
            assert_eq!(body["cpu_percent"], Value::Null);
            assert!(body["num_threads"].as_i64().is_some(), "{body}");
        } else {
            assert_eq!(body["alive"], false, "{body}");
            assert_eq!(body["reason"], "worker identity unavailable");
        }

        // Unknown run: the shared 404; a non-integer id: 422; an
        // unknown board: 404.
        let missing = own + 1000;
        let (status, body) = get(&format!("{base}/runs/{missing}/inspect")).await;
        assert_eq!(status, 404);
        assert_eq!(
            body,
            json!({ "detail": format!("run {missing} not found") })
        );
        let (status, _) = get(&format!("{base}/runs/abc/inspect")).await;
        assert_eq!(status, 422);
        let (status, _) = get(&format!("{base}/runs/{own}/inspect?board=nope")).await;
        assert_eq!(status, 404);
    }
}
