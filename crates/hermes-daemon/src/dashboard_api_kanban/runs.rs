//! Kanban run and active-worker reads: `GET /runs/{run_id}` (the
//! upstream Python plugin's `_require_run` and `get_run_endpoint`),
//! `GET /workers/active` (`list_active_workers`) and
//! `GET /runs/{run_id}/inspect` (`inspect_run_endpoint`); and the
//! operator actions `POST /runs/{run_id}/terminate`
//! (`terminate_run_endpoint`), `POST /tasks/{task_id}/reclaim`
//! (`reclaim_task_endpoint`) and `POST /tasks/{task_id}/reassign`
//! (`reassign_task_endpoint`).
//!
//! Every route works on the board the optional `board` query selects
//! (the [`board_call`] semantics every kanban call shares). The
//! operator actions end claims only through the kernel's fenced
//! reclaim: unlike upstream, the daemon never signals a worker
//! process. A reclaimed worker stops when its heartbeat
//! (`ProductionKanbanWorker::spawn_heartbeat`) next finds the lease
//! gone — up to one heartbeat interval later. The workers list
//! is what the board recorded — open runs with a worker PID on running
//! tasks — and never probes a process: live status belongs to the run
//! inspection endpoint, which reads only the run's own recorded worker
//! and only after its start fingerprint matches
//! ([`crate::kanban_process_inspect`]).

use axum::Json;
use axum::Router;
use axum::extract::rejection::{JsonRejection, PathRejection, QueryRejection};
use axum::extract::{Path as AxPath, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use hermes_kanban::{KanbanDb, TaskRun, now_unix};
use serde::Deserialize;
use serde_json::{Value, json};

use super::wire::run_json;
use super::{KResult, board_call, detail, json_body, path_params, query_params, storage_error};
use crate::dashboard_api::DashboardState;
use crate::kanban_process_inspect::inspect_worker;

/// Full path of the single-run read.
const RUN_PATH: &str = "/api/plugins/kanban/runs/{run_id}";
/// Full path of the recorded active-workers list.
const ACTIVE_WORKERS_PATH: &str = "/api/plugins/kanban/workers/active";
/// Full path of the recorded worker's live inspection.
const INSPECT_PATH: &str = "/api/plugins/kanban/runs/{run_id}/inspect";
/// Full path of the operator's run termination.
const TERMINATE_PATH: &str = "/api/plugins/kanban/runs/{run_id}/terminate";
/// Full path of the operator's task reclaim.
const RECLAIM_PATH: &str = "/api/plugins/kanban/tasks/{task_id}/reclaim";
/// Full path of the operator's task reassignment.
const REASSIGN_PATH: &str = "/api/plugins/kanban/tasks/{task_id}/reassign";

/// Query of every route here: only the board selector. Unknown
/// parameters are ignored.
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

/// `POST /runs/{run_id}/terminate` and `POST /tasks/{task_id}/reclaim`
/// body (upstream `ReclaimBody`). The whole body is optional: a request
/// without a JSON content type reclaims with no reason.
#[derive(Debug, Default, Deserialize)]
struct ReclaimBody {
    reason: Option<String>,
}

/// `POST /tasks/{task_id}/reassign` body (upstream `ReassignBody`).
/// An absent, null or blank `profile` unassigns. `reclaim_first`
/// rejects an explicit `null`, as Pydantic's `bool = False` does.
#[derive(Debug, Deserialize)]
struct ReassignBody {
    profile: Option<String>,
    #[serde(default)]
    reclaim_first: bool,
    reason: Option<String>,
}

/// An optional JSON body: no JSON content type is `T::default()`; a
/// body that is present but malformed is the shared extractor mapping
/// ([`json_body`]: 422, or the 413 of an oversized body).
fn optional_body<T: Default>(extracted: Result<Option<Json<T>>, JsonRejection>) -> KResult<T> {
    match extracted {
        Ok(Some(Json(value))) => Ok(value),
        Ok(None) => Ok(T::default()),
        Err(rejection) => json_body(Err(rejection)),
    }
}

/// The assignee a reassignment stores for `profile`: trimmed and
/// lowercased, blank meaning unassigned — the kernel's (and Python's
/// `_canonical_assignee`) normalization, reported as written.
fn stored_assignee(profile: Option<&str>) -> Option<String> {
    profile
        .map(|p| p.trim().to_lowercase())
        .filter(|p| !p.is_empty())
}

/// A handler result as a response.
fn respond(result: KResult<Value>) -> Response {
    match result {
        Ok(body) => Json(body).into_response(),
        Err(response) => response,
    }
}

/// `POST /api/plugins/kanban/runs/{run_id}/terminate` →
/// `{"ok": true, "run_id": int, "task_id": str}`.
///
/// Reclaims the task's claim fenced on exactly this run. Termination
/// is cooperative: the daemon never signals the worker process; the
/// worker observes the lost lease on its next heartbeat and its late
/// result cannot book into a replacement run. Success therefore means
/// the durable claim ended, not that the process already exited.
async fn terminate_run(
    State(state): State<DashboardState>,
    run_id: Result<AxPath<i64>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
    body: Result<Option<Json<ReclaimBody>>, JsonRejection>,
) -> Response {
    respond(terminate_response(state, run_id, query, body).await)
}

async fn terminate_response(
    state: DashboardState,
    run_id: Result<AxPath<i64>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
    body: Result<Option<Json<ReclaimBody>>, JsonRejection>,
) -> KResult<Value> {
    let run_id = path_params(run_id)?;
    let query = query_params(query)?;
    let body = optional_body(body)?;
    board_call(state, query.board, move |_board, db| {
        let run = require_run(&db, run_id)?;
        if run.ended_at.is_some() {
            return Err(detail(
                StatusCode::CONFLICT,
                format!("run {run_id} already ended"),
            ));
        }
        let reclaimed = db
            .reclaim_dashboard_run(
                &run.task_id,
                Some(run_id),
                body.reason.as_deref(),
                now_unix(),
            )
            .map_err(storage_error)?;
        if !reclaimed {
            return Err(detail(
                StatusCode::CONFLICT,
                format!(
                    "cannot terminate run {run_id}: task {} is no longer in a \
                     reclaimable state",
                    run.task_id
                ),
            ));
        }
        Ok(json!({ "ok": true, "run_id": run_id, "task_id": run.task_id }))
    })
    .await
}

/// `POST /api/plugins/kanban/tasks/{task_id}/reclaim` →
/// `{"ok": true, "task_id": str}`: ends whatever claim is current,
/// with the same cooperative stop as [`terminate_run`].
async fn reclaim_task(
    State(state): State<DashboardState>,
    task_id: Result<AxPath<String>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
    body: Result<Option<Json<ReclaimBody>>, JsonRejection>,
) -> Response {
    respond(reclaim_response(state, task_id, query, body).await)
}

async fn reclaim_response(
    state: DashboardState,
    task_id: Result<AxPath<String>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
    body: Result<Option<Json<ReclaimBody>>, JsonRejection>,
) -> KResult<Value> {
    let task_id = path_params(task_id)?;
    let query = query_params(query)?;
    let body = optional_body(body)?;
    board_call(state, query.board, move |_board, db| {
        let reclaimed = db
            .reclaim_dashboard_run(&task_id, None, body.reason.as_deref(), now_unix())
            .map_err(storage_error)?;
        if !reclaimed {
            return Err(detail(
                StatusCode::CONFLICT,
                format!(
                    "cannot reclaim {task_id}: not in a claimable state \
                     (not running, or unknown id)"
                ),
            ));
        }
        Ok(json!({ "ok": true, "task_id": task_id }))
    })
    .await
}

/// `POST /api/plugins/kanban/tasks/{task_id}/reassign` →
/// `{"ok": true, "task_id": str, "assignee": str|null}`. With
/// `reclaim_first`, a running task's claim is reclaimed and the
/// assignee changed in one kernel transaction.
async fn reassign_task(
    State(state): State<DashboardState>,
    task_id: Result<AxPath<String>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
    body: Result<Json<ReassignBody>, JsonRejection>,
) -> Response {
    respond(reassign_response(state, task_id, query, body).await)
}

async fn reassign_response(
    state: DashboardState,
    task_id: Result<AxPath<String>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
    body: Result<Json<ReassignBody>, JsonRejection>,
) -> KResult<Value> {
    let task_id = path_params(task_id)?;
    let query = query_params(query)?;
    let body = json_body(body)?;
    board_call(state, query.board, move |_board, db| {
        let reassigned = db
            .reassign_dashboard_task(
                &task_id,
                body.profile.as_deref(),
                body.reclaim_first,
                body.reason.as_deref(),
                now_unix(),
            )
            .map_err(storage_error)?;
        if !reassigned {
            return Err(detail(
                StatusCode::CONFLICT,
                format!(
                    "cannot reassign {task_id}: unknown id, or still running \
                     (pass reclaim_first=true to release the claim first)"
                ),
            ));
        }
        let assignee = stored_assignee(body.profile.as_deref());
        Ok(json!({ "ok": true, "task_id": task_id, "assignee": assignee }))
    })
    .await
}

/// The run, inspection, active-worker and operator-action routes, by
/// exact full path.
pub fn routes() -> Router<DashboardState> {
    Router::new()
        .route(RUN_PATH, get(get_run))
        .route(INSPECT_PATH, get(inspect_run))
        .route(ACTIVE_WORKERS_PATH, get(list_active_workers))
        .route(TERMINATE_PATH, post(terminate_run))
        .route(RECLAIM_PATH, post(reclaim_task))
        .route(REASSIGN_PATH, post(reassign_task))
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

    async fn post(url: &str, body: Option<Value>) -> (u16, Value) {
        let request = reqwest::Client::new().post(url);
        let request = match body {
            Some(body) => request.json(&body),
            None => request,
        };
        let response = request.send().await.expect("transport");
        let status = response.status().as_u16();
        let body = response.json::<Value>().await.unwrap_or(Value::Null);
        (status, body)
    }

    /// Claim `task_id` through the kernel (a real lease and open run)
    /// and return the run id.
    fn claim(db: &KanbanDb, task_id: &str, now: i64) -> i64 {
        db.claim_task(task_id, Some("worker"), 3600, None, now)
            .expect("claim")
            .expect("claim won")
            .run_id
    }

    /// `(status, claim_lock, current_run_id, assignee)` of a task.
    fn task_state(
        home: &Path,
        task_id: &str,
    ) -> (String, Option<String>, Option<i64>, Option<String>) {
        let db = KanbanDb::open(&home.join("kanban.db")).expect("reopen board");
        let task = db.get_task(task_id).expect("load").expect("task exists");
        (
            task.status.as_str().to_owned(),
            task.claim_lock,
            task.current_run_id,
            task.assignee,
        )
    }

    #[tokio::test]
    async fn operator_run_refusals_and_reassign() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        let db = KanbanDb::open(&home.join("kanban.db")).expect("open default board");
        let now = hermes_kanban::now_unix();

        // Task A: a first run reclaimed (ended), then a live second run,
        // plus an open run row that is not the task's current run.
        let a = create(&db, "terminate me", "builder", now);
        let ended = claim(&db, &a, now);
        assert!(db.reclaim_task(&a, Some("setup"), now).expect("reclaim"));
        let live = claim(&db, &a, now);
        let stray = insert_run(&db, &a, None, now, None, "lock-stray");
        // Task B: idle (ready, never claimed).
        let b = create(&db, "idle task", "builder", now);
        // Task C: running, for the plain task reclaim.
        let c = create(&db, "reclaim me", "builder", now);
        let c_run = claim(&db, &c, now);
        // Task D: ready, for assign then clear.
        let d = create(&db, "assign me", "builder", now);
        // Task E: running, for reassign with and without reclaim_first.
        let e = create(&db, "move me", "builder", now);
        claim(&db, &e, now);
        drop(db);

        let base = serve(&home).await;

        // -- terminate -------------------------------------------------
        let missing = stray + 1000;
        let (status, body) = post(&format!("{base}/runs/{missing}/terminate"), None).await;
        assert_eq!(status, 404, "{body}");
        assert_eq!(
            body,
            json!({ "detail": format!("run {missing} not found") })
        );
        let (status, body) = post(&format!("{base}/runs/{ended}/terminate"), None).await;
        assert_eq!(status, 409, "{body}");
        assert_eq!(
            body,
            json!({ "detail": format!("run {ended} already ended") })
        );
        // An open run the task has moved past is refused by the fence and
        // leaves the live claim untouched.
        let (status, body) = post(
            &format!("{base}/runs/{stray}/terminate"),
            Some(json!({ "reason": "stale click" })),
        )
        .await;
        assert_eq!(status, 409, "{body}");
        assert_eq!(
            body,
            json!({ "detail": format!(
                "cannot terminate run {stray}: task {a} is no longer in a reclaimable state"
            ) })
        );
        let (task_status, lock, current, _) = task_state(&home, &a);
        assert_eq!(task_status, "running");
        assert!(lock.is_some());
        assert_eq!(current, Some(live));
        // Malformed id, malformed body and an unknown board.
        let (status, _) = post(&format!("{base}/runs/abc/terminate"), None).await;
        assert_eq!(status, 422);
        let (status, _) = post(
            &format!("{base}/runs/{live}/terminate"),
            Some(json!({ "reason": 7 })),
        )
        .await;
        assert_eq!(status, 422);
        let (status, _) = post(&format!("{base}/runs/{live}/terminate?board=nope"), None).await;
        assert_eq!(status, 404);
        // The exact live run terminates: the durable claim ends.
        let (status, body) = post(
            &format!("{base}/runs/{live}/terminate?board=default"),
            Some(json!({ "reason": "operator stop" })),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body, json!({ "ok": true, "run_id": live, "task_id": a }));
        let (task_status, lock, _, _) = task_state(&home, &a);
        assert_ne!(task_status, "running");
        assert_eq!(lock, None);
        let (_, run) = get(&format!("{base}/runs/{live}")).await;
        assert_eq!(run["run"]["status"], "reclaimed", "{run}");
        assert!(run["run"]["ended_at"].as_i64().is_some(), "{run}");
        // A second terminate of the same run is now an ended run.
        let (status, body) = post(&format!("{base}/runs/{live}/terminate"), None).await;
        assert_eq!(status, 409, "{body}");
        assert_eq!(
            body,
            json!({ "detail": format!("run {live} already ended") })
        );

        // -- reclaim ---------------------------------------------------
        for id in [b.as_str(), "t_missing"] {
            let (status, body) = post(&format!("{base}/tasks/{id}/reclaim"), None).await;
            assert_eq!(status, 409, "{body}");
            assert_eq!(
                body,
                json!({ "detail": format!(
                    "cannot reclaim {id}: not in a claimable state (not running, or unknown id)"
                ) })
            );
        }
        let (status, _) = post(&format!("{base}/tasks/{c}/reclaim?board=nope"), None).await;
        assert_eq!(status, 404);
        let (status, body) = post(&format!("{base}/tasks/{c}/reclaim"), None).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body, json!({ "ok": true, "task_id": c }));
        let (task_status, lock, _, _) = task_state(&home, &c);
        assert_ne!(task_status, "running");
        assert_eq!(lock, None);
        let (_, run) = get(&format!("{base}/runs/{c_run}")).await;
        assert_eq!(run["run"]["status"], "reclaimed", "{run}");

        // -- reassign --------------------------------------------------
        let (status, body) = post(
            &format!("{base}/tasks/{d}/reassign"),
            Some(json!({ "profile": "  Reviewer " })),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body,
            json!({ "ok": true, "task_id": d, "assignee": "reviewer" })
        );
        assert_eq!(task_state(&home, &d).3.as_deref(), Some("reviewer"));
        let (status, body) = post(
            &format!("{base}/tasks/{d}/reassign"),
            Some(json!({ "profile": "" })),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body, json!({ "ok": true, "task_id": d, "assignee": null }));
        assert_eq!(task_state(&home, &d).3, None);
        let (status, body) = post(
            &format!("{base}/tasks/{d}/reassign"),
            Some(json!({ "profile": "builder" })),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        let (status, body) = post(
            &format!("{base}/tasks/{d}/reassign"),
            Some(json!({ "profile": null })),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["assignee"], Value::Null);
        assert_eq!(task_state(&home, &d).3, None);

        // A running task refuses without reclaim_first, and changes
        // nothing; with it, the claim ends and the assignee moves.
        let refused = |id: &str| {
            json!({ "detail": format!(
                "cannot reassign {id}: unknown id, or still running \
                 (pass reclaim_first=true to release the claim first)"
            ) })
        };
        let (status, body) = post(
            &format!("{base}/tasks/{e}/reassign"),
            Some(json!({ "profile": "reviewer" })),
        )
        .await;
        assert_eq!(status, 409, "{body}");
        assert_eq!(body, refused(&e));
        let (task_status, lock, _, assignee) = task_state(&home, &e);
        assert_eq!(task_status, "running");
        assert!(lock.is_some());
        assert_eq!(assignee.as_deref(), Some("builder"));
        let (status, body) = post(
            &format!("{base}/tasks/t_missing/reassign"),
            Some(json!({ "profile": "reviewer", "reclaim_first": true })),
        )
        .await;
        assert_eq!(status, 409, "{body}");
        assert_eq!(body, refused("t_missing"));
        let (status, _) = post(
            &format!("{base}/tasks/{e}/reassign"),
            Some(json!({ "reclaim_first": "yes" })),
        )
        .await;
        assert_eq!(status, 422);
        let (status, _) = post(
            &format!("{base}/tasks/{e}/reassign?board=nope"),
            Some(json!({ "profile": "reviewer", "reclaim_first": true })),
        )
        .await;
        assert_eq!(status, 404);
        let (status, body) = post(
            &format!("{base}/tasks/{e}/reassign"),
            Some(json!({ "profile": "reviewer", "reclaim_first": true, "reason": "handoff" })),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body,
            json!({ "ok": true, "task_id": e, "assignee": "reviewer" })
        );
        let (task_status, lock, _, assignee) = task_state(&home, &e);
        assert_ne!(task_status, "running");
        assert_eq!(lock, None);
        assert_eq!(assignee.as_deref(), Some("reviewer"));
    }
}
