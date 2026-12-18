//! Kanban card writes (K05): `POST /tasks`, `DELETE /tasks/{task_id}`,
//! `POST /tasks/{task_id}/comments`, `POST /links` and `DELETE /links`
//! — the upstream Python plugin's `create_task`, `delete_task`,
//! `add_comment`, `add_link` and `delete_link`.
//!
//! Every route takes the optional `?board=` selector and does all of
//! its work in one [`board_call`]: no step here waits on anything but
//! the board's own database and the profile's `board.json` /
//! `projects.db`, so nothing needs a pinned second call.
//!
//! Create resolves the project link the way upstream
//! `kanban_db.create_task` does before the kernel sees it: an omitted
//! `project_id` inherits the board's project unless the request asks
//! for an explicit `scratch` workspace; an empty one opts out; a
//! non-empty one is resolved read-only by id, then slug. A link that
//! does not resolve is dropped (upstream), but a projects store that
//! cannot be read refuses the create with a scrubbed 500 instead of
//! silently creating an unlinked card. A `dir` or `worktree` task with
//! no path of its own, and none supplied by a resolved project, takes
//! the board's `default_workdir`. The create API carries no PR fields,
//! so the kernel's PR-completion gate (and its observed-head check) is
//! untouched by this surface.

use axum::Json;
use axum::Router;
use axum::extract::rejection::{JsonRejection, PathRejection, QueryRejection};
use axum::extract::{Path as AxPath, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, post};
use hermes_kanban::{
    BoardFilter, CreateTask, KanbanDb, KanbanError, ResolvedProject, Task, TaskStatus, now_unix,
    resolve_project_link,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::read::require_task;
use super::wire::task_json;
use super::{KResult, board_call, detail, json_body, path_params, query_params, storage_error};
use crate::dashboard_api::DashboardState;
use crate::kanban_boards::{BoardMeta, BoardRef, read_meta};

/// Full path of task creation.
const TASKS_PATH: &str = "/api/plugins/kanban/tasks";
/// Full path of task deletion (shares its path with the drawer read).
const TASK_PATH: &str = "/api/plugins/kanban/tasks/{task_id}";
/// Full path of comment creation.
const COMMENTS_PATH: &str = "/api/plugins/kanban/tasks/{task_id}/comments";
/// Full path of link creation and removal.
const LINKS_PATH: &str = "/api/plugins/kanban/links";

/// The `created_by` stamp of every dashboard-created task, and the
/// author of a comment posted without one (upstream literals).
const DASHBOARD_ACTOR: &str = "dashboard";

/// The projects store in the profile home (owned by the projects
/// component; read here read-only, never created).
const PROJECTS_DB_FILE: &str = "projects.db";

/// Workspace kinds named by the project and workdir inheritance rules.
const WORKSPACE_SCRATCH: &str = "scratch";
const WORKSPACE_WORKTREE: &str = "worktree";
const WORKSPACE_DIR: &str = "dir";

/// Detail for a comment whose body is empty or whitespace.
const COMMENT_BODY_REQUIRED_DETAIL: &str = "body is required";

/// Upstream `_check_dispatcher_presence` guidance when no gateway
/// dispatcher serves the board, verbatim.
const NO_DISPATCHER_WARNING: &str = "No gateway is running — the task will sit in 'ready' \
    until you start it. Run:\n    hermes gateway start\nThe gateway hosts an embedded \
    dispatcher (tick interval 60s by default); your task will be picked up on the next tick \
    after the gateway comes up.";

/// `?board=` on every route here. Unknown parameters are ignored.
#[derive(Debug, Default, Deserialize)]
struct BoardQuery {
    board: Option<String>,
}

/// `DELETE /links` query: both ids are required.
#[derive(Debug, Deserialize)]
struct UnlinkQuery {
    parent_id: String,
    child_id: String,
    board: Option<String>,
}

/// `POST /tasks` body (upstream `CreateTaskBody`). Nullable fields are
/// `Option`; the defaulted ones reject an explicit `null`, as Pydantic
/// does. Unknown fields are ignored. There are deliberately no PR
/// fields: the create API never records an expected or observed head.
#[derive(Debug, Deserialize)]
pub(crate) struct CreateTaskBody {
    title: String,
    body: Option<String>,
    assignee: Option<String>,
    tenant: Option<String>,
    #[serde(default)]
    priority: i64,
    workspace_kind: Option<String>,
    workspace_path: Option<String>,
    #[serde(default)]
    parents: Vec<String>,
    #[serde(default)]
    triage: bool,
    idempotency_key: Option<String>,
    max_runtime_seconds: Option<i64>,
    skills: Option<Vec<String>>,
    #[serde(default)]
    goal_mode: bool,
    goal_max_turns: Option<i64>,
    model_override: Option<String>,
    provider_override: Option<String>,
    reasoning_effort: Option<String>,
    project_id: Option<String>,
}

/// `POST /tasks/{task_id}/comments` body (upstream `CommentBody`).
#[derive(Debug, Deserialize)]
struct CommentBody {
    body: String,
    author: Option<String>,
}

/// `POST /links` body (upstream `LinkBody`).
#[derive(Debug, Deserialize)]
struct LinkBody {
    parent_id: String,
    child_id: String,
}

/// Map a kernel refusal of caller input to a 400 carrying the kernel's
/// own message (upstream `_value_error_400`); anything else is a
/// scrubbed 500.
fn kernel_error(error: KanbanError) -> Response {
    match error {
        KanbanError::InvalidInput(message) => detail(StatusCode::BAD_REQUEST, message),
        refused @ KanbanError::UnknownParent { .. } => {
            detail(StatusCode::BAD_REQUEST, refused.to_string())
        }
        other => storage_error(other),
    }
}

/// A text field that is absent or only whitespace counts as unset.
fn non_blank(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|text| !text.is_empty())
}

/// The project id or slug to resolve for a create (upstream
/// `create_task`): an omitted `project_id` inherits the board's
/// project unless the request names a `scratch` workspace; an empty
/// one is a request for no project.
fn project_needle<'a>(body: &'a CreateTaskBody, meta: &'a BoardMeta) -> Option<&'a str> {
    match body.project_id.as_deref() {
        Some(explicit) => non_blank(Some(explicit)),
        None if non_blank(body.workspace_kind.as_deref()) == Some(WORKSPACE_SCRATCH) => None,
        None => non_blank(meta.project_id.as_deref()),
    }
}

/// Resolve the create's project link from the profile's projects store.
/// An id or slug that names no project is dropped (`None`), as upstream
/// drops it; a store that cannot be read is a scrubbed 500.
fn resolve_project(board: &BoardRef, needle: Option<&str>) -> KResult<Option<ResolvedProject>> {
    let Some(needle) = needle else {
        return Ok(None);
    };
    resolve_project_link(&board.home.join(PROJECTS_DB_FILE), needle).map_err(|error| {
        eprintln!(
            "hermes-agent dashboard: kanban create: projects store unreadable while \
             resolving project '{needle}': {error}"
        );
        detail(
            StatusCode::INTERNAL_SERVER_ERROR,
            super::OPERATION_FAILED_DETAIL,
        )
    })
}

/// The workspace path to hand the kernel: the request's own path; else,
/// for a `dir` or `worktree` task whose path a resolved project does not
/// supply, the board's `default_workdir` (upstream: a scratch task never
/// inherits it, so its cleanup can never point at a source tree).
fn workspace_path(
    body: &CreateTaskBody,
    project: Option<&ResolvedProject>,
    meta: &BoardMeta,
) -> Option<String> {
    if let Some(path) = body.workspace_path.as_deref()
        && !path.trim().is_empty()
    {
        return Some(path.to_owned());
    }
    let project_repo = project.and_then(|p| non_blank(p.primary_path.as_deref()));
    let mut kind = non_blank(body.workspace_kind.as_deref()).unwrap_or(WORKSPACE_SCRATCH);
    if project_repo.is_some() && kind == WORKSPACE_SCRATCH {
        kind = WORKSPACE_WORKTREE;
    }
    let project_supplies_path = project_repo.is_some() && kind == WORKSPACE_WORKTREE;
    if project_supplies_path || !(kind == WORKSPACE_DIR || kind == WORKSPACE_WORKTREE) {
        return None;
    }
    meta.default_workdir.clone()
}

/// The kernel create spec for a dashboard request.
fn create_spec(body: CreateTaskBody, workspace_path: Option<String>) -> CreateTask {
    CreateTask {
        title: body.title,
        body: body.body,
        assignee: body.assignee,
        created_by: Some(DASHBOARD_ACTOR.to_owned()),
        workspace_kind: body.workspace_kind,
        workspace_path,
        tenant: body.tenant,
        priority: body.priority,
        parents: body.parents.into_iter().filter(|p| !p.is_empty()).collect(),
        triage: body.triage,
        idempotency_key: body.idempotency_key,
        max_runtime_seconds: body.max_runtime_seconds,
        skills: body.skills,
        model_override: body.model_override,
        provider_override: body.provider_override,
        reasoning_effort: body.reasoning_effort,
        goal_mode: body.goal_mode,
        goal_max_turns: body.goal_max_turns,
        ..CreateTask::default()
    }
}

/// The dispatcher-presence warning for a newly created card (upstream
/// `_check_dispatcher_presence`, asked only for a `ready` task with an
/// assignee: `triage`/`todo` are expected to wait and an unassigned task
/// cannot dispatch).
///
/// In this daemon the dashboard is served by the gateway process, which
/// hosts the kanban dispatcher only when its unattended drivers started
/// (`scheduler_active`: the cron ticker and the kanban driver share
/// that one startup gate). With no dispatcher the card sits in `ready`,
/// so the upstream "no gateway" guidance applies. Upstream's second
/// branch (`kanban.dispatch_in_gateway: false`) is not reproduced: this
/// driver does not read that key yet, so the warning would claim a stall
/// that does not happen. The probe is an in-process flag and cannot
/// fail; upstream's fail-open rule therefore never has to drop it.
fn dispatcher_warning(task: &Task, dispatcher_active: bool) -> Option<&'static str> {
    let assigned = task.assignee.as_deref().is_some_and(|a| !a.is_empty());
    (task.status == TaskStatus::Ready && assigned && !dispatcher_active)
        .then_some(NO_DISPATCHER_WARNING)
}

/// The `{"task": Card}` projection of a just-written task (upstream
/// `_task_dict` with `current_run_started_at` and no summary).
fn created_card(db: &KanbanDb, task_id: &str) -> KResult<Value> {
    let (cards, _, _) = db
        .card_facts(&BoardFilter {
            include_archived: true,
            ..BoardFilter::default()
        })
        .map_err(storage_error)?;
    let mut card = cards
        .into_iter()
        .find(|card| card.task.id == task_id)
        .ok_or_else(|| {
            eprintln!("hermes-agent dashboard: kanban create: task {task_id} vanished after write");
            detail(
                StatusCode::INTERNAL_SERVER_ERROR,
                super::OPERATION_FAILED_DETAIL,
            )
        })?;
    card.summary = None;
    Ok(task_json(&card, now_unix(), false))
}

/// `POST /api/plugins/kanban/tasks`.
async fn create_task(
    State(state): State<DashboardState>,
    query: Result<Query<BoardQuery>, QueryRejection>,
    body: Result<Json<CreateTaskBody>, JsonRejection>,
) -> Response {
    respond(create_response(state, query, body).await)
}

async fn create_response(
    state: DashboardState,
    query: Result<Query<BoardQuery>, QueryRejection>,
    body: Result<Json<CreateTaskBody>, JsonRejection>,
) -> KResult<Value> {
    let query = query_params(query)?;
    let body = json_body(body)?;
    let dispatcher_active = state.scheduler_active();
    board_call(state, query.board, move |board, db| {
        let meta = read_meta(&board);
        let project = resolve_project(&board, project_needle(&body, &meta))?;
        let path = workspace_path(&body, project.as_ref(), &meta);
        let spec = create_spec(body, path);
        let task = db
            .create_task_with_project(&spec, project.as_ref(), now_unix())
            .map_err(kernel_error)?;
        let mut response = Map::new();
        response.insert("task".to_owned(), created_card(&db, &task.id)?);
        if let Some(warning) = dispatcher_warning(&task, dispatcher_active) {
            response.insert("warning".to_owned(), json!(warning));
        }
        Ok(Value::Object(response))
    })
    .await
}

/// `DELETE /api/plugins/kanban/tasks/{task_id}` — hard delete (archive
/// is a separate operation).
async fn delete_task(
    State(state): State<DashboardState>,
    task_id: Result<AxPath<String>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> Response {
    respond(delete_response(state, task_id, query).await)
}

async fn delete_response(
    state: DashboardState,
    task_id: Result<AxPath<String>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> KResult<Value> {
    let task_id = path_params(task_id)?;
    let query = query_params(query)?;
    board_call(state, query.board, move |_board, db| {
        if !db
            .delete_task(&task_id, now_unix())
            .map_err(storage_error)?
        {
            return Err(detail(
                StatusCode::NOT_FOUND,
                format!("task {task_id} not found"),
            ));
        }
        Ok(json!({ "deleted": true, "task_id": task_id }))
    })
    .await
}

/// `POST /api/plugins/kanban/tasks/{task_id}/comments`.
async fn add_comment(
    State(state): State<DashboardState>,
    task_id: Result<AxPath<String>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
    body: Result<Json<CommentBody>, JsonRejection>,
) -> Response {
    respond(comment_response(state, task_id, query, body).await)
}

async fn comment_response(
    state: DashboardState,
    task_id: Result<AxPath<String>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
    body: Result<Json<CommentBody>, JsonRejection>,
) -> KResult<Value> {
    let task_id = path_params(task_id)?;
    let query = query_params(query)?;
    let body = json_body(body)?;
    // Refused before the board is selected, as upstream does.
    if body.body.trim().is_empty() {
        return Err(detail(
            StatusCode::BAD_REQUEST,
            COMMENT_BODY_REQUIRED_DETAIL,
        ));
    }
    let author = body
        .author
        .filter(|author| !author.is_empty())
        .unwrap_or_else(|| DASHBOARD_ACTOR.to_owned());
    board_call(state, query.board, move |_board, db| {
        require_task(&db, &task_id)?;
        db.add_comment(&task_id, &author, &body.body, now_unix())
            .map_err(kernel_error)?;
        Ok(json!({ "ok": true }))
    })
    .await
}

/// `POST /api/plugins/kanban/links` — `gated` is whether the new edge
/// demoted a `ready` child to `todo`.
async fn add_link(
    State(state): State<DashboardState>,
    query: Result<Query<BoardQuery>, QueryRejection>,
    body: Result<Json<LinkBody>, JsonRejection>,
) -> Response {
    respond(link_response(state, query, body).await)
}

async fn link_response(
    state: DashboardState,
    query: Result<Query<BoardQuery>, QueryRejection>,
    body: Result<Json<LinkBody>, JsonRejection>,
) -> KResult<Value> {
    let query = query_params(query)?;
    let body = json_body(body)?;
    board_call(state, query.board, move |_board, db| {
        let gated = db
            .link_tasks_with_gate(&body.parent_id, &body.child_id, now_unix())
            .map_err(kernel_error)?;
        Ok(json!({ "ok": true, "gated": gated }))
    })
    .await
}

/// `DELETE /api/plugins/kanban/links?parent_id=&child_id=` — `ok` is
/// whether an edge was removed.
async fn delete_link(
    State(state): State<DashboardState>,
    query: Result<Query<UnlinkQuery>, QueryRejection>,
) -> Response {
    respond(unlink_response(state, query).await)
}

async fn unlink_response(
    state: DashboardState,
    query: Result<Query<UnlinkQuery>, QueryRejection>,
) -> KResult<Value> {
    let query = query_params(query)?;
    board_call(state, query.board, move |_board, db| {
        let removed = db
            .unlink_tasks(&query.parent_id, &query.child_id, now_unix())
            .map_err(storage_error)?;
        Ok(json!({ "ok": removed }))
    })
    .await
}

/// A handler result as a response.
fn respond(result: KResult<Value>) -> Response {
    match result {
        Ok(body) => Json(body).into_response(),
        Err(response) => response,
    }
}

/// The card-write routes, by exact full path. `DELETE` on the task path
/// merges with the drawer's `GET` registered by the read group.
pub fn routes() -> Router<DashboardState> {
    Router::new()
        .route(TASKS_PATH, post(create_task))
        .route(TASK_PATH, delete(delete_task))
        .route(COMMENTS_PATH, post(add_comment))
        .route(LINKS_PATH, post(add_link).delete(delete_link))
}

#[cfg(test)]
mod tests {
    use crate::dashboard_api::DashboardState;
    use crate::state::RuntimeState;
    use hermes_kanban::KanbanDb;
    use serde_json::{Value, json};
    use std::path::Path;
    use std::sync::Arc;

    /// The Python `_check_dispatcher_presence` text for "no gateway".
    const NO_GATEWAY: &str = "No gateway is running — the task will sit in 'ready' until you \
        start it. Run:\n    hermes gateway start\nThe gateway hosts an embedded dispatcher \
        (tick interval 60s by default); your task will be picked up on the next tick after \
        the gateway comes up.";

    /// Serve the whole kanban root router for `home`; returns the base
    /// URL and the state (to flip the dispatcher flag).
    async fn serve(home: &Path) -> (String, DashboardState) {
        let state: DashboardState = Arc::new(RuntimeState::new(31337, home.to_path_buf()));
        let app = crate::dashboard_api_kanban::routes().with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{addr}/api/plugins/kanban"), state)
    }

    async fn send(request: reqwest::RequestBuilder) -> (u16, Value) {
        let response = request.send().await.expect("transport");
        let status = response.status().as_u16();
        let body = response.json::<Value>().await.unwrap_or(Value::Null);
        (status, body)
    }

    async fn post(url: &str, body: Value) -> (u16, Value) {
        send(reqwest::Client::new().post(url).json(&body)).await
    }

    async fn delete(url: &str) -> (u16, Value) {
        send(reqwest::Client::new().delete(url)).await
    }

    async fn get(url: &str) -> (u16, Value) {
        send(reqwest::Client::new().get(url)).await
    }

    /// Create through the full create URL (board query included) and
    /// return the card.
    async fn create(url: &str, body: Value) -> Value {
        let (status, created) = post(url, body).await;
        assert_eq!(status, 200, "{created}");
        created["task"].clone()
    }

    fn id(card: &Value) -> String {
        card["id"].as_str().expect("task id").to_owned()
    }

    /// Seed a profile `projects.db` with one project.
    fn seed_project(home: &Path, id: &str, slug: &str, primary_path: &str) {
        let db = KanbanDb::open(&home.join("projects.db")).expect("projects fixture");
        db.with_connection(|conn| {
            conn.execute_batch(
                "CREATE TABLE projects (\
                    id TEXT PRIMARY KEY, slug TEXT NOT NULL UNIQUE, name TEXT NOT NULL, \
                    description TEXT, icon TEXT, color TEXT, board_slug TEXT, \
                    primary_path TEXT, created_at INTEGER NOT NULL, \
                    archived INTEGER NOT NULL DEFAULT 0);",
            )?;
            conn.execute(
                "INSERT INTO projects (id, slug, name, primary_path, created_at) \
                 VALUES (?1, ?2, 'Project', ?3, 100)",
                [id, slug, primary_path],
            )?;
            Ok(())
        })
        .expect("seed project");
    }

    #[tokio::test]
    async fn create_and_link_task_wire() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let (base, state) = serve(home).await;

        // Create: ready + assigned, no dispatcher in this process → the
        // Python warning text; same idempotency key → same task.
        let (status, first) = post(
            &format!("{base}/tasks"),
            json!({"title": "  Child  ", "assignee": "worker", "idempotency_key": "k-1",
                   "priority": 2, "skills": ["rust"], "goal_mode": true}),
        )
        .await;
        assert_eq!(status, 200, "{first}");
        let child = &first["task"];
        assert_eq!(child["title"], "Child");
        assert_eq!(child["status"], "ready");
        assert_eq!(child["created_by"], "dashboard");
        assert_eq!(child["assignee"], "worker");
        assert_eq!(child["priority"], 2);
        assert_eq!(child["skills"], json!(["rust"]));
        assert_eq!(child["goal_mode"], true);
        assert_eq!(child["workspace_kind"], "scratch");
        assert_eq!(child["project_id"], Value::Null);
        assert_eq!(child["latest_summary"], Value::Null);
        assert!(
            child.get("link_counts").is_none(),
            "create is not a preview"
        );
        assert!(child.get("pr_url").is_none(), "no PR fields on the wire");
        assert_eq!(first["warning"], NO_GATEWAY);
        let child_id = id(child);

        let (status, again) = post(
            &format!("{base}/tasks"),
            json!({"title": "Different", "idempotency_key": "k-1"}),
        )
        .await;
        assert_eq!(status, 200, "{again}");
        assert_eq!(id(&again["task"]), child_id);
        assert_eq!(again["task"]["title"], "Child");

        // Unassigned, or the dispatcher running: no warning field.
        let (_, unassigned) = post(&format!("{base}/tasks"), json!({"title": "Parent"})).await;
        assert!(unassigned.get("warning").is_none(), "{unassigned}");
        let parent_id = id(&unassigned["task"]);
        state.set_scheduler_active(true);
        let (_, quiet) = post(
            &format!("{base}/tasks"),
            json!({"title": "Quiet", "assignee": "worker"}),
        )
        .await;
        assert_eq!(quiet["task"]["status"], "ready");
        assert!(quiet.get("warning").is_none(), "{quiet}");
        state.set_scheduler_active(false);

        // Parents: blanks filtered, an open parent parks the child in
        // todo (no warning: only ready tasks dispatch).
        let (status, gated) = post(
            &format!("{base}/tasks"),
            json!({"title": "Gated", "assignee": "worker", "parents": ["", parent_id]}),
        )
        .await;
        assert_eq!(status, 200, "{gated}");
        assert_eq!(gated["task"]["status"], "todo");
        assert!(gated.get("warning").is_none(), "{gated}");
        let (status, triage) = post(
            &format!("{base}/tasks"),
            json!({"title": "Triage", "triage": true}),
        )
        .await;
        assert_eq!(
            (status, triage["task"]["status"].clone()),
            (200, json!("triage"))
        );

        // Kernel validation is a 400 with the kernel's own text;
        // a malformed body is a 422; an unknown board is a 404.
        let (status, body) = post(&format!("{base}/tasks"), json!({"title": "   "})).await;
        assert_eq!(
            (status, body),
            (400, json!({"detail": "title is required"}))
        );
        let (status, body) = post(
            &format!("{base}/tasks"),
            json!({"title": "x", "provider_override": "openai"}),
        )
        .await;
        assert_eq!(
            (status, body),
            (
                400,
                json!({"detail": "provider_override requires a model_override"})
            )
        );
        let (status, body) = post(
            &format!("{base}/tasks"),
            json!({"title": "x", "parents": ["t_ghost"]}),
        )
        .await;
        assert_eq!(status, 400, "{body}");
        assert_eq!(body["detail"], "unknown parent task t_ghost");
        let (status, _) = post(&format!("{base}/tasks"), json!({"body": "no title"})).await;
        assert_eq!(status, 422);
        let (status, _) = post(
            &format!("{base}/tasks"),
            json!({"title": "x", "priority": null}),
        )
        .await;
        assert_eq!(status, 422);
        let (status, body) =
            post(&format!("{base}/tasks?board=ghost"), json!({"title": "x"})).await;
        assert_eq!(
            (status, body),
            (404, json!({"detail": "board 'ghost' does not exist"}))
        );

        // Link an open parent to the ready child: the gate demotes it.
        let (status, body) = post(
            &format!("{base}/links"),
            json!({"parent_id": parent_id, "child_id": child_id}),
        )
        .await;
        assert_eq!((status, body), (200, json!({"ok": true, "gated": true})));
        let (_, drawer) = get(&format!("{base}/tasks/{child_id}")).await;
        assert_eq!(drawer["task"]["status"], "todo");
        assert_eq!(drawer["links"]["parents"], json!([parent_id]));
        // The edge exists and the child already waits: no new gate.
        let (status, body) = post(
            &format!("{base}/links"),
            json!({"parent_id": parent_id, "child_id": child_id}),
        )
        .await;
        assert_eq!((status, body), (200, json!({"ok": true, "gated": false})));
        // Validation refusals carry the K06 messages.
        for (link, message) in [
            (
                json!({"parent_id": child_id, "child_id": child_id}),
                "a task cannot depend on itself".to_owned(),
            ),
            (
                json!({"parent_id": "t_ghost", "child_id": child_id}),
                "unknown task(s): t_ghost".to_owned(),
            ),
            (
                json!({"parent_id": child_id, "child_id": parent_id}),
                format!("linking {child_id} -> {parent_id} would create a cycle"),
            ),
        ] {
            let (status, body) = post(&format!("{base}/links"), link).await;
            assert_eq!((status, body), (400, json!({ "detail": message })));
        }
        let (status, _) = post(&format!("{base}/links"), json!({"parent_id": parent_id})).await;
        assert_eq!(status, 422);

        // Comments: blank refused before the board is touched, a real
        // one lands with the default author, a missing task is a 404.
        let comments = format!("{base}/tasks/{child_id}/comments");
        let (status, body) = post(&comments, json!({"body": " \n\t "})).await;
        assert_eq!((status, body), (400, json!({"detail": "body is required"})));
        let (status, body) = post(&comments, json!({"body": "looks good", "author": ""})).await;
        assert_eq!((status, body), (200, json!({"ok": true})));
        let (status, body) = post(&comments, json!({"body": "second", "author": "michel"})).await;
        assert_eq!((status, body), (200, json!({"ok": true})));
        let (_, drawer) = get(&format!("{base}/tasks/{child_id}")).await;
        let authors: Vec<&str> = drawer["comments"]
            .as_array()
            .expect("comments")
            .iter()
            .map(|c| c["author"].as_str().expect("author"))
            .collect();
        assert_eq!(authors, ["dashboard", "michel"]);
        assert_eq!(drawer["comments"][0]["body"], "looks good");
        let (status, body) = post(
            &format!("{base}/tasks/t_ghost/comments"),
            json!({"body": "hello"}),
        )
        .await;
        assert_eq!(
            (status, body),
            (404, json!({"detail": "task t_ghost not found"}))
        );

        // Unlink twice: the edge goes once; the child re-promotes.
        let unlink = format!("{base}/links?parent_id={parent_id}&child_id={child_id}");
        assert_eq!(delete(&unlink).await, (200, json!({"ok": true})));
        assert_eq!(delete(&unlink).await, (200, json!({"ok": false})));
        let (_, drawer) = get(&format!("{base}/tasks/{child_id}")).await;
        assert_eq!(drawer["task"]["status"], "ready");
        let (status, _) = delete(&format!("{base}/links?parent_id={parent_id}")).await;
        assert_eq!(status, 422);

        // Delete twice: the second is a 404 naming the task.
        let task_url = format!("{base}/tasks/{child_id}");
        assert_eq!(
            delete(&task_url).await,
            (200, json!({"deleted": true, "task_id": child_id}))
        );
        assert_eq!(
            delete(&task_url).await,
            (404, json!({"detail": format!("task {child_id} not found")}))
        );
        let (status, _) = get(&task_url).await;
        assert_eq!(status, 404);
    }

    #[tokio::test]
    async fn create_inherits_board_project_and_workdir() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let repo = dir.path().join("repo");
        std::fs::create_dir_all(&repo).expect("repo dir");
        let repo = repo.to_str().expect("utf-8 path").to_owned();
        seed_project(home, "p_one", "one", &repo);

        // `alpha` is scoped to project `one` and has a default workdir;
        // `beta` has only the workdir.
        for (slug, meta) in [
            (
                "alpha",
                json!({"project_id": "one", "default_workdir": "/srv/alpha"}),
            ),
            ("beta", json!({"default_workdir": "/srv/beta"})),
        ] {
            let board_dir = home.join("kanban").join("boards").join(slug);
            std::fs::create_dir_all(&board_dir).expect("board dir");
            std::fs::write(board_dir.join("board.json"), meta.to_string()).expect("board.json");
            drop(KanbanDb::open(&board_dir.join("kanban.db")).expect("board db"));
        }
        let (base, _state) = serve(home).await;
        let alpha = format!("{base}/tasks?board=alpha");
        let beta = format!("{base}/tasks?board=beta");

        // Omitted project: the board's project anchors a worktree under
        // the project repo (the slug resolves to the canonical id).
        let card = create(&alpha, json!({"title": "Scoped work"})).await;
        let task_id = id(&card);
        assert_eq!(card["project_id"], "p_one");
        assert_eq!(card["workspace_kind"], "worktree");
        assert_eq!(
            card["workspace_path"],
            json!(format!("{repo}/.worktrees/{task_id}"))
        );
        assert_eq!(
            card["branch_name"],
            json!(format!("one/{task_id}-scoped-work"))
        );

        // Explicit scratch opts out of the board project.
        let card = create(&alpha, json!({"title": "s", "workspace_kind": "scratch"})).await;
        assert_eq!(card["project_id"], Value::Null);
        assert_eq!(card["workspace_kind"], "scratch");
        assert_eq!(card["workspace_path"], Value::Null);

        // Empty project id opts out; a dir task then inherits the
        // board's default workdir.
        let card = create(
            &alpha,
            json!({"title": "d", "project_id": "", "workspace_kind": "dir"}),
        )
        .await;
        assert_eq!(card["project_id"], Value::Null);
        assert_eq!(card["workspace_kind"], "dir");
        assert_eq!(card["workspace_path"], "/srv/alpha");

        // An explicit path wins over every inherited one.
        let card = create(
            &alpha,
            json!({"title": "e", "workspace_path": "/elsewhere"}),
        )
        .await;
        assert_eq!(card["project_id"], "p_one");
        assert_eq!(card["workspace_path"], "/elsewhere");

        // An unresolvable explicit project is dropped, as upstream does.
        let card = create(&beta, json!({"title": "u", "project_id": "nope"})).await;
        assert_eq!(card["project_id"], Value::Null);
        assert_eq!(card["workspace_kind"], "scratch");

        // No project: a worktree inherits the workdir, scratch never does.
        let card = create(&beta, json!({"title": "w", "workspace_kind": "worktree"})).await;
        assert_eq!(card["workspace_path"], "/srv/beta");
        let card = create(&beta, json!({"title": "s"})).await;
        assert_eq!(card["workspace_kind"], "scratch");
        assert_eq!(card["workspace_path"], Value::Null);

        // An explicit project on an unscoped board resolves by id.
        let card = create(&beta, json!({"title": "p", "project_id": "p_one"})).await;
        assert_eq!(card["project_id"], "p_one");
        assert_eq!(card["workspace_kind"], "worktree");

        // A broken projects store refuses, scrubbed, rather than
        // creating a silently unlinked task.
        std::fs::write(
            home.join("projects.db"),
            b"not a sqlite database at all, padded",
        )
        .expect("corrupt projects store");
        let (status, body) = post(&alpha, json!({"title": "broken"})).await;
        assert_eq!(
            (status, body),
            (500, json!({"detail": "kanban operation failed"}))
        );
        // Opting out never reads the store.
        let card = create(&alpha, json!({"title": "fine", "project_id": ""})).await;
        assert_eq!(card["project_id"], Value::Null);
    }
}
