//! Kanban card edits (K07): `PATCH /tasks/{task_id}` and
//! `POST /tasks/bulk` — the upstream Python plugin's `update_task` and
//! `bulk_update`, with their shared `_STATUS_HANDLERS` verb dispatch.
//!
//! Both routes take the optional `?board=` selector and do all of their
//! work in one [`board_call`]. Each mutation is its own kernel call
//! (its own transaction), applied in upstream's order; a later refusal
//! does not undo an earlier success, exactly as upstream behaves.
//!
//! PATCH order: require the task → assign (unless a combined
//! `review` + `assignee` defers the assignee to the review handoff) →
//! status → model override → reasoning effort → priority → title/body.
//! Bulk applies archive (which wins over `status`) → status → assignee
//! → priority → overrides per id, recording a refusal on the row and
//! continuing; a rejected verb, a validation error or a storage failure
//! ends that row only.
//!
//! What this surface deliberately never does: it never supplies
//! completion evidence of its own (the request's `result`/`summary`
//! pass through as given, and an empty completion is refused by the
//! kernel), and it never forwards an observed PR head, so a task with a
//! recorded expected PR head cannot be completed here (the kernel's
//! named `PrHeadMismatch` refusal surfaces as a 409). `block` and
//! `schedule` keep the kernel's live-lease fence: a task running under
//! a live claim is a 409 naming the refusal, not a silent park.

use axum::Json;
use axum::Router;
use axum::extract::rejection::{JsonRejection, PathRejection, QueryRejection};
use axum::extract::{Path as AxPath, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{patch, post};
use hermes_kanban::{
    BoardFilter, CompleteOpts, EditTask, KanbanDb, KanbanError, ReviewHandoff, TaskStatus, now_unix,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::read::require_task;
use super::wire::task_json;
use super::{KResult, board_call, detail, json_body, path_params, query_params, storage_error};
use crate::dashboard_api::DashboardState;

/// Full path of the single-card edit (shares its path with the drawer
/// read and the delete).
const TASK_PATH: &str = "/api/plugins/kanban/tasks/{task_id}";
/// Full path of the bulk edit.
const BULK_PATH: &str = "/api/plugins/kanban/tasks/bulk";

/// Upstream `_RUNNING_DIRECT_MSG`, verbatim.
const RUNNING_DIRECT_DETAIL: &str =
    "Cannot set status to 'running' directly; use the dispatcher/claim path";
/// Upstream `_require_ok` detail for a mutator that found no task.
const TASK_VANISHED_DETAIL: &str = "task not found";
/// Upstream `_patch_title_body` refusal for a blank title.
const TITLE_EMPTY_DETAIL: &str = "title cannot be empty";
/// Upstream `bulk_update` refusal for an empty id list.
const IDS_REQUIRED_DETAIL: &str = "ids is required";

/// Bulk row errors, verbatim from upstream `bulk_update` /
/// `_bulk_apply_one` / `_OVERRIDE_OPS`.
const BULK_NOT_FOUND: &str = "not found";
const BULK_ARCHIVE_REFUSED: &str = "archive refused";
const BULK_ASSIGN_REFUSED: &str = "assign refused";
const BULK_MODEL_REFUSED: &str = "model override refused";
const BULK_REASONING_REFUSED: &str = "reasoning override refused";

/// The status values that route through the dashboard drag verbs.
const STATUS_READY: &str = "ready";
const STATUS_TODO: &str = "todo";
const STATUS_TRIAGE: &str = "triage";
const STATUS_DONE: &str = "done";
const STATUS_REVIEW: &str = "review";
const STATUS_BLOCKED: &str = "blocked";
const STATUS_SCHEDULED: &str = "scheduled";
const STATUS_RUNNING: &str = "running";
const STATUS_ARCHIVED: &str = "archived";

/// `?board=` on both routes. Unknown parameters are ignored.
#[derive(Debug, Default, Deserialize)]
struct BoardQuery {
    board: Option<String>,
}

/// `PATCH /tasks/{task_id}` body (upstream `UpdateTaskBody`). A `null`
/// field is the same as an omitted one; the two `clear_*` flags reject
/// an explicit `null`, as Pydantic does. Unknown fields are ignored.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct UpdateTaskBody {
    status: Option<String>,
    assignee: Option<String>,
    priority: Option<i64>,
    title: Option<String>,
    body: Option<String>,
    result: Option<String>,
    block_reason: Option<String>,
    summary: Option<String>,
    metadata: Option<Map<String, Value>>,
    model_override: Option<String>,
    provider_override: Option<String>,
    #[serde(default)]
    clear_model_override: bool,
    reasoning_effort: Option<String>,
    #[serde(default)]
    clear_reasoning_effort: bool,
}

/// `POST /tasks/bulk` body (upstream `BulkTaskBody`): the PATCH fields
/// minus `title`, `body` and `block_reason`, plus `ids`, `archive` and
/// `reclaim_first`.
#[derive(Debug, Deserialize)]
pub(crate) struct BulkTaskBody {
    ids: Vec<String>,
    status: Option<String>,
    assignee: Option<String>,
    priority: Option<i64>,
    #[serde(default)]
    archive: bool,
    result: Option<String>,
    summary: Option<String>,
    metadata: Option<Map<String, Value>>,
    #[serde(default)]
    reclaim_first: bool,
    model_override: Option<String>,
    provider_override: Option<String>,
    #[serde(default)]
    clear_model_override: bool,
    reasoning_effort: Option<String>,
    #[serde(default)]
    clear_reasoning_effort: bool,
}

impl BulkTaskBody {
    /// The per-id patch as the shared status/override arguments. Bulk
    /// carries no `block_reason` (upstream reads it with `getattr`, so
    /// a bulk block or schedule has no reason).
    fn as_update(&self) -> UpdateTaskBody {
        UpdateTaskBody {
            status: self.status.clone(),
            assignee: self.assignee.clone(),
            priority: self.priority,
            title: None,
            body: None,
            result: self.result.clone(),
            block_reason: None,
            summary: self.summary.clone(),
            metadata: self.metadata.clone(),
            model_override: self.model_override.clone(),
            provider_override: self.provider_override.clone(),
            clear_model_override: self.clear_model_override,
            reasoning_effort: self.reasoning_effort.clone(),
            clear_reasoning_effort: self.clear_reasoning_effort,
        }
    }
}

/// Why a status verb or override did not run (as opposed to running and
/// reporting `false`).
#[derive(Debug)]
enum EditError {
    /// `running` requested directly.
    Running,
    /// A status this surface does not know.
    UnknownStatus,
    /// Caller input the kernel refused (upstream `ValueError`): the
    /// kernel's own message, without the `invalid input:` prefix.
    Validation(String),
    /// A named kernel refusal of the transition (live claim, PR head).
    Conflict(String),
    /// Storage failure: logged, scrubbed.
    Storage(KanbanError),
}

impl From<KanbanError> for EditError {
    fn from(error: KanbanError) -> Self {
        match error {
            KanbanError::InvalidInput(message) => Self::Validation(message),
            empty @ KanbanError::EmptyCompletion { .. } => Self::Validation(empty.to_string()),
            refusal @ (KanbanError::LiveClaim { .. } | KanbanError::PrHeadMismatch { .. }) => {
                Self::Conflict(refusal.to_string())
            }
            other => Self::Storage(other),
        }
    }
}

impl EditError {
    /// The PATCH response: rejected verbs and validation are 400, named
    /// refusals 409, storage a scrubbed 500.
    fn into_response(self, status: &str) -> Response {
        match self {
            Self::Running => detail(StatusCode::BAD_REQUEST, RUNNING_DIRECT_DETAIL),
            Self::UnknownStatus => {
                detail(StatusCode::BAD_REQUEST, format!("unknown status: {status}"))
            }
            Self::Validation(message) => detail(StatusCode::BAD_REQUEST, message),
            Self::Conflict(message) => detail(StatusCode::CONFLICT, message),
            Self::Storage(error) => storage_error(error),
        }
    }

    /// The bulk row error text (upstream `str(e)`; storage failures are
    /// logged and reported with the scrubbed detail instead).
    fn row_message(self, status: &str) -> String {
        match self {
            Self::Running => RUNNING_DIRECT_DETAIL.to_owned(),
            Self::UnknownStatus => format!("unknown status {}", py_str_repr(status)),
            Self::Validation(message) | Self::Conflict(message) => message,
            Self::Storage(error) => {
                eprintln!("hermes-agent dashboard: kanban bulk edit: storage error: {error}");
                super::OPERATION_FAILED_DETAIL.to_owned()
            }
        }
    }
}

/// Python `repr()` of a string, as upstream interpolates `{s!r}`:
/// single quotes unless the text holds a single quote and no double
/// quote, with backslash, quote and control escapes.
fn py_str_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut rendered = String::with_capacity(text.len() + 2);
    rendered.push(quote);
    for ch in text.chars() {
        match ch {
            '\\' => rendered.push_str("\\\\"),
            '\n' => rendered.push_str("\\n"),
            '\r' => rendered.push_str("\\r"),
            '\t' => rendered.push_str("\\t"),
            c if c == quote => {
                rendered.push('\\');
                rendered.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                rendered.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => rendered.push(c),
        }
    }
    rendered.push(quote);
    rendered
}

/// A requested assignee as the kernel takes it: empty means unassign.
fn assignee_arg(assignee: &str) -> Option<&str> {
    (!assignee.is_empty()).then_some(assignee)
}

/// Upstream `_drag_to`: a `ready` drag out of `blocked`/`scheduled`
/// unblocks; leaving `review` reopens the review (stale-run recovery,
/// implementer restore, parent re-gate); every other drag is the K06
/// direct move. `triage` needs no current-state read.
fn drag_to(db: &KanbanDb, id: &str, target: TaskStatus, now: i64) -> Result<bool, EditError> {
    let current = if target == TaskStatus::Triage {
        None
    } else {
        db.get_task(id)?.map(|task| task.status)
    };
    if target == TaskStatus::Ready
        && matches!(
            current,
            Some(TaskStatus::Blocked) | Some(TaskStatus::Scheduled)
        )
    {
        return Ok(db.unblock_task(id, now)?);
    }
    if current == Some(TaskStatus::Review) {
        return Ok(db.reopen_review_task(id, now)?);
    }
    Ok(db.dashboard_drag(id, target, now)?)
}

/// The shared status verb (upstream `_apply_status` over
/// `_STATUS_HANDLERS`), minus `archived` (PATCH-only). `Ok(false)` is a
/// refused transition; an error means the verb did not apply.
fn status_verb(
    db: &KanbanDb,
    id: &str,
    status: &str,
    args: &UpdateTaskBody,
    now: i64,
) -> Result<bool, EditError> {
    let metadata = args.metadata.clone().map(Value::Object);
    match status {
        STATUS_RUNNING => Err(EditError::Running),
        STATUS_DONE => {
            // A dashboard completion is a human override of a live
            // claim (`force`). Never an observed PR head: a recorded
            // expected head refuses here by design.
            let opts = CompleteOpts {
                result: args.result.clone(),
                summary: args.summary.clone(),
                force: true,
                ..CompleteOpts::default()
            };
            Ok(db.complete_task_with_metadata(id, &opts, metadata, now)?)
        }
        STATUS_REVIEW => {
            let handoff = ReviewHandoff {
                summary: args.summary.as_deref(),
                reviewer: args.assignee.as_deref().and_then(assignee_arg),
                metadata: metadata.as_ref(),
                expected_run_id: None,
                force: true,
            };
            Ok(db.request_review_with_metadata(id, &handoff, now)?)
        }
        STATUS_BLOCKED => Ok(db.block_task(id, None, args.block_reason.as_deref(), None, now)?),
        STATUS_SCHEDULED => {
            Ok(db.schedule_task(id, None, args.block_reason.as_deref(), None, now)?)
        }
        STATUS_READY => drag_to(db, id, TaskStatus::Ready, now),
        STATUS_TODO => drag_to(db, id, TaskStatus::Todo, now),
        STATUS_TRIAGE => drag_to(db, id, TaskStatus::Triage, now),
        _ => Err(EditError::UnknownStatus),
    }
}

/// Apply `args.status` to `id` for PATCH. `archived` archives; every
/// other status goes through the shared verb. `Ok(false)` is a refused
/// transition (the caller answers 409); a rejected verb or a validation
/// error is a 400 and a named kernel refusal a 409.
pub(crate) fn apply_status(
    db: &KanbanDb,
    id: &str,
    args: &UpdateTaskBody,
    now: i64,
) -> KResult<bool> {
    let Some(status) = args.status.as_deref() else {
        return Ok(true);
    };
    let outcome = if status == STATUS_ARCHIVED {
        db.archive_task(id, now).map_err(EditError::from)
    } else {
        status_verb(db, id, status, args, now)
    };
    outcome.map_err(|error| error.into_response(status))
}

/// Upstream `_open_parent_refusal`: for a refused `done`/`review`, the
/// open parents by id, or `None` when no parent blocks.
fn open_parent_refusal(db: &KanbanDb, id: &str, status: &str) -> Result<Option<String>, EditError> {
    if status != STATUS_DONE && status != STATUS_REVIEW {
        return Ok(None);
    }
    let blockers = db.unsatisfied_parents(id)?;
    if blockers.is_empty() {
        return Ok(None);
    }
    let names: Vec<String> = blockers
        .iter()
        .map(|(parent, parent_status)| format!("{parent} ({parent_status})"))
        .collect();
    Ok(Some(format!(
        "cannot move {id} to {}: unsatisfied parent dependencies: {}; complete the parents \
         first (done or archived)",
        py_str_repr(status),
        names.join(", ")
    )))
}

/// Upstream `_parents_blocking_ready`: every parent not `done` (an
/// archived parent included, as upstream's query has it), in parent-id
/// order, rendered for the `ready` refusal.
fn parents_blocking_ready(db: &KanbanDb, id: &str) -> Result<Vec<String>, EditError> {
    let mut names = Vec::new();
    for parent in db.parent_ids(id)? {
        let Some(task) = db.get_task(&parent)? else {
            continue;
        };
        if task.status != TaskStatus::Done {
            names.push(format!(
                "{} ({}, status={})",
                py_str_repr(&task.title),
                task.id,
                task.status
            ));
        }
    }
    Ok(names)
}

/// Upstream `_patch_status`: apply the status, clear the assignee after
/// a review with an explicitly empty reviewer, and turn a refusal into
/// the 409 that names what blocks it.
fn patch_status(
    db: &KanbanDb,
    id: &str,
    args: &UpdateTaskBody,
    review_assignee_deferred: bool,
    now: i64,
) -> KResult<()> {
    let Some(status) = args.status.as_deref() else {
        return Ok(());
    };
    let mut landed = apply_status(db, id, args, now)?;
    let reviewer_empty = args.assignee.as_deref().is_none_or(str::is_empty);
    if status == STATUS_REVIEW && landed && review_assignee_deferred && reviewer_empty {
        landed = db.assign_task(id, None, now).map_err(assign_error)?;
    }
    if landed {
        return Ok(());
    }
    let conflict = |message: String| detail(StatusCode::CONFLICT, message);
    if status == STATUS_READY {
        let blockers =
            parents_blocking_ready(db, id).map_err(|error| error.into_response(status))?;
        if !blockers.is_empty() {
            return Err(conflict(format!(
                "Cannot move to 'ready': blocked by parent(s) not done — {}",
                blockers.join(", ")
            )));
        }
    }
    let refusal =
        open_parent_refusal(db, id, status).map_err(|error| error.into_response(status))?;
    Err(conflict(refusal.unwrap_or_else(|| {
        format!(
            "status transition to {} not valid from current state",
            py_str_repr(status)
        )
    })))
}

/// An assignment refusal: the kernel's running-task refusal is a 409
/// with its message (upstream maps `RuntimeError` to 409); storage is a
/// scrubbed 500.
fn assign_error(error: KanbanError) -> Response {
    match error {
        KanbanError::InvalidInput(message) => detail(StatusCode::CONFLICT, message),
        other => storage_error(other),
    }
}

/// An override refusal for PATCH: the kernel's validation refusal
/// (bad model/provider pair, unknown reasoning effort, archived task)
/// is a 400 with its message, as upstream maps `ValueError` and
/// `RuntimeError`; storage is a scrubbed 500.
fn override_error(error: KanbanError) -> Response {
    match error {
        KanbanError::InvalidInput(message) => detail(StatusCode::BAD_REQUEST, message),
        other => storage_error(other),
    }
}

/// Upstream `_require_ok`: a mutator that reports `false` because the
/// task vanished mid-request is a 404.
fn require_ok(landed: bool) -> KResult<()> {
    if landed {
        Ok(())
    } else {
        Err(detail(StatusCode::NOT_FOUND, TASK_VANISHED_DETAIL))
    }
}

/// Whether the patch asks for a model-override write (provider alone
/// does not).
fn wants_model(args: &UpdateTaskBody) -> bool {
    args.clear_model_override || args.model_override.is_some()
}

/// Whether the patch asks for a reasoning-effort write.
fn wants_reasoning(args: &UpdateTaskBody) -> bool {
    args.clear_reasoning_effort || args.reasoning_effort.is_some()
}

/// An override writer shared by PATCH and bulk (upstream `_OVERRIDE_OPS`).
type OverrideFn = fn(&KanbanDb, &str, &UpdateTaskBody, i64) -> Result<bool, KanbanError>;

/// Upstream `_apply_model_override`: clear, or the trimmed model (blank
/// clears); the kernel sets or clears model and provider together.
fn apply_model(
    db: &KanbanDb,
    id: &str,
    args: &UpdateTaskBody,
    now: i64,
) -> Result<bool, KanbanError> {
    let model = if args.clear_model_override {
        None
    } else {
        args.model_override
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty())
    };
    db.set_model_override(id, model, args.provider_override.as_deref(), now)
}

/// Upstream `_apply_reasoning_effort`: `"none"` is a value; only the
/// clear flag clears.
fn apply_reasoning(
    db: &KanbanDb,
    id: &str,
    args: &UpdateTaskBody,
    now: i64,
) -> Result<bool, KanbanError> {
    let effort = if args.clear_reasoning_effort {
        None
    } else {
        args.reasoning_effort.as_deref()
    };
    db.set_reasoning_effort(id, effort, now)
}

/// Upstream `_patch_title_body`: one write for title and body; a blank
/// title is refused, a title is stored trimmed.
fn patch_title_body(db: &KanbanDb, id: &str, args: &UpdateTaskBody, now: i64) -> KResult<()> {
    let title = match args.title.as_deref() {
        Some(title) if title.trim().is_empty() => {
            return Err(detail(StatusCode::BAD_REQUEST, TITLE_EMPTY_DETAIL));
        }
        Some(title) => Some(title.trim().to_owned()),
        None => None,
    };
    let edit = EditTask {
        title,
        body: args.body.clone(),
        ..EditTask::default()
    };
    require_ok(db.edit_task(id, &edit, now).map_err(storage_error)?)
}

/// The `{"task": Card|null}` projection after an edit (upstream
/// `_task_dict` with `current_run_started_at` and no summary).
fn edited_card(db: &KanbanDb, id: &str) -> KResult<Value> {
    let (cards, _, _) = db
        .card_facts(&BoardFilter {
            include_archived: true,
            ..BoardFilter::default()
        })
        .map_err(storage_error)?;
    Ok(cards
        .into_iter()
        .find(|card| card.task.id == id)
        .map_or(Value::Null, |mut card| {
            card.summary = None;
            task_json(&card, now_unix(), false)
        }))
}

/// The whole PATCH against an open board, in upstream order.
pub(crate) fn update_task(db: &KanbanDb, id: &str, args: &UpdateTaskBody) -> KResult<Value> {
    require_task(db, id)?;
    // A combined review + assignee patch hands the assignee to the
    // review as its reviewer, so the review captures the current
    // implementer before the card routes away from it.
    let review_assignee_deferred =
        args.status.as_deref() == Some(STATUS_REVIEW) && args.assignee.is_some();
    if let Some(assignee) = args.assignee.as_deref()
        && !review_assignee_deferred
    {
        let landed = db
            .assign_task(id, assignee_arg(assignee), now_unix())
            .map_err(assign_error)?;
        require_ok(landed)?;
    }
    patch_status(db, id, args, review_assignee_deferred, now_unix())?;
    if wants_model(args) {
        require_ok(apply_model(db, id, args, now_unix()).map_err(override_error)?)?;
    }
    if wants_reasoning(args) {
        require_ok(apply_reasoning(db, id, args, now_unix()).map_err(override_error)?)?;
    }
    if let Some(priority) = args.priority {
        let edit = EditTask {
            priority: Some(priority),
            ..EditTask::default()
        };
        require_ok(db.edit_task(id, &edit, now_unix()).map_err(storage_error)?)?;
    }
    if args.title.is_some() || args.body.is_some() {
        patch_title_body(db, id, args, now_unix())?;
    }
    Ok(json!({ "task": edited_card(db, id)? }))
}

/// One bulk row (upstream `_bulk_apply_one`): refusals are recorded and
/// the remaining operations still run; an error that is not a refusal
/// (a rejected verb, a validation error, storage) ends the row.
fn bulk_apply_one(
    db: &KanbanDb,
    id: &str,
    bulk: &BulkTaskBody,
    args: &UpdateTaskBody,
) -> Result<Option<String>, String> {
    let mut refusal: Option<String> = None;
    let status = bulk.status.as_deref().unwrap_or_default();
    let fail = |error: EditError| error.row_message(status);
    if bulk.archive
        && !db
            .archive_task(id, now_unix())
            .map_err(|e| fail(e.into()))?
    {
        refusal = Some(BULK_ARCHIVE_REFUSED.to_owned());
    }
    if let Some(status) = bulk.status.as_deref()
        && !bulk.archive
        && !status_verb(db, id, status, args, now_unix()).map_err(fail)?
    {
        refusal = Some(
            open_parent_refusal(db, id, status)
                .map_err(fail)?
                .unwrap_or_else(|| format!("transition to {} refused", py_str_repr(status))),
        );
    }
    if let Some(assignee) = bulk.assignee.as_deref() {
        let profile = assignee_arg(assignee);
        let assigned = if bulk.reclaim_first {
            db.reassign_dashboard_task(id, profile, true, None, now_unix())
        } else {
            db.assign_task(id, profile, now_unix())
        };
        match assigned.map_err(EditError::from) {
            Ok(true) => {}
            Ok(false) => refusal = Some(BULK_ASSIGN_REFUSED.to_owned()),
            Err(EditError::Validation(message)) => refusal = Some(message),
            Err(error) => return Err(fail(error)),
        }
    }
    if let Some(priority) = bulk.priority {
        let edit = EditTask {
            priority: Some(priority),
            ..EditTask::default()
        };
        db.edit_task(id, &edit, now_unix())
            .map_err(|e| fail(e.into()))?;
    }
    let overrides: [(bool, OverrideFn, &str); 2] = [
        (wants_model(args), apply_model, BULK_MODEL_REFUSED),
        (
            wants_reasoning(args),
            apply_reasoning,
            BULK_REASONING_REFUSED,
        ),
    ];
    for (wanted, apply, refused) in overrides {
        if !wanted {
            continue;
        }
        match apply(db, id, args, now_unix()).map_err(EditError::from) {
            Ok(true) => {}
            Ok(false) => refusal = Some(refused.to_owned()),
            Err(EditError::Validation(message)) => refusal = Some(message),
            Err(error) => return Err(fail(error)),
        }
    }
    Ok(refusal)
}

/// The whole bulk edit against an open board: one result per id, in
/// input order, repeats included.
pub(crate) fn bulk_update(db: &KanbanDb, ids: &[String], bulk: &BulkTaskBody) -> KResult<Value> {
    let args = bulk.as_update();
    let mut results = Vec::with_capacity(ids.len());
    for id in ids {
        let outcome = match db.get_task(id) {
            Ok(None) => Err(BULK_NOT_FOUND.to_owned()),
            Ok(Some(_)) => bulk_apply_one(db, id, bulk, &args),
            Err(error) => Err(EditError::Storage(error).row_message("")),
        };
        let mut entry = Map::new();
        entry.insert("id".to_owned(), json!(id));
        match outcome {
            Ok(None) => {
                entry.insert("ok".to_owned(), json!(true));
            }
            Ok(Some(error)) | Err(error) => {
                entry.insert("ok".to_owned(), json!(false));
                entry.insert("error".to_owned(), json!(error));
            }
        }
        results.push(Value::Object(entry));
    }
    Ok(json!({ "results": results }))
}

/// `PATCH /api/plugins/kanban/tasks/{task_id}`.
async fn patch_task(
    State(state): State<DashboardState>,
    task_id: Result<AxPath<String>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
    body: Result<Json<UpdateTaskBody>, JsonRejection>,
) -> Response {
    respond(patch_response(state, task_id, query, body).await)
}

async fn patch_response(
    state: DashboardState,
    task_id: Result<AxPath<String>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
    body: Result<Json<UpdateTaskBody>, JsonRejection>,
) -> KResult<Value> {
    let task_id = path_params(task_id)?;
    let query = query_params(query)?;
    let body = json_body(body)?;
    board_call(state, query.board, move |_board, db| {
        update_task(&db, &task_id, &body)
    })
    .await
}

/// `POST /api/plugins/kanban/tasks/bulk`.
async fn bulk_tasks(
    State(state): State<DashboardState>,
    query: Result<Query<BoardQuery>, QueryRejection>,
    body: Result<Json<BulkTaskBody>, JsonRejection>,
) -> Response {
    respond(bulk_response(state, query, body).await)
}

async fn bulk_response(
    state: DashboardState,
    query: Result<Query<BoardQuery>, QueryRejection>,
    body: Result<Json<BulkTaskBody>, JsonRejection>,
) -> KResult<Value> {
    let query = query_params(query)?;
    let body = json_body(body)?;
    // Refused before the board is selected, as upstream does.
    let ids: Vec<String> = body
        .ids
        .iter()
        .filter(|id| !id.is_empty())
        .cloned()
        .collect();
    if ids.is_empty() {
        return Err(detail(StatusCode::BAD_REQUEST, IDS_REQUIRED_DETAIL));
    }
    board_call(state, query.board, move |_board, db| {
        bulk_update(&db, &ids, &body)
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

/// The card-edit routes, by exact full path. `PATCH` on the task path
/// merges with the drawer `GET` and the `DELETE`; the static `bulk`
/// segment wins over the `{task_id}` capture.
pub fn routes() -> Router<DashboardState> {
    Router::new()
        .route(TASK_PATH, patch(patch_task))
        .route(BULK_PATH, post(bulk_tasks))
}

#[cfg(test)]
mod tests {
    use crate::state::RuntimeState;
    use hermes_kanban::{CreateTask, KanbanDb, now_unix};
    use serde_json::{Value, json};
    use std::path::Path;
    use std::sync::Arc;

    /// Serve the whole kanban root router for `home`; returns the base URL.
    async fn serve(home: &Path) -> String {
        let state: crate::dashboard_api::DashboardState =
            Arc::new(RuntimeState::new(31337, home.to_path_buf()));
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

    async fn send(request: reqwest::RequestBuilder) -> (u16, Value) {
        let response = request.send().await.expect("transport");
        let status = response.status().as_u16();
        let body = response.json::<Value>().await.unwrap_or(Value::Null);
        (status, body)
    }

    async fn patch(base: &str, task_id: &str, body: Value) -> (u16, Value) {
        send(
            reqwest::Client::new()
                .patch(format!("{base}/tasks/{task_id}"))
                .json(&body),
        )
        .await
    }

    async fn bulk(base: &str, body: Value) -> (u16, Value) {
        send(
            reqwest::Client::new()
                .post(format!("{base}/tasks/bulk"))
                .json(&body),
        )
        .await
    }

    /// PATCH that must succeed; returns the card.
    async fn patched(base: &str, task_id: &str, body: Value) -> Value {
        let (status, response) = patch(base, task_id, body).await;
        assert_eq!(status, 200, "{response}");
        response["task"].clone()
    }

    fn create(db: &KanbanDb, title: &str, assignee: Option<&str>, parents: &[&str]) -> String {
        db.create_task(
            &CreateTask {
                title: title.to_owned(),
                assignee: assignee.map(str::to_owned),
                parents: parents.iter().map(|p| (*p).to_owned()).collect(),
                ..CreateTask::default()
            },
            now_unix(),
        )
        .expect("create task")
        .id
    }

    /// Payload of the latest `kind` event of `task_id`.
    fn last_event(db: &KanbanDb, task_id: &str, kind: &str) -> Value {
        let events = db.list_events(task_id).expect("events");
        let event = events
            .iter()
            .rev()
            .find(|e| e.kind == kind)
            .unwrap_or_else(|| panic!("no {kind} event on {task_id}"));
        serde_json::from_str(event.payload.as_deref().expect("payload")).expect("payload json")
    }

    #[tokio::test]
    async fn patch_review_and_bulk_partial() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let db = KanbanDb::open(&home.join("kanban.db")).expect("open default board");
        let base = serve(home).await;

        // Combined assignee + review: the review captures the original
        // implementer before the card routes to the reviewer; reopening
        // hands it back.
        let work = create(&db, "implement", Some("builder"), &[]);
        let card = patched(
            &base,
            &work,
            json!({"status": "review", "assignee": "reviewer", "summary": "ready for eyes"}),
        )
        .await;
        assert_eq!(
            (card["status"].clone(), card["assignee"].clone()),
            (json!("review"), json!("reviewer"))
        );
        let requested = last_event(&db, &work, "review_requested");
        assert_eq!(requested["implementer"], "builder");
        assert_eq!(requested["reviewer"], "reviewer");
        let card = patched(&base, &work, json!({"status": "ready"})).await;
        assert_eq!(
            (card["status"].clone(), card["assignee"].clone()),
            (json!("ready"), json!("builder"))
        );
        // An explicitly empty reviewer: the review lands, then the card
        // is unassigned.
        let card = patched(&base, &work, json!({"status": "review", "assignee": ""})).await;
        assert_eq!(
            (card["status"].clone(), card["assignee"].clone()),
            (json!("review"), Value::Null)
        );
        assert_eq!(
            last_event(&db, &work, "review_requested")["implementer"],
            "builder"
        );

        // Rejected verbs are 400s; a missing task is a 404.
        assert_eq!(
            patch(&base, &work, json!({"status": "bogus"})).await,
            (400, json!({"detail": "unknown status: bogus"}))
        );
        assert_eq!(
            patch(&base, &work, json!({"status": "running"})).await,
            (
                400,
                json!({"detail": "Cannot set status to 'running' directly; use the dispatcher/claim path"})
            )
        );
        assert_eq!(
            patch(&base, "t_ghost", json!({"status": "done"})).await,
            (404, json!({"detail": "task t_ghost not found"}))
        );
        // Completion with no evidence is a validation 400.
        let bare = create(&db, "bare", None, &[]);
        assert_eq!(
            patch(&base, &bare, json!({"status": "done"})).await,
            (
                400,
                json!({"detail": format!("task {bare} has no completion evidence (result/summary empty)")})
            )
        );

        // An unfinished parent: 409 naming it; the earlier assignment
        // in the same PATCH is kept (upstream partial apply).
        let parent = create(&db, "parent", None, &[]);
        let child = create(&db, "child", None, &[&parent]);
        let parent_status = db
            .get_task(&parent)
            .expect("load parent")
            .expect("parent exists")
            .status;
        let open_parent = format!(
            "cannot move {child} to 'done': unsatisfied parent dependencies: \
             {parent} ({parent_status}); complete the parents first (done or archived)"
        );
        assert_eq!(
            patch(
                &base,
                &child,
                json!({"assignee": "builder", "status": "done", "result": "x"})
            )
            .await,
            (409, json!({ "detail": open_parent }))
        );
        assert_eq!(
            db.get_task(&child)
                .expect("load")
                .expect("child")
                .assignee
                .as_deref(),
            Some("builder")
        );
        assert_eq!(
            patch(&base, &child, json!({"status": "ready"})).await,
            (
                409,
                json!({"detail": format!(
                    "Cannot move to 'ready': blocked by parent(s) not done — \
                     'parent' ({parent}, status={parent_status})"
                )})
            )
        );

        // Title/body/priority; a blank title is refused.
        assert_eq!(
            patch(&base, &bare, json!({"title": "   "})).await,
            (400, json!({"detail": "title cannot be empty"}))
        );
        let card = patched(
            &base,
            &bare,
            json!({"title": "  Renamed  ", "body": "details", "priority": 3}),
        )
        .await;
        assert_eq!(
            (
                card["title"].clone(),
                card["body"].clone(),
                card["priority"].clone()
            ),
            (json!("Renamed"), json!("details"), json!(3))
        );

        // Model and reasoning overrides: clearing the model keeps the
        // reasoning effort; provider alone does nothing.
        let card = patched(
            &base,
            &bare,
            json!({"model_override": " gpt-x ", "provider_override": "openai", "reasoning_effort": "none"}),
        )
        .await;
        assert_eq!(
            (
                card["model_override"].clone(),
                card["provider_override"].clone(),
                card["reasoning_effort"].clone()
            ),
            (json!("gpt-x"), json!("openai"), json!("none"))
        );
        let card = patched(&base, &bare, json!({"provider_override": "other"})).await;
        assert_eq!(card["provider_override"], "openai");
        let card = patched(&base, &bare, json!({"clear_model_override": true})).await;
        assert_eq!(
            (
                card["model_override"].clone(),
                card["provider_override"].clone(),
                card["reasoning_effort"].clone()
            ),
            (Value::Null, Value::Null, json!("none"))
        );
        let (status, body) = patch(&base, &bare, json!({"reasoning_effort": "extreme"})).await;
        assert_eq!(status, 400, "{body}");
        assert!(
            body["detail"]
                .as_str()
                .expect("detail")
                .starts_with("reasoning_effort must be one of"),
            "{body}"
        );
        let card = patched(&base, &bare, json!({"clear_reasoning_effort": true})).await;
        assert_eq!(card["reasoning_effort"], Value::Null);

        // Bulk: input order, repeats kept, blanks dropped; a refused
        // transition still sets the priority.
        let a = create(&db, "bulk a", None, &[]);
        let (status, body) = bulk(
            &base,
            json!({"ids": [a, "t_ghost", child, "", a], "status": "done",
                   "result": "bulk done", "priority": 9}),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body,
            json!({"results": [
                {"id": a, "ok": true},
                {"id": "t_ghost", "ok": false, "error": "not found"},
                {"id": child, "ok": false, "error": open_parent},
                {"id": a, "ok": false, "error": "transition to 'done' refused"},
            ]})
        );
        let child_task = db.get_task(&child).expect("load").expect("child");
        assert_eq!(child_task.priority, 9);
        assert_eq!(
            db.get_task(&a).expect("load").expect("a").status.as_str(),
            "done"
        );
        // A bad verb ends that row: the priority is not applied.
        assert_eq!(
            bulk(&base, json!({"ids": [a], "status": "bogus", "priority": 1})).await,
            (
                200,
                json!({"results": [{"id": a, "ok": false, "error": "unknown status 'bogus'"}]})
            )
        );
        assert_eq!(db.get_task(&a).expect("load").expect("a").priority, 9);
        // Archive takes precedence over status; a second archive refuses.
        assert_eq!(
            bulk(
                &base,
                json!({"ids": [a], "archive": true, "status": "ready"})
            )
            .await,
            (200, json!({"results": [{"id": a, "ok": true}]}))
        );
        assert_eq!(
            db.get_task(&a).expect("load").expect("a").status.as_str(),
            "archived"
        );
        assert_eq!(
            bulk(&base, json!({"ids": [a], "archive": true})).await,
            (
                200,
                json!({"results": [{"id": a, "ok": false, "error": "archive refused"}]})
            )
        );
        assert_eq!(
            bulk(&base, json!({"ids": ["", ""]})).await,
            (400, json!({"detail": "ids is required"}))
        );
        let (status, _) = bulk(&base, json!({"status": "done"})).await;
        assert_eq!(status, 422);
    }
}
