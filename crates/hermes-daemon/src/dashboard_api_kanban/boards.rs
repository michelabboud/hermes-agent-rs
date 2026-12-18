//! Kanban board switcher and project selector (K14): `GET /boards`
//! (the upstream Python plugin's `list_boards`, annotated as
//! `kanban_db.list_boards` does) and `GET /projects`
//! (`list_kanban_projects`).
//!
//! The board list never creates, opens read-write or migrates a
//! database: discovery reads directory entries and `board.json` only
//! ([`discover_boards`], [`read_meta`]), and counts open a live board's
//! existing database read-only ([`open_board_snapshot`]). A missing or
//! unreadable database counts as `{}`, as upstream's `_board_counts`
//! does, and an archived tombstone is never opened. `current` is the
//! board the dashboard serves with no selector — the same
//! environment / `current` pointer / `default` resolution as
//! [`select_board`], so a stale or archived pointer reads `default`.
//!
//! Projects come from the profile's `projects.db`, owned by the
//! projects store and read through the kanban kernel's read-only
//! projection ([`list_board_projects`]); a missing store is an empty
//! selector, never created.
//!
//! Board mutations (K15) — `POST /boards` (create, or re-put an
//! existing board), `PATCH /boards/{slug}`, `POST /boards/{slug}/switch`
//! and `DELETE /boards/{slug}` — are the wire layer over the K15a
//! lifecycle API ([`put_board`], [`set_current_board`],
//! [`remove_board`]), which owns every write under the exclusive board
//! lifecycle lock. This layer validates the slug before any filesystem
//! use, validates and canonicalizes a client workdir (upstream
//! `_validate_workdir`), and resolves a project id or slug (upstream
//! `_resolve_project`). Switching writes only the profile's `current`
//! pointer — never the process environment — so an operator's
//! `HERMES_KANBAN_BOARD` pin still wins for requests with no selector,
//! and every `current` returned here is that effective board. Archived
//! boards are never reopened: switch and edit refuse them with 404
//! (stricter than upstream's switch check).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::Router;
use axum::extract::rejection::{JsonRejection, PathRejection, QueryRejection};
use axum::extract::{Path as AxPath, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, patch, post};
use hermes_home::EnvSource;
use hermes_kanban::kernel::{BoardProject, list_board_projects, resolve_project_link};
use hermes_kanban::{ResolvedProject, TaskStatus};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value, json};

use super::{
    KResult, bad_body, blocking, board_error, detail, json_body, path_params, query_params,
};
use crate::dashboard_api::{DashboardState, profile_home};
use crate::dashboard_api_files::find_git_root;
use crate::kanban_board_lifecycle::{BoardPatch, put_board, remove_board, set_current_board};
use crate::kanban_boards::{
    BOARDS_DIR, BoardError, BoardMeta, BoardRef, DB_FILE, DEFAULT_BOARD, KANBAN_DIR,
    board_for_slug, board_lifecycle_lock, discover_boards, entry, invalid_slug_message,
    normalize_slug, open_board_snapshot, read_meta, select_board,
};

/// Full path of the board list (GET) and board creation (POST).
const BOARDS_PATH: &str = "/api/plugins/kanban/boards";
/// Full path of one board: edit (PATCH) and removal (DELETE).
const BOARD_PATH: &str = "/api/plugins/kanban/boards/{slug}";
/// Full path of the board switch.
const SWITCH_PATH: &str = "/api/plugins/kanban/boards/{slug}/switch";
/// Full path of the project selector.
const PROJECTS_PATH: &str = "/api/plugins/kanban/projects";

/// 400 detail for a create whose slug is blank.
const SLUG_REQUIRED_DETAIL: &str = "board slug is required";
/// 400 detail for a workdir that is not absolute after `~` expansion
/// (upstream `_validate_workdir`'s exact text).
const WORKDIR_NOT_ABSOLUTE_DETAIL: &str = "Project directory must be an absolute path.";
/// 400 detail for a workdir that is not an existing directory
/// (upstream `_validate_workdir`'s exact text).
const WORKDIR_NOT_DIRECTORY_DETAIL: &str = "Project directory must be an existing directory.";
/// 500 detail when the projects store cannot be read; the cause is logged.
const RESOLVE_PROJECT_FAILED_DETAIL: &str = "failed to resolve project";
/// The operator-home prefix a workdir may start with (`~` or `~/…`;
/// `~user` is not expanded and so fails the absolute-path check).
const HOME_PREFIX: &str = "~";

/// The projects store, in the profile home (owned by the projects
/// component; the kanban tools read the same file).
const PROJECTS_DB_FILE: &str = "projects.db";

/// Detail when the projects store cannot be read; the cause is logged.
const LIST_PROJECTS_FAILED_DETAIL: &str = "failed to list projects";

/// Recommended workspace for a board with no default workdir.
const WORKSPACE_SCRATCH: &str = "scratch";
/// Recommended workspace when the default workdir is inside a git
/// checkout. A recommendation only: worker admission verifies the
/// actual worktree identity.
const WORKSPACE_WORKTREE: &str = "worktree";
/// Recommended workspace for any other default workdir.
const WORKSPACE_DIR: &str = "dir";

/// Every task status, counted one by one (`archived` included).
const COUNTED_STATUSES: [TaskStatus; 9] = [
    TaskStatus::Triage,
    TaskStatus::Todo,
    TaskStatus::Scheduled,
    TaskStatus::Ready,
    TaskStatus::Running,
    TaskStatus::Blocked,
    TaskStatus::Review,
    TaskStatus::Done,
    TaskStatus::Archived,
];

/// `GET /boards` query. Unknown parameters are ignored.
#[derive(Debug, Default, Deserialize)]
struct BoardsQuery {
    /// Pydantic-style boolean text; absent means `false`.
    include_archived: Option<String>,
}

/// Pydantic's lax boolean text for a query parameter.
fn parse_query_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "t" | "yes" | "y" | "on" => Some(true),
        "0" | "false" | "f" | "no" | "n" | "off" => Some(false),
        _ => None,
    }
}

/// Per-status task counts of a live board: statuses with no task are
/// omitted, as upstream's `GROUP BY status` omits them. A board with no
/// database, or one that cannot be opened or counted, is `{}` (logged).
fn board_counts(board: &BoardRef) -> BTreeMap<&'static str, i64> {
    let db = match open_board_snapshot(board) {
        Ok(Some(db)) => db,
        Ok(None) => return BTreeMap::new(),
        // The refused or failed path was logged by the check.
        Err(_) => return BTreeMap::new(),
    };
    let mut counts = BTreeMap::new();
    for status in COUNTED_STATUSES {
        match db.count_status(status) {
            Ok(0) => {}
            Ok(count) => {
                counts.insert(status.as_str(), count);
            }
            Err(error) => {
                eprintln!(
                    "hermes-agent dashboard: kanban board '{}': counting failed: {error}",
                    board.slug
                );
                return BTreeMap::new();
            }
        }
    }
    counts
}

/// Recommended workspace kind for a board's default workdir (upstream
/// `_default_workspace_kind`): `scratch` without one, `worktree` when
/// its canonical path lies inside a git checkout (probed up to the
/// filesystem root), `dir` otherwise — including a workdir that does
/// not exist or is not absolute, which is never resolved against the
/// daemon's own working directory.
fn default_workspace_kind(workdir: Option<&str>) -> &'static str {
    let Some(workdir) = workdir else {
        return WORKSPACE_SCRATCH;
    };
    let path = Path::new(workdir);
    if !path.is_absolute() {
        return WORKSPACE_DIR;
    }
    let Ok(canonical) = fs::canonicalize(path) else {
        return WORKSPACE_DIR;
    };
    let root = canonical.ancestors().last().unwrap_or(&canonical);
    if find_git_root(&canonical, root).is_some() {
        WORKSPACE_WORKTREE
    } else {
        WORKSPACE_DIR
    }
}

/// The name of the project a board links, matched by id first and then
/// by slug (the order of `resolve_project_link`). Archived projects
/// still name their boards.
fn project_name(projects: &[BoardProject], id_or_slug: &str) -> Option<String> {
    let slug = id_or_slug.to_lowercase();
    projects
        .iter()
        .find(|project| project.id == id_or_slug)
        .or_else(|| projects.iter().find(|project| project.slug == slug))
        .map(|project| project.name.clone())
}

/// All projects (archived included) for naming boards. The board list
/// does not depend on the projects store: a failure is logged and the
/// boards are served without project names.
fn projects_for_names(home: &Path) -> Vec<BoardProject> {
    match list_board_projects(&home.join(PROJECTS_DB_FILE), true) {
        Ok(projects) => projects,
        Err(error) => {
            eprintln!(
                "hermes-agent dashboard: kanban board list: project names unavailable: {error}"
            );
            Vec::new()
        }
    }
}

/// One board of the switcher: its [`read_meta`] fields plus `db_path`,
/// `is_current`, `counts` (archived tasks included), `total` (archived
/// tasks excluded), `default_workspace_kind` and `project_name` (null
/// when unlinked or unresolved). An archived board's database is never
/// opened, so its counts are `{}`.
fn annotate_board(board: &BoardRef, current: &str, projects: &[BoardProject]) -> KResult<Value> {
    let meta = read_meta(board);
    let counts = if meta.archived {
        BTreeMap::new()
    } else {
        board_counts(board)
    };
    let total: i64 = counts
        .iter()
        .filter(|(status, _)| **status != TaskStatus::Archived.as_str())
        .map(|(_, count)| count)
        .sum();
    let mut entry = board_fields(&meta, &board.db, projects)?;
    entry.insert("is_current".to_owned(), json!(board.slug == current));
    entry.insert("counts".to_owned(), json!(counts));
    entry.insert("total".to_owned(), json!(total));
    Ok(Value::Object(entry))
}

/// A board's metadata plus the fields every board payload carries:
/// `db_path`, `default_workspace_kind` and `project_name` (null when
/// unlinked or unresolved).
fn board_fields(
    meta: &BoardMeta,
    db: &Path,
    projects: &[BoardProject],
) -> KResult<Map<String, Value>> {
    let workspace_kind = default_workspace_kind(meta.default_workdir.as_deref());
    let project = meta
        .project_id
        .as_deref()
        .and_then(|id| project_name(projects, id));
    let Value::Object(mut entry) = serde_json::to_value(meta).map_err(|error| {
        eprintln!("hermes-agent dashboard: kanban board metadata did not serialize: {error}");
        detail(
            StatusCode::INTERNAL_SERVER_ERROR,
            super::OPERATION_FAILED_DETAIL,
        )
    })?
    else {
        eprintln!("hermes-agent dashboard: kanban board metadata is not a JSON object");
        return Err(detail(
            StatusCode::INTERNAL_SERVER_ERROR,
            super::OPERATION_FAILED_DETAIL,
        ));
    };
    entry.insert("db_path".to_owned(), json!(db.display().to_string()));
    entry.insert("default_workspace_kind".to_owned(), json!(workspace_kind));
    entry.insert("project_name".to_owned(), json!(project));
    Ok(entry)
}

/// `GET /boards?include_archived=` — every board of the serving
/// profile, default first, and the current board's slug.
async fn list_boards(
    State(state): State<DashboardState>,
    query: Result<Query<BoardsQuery>, QueryRejection>,
) -> Response {
    match boards_response(state, query).await {
        Ok(body) => Json(body).into_response(),
        Err(response) => response,
    }
}

async fn boards_response(
    state: DashboardState,
    query: Result<Query<BoardsQuery>, QueryRejection>,
) -> KResult<Value> {
    let query = query_params(query)?;
    let include_archived = match query.include_archived.as_deref() {
        None => false,
        Some(raw) => parse_query_bool(raw).ok_or_else(bad_body)?,
    };
    blocking(move || {
        let home = profile_home(&state, None)?;
        let current = select_board(&home, None).map_err(board_error)?.slug;
        let boards = discover_boards(&home, include_archived).map_err(board_error)?;
        let projects = projects_for_names(&home);
        let boards = boards
            .iter()
            .map(|board| annotate_board(board, &current, &projects))
            .collect::<KResult<Vec<_>>>()?;
        Ok(json!({ "boards": boards, "current": current }))
    })
    .await
}

/// The selector projection of one project (no `archived` flag: the
/// selector lists active projects only).
fn project_json(project: &BoardProject) -> Value {
    json!({
        "id": project.id,
        "slug": project.slug,
        "name": project.name,
        "primary_path": project.primary_path,
        "icon": project.icon,
        "color": project.color,
    })
}

/// `GET /projects` — the serving profile's active projects, oldest
/// first. Takes no body and no query. A missing store is `[]`; an
/// unreadable one is a 500 `failed to list projects` (cause logged).
async fn list_projects(State(state): State<DashboardState>) -> Response {
    let listed = blocking(move || {
        let home = profile_home(&state, None)?;
        list_board_projects(&home.join(PROJECTS_DB_FILE), false).map_err(|error| {
            eprintln!("hermes-agent dashboard: kanban projects: listing failed: {error}");
            detail(
                StatusCode::INTERNAL_SERVER_ERROR,
                LIST_PROJECTS_FAILED_DETAIL,
            )
        })
    })
    .await;
    match listed {
        Ok(projects) => Json(json!({
            "projects": projects.iter().map(project_json).collect::<Vec<_>>(),
        }))
        .into_response(),
        Err(response) => response,
    }
}

/// Deserialize a field that is present in the body (`Some`), keeping an
/// explicit `null` (`Some(None)`) apart from an omitted field (`None`,
/// via `#[serde(default)]`).
fn present<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

/// `POST /boards` body (upstream `CreateBoardBody`). Unknown fields are
/// ignored; `null` is the same as omitted, except for `switch`, which
/// must be a boolean when present.
#[derive(Debug, Deserialize)]
struct CreateBoardBody {
    slug: String,
    name: Option<String>,
    description: Option<String>,
    icon: Option<String>,
    color: Option<String>,
    default_workdir: Option<String>,
    project_id: Option<String>,
    #[serde(default)]
    switch: bool,
}

/// `PATCH /boards/{slug}` body (upstream `RenameBoardBody`): the
/// display and scope fields only — a `slug` or `switch` is ignored, so
/// the slug is immutable. `null` keeps the stored value; for the two
/// scope fields an omitted field and an explicit `null` differ (a
/// newly selected project fills the workdir only when it is omitted).
#[derive(Debug, Default, Deserialize)]
struct PatchBoardBody {
    name: Option<String>,
    description: Option<String>,
    icon: Option<String>,
    color: Option<String>,
    #[serde(default, deserialize_with = "present")]
    default_workdir: Option<Option<String>>,
    #[serde(default, deserialize_with = "present")]
    project_id: Option<Option<String>>,
}

/// `DELETE /boards/{slug}` query. Unknown parameters are ignored.
#[derive(Debug, Default, Deserialize)]
struct DeleteQuery {
    /// Pydantic-style boolean text; absent means `false` (archive).
    delete: Option<String>,
}

/// A path slug normalized before any filesystem use: malformed or blank
/// is 400 with the slug message.
fn path_slug(raw: &str) -> KResult<String> {
    match normalize_slug(raw) {
        Ok(Some(slug)) => Ok(slug),
        Ok(None) => Err(detail(StatusCode::BAD_REQUEST, invalid_slug_message(raw))),
        Err(message) => Err(detail(StatusCode::BAD_REQUEST, message)),
    }
}

/// The operator's own home directory, for `~` expansion (never the
/// profile home, which is a Hermes directory).
fn operator_home() -> Option<PathBuf> {
    hermes_home::ProcessEnv.home_dir()
}

/// Expand a leading `~` or `~/` under `user_home` (Python's
/// `os.path.expanduser` for the current user). `~user` forms, and any
/// `~` when no home is known, are returned unchanged.
fn expand_user(raw: &str, user_home: Option<&Path>) -> PathBuf {
    let Some(rest) = raw.strip_prefix(HOME_PREFIX) else {
        return PathBuf::from(raw);
    };
    let Some(home) = user_home else {
        return PathBuf::from(raw);
    };
    if rest.is_empty() {
        return home.to_path_buf();
    }
    match rest.strip_prefix(std::path::MAIN_SEPARATOR) {
        Some(tail) => home.join(tail.trim_start_matches(std::path::MAIN_SEPARATOR)),
        None => PathBuf::from(raw),
    }
}

/// Upstream `_validate_workdir`: expand `~`, require an absolute path
/// naming an existing directory, and return its canonical form (every
/// symlink resolved). A non-blank, trimmed `raw` is expected.
fn validate_workdir(raw: &str, user_home: Option<&Path>) -> KResult<String> {
    let expanded = expand_user(raw, user_home);
    if !expanded.is_absolute() {
        return Err(detail(StatusCode::BAD_REQUEST, WORKDIR_NOT_ABSOLUTE_DETAIL));
    }
    let not_directory = || detail(StatusCode::BAD_REQUEST, WORKDIR_NOT_DIRECTORY_DETAIL);
    let canonical = match fs::canonicalize(&expanded) {
        Ok(canonical) => canonical,
        Err(error) => {
            eprintln!(
                "hermes-agent dashboard: kanban board workdir {}: {error}",
                expanded.display()
            );
            return Err(not_directory());
        }
    };
    if !canonical.is_dir() {
        return Err(not_directory());
    }
    canonical.into_os_string().into_string().map_err(|path| {
        eprintln!(
            "hermes-agent dashboard: kanban board workdir is not UTF-8 once resolved: {}",
            PathBuf::from(path).display()
        );
        not_directory()
    })
}

/// A client workdir field: blank clears (`Some("")`), anything else is
/// validated and canonicalized.
fn workdir_field(raw: &str, user_home: Option<&Path>) -> KResult<String> {
    let raw = raw.trim();
    if raw.is_empty() {
        Ok(String::new())
    } else {
        validate_workdir(raw, user_home)
    }
}

/// Upstream `_resolve_project`: a blank reference is no scope
/// (`Ok(None)`); otherwise the project by id, then by slug, from the
/// profile's projects store (archived projects included, as the link
/// resolver reads them). Unknown is 400 `project '<ref>' does not
/// exist`; a symlinked or unreadable store is a scrubbed 500.
fn resolve_project(home: &Path, raw: &str) -> KResult<Option<ResolvedProject>> {
    let reference = raw.trim();
    if reference.is_empty() {
        return Ok(None);
    }
    let store = home.join(PROJECTS_DB_FILE);
    // Refuse a symlinked store (logged), as the project selector does.
    entry(&store).map_err(board_error)?;
    match resolve_project_link(&store, reference) {
        Ok(Some(project)) => Ok(Some(project)),
        Ok(None) => Err(detail(
            StatusCode::BAD_REQUEST,
            format!("project '{reference}' does not exist"),
        )),
        Err(error) => {
            eprintln!("hermes-agent dashboard: kanban board project lookup failed: {error}");
            Err(detail(
                StatusCode::INTERNAL_SERVER_ERROR,
                RESOLVE_PROJECT_FAILED_DETAIL,
            ))
        }
    }
}

/// A board's database path, derived from its slug exactly as selection
/// derives it (`<home>/kanban.db`, or `<home>/kanban/boards/<slug>/kanban.db`).
fn board_db_path(home: &Path, slug: &str) -> PathBuf {
    if slug == DEFAULT_BOARD {
        home.join(DB_FILE)
    } else {
        home.join(KANBAN_DIR)
            .join(BOARDS_DIR)
            .join(slug)
            .join(DB_FILE)
    }
}

/// The payload of a board just written: its metadata plus `db_path`,
/// `default_workspace_kind` and `project_name`.
fn written_board(home: &Path, meta: &BoardMeta) -> KResult<Value> {
    let projects = projects_for_names(home);
    let fields = board_fields(meta, &board_db_path(home, &meta.slug), &projects)?;
    Ok(Value::Object(fields))
}

/// The board the dashboard serves with no selector (environment pin,
/// then the `current` pointer, then `default`).
fn current_slug(home: &Path) -> KResult<String> {
    Ok(select_board(home, None).map_err(board_error)?.slug)
}

/// Current time in epoch seconds.
fn unix_now() -> KResult<i64> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|elapsed| i64::try_from(elapsed.as_secs()).ok())
        .ok_or_else(|| {
            eprintln!("hermes-agent dashboard: kanban board: system clock before the epoch");
            board_error(BoardError::Storage)
        })
}

fn respond(result: KResult<Value>) -> Response {
    match result {
        Ok(body) => Json(body).into_response(),
        Err(response) => response,
    }
}

/// `POST /boards` — create a board, or re-put an existing live one
/// (its database is kept and only the provided fields change), then
/// optionally switch to it. A resolved project's primary path becomes
/// the default workdir unless an explicit (non-blank) workdir is given.
async fn create_board(
    State(state): State<DashboardState>,
    body: Result<Json<CreateBoardBody>, JsonRejection>,
) -> Response {
    respond(create_response(state, body).await)
}

async fn create_response(
    state: DashboardState,
    body: Result<Json<CreateBoardBody>, JsonRejection>,
) -> KResult<Value> {
    let body = json_body(body)?;
    let slug = match normalize_slug(&body.slug) {
        Ok(Some(slug)) => slug,
        Ok(None) => return Err(detail(StatusCode::BAD_REQUEST, SLUG_REQUIRED_DETAIL)),
        Err(message) => return Err(detail(StatusCode::BAD_REQUEST, message)),
    };
    blocking(move || {
        let home = profile_home(&state, None)?;
        let user_home = operator_home();
        let workdir = body
            .default_workdir
            .as_deref()
            .map(|raw| workdir_field(raw, user_home.as_deref()))
            .transpose()?;
        let project = body
            .project_id
            .as_deref()
            .map(|raw| resolve_project(&home, raw))
            .transpose()?;
        let explicit_workdir = workdir.as_deref().is_some_and(|w| !w.is_empty());
        let project_path = project
            .as_ref()
            .and_then(Option::as_ref)
            .and_then(|project| project.primary_path.clone());
        let default_workdir = match project_path {
            Some(path) if !explicit_workdir => Some(path),
            _ => workdir,
        };
        let patch = BoardPatch {
            name: body.name,
            description: body.description,
            icon: body.icon,
            color: body.color,
            default_workdir,
            project_id: project.map(|project| project.map(|p| p.id).unwrap_or_default()),
        };
        let meta = put_board(&home, &slug, patch, true)?;
        if body.switch {
            set_current_board(&home, &slug)?;
        }
        Ok(json!({
            "board": written_board(&home, &meta)?,
            "current": current_slug(&home)?,
        }))
    })
    .await
}

/// `PATCH /boards/{slug}` — edit a live board's display and scope
/// fields. Malformed slug 400; unknown or archived board 404 before
/// the body is validated.
async fn patch_board(
    State(state): State<DashboardState>,
    slug: Result<AxPath<String>, PathRejection>,
    body: Result<Json<PatchBoardBody>, JsonRejection>,
) -> Response {
    respond(patch_response(state, slug, body).await)
}

async fn patch_response(
    state: DashboardState,
    slug: Result<AxPath<String>, PathRejection>,
    body: Result<Json<PatchBoardBody>, JsonRejection>,
) -> KResult<Value> {
    let slug = path_slug(&path_params(slug)?)?;
    let body = json_body(body)?;
    blocking(move || {
        let home = profile_home(&state, None)?;
        {
            // Advisory existence check so a missing board is 404 before
            // any body validation; `put_board` re-checks under exclusive
            // access. The shared hold ends before that call.
            let mut lifecycle = board_lifecycle_lock(&home).map_err(board_error)?;
            lifecycle
                .with_shared(|| board_for_slug(&home, &slug))
                .map_err(board_error)?
                .map_err(board_error)?;
        }
        let user_home = operator_home();
        let workdir = match &body.default_workdir {
            Some(Some(raw)) => Some(workdir_field(raw, user_home.as_deref())?),
            Some(None) | None => None,
        };
        let project = match &body.project_id {
            Some(Some(raw)) => Some(resolve_project(&home, raw)?),
            Some(None) | None => None,
        };
        let project_path = project
            .as_ref()
            .and_then(Option::as_ref)
            .and_then(|project| project.primary_path.clone());
        let default_workdir = match project_path {
            Some(path) if body.default_workdir.is_none() => Some(path),
            _ => workdir,
        };
        let patch = BoardPatch {
            name: body.name,
            description: body.description,
            icon: body.icon,
            color: body.color,
            default_workdir,
            project_id: project.map(|project| project.map(|p| p.id).unwrap_or_default()),
        };
        let meta = put_board(&home, &slug, patch, false)?;
        Ok(json!({ "board": written_board(&home, &meta)? }))
    })
    .await
}

/// `POST /boards/{slug}/switch` — point the profile's `current` at a
/// live board. Takes no body. Malformed slug 400; unknown or archived
/// board 404.
async fn switch_board(
    State(state): State<DashboardState>,
    slug: Result<AxPath<String>, PathRejection>,
) -> Response {
    respond(switch_response(state, slug).await)
}

async fn switch_response(
    state: DashboardState,
    slug: Result<AxPath<String>, PathRejection>,
) -> KResult<Value> {
    let slug = path_slug(&path_params(slug)?)?;
    blocking(move || {
        let home = profile_home(&state, None)?;
        set_current_board(&home, &slug)?;
        Ok(json!({ "current": current_slug(&home)? }))
    })
    .await
}

/// `DELETE /boards/{slug}?delete=` — archive (default) or hard-delete a
/// named board. Takes no body. The 400 and 409 errors are the lifecycle
/// layer's own ([`remove_board`]).
async fn delete_board(
    State(state): State<DashboardState>,
    slug: Result<AxPath<String>, PathRejection>,
    query: Result<Query<DeleteQuery>, QueryRejection>,
) -> Response {
    respond(delete_response(state, slug, query).await)
}

async fn delete_response(
    state: DashboardState,
    slug: Result<AxPath<String>, PathRejection>,
    query: Result<Query<DeleteQuery>, QueryRejection>,
) -> KResult<Value> {
    let slug = path_slug(&path_params(slug)?)?;
    let query = query_params(query)?;
    let delete = match query.delete.as_deref() {
        None => false,
        Some(raw) => parse_query_bool(raw).ok_or_else(bad_body)?,
    };
    blocking(move || {
        let home = profile_home(&state, None)?;
        let result = remove_board(&home, &slug, delete, unix_now()?)?;
        Ok(json!({ "result": result, "current": current_slug(&home)? }))
    })
    .await
}

/// The board, board-mutation and project-list routes, by exact full path.
pub fn routes() -> Router<DashboardState> {
    Router::new()
        .route(BOARDS_PATH, get(list_boards).post(create_board))
        .route(BOARD_PATH, patch(patch_board).delete(delete_board))
        .route(SWITCH_PATH, post(switch_board))
        .route(PROJECTS_PATH, get(list_projects))
}

#[cfg(test)]
mod tests {
    use crate::dashboard_api::DashboardState;
    use crate::state::RuntimeState;
    use hermes_kanban::{CreateTask, KanbanDb};
    use serde_json::{Value, json};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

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

    fn task(db: &KanbanDb, title: &str, now: i64) -> String {
        let spec = CreateTask {
            title: title.to_owned(),
            ..CreateTask::default()
        };
        db.create_task(&spec, now).expect("create task").id
    }

    fn set_status(db: &KanbanDb, id: &str, status: &str) {
        db.with_connection(|conn| {
            conn.execute("UPDATE tasks SET status = ?1 WHERE id = ?2", [status, id])?;
            Ok(())
        })
        .expect("set status");
    }

    /// A named board directory with the given `board.json` bytes and,
    /// when `tasks > 0`, an initialized database holding that many
    /// parentless (so `ready`) tasks.
    fn named(home: &Path, slug: &str, meta: Option<&[u8]>, tasks: usize) -> PathBuf {
        let dir = home.join("kanban").join("boards").join(slug);
        fs::create_dir_all(&dir).expect("board dir");
        if let Some(meta) = meta {
            fs::write(dir.join("board.json"), meta).expect("board.json");
        }
        if tasks > 0 {
            let db = KanbanDb::open(&dir.join("kanban.db")).expect("board db");
            for n in 0..tasks {
                task(&db, &format!("{slug} task {n}"), 100);
            }
        }
        dir
    }

    fn board<'a>(body: &'a Value, slug: &str) -> &'a Value {
        body["boards"]
            .as_array()
            .expect("boards")
            .iter()
            .find(|b| b["slug"] == slug)
            .unwrap_or_else(|| panic!("board {slug} in {body}"))
    }

    fn slugs(body: &Value) -> Vec<&str> {
        body["boards"]
            .as_array()
            .expect("boards")
            .iter()
            .map(|b| b["slug"].as_str().expect("slug"))
            .collect()
    }

    #[tokio::test]
    async fn board_switcher_counts_and_project_projection() {
        let root = tempfile::tempdir().expect("tempdir");
        let home = root.path().join("home");
        fs::create_dir_all(&home).expect("home");

        // A fresh profile lists only the default board, without
        // creating its database.
        let base = serve(&home).await;
        let (status, body) = get(&format!("{base}/boards")).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(slugs(&body), ["default"]);
        assert_eq!(body["current"], "default");
        let default = board(&body, "default");
        assert_eq!(default["counts"], json!({}));
        assert_eq!(default["total"], 0);
        assert_eq!(default["name"], "Default");
        assert_eq!(default["is_current"], true);
        assert_eq!(default["default_workspace_kind"], "scratch");
        assert_eq!(default["project_name"], Value::Null);
        assert!(!home.join("kanban.db").exists(), "default DB never created");
        // No projects store: an empty selector.
        let (status, body) = get(&format!("{base}/projects")).await;
        assert_eq!((status, body), (200, json!({ "projects": [] })));

        // Default board: two ready, one done, one archived.
        {
            let db = KanbanDb::open(&home.join("kanban.db")).expect("default db");
            let a = task(&db, "a", 100);
            let b = task(&db, "b", 100);
            let c = task(&db, "c", 100);
            let d = task(&db, "d", 100);
            set_status(&db, &a, "ready");
            set_status(&db, &b, "ready");
            set_status(&db, &c, "done");
            set_status(&db, &d, "archived");
        }

        // Projects store: one active, one archived.
        {
            let db = KanbanDb::open(&home.join("projects.db")).expect("projects fixture");
            db.with_connection(|conn| {
                conn.execute_batch(
                    "CREATE TABLE projects (\
                        id TEXT PRIMARY KEY, slug TEXT NOT NULL UNIQUE, name TEXT NOT NULL, \
                        description TEXT, icon TEXT, color TEXT, board_slug TEXT, \
                        primary_path TEXT, created_at INTEGER NOT NULL, \
                        archived INTEGER NOT NULL DEFAULT 0); \
                     INSERT INTO projects (id, slug, name, icon, color, primary_path, \
                        created_at, archived) VALUES \
                        ('p_one', 'one', 'Project One', NULL, '#f00', '/srv/one', 100, 0), \
                        ('p_old', 'old', 'Old Project', 'O', NULL, NULL, 50, 1);",
                )?;
                Ok(())
            })
            .expect("seed projects");
        }

        // A live named board with a BOM, no name (title-cased from the
        // slug), a git workdir and a project link by id.
        let repo = root.path().join("repo");
        fs::create_dir_all(repo.join(".git")).expect("git dir");
        fs::create_dir_all(repo.join("sub")).expect("repo sub");
        let mut meta = b"\xEF\xBB\xBF".to_vec();
        meta.extend_from_slice(
            json!({
                "slug": "spoofed",
                "description": "Team board",
                "default_workdir": repo.join("sub").display().to_string(),
                "project_id": "p_one",
                "created_at": 1_700_000_000,
                "db_path": "/etc/passwd",
            })
            .to_string()
            .as_bytes(),
        );
        named(&home, "alpha-team_x", Some(&meta), 1);
        // A live named board with an explicit name, a workdir that does
        // not exist (so `dir`, never probed: a host temp directory may
        // itself sit inside a git checkout) and a link to a project
        // that does not exist.
        let plain = root.path().join("not-created");
        named(
            &home,
            "beta",
            Some(
                json!({
                    "name": "Beta Board",
                    "icon": "B",
                    "color": "#0f0",
                    "default_workdir": plain.display().to_string(),
                    "project_id": "ghost",
                    "archived": false,
                })
                .to_string()
                .as_bytes(),
            ),
            2,
        );
        // A DB-only stub (failed publication) and a metadata-only live
        // board are both excluded and never initialized.
        let stub = named(&home, "stub", None, 1);
        let pending = named(&home, "pending", Some(b"{}"), 0);
        // An archived tombstone: metadata only.
        let old = named(&home, "old", Some(br#"{"archived":true,"name":"Old"}"#), 0);
        // A directory whose name is not a valid slug.
        named(&home, "Bad.Name", Some(b"{}"), 1);
        #[cfg(unix)]
        {
            let outside = root.path().join("outside");
            let target = named(&outside, "evil", Some(b"{}"), 1);
            std::os::unix::fs::symlink(&target, home.join("kanban").join("boards").join("evil"))
                .expect("symlink board");
        }
        fs::write(home.join("kanban").join("current"), b"beta\n").expect("pointer");

        let (status, body) = get(&format!("{base}/boards?include_archived=false")).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(slugs(&body), ["default", "alpha-team_x", "beta"]);
        assert_eq!(body["current"], "beta");

        let default = board(&body, "default");
        assert_eq!(
            default["counts"],
            json!({ "ready": 2, "done": 1, "archived": 1 })
        );
        assert_eq!(default["total"], 3, "archived rows excluded from total");
        assert_eq!(default["is_current"], false);
        assert_eq!(
            default["db_path"],
            home.join("kanban.db").display().to_string()
        );

        let alpha = board(&body, "alpha-team_x");
        assert_eq!(alpha["name"], "Alpha Team X");
        assert_eq!(alpha["description"], "Team board");
        assert_eq!(alpha["icon"], "");
        assert_eq!(alpha["color"], "");
        assert_eq!(alpha["created_at"], 1_700_000_000_i64);
        assert_eq!(alpha["archived"], false);
        assert_eq!(alpha["project_id"], "p_one");
        assert_eq!(alpha["project_name"], "Project One");
        assert_eq!(alpha["default_workspace_kind"], "worktree");
        assert_eq!(alpha["counts"], json!({ "ready": 1 }));
        assert_eq!(alpha["total"], 1);
        assert_eq!(
            alpha["db_path"],
            home.join("kanban/boards/alpha-team_x/kanban.db")
                .display()
                .to_string(),
            "the DB path never comes from board.json"
        );

        let beta = board(&body, "beta");
        assert_eq!(beta["name"], "Beta Board");
        assert_eq!(beta["is_current"], true);
        assert_eq!(beta["default_workspace_kind"], "dir");
        assert_eq!(beta["project_id"], "ghost");
        assert_eq!(beta["project_name"], Value::Null);
        assert_eq!(beta["created_at"], Value::Null);
        assert_eq!(beta["counts"], json!({ "ready": 2 }));
        assert_eq!(beta["total"], 2);

        // The BOM-prefixed board.json also selects through the board
        // read (K02's archived check strips the BOM too).
        let (status, body) = get(&format!("{base}/board?board=alpha-team_x")).await;
        assert_eq!(status, 200, "{body}");

        assert!(
            !pending.join("kanban.db").exists(),
            "pending never initialized"
        );
        assert!(
            !old.join("kanban.db").exists(),
            "tombstone never initialized"
        );
        assert!(stub.join("kanban.db").is_file());

        // The archived toggle sees the tombstone, with empty counts.
        let (status, body) = get(&format!("{base}/boards?include_archived=true")).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(slugs(&body), ["default", "alpha-team_x", "beta", "old"]);
        let tomb = board(&body, "old");
        assert_eq!(tomb["archived"], true);
        assert_eq!(tomb["name"], "Old");
        assert_eq!(tomb["counts"], json!({}));
        assert_eq!(tomb["total"], 0);
        assert!(!old.join("kanban.db").exists(), "tombstone never opened");

        // An archived pointer falls back to the default board.
        fs::write(home.join("kanban").join("current"), b"old").expect("pointer");
        let (_, body) = get(&format!("{base}/boards")).await;
        assert_eq!(body["current"], "default");
        assert_eq!(board(&body, "default")["is_current"], true);

        let (status, body) = get(&format!("{base}/boards?include_archived=maybe")).await;
        assert_eq!(status, 422, "{body}");

        // Projects: active only, with the selector projection.
        let (status, body) = get(&format!("{base}/projects")).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body,
            json!({ "projects": [{
                "id": "p_one", "slug": "one", "name": "Project One",
                "primary_path": "/srv/one", "icon": "", "color": "#f00",
            }]})
        );

        // A broken projects store is a scrubbed 500.
        for name in ["projects.db", "projects.db-wal", "projects.db-shm"] {
            let path = home.join(name);
            if path.exists() {
                fs::remove_file(&path).expect("remove fixture projects db file");
            }
        }
        fs::write(
            home.join("projects.db"),
            b"not a sqlite database at all, padding",
        )
        .expect("corrupt projects");
        let (status, body) = get(&format!("{base}/projects")).await;
        assert_eq!(status, 500);
        assert_eq!(body, json!({ "detail": "failed to list projects" }));
    }

    async fn send(request: reqwest::RequestBuilder) -> (u16, Value) {
        let response = request.send().await.expect("transport");
        let status = response.status().as_u16();
        let body = response.json::<Value>().await.unwrap_or(Value::Null);
        (status, body)
    }

    async fn post(url: &str, body: Option<Value>) -> (u16, Value) {
        let request = reqwest::Client::new().post(url);
        let request = match body {
            Some(body) => request.json(&body),
            None => request,
        };
        send(request).await
    }

    async fn patch(url: &str, body: Value) -> (u16, Value) {
        send(reqwest::Client::new().patch(url).json(&body)).await
    }

    async fn delete(url: &str) -> (u16, Value) {
        send(reqwest::Client::new().delete(url)).await
    }

    fn task_count(db_path: &Path) -> usize {
        let db = KanbanDb::open(db_path).expect("open board db");
        db.with_connection(|conn| {
            let count: i64 = conn.query_row("SELECT COUNT(*) FROM tasks", [], |row| row.get(0))?;
            Ok(count)
        })
        .expect("count tasks")
        .try_into()
        .expect("non-negative count")
    }

    fn canonical(path: &Path) -> String {
        fs::canonicalize(path)
            .expect("canonicalize")
            .display()
            .to_string()
    }

    /// `~` expansion uses the injected operator home (the process
    /// environment is never changed); `~user` and a missing home are
    /// left unexpanded and so fail as relative.
    #[test]
    fn workdir_tilde_expands_under_operator_home() {
        let root = tempfile::tempdir().expect("tempdir");
        let user_home = root.path().join("operator");
        fs::create_dir_all(user_home.join("code")).expect("operator code dir");
        let canonical_home = canonical(&user_home);
        assert_eq!(
            super::workdir_field("  ~  ", Some(&user_home)).ok(),
            Some(canonical_home.clone())
        );
        assert_eq!(
            super::workdir_field("~/code", Some(&user_home)).ok(),
            Some(canonical(&user_home.join("code")))
        );
        assert_eq!(
            super::workdir_field("   ", Some(&user_home)).ok(),
            Some(String::new())
        );
        for (raw, user_home) in [("~other/code", Some(user_home.as_path())), ("~/code", None)] {
            let response = super::workdir_field(raw, user_home).expect_err(raw);
            assert_eq!(response.status(), 400, "{raw}");
        }
        assert_eq!(
            super::workdir_field("~/absent", Some(&user_home))
                .expect_err("absent")
                .status(),
            400
        );
    }

    #[tokio::test]
    async fn board_mutation_wire() {
        let root = tempfile::tempdir().expect("tempdir");
        let home = root.path().join("home");
        fs::create_dir_all(&home).expect("home");
        let work = root.path().join("work");
        fs::create_dir_all(&work).expect("work dir");
        let project_dir = root.path().join("project-one");
        fs::create_dir_all(&project_dir).expect("project dir");
        let a_file = root.path().join("a-file");
        fs::write(&a_file, b"x").expect("plain file");
        {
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
                     VALUES ('p_one', 'one', 'Project One', ?1, 100)",
                    [project_dir.display().to_string()],
                )?;
                Ok(())
            })
            .expect("seed projects");
        }
        let base = serve(&home).await;
        let boards = format!("{base}/boards");

        // Normalized create: slug trimmed and lowercased, name defaults
        // to the title of the slug, database initialized, no switch.
        let (status, body) = post(&boards, Some(json!({ "slug": "  My-Board " }))).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["current"], "default");
        let created = &body["board"];
        assert_eq!(created["slug"], "my-board");
        assert_eq!(created["name"], "My Board");
        assert_eq!(created["description"], "");
        assert_eq!(created["archived"], false);
        assert_eq!(created["default_workdir"], Value::Null);
        assert_eq!(created["project_id"], Value::Null);
        assert_eq!(created["project_name"], Value::Null);
        assert_eq!(created["default_workspace_kind"], "scratch");
        assert!(created["created_at"].is_i64(), "{created}");
        let my_db = home.join("kanban/boards/my-board/kanban.db");
        assert_eq!(created["db_path"], my_db.display().to_string());
        assert!(my_db.is_file(), "database initialized");

        // Slug validation before any filesystem use.
        assert_eq!(
            post(&boards, Some(json!({ "slug": "   " }))).await,
            (400, json!({ "detail": "board slug is required" }))
        );
        let (status, body) = post(&boards, Some(json!({ "slug": "../evil" }))).await;
        assert_eq!(status, 400, "{body}");
        assert!(
            body["detail"]
                .as_str()
                .is_some_and(|d| d.starts_with("invalid board slug '../evil'")),
            "{body}"
        );
        assert!(!home.join("kanban/evil").exists());
        let (status, _) = post(&boards, Some(json!({ "name": "no slug" }))).await;
        assert_eq!(status, 422, "slug is a required field");

        // A repeat create keeps the database and its card, applies only
        // the provided display fields, and can switch.
        {
            let db = KanbanDb::open(&my_db).expect("board db");
            task(&db, "keep me", 100);
        }
        let (status, body) = post(
            &boards,
            Some(json!({ "slug": "my-board", "description": "Mine", "switch": true })),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["current"], "my-board");
        assert_eq!(body["board"]["name"], "My Board", "absent name preserved");
        assert_eq!(body["board"]["description"], "Mine");
        assert_eq!(
            body["board"]["created_at"], created["created_at"],
            "created_at set once"
        );
        assert_eq!(task_count(&my_db), 1, "repeat create preserves the card");

        // Invalid workdirs, with the exact upstream texts.
        for (workdir, message) in [
            (
                "relative/dir",
                "Project directory must be an absolute path.",
            ),
            (
                "~user-that-is-not-expanded",
                "Project directory must be an absolute path.",
            ),
            (
                root.path().join("missing").to_str().expect("utf8"),
                "Project directory must be an existing directory.",
            ),
            (
                a_file.to_str().expect("utf8"),
                "Project directory must be an existing directory.",
            ),
        ] {
            assert_eq!(
                post(
                    &boards,
                    Some(json!({ "slug": "wd", "default_workdir": workdir }))
                )
                .await,
                (400, json!({ "detail": message })),
                "{workdir}"
            );
        }
        assert!(
            !home.join("kanban/boards/wd").exists(),
            "rejected create never touches storage"
        );

        // A valid workdir is canonicalized.
        let dotted = work.join("..").join("work");
        let (status, body) = post(
            &boards,
            Some(json!({ "slug": "wd", "default_workdir": dotted.display().to_string() })),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["board"]["default_workdir"], canonical(&work));

        // Missing project: 400 and nothing created.
        assert_eq!(
            post(
                &boards,
                Some(json!({ "slug": "ghosted", "project_id": " ghost " }))
            )
            .await,
            (400, json!({ "detail": "project 'ghost' does not exist" }))
        );
        assert!(!home.join("kanban/boards/ghosted").exists());

        // A blank project is no scope; a project by slug resolves to its
        // id, and its primary path becomes the workdir.
        let (status, body) = post(
            &boards,
            Some(json!({ "slug": "unscoped", "project_id": "  " })),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["board"]["project_id"], Value::Null);
        let (status, body) = post(
            &boards,
            Some(json!({ "slug": "scoped", "project_id": "ONE", "name": "Scoped", "icon": "S", "color": "#123" })),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        let scoped = &body["board"];
        assert_eq!(scoped["project_id"], "p_one");
        assert_eq!(scoped["project_name"], "Project One");
        assert_eq!(scoped["default_workdir"], project_dir.display().to_string());
        // `dir` or `worktree`: a host temp directory may itself sit
        // inside a git checkout.
        assert_ne!(scoped["default_workspace_kind"], "scratch");
        assert_eq!(
            (scoped["icon"].clone(), scoped["color"].clone()),
            (json!("S"), json!("#123"))
        );
        // An explicit workdir wins over the project's path.
        let (status, body) = post(
            &boards,
            Some(json!({
                "slug": "explicit",
                "project_id": "p_one",
                "default_workdir": work.display().to_string(),
            })),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["board"]["default_workdir"], canonical(&work));
        assert_eq!(body["board"]["project_id"], "p_one");

        // PATCH: immutable slug, null preserves, empty clears.
        let scoped_url = format!("{boards}/scoped");
        let (status, body) = patch(
            &scoped_url,
            json!({ "slug": "renamed", "switch": true, "name": "Renamed",
                    "default_workdir": null, "project_id": null }),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["board"]["slug"], "scoped");
        assert_eq!(body["board"]["name"], "Renamed");
        assert_eq!(body["board"]["project_id"], "p_one");
        assert_eq!(
            body["board"]["default_workdir"],
            project_dir.display().to_string()
        );
        assert!(body.get("current").is_none(), "{body}");
        assert!(!home.join("kanban/boards/renamed").exists());
        let (status, body) = patch(
            &scoped_url,
            json!({ "description": "", "icon": "", "color": "",
                    "default_workdir": "", "project_id": "" }),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        let cleared = &body["board"];
        assert_eq!(cleared["default_workdir"], Value::Null);
        assert_eq!(cleared["project_id"], Value::Null);
        assert_eq!(cleared["project_name"], Value::Null);
        assert_eq!(cleared["icon"], "");
        assert_eq!(cleared["default_workspace_kind"], "scratch");
        assert_eq!(cleared["name"], "Renamed", "omitted name preserved");
        // A newly selected project supplies the workdir only when the
        // field is omitted.
        let (status, body) = patch(&scoped_url, json!({ "project_id": "one" })).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body["board"]["default_workdir"],
            project_dir.display().to_string()
        );
        assert_eq!(body["board"]["project_id"], "p_one");
        patch(
            &scoped_url,
            json!({ "default_workdir": "", "project_id": "" }),
        )
        .await;
        let (status, body) = patch(
            &scoped_url,
            json!({ "project_id": "one", "default_workdir": null }),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["board"]["default_workdir"], Value::Null);
        let (status, body) = patch(
            &scoped_url,
            json!({ "project_id": "one", "default_workdir": work.display().to_string() }),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["board"]["default_workdir"], canonical(&work));
        assert_eq!(
            patch(&scoped_url, json!({ "default_workdir": "rel" })).await,
            (
                400,
                json!({ "detail": "Project directory must be an absolute path." })
            )
        );
        assert_eq!(
            patch(&scoped_url, json!({ "project_id": "ghost" })).await,
            (400, json!({ "detail": "project 'ghost' does not exist" }))
        );
        assert_eq!(
            patch(&format!("{boards}/nope"), json!({ "name": "x" })).await,
            (404, json!({ "detail": "board 'nope' does not exist" }))
        );
        assert_eq!(
            patch(
                &format!("{boards}/nope"),
                json!({ "default_workdir": "rel" })
            )
            .await
            .0,
            404,
            "a missing board is 404 before body validation"
        );
        let (status, body) = patch(&format!("{boards}/Bad.Name"), json!({ "name": "x" })).await;
        assert_eq!(status, 400, "{body}");
        // The default board's metadata is editable too.
        let (status, body) = patch(&format!("{boards}/default"), json!({ "name": "Main" })).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["board"]["name"], "Main");
        assert_eq!(
            body["board"]["db_path"],
            home.join("kanban.db").display().to_string()
        );

        // Switch.
        assert_eq!(
            post(&format!("{boards}/scoped/switch"), None).await,
            (200, json!({ "current": "scoped" }))
        );
        let (_, listed) = get(&boards).await;
        assert_eq!(listed["current"], "scoped");
        assert_eq!(
            post(&format!("{boards}/ghost/switch"), None).await,
            (404, json!({ "detail": "board 'ghost' does not exist" }))
        );
        let (status, _) = post(&format!("{boards}/Bad.Name/switch"), None).await;
        assert_eq!(status, 400);
        assert_eq!(
            post(&format!("{boards}/my-board/switch"), None).await,
            (200, json!({ "current": "my-board" }))
        );

        // Archive via DELETE (the default action): the database is kept
        // in the archive and the current pointer falls back.
        let (status, body) = delete(&format!("{boards}/my-board?delete=false")).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["current"], "default");
        assert_eq!(body["result"]["slug"], "my-board");
        assert_eq!(body["result"]["action"], "archived");
        let archived = PathBuf::from(body["result"]["new_path"].as_str().expect("new_path"));
        assert_eq!(
            task_count(&archived.join("kanban.db")),
            1,
            "archive keeps the DB"
        );

        // A stale archived slug: reads, switch, edit and removal refuse it.
        let (status, body) = get(&format!("{base}/board?board=my-board")).await;
        assert_eq!(status, 404, "{body}");
        let (status, _) = post(&format!("{boards}/my-board/switch"), None).await;
        assert_eq!(status, 404);
        let (status, _) = patch(&format!("{boards}/my-board"), json!({ "name": "x" })).await;
        assert_eq!(status, 404);
        assert_eq!(
            delete(&format!("{boards}/my-board")).await,
            (400, json!({ "detail": "board 'my-board' does not exist" }))
        );
        assert!(
            !home.join("kanban/boards/my-board/kanban.db").exists(),
            "archived board never reopened"
        );

        // Removal errors come from the lifecycle layer verbatim.
        assert_eq!(
            delete(&format!("{boards}/default")).await,
            (
                400,
                json!({ "detail": "the 'default' board cannot be removed" })
            )
        );
        let (status, _) = delete(&format!("{boards}/wd?delete=maybe")).await;
        assert_eq!(status, 422);
        let (status, body) = delete(&format!("{boards}/wd?delete=true")).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body["result"],
            json!({ "slug": "wd", "action": "deleted", "new_path": "" })
        );
        assert!(!home.join("kanban/boards/wd").exists());

        // Recreating an archived slug starts from an empty database.
        let (status, body) = post(&boards, Some(json!({ "slug": "my-board" }))).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(task_count(&my_db), 0);
    }
}
