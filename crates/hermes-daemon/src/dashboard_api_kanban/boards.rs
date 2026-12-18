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

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use axum::Json;
use axum::Router;
use axum::extract::rejection::QueryRejection;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use hermes_kanban::TaskStatus;
use hermes_kanban::kernel::{BoardProject, list_board_projects};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{KResult, bad_body, blocking, board_error, detail, query_params};
use crate::dashboard_api::{DashboardState, profile_home};
use crate::dashboard_api_files::find_git_root;
use crate::kanban_boards::{
    BoardRef, discover_boards, open_board_snapshot, read_meta, select_board,
};

/// Full path of the board list.
const BOARDS_PATH: &str = "/api/plugins/kanban/boards";
/// Full path of the project selector.
const PROJECTS_PATH: &str = "/api/plugins/kanban/projects";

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
    let workspace_kind = default_workspace_kind(meta.default_workdir.as_deref());
    let project = meta
        .project_id
        .as_deref()
        .and_then(|id| project_name(projects, id));
    let Value::Object(mut entry) = serde_json::to_value(&meta).map_err(|error| {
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
    entry.insert("db_path".to_owned(), json!(board.db.display().to_string()));
    entry.insert("is_current".to_owned(), json!(board.slug == current));
    entry.insert("counts".to_owned(), json!(counts));
    entry.insert("total".to_owned(), json!(total));
    entry.insert("default_workspace_kind".to_owned(), json!(workspace_kind));
    entry.insert("project_name".to_owned(), json!(project));
    Ok(Value::Object(entry))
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

/// The board-list and project-list routes, by exact full path.
pub fn routes() -> Router<DashboardState> {
    Router::new()
        .route(BOARDS_PATH, get(list_boards))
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
}
