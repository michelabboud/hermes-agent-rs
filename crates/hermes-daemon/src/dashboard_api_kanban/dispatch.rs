//! Kanban dispatch and preview (K26d):
//! `POST /api/plugins/kanban/dispatch?dry_run=&max=&board=`.
//!
//! Mirrors upstream `plugin_api.dispatch`: no body, a `DispatchReport`
//! (`crate::kanban_tick_report`) on 200. The serving profile is the
//! bootstrap (`default`) profile, `profile_home(&state, None)`, and the
//! board is selected exactly as every other kanban route selects it
//! (`select_board`, under shared board lifecycle access): a malformed
//! slug is 400, an unknown or archived board 404, a contended
//! lifecycle lock 409.
//!
//! # Parameters
//!
//! * `max` — the most workers this request may spawn, default
//!   [`DEFAULT_DISPATCH_MAX`]. It must be a non-negative integer:
//!   a negative or non-numeric value is 422 `invalid request
//!   parameters`. `max=0` spawns nothing; the kernel's maintenance
//!   (reclaim, promotion) still follows. The value can only lower the
//!   board's configured bound (`kanban.max_spawn`, else the per-profile
//!   cap) and the host-wide cap; it never raises them
//!   (`KanbanDriver::tick_board_at`).
//! * `dry_run` — FastAPI's boolean spellings (`true`/`false`, `1`/`0`,
//!   `yes`/`no`, `on`/`off`, `t`/`f`, `y`/`n`, any case); anything
//!   else is 422. The effective mode is `dry_run || kanban.dry_run` of
//!   the board's owner profile.
//!
//! # Preview (`dry_run` effective)
//!
//! A read-only preview through `KanbanDriver::tick_board_at`'s dry
//! path, run in a blocking call: a read-only board connection, no
//! dispatch lock, no transport preflight (so it works with no provider
//! configured), and no worker — the preview driver's worker factory is
//! a refusal that the dry path never invokes, and its in-flight slot
//! is its own, never the daemon's. A board whose database does not
//! exist yet (the default board before first use) previews as an empty
//! report and is never initialized.
//!
//! # Real dispatch
//!
//! A real tick runs only inside the daemon's running kanban driver,
//! through its nudge queue (`RuntimeState::kanban_nudge_sender`,
//! answered by `KanbanDriver::run_with_nudges`): the same blocking
//! path, board and host dispatch locks, transport preflight and
//! shutdown handling as the 60 s timer. This route never builds a
//! production driver of its own — a dashboard hosted without one
//! (unattended drivers refused, dashboard-only state, not yet
//! registered, or shut down) answers 503 `kanban dispatcher
//! unavailable` rather than sidestepping the daemon's unattended
//! execution safety checks. A full queue is 409 `kanban dispatcher
//! busy`. The route waits for the driver's actual answer, so a
//! reported spawn is one that ran (`dispatch_via_driver`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::Json;
use axum::Router;
use axum::extract::rejection::QueryRejection;
use axum::extract::{Query, State};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use hermes_kanban::{WorkerContext, WorkerFn, WorkerOutcome, now_unix};
use serde::Deserialize;

use super::{KResult, bad_body, blocking, board_error, query_params};
use crate::cron_ticker::ProfileInfo;
use crate::dashboard_api::{DashboardState, profile_home};
use crate::kanban_boards::{BoardRef, board_lifecycle_lock, select_board};
use crate::kanban_driver::{
    KanbanDaemonConfig, KanbanDriver, KanbanWorkerFactory, dispatch_via_driver,
};
use crate::kanban_tick_report::DispatchReport;

/// Full path of the dispatch endpoint.
const DISPATCH_PATH: &str = "/api/plugins/kanban/dispatch";

/// `max` when the client names none (upstream `max: int = 8`).
pub const DEFAULT_DISPATCH_MAX: usize = 8;

/// Spellings FastAPI (pydantic) accepts as a boolean `true` / `false`
/// query value, compared case-insensitively.
const TRUE_SPELLINGS: [&str; 6] = ["1", "on", "t", "true", "y", "yes"];
const FALSE_SPELLINGS: [&str; 6] = ["0", "off", "f", "false", "n", "no"];

/// Raw query: values are parsed by hand so a bad `max` or `dry_run`
/// is the shared 422 shape and a negative `max` is refused rather
/// than wrapped.
#[derive(Debug, Deserialize)]
struct DispatchQuery {
    #[serde(default)]
    dry_run: Option<String>,
    #[serde(default)]
    max: Option<String>,
    #[serde(default)]
    board: Option<String>,
}

/// A validated dispatch request.
#[derive(Debug, Clone, PartialEq, Eq)]
struct DispatchRequest {
    dry_run: bool,
    max: usize,
    board: Option<String>,
}

/// Parse a FastAPI boolean query value.
fn parse_flag(raw: &str) -> Option<bool> {
    let value = raw.trim().to_ascii_lowercase();
    if TRUE_SPELLINGS.contains(&value.as_str()) {
        Some(true)
    } else if FALSE_SPELLINGS.contains(&value.as_str()) {
        Some(false)
    } else {
        None
    }
}

/// Parse a non-negative integer `max`; negative, empty or
/// non-numeric is `None`. A value beyond `usize` saturates (it is a
/// ceiling the configured caps lower anyway).
fn parse_max(raw: &str) -> Option<usize> {
    let value: i128 = raw.trim().parse().ok()?;
    if value < 0 {
        return None;
    }
    Some(usize::try_from(value).unwrap_or(usize::MAX))
}

impl DispatchQuery {
    fn validate(self) -> KResult<DispatchRequest> {
        let dry_run = match self.dry_run.as_deref() {
            None => false,
            Some(raw) => parse_flag(raw).ok_or_else(bad_body)?,
        };
        let max = match self.max.as_deref() {
            None => DEFAULT_DISPATCH_MAX,
            Some(raw) => parse_max(raw).ok_or_else(bad_body)?,
        };
        Ok(DispatchRequest {
            dry_run,
            max,
            board: self.board,
        })
    }
}

/// Worker factory of the preview driver. The dry path never invokes
/// it; if it ever were, the worker refuses (a free requeue, logged)
/// instead of running a turn — a preview has no provider to run on.
fn preview_worker_factory() -> Arc<KanbanWorkerFactory> {
    Arc::new(|owner: &ProfileInfo, db: &Path| -> Arc<dyn WorkerFn> {
        let owner = owner.name.clone();
        let db = db.to_path_buf();
        Arc::new(move |ctx: &WorkerContext| {
            eprintln!(
                "hermes-agent dashboard: kanban: preview driver refused to run task {} of profile {owner} on {}: a dispatch preview never runs workers",
                ctx.task_id,
                db.display()
            );
            WorkerOutcome::Cancelled {
                reason: "kanban dispatch preview never runs workers".to_owned(),
            }
        })
    })
}

/// Read-only preview of one tick of `board` (blocking: call inside
/// [`blocking`]). Built per request over the daemon root, with its own
/// worker slot, so nothing is registered with the running daemon.
fn preview(
    root: PathBuf,
    python_root: Option<PathBuf>,
    board: &BoardRef,
    max: usize,
) -> KResult<DispatchReport> {
    let mut driver = KanbanDriver::with_worker_factory(root, python_root, preview_worker_factory());
    driver.tick_board_at(board, max, true, now_unix())
}

/// What the blocking resolution step decided.
enum Resolved {
    /// The preview already ran.
    Previewed(Box<DispatchReport>),
    /// A real tick of this board is asked of the running driver.
    Real(BoardRef),
}

/// `POST /api/plugins/kanban/dispatch`.
async fn dispatch(
    State(state): State<DashboardState>,
    query: Result<Query<DispatchQuery>, QueryRejection>,
) -> Response {
    match dispatch_inner(state, query).await {
        Ok(report) => Json(report).into_response(),
        Err(response) => response,
    }
}

async fn dispatch_inner(
    state: DashboardState,
    query: Result<Query<DispatchQuery>, QueryRejection>,
) -> KResult<DispatchReport> {
    let request = query_params(query)?.validate()?;
    let root = crate::dashboard_api::root_of(&state);
    let python_root = state.python_root();
    let home = profile_home(&state, None)?;
    let DispatchRequest {
        dry_run,
        max,
        board,
    } = request;
    let resolved = blocking(move || {
        let selected = {
            let mut lifecycle = board_lifecycle_lock(&home).map_err(board_error)?;
            lifecycle
                .with_shared(|| select_board(&home, board.as_deref()))
                .map_err(board_error)?
                .map_err(board_error)?
        };
        // Effective mode: the query or the owner profile's
        // `kanban.dry_run` (the running driver applies the same rule
        // to a nudge; resolving it here also lets a dry-run profile
        // preview with no driver running).
        if dry_run || KanbanDaemonConfig::at(&selected.home).dry_run {
            preview(root, python_root, &selected, max)
                .map(|report| Resolved::Previewed(Box::new(report)))
        } else {
            Ok(Resolved::Real(selected))
        }
    })
    .await?;
    match resolved {
        Resolved::Previewed(report) => Ok(*report),
        Resolved::Real(board) => dispatch_via_driver(state.kanban_nudge_sender(), board, max).await,
    }
}

/// The dispatch route, by exact full path.
pub fn routes() -> Router<DashboardState> {
    Router::new().route(DISPATCH_PATH, post(dispatch))
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use hermes_kanban::{CreateTask, KanbanDb};
    use serde_json::{Value, json};

    use crate::kanban_driver::{DispatchNudge, dispatch_nudge_channel};
    use crate::kanban_tick_report::DispatchReport;
    use crate::state::RuntimeState;

    const T0: i64 = 1_700_000_000;

    struct Dashboard {
        url: String,
        token: String,
        state: Arc<RuntimeState>,
        client: reqwest::Client,
    }

    impl Dashboard {
        async fn serve(home: &Path) -> Dashboard {
            let state = Arc::new(RuntimeState::new(31337, home.to_path_buf()));
            let token = state.dashboard_session_token().to_owned();
            let app = crate::http::dashboard_router(state.clone());
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind");
            let addr = listener.local_addr().expect("addr");
            tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            Dashboard {
                url: format!("http://{addr}/api/plugins/kanban/dispatch"),
                token,
                state,
                client: reqwest::Client::new(),
            }
        }

        async fn post_with(&self, query: &str, token: bool) -> (u16, Value) {
            let mut request = self.client.post(format!("{}{query}", self.url));
            if token {
                request = request.bearer_auth(&self.token);
            }
            let response = request.send().await.expect("transport");
            let status = response.status().as_u16();
            let text = response.text().await.expect("body text");
            (status, serde_json::from_str(&text).unwrap_or(Value::Null))
        }

        async fn post(&self, query: &str) -> (u16, Value) {
            self.post_with(query, true).await
        }
    }

    /// Publish named board `slug` under `home` and return its database.
    fn publish(home: &Path, slug: &str) -> PathBuf {
        let dir = home.join("kanban").join("boards").join(slug);
        std::fs::create_dir_all(&dir).expect("board dir");
        std::fs::write(
            dir.join("board.json"),
            json!({ "name": slug, "archived": false }).to_string(),
        )
        .expect("board.json");
        let db = dir.join("kanban.db");
        drop(KanbanDb::open(&db).expect("init board db"));
        db
    }

    fn seed_ready(db: &Path, title: &str, assignee: &str) -> String {
        KanbanDb::open(db)
            .expect("open board")
            .create_task(
                &CreateTask {
                    title: title.to_owned(),
                    assignee: Some(assignee.to_owned()),
                    ..Default::default()
                },
                T0,
            )
            .expect("create task")
            .id
    }

    /// The database file plus its WAL (absent and empty WAL are the same).
    fn db_bytes(db: &Path) -> (Vec<u8>, Vec<u8>) {
        let mut wal = db.as_os_str().to_owned();
        wal.push("-wal");
        (
            std::fs::read(db).expect("read db"),
            std::fs::read(PathBuf::from(wal)).unwrap_or_default(),
        )
    }

    /// `(event cursor, run count of task)` through a read-only handle.
    fn cursor_and_runs(db: &Path, task: &str) -> (i64, usize) {
        let db = KanbanDb::open_existing_read_only(db).expect("read-only open");
        (
            db.latest_event_id().expect("event cursor"),
            db.list_runs(task).expect("runs").len(),
        )
    }

    /// Home with a profile `worker` that has no config, no account and
    /// no provider, and a named board `alpha` holding one ready card
    /// assigned to it. The default board has no database.
    fn fixture() -> (tempfile::TempDir, PathBuf, String) {
        let home = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir_all(home.path().join("profiles").join("worker")).expect("profile");
        let alpha = publish(home.path(), "alpha");
        let task = seed_ready(&alpha, "ready work", "worker");
        (home, alpha, task)
    }

    #[tokio::test]
    async fn dispatch_http_preview_has_no_writes() {
        let (home, alpha, task) = fixture();
        let default_db = home.path().join("kanban.db");
        assert!(!default_db.exists());
        let dashboard = Dashboard::serve(home.path()).await;

        // Preview of the board: the would-spawn row, nothing written.
        let cursor_before = cursor_and_runs(&alpha, &task);
        let bytes_before = db_bytes(&alpha);
        let (status, body) = dashboard.post("?dry_run=true&board=alpha").await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["dry_run"], json!(true), "{body}");
        assert_eq!(body["would_spawn"], json!([[task, "worker"]]), "{body}");
        assert_eq!(body["spawned"], json!([]), "{body}");
        assert_eq!(body["skipped_locked"], json!(false), "{body}");
        assert_eq!(db_bytes(&alpha), bytes_before, "preview wrote the board");
        assert_eq!(cursor_and_runs(&alpha, &task), cursor_before);
        assert_eq!(cursor_before.1, 0, "no run before or after the preview");

        // max=0: nothing would spawn; still nothing written.
        let (status, body) = dashboard.post("?dry_run=true&board=alpha&max=0").await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["would_spawn"], json!([]), "{body}");
        assert_eq!(db_bytes(&alpha), bytes_before);

        // The default board has no database: an empty preview, and the
        // preview never initializes one.
        let (status, body) = dashboard.post("?dry_run=true").await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["dry_run"], json!(true), "{body}");
        assert_eq!(body["would_spawn"], json!([]), "{body}");
        assert_eq!(body["spawned"], json!([]), "{body}");
        assert!(
            !default_db.exists(),
            "preview initialized the default board"
        );

        // No token: refused by the dashboard guard, nothing written.
        let (status, _) = dashboard
            .post_with("?dry_run=true&board=alpha", false)
            .await;
        assert_eq!(status, 401);
        let (status, _) = dashboard.post_with("?board=alpha", false).await;
        assert_eq!(status, 401);

        // Invalid max: negative or non-numeric is a 422.
        for query in [
            "?dry_run=true&max=-1",
            "?dry_run=true&max=abc",
            "?dry_run=true&max=",
            "?max=-3",
        ] {
            let (status, body) = dashboard.post(query).await;
            assert_eq!(status, 422, "{query}: {body}");
            assert_eq!(
                body,
                json!({ "detail": "invalid request parameters" }),
                "{query}"
            );
        }
        let (status, _) = dashboard.post("?dry_run=maybe").await;
        assert_eq!(status, 422);

        assert_eq!(db_bytes(&alpha), bytes_before);
        assert_eq!(cursor_and_runs(&alpha, &task), cursor_before);
        assert!(!default_db.exists());
    }

    #[tokio::test]
    async fn dispatch_http_board_errors_follow_board_selection() {
        let (home, _alpha, _task) = fixture();
        let dashboard = Dashboard::serve(home.path()).await;
        for dry in ["true", "false"] {
            let (status, body) = dashboard.post(&format!("?dry_run={dry}&board=ghost")).await;
            assert_eq!(status, 404, "{body}");
            assert_eq!(body, json!({ "detail": "board 'ghost' does not exist" }));
            let (status, body) = dashboard
                .post(&format!("?dry_run={dry}&board=..%2Fetc"))
                .await;
            assert_eq!(status, 400, "{body}");
        }
    }

    #[tokio::test]
    async fn dispatch_http_real_tick_goes_through_the_running_driver() {
        let (home, alpha, task) = fixture();
        let dashboard = Dashboard::serve(home.path()).await;
        let bytes_before = db_bytes(&alpha);

        // No driver registered (dashboard-only hosting): refused, and
        // the route never ticks on its own.
        let (status, body) = dashboard.post("?board=alpha").await;
        assert_eq!(status, 503, "{body}");
        assert_eq!(body, json!({ "detail": "kanban dispatcher unavailable" }));
        assert_eq!(
            db_bytes(&alpha),
            bytes_before,
            "real request without a driver wrote"
        );

        // A full queue is busy.
        let (sender, mut requests) = dispatch_nudge_channel();
        let (parked_reply, _parked_response) = tokio::sync::oneshot::channel();
        let parked_board =
            crate::kanban_boards::board_for_slug(home.path(), "alpha").expect("alpha board");
        sender
            .try_send(DispatchNudge {
                board: parked_board,
                max: 1,
                reply: parked_reply,
            })
            .expect("fill the one slot");
        dashboard.state.install_kanban_nudge_sender(sender.clone());
        let (status, body) = dashboard.post("?board=alpha").await;
        assert_eq!(status, 409, "{body}");
        assert_eq!(body, json!({ "detail": "kanban dispatcher busy" }));
        drop(requests.recv().await.expect("drain parked nudge"));

        // The driver's actual answer is returned; the nudge names the
        // selected board and the requested max (default 8).
        let answering = tokio::spawn(async move {
            let mut seen = Vec::new();
            for _ in 0..2 {
                let nudge = requests.recv().await.expect("nudge");
                seen.push((nudge.board.slug.clone(), nudge.max));
                let report = DispatchReport {
                    spawned: vec![(nudge.board.slug.clone(), "worker".to_owned(), None)],
                    ..DispatchReport::default()
                };
                nudge.reply.send(Ok(report)).expect("caller waiting");
            }
            seen
        });
        let (status, body) = dashboard.post("?dry_run=false&board=alpha&max=3").await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body["spawned"],
            json!([["alpha", "worker", null]]),
            "{body}"
        );
        let (status, body) = dashboard.post("?board=alpha").await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            answering.await.expect("driver task"),
            vec![("alpha".to_owned(), 3), ("alpha".to_owned(), 8)]
        );

        // The driver gone (receiver dropped): unavailable again.
        let (status, body) = dashboard.post("?board=alpha").await;
        assert_eq!(status, 503, "{body}");

        // The route itself never touched the board on any real request.
        assert_eq!(db_bytes(&alpha), bytes_before);
        assert_eq!(cursor_and_runs(&alpha, &task).1, 0);
    }

    #[tokio::test]
    async fn dispatch_http_config_dry_run_previews_without_a_driver() {
        let (home, alpha, task) = fixture();
        std::fs::write(
            home.path().join("config.yaml"),
            "kanban:\n  dry_run: true\n",
        )
        .expect("config");
        let dashboard = Dashboard::serve(home.path()).await;
        let bytes_before = db_bytes(&alpha);
        let (status, body) = dashboard.post("?dry_run=false&board=alpha").await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["dry_run"], json!(true), "{body}");
        assert_eq!(body["would_spawn"], json!([[task, "worker"]]), "{body}");
        assert_eq!(db_bytes(&alpha), bytes_before);
    }
}
