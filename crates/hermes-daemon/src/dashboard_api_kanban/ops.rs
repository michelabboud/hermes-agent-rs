//! Kanban board operations reads (K13): `GET /stats`, `GET /assignees`
//! and `GET /tasks/{task_id}/log` — the upstream Python plugin's
//! `board_stats`, `known_assignees` and `get_task_log` (over
//! `worker_log_path` / `read_worker_log`).
//!
//! All three take the optional `?board=` selector and do their work in
//! one [`board_call`], so the database read and the log read see the
//! same selected board.
//!
//! Stats fold every non-archived task. A task without an assignee is
//! counted by status but not by assignee. The assignee list is the
//! sorted union of the installed profiles and the live assignees, each
//! with its per-status counts (`{}` for an installed profile with no
//! live task).
//!
//! The worker log is `<board dir>/logs/<task id>.log` and nothing else.
//! It is opened through descriptors pinned from the board directory
//! down, never following a symlink at the board directory, the `logs`
//! directory or the log itself, and only a regular file is read. The
//! size comes from the opened handle and the read is bounded: the last
//! `tail` bytes, or the last 2 MiB when no tail is given. A window that
//! starts inside a line drops that partial line when the window holds a
//! line feed. Bytes are decoded as lossy UTF-8, a BOM is stripped when
//! the read starts at the beginning of the file, and the text passes
//! the in-tree output redactor before it leaves the daemon.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use axum::Json;
use axum::Router;
use axum::extract::rejection::{PathRejection, QueryRejection};
use axum::extract::{Path as AxPath, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use hermes_kanban::{KanbanDb, KanbanError, Task, TaskStatus, now_unix};
use serde::Deserialize;
use serde_json::{Value, json};

use super::read::{known_assignee_names, require_task};
use super::{KResult, bad_body, board_call, detail, path_params, query_params, storage_error};
use crate::cron_ticker::enumerate_profiles;
use crate::dashboard_api::DashboardState;

/// Full path of the board statistics read.
const STATS_PATH: &str = "/api/plugins/kanban/stats";
/// Full path of the assignee list read.
const ASSIGNEES_PATH: &str = "/api/plugins/kanban/assignees";
/// Full path of the worker log read.
const TASK_LOG_PATH: &str = "/api/plugins/kanban/tasks/{task_id}/log";

/// Directory under the board directory that holds worker logs.
const LOGS_DIR: &str = "logs";
/// Worker log file suffix (`<task id>.log`).
const LOG_SUFFIX: &str = ".log";
/// Smallest accepted `tail` (bytes).
const TAIL_MIN: u64 = 1;
/// Largest accepted `tail` (bytes), upstream's `le=2_000_000`.
const TAIL_MAX: u64 = 2_000_000;
/// Read window when no `tail` is given: bounds old, never-rotated logs.
const DEFAULT_WINDOW_BYTES: u64 = 2 * 1024 * 1024;
/// Longest task id accepted as a log file name segment. Kernel ids are
/// `t_` plus 8 hex digits; the bound leaves room without allowing a
/// name the filesystem would refuse.
const TASK_ID_SEGMENT_MAX: usize = 128;
/// UTF-8 byte order mark, stripped from a read that starts at byte 0.
const BOM: char = '\u{feff}';

/// Detail when the log path is not a confined regular file (a symlink
/// at the board directory, the `logs` directory or the log, or a
/// non-regular entry), or the task id is not a safe file name.
const LOG_UNAVAILABLE_DETAIL: &str = "task log unavailable";

/// `?board=` on the stats and assignee reads. Unknown parameters are
/// ignored.
#[derive(Debug, Default, Deserialize)]
struct BoardQuery {
    board: Option<String>,
}

/// `?board=&tail=` on the log read. `tail` stays text so every invalid
/// form (empty, negative, fractional, out of range) gets the same 422.
#[derive(Debug, Default, Deserialize)]
struct LogQuery {
    board: Option<String>,
    tail: Option<String>,
}

/// Per-status counts, keyed by the stored status string.
type StatusCounts = BTreeMap<&'static str, i64>;

/// The fold behind `/stats` and `/assignees`.
#[derive(Debug, Default)]
struct BoardCounts {
    by_status: StatusCounts,
    by_assignee: BTreeMap<String, StatusCounts>,
    /// Earliest `created_at` among `ready` tasks.
    oldest_ready_created_at: Option<i64>,
}

/// Fold non-archived tasks into per-status and per-assignee counts.
/// A task with no assignee counts by status only.
fn fold_counts(tasks: &[Task]) -> BoardCounts {
    let mut counts = BoardCounts::default();
    for task in tasks.iter().filter(|t| t.status != TaskStatus::Archived) {
        let status = task.status.as_str();
        *counts.by_status.entry(status).or_default() += 1;
        if let Some(assignee) = task.assignee.as_deref() {
            *counts
                .by_assignee
                .entry(assignee.to_owned())
                .or_default()
                .entry(status)
                .or_default() += 1;
        }
        if task.status == TaskStatus::Ready {
            counts.oldest_ready_created_at = Some(
                counts
                    .oldest_ready_created_at
                    .map_or(task.created_at, |oldest| oldest.min(task.created_at)),
            );
        }
    }
    counts
}

fn board_counts(db: &KanbanDb) -> KResult<BoardCounts> {
    let tasks = db.list_tasks(None, None).map_err(storage_error)?;
    Ok(fold_counts(&tasks))
}

/// `{"by_status", "by_assignee", "oldest_ready_age_seconds", "now"}`.
fn stats_json(counts: &BoardCounts, now: i64) -> Value {
    json!({
        "by_status": counts.by_status,
        "by_assignee": counts.by_assignee,
        "oldest_ready_age_seconds": counts.oldest_ready_created_at.map(|created| now - created),
        "now": now,
    })
}

/// `{"assignees": [{"name", "on_disk", "counts"}]}` for the board
/// selected under `home`: the sorted union of installed profiles and
/// live assignees.
fn assignees_json(db: &KanbanDb, home: &Path) -> KResult<Value> {
    let on_disk: BTreeSet<String> = enumerate_profiles(home, None)
        .into_iter()
        .map(|profile| profile.name)
        .collect();
    let mut names: BTreeSet<String> = known_assignee_names(db, home)?.into_iter().collect();
    names.extend(on_disk.iter().cloned());
    let counts = board_counts(db)?;
    let empty = StatusCounts::new();
    let assignees: Vec<Value> = names
        .into_iter()
        .map(|name| {
            let status_counts = counts.by_assignee.get(&name).unwrap_or(&empty);
            json!({
                "on_disk": on_disk.contains(&name),
                "counts": status_counts,
                "name": name,
            })
        })
        .collect();
    Ok(json!({ "assignees": assignees }))
}

/// Parse `?tail=`: absent is `None`; anything that is not an integer in
/// `TAIL_MIN..=TAIL_MAX` is a 422.
fn parse_tail(raw: Option<&str>) -> KResult<Option<u64>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    match raw.parse::<u64>() {
        Ok(tail) if (TAIL_MIN..=TAIL_MAX).contains(&tail) => Ok(Some(tail)),
        _ => Err(bad_body()),
    }
}

/// Whether `task_id` is safe as one file name segment: plain ASCII
/// letters, digits, `_` and `-`, bounded, never `.`-led.
fn is_safe_segment(task_id: &str) -> bool {
    !task_id.is_empty()
        && task_id.len() <= TASK_ID_SEGMENT_MAX
        && task_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Why the worker log could not be opened.
#[derive(Debug)]
enum LogOpenError {
    /// Nothing at the board directory, `logs` or the log.
    Missing,
    /// A symlink or non-directory where a directory belongs, or a
    /// symlink or non-regular entry where the log belongs.
    Unavailable,
    /// Any other filesystem failure.
    Io(std::io::Error),
}

#[cfg(unix)]
fn log_open_error(error: std::io::Error) -> LogOpenError {
    match error.raw_os_error() {
        Some(libc::ENOENT) => LogOpenError::Missing,
        Some(libc::ELOOP | libc::ENOTDIR) => LogOpenError::Unavailable,
        _ => LogOpenError::Io(error),
    }
}

/// `openat(dir, name, flags)` as an owned [`File`].
#[cfg(unix)]
fn open_at(dir: &File, name: &str, flags: libc::c_int) -> Result<File, LogOpenError> {
    use std::os::unix::io::{AsRawFd as _, FromRawFd as _};
    let name = std::ffi::CString::new(name).map_err(|_| LogOpenError::Unavailable)?;
    // SAFETY: `dir` is an open descriptor for the duration of the call
    // and `name` is a NUL-terminated string that outlives it.
    let fd = unsafe { libc::openat(dir.as_raw_fd(), name.as_ptr(), flags | libc::O_CLOEXEC) };
    if fd < 0 {
        return Err(log_open_error(std::io::Error::last_os_error()));
    }
    // SAFETY: `fd` was just returned by `openat` and is owned by nobody
    // else; the `File` takes sole ownership and closes it.
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// Open `<board_dir>/logs/<leaf>` through pinned descriptors: the board
/// directory and `logs` with `O_DIRECTORY | O_NOFOLLOW`, the log with
/// `O_NOFOLLOW`, so a symlink at any of the three is refused and a
/// directory swapped after the open cannot redirect the next step.
/// `O_NONBLOCK | O_NOCTTY` keep a FIFO or terminal from blocking or
/// attaching before the caller's regular-file check on the handle.
#[cfg(unix)]
fn open_log(board_dir: &Path, leaf: &str) -> Result<File, LogOpenError> {
    use std::os::unix::fs::OpenOptionsExt as _;
    const DIR_FLAGS: libc::c_int = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW;
    let board = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(board_dir)
        .map_err(log_open_error)?;
    let logs = open_at(&board, LOGS_DIR, DIR_FLAGS)?;
    open_at(
        &logs,
        leaf,
        libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_NOCTTY,
    )
}

/// Non-Unix: `symlink_metadata` on each step (a symlink or reparse
/// point is refused), then an open of the checked log.
#[cfg(not(unix))]
fn open_log(board_dir: &Path, leaf: &str) -> Result<File, LogOpenError> {
    let check = |path: &Path, want_dir: bool| match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(LogOpenError::Missing),
        Err(e) => Err(LogOpenError::Io(e)),
        Ok(meta) if meta.file_type().is_symlink() => Err(LogOpenError::Unavailable),
        Ok(meta) if want_dir && !meta.is_dir() => Err(LogOpenError::Unavailable),
        Ok(meta) if !want_dir && !meta.is_file() => Err(LogOpenError::Unavailable),
        Ok(_) => Ok(()),
    };
    let logs = board_dir.join(LOGS_DIR);
    let path = logs.join(leaf);
    check(board_dir, true)?;
    check(&logs, true)?;
    check(&path, false)?;
    File::open(&path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => LogOpenError::Missing,
        _ => LogOpenError::Io(e),
    })
}

/// What a bounded log read produced.
#[derive(Debug, PartialEq, Eq)]
struct LogRead {
    size_bytes: u64,
    content: String,
    truncated: bool,
}

/// Read the last `window` bytes of the opened regular file. The size is
/// the handle's; at most `window` (+1 boundary byte) bytes are read even
/// if the file grows meanwhile. A window that starts mid-file drops the
/// partial first line when it holds a line feed (a window starting
/// right after a line feed is not partial and keeps its first line).
fn read_window(mut file: File, window: u64) -> Result<LogRead, LogOpenError> {
    let meta = file.metadata().map_err(LogOpenError::Io)?;
    if !meta.is_file() {
        return Err(LogOpenError::Unavailable);
    }
    let size_bytes = meta.len();
    let start = size_bytes.saturating_sub(window);
    // Read one byte before the window to know whether it starts a line.
    let read_from = start.saturating_sub(1);
    file.seek(SeekFrom::Start(read_from))
        .map_err(LogOpenError::Io)?;
    let limit = size_bytes - read_from;
    let mut bytes = Vec::with_capacity(usize::try_from(limit).unwrap_or(0));
    file.take(limit)
        .read_to_end(&mut bytes)
        .map_err(LogOpenError::Io)?;
    let mut body: &[u8] = &bytes;
    if start > 0 {
        let boundary = body.first().copied();
        body = body.get(1..).unwrap_or_default();
        if boundary != Some(b'\n')
            && let Some(lf) = body.iter().position(|&b| b == b'\n')
        {
            body = &body[lf + 1..];
        }
    }
    let mut text = String::from_utf8_lossy(body).into_owned();
    if start == 0 && text.starts_with(BOM) {
        text.drain(..BOM.len_utf8());
    }
    Ok(LogRead {
        size_bytes,
        content: redact_log(&text),
        truncated: start > 0,
    })
}

/// The in-tree output redactor, keeping a trailing line feed (the
/// redactor rejoins lines with `\n` and drops the final one).
fn redact_log(text: &str) -> String {
    let mut redacted = hermes_cron::redact_script_output(text);
    if text.ends_with('\n') {
        redacted.push('\n');
    }
    redacted
}

/// The log read for `task_id` on the selected board.
fn task_log_json(board_dir: &Path, task_id: &str, tail: Option<u64>) -> KResult<Value> {
    let unavailable = || detail(StatusCode::NOT_FOUND, LOG_UNAVAILABLE_DETAIL);
    if !is_safe_segment(task_id) {
        return Err(unavailable());
    }
    let leaf = format!("{task_id}{LOG_SUFFIX}");
    let path = board_dir.join(LOGS_DIR).join(&leaf);
    let read = open_log(board_dir, &leaf)
        .and_then(|file| read_window(file, tail.unwrap_or(DEFAULT_WINDOW_BYTES)));
    let read = match read {
        Ok(read) => Some(read),
        Err(LogOpenError::Missing) => None,
        Err(LogOpenError::Unavailable) => {
            eprintln!(
                "hermes-agent dashboard: kanban task {task_id} log refused: not a confined \
                 regular file"
            );
            return Err(unavailable());
        }
        Err(LogOpenError::Io(error)) => return Err(storage_error(KanbanError::Io(error))),
    };
    let (exists, read) = match read {
        Some(read) => (true, read),
        None => (
            false,
            LogRead {
                size_bytes: 0,
                content: String::new(),
                truncated: false,
            },
        ),
    };
    Ok(json!({
        "task_id": task_id,
        "path": path.display().to_string(),
        "exists": exists,
        "size_bytes": read.size_bytes,
        "content": read.content,
        "truncated": read.truncated,
    }))
}

/// A handler result as a response.
fn respond(result: KResult<Value>) -> Response {
    match result {
        Ok(body) => Json(body).into_response(),
        Err(response) => response,
    }
}

/// `GET /api/plugins/kanban/stats`.
async fn get_stats(
    State(state): State<DashboardState>,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> Response {
    let query = match query_params(query) {
        Ok(query) => query,
        Err(response) => return response,
    };
    respond(
        board_call(state, query.board, |_board, db| {
            Ok(stats_json(&board_counts(&db)?, now_unix()))
        })
        .await,
    )
}

/// `GET /api/plugins/kanban/assignees`.
async fn get_assignees(
    State(state): State<DashboardState>,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> Response {
    let query = match query_params(query) {
        Ok(query) => query,
        Err(response) => return response,
    };
    respond(
        board_call(state, query.board, |board, db| {
            assignees_json(&db, &board.home)
        })
        .await,
    )
}

/// `GET /api/plugins/kanban/tasks/{task_id}/log`.
async fn get_task_log(
    State(state): State<DashboardState>,
    task_id: Result<AxPath<String>, PathRejection>,
    query: Result<Query<LogQuery>, QueryRejection>,
) -> Response {
    respond(task_log_response(state, task_id, query).await)
}

async fn task_log_response(
    state: DashboardState,
    task_id: Result<AxPath<String>, PathRejection>,
    query: Result<Query<LogQuery>, QueryRejection>,
) -> KResult<Value> {
    let task_id = path_params(task_id)?;
    let query = query_params(query)?;
    let tail = parse_tail(query.tail.as_deref())?;
    board_call(state, query.board, move |board, db| {
        require_task(&db, &task_id)?;
        task_log_json(&board.dir, &task_id, tail)
    })
    .await
}

/// The operations read routes, by exact full path.
pub fn routes() -> Router<DashboardState> {
    Router::new()
        .route(STATS_PATH, get(get_stats))
        .route(ASSIGNEES_PATH, get(get_assignees))
        .route(TASK_LOG_PATH, get(get_task_log))
}

#[cfg(test)]
mod tests {
    use crate::state::RuntimeState;
    use hermes_kanban::{CreateTask, KanbanDb, now_unix};
    use serde_json::{Value, json};
    use std::path::{Path, PathBuf};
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

    async fn get(url: String) -> (u16, Value) {
        let response = reqwest::get(url).await.expect("transport");
        let status = response.status().as_u16();
        let body = response.json::<Value>().await.unwrap_or(Value::Null);
        (status, body)
    }

    fn create(db: &KanbanDb, title: &str, assignee: Option<&str>, created_at: i64) -> String {
        db.create_task(
            &CreateTask {
                title: title.to_owned(),
                assignee: assignee.map(str::to_owned),
                ..CreateTask::default()
            },
            created_at,
        )
        .expect("create task")
        .id
    }

    /// Publish a named board under `home` (dir, `board.json`, DB).
    fn publish(home: &Path, slug: &str) -> PathBuf {
        let dir = home.join("kanban").join("boards").join(slug);
        std::fs::create_dir_all(&dir).expect("board dir");
        std::fs::write(dir.join("board.json"), "{\"archived\":false}").expect("board.json");
        drop(KanbanDb::open(&dir.join("kanban.db")).expect("init board db"));
        dir
    }

    fn write_log(board_dir: &Path, task_id: &str, bytes: &[u8]) -> PathBuf {
        let logs = board_dir.join("logs");
        std::fs::create_dir_all(&logs).expect("logs dir");
        let path = logs.join(format!("{task_id}.log"));
        std::fs::write(&path, bytes).expect("write log");
        path
    }

    #[tokio::test]
    async fn stats_and_log_tail_wire() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        // An installed profile no task is assigned to.
        std::fs::create_dir_all(home.join("profiles").join("idle")).expect("profile dir");
        let db = KanbanDb::open(&home.join("kanban.db")).expect("open default board");
        let base = serve(home).await;

        let t0 = now_unix();
        let oldest = create(&db, "oldest ready", Some("builder"), t0 - 100);
        let unassigned = create(&db, "unassigned ready", None, t0 - 50);
        let gone = create(&db, "archived", Some("ghost"), t0 - 500);
        assert!(db.archive_task(&gone, t0).expect("archive"));

        // Stats fold unarchived tasks only; null assignees count by
        // status but not by assignee.
        let (status, stats) = get(format!("{base}/stats")).await;
        assert_eq!(status, 200, "{stats}");
        let now = stats["now"].as_i64().expect("now");
        assert!(now >= t0, "{stats}");
        assert_eq!(
            stats,
            json!({
                "by_status": {"ready": 2},
                "by_assignee": {"builder": {"ready": 1}},
                "oldest_ready_age_seconds": now - (t0 - 100),
                "now": now,
            })
        );

        // Assignees: sorted union of installed profiles and live
        // assignees; the archived-only assignee is absent.
        assert_eq!(
            get(format!("{base}/assignees")).await,
            (
                200,
                json!({"assignees": [
                    {"name": "builder", "on_disk": false, "counts": {"ready": 1}},
                    {"name": "default", "on_disk": true, "counts": {}},
                    {"name": "idle", "on_disk": true, "counts": {}},
                ]})
            )
        );

        // A board with no tasks: no ready age, empty folds.
        let empty_dir = publish(home, "empty");
        let (status, stats) = get(format!("{base}/stats?board=empty")).await;
        assert_eq!(status, 200, "{stats}");
        assert_eq!(stats["by_status"], json!({}));
        assert_eq!(stats["by_assignee"], json!({}));
        assert_eq!(stats["oldest_ready_age_seconds"], Value::Null);
        assert_eq!(
            get(format!("{base}/stats?board=ghost")).await,
            (404, json!({"detail": "board 'ghost' does not exist"}))
        );

        // Missing log: 200 with the null-equivalent shape.
        let board_dir = home.join("kanban");
        let log_path = board_dir.join("logs").join(format!("{unassigned}.log"));
        assert_eq!(
            get(format!("{base}/tasks/{unassigned}/log")).await,
            (
                200,
                json!({
                    "task_id": unassigned,
                    "path": log_path.display().to_string(),
                    "exists": false,
                    "size_bytes": 0,
                    "content": "",
                    "truncated": false,
                })
            )
        );

        // A fixed three-line log.
        let three = b"alpha\nbravo\ncharlie\n";
        let log_path = write_log(&board_dir, &oldest, three);
        let (status, full) = get(format!("{base}/tasks/{oldest}/log")).await;
        assert_eq!(status, 200, "{full}");
        assert_eq!(
            full,
            json!({
                "task_id": oldest,
                "path": log_path.display().to_string(),
                "exists": true,
                "size_bytes": 20,
                "content": "alpha\nbravo\ncharlie\n",
                "truncated": false,
            })
        );
        // A tail at least the file size is the whole file.
        let (_, body) = get(format!("{base}/tasks/{oldest}/log?tail=20")).await;
        assert_eq!(
            (body["content"].clone(), body["truncated"].clone()),
            (json!("alpha\nbravo\ncharlie\n"), json!(false))
        );
        // Seeking into the first line drops its partial remainder.
        let (_, body) = get(format!("{base}/tasks/{oldest}/log?tail=18")).await;
        assert_eq!(
            (
                body["content"].clone(),
                body["truncated"].clone(),
                body["size_bytes"].clone()
            ),
            (json!("bravo\ncharlie\n"), json!(true), json!(20))
        );
        // A window that starts exactly on a line keeps that line.
        let (_, body) = get(format!("{base}/tasks/{oldest}/log?tail=14")).await;
        assert_eq!(body["content"], "bravo\ncharlie\n");
        let (_, body) = get(format!("{base}/tasks/{oldest}/log?tail=13")).await;
        assert_eq!(body["content"], "charlie\n");

        // A single line without LF: the window is kept as it is.
        let single = create(&db, "single", None, t0);
        write_log(&board_dir, &single, b"onlyline");
        let (status, body) = get(format!("{base}/tasks/{single}/log?tail=4")).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            (
                body["content"].clone(),
                body["truncated"].clone(),
                body["size_bytes"].clone(),
                body["exists"].clone()
            ),
            (json!("line"), json!(true), json!(8), json!(true))
        );

        // Full read: BOM stripped, secrets redacted.
        let secret = create(&db, "secret", None, t0);
        write_log(
            &board_dir,
            &secret,
            "\u{feff}API_TOKEN=abc123\nAuthorization: Bearer sk-live-value\nok\n".as_bytes(),
        );
        let (_, body) = get(format!("{base}/tasks/{secret}/log")).await;
        let content = body["content"].as_str().expect("content");
        assert!(content.starts_with("API_TOKEN=[REDACTED]\n"), "{content}");
        assert!(!content.contains("abc123"), "{content}");
        assert!(!content.contains("sk-live-value"), "{content}");
        assert!(content.ends_with("\nok\n"), "{content}");

        // No tail on a log over 2 MiB: bounded and reported truncated.
        let big = create(&db, "big", None, t0);
        let mut bytes = b"head-partial".to_vec();
        let line = b"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcde\n";
        while bytes.len() <= 2 * 1024 * 1024 + 64 {
            bytes.extend_from_slice(line);
        }
        write_log(&board_dir, &big, &bytes);
        let (status, body) = get(format!("{base}/tasks/{big}/log")).await;
        assert_eq!(status, 200);
        assert_eq!(body["truncated"], true);
        assert_eq!(body["size_bytes"], json!(bytes.len()));
        let content = body["content"].as_str().expect("content");
        assert!(content.len() <= 2 * 1024 * 1024, "{}", content.len());
        assert!(content.starts_with("0123456789abcdef"), "partial line kept");
        assert!(!content.contains("head-partial"));

        // Invalid or out-of-bounds tail values are 422.
        for tail in ["0", "-1", "abc", "2000001", "", "1.5"] {
            let (status, body) = get(format!("{base}/tasks/{oldest}/log?tail={tail}")).await;
            assert_eq!(status, 422, "tail={tail}: {body}");
            assert_eq!(body, json!({"detail": "invalid request parameters"}));
        }
        let (status, _) = get(format!("{base}/tasks/{oldest}/log?tail=2000000")).await;
        assert_eq!(status, 200);

        // Unknown task: 404 before any file access.
        assert_eq!(
            get(format!("{base}/tasks/t_ghost/log")).await,
            (404, json!({"detail": "task t_ghost not found"}))
        );

        // Symlinked log file and symlinked logs directory are refused.
        #[cfg(unix)]
        {
            let outside = dir.path().join("outside");
            std::fs::create_dir_all(&outside).expect("outside dir");
            std::fs::write(outside.join("secret.txt"), "PRIVATE\n").expect("outside file");
            let linked = create(&db, "linked", None, t0);
            std::os::unix::fs::symlink(
                outside.join("secret.txt"),
                board_dir.join("logs").join(format!("{linked}.log")),
            )
            .expect("symlink log");
            assert_eq!(
                get(format!("{base}/tasks/{linked}/log")).await,
                (404, json!({"detail": "task log unavailable"}))
            );

            let empty_db = KanbanDb::open(&empty_dir.join("kanban.db")).expect("open empty");
            let other = create(&empty_db, "other board", None, t0);
            std::fs::write(outside.join(format!("{other}.log")), "PRIVATE\n").expect("decoy");
            std::os::unix::fs::symlink(&outside, empty_dir.join("logs")).expect("symlink dir");
            assert_eq!(
                get(format!("{base}/tasks/{other}/log?board=empty")).await,
                (404, json!({"detail": "task log unavailable"}))
            );
            // A directory where the log should be is not a regular file.
            let odd = create(&db, "odd", None, t0);
            std::fs::create_dir(board_dir.join("logs").join(format!("{odd}.log")))
                .expect("dir log");
            assert_eq!(
                get(format!("{base}/tasks/{odd}/log")).await,
                (404, json!({"detail": "task log unavailable"}))
            );
        }
    }
}
