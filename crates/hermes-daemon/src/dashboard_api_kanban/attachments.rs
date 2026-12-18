//! Kanban task attachments (K12): list, multipart upload, download and
//! delete — the upstream Python plugin's `list_task_attachments`,
//! `upload_task_attachment`, `download_attachment` and
//! `remove_attachment`.
//!
//! Every route takes the optional `?board=` selector. The blob store is
//! exactly `BoardRef.dir/attachments` (the same root the agent's
//! `kanban_attach` tool writes for the profile board), and no client
//! storage path is ever accepted: downloads and deletes go by row id.
//!
//! - Upload resolves the board (and requires the task) once, *before*
//!   the body is read; then it parses the whole multipart form with a
//!   running byte count, and only after parsing succeeds does it run
//!   the shared [`store_kanban_artifact`] on a [`pinned_board_call`]
//!   (off the runtime thread, refusing a board replaced meanwhile).
//!   A refused form (422), an oversized file (413) or a name with no
//!   safe basename (400) therefore never leaves a row or a blob; the
//!   store itself publishes without replacing anything and removes its
//!   own blob if the row insert fails.
//! - Download reads the recorded `stored_path` only when it lies below
//!   this board's attachment root, through descriptor-pinned ancestors
//!   that never follow a symlink, from the opened handle, capped at
//!   [`KANBAN_ATTACHMENT_MAX_BYTES`] even for rows written before the
//!   cap existed. The response is always a download (`attachment`
//!   disposition, `nosniff`).
//! - Delete commits the row removal first; the blob is unlinked only
//!   when no other row still refers to it, and only as a regular file
//!   through its pinned parent. A blob already gone is success; a
//!   cleanup failure is logged (id and error kind only) and the row
//!   stays deleted.
//!
//! Upstream's own cap check message is kept verbatim (`attachment
//! exceeds 25 MB limit`); an over-cap blob on download answers 413 with
//! the same text, a Rust-side addition (upstream serves any size).

use std::path::{Path, PathBuf};

use axum::Json;
use axum::Router;
use axum::body::Body;
use axum::extract::multipart::{Field, MultipartError, MultipartRejection};
use axum::extract::rejection::{PathRejection, QueryRejection};
use axum::extract::{DefaultBodyLimit, Multipart, Path as AxPath, Query, State};
use axum::handler::Handler as _;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use hermes_kanban::{KanbanDb, KanbanError, TaskAttachment, now_unix};
use hermes_tools::{KANBAN_ATTACHMENT_MAX_BYTES, store_kanban_artifact};
use serde::Deserialize;
use serde_json::{Value, json};

use super::read::require_task;
use super::wire::attachment_json;
use super::{
    KResult, bad_body, board_call, detail, path_params, pinned_board_call, query_params,
    storage_error,
};
use crate::dashboard_api::DashboardState;
use crate::dashboard_api_files::{
    ConfinedFileError, content_disposition, read_confined_file, remove_confined_file,
};
use crate::kanban_boards::BoardRef;

/// Full path of the per-task list and upload.
const TASK_ATTACHMENTS_PATH: &str = "/api/plugins/kanban/tasks/{task_id}/attachments";
/// Full path of the single-attachment download and delete.
const ATTACHMENT_PATH: &str = "/api/plugins/kanban/attachments/{attachment_id}";

/// The board directory's blob store child (upstream
/// `board_dir / "attachments"`).
const ATTACHMENTS_DIR: &str = "attachments";

/// Whole-request limit on the upload route: the 25 MiB file cap plus
/// 128 KiB for the multipart envelope (boundaries, part headers and the
/// author field). Axum's 2 MB default would refuse legitimate files.
const UPLOAD_ROUTE_LIMIT_BYTES: usize = 26_345_472;

/// Byte cap on the optional `uploaded_by` form field.
const AUTHOR_MAX_BYTES: usize = 1024;
/// Author recorded when the form carries none (upstream
/// `Form("dashboard")`).
const DEFAULT_AUTHOR: &str = "dashboard";

/// Multipart field names (upstream form parameters).
const FILE_FIELD: &str = "file";
const AUTHOR_FIELD: &str = "uploaded_by";

/// Upstream's size refusal, verbatim (`store_attachment_bytes`).
const OVERSIZE_DETAIL: &str = "attachment exceeds 25 MB limit";
/// The shared store's refusal for a name with no safe basename.
const INVALID_NAME_DETAIL: &str = "invalid attachment filename";
const NOT_FOUND_DETAIL: &str = "attachment not found";
const UNAVAILABLE_DETAIL: &str = "attachment file unavailable";
const MISSING_DETAIL: &str = "attachment file missing on disk";

/// Content type served when the row recorded none (or an unusable one).
const FALLBACK_CONTENT_TYPE: &str = "application/octet-stream";

/// `?board=` on every route. Unknown parameters are ignored.
#[derive(Debug, Default, Deserialize)]
struct BoardQuery {
    board: Option<String>,
}

/// A fully parsed upload form.
struct UploadForm {
    filename: String,
    content_type: Option<String>,
    data: Vec<u8>,
    uploaded_by: String,
}

fn respond(result: KResult<Value>) -> Response {
    match result {
        Ok(body) => Json(body).into_response(),
        Err(response) => response,
    }
}

/// This board's attachment root as an absolute path without symlinks.
/// The board directory is canonicalized when it exists; when it does
/// not (no attachment was ever stored), the lexical path is used and
/// the pinned walk reports the blob as missing. Either way the walk
/// itself refuses every symlinked component, so the fallback can only
/// narrow what is served, never widen it.
fn attachment_root(board: &BoardRef) -> PathBuf {
    let dir = match std::fs::canonicalize(&board.dir) {
        Ok(dir) => dir,
        Err(e) => {
            if e.kind() != std::io::ErrorKind::NotFound {
                eprintln!(
                    "hermes-agent dashboard: kanban board '{}' directory could not be \
                     resolved ({}); using its configured path",
                    board.slug,
                    e.kind()
                );
            }
            board.dir.clone()
        }
    };
    dir.join(ATTACHMENTS_DIR)
}

fn require_attachment(db: &KanbanDb, id: i64) -> KResult<TaskAttachment> {
    db.get_attachment(id)
        .map_err(storage_error)?
        .ok_or_else(|| detail(StatusCode::NOT_FOUND, NOT_FOUND_DETAIL))
}

/// `GET /tasks/{task_id}/attachments` → `{"attachments": [...]}`.
async fn list_attachments(
    State(state): State<DashboardState>,
    task_id: Result<AxPath<String>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> Response {
    let (task_id, query) = match (path_params(task_id), query_params(query)) {
        (Ok(task_id), Ok(query)) => (task_id, query),
        (Err(response), _) | (_, Err(response)) => return response,
    };
    respond(
        board_call(state, query.board, move |_, db| {
            require_task(&db, &task_id)?;
            let rows = db.list_attachments(&task_id).map_err(storage_error)?;
            Ok(json!({
                "attachments": rows.iter().map(attachment_json).collect::<Vec<_>>(),
            }))
        })
        .await,
    )
}

/// A multipart read failure: a body over the route limit keeps 413
/// (with the attachment cap's detail), anything else is a malformed
/// form (422).
fn multipart_failure(error: &MultipartError) -> Response {
    if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
        detail(StatusCode::PAYLOAD_TOO_LARGE, OVERSIZE_DETAIL)
    } else {
        bad_body()
    }
}

/// Read one field to its end, keeping at most `cap` bytes. Returns the
/// bytes and whether the field was longer than `cap`; the remainder is
/// drained (bounded by the route limit) so the response is never sent
/// while the client is still writing.
async fn read_capped(field: &mut Field<'_>, cap: usize) -> KResult<(Vec<u8>, bool)> {
    let mut data = Vec::new();
    let mut seen: usize = 0;
    let mut over = false;
    loop {
        match field.chunk().await {
            Ok(Some(chunk)) => {
                seen = seen.saturating_add(chunk.len());
                if seen > cap {
                    over = true;
                    data = Vec::new();
                } else {
                    data.extend_from_slice(&chunk);
                }
            }
            Ok(None) => return Ok((data, over)),
            Err(error) => return Err(multipart_failure(&error)),
        }
    }
}

/// Parse the whole upload form: exactly one `file` part (with a
/// filename) and at most one text `uploaded_by` of at most 1024 UTF-8
/// bytes. Unknown parts are drained and ignored. An oversized file is
/// reported only after the body has been read to its end.
async fn parse_upload(mut multipart: Multipart) -> KResult<UploadForm> {
    let mut file: Option<(String, Option<String>, Vec<u8>)> = None;
    let mut author: Option<String> = None;
    let mut oversize = false;
    loop {
        let mut field = match multipart.next_field().await {
            Ok(Some(field)) => field,
            Ok(None) => break,
            Err(error) => return Err(multipart_failure(&error)),
        };
        match field.name() {
            Some(FILE_FIELD) => {
                if file.is_some() {
                    return Err(bad_body());
                }
                let Some(filename) = field.file_name().map(str::to_owned) else {
                    return Err(bad_body());
                };
                let content_type = field.content_type().map(str::to_owned);
                let (data, over) = read_capped(&mut field, KANBAN_ATTACHMENT_MAX_BYTES).await?;
                oversize |= over;
                file = Some((filename, content_type, data));
            }
            Some(AUTHOR_FIELD) => {
                if author.is_some() || field.file_name().is_some() {
                    return Err(bad_body());
                }
                let (bytes, over) = read_capped(&mut field, AUTHOR_MAX_BYTES).await?;
                if over {
                    return Err(bad_body());
                }
                author = Some(String::from_utf8(bytes).map_err(|_| bad_body())?);
            }
            _ => {
                read_capped(&mut field, 0).await?;
            }
        }
    }
    if oversize {
        return Err(detail(StatusCode::PAYLOAD_TOO_LARGE, OVERSIZE_DETAIL));
    }
    let Some((filename, content_type, data)) = file else {
        return Err(bad_body());
    };
    let uploaded_by = match author {
        Some(author) if !author.trim().is_empty() => author.trim().to_owned(),
        _ => DEFAULT_AUTHOR.to_owned(),
    };
    Ok(UploadForm {
        filename,
        content_type,
        data,
        uploaded_by,
    })
}

/// Map a refusal of the shared store: its two client errors keep their
/// text; anything else (filesystem or row failure, whose text names
/// paths) is logged and scrubbed.
fn store_failure(message: String) -> Response {
    match message.as_str() {
        OVERSIZE_DETAIL => detail(StatusCode::PAYLOAD_TOO_LARGE, OVERSIZE_DETAIL),
        INVALID_NAME_DETAIL => detail(StatusCode::BAD_REQUEST, INVALID_NAME_DETAIL),
        _ => storage_error(KanbanError::InvalidInput(message)),
    }
}

/// `POST /tasks/{task_id}/attachments` (multipart) →
/// `{"attachment": Attachment | null}`.
async fn upload_attachment(
    State(state): State<DashboardState>,
    task_id: Result<AxPath<String>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
    multipart: Result<Multipart, MultipartRejection>,
) -> Response {
    let (task_id, query) = match (path_params(task_id), query_params(query)) {
        (Ok(task_id), Ok(query)) => (task_id, query),
        (Err(response), _) | (_, Err(response)) => return response,
    };
    let Ok(multipart) = multipart else {
        return bad_body();
    };
    // Resolve the board and the task once, before any body byte is read.
    let lookup_id = task_id.clone();
    let captured = board_call(state, query.board, move |board, db| {
        require_task(&db, &lookup_id)?;
        let identity = db.board_identity().map_err(storage_error)?;
        Ok((board, identity))
    })
    .await;
    let (board, identity) = match captured {
        Ok(captured) => captured,
        Err(response) => return response,
    };
    let form = match parse_upload(multipart).await {
        Ok(form) => form,
        Err(response) => return response,
    };
    respond(
        pinned_board_call(board, identity, move |board, db| {
            require_task(&db, &task_id)?;
            let id = store_kanban_artifact(
                &db,
                &board.dir.join(ATTACHMENTS_DIR),
                &task_id,
                &form.filename,
                &form.data,
                form.content_type.as_deref(),
                &form.uploaded_by,
                now_unix(),
            )
            .map_err(store_failure)?;
            let row = db.get_attachment(id).map_err(storage_error)?;
            Ok(json!({ "attachment": row.as_ref().map(attachment_json) }))
        })
        .await,
    )
}

/// The blob of `attachment`, read from the confined handle.
fn read_blob(board: &BoardRef, attachment: &TaskAttachment) -> KResult<Vec<u8>> {
    let cap = KANBAN_ATTACHMENT_MAX_BYTES as u64;
    read_confined_file(
        &attachment_root(board),
        Path::new(&attachment.stored_path),
        cap,
    )
    .map_err(|error| match error {
        ConfinedFileError::Unavailable => detail(StatusCode::NOT_FOUND, UNAVAILABLE_DETAIL),
        ConfinedFileError::Missing => detail(StatusCode::NOT_FOUND, MISSING_DETAIL),
        ConfinedFileError::TooLarge => detail(StatusCode::PAYLOAD_TOO_LARGE, OVERSIZE_DETAIL),
        ConfinedFileError::Io(e) => storage_error(KanbanError::Io(e)),
    })
}

/// `GET /attachments/{attachment_id}` → the raw blob as a download.
async fn download_attachment(
    State(state): State<DashboardState>,
    attachment_id: Result<AxPath<i64>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> Response {
    let (id, query) = match (path_params(attachment_id), query_params(query)) {
        (Ok(id), Ok(query)) => (id, query),
        (Err(response), _) | (_, Err(response)) => return response,
    };
    let fetched = board_call(state, query.board, move |board, db| {
        let attachment = require_attachment(&db, id)?;
        let bytes = read_blob(&board, &attachment)?;
        Ok((attachment, bytes))
    })
    .await;
    let (attachment, bytes) = match fetched {
        Ok(fetched) => fetched,
        Err(response) => return response,
    };
    let content_type = attachment
        .content_type
        .as_deref()
        .filter(|value| !value.trim().is_empty())
        .and_then(|value| HeaderValue::from_str(value).ok())
        .unwrap_or_else(|| HeaderValue::from_static(FALLBACK_CONTENT_TYPE));
    let mut response = (StatusCode::OK, Body::from(bytes)).into_response();
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_TYPE, content_type);
    match HeaderValue::from_str(&content_disposition(&attachment.filename)) {
        Ok(value) => {
            headers.insert(header::CONTENT_DISPOSITION, value);
        }
        // Unreachable: the encoder emits ASCII only. Still a download.
        Err(_) => {
            headers.insert(
                header::CONTENT_DISPOSITION,
                HeaderValue::from_static("attachment"),
            );
        }
    }
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    response
}

/// Unlink an orphaned blob after its last row is gone. Failures are
/// logged by id and error kind only (no paths); the row stays deleted.
fn unlink_orphan(board: &BoardRef, attachment: &TaskAttachment) {
    let outcome = remove_confined_file(&attachment_root(board), Path::new(&attachment.stored_path));
    match outcome {
        Ok(_) | Err(ConfinedFileError::Missing) => {}
        Err(ConfinedFileError::Unavailable) => eprintln!(
            "hermes-agent dashboard: kanban attachment {} removed; its blob is outside the \
             board's attachment store or not a regular file and was left in place",
            attachment.id
        ),
        Err(ConfinedFileError::TooLarge) => eprintln!(
            "hermes-agent dashboard: kanban attachment {} removed; blob cleanup refused",
            attachment.id
        ),
        Err(ConfinedFileError::Io(e)) => eprintln!(
            "hermes-agent dashboard: kanban attachment {} removed; blob cleanup failed ({})",
            attachment.id,
            e.kind()
        ),
    }
}

/// `DELETE /attachments/{attachment_id}` → `{"ok": true, "id": id}`.
async fn remove_attachment(
    State(state): State<DashboardState>,
    attachment_id: Result<AxPath<i64>, PathRejection>,
    query: Result<Query<BoardQuery>, QueryRejection>,
) -> Response {
    let (id, query) = match (path_params(attachment_id), query_params(query)) {
        (Ok(id), Ok(query)) => (id, query),
        (Err(response), _) | (_, Err(response)) => return response,
    };
    respond(
        board_call(state, query.board, move |board, db| {
            let Some((attachment, orphaned)) = db
                .remove_attachment_row(id, now_unix())
                .map_err(storage_error)?
            else {
                return Err(detail(StatusCode::NOT_FOUND, NOT_FOUND_DETAIL));
            };
            if orphaned {
                unlink_orphan(&board, &attachment);
            }
            Ok(json!({ "ok": true, "id": id }))
        })
        .await,
    )
}

/// The attachment routes, by exact full path. Only the upload raises
/// the body limit.
pub fn routes() -> Router<DashboardState> {
    Router::new()
        .route(
            TASK_ATTACHMENTS_PATH,
            get(list_attachments)
                .post(upload_attachment.layer(DefaultBodyLimit::max(UPLOAD_ROUTE_LIMIT_BYTES))),
        )
        .route(
            ATTACHMENT_PATH,
            get(download_attachment).delete(remove_attachment),
        )
}

#[cfg(test)]
mod tests {
    use crate::state::RuntimeState;
    use hermes_kanban::{CreateTask, KanbanDb, StoreAttachment, now_unix};
    use hermes_tools::KANBAN_ATTACHMENT_MAX_BYTES;
    use serde_json::{Value, json};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    const BOUNDARY: &str = "----hermes-kanban-attachment-test";
    const OVERSIZE_DETAIL: &str = "attachment exceeds 25 MB limit";

    /// The full dashboard listener (guard included) on an ephemeral
    /// loopback port.
    struct Dashboard {
        base: String,
        token: String,
        client: reqwest::Client,
    }

    async fn serve(home: &Path) -> Dashboard {
        let state = Arc::new(RuntimeState::new(31337, home.to_path_buf()));
        let token = state.dashboard_session_token().to_owned();
        let app = crate::http::dashboard_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Dashboard {
            base: format!("http://{addr}/api/plugins/kanban"),
            token,
            client: reqwest::Client::new(),
        }
    }

    /// One multipart part: a `file` part or a plain text field.
    enum Part<'a> {
        File(&'a str, &'a [u8]),
        Text(&'a str, &'a str),
    }

    fn multipart(parts: &[Part<'_>]) -> Vec<u8> {
        let mut out = Vec::new();
        for part in parts {
            out.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
            match part {
                Part::File(filename, data) => {
                    out.extend_from_slice(
                        format!(
                            "Content-Disposition: form-data; name=\"file\"; \
                             filename=\"{filename}\"\r\nContent-Type: text/plain\r\n\r\n"
                        )
                        .as_bytes(),
                    );
                    out.extend_from_slice(data);
                }
                Part::Text(name, value) => {
                    out.extend_from_slice(
                        format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}")
                            .as_bytes(),
                    );
                }
            }
            out.extend_from_slice(b"\r\n");
        }
        out.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
        out
    }

    impl Dashboard {
        async fn json(request: reqwest::RequestBuilder) -> (u16, Value) {
            let response = request.send().await.expect("transport");
            let status = response.status().as_u16();
            (
                status,
                response.json::<Value>().await.unwrap_or(Value::Null),
            )
        }

        async fn upload(&self, task_id: &str, body: Vec<u8>, token: bool) -> (u16, Value) {
            let mut request = self
                .client
                .post(format!("{}/tasks/{task_id}/attachments", self.base))
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={BOUNDARY}"),
                )
                .body(body);
            if token {
                request = request.bearer_auth(&self.token);
            }
            Self::json(request).await
        }

        async fn list(&self, task_id: &str, query: &str) -> (u16, Value) {
            Self::json(
                self.client
                    .get(format!("{}/tasks/{task_id}/attachments{query}", self.base)),
            )
            .await
        }

        async fn download(&self, id: i64) -> reqwest::Response {
            self.client
                .get(format!("{}/attachments/{id}", self.base))
                .send()
                .await
                .expect("download transport")
        }

        async fn download_detail(&self, id: i64) -> (u16, Value) {
            let response = self.download(id).await;
            let status = response.status().as_u16();
            (
                status,
                response.json::<Value>().await.unwrap_or(Value::Null),
            )
        }

        async fn remove(&self, id: i64) -> (u16, Value) {
            Self::json(
                self.client
                    .delete(format!("{}/attachments/{id}", self.base))
                    .bearer_auth(&self.token),
            )
            .await
        }
    }

    /// Regular files directly under `dir` (the `.staging` dir excluded).
    fn blob_count(dir: &Path) -> usize {
        std::fs::read_dir(dir).map_or(0, |entries| {
            entries
                .filter_map(Result::ok)
                .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
                .count()
        })
    }

    fn add_row(db: &KanbanDb, task_id: &str, filename: &str, stored_path: &Path) -> i64 {
        db.store_attachment(
            task_id,
            &StoreAttachment {
                filename,
                stored_path: &stored_path.to_string_lossy(),
                content_type: None,
                size: 1,
                uploaded_by: Some("fixture"),
            },
            now_unix(),
        )
        .expect("fixture row")
    }

    #[tokio::test]
    async fn attachment_multipart_and_download_guard() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("home");
        std::fs::create_dir_all(&home).expect("home");
        let db = KanbanDb::open(&home.join("kanban.db")).expect("open default board");
        let task = db
            .create_task(
                &CreateTask {
                    title: "with files".to_owned(),
                    ..CreateTask::default()
                },
                now_unix(),
            )
            .expect("task")
            .id;
        let dash = serve(&home).await;
        let task_dir: PathBuf = home.join("kanban").join("attachments").join(&task);

        // Listing: empty, unknown task 404, unknown board 404.
        assert_eq!(
            dash.list(&task, "").await,
            (200, json!({ "attachments": [] }))
        );
        assert_eq!(dash.list("t_ghost", "").await.0, 404);
        assert_eq!(dash.list(&task, "?board=ghost").await.0, 404);

        // A write without the dashboard token never reaches the handler.
        let body = multipart(&[Part::File("notes.txt", b"first")]);
        assert_eq!(dash.upload(&task, body, false).await.0, 401);
        assert_eq!(db.list_attachments(&task).expect("rows").len(), 0);

        // Two uploads under the same name keep distinct blobs.
        let body = multipart(&[
            Part::Text("uploaded_by", "alice"),
            Part::File("notes.txt", b"first"),
        ]);
        let (status, first) = dash.upload(&task, body, true).await;
        assert_eq!(status, 200, "{first}");
        let first = first["attachment"].clone();
        assert_eq!(first["filename"], "notes.txt");
        assert_eq!(first["uploaded_by"], "alice");
        assert_eq!(first["size"], 5);
        assert_eq!(first["content_type"], "text/plain");
        let body = multipart(&[Part::File("notes.txt", b"second payload")]);
        let (status, second) = dash.upload(&task, body, true).await;
        assert_eq!(status, 200, "{second}");
        let second = second["attachment"].clone();
        assert_eq!(second["uploaded_by"], "dashboard");
        let first_id = first["id"].as_i64().expect("first id");
        let second_id = second["id"].as_i64().expect("second id");
        assert_ne!(first_id, second_id);
        let first_path = db
            .get_attachment(first_id)
            .expect("lookup")
            .expect("first row")
            .stored_path;
        let second_path = db
            .get_attachment(second_id)
            .expect("lookup")
            .expect("second row")
            .stored_path;
        assert_ne!(first_path, second_path);
        let (status, listed) = dash.list(&task, "?board=default").await;
        assert_eq!(status, 200);
        assert_eq!(listed["attachments"].as_array().map(Vec::len), Some(2));

        for (id, payload) in [
            (first_id, &b"first"[..]),
            (second_id, &b"second payload"[..]),
        ] {
            let response = dash.download(id).await;
            assert_eq!(response.status().as_u16(), 200);
            let headers = response.headers().clone();
            assert_eq!(headers["content-type"], "text/plain");
            assert_eq!(headers["x-content-type-options"], "nosniff");
            let disposition = headers["content-disposition"].to_str().expect("ascii");
            assert!(
                disposition.starts_with("attachment; filename*=UTF-8''notes"),
                "{disposition}"
            );
            assert_eq!(&response.bytes().await.expect("bytes")[..], payload);
        }

        // Oversize: 413 with the exact detail, no row, no blob.
        let blobs_before = blob_count(&task_dir);
        let oversize = vec![b'x'; KANBAN_ATTACHMENT_MAX_BYTES + 1];
        let (status, refused) = dash
            .upload(&task, multipart(&[Part::File("big.bin", &oversize)]), true)
            .await;
        assert_eq!(
            (status, refused),
            (413, json!({ "detail": OVERSIZE_DETAIL }))
        );
        // Exactly at the cap is accepted.
        let at_cap = vec![b'y'; KANBAN_ATTACHMENT_MAX_BYTES];
        let (status, accepted) = dash
            .upload(&task, multipart(&[Part::File("cap.bin", &at_cap)]), true)
            .await;
        assert_eq!(status, 200, "{accepted}");
        let cap_id = accepted["attachment"]["id"].as_i64().expect("cap id");
        assert_eq!(blob_count(&task_dir), blobs_before + 1);
        assert_eq!(dash.remove(cap_id).await.0, 200);
        assert_eq!(blob_count(&task_dir), blobs_before);

        // A name with no safe basename: 400, nothing written.
        let (status, refused) = dash
            .upload(&task, multipart(&[Part::File("...", b"dots")]), true)
            .await;
        assert_eq!(
            (status, refused),
            (400, json!({ "detail": "invalid attachment filename" }))
        );

        // Malformed forms: 422, nothing written.
        let long_author = "a".repeat(1025);
        for body in [
            multipart(&[Part::Text("uploaded_by", "bob")]),
            multipart(&[Part::File("a.txt", b"a"), Part::File("b.txt", b"b")]),
            multipart(&[
                Part::Text("uploaded_by", &long_author),
                Part::File("a.txt", b"a"),
            ]),
            b"not multipart at all".to_vec(),
        ] {
            let (status, refused) = dash.upload(&task, body, true).await;
            assert_eq!(status, 422, "{refused}");
        }
        let (status, refused) = Dashboard::json(
            dash.client
                .post(format!("{}/tasks/{task}/attachments", dash.base))
                .bearer_auth(&dash.token)
                .json(&json!({ "file": "x" })),
        )
        .await;
        assert_eq!(status, 422, "{refused}");
        // An unknown task is 404 before any blob is published.
        let body = multipart(&[Part::File("notes.txt", b"orphan")]);
        assert_eq!(dash.upload("t_ghost", body, true).await.0, 404);
        assert_eq!(db.list_attachments(&task).expect("rows").len(), 2);
        assert_eq!(blob_count(&task_dir), blobs_before);
        assert!(
            !home
                .join("kanban")
                .join("attachments")
                .join("t_ghost")
                .exists()
        );

        // Rows that point outside this board's attachment root.
        let outside_dir = dir.path().join("outside");
        std::fs::create_dir_all(&outside_dir).expect("outside");
        let secret = outside_dir.join("secret.txt");
        std::fs::write(&secret, "secret").expect("secret");
        let escaped = add_row(&db, &task, "secret.txt", &secret);
        let dotdot = add_row(
            &db,
            &task,
            "secret.txt",
            &task_dir
                .join("..")
                .join("..")
                .join("..")
                .join("..")
                .join("outside")
                .join("secret.txt"),
        );
        let relative = add_row(&db, &task, "secret.txt", Path::new("outside/secret.txt"));
        let unavailable = json!({ "detail": "attachment file unavailable" });
        for id in [escaped, dotdot, relative] {
            assert_eq!(dash.download_detail(id).await, (404, unavailable.clone()));
        }
        #[cfg(unix)]
        {
            let link = task_dir.join("link.txt");
            std::os::unix::fs::symlink(&secret, &link).expect("blob symlink");
            let linked = add_row(
                &db,
                &task,
                "link.txt",
                &first_path_parent(&first_path).join("link.txt"),
            );
            assert_eq!(
                dash.download_detail(linked).await,
                (404, unavailable.clone())
            );
            assert_eq!(dash.remove(linked).await.0, 200);
            assert!(std::fs::symlink_metadata(&link).is_ok(), "symlink kept");
        }
        // Deleting an escaped row removes the row only.
        assert_eq!(
            dash.remove(escaped).await,
            (200, json!({ "ok": true, "id": escaped }))
        );
        assert_eq!(dash.remove(dotdot).await.0, 200);
        assert_eq!(
            std::fs::read_to_string(&secret).expect("secret kept"),
            "secret"
        );

        // Regular file absent, row missing.
        let gone = add_row(
            &db,
            &task,
            "gone.txt",
            &first_path_parent(&first_path).join("gone.txt"),
        );
        assert_eq!(
            dash.download_detail(gone).await,
            (404, json!({ "detail": "attachment file missing on disk" }))
        );
        assert_eq!(dash.remove(gone).await.0, 200, "missing file is success");
        let not_found = json!({ "detail": "attachment not found" });
        assert_eq!(
            dash.download_detail(999_999).await,
            (404, not_found.clone())
        );
        assert_eq!(dash.remove(999_999).await, (404, not_found.clone()));

        // An old row whose blob grew past the cap is never served.
        let huge = first_path_parent(&first_path).join("huge.bin");
        std::fs::write(&huge, vec![0u8; KANBAN_ATTACHMENT_MAX_BYTES + 1]).expect("huge");
        let huge_id = add_row(&db, &task, "huge.bin", &huge);
        assert_eq!(
            dash.download_detail(huge_id).await,
            (413, json!({ "detail": OVERSIZE_DETAIL }))
        );
        assert_eq!(dash.remove(huge_id).await.0, 200);
        assert!(!huge.exists(), "orphaned blob unlinked");

        // Shared blob: the first delete keeps it, the last removes it.
        let shared = add_row(&db, &task, "notes.txt", Path::new(&second_path));
        assert_eq!(
            dash.remove(second_id).await,
            (200, json!({ "ok": true, "id": second_id }))
        );
        assert!(Path::new(&second_path).is_file(), "still referenced");
        let response = dash.download(shared).await;
        assert_eq!(response.status().as_u16(), 200);
        assert_eq!(
            &response.bytes().await.expect("bytes")[..],
            b"second payload"
        );
        assert_eq!(dash.remove(shared).await.0, 200);
        assert!(!Path::new(&second_path).exists(), "last reference unlinked");
        assert_eq!(dash.remove(shared).await, (404, not_found));
        assert_eq!(dash.download(first_id).await.status().as_u16(), 200);
        assert_eq!(
            db.list_attachments(&task)
                .expect("rows")
                .iter()
                .map(|a| a.id)
                .collect::<Vec<_>>(),
            vec![first_id, relative]
        );
    }

    fn first_path_parent(stored_path: &str) -> PathBuf {
        Path::new(stored_path)
            .parent()
            .expect("stored blob parent")
            .to_path_buf()
    }
}
