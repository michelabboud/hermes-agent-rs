//! Raw-YAML config editor surface (package P5): `GET`/`PUT
//! /api/config/raw`, mirroring Python
//! `hermes_cli/web_routers/analytics.py` (`get_config_raw` /
//! `update_config_raw`) and the SPA contract in `web/src/lib/api.ts`:
//! `getConfigRaw` expects `{yaml: string, path?: string}` and
//! `saveConfigRaw` sends `{yaml_text}` and expects `{ok: boolean}`.
//!
//! - GET returns the managed profile's own `config.yaml` text
//!   verbatim (UTF-8 BOM stripped, as Python's `utf-8-sig` read)
//!   plus its resolved path; a missing file reads as an empty
//!   string, never an error.
//! - PUT is full-document replacement (never a merge): the body
//!   `RawConfigUpdate {yaml_text, profile?}` (`web_models.py`) must
//!   parse as YAML to a mapping, else 400 with Python's detail
//!   strings. The validated text is written byte-for-byte to the
//!   profile's own `config.yaml` (atomic temp+fsync+rename), so
//!   comments and formatting survive a round-trip — unlike
//!   Python's `save_config(parsed)` re-emission, which only the
//!   editor-owns-the-file intent governs here.
//!
//! Profile scoping matches the siblings (`dashboard_api.rs`):
//! `?profile=` selects the profile, default the daemon's own; on
//! PUT a body `profile` wins over the query (Python
//! `body.profile or profile`). Python's approvals-mode gateway
//! broadcast and its non-file-backend 409 have no counterpart in
//! this file-backed port.

use std::path::{Path, PathBuf};

use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::http::{StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use serde_json::{Value, json};

use crate::dashboard_api::{DashboardState, parse_query, profile_home};

fn err(status: StatusCode, detail: impl Into<String>) -> Response {
    (
        status,
        Json(json!({ "detail": detail.into(), "error": "api_error" })),
    )
        .into_response()
}

fn bad(detail: impl Into<String>) -> Response {
    err(StatusCode::BAD_REQUEST, detail)
}

fn server_err(detail: impl Into<String>) -> Response {
    err(StatusCode::INTERNAL_SERVER_ERROR, detail)
}

/// The profile's own `config.yaml` path (sibling helper shape).
fn config_path_of(home: &Path) -> PathBuf {
    home.join("config.yaml")
}

/// Atomically replace `path` with `bytes` (temp file + fsync + rename),
/// mirroring the sibling modules' local copy of this helper.
fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), Response> {
    use std::io::Write as _;
    let parent = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)
        .map_err(|e| server_err(format!("create {}: {e}", parent.display())))?;
    let tmp = path.with_extension("tmp");
    {
        let mut file = std::fs::File::create(&tmp)
            .map_err(|e| server_err(format!("write {}: {e}", tmp.display())))?;
        file.write_all(bytes)
            .and_then(|()| file.sync_all())
            .map_err(|e| server_err(format!("sync {}: {e}", tmp.display())))?;
    }
    std::fs::rename(&tmp, path)
        .map_err(|e| server_err(format!("rename to {}: {e}", path.display())))
}

/// `GET /api/config/raw` — `{yaml, path}` for the profile's own file.
pub async fn get_config_raw(State(state): State<DashboardState>, uri: Uri) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let home = match profile_home(&state, query.profile.as_deref()) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let path = config_path_of(&home);
    let yaml = match std::fs::read_to_string(&path) {
        // Python reads with `utf-8-sig`: a leading BOM is not content.
        Ok(text) => text.strip_prefix('\u{feff}').unwrap_or(&text).to_owned(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => {
            return server_err(format!("config.yaml read: {e}"));
        }
    };
    Json(json!({ "yaml": yaml, "path": path.display().to_string() })).into_response()
}

/// `PUT /api/config/raw` — full-document replacement after
/// YAML-mapping validation; success body `{ok: true}` (Python).
pub async fn put_config_raw(
    State(state): State<DashboardState>,
    uri: Uri,
    Json(body): Json<Value>,
) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let Some(yaml_text) = body.get("yaml_text").and_then(Value::as_str) else {
        return bad("yaml_text must be a string");
    };
    let body_profile = match body.get("profile") {
        None | Some(Value::Null) => None,
        Some(Value::String(profile)) => Some(profile.clone()),
        Some(_) => return bad("profile must be a string"),
    };
    // Python: `body.profile or profile` — an empty body profile
    // falls back to the query (and `profile_home` drops empties).
    let effective = body_profile
        .filter(|p| !p.trim().is_empty())
        .or(query.profile);
    let home = match profile_home(&state, effective.as_deref()) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let parsed = match hermes_yaml::parse_yaml_to_value(yaml_text) {
        Ok(value) => value,
        Err(e) => return bad(format!("Invalid YAML: {e}")),
    };
    if !parsed.is_object() {
        return bad("YAML must be a mapping");
    }
    // Full-document replacement: write the editor's exact text.
    if let Err(e) = atomic_write(&config_path_of(&home), yaml_text.as_bytes()) {
        return e;
    }
    Json(json!({ "ok": true })).into_response()
}

/// Raw-config routes (`GET`/`PUT /api/config/raw`).
pub fn routes() -> Router<DashboardState> {
    Router::new().route("/api/config/raw", get(get_config_raw).put(put_config_raw))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::RuntimeState;
    use std::sync::Arc;

    fn test_state(home: &Path) -> DashboardState {
        Arc::new(RuntimeState::new(4242, home.to_path_buf()))
    }

    async fn body_status(resp: Response) -> (StatusCode, Value) {
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body bytes");
        (status, serde_json::from_slice(&bytes).expect("json body"))
    }

    fn uri(path: &str) -> Uri {
        path.parse().expect("uri")
    }

    #[tokio::test]
    async fn get_missing_file_returns_empty_yaml_and_resolved_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let (status, body) =
            body_status(get_config_raw(State(state), uri("/api/config/raw")).await).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["yaml"], "");
        assert_eq!(
            body["path"],
            dir.path().join("config.yaml").display().to_string()
        );
    }

    #[tokio::test]
    async fn get_existing_returns_exact_text_and_strips_bom() {
        let dir = tempfile::tempdir().expect("tempdir");
        let text = "# comment\nmodel:\n  provider: openai\n";
        std::fs::write(dir.path().join("config.yaml"), format!("\u{feff}{text}"))
            .expect("seed config");
        let state = test_state(dir.path());
        let (status, body) =
            body_status(get_config_raw(State(state), uri("/api/config/raw")).await).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["yaml"], text);
    }

    #[tokio::test]
    async fn put_roundtrip_preserves_exact_text() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        // Comments, ordering, and quoting the re-emitting writer
        // would lose must survive byte-for-byte.
        let text = "# keep me\nzeta: 1\nmodel:\n  provider: 'openai'\nlist: [1, 2]\n";
        let (status, body) = body_status(
            put_config_raw(
                State(state.clone()),
                uri("/api/config/raw"),
                Json(json!({ "yaml_text": text })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, json!({ "ok": true }));
        let on_disk = std::fs::read_to_string(dir.path().join("config.yaml")).expect("config");
        assert_eq!(on_disk, text);
        let (status, got) =
            body_status(get_config_raw(State(state), uri("/api/config/raw")).await).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(got["yaml"], text);
    }

    #[tokio::test]
    async fn put_invalid_yaml_is_400_and_leaves_file_untouched() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.yaml"), "good: 1\n").expect("seed config");
        let state = test_state(dir.path());
        let (status, body) = body_status(
            put_config_raw(
                State(state),
                uri("/api/config/raw"),
                Json(json!({ "yaml_text": "key: [unclosed\n" })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let detail = body["detail"].as_str().expect("detail");
        assert!(detail.starts_with("Invalid YAML: "), "detail: {detail}");
        let on_disk = std::fs::read_to_string(dir.path().join("config.yaml")).expect("config");
        assert_eq!(on_disk, "good: 1\n");
    }

    #[tokio::test]
    async fn put_non_mapping_is_400() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        for text in ["- 1\n- 2\n", "just a scalar\n", ""] {
            let (status, body) = body_status(
                put_config_raw(
                    State(state.clone()),
                    uri("/api/config/raw"),
                    Json(json!({ "yaml_text": text })),
                )
                .await,
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "text: {text:?}");
            assert_eq!(body["detail"], "YAML must be a mapping", "text: {text:?}");
        }
        assert!(!dir.path().join("config.yaml").exists());
    }

    #[tokio::test]
    async fn profile_isolation_query_and_body_scoping() {
        let dir = tempfile::tempdir().expect("tempdir");
        let work = dir.path().join("profiles").join("work");
        std::fs::create_dir_all(&work).expect("mkdir work profile");
        std::fs::write(dir.path().join("config.yaml"), "who: default\n").expect("seed default");
        std::fs::write(work.join("config.yaml"), "who: work\n").expect("seed work");
        let state = test_state(dir.path());

        // GET scopes by ?profile=.
        let (_, got) = body_status(
            get_config_raw(State(state.clone()), uri("/api/config/raw?profile=work")).await,
        )
        .await;
        assert_eq!(got["yaml"], "who: work\n");
        assert_eq!(got["path"], work.join("config.yaml").display().to_string());

        // PUT via query writes only the named profile.
        let (status, _) = body_status(
            put_config_raw(
                State(state.clone()),
                uri("/api/config/raw?profile=work"),
                Json(json!({ "yaml_text": "who: work2\n" })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            std::fs::read_to_string(work.join("config.yaml")).expect("work"),
            "who: work2\n"
        );
        assert_eq!(
            std::fs::read_to_string(dir.path().join("config.yaml")).expect("default"),
            "who: default\n"
        );

        // PUT body profile wins over the query profile (Python
        // `body.profile or profile`).
        let (status, _) = body_status(
            put_config_raw(
                State(state.clone()),
                uri("/api/config/raw?profile=work"),
                Json(json!({ "yaml_text": "who: default2\n", "profile": "default" })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            std::fs::read_to_string(dir.path().join("config.yaml")).expect("default"),
            "who: default2\n"
        );
        assert_eq!(
            std::fs::read_to_string(work.join("config.yaml")).expect("work"),
            "who: work2\n"
        );
    }

    #[tokio::test]
    async fn routes_smoke_over_http() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let app = routes().with_state(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind app");
        let addr = listener.local_addr().expect("addr");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let client = reqwest::Client::new();
        let put_resp = client
            .put(format!("http://{addr}/api/config/raw"))
            .json(&json!({ "yaml_text": "smoke: true\n" }))
            .send()
            .await
            .expect("put request");
        assert_eq!(put_resp.status(), reqwest::StatusCode::OK);
        let got: Value = client
            .get(format!("http://{addr}/api/config/raw"))
            .send()
            .await
            .expect("get request")
            .error_for_status()
            .expect("get status")
            .json()
            .await
            .expect("get json");
        assert_eq!(got["yaml"], "smoke: true\n");
        handle.abort();
    }
}
