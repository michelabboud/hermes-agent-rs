//! Kanban dashboard plugin API root (`/api/plugins/kanban/*`).
//!
//! Mirrors the upstream Python kanban dashboard plugin router
//! (`plugin_api`). This module is the root every kanban endpoint
//! group hangs off:
//!
//! - [`routes`] is merged into the dashboard router *before* the
//!   dashboard guard layer, so every kanban route inherits the
//!   listener's admission rules unchanged: loopback `Host` on every
//!   request, browser-origin checks plus the dashboard token
//!   (cookie / `Authorization: Bearer` / `X-Hermes-Token`) on
//!   writes, and the token on `GET /api/plugins/kanban/model-options`
//!   (it drives outbound provider listing). Other read-only GETs
//!   ride the loopback exemption, as in the Python dashboard's
//!   loopback mode. The guard owns admission; handlers here never
//!   re-check it.
//! - Each endpoint group registers its exact full paths in its own
//!   `routes()` and is merged here, so the full kanban surface is
//!   visible from one place.
//! - The shared response helpers ([`detail`], [`storage_error`],
//!   [`bad_body`]) and the [`blocking`] runner give every group the
//!   same error shape: `{"detail": "<message>"}`, which is what the
//!   upstream FastAPI plugin returns through `HTTPException`.
//!   Typed extraction goes through [`json_body`], [`query_params`]
//!   and [`path_params`]: a value that fails to deserialize or
//!   coerce is a 422 `invalid request parameters` (FastAPI's
//!   validation status). Pydantic's field-by-field 422 error array
//!   is a documented difference: this port names no fields. An
//!   oversized body keeps its 413 and server-side rejections keep
//!   their 5xx.
//!
//! Profile scoping: these upstream routes take no `?profile=`; they
//! serve the bootstrap (`default`) profile, resolved through
//! `profile_home(&state, None)`. The board is an independent
//! selector handled by the board endpoints, not by this root.

use std::path::Path;

use axum::Json;
use axum::Router;
use axum::extract::rejection::{JsonRejection, PathRejection, QueryRejection};
use axum::extract::{Path as AxPath, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use hermes_kanban::KanbanError;
use serde_json::{Map, Value, json};

use crate::dashboard_api::{DashboardState, profile_home, read_config_file};

/// Result type for kanban handlers: the error arm is a finished
/// HTTP response (already shaped as `{"detail": ...}`).
pub type KResult<T> = Result<T, Response>;

/// Full path of the dashboard preferences endpoint.
const CONFIG_PATH: &str = "/api/plugins/kanban/config";

/// Detail text for a blocking task that panicked or was cancelled.
const JOIN_FAILURE_DETAIL: &str = "kanban operation failed";

/// Detail text for a kanban storage failure. The underlying error
/// (SQLite text, filesystem paths) is logged, never returned.
const STORAGE_FAILURE_DETAIL: &str = "kanban storage error";

/// Detail text for a request whose body, query or path failed to
/// deserialize or coerce.
const BAD_BODY_DETAIL: &str = "invalid request parameters";

/// Default for `dashboard.kanban.default_tenant`.
const DEFAULT_TENANT: &str = "";
/// Default for `dashboard.kanban.lane_by_profile`.
const DEFAULT_LANE_BY_PROFILE: bool = true;
/// Default for `dashboard.kanban.include_archived_by_default`.
const DEFAULT_INCLUDE_ARCHIVED: bool = false;
/// Default for `dashboard.kanban.render_markdown`.
const DEFAULT_RENDER_MARKDOWN: bool = true;

/// `{"detail": message}` with `status` — the upstream
/// `HTTPException(status_code, detail)` shape.
pub fn detail(status: StatusCode, message: impl Into<String>) -> Response {
    (status, Json(json!({ "detail": message.into() }))).into_response()
}

/// Scrubbed 500 for a kanban storage failure: the full error goes
/// to the daemon log, the client sees only a fixed detail.
pub fn storage_error(error: KanbanError) -> Response {
    eprintln!("hermes-agent dashboard: kanban storage error: {error}");
    detail(StatusCode::INTERNAL_SERVER_ERROR, STORAGE_FAILURE_DETAIL)
}

/// 422 `{"detail":"invalid request parameters"}` for a request
/// that failed typed extraction or validation.
pub fn bad_body() -> Response {
    detail(StatusCode::UNPROCESSABLE_ENTITY, BAD_BODY_DETAIL)
}

/// Run blocking kanban work (SQLite, filesystem) off the async
/// runtime. A panic or cancellation of the blocking task is a 500
/// `kanban operation failed`; the closure's own error response is
/// passed through unchanged.
pub async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> KResult<T> + Send + 'static,
) -> KResult<T> {
    match tokio::task::spawn_blocking(f).await {
        Ok(result) => result,
        Err(join_error) => {
            eprintln!("hermes-agent dashboard: kanban blocking task failed: {join_error}");
            Err(detail(
                StatusCode::INTERNAL_SERVER_ERROR,
                JOIN_FAILURE_DETAIL,
            ))
        }
    }
}

/// Map an extractor rejection: an oversized body keeps its 413 and
/// a server-side rejection keeps its own response; every other
/// rejection (malformed JSON, wrong content type, a value that does
/// not coerce to the target type) is [`bad_body`].
fn rejection_response(status: StatusCode, into_response: impl FnOnce() -> Response) -> Response {
    if status == StatusCode::PAYLOAD_TOO_LARGE || status.is_server_error() {
        into_response()
    } else {
        bad_body()
    }
}

/// Unwrap an `Result<Json<T>, JsonRejection>` extractor.
pub fn json_body<T>(extracted: Result<Json<T>, JsonRejection>) -> KResult<T> {
    match extracted {
        Ok(Json(value)) => Ok(value),
        Err(rejection) => {
            let status = rejection.status();
            Err(rejection_response(status, || rejection.into_response()))
        }
    }
}

/// Unwrap an `Result<Query<T>, QueryRejection>` extractor.
pub fn query_params<T>(extracted: Result<Query<T>, QueryRejection>) -> KResult<T> {
    match extracted {
        Ok(Query(value)) => Ok(value),
        Err(rejection) => {
            let status = rejection.status();
            Err(rejection_response(status, || rejection.into_response()))
        }
    }
}

/// Unwrap an `Result<Path<T>, PathRejection>` extractor.
pub fn path_params<T>(extracted: Result<AxPath<T>, PathRejection>) -> KResult<T> {
    match extracted {
        Ok(AxPath(value)) => Ok(value),
        Err(rejection) => {
            let status = rejection.status();
            Err(rejection_response(status, || rejection.into_response()))
        }
    }
}

/// Dashboard kanban preferences from a profile's raw config value.
///
/// Reads only the four named keys of `dashboard.kanban`. A missing
/// section, a non-mapping section, or a key of the wrong type
/// (`default_tenant` must be a string, the rest booleans) falls back
/// to that key's default; unknown keys are never echoed.
fn preferences_from(config: &Value) -> Value {
    let section = config
        .get("dashboard")
        .and_then(|dashboard| dashboard.get("kanban"))
        .and_then(Value::as_object);
    let flag = |key: &str, default: bool| {
        section
            .and_then(|s| s.get(key))
            .and_then(Value::as_bool)
            .unwrap_or(default)
    };
    let default_tenant = section
        .and_then(|s| s.get("default_tenant"))
        .and_then(Value::as_str)
        .unwrap_or(DEFAULT_TENANT);
    json!({
        "default_tenant": default_tenant,
        "lane_by_profile": flag("lane_by_profile", DEFAULT_LANE_BY_PROFILE),
        "include_archived_by_default":
            flag("include_archived_by_default", DEFAULT_INCLUDE_ARCHIVED),
        "render_markdown": flag("render_markdown", DEFAULT_RENDER_MARKDOWN),
    })
}

/// Preferences for the profile at `home`. A missing config file is
/// an empty mapping (all defaults); an unreadable or unparseable
/// one is logged and also served as defaults, like upstream
/// `_load_config_or_empty`.
fn load_preferences(home: &Path) -> Value {
    match read_config_file(home) {
        Ok(config) => preferences_from(&config),
        Err(response) => {
            eprintln!(
                "hermes-agent dashboard: kanban preferences: config.yaml under {} is \
                 unreadable (status {}); serving defaults",
                home.display(),
                response.status().as_u16()
            );
            preferences_from(&Value::Object(Map::new()))
        }
    }
}

/// `GET /api/plugins/kanban/config` — dashboard kanban preferences
/// of the serving profile. Takes no body and no query.
async fn get_config(State(state): State<DashboardState>) -> Response {
    let home = match profile_home(&state, None) {
        Ok(home) => home,
        Err(response) => return response,
    };
    match blocking(move || Ok(load_preferences(&home))).await {
        Ok(preferences) => Json(preferences).into_response(),
        Err(response) => response,
    }
}

/// Every kanban plugin route, by exact full path. Endpoint groups
/// merge their own `routes()` here.
pub fn routes() -> Router<DashboardState> {
    Router::new().route(CONFIG_PATH, get(get_config))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::RuntimeState;
    use axum::body::{Body, to_bytes};
    use axum::extract::{FromRequest, FromRequestParts};
    use axum::http::Request;
    use std::sync::Arc;

    const BODY_LIMIT: usize = 64 * 1024;

    async fn body_json(response: Response) -> Value {
        let bytes = to_bytes(response.into_body(), BODY_LIMIT)
            .await
            .expect("read body");
        serde_json::from_slice(&bytes).expect("json body")
    }

    fn defaults() -> Value {
        json!({
            "default_tenant": "",
            "lane_by_profile": true,
            "include_archived_by_default": false,
            "render_markdown": true,
        })
    }

    fn state_at(home: &Path) -> DashboardState {
        Arc::new(RuntimeState::new(31337, home.to_path_buf()))
    }

    #[tokio::test]
    async fn config_reads_named_keys_from_profile_config() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "dashboard:\n  kanban:\n    default_tenant: acme\n    lane_by_profile: false\n    \
             include_archived_by_default: true\n    render_markdown: false\n    \
             secret_extra: leak-me\n",
        )
        .expect("write config");
        let response = get_config(State(state_at(dir.path()))).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = body_json(response).await;
        assert_eq!(
            body,
            json!({
                "default_tenant": "acme",
                "lane_by_profile": false,
                "include_archived_by_default": true,
                "render_markdown": false,
            })
        );
    }

    #[tokio::test]
    async fn config_missing_section_or_file_serves_defaults() {
        let dir = tempfile::tempdir().expect("tempdir");
        let response = get_config(State(state_at(dir.path()))).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(body_json(response).await, defaults());

        std::fs::write(dir.path().join("config.yaml"), "model: x\n").expect("write config");
        let response = get_config(State(state_at(dir.path()))).await;
        assert_eq!(body_json(response).await, defaults());
    }

    #[tokio::test]
    async fn config_unparseable_or_unreadable_serves_defaults() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.yaml"), "dashboard: [unclosed\n")
            .expect("write config");
        let response = get_config(State(state_at(dir.path()))).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(body_json(response).await, defaults());

        let unreadable = tempfile::tempdir().expect("tempdir");
        // A directory where the file should be: the read fails.
        std::fs::create_dir(unreadable.path().join("config.yaml")).expect("dir config");
        let response = get_config(State(state_at(unreadable.path()))).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(body_json(response).await, defaults());
    }

    #[test]
    fn wrong_typed_keys_fall_back_per_key() {
        let config = json!({
            "dashboard": { "kanban": {
                "default_tenant": 42,
                "lane_by_profile": "false",
                "include_archived_by_default": null,
                "render_markdown": false,
            }}
        });
        assert_eq!(
            preferences_from(&config),
            json!({
                "default_tenant": "",
                "lane_by_profile": true,
                "include_archived_by_default": false,
                "render_markdown": false,
            })
        );
        let not_a_mapping = json!({ "dashboard": { "kanban": ["x"] } });
        assert_eq!(preferences_from(&not_a_mapping), defaults());
    }

    #[tokio::test]
    async fn blocking_passes_results_and_maps_panics_to_500() {
        let ok = blocking(|| Ok(7_u32)).await.expect("ok result");
        assert_eq!(ok, 7);

        let err = blocking::<u32>(|| Err(detail(StatusCode::NOT_FOUND, "gone")))
            .await
            .expect_err("closure error passes through");
        assert_eq!(err.status(), StatusCode::NOT_FOUND);
        assert_eq!(body_json(err).await, json!({ "detail": "gone" }));

        let panicked = blocking::<u32>(|| panic!("boom"))
            .await
            .expect_err("panic maps to 500");
        assert_eq!(panicked.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            body_json(panicked).await,
            json!({ "detail": "kanban operation failed" })
        );
    }

    #[tokio::test]
    async fn storage_error_is_scrubbed() {
        let response = storage_error(KanbanError::InvalidInput(
            "/secret/path/kanban.db detail".to_owned(),
        ));
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = body_json(response).await;
        assert_eq!(body, json!({ "detail": "kanban storage error" }));
    }

    #[derive(Debug, serde::Deserialize)]
    struct Sample {
        #[allow(dead_code, reason = "deserialization target only")]
        count: u32,
    }

    fn json_request(body: &'static str) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/x")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .expect("request")
    }

    #[tokio::test]
    async fn json_rejections_map_to_422_but_keep_413() {
        let malformed = Json::<Sample>::from_request(json_request("{"), &()).await;
        let response = json_body(malformed).expect_err("malformed json");
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(
            body_json(response).await,
            json!({ "detail": "invalid request parameters" })
        );

        let wrong_type =
            Json::<Sample>::from_request(json_request(r#"{"count":"many"}"#), &()).await;
        let response = json_body(wrong_type).expect_err("uncoercible field");
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);

        let good = Json::<Sample>::from_request(json_request(r#"{"count":3}"#), &()).await;
        assert_eq!(json_body(good).expect("valid body").count, 3);

        // Over the body limit: the 413 survives the mapping.
        let app = Router::new()
            .route(
                "/x",
                axum::routing::post(|body: Result<Json<Sample>, JsonRejection>| async move {
                    match json_body(body) {
                        Ok(_) => StatusCode::OK.into_response(),
                        Err(response) => response,
                    }
                }),
            )
            .layer(axum::extract::DefaultBodyLimit::max(8));
        let base = serve_app(app).await;
        let response = reqwest::Client::new()
            .post(format!("{base}/x"))
            .header("content-type", "application/json")
            .body(format!("{{\"count\":{}}}", "1".repeat(64)))
            .send()
            .await
            .expect("oversized transport");
        assert_eq!(response.status(), reqwest::StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn query_and_path_rejections_map_to_422() {
        let request = Request::builder()
            .uri("/x?count=many")
            .body(Body::empty())
            .expect("request");
        let (mut parts, _) = request.into_parts();
        let rejected = Query::<Sample>::from_request_parts(&mut parts, &()).await;
        let response = query_params(rejected).expect_err("uncoercible query");
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);

        let app = Router::new().route(
            "/items/{count}",
            get(|count: Result<AxPath<u32>, PathRejection>| async move {
                match path_params(count) {
                    Ok(value) => value.to_string().into_response(),
                    Err(response) => response,
                }
            }),
        );
        let base = serve_app(app).await;
        let client = reqwest::Client::new();
        let response = client
            .get(format!("{base}/items/many"))
            .send()
            .await
            .expect("bad path transport");
        assert_eq!(response.status(), reqwest::StatusCode::UNPROCESSABLE_ENTITY);
        let body: Value = response.json().await.expect("422 json");
        assert_eq!(body, json!({ "detail": "invalid request parameters" }));
        let response = client
            .get(format!("{base}/items/5"))
            .send()
            .await
            .expect("good path transport");
        assert_eq!(response.status(), reqwest::StatusCode::OK);
    }

    /// Serve a stateless router on an ephemeral loopback port and
    /// return its base URL.
    async fn serve_app(app: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }
}
