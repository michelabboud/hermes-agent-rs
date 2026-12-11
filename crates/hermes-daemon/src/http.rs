//! HTTP surfaces: gateway listener + dashboard operations console.
//!
//! Multiplex note: the dashboard owns its listener
//! (`PORT_DASHBOARD`); gateway routes mount on the gateway listener
//! (`PORT_GATEWAY`). No extra ports exist — webhook/API paths the
//! gateway core later adds ride the gateway listener, exactly as
//! the Python api-server multiplexes its routes on one listener.
//!
//! Routes in this package:
//! - Gateway listener: `GET /health`, `GET /health/detailed`,
//!   and `GET /api/status` (the daemon component rollup). Unmatched
//!   paths return a JSON 404; wrong methods return axum's 405.
//! - Dashboard listener: the operations console at `GET /` with its
//!   CSS/JS/favicon assets, plus `GET /health`, `GET /api/health`,
//!   and `GET /api/status` (component rollup from [`RuntimeState`]).
//!   The console polls `/api/status` and renders only data returned
//!   by this daemon; it contains no placeholder content or controls.
//!
//! Auth note: the Python detailed-health/status endpoints carry
//! auth/redaction gates. This daemon binds loopback by default (env
//! fallback `127.0.0.1:0`) and returns component counts/states plus
//! the daemon's own profile home — no message bodies or secrets.

use std::sync::Arc;

use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::http::Uri;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use serde::Serialize;

use crate::state::RuntimeState;

/// Shared axum state: the runtime state handle.
pub type HttpState = Arc<RuntimeState>;

/// Simple health body, mirroring Python `_handle_health`:
/// `{status: "ok", platform, version}`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HealthBody {
    /// Always `"ok"` for the liveness probe while serving.
    pub status: String,
    /// Serving component id.
    pub platform: String,
    /// Crate version.
    pub version: String,
}

fn health_body(platform: &str) -> HealthBody {
    HealthBody {
        status: "ok".to_owned(),
        platform: platform.to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
    }
}

/// JSON 404 fallback for unmatched routes (explicit body instead of
/// axum's empty default so probes can distinguish "no route" from
/// a transport failure).
async fn not_found() -> impl IntoResponse {
    (
        StatusCode::NOT_FOUND,
        axum::Json(serde_json::json!({
            "error": "not_found",
            "detail": "no such route on this listener",
        })),
    )
}

// ---- Gateway listener -------------------------------------------------

async fn gateway_health() -> impl IntoResponse {
    axum::Json(health_body("hermes-agent"))
}

async fn gateway_health_detailed(State(state): State<HttpState>) -> impl IntoResponse {
    axum::Json(state.status_payload())
}

async fn gateway_status(State(state): State<HttpState>) -> impl IntoResponse {
    axum::Json(state.status_payload())
}

/// Router for the gateway listener.
pub fn gateway_router(state: HttpState) -> Router {
    Router::new()
        .route("/health", get(gateway_health))
        .route("/health/detailed", get(gateway_health_detailed))
        .route("/api/status", get(gateway_status))
        .fallback(not_found)
        .with_state(state)
}

// ---- Dashboard listener ----------------------------------------------

/// Dashboard operations console document, embedded at build time so
/// the single `hermes-gateway` binary serves the complete UI without
/// a filesystem asset layout. The console renders only live data
/// from `GET /api/status` on this listener.
pub const DASHBOARD_INDEX_HTML: &str = include_str!("../assets/index.html");
/// Stylesheet for the dashboard operations console.
pub const DASHBOARD_CSS: &str = include_str!("../assets/dashboard.css");
/// Browser logic for the dashboard operations console.
pub const DASHBOARD_JS: &str = include_str!("../assets/dashboard.js");
/// Dashboard favicon.
pub const DASHBOARD_FAVICON_SVG: &str = include_str!("../assets/favicon.svg");
/// Compatibility alias for the dashboard document.
pub const DASHBOARD_HTML: &str = DASHBOARD_INDEX_HTML;

fn asset_response(body: &'static str, content_type: &'static str) -> Response {
    (
        [
            (axum::http::header::CONTENT_TYPE, content_type),
            (axum::http::header::CACHE_CONTROL, "no-cache"),
        ],
        body,
    )
        .into_response()
}

/// Embedded upstream dashboard SPA (built from the Python repo's
/// `web/` Vite app; output copied to `web-dist/` in this crate).
/// Serving it makes the Rust daemon the complete dashboard host:
/// the SPA, its assets, and the JSON APIs below on one listener.
#[derive(rust_embed::Embed)]
#[folder = "web-dist"]
struct WebAssets;

fn content_type_for(path: &str) -> &'static str {
    if path.ends_with(".html") {
        "text/html; charset=utf-8"
    } else if path.ends_with(".js") {
        "text/javascript; charset=utf-8"
    } else if path.ends_with(".css") {
        "text/css; charset=utf-8"
    } else if path.ends_with(".svg") {
        "image/svg+xml"
    } else if path.ends_with(".ico") {
        "image/x-icon"
    } else if path.ends_with(".json") {
        "application/json"
    } else if path.ends_with(".woff2") {
        "font/woff2"
    } else if path.ends_with(".png") {
        "image/png"
    } else {
        "application/octet-stream"
    }
}

fn embedded_response(path: &str) -> Option<Response> {
    WebAssets::get(path).map(|file| {
        (
            [
                (axum::http::header::CONTENT_TYPE, content_type_for(path)),
                (axum::http::header::CACHE_CONTROL, "no-cache"),
            ],
            file.data.into_owned(),
        )
            .into_response()
    })
}

/// SPA bootstrap document: the embedded `index.html` with Python's
/// `_serve_index` bootstrap script injected before `</head>` — the
/// per-process session token, the auth-required flag (`false` on this
/// loopback daemon), the base path, the embedded-chat flag, and the
/// serving profile. Without the token the SPA's `adoptLaunchSession`
/// gate renders the "Open Hermes from your terminal" page instead of
/// the app, which is exactly what a direct visit to the dashboard
/// used to show here.
fn dashboard_index_response(state: &RuntimeState) -> Response {
    let Some(file) = WebAssets::get("index.html") else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let html = String::from_utf8_lossy(&file.data).into_owned();
    let bootstrap = format!(
        "<script>window.__HERMES_SESSION_TOKEN__={};\
         window.__HERMES_DASHBOARD_EMBEDDED_CHAT__=true;\
         window.__HERMES_BASE_PATH__=\"\";\
         window.__HERMES_AUTH_REQUIRED__=false;\
         window.__HERMES_INITIAL_PROFILE__=\"\";\
         window.__HERMES_DASHBOARD_PROFILE__=\"default\";</script>",
        serde_json::to_string(state.dashboard_session_token())
            .unwrap_or_else(|_| "\"\"".to_owned())
    );
    let body = if html.contains("</head>") {
        html.replacen("</head>", &format!("{bootstrap}</head>"), 1)
    } else {
        format!("{bootstrap}{html}")
    };
    (
        [
            (axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (axum::http::header::CACHE_CONTROL, "no-cache"),
        ],
        body,
    )
        .into_response()
}

/// SPA fallback: embedded files by path, the bootstrap-injected
/// `index.html` for client routes, JSON 404 for unknown API paths.
async fn dashboard_spa(State(state): State<HttpState>, uri: Uri) -> Response {
    let path = uri.path().trim_start_matches('/');
    if path.starts_with("api/") {
        return not_found().await.into_response();
    }
    if !path.is_empty()
        && path != "index.html"
        && let Some(response) = embedded_response(path)
    {
        return response;
    }
    dashboard_index_response(&state)
}

async fn dashboard_css() -> Response {
    asset_response(DASHBOARD_CSS, "text/css; charset=utf-8")
}

async fn dashboard_js() -> Response {
    asset_response(DASHBOARD_JS, "text/javascript; charset=utf-8")
}

async fn dashboard_favicon() -> Response {
    asset_response(DASHBOARD_FAVICON_SVG, "image/svg+xml")
}

async fn dashboard_health() -> impl IntoResponse {
    axum::Json(health_body("hermes-dashboard"))
}

/// Router for the dashboard listener.
pub fn dashboard_router(state: HttpState) -> Router {
    Router::new()
        .route("/assets/dashboard.css", get(dashboard_css))
        .route("/assets/dashboard.js", get(dashboard_js))
        .route("/favicon.svg", get(dashboard_favicon))
        .route("/favicon.ico", get(dashboard_favicon))
        .route("/health", get(dashboard_health))
        .route("/api/health", get(dashboard_health))
        .merge(crate::dashboard_api::dashboard_api_routes())
        .merge(crate::dashboard_api_chat::routes())
        .merge(crate::dashboard_api_files::routes())
        .merge(crate::dashboard_api_ops::routes())
        .merge(crate::dashboard_api_messaging::routes())
        .merge(crate::dashboard_api_ext::routes())
        .merge(crate::dashboard_api_models::routes())
        .merge(crate::dashboard_api_ops2::routes())
        .merge(crate::dashboard_api_consent::routes())
        .merge(crate::dashboard_api_config_raw::routes())
        .merge(crate::dashboard_api_migrate::routes())
        .merge(crate::dashboard_api_oauth::routes())
        .merge(crate::dashboard_api_targets::routes())
        .merge(crate::dashboard_api_stubs::routes())
        .fallback(dashboard_spa)
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::STATE_RUNNING;
    use std::net::SocketAddr;
    use std::path::PathBuf;
    use std::time::Duration;

    /// Bind a router on an ephemeral loopback port (never a
    /// reserved permanent port) and return its base URL.
    async fn serve_on_ephemeral(router: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral");
        let addr: SocketAddr = listener.local_addr().expect("local addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        format!("http://{addr}")
    }

    fn test_state() -> HttpState {
        let state = Arc::new(RuntimeState::new(
            31337,
            PathBuf::from("/tmp/hermes-http-test"),
        ));
        state.set_gateway_state(STATE_RUNNING);
        state.set_platform_state("telegram", "running");
        state
    }

    #[tokio::test]
    async fn dashboard_root_serves_operations_console() {
        let state = test_state();
        let base = serve_on_ephemeral(dashboard_router(state.clone())).await;
        let client = reqwest::Client::new();
        let resp = client
            .get(format!("{base}/"))
            .send()
            .await
            .expect("GET / succeeds");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let ctype = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_owned();
        assert!(ctype.contains("text/html"), "content-type: {ctype}");
        let body = resp.text().await.expect("body readable");
        // The embedded upstream SPA document (built `web/` dist).
        assert!(body.contains("Hermes Agent - Dashboard"), "spa title");
        assert!(body.contains("id=\"root\""), "spa mount point");
        assert!(body.contains("/assets/index-"), "hashed SPA entry");
        // Python `_serve_index` bootstrap: the session token opens the
        // SPA's launch-link gate on a direct loopback visit.
        assert!(
            body.contains("__HERMES_SESSION_TOKEN__"),
            "bootstrap token injected: {body}"
        );
        assert!(
            body.contains(state.dashboard_session_token()),
            "bootstrap carries this process's token"
        );
        assert!(body.contains("__HERMES_AUTH_REQUIRED__=false"));
        assert!(body.contains("__HERMES_DASHBOARD_PROFILE__=\"default\""));
        let lower = body.to_lowercase();
        assert!(
            !lower.contains("placeholder"),
            "no placeholder copy: {body}"
        );
        assert!(
            !lower.contains("served upstream"),
            "no upstream note: {body}"
        );

        // Client-side routes fall back to the SPA document.
        let page = client
            .get(format!("{base}/sessions"))
            .send()
            .await
            .expect("GET /sessions succeeds");
        assert_eq!(page.status(), reqwest::StatusCode::OK);
        assert!(
            page.text()
                .await
                .expect("spa route body")
                .contains("Hermes Agent - Dashboard")
        );

        // Unknown API paths stay JSON 404s (never the SPA shell).
        let missing = client
            .get(format!("{base}/api/does-not-exist"))
            .send()
            .await
            .expect("GET unknown api succeeds");
        assert_eq!(missing.status(), reqwest::StatusCode::NOT_FOUND);
        let missing_json: serde_json::Value = missing.json().await.expect("404 json body");
        assert_eq!(missing_json["error"], "not_found");
    }

    #[tokio::test]
    async fn dashboard_assets_serve_with_content_types() {
        let base = serve_on_ephemeral(dashboard_router(test_state())).await;
        let client = reqwest::Client::new();

        let css = client
            .get(format!("{base}/assets/dashboard.css"))
            .send()
            .await
            .expect("GET css succeeds");
        assert_eq!(css.status(), reqwest::StatusCode::OK);
        let css_type = css
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_owned();
        assert!(
            css_type.contains("text/css"),
            "css content-type: {css_type}"
        );
        assert!(css.text().await.expect("css readable").contains(".cards"));

        let js = client
            .get(format!("{base}/assets/dashboard.js"))
            .send()
            .await
            .expect("GET js succeeds");
        assert_eq!(js.status(), reqwest::StatusCode::OK);
        let js_type = js
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_owned();
        assert!(js_type.contains("javascript"), "js content-type: {js_type}");
        let js_body = js.text().await.expect("js readable");
        assert!(js_body.contains("/api/status"));
        assert!(js_body.contains("fetch("));

        let icon = client
            .get(format!("{base}/favicon.svg"))
            .send()
            .await
            .expect("GET favicon succeeds");
        assert_eq!(icon.status(), reqwest::StatusCode::OK);
        assert!(
            icon.text()
                .await
                .expect("favicon readable")
                .contains("<svg")
        );
    }

    #[tokio::test]
    async fn dashboard_health_and_status_endpoints() {
        let base = serve_on_ephemeral(dashboard_router(test_state())).await;
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .expect("client");

        let health: serde_json::Value = client
            .get(format!("{base}/health"))
            .send()
            .await
            .expect("health ok")
            .error_for_status()
            .expect("2xx")
            .json()
            .await
            .expect("health json");
        assert_eq!(health["status"], "ok");
        assert_eq!(health["platform"], "hermes-dashboard");

        let alias: serde_json::Value = client
            .get(format!("{base}/api/health"))
            .send()
            .await
            .expect("alias ok")
            .json()
            .await
            .expect("alias json");
        assert_eq!(alias["status"], "ok");

        let status: serde_json::Value = client
            .get(format!("{base}/api/status"))
            .send()
            .await
            .expect("status ok")
            .json()
            .await
            .expect("status json");
        assert_eq!(status["status"], "ok");
        assert_eq!(status["pid"], 31337);
        assert_eq!(status["gateway_state"], "running");
        assert_eq!(status["components"]["gateway"]["status"], "ok");
        assert_eq!(status["components"]["dashboard"]["status"], "ok");
        assert_eq!(status["components"]["platforms"]["connected"], 1);
        assert_eq!(status["components"]["platforms"]["configured"], 1);
        assert_eq!(status["platforms"]["telegram"], "running");
        assert_eq!(status["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(status["home"], "/tmp/hermes-http-test");
        assert_eq!(status["handler_failures"], 0);
        assert!(
            status["started_at_unix_s"].as_u64().is_some_and(|v| v > 0),
            "started_at_unix_s present: {status}"
        );
    }

    #[tokio::test]
    async fn gateway_health_endpoints_and_status_noise() {
        let base = serve_on_ephemeral(gateway_router(test_state())).await;
        let client = reqwest::Client::new();

        let health: serde_json::Value = client
            .get(format!("{base}/health"))
            .send()
            .await
            .expect("health ok")
            .json()
            .await
            .expect("health json");
        assert_eq!(health["status"], "ok");
        assert_eq!(health["platform"], "hermes-agent");
        assert!(health["version"].as_str().is_some_and(|v| !v.is_empty()));

        let detailed: serde_json::Value = client
            .get(format!("{base}/health/detailed"))
            .send()
            .await
            .expect("detailed ok")
            .json()
            .await
            .expect("detailed json");
        assert_eq!(detailed["gateway_state"], "running");
        assert_eq!(detailed["gateway_running"], true);
    }

    #[tokio::test]
    async fn unknown_route_is_json_404_and_wrong_method_is_405() {
        let dash = serve_on_ephemeral(dashboard_router(test_state())).await;
        let gate = serve_on_ephemeral(gateway_router(test_state())).await;
        let client = reqwest::Client::new();

        // Gateway listener: unknown routes are JSON 404s.
        let resp = client
            .get(format!("{gate}/no-such-route"))
            .send()
            .await
            .expect("request sent");
        assert_eq!(resp.status(), reqwest::StatusCode::NOT_FOUND, "{gate}");
        let body: serde_json::Value = resp.json().await.expect("404 json body");
        assert_eq!(body["error"], "not_found");

        // Dashboard listener: unknown non-API paths are SPA client
        // routes (200 shell); unknown API paths stay JSON 404s.
        let resp = client
            .get(format!("{dash}/no-such-route"))
            .send()
            .await
            .expect("request sent");
        assert_eq!(resp.status(), reqwest::StatusCode::OK, "{dash}");
        let resp = client
            .get(format!("{dash}/api/no-such-route"))
            .send()
            .await
            .expect("request sent");
        assert_eq!(resp.status(), reqwest::StatusCode::NOT_FOUND, "{dash}");
        let body: serde_json::Value = resp.json().await.expect("404 json body");
        assert_eq!(body["error"], "not_found");

        // Malformed method on a known path: POST where only GET exists.
        let resp = client
            .post(format!("{dash}/health"))
            .body("{}")
            .send()
            .await
            .expect("request sent");
        assert_eq!(resp.status(), reqwest::StatusCode::METHOD_NOT_ALLOWED);

        let resp = client
            .post(format!("{gate}/api/status"))
            .body("not json at all {{{")
            .send()
            .await
            .expect("request sent");
        assert_eq!(resp.status(), reqwest::StatusCode::METHOD_NOT_ALLOWED);
    }

    #[tokio::test]
    async fn status_reflects_state_transitions_live() {
        let state = test_state();
        let base = serve_on_ephemeral(dashboard_router(Arc::clone(&state))).await;
        let client = reqwest::Client::new();

        state.set_platform_state("telegram", "closed");
        let status: serde_json::Value = client
            .get(format!("{base}/api/status"))
            .send()
            .await
            .expect("status ok")
            .json()
            .await
            .expect("status json");
        assert_eq!(status["status"], "degraded");
        assert_eq!(status["components"]["platforms"]["status"], "degraded");
        assert_eq!(status["components"]["platforms"]["connected"], 0);
    }
}
