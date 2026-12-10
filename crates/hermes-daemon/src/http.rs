//! HTTP surfaces: gateway listener placeholders + dashboard.
//!
//! Multiplex note: the dashboard owns its listener
//! (`PORT_DASHBOARD`); gateway routes mount on the gateway listener
//! (`PORT_GATEWAY`). No extra ports exist — webhook/API paths the
//! gateway core later adds ride the gateway listener, exactly as
//! the Python api-server multiplexes its routes on one listener.
//!
//! Routes in this package:
//! - Gateway listener: `GET /health`, `GET /health/detailed`,
//!   `GET /api/status` (placeholder surface; the full gateway-core
//!   API — sessions, runs, completions — lands in the gateway crate
//!   and mounts here at integration). Unmatched paths return a JSON
//!   404; wrong methods return axum's 405.
//! - Dashboard listener: `GET /` (minimal HTML shell noting the
//!   real SPA is served upstream), `GET /health`, `GET /api/health`,
//!   `GET /api/status` (component rollup from [`RuntimeState`]).
//!
//! Auth note: the Python detailed-health/status endpoints carry
//! auth/redaction gates. This daemon placeholder binds loopback by
//! default (env fallback `127.0.0.1:0`) and returns only component
//! counts/states — no bodies, paths, or secrets. Bearer auth lands
//! with the gateway core at integration; tracked in unresolved.

use std::sync::Arc;

use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse};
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

/// Router for the gateway listener (placeholder API surface).
pub fn gateway_router(state: HttpState) -> Router {
    Router::new()
        .route("/health", get(gateway_health))
        .route("/health/detailed", get(gateway_health_detailed))
        .route("/api/status", get(gateway_status))
        .fallback(not_found)
        .with_state(state)
}

// ---- Dashboard listener ----------------------------------------------

/// Minimal static shell. The real dashboard SPA (`web/` Vite build)
/// is served upstream at integration; this page only proves the
/// listener is alive and says so honestly.
pub const DASHBOARD_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Hermes Dashboard</title>
</head>
<body>
<main>
<h1>Hermes Dashboard</h1>
<p>The dashboard listener is running. The full dashboard SPA is
served upstream (the <code>web/</code> frontend build) once the
integrator mounts it; this static shell is a placeholder.</p>
<p>Machine-readable status: <a href="/api/status">/api/status</a></p>
</main>
</body>
</html>
"#;

async fn dashboard_root() -> Html<&'static str> {
    Html(DASHBOARD_HTML)
}

async fn dashboard_health() -> impl IntoResponse {
    axum::Json(health_body("hermes-dashboard"))
}

async fn dashboard_status(State(state): State<HttpState>) -> impl IntoResponse {
    axum::Json(state.status_payload())
}

/// Router for the dashboard listener.
pub fn dashboard_router(state: HttpState) -> Router {
    Router::new()
        .route("/", get(dashboard_root))
        .route("/health", get(dashboard_health))
        .route("/api/health", get(dashboard_health))
        .route("/api/status", get(dashboard_status))
        .fallback(not_found)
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
    async fn dashboard_root_serves_html_shell_naming_upstream_spa() {
        let base = serve_on_ephemeral(dashboard_router(test_state())).await;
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
        assert!(body.contains("Hermes Dashboard"));
        assert!(
            body.contains("served upstream"),
            "shell must be honest: {body}"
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

        for base in [&dash, &gate] {
            let resp = client
                .get(format!("{base}/no-such-route"))
                .send()
                .await
                .expect("request sent");
            assert_eq!(resp.status(), reqwest::StatusCode::NOT_FOUND, "{base}");
            let body: serde_json::Value = resp.json().await.expect("404 json body");
            assert_eq!(body["error"], "not_found");
        }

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
