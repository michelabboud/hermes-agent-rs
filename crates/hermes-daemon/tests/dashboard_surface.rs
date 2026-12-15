//! Full-UI surface verification for the dashboard listener.
//!
//! Boots the real `dashboard_router` on an ephemeral loopback port
//! against a tempdir profile home and proves the embedded upstream
//! SPA can actually load and work against this daemon:
//!
//! - `GET /` serves the SPA `index.html`, and every local asset it
//!   references (modulepreload, script, stylesheet) serves 200 with a
//!   plausible content type;
//! - every `/api/*` GET route the SPA calls (enumerated from the
//!   merged routers) is routed — status is never the router-level
//!   404 (200/400/401 are all acceptable where parameters or local
//!   state are required);
//! - `POST /api/auth/ws-ticket` mints a real ticket;
//! - an unknown `/api/*` path is a JSON 404 with a `detail` field,
//!   never the SPA shell;
//! - `GET /api/auth/me` returns the Python loopback identity on
//!   loopback peers and 401 for a non-loopback peer (via axum's
//!   `MockConnectInfo` test layer).
//!
//! One server per test, sequential `reqwest` calls, tempdir homes
//! only: no permanent ports, no real profile files.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::connect_info::MockConnectInfo;
use hermes_daemon::{RuntimeState, dashboard_router};

/// Bind a router on an ephemeral loopback port (never a reserved
/// permanent port) and return its base URL. Mirrors the helper in
/// `http.rs` unit tests.
async fn serve_on_ephemeral(router: axum::Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral");
    let addr: SocketAddr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    format!("http://{addr}")
}

fn test_state(home: &std::path::Path) -> Arc<RuntimeState> {
    Arc::new(RuntimeState::new(31337, home.to_path_buf()))
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .expect("reqwest client")
}

/// Extract every `href="..."` / `src="..."` value from an HTML
/// document that points at a local `/assets/` file.
fn local_asset_paths(html: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for attr in ["href=\"", "src=\""] {
        let mut rest = html;
        while let Some(start) = rest.find(attr) {
            let after = &rest[start + attr.len()..];
            let Some(end) = after.find('"') else { break };
            let value = &after[..end];
            if let Some(path) = value.strip_prefix("/assets/") {
                let full = format!("/assets/{path}");
                if !out.contains(&full) {
                    out.push(full);
                }
            }
            rest = after;
        }
    }
    out
}

#[tokio::test]
async fn spa_index_assets_and_api_surface_all_serve() {
    let dir = tempfile::tempdir().expect("tempdir home");
    let state = test_state(dir.path());
    let base = serve_on_ephemeral(dashboard_router(state.clone())).await;
    let client = client();

    // --- SPA index -------------------------------------------------
    let resp = client
        .get(format!("{base}/"))
        .send()
        .await
        .expect("GET / succeeds");
    assert_eq!(resp.status(), reqwest::StatusCode::OK, "GET / status");
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_owned();
    assert!(
        content_type.contains("text/html"),
        "GET / content-type: {content_type}"
    );
    let html = resp.text().await.expect("index body readable");
    assert!(
        html.contains("id=\"root\""),
        "SPA mount point present in index: {html:.200}"
    );

    // --- Every referenced asset ------------------------------------
    let assets = local_asset_paths(&html);
    assert!(
        assets.len() >= 5,
        "index.html should reference several local assets, found {}: {assets:?}",
        assets.len()
    );
    for asset in &assets {
        let resp = client
            .get(format!("{base}{asset}"))
            .send()
            .await
            .unwrap_or_else(|e| panic!("GET {asset} transport: {e}"));
        assert_eq!(
            resp.status(),
            reqwest::StatusCode::OK,
            "GET {asset} status (referenced by index.html)"
        );
        let ctype = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_owned();
        if asset.ends_with(".js") {
            assert!(
                ctype.contains("javascript"),
                "GET {asset} content-type should be javascript: {ctype}"
            );
        } else if asset.ends_with(".css") {
            assert!(
                ctype.contains("text/css"),
                "GET {asset} content-type should be text/css: {ctype}"
            );
        } else {
            assert!(!ctype.is_empty(), "GET {asset} content-type present");
        }
        let body = resp.text().await.expect("asset body readable");
        assert!(!body.is_empty(), "GET {asset} body non-empty");
    }

    // --- Route inventory: every SPA-called GET is routed -----------
    // Enumerated from the merged routers in `dashboard_router`
    // (dashboard_api, _chat, _files, _ops, _messaging, _ext,
    // _models, _ops2) for the paths the SPA's `web/src/lib/api.ts`
    // calls with GET. A router-level 404 body is
    // `{error: "not_found", detail: "no such route on this listener"}`;
    // any other status (200/400/401/500 from a handler acting on
    // missing params or empty local state) proves the route exists.
    let inventory: &[&str] = &[
        "/api/status",
        "/api/profiles",
        "/api/profiles/active",
        "/api/config",
        "/api/config/defaults",
        "/api/config/schema",
        "/api/model/info",
        "/api/model/options",
        "/api/env",
        "/api/sessions",
        "/api/profiles/sessions",
        "/api/sessions/stats",
        "/api/cron/jobs",
        "/api/skills",
        "/api/system/stats",
        "/api/ops/doctor",
        "/api/messaging/platforms",
        "/api/messaging/catalog",
        "/api/mcp/servers",
        "/api/tools/toolsets",
        "/api/dashboard/plugins",
        "/api/dashboard/themes",
        "/api/webhooks",
        "/api/gateway/status",
        "/api/hermes/update/check",
        "/api/curator",
    ];
    for path in inventory {
        let resp = client
            .get(format!("{base}{path}"))
            .send()
            .await
            .unwrap_or_else(|e| panic!("GET {path} transport: {e}"));
        let status = resp.status();
        assert_ne!(
            status,
            reqwest::StatusCode::NOT_FOUND,
            "GET {path} must be routed (router-level 404 means the SPA call has no handler)"
        );
    }

    // `skills/content` with a missing file is the one inventory probe
    // whose handler legitimately answers 404 (resource absent, route
    // present). Distinguish it from the router fallback by body:
    // handlers use `{error: "api_error", detail: ...}`, the fallback
    // uses `{error: "not_found", ...}`.
    let resp = client
        .get(format!("{base}/api/skills/content?path=missing"))
        .send()
        .await
        .expect("GET skills/content transport");
    let skill_status = resp.status();
    let skill_body: serde_json::Value = resp.json().await.expect("skills/content 404 json body");
    assert_ne!(
        skill_body["error"], "not_found",
        "GET /api/skills/content?path=missing must reach its handler, not the router fallback: status={skill_status} body={skill_body}"
    );

    // --- WS ticket ---------------------------------------------------
    // Mutating /api/* routes require the dashboard token at the HTTP
    // layer: without it the guard refuses 401 before the handler.
    let resp = client
        .post(format!("{base}/api/auth/ws-ticket"))
        .send()
        .await
        .expect("POST ws-ticket without token transport");
    assert_eq!(
        resp.status(),
        reqwest::StatusCode::UNAUTHORIZED,
        "POST /api/auth/ws-ticket without a token must be 401"
    );
    let resp = client
        .post(format!("{base}/api/auth/ws-ticket"))
        .bearer_auth(state.dashboard_session_token())
        .send()
        .await
        .expect("POST ws-ticket transport");
    assert_eq!(
        resp.status(),
        reqwest::StatusCode::OK,
        "POST /api/auth/ws-ticket status"
    );
    let ticket_body: serde_json::Value = resp.json().await.expect("ws-ticket json");
    let ticket = ticket_body["ticket"]
        .as_str()
        .unwrap_or_else(|| panic!("ws-ticket body carries a ticket string: {ticket_body}"));
    assert!(!ticket.is_empty(), "ws ticket non-empty");
    assert_eq!(
        ticket_body["ttl_seconds"], 30,
        "ws ticket ttl matches the chat module contract: {ticket_body}"
    );

    // --- Unknown API path stays a JSON 404 with detail ---------------
    let resp = client
        .get(format!("{base}/api/does-not-exist-surface-probe"))
        .send()
        .await
        .expect("GET unknown api transport");
    assert_eq!(
        resp.status(),
        reqwest::StatusCode::NOT_FOUND,
        "unknown /api path status"
    );
    let body: serde_json::Value = resp.json().await.expect("unknown api json body");
    let detail = body["detail"]
        .as_str()
        .unwrap_or_else(|| panic!("unknown api 404 carries a detail string: {body}"));
    assert!(!detail.is_empty(), "unknown api detail non-empty: {body}");
}

#[tokio::test]
async fn auth_me_loopback_identity_and_non_loopback_401() {
    let dir = tempfile::tempdir().expect("tempdir home");
    let client = client();

    // The identity object asserted field-for-field: it is the exact
    // payload `AuthWidget.test.tsx` expects for the loopback case and
    // Python `api_auth_me` returns in loopback mode. `api.ts`
    // `AuthMeResponse` requires exactly these six fields.
    let expected_user_id = "local";
    let expected_provider = "loopback";

    // Plain `axum::serve` (no ConnectInfo extension): the loopback
    // default applies and the identity is returned.
    let base = serve_on_ephemeral(dashboard_router(test_state(dir.path()))).await;
    let resp = client
        .get(format!("{base}/api/auth/me"))
        .send()
        .await
        .expect("GET /api/auth/me transport");
    assert_eq!(
        resp.status(),
        reqwest::StatusCode::OK,
        "GET /api/auth/me on loopback default"
    );
    let me: serde_json::Value = resp.json().await.expect("auth/me json");
    assert_eq!(me["user_id"], expected_user_id, "loopback user_id: {me}");
    assert_eq!(me["provider"], expected_provider, "loopback provider: {me}");
    assert_eq!(me["display_name"], "Local", "loopback display_name: {me}");
    assert_eq!(me["email"], "", "loopback email: {me}");
    assert_eq!(me["org_id"], "", "loopback org_id: {me}");
    assert_eq!(me["expires_at"], 0, "loopback expires_at: {me}");

    // Explicit loopback peer via MockConnectInfo: same identity.
    let loopback_peer: SocketAddr = "127.0.0.1:5000".parse().expect("loopback addr");
    let base = serve_on_ephemeral(
        dashboard_router(test_state(dir.path())).layer(MockConnectInfo(loopback_peer)),
    )
    .await;
    let resp = client
        .get(format!("{base}/api/auth/me"))
        .send()
        .await
        .expect("GET /api/auth/me (mock loopback) transport");
    assert_eq!(
        resp.status(),
        reqwest::StatusCode::OK,
        "GET /api/auth/me with loopback peer"
    );
    let me: serde_json::Value = resp.json().await.expect("auth/me json (mock loopback)");
    assert_eq!(
        me["provider"], expected_provider,
        "mock loopback provider: {me}"
    );
    assert_eq!(
        me["user_id"], expected_user_id,
        "mock loopback user_id: {me}"
    );

    // Non-loopback peer without gated credentials: 401, matching
    // Python gated mode (`_http(401, "Unauthorized")`).
    let remote_peer: SocketAddr = "203.0.113.7:5000".parse().expect("remote addr");
    let base = serve_on_ephemeral(
        dashboard_router(test_state(dir.path())).layer(MockConnectInfo(remote_peer)),
    )
    .await;
    let resp = client
        .get(format!("{base}/api/auth/me"))
        .send()
        .await
        .expect("GET /api/auth/me (mock remote) transport");
    assert_eq!(
        resp.status(),
        reqwest::StatusCode::UNAUTHORIZED,
        "GET /api/auth/me with non-loopback peer must be 401"
    );
}
