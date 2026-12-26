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
//!   The webhook of a messaging platform rides this listener only, at
//!   its one literal path ([`webhook_router`]), and authenticates every
//!   request itself.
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

use std::collections::BTreeSet;
use std::sync::Arc;

use axum::Router;
use axum::extract::{Request, State};
use axum::http::Uri;
use axum::http::{HeaderMap, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{any_service, get};
use serde::Serialize;

use crate::dashboard_auth::{Channel, DashboardAuth};
use crate::dashboard_auth_routes::{GatedIdentity, VerifiedDashboard};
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
    /// Repository release version.
    pub version: String,
}

fn health_body(platform: &str) -> HealthBody {
    HealthBody {
        status: "ok".to_owned(),
        platform: platform.to_owned(),
        version: include_str!("../../../VERSION").trim().to_owned(),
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

/// Router for the gateway listener with the OpenAI-compatible
/// api_server surface mounted (wave 11.3 integration). `api` is
/// `Some` only when the upstream config gate passed at boot
/// (`serve::api_server_router`); `None` is exactly
/// [`gateway_router`]. When mounted, the api_server router owns
/// `/health` (its body carries the same `status: "ok"` liveness
/// shape) and the fallback (its named `route_not_found` 404), so
/// the gateway's own `/health` and fallback are not registered
/// here — merging two fallbacks would panic in axum.
pub fn gateway_router_with_api_server(state: HttpState, api: Option<Router>) -> Router {
    match api {
        None => gateway_router(state),
        Some(api) => Router::new()
            .route("/health/detailed", get(gateway_health_detailed))
            .route("/api/status", get(gateway_status))
            .with_state(state)
            .merge(api),
    }
}

/// One platform's webhook, as its binding brought it.
pub struct Webhook {
    /// Platform id.
    pub platform: String,
    /// Name of the profile the platform runs in.
    pub profile: String,
    /// The router of the binding, which answers the route below.
    pub router: Router,
}

/// Two bindings answer one webhook route.
pub const ERR_DUPLICATE_WEBHOOK: &str = "webhooks: two bindings share one route";
/// A platform id or profile name would not be a literal path segment.
pub const ERR_WEBHOOK_SEGMENT: &str = "webhooks: platform or profile is not a plain path segment";

/// The webhook routes of the gateway listener: for each binding exactly
/// `/webhooks/{platform}/{profile}`. Whatever else a binding's router would
/// answer, its fallback included, is never asked, so none can become a
/// public catch-all or collide with a route of the gateway.
///
/// Two bindings on one route are refused here, before axum would panic on
/// them. Once `closing` is set every route answers 503, which makes the
/// provider deliver again later.
pub fn webhook_router(
    hooks: Vec<Webhook>,
    closing: crate::ShutdownReceiver,
) -> Result<Router, &'static str> {
    let literal = |segment: &str| {
        !segment.is_empty()
            && segment
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    };
    let mut taken = BTreeSet::new();
    let mut routes = Router::new();
    for hook in hooks {
        if !literal(&hook.platform) || !literal(&hook.profile) {
            return Err(ERR_WEBHOOK_SEGMENT);
        }
        let path = format!("/webhooks/{}/{}", hook.platform, hook.profile);
        if !taken.insert(path.clone()) {
            return Err(ERR_DUPLICATE_WEBHOOK);
        }
        routes = routes.route(&path, any_service(hook.router));
    }
    if taken.is_empty() {
        return Ok(routes);
    }
    Ok(routes.route_layer(middleware::from_fn_with_state(closing, refuse_when_closing)))
}

/// Answer 503 instead of taking in a webhook while the daemon stops.
async fn refuse_when_closing(
    State(closing): State<crate::ShutdownReceiver>,
    request: Request,
    next: Next,
) -> Response {
    if *closing.borrow() {
        let refusal = axum::Json(serde_json::json!({"ok": false}));
        return (StatusCode::SERVICE_UNAVAILABLE, refusal).into_response();
    }
    next.run(request).await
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
/// Second-window launcher and child handoff script (06-W2).
pub const DASHBOARD_WINDOW_JS: &str = include_str!("../assets/dashboard-window.js");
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
///
/// The embedded SPA never imports the window script itself, so the
/// deferred tag rides beside the bootstrap injection (06-W2).
const WINDOW_SCRIPT_TAG: &str = "<script src=\"/assets/dashboard-window.js\" defer></script>";

fn dashboard_index_response(state: &RuntimeState) -> Response {
    let Some(file) = WebAssets::get("index.html") else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let html = String::from_utf8_lossy(&file.data).into_owned();
    // Gated mode flags auth required, blanks the boot token, and
    // omits the legacy cookie: sessions ride the login cookies.
    if state.dashboard_auth().required() {
        let bootstrap = "<script>window.__HERMES_SESSION_TOKEN__=\"\";\
             window.__HERMES_DASHBOARD_EMBEDDED_CHAT__=true;\
             window.__HERMES_BASE_PATH__=\"\";\
             window.__HERMES_AUTH_REQUIRED__=true;\
             window.__HERMES_INITIAL_PROFILE__=\"\";\
             window.__HERMES_DASHBOARD_PROFILE__=\"default\";</script>";
        let body = if html.contains("</head>") {
            html.replacen(
                "</head>",
                &format!("{bootstrap}{WINDOW_SCRIPT_TAG}</head>"),
                1,
            )
        } else {
            format!("{bootstrap}{WINDOW_SCRIPT_TAG}{html}")
        };
        return (
            [
                (axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8"),
                (axum::http::header::CACHE_CONTROL, "no-store"),
            ],
            body,
        )
            .into_response();
    }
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
        html.replacen(
            "</head>",
            &format!("{bootstrap}{WINDOW_SCRIPT_TAG}</head>"),
            1,
        )
    } else {
        format!("{bootstrap}{WINDOW_SCRIPT_TAG}{html}")
    };
    // Same-origin SPA fetches carry this cookie automatically, which
    // is what authorizes mutating `/api/*` calls from the browser
    // (see `dashboard_guard`); CLI clients send the same token as a
    // Bearer / `X-Hermes-Token` header instead.
    let cookie = format!(
        "{DASHBOARD_TOKEN_COOKIE}={}; HttpOnly; SameSite=Strict; Path=/",
        state.dashboard_session_token()
    );
    (
        [
            (axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (axum::http::header::CACHE_CONTROL, "no-cache"),
            (axum::http::header::SET_COOKIE, cookie.as_str()),
        ],
        body,
    )
        .into_response()
}

/// Cookie carrying the dashboard token from the index response to
/// same-origin SPA API calls.
pub const DASHBOARD_TOKEN_COOKIE: &str = "hermes_dashboard_token";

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

async fn dashboard_window_js() -> Response {
    asset_response(DASHBOARD_WINDOW_JS, "text/javascript; charset=utf-8")
}

async fn dashboard_favicon() -> Response {
    asset_response(DASHBOARD_FAVICON_SVG, "image/svg+xml")
}

async fn dashboard_health() -> impl IntoResponse {
    axum::Json(health_body("hermes-dashboard"))
}

/// JSON refusal for the dashboard guard (403 Host/Origin, 401 token).
fn guard_refusal(status: StatusCode, detail: &str) -> Response {
    let error = if status == StatusCode::UNAUTHORIZED {
        "unauthorized"
    } else {
        "forbidden"
    };
    (
        status,
        axum::Json(serde_json::json!({ "error": error, "detail": detail })),
    )
        .into_response()
}

/// Whether a port suffix is a well-formed port number: non-empty
/// ASCII digits parsing into the `u16` range (an empty or
/// out-of-range port is a malformed authority, never trimmed away).
fn valid_port_suffix(port: &str) -> bool {
    !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) && port.parse::<u16>().is_ok()
}

/// Host part of an authority (`host`, `host:port`, `[::1]:port`):
/// brackets/port stripped, lowercased. `None` when unparseable.
/// Bracketed form must be an IPv6 literal (bracketed IPv4 is not a
/// valid authority) and any port must satisfy
/// [`valid_port_suffix`]; a non-bracket authority carries at most
/// one colon, introducing that same well-formed port.
fn authority_host(authority: &str) -> Option<String> {
    let authority = authority.trim();
    if authority.is_empty() {
        return None;
    }
    if let Some(rest) = authority.strip_prefix('[') {
        let end = rest.find(']')?;
        // Anything after `]` must be empty or `:port`.
        let after = &rest[end + 1..];
        if !after.is_empty() && !after.strip_prefix(':').is_some_and(valid_port_suffix) {
            return None;
        }
        let host = &rest[..end];
        return host
            .parse::<std::net::IpAddr>()
            .ok()
            .filter(|ip| ip.is_ipv6())
            .map(|_| host.to_ascii_lowercase());
    }
    let host = match authority.rsplit_once(':') {
        Some((host, port)) if valid_port_suffix(port) => host,
        _ => authority,
    };
    if host.is_empty() || host.contains(':') || host.contains('/') || host.contains('@') {
        return None;
    }
    Some(host.to_ascii_lowercase())
}

/// Whether a Host-header host names loopback: `localhost` (optional
/// trailing dot), any `127.0.0.0/8` address, or `::1`.
fn is_loopback_host(host: &str) -> bool {
    let host = host.strip_suffix('.').unwrap_or(host);
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

/// Whether an `Origin` header value is same-origin with the request
/// `Host` authority: the scheme must be `http` or `https` and the
/// authority must match exactly, case-insensitively. Opaque
/// (`null`), non-http(s), and unparseable origins are never
/// same-origin.
fn origin_matches_host(origin: &str, host_authority: &str) -> bool {
    let Some((scheme, authority)) = origin.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return false;
    }
    if authority.is_empty()
        || authority.contains('/')
        || authority.contains('@')
        || authority
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
    {
        return false;
    }
    authority.eq_ignore_ascii_case(host_authority.trim())
}

/// Browser-write refusal detail for a request, shared by the router
/// guard and the chat websocket handlers (which must apply the same
/// checks before upgrading, since a `GET` upgrade otherwise rides
/// the guard's read-only exemption): a present `Origin` must be
/// same-origin with `Host` (an unparseable/non-text `Origin`, or an
/// `Origin` with no `Host` to match, refuses), and a present
/// `Sec-Fetch-Site` of `cross-site` or `same-site` refuses. Absent
/// headers stay allowed — non-browser clients present neither, and
/// the dashboard token/ticket still gates those requests. Returns
/// the refusal detail, or `None` when the request may proceed.
pub(crate) fn browser_request_refusal(
    headers: &HeaderMap,
    host_authority: Option<&str>,
) -> Option<&'static str> {
    if let Some(origin) = headers.get(axum::http::header::ORIGIN) {
        let same_origin = origin
            .to_str()
            .ok()
            .and_then(|o| host_authority.map(|h| origin_matches_host(o, h)))
            .unwrap_or(false);
        if !same_origin {
            return Some("cross-origin Origin header; refusing dashboard request");
        }
    }
    if let Some(site) = headers.get("sec-fetch-site") {
        let refused = site.to_str().ok().is_some_and(|v| {
            let v = v.trim();
            v.eq_ignore_ascii_case("cross-site") || v.eq_ignore_ascii_case("same-site")
        });
        // A present but non-text fetch-site value cannot be
        // classified safe; refuse it like the values above.
        if refused || site.to_str().is_err() {
            return Some("cross-site or same-site Sec-Fetch-Site; refusing dashboard request");
        }
    }
    None
}

/// Extract a single non-empty `Authorization: Bearer <token>` value
/// (accepting `Bearer ` or `bearer `). Duplicate `Authorization`
/// headers are rejected.
pub(crate) fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    let mut values = headers.get_all(axum::http::header::AUTHORIZATION).iter();
    let auth = values.next()?.to_str().ok()?.trim();
    if values.next().is_some() {
        return None;
    }
    let token = auth
        .strip_prefix("Bearer ")
        .or_else(|| auth.strip_prefix("bearer "))?
        .trim();
    (!token.is_empty()).then_some(token)
}

/// Whether the request presents the configured desktop operator token
/// as an `Authorization: Bearer` header (never via cookie or
/// `X-Hermes-Token`).
pub(crate) fn request_operator_bearer_matches(state: &RuntimeState, headers: &HeaderMap) -> bool {
    bearer_token(headers).is_some_and(|token| state.desktop_operator_token_matches(token))
}

/// Dashboard token presented by a mutating request: `Authorization:
/// Bearer` (dashboard token or configured desktop operator token),
/// `X-Hermes-Token` (dashboard token only), or the
/// `hermes_dashboard_token` cookie (dashboard token only). Any one
/// match authorizes.
pub(crate) fn request_token_matches(state: &RuntimeState, headers: &HeaderMap) -> bool {
    let header_value = |name: &str| {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
    };
    if let Some(token) = bearer_token(headers)
        && (state.dashboard_token_matches(token) || state.desktop_operator_token_matches(token))
    {
        return true;
    }
    if let Some(token) = header_value("x-hermes-token")
        && state.dashboard_token_matches(token)
    {
        return true;
    }
    if let Some(cookie) = header_value("cookie") {
        for pair in cookie.split(';') {
            if let Some(value) = pair
                .trim()
                .strip_prefix(&format!("{DASHBOARD_TOKEN_COOKIE}="))
                && state.dashboard_token_matches(value.trim())
            {
                return true;
            }
        }
    }
    false
}

/// Split an authority into lowercase host and optional port:
/// `host`, `host:port`, `[::1]:port`. Mirrors the strictness of
/// [`authority_host`] (bracketed form must be IPv6, one port at
/// most) and additionally reports the port.
fn split_authority(authority: &str) -> Option<(String, Option<u16>)> {
    let authority = authority.trim();
    if authority.is_empty() {
        return None;
    }
    if let Some(rest) = authority.strip_prefix('[') {
        let end = rest.find(']')?;
        let after = &rest[end + 1..];
        let port = match after.strip_prefix(':') {
            None if after.is_empty() => None,
            Some(port) if valid_port_suffix(port) => {
                Some(port.parse::<u16>().expect("validated port"))
            }
            _ => return None,
        };
        let host = &rest[..end];
        return host
            .parse::<std::net::IpAddr>()
            .ok()
            .filter(|ip| ip.is_ipv6())
            .map(|_| (host.to_ascii_lowercase(), port));
    }
    let (host, port) = match authority.rsplit_once(':') {
        Some((host, port)) if valid_port_suffix(port) => {
            (host, Some(port.parse::<u16>().expect("validated port")))
        }
        Some(_) => return None,
        None => (authority, None),
    };
    if host.is_empty() || host.contains(':') || host.contains('/') || host.contains('@') {
        return None;
    }
    Some((host.to_ascii_lowercase(), port))
}

/// Lowercase unbracketed host of a configured URL, for
/// comparison against split authorities.
fn config_host(origin: &reqwest::Url) -> Option<String> {
    origin.host_str().map(|host| {
        host.trim_matches(|c| c == '[' || c == ']')
            .to_ascii_lowercase()
    })
}

/// Whether a Host value names the configured origin authority:
/// host case-insensitively with an explicit port matching the
/// origin's effective port (an absent port takes the origin's).
/// A loopback Host never substitutes for a configured host.
fn host_matches_origin(host_value: &str, origin: &reqwest::Url) -> bool {
    let Some((host, port)) = split_authority(host_value) else {
        return false;
    };
    if Some(host) != config_host(origin) {
        return false;
    }
    let effective = origin.port_or_known_default();
    port.or(effective) == effective
}

/// Split an Origin value into lowercase scheme, host, and
/// optional port. Only http(s) origins with a bare authority
/// parse; opaque (`null`) and anything else is invalid.
fn split_origin(origin: &str) -> Option<(String, String, Option<u16>)> {
    let (scheme, authority) = origin.trim().split_once("://")?;
    if !(scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")) {
        return None;
    }
    let (host, port) = split_authority(authority)?;
    Some((scheme.to_ascii_lowercase(), host, port))
}

/// Whether an Origin value is exactly the configured origin:
/// same scheme and authority, effective ports compared.
fn origin_matches_config(origin_value: &str, config: &reqwest::Url) -> bool {
    let Some((scheme, host, port)) = split_origin(origin_value) else {
        return false;
    };
    if scheme != config.scheme() {
        return false;
    }
    if Some(host) != config_host(config) {
        return false;
    }
    let effective = config.port_or_known_default();
    port.or(effective) == effective
}

/// Gated socket upgrade paths still refused: only the kanban
/// live stream. The four chat sockets pass to query-ticket auth
/// in their handlers (D9b leases bind them to the session
/// family); the kanban stream keeps its refusal because no
/// plan-06 task wires its family binding (plan 05 K27 owns the
/// route only), so gated mode can neither scope nor revoke it.
fn gated_refused_socket_path(path: &str) -> bool {
    matches!(path, "/api/plugins/kanban/events")
}

/// Gated chat socket paths: exact `GET` upgrades that proceed
/// from the guard to query-ticket authentication in their
/// handlers, after the Host/Origin/Sec-Fetch checks above.
fn gated_chat_socket_path(path: &str) -> bool {
    matches!(path, "/api/ws" | "/api/pty" | "/api/pub" | "/api/events")
}

/// Gated public static assets: exact handler-backed paths plus
/// loaded files under `/assets/` and `fonts-terminal/`. The SPA
/// shell itself (`/`, `index.html`) is never public.
fn gated_public_asset(path: &str) -> bool {
    let trimmed = path.trim_start_matches('/');
    if matches!(
        trimmed,
        "assets/dashboard.css"
            | "assets/dashboard.js"
            | "assets/dashboard-window.js"
            | "favicon.svg"
            | "favicon.ico"
    ) {
        return true;
    }
    (trimmed.starts_with("assets/") || trimmed.starts_with("fonts-terminal/"))
        && WebAssets::get(trimmed).is_some()
}

/// Dashboard guard state: the runtime handle plus the
/// rotation-dedup window shared by one listener's guard.
#[derive(Clone)]
struct GuardState {
    http: HttpState,
    rotations: crate::dashboard_auth_routes::RotationCache,
}

/// Authorization layer for the dashboard listener (router layer
/// only; handlers are unchanged and direct handler tests never see
/// it):
///
/// 1. Host validation on every request (DNS-rebinding defense):
///    the `Host` header must be present and name a loopback host
///    (`localhost`, `127.0.0.0/8`, `::1`) — 403 otherwise.
/// 2. Browser-write protection on mutating `/api/*` methods
///    (anything but GET/HEAD/OPTIONS): a present `Origin` must be
///    same-origin with `Host`, and `Sec-Fetch-Site: cross-site` or
///    `same-site` refuses outright — 403. The request must then
///    present the dashboard token (cookie from the index response
///    for the SPA, or `Authorization: Bearer` / `X-Hermes-Token`
///    for CLI clients) — 401 without it.
/// 3. The chat websocket/SSE paths (`/api/ws`, `/api/pty`,
///    `/api/pub`, `/api/events`) and the kanban live event stream
///    (`/api/plugins/kanban/events`) are `GET` upgrades, so they ride
///    the read-only exemption above: the same browser checks (2)
///    apply to them before the upgrade, while the credential
///    itself (verified ws-ticket or a `?token=` value matching the
///    dashboard token) is enforced by the chat handlers, which a
///    browser `Authorization` header cannot reach.
/// 4. `GET /api/model/options` (and its kanban plugin twin
///    `GET /api/plugins/kanban/model-options`) requires the
///    dashboard token even though it is a `GET`: it drives outbound
///    provider listing requests, which a tokenless loopback `GET`
///    must not trigger.
///    Other read-only GETs stay open on loopback, like the Python
///    dashboard's loopback mode.
async fn dashboard_guard(
    State(guard): State<GuardState>,
    request: Request,
    next: Next,
) -> Response {
    if guard.http.dashboard_auth().required() {
        return gated_dashboard_guard(&guard, request, next).await;
    }
    ungated_dashboard_guard(&guard.http, request, next).await
}

/// Session cookie names for the renewal path, mirroring the
/// routes' canonicals (which this module cannot import).
const RENEW_ACCESS_COOKIE: &str = "hermes_session_at";
const RENEW_REFRESH_COOKIE: &str = "hermes_session_rt";

/// `Authorization: Bearer` presence, either scheme case. Mirrors
/// the routes' bearer parse for the renew-path skip only: an
/// explicit bearer ends the search in the standard gate.
fn bearer_scheme_present(headers: &HeaderMap) -> bool {
    headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            let value = value.trim();
            value
                .strip_prefix("Bearer ")
                .or_else(|| value.strip_prefix("bearer "))
                .is_some_and(|token| !token.trim().is_empty())
        })
}

/// First-wins session cookie values, mirroring the routes'
/// parse. `None` when no usable Cookie header is present.
fn renew_cookie_values(headers: &HeaderMap) -> Option<(Option<String>, Option<String>)> {
    let mut access = None;
    let mut refresh = None;
    let mut seen = false;
    for value in headers.get_all(axum::http::header::COOKIE) {
        let text = value.to_str().ok()?;
        seen = true;
        for pair in text.split(';') {
            let Some((name, val)) = pair.split_once('=') else {
                continue;
            };
            match name.trim() {
                RENEW_ACCESS_COOKIE if access.is_none() => {
                    access = Some(val.trim().to_owned());
                }
                RENEW_REFRESH_COOKIE if refresh.is_none() => {
                    refresh = Some(val.trim().to_owned());
                }
                _ => {}
            }
        }
    }
    seen.then_some((access, refresh))
}

/// Renewal cookie twin of the routes' session cookie format.
fn renew_session_cookie(name: &str, value: &str, max_age_secs: u64) -> String {
    format!("{name}={value}; HttpOnly; Secure; SameSite=Lax; Path=/; Max-Age={max_age_secs}")
}

/// OAuth browser-cookie renewal through the IdP: stale access
/// plus a refresh routed to an OAuth family renews via
/// `DashboardAuth::renew`. `None` means "not the OAuth cookie
/// path" — the caller falls through to the standard gate.
/// Public routes and assets return before this step, so renewal
/// never runs for them.
async fn browser_oauth_renewal(auth: &DashboardAuth, headers: &HeaderMap) -> Option<GatedIdentity> {
    if bearer_scheme_present(headers) {
        return None;
    }
    let (access, refresh) = renew_cookie_values(headers)?;
    let refresh = refresh?;
    if access.is_some_and(|token| auth.verify(&token, Channel::Browser).is_some()) {
        return None;
    }
    if !auth.is_oauth_refresh(&refresh, Channel::Browser) {
        return None;
    }
    match auth.renew(&refresh, Channel::Browser, None).await {
        Ok(grant) => {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|elapsed| elapsed.as_secs())
                .unwrap_or(0);
            Some(GatedIdentity::Verified(
                VerifiedDashboard {
                    identity: grant.identity.clone(),
                    expires_at: grant.expires_at,
                    family: Some(grant.family.clone()),
                    channel: Some(Channel::Browser),
                },
                vec![
                    renew_session_cookie(
                        RENEW_ACCESS_COOKIE,
                        &grant.access_token,
                        grant.expires_at.saturating_sub(now),
                    ),
                    renew_session_cookie(
                        RENEW_REFRESH_COOKIE,
                        &grant.refresh_token,
                        grant.refresh_expires_at.saturating_sub(now),
                    ),
                ],
            ))
        }
        Err(_) => Some(GatedIdentity::Anonymous),
    }
}

async fn ungated_dashboard_guard(state: &HttpState, request: Request, next: Next) -> Response {
    let headers = request.headers().clone();
    let Some(host_authority) = headers
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned)
    else {
        return guard_refusal(
            StatusCode::FORBIDDEN,
            "missing Host header; the dashboard only serves loopback Host values",
        );
    };
    let Some(host) = authority_host(&host_authority) else {
        return guard_refusal(
            StatusCode::FORBIDDEN,
            "unparseable Host header; the dashboard only serves loopback Host values",
        );
    };
    if !is_loopback_host(&host) {
        return guard_refusal(
            StatusCode::FORBIDDEN,
            "Host header is not a loopback host; refusing (DNS-rebinding defense)",
        );
    }

    let method = request.method().clone();
    let path = request.uri().path().to_owned();
    let mutating_api = path.starts_with("/api/")
        && !matches!(method, Method::GET | Method::HEAD | Method::OPTIONS);
    // Chat websocket/SSE upgrades are GETs that can write (PTY
    // input, pub fan-out), and the kanban event stream carries card
    // data to whoever holds the socket, so the browser checks apply to them
    // before the upgrade even though the credential check itself
    // lives in the chat handlers (verified ticket / matching
    // token query value).
    let websocket_api = matches!(method, Method::GET | Method::HEAD)
        && matches!(
            path.as_str(),
            "/api/ws" | "/api/pty" | "/api/pub" | "/api/events" | "/api/plugins/kanban/events"
        );
    if (mutating_api || websocket_api)
        && let Some(detail) = browser_request_refusal(&headers, Some(&host_authority))
    {
        return guard_refusal(StatusCode::FORBIDDEN, detail);
    }
    if mutating_api && !request_token_matches(state, &headers) {
        return guard_refusal(
            StatusCode::UNAUTHORIZED,
            "missing or invalid dashboard token; \
                 send the hermes_dashboard_token cookie or an Authorization: Bearer token",
        );
    }
    // Model options drives outbound provider requests, so the
    // token is required here even on GET (other GETs stay open
    // on loopback).
    if matches!(
        path.as_str(),
        "/api/model/options" | "/api/plugins/kanban/model-options"
    ) && matches!(method, Method::GET | Method::HEAD)
        && !request_token_matches(state, &headers)
    {
        return guard_refusal(
            StatusCode::UNAUTHORIZED,
            "missing or invalid dashboard token for model options",
        );
    }
    // The toolset catalogue builds the full profile registry
    // (secret-shaped rows, kanban store open), so it is tokened
    // on GET for the same reason; the PUT beside it already is
    // a mutating API.
    if path == "/api/tools/toolsets"
        && matches!(method, Method::GET | Method::HEAD)
        && !request_token_matches(state, &headers)
    {
        return guard_refusal(
            StatusCode::UNAUTHORIZED,
            "missing or invalid dashboard token for toolset catalogue",
        );
    }
    next.run(request).await
}

/// Authorization layer for the gated dashboard listener: every
/// request names the configured origin Host, present Origins
/// match it exactly, and identity is required for everything but
/// the login GETs, loaded assets, the Origin-checked login POST,
/// and the two self-deciding probes (`/api/status`,
/// `/api/auth/me`). Browser cookie writes and password login
/// require the exact Origin; native bearers without cookies may
/// omit it. Forwarding headers are never read. The four chat
/// sockets pass to handler query-ticket auth; only the kanban
/// stream still refuses.
async fn gated_dashboard_guard(guard: &GuardState, request: Request, next: Next) -> Response {
    let auth = guard.http.dashboard_auth();
    let headers = request.headers().clone();
    let method = request.method().clone();
    let path = request.uri().path().to_owned();

    // Exactly one Host: the configured authority, or loopback
    // when no origin is configured (token-only mode).
    let hosts: Vec<_> = headers.get_all(axum::http::header::HOST).iter().collect();
    let host_value = hosts
        .first()
        .filter(|_| hosts.len() == 1)
        .and_then(|value| value.to_str().ok());
    let Some(host_value) = host_value else {
        return guard_refusal(
            StatusCode::FORBIDDEN,
            "missing, duplicate, or invalid Host header",
        );
    };
    match auth.origin() {
        Some(origin) if !host_matches_origin(host_value, origin) => {
            return guard_refusal(
                StatusCode::FORBIDDEN,
                "Host header does not match the configured dashboard origin",
            );
        }
        None if !authority_host(host_value).is_some_and(|host| is_loopback_host(&host)) => {
            return guard_refusal(
                StatusCode::FORBIDDEN,
                "Host header is not a loopback host; refusing (DNS-rebinding defense)",
            );
        }
        _ => {}
    }

    // At most one Origin, valid and exact when an origin is
    // configured. Token-only mode skips Origin checks: no
    // browser session can exist there, so no ambient credential
    // needs them.
    let origins: Vec<_> = headers.get_all(axum::http::header::ORIGIN).iter().collect();
    if origins.len() > 1 {
        return guard_refusal(StatusCode::FORBIDDEN, "duplicate Origin header");
    }
    if let Some(configured) = auth.origin()
        && let Some(present) = origins.first()
        && present
            .to_str()
            .ok()
            .is_none_or(|text| !origin_matches_config(text, configured))
    {
        return guard_refusal(
            StatusCode::FORBIDDEN,
            "Origin header does not match the configured dashboard origin",
        );
    }
    let exact_origin = auth.origin().is_some_and(|configured| {
        origins
            .first()
            .and_then(|value| value.to_str().ok())
            .is_some_and(|text| origin_matches_config(text, configured))
    });

    // Cross-site fetch metadata refuses writes. Top-level GET
    // navigation (login, IdP callback in D7b) stays exempt.
    let write = !matches!(method, Method::GET | Method::HEAD | Method::OPTIONS);
    if write && let Some(site) = headers.get("sec-fetch-site") {
        let refused = site.to_str().ok().is_some_and(|value| {
            let value = value.trim();
            value.eq_ignore_ascii_case("cross-site") || value.eq_ignore_ascii_case("same-site")
        });
        if refused || site.to_str().is_err() {
            return guard_refusal(
                StatusCode::FORBIDDEN,
                "cross-site or same-site Sec-Fetch-Site; refusing dashboard request",
            );
        }
    }

    // The kanban stream stays refused: no family binding wires
    // it (see `gated_refused_socket_path`).
    if matches!(method, Method::GET | Method::HEAD) && gated_refused_socket_path(&path) {
        return guard_refusal(
            StatusCode::FORBIDDEN,
            "kanban event stream is unavailable while dashboard auth is gated",
        );
    }
    // The four chat sockets proceed to query-ticket auth in
    // their handlers: the Host/Origin/Sec-Fetch checks above
    // already ran, and a browser `Authorization` header cannot
    // reach a websocket handshake, so the minted ticket (bound
    // to the session family by a D9b lease) is the credential.
    // `POST /api/auth/ws-ticket` is not passed here: it falls
    // through to the standard verification below (verified →
    // extension inserted → handler; unverified → 401).
    if matches!(method, Method::GET | Method::HEAD) && gated_chat_socket_path(&path) {
        return next.run(request).await;
    }

    // Public routes: the login GETs and loaded static assets.
    if crate::dashboard_auth_routes::is_public(&method, &path) {
        return next.run(request).await;
    }
    if matches!(method, Method::GET | Method::HEAD) && gated_public_asset(&path) {
        return next.run(request).await;
    }

    // Password login passes its exact-Origin check only.
    if method == Method::POST && path == "/auth/password-login" {
        if exact_origin {
            return next.run(request).await;
        }
        return guard_refusal(
            StatusCode::FORBIDDEN,
            "password login requires the configured Origin",
        );
    }

    // Logout admits bearer sessions, else the exact-Origin
    // path so an expired access cookie still reaches the
    // handler beside a live refresh cookie. The guard never
    // rotates here: the handler revokes through the cookies.
    if method == Method::POST && path == "/auth/logout" {
        if let Some(verified) = crate::dashboard_auth_routes::verify_gated_bearer(auth, &headers) {
            let mut request = request;
            request.extensions_mut().insert(verified);
            return next.run(request).await;
        }
        if exact_origin {
            return next.run(request).await;
        }
        return guard_refusal(
            StatusCode::FORBIDDEN,
            "logout requires the configured Origin",
        );
    }

    // One verification: OAuth browser cookies renew through
    // the IdP; everything else takes the standard gate
    // (provisioned bearer, native ledger bearer, then browser
    // cookies with rotation).
    let identity = match browser_oauth_renewal(auth, &headers).await {
        Some(identity) => identity,
        None => {
            crate::dashboard_auth_routes::verify_gated_request(auth, &headers, &guard.rotations)
        }
    };

    // Cookie writes require the exact Origin even when verified.
    if write && crate::dashboard_auth_routes::has_session_cookies(&headers) && !exact_origin {
        return guard_refusal(
            StatusCode::FORBIDDEN,
            "cookie requests require the configured Origin",
        );
    }

    // Verified requests attach identity, plus any rotation
    // replacements (set only, never cleared).
    if let crate::dashboard_auth_routes::GatedIdentity::Verified(verified, cookies) = identity {
        let mut request = request;
        request.extensions_mut().insert(verified);
        let mut response = next.run(request).await;
        for cookie in &cookies {
            response.headers_mut().append(
                axum::http::header::SET_COOKIE,
                axum::http::HeaderValue::from_str(cookie).expect("ascii rotation cookie"),
            );
        }
        return response;
    }

    // Status and the identity probe decide for themselves.
    if matches!(method, Method::GET | Method::HEAD)
        && (path == "/api/status" || path == "/api/auth/me")
    {
        return next.run(request).await;
    }

    // Protected HTML navigates to login; anything else 401s.
    if matches!(method, Method::GET | Method::HEAD)
        && !path.starts_with("/api/")
        && path != "/health"
    {
        let target = request
            .uri()
            .path_and_query()
            .map(|query| query.as_str())
            .unwrap_or("/");
        return crate::dashboard_auth_routes::login_redirect(target);
    }
    crate::dashboard_auth_routes::gated_unauthorized()
}

/// Router for the dashboard listener.
pub fn dashboard_router(state: HttpState) -> Router {
    Router::new()
        .route("/assets/dashboard.css", get(dashboard_css))
        .route("/assets/dashboard.js", get(dashboard_js))
        .route("/assets/dashboard-window.js", get(dashboard_window_js))
        .route("/favicon.svg", get(dashboard_favicon))
        .route("/favicon.ico", get(dashboard_favicon))
        .route("/health", get(dashboard_health))
        .route("/api/health", get(dashboard_health))
        .merge(crate::dashboard_auth_routes::routes())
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
        .merge(crate::dashboard_api_kanban::routes())
        .fallback(dashboard_spa)
        .with_state(state.clone())
        .layer(middleware::from_fn_with_state(
            GuardState {
                http: state,
                rotations: crate::dashboard_auth_routes::RotationCache::new(),
            },
            dashboard_guard,
        ))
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

    fn webhook(platform: &str, profile: &str) -> Webhook {
        let path = format!("/webhooks/{platform}/{profile}");
        let says = profile.to_owned();
        Webhook {
            platform: platform.to_owned(),
            profile: profile.to_owned(),
            router: Router::new()
                .route(&path, axum::routing::post(|| async move { says }))
                .route("/api/status", get(|| async { "borrowed" }))
                .fallback(|| async { "catch-all" }),
        }
    }

    #[tokio::test]
    async fn webhooks_open_their_literal_route_until_the_daemon_stops() {
        let (stop, closing) = crate::shutdown_pair();
        let hooks = vec![webhook("telegram", "default"), webhook("telegram", "work")];
        let hooks = webhook_router(hooks, closing).expect("two routes");
        let gateway = gateway_router_with_api_server(test_state(), None).merge(hooks);
        let base = serve_on_ephemeral(gateway).await;
        let client = reqwest::Client::new();
        let send = |method: reqwest::Method, path: &str| {
            let request = client.request(method, format!("{base}{path}"));
            async move {
                let answer = request.send().await.expect("an answer");
                (answer.status().as_u16(), answer.text().await.expect("text"))
            }
        };
        use reqwest::Method;

        for profile in ["default", "work"] {
            let path = format!("/webhooks/telegram/{profile}");
            let taken = send(Method::POST, &path).await;
            assert_eq!(taken, (200, profile.to_owned()));
            assert_eq!(send(Method::GET, &path).await.0, 405);
        }
        for path in ["/webhooks/telegram/other", "/webhooks/telegram", "/other"] {
            let (status, body) = send(Method::POST, path).await;
            assert_eq!(status, 404, "{path}");
            assert!(body.contains("not_found"), "{path}: {body}");
        }
        let (status, body) = send(Method::GET, "/api/status").await;
        assert!(status == 200 && body != "borrowed", "{body}");

        stop.send_replace(true);
        let refused = send(Method::POST, "/webhooks/telegram/default").await;
        assert_eq!(refused, (503, r#"{"ok":false}"#.to_owned()));
        assert_eq!(send(Method::GET, "/health").await.0, 200);
    }

    #[test]
    fn webhooks_are_refused_before_axum_would_panic() {
        let refusal = |hooks| {
            let (_stop, closing) = crate::shutdown_pair();
            webhook_router(hooks, closing).err()
        };
        let twice = vec![webhook("telegram", "work"), webhook("telegram", "work")];
        assert_eq!(refusal(twice), Some(ERR_DUPLICATE_WEBHOOK));
        for (platform, profile) in [("telegram", ""), ("{*any}", "x"), ("a", "b/c")] {
            let hook = Webhook {
                platform: platform.to_owned(),
                profile: profile.to_owned(),
                router: Router::new(),
            };
            assert_eq!(refusal(vec![hook]), Some(ERR_WEBHOOK_SEGMENT));
        }
        assert_eq!(refusal(Vec::new()), None);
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

    /// W2 launch control: the SPA shell loads the deferred
    /// window script exactly once in both off and gated modes.
    #[tokio::test]
    async fn dashboard_index_loads_window_control() {
        const TAG: &str = r#"<script src="/assets/dashboard-window.js" defer></script>"#;
        let off = test_state();
        let (_dir, gated) = gated_state(GATED_BASIC_YAML);
        for state in [off, gated] {
            let response = dashboard_index_response(&state);
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
                .await
                .expect("index body reads");
            let body = String::from_utf8_lossy(&bytes);
            assert!(
                body.contains(TAG),
                "deferred window script tag: {}",
                body.chars().take(400).collect::<String>()
            );
            assert_eq!(
                body.matches("/assets/dashboard-window.js").count(),
                1,
                "exactly one window script reference"
            );
        }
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
        assert_eq!(health["version"], include_str!("../../../VERSION").trim());

        let alias: serde_json::Value = client
            .get(format!("{base}/api/health"))
            .send()
            .await
            .expect("alias ok")
            .json()
            .await
            .expect("alias json");
        assert_eq!(alias["status"], "ok");
        assert_eq!(alias["version"], include_str!("../../../VERSION").trim());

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
        assert_eq!(status["version"], include_str!("../../../VERSION").trim());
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

        let resp = client
            .get(format!("{base}/health"))
            .send()
            .await
            .expect("health ok");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let health: serde_json::Value = resp.json().await.expect("health json");
        assert_eq!(health["status"], "ok");
        assert_eq!(health["platform"], "hermes-agent");
        assert_eq!(health["version"], include_str!("../../../VERSION").trim());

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
        assert_eq!(detailed["version"], include_str!("../../../VERSION").trim());
    }

    #[tokio::test]
    async fn dashboard_health_reports_repository_version() {
        let base = serve_on_ephemeral(dashboard_router(test_state())).await;
        let client = reqwest::Client::new();

        let resp = client
            .get(format!("{base}/health"))
            .send()
            .await
            .expect("health ok");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let health: serde_json::Value = resp.json().await.expect("health json");
        assert_eq!(health["status"], "ok");
        assert_eq!(health["platform"], "hermes-dashboard");
        assert_eq!(health["version"], include_str!("../../../VERSION").trim());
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

    #[test]
    fn host_parsing_accepts_loopback_forms_only() {
        for (authority, expected_host) in [
            ("127.0.0.1:9131", Some("127.0.0.1")),
            ("127.0.0.2:9131", Some("127.0.0.2")),
            ("localhost:9131", Some("localhost")),
            ("LOCALHOST", Some("localhost")),
            ("[::1]:9131", Some("::1")),
            ("evil.example:9131", Some("evil.example")),
            ("0.0.0.0:9131", Some("0.0.0.0")),
            ("", None),
            ("[::1", None),
            ("user@127.0.0.1:9131", None),
            // Malformed authorities: empty or out-of-range ports
            // and bracketed IPv4 are not loopback authorities.
            ("[::1]:", None),
            ("[::1]:99999", None),
            ("[127.0.0.1]:9131", None),
            ("127.0.0.1:", None),
            ("127.0.0.1:99999", None),
            ("127.0.0.1:9131x", None),
            ("[::1]:9131", Some("::1")),
        ] {
            assert_eq!(
                authority_host(authority),
                expected_host.map(str::to_owned),
                "{authority}"
            );
        }
        for (host, expected) in [
            ("127.0.0.1", true),
            ("127.0.0.2", true),
            ("::1", true),
            ("localhost", true),
            ("localhost.", true),
            ("evil.example", false),
            ("0.0.0.0", false),
            ("192.0.2.1", false),
            ("::", false),
        ] {
            assert_eq!(is_loopback_host(host), expected, "{host}");
        }
        assert!(origin_matches_host(
            "http://127.0.0.1:9131",
            "127.0.0.1:9131"
        ));
        assert!(origin_matches_host(
            "http://LOCALHOST:9131",
            "localhost:9131"
        ));
        assert!(!origin_matches_host(
            "http://evil.example",
            "127.0.0.1:9131"
        ));
        assert!(!origin_matches_host("null", "127.0.0.1:9131"));
        assert!(!origin_matches_host(
            "http://127.0.0.1:9131",
            "127.0.0.1:9999"
        ));
        // Scheme must be http/https; userinfo never matches.
        assert!(origin_matches_host(
            "https://127.0.0.1:9131",
            "127.0.0.1:9131"
        ));
        assert!(!origin_matches_host(
            "ftp://127.0.0.1:9131",
            "127.0.0.1:9131"
        ));
        assert!(!origin_matches_host(
            "http://user@127.0.0.1:9131",
            "127.0.0.1:9131"
        ));
        assert!(!origin_matches_host(
            "ws://127.0.0.1:9131",
            "127.0.0.1:9131"
        ));
    }

    /// Minimal cron turn port for HTTP trigger tests: real prompt
    /// scan, fixed output (mirrors the dashboard_api fake).
    struct HttpFakePort;

    #[async_trait::async_trait]
    impl hermes_cron::CronTurnPort for HttpFakePort {
        async fn preflight(&self, _home: &std::path::Path) -> Result<(), String> {
            Ok(())
        }

        async fn assemble(
            &self,
            _home: &std::path::Path,
            job: &hermes_cron::Job,
            extra_prompt: Option<&str>,
        ) -> Result<String, String> {
            let mut assembled = job.payload.clone();
            if let Some(extra) = extra_prompt
                && !extra.trim().is_empty()
            {
                assembled.push_str(&format!("\n\n## Run Context\n{extra}"));
            }
            hermes_cron::scan_assembled_cron_prompt(&assembled, !job.skills.is_empty())
        }

        async fn run_turn(
            &self,
            _home: &std::path::Path,
            _session_id: &str,
            _prompt: &str,
        ) -> Result<String, String> {
            Ok("manual ran".to_owned())
        }
    }

    /// Send one raw HTTP request over TCP and return the status
    /// line (for Host-header cases reqwest cannot express).
    async fn raw_status_line(addr: &str, request: &str) -> String {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let mut stream = tokio::net::TcpStream::connect(addr)
            .await
            .expect("raw connect");
        stream
            .write_all(request.as_bytes())
            .await
            .expect("raw write");
        let mut buf = Vec::new();
        let _ = tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut buf)).await;
        let text = String::from_utf8_lossy(&buf).into_owned();
        text.lines().next().unwrap_or("").to_owned()
    }

    #[tokio::test]
    async fn dashboard_mutating_routes_require_token_and_loopback_host() {
        let dir = tempfile::tempdir().expect("tempdir home");
        let state = Arc::new(RuntimeState::new(31337, dir.path().to_path_buf()));
        state.set_cron_turn_port(Arc::new(HttpFakePort));
        let job_id = {
            let store = hermes_cron::CronStore::open(&dir.path().join("cron.db")).expect("store");
            let input = hermes_cron::NewJob::prompt(
                hermes_cron::Schedule::interval(30).expect("interval"),
                "ping",
            );
            store
                .create_job(&input, &jiff::ZonedDateTime::now())
                .expect("seed job")
                .id
        };
        let base = serve_on_ephemeral(dashboard_router(state.clone())).await;
        let addr = base.strip_prefix("http://").expect("base authority");
        let token = state.dashboard_session_token().to_owned();
        let cookie = format!("{DASHBOARD_TOKEN_COOKIE}={token}");
        let trigger_url = format!("{base}/api/cron/jobs/{job_id}/trigger");
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .expect("client");

        // Read-only GET stays open on loopback without a token.
        let resp = client
            .get(format!("{base}/api/status"))
            .send()
            .await
            .expect("GET status transport");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);

        // The index response issues the HttpOnly SameSite cookie.
        let resp = client
            .get(format!("{base}/"))
            .send()
            .await
            .expect("GET / transport");
        let set_cookie = resp
            .headers()
            .get("set-cookie")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_owned();
        assert!(
            set_cookie.contains(&cookie)
                && set_cookie.contains("HttpOnly")
                && set_cookie.contains("SameSite=Strict"),
            "index sets token cookie: {set_cookie}"
        );

        // Mutating trigger with no token at all: 401 at the guard.
        let resp = client
            .post(&trigger_url)
            .body("{}")
            .send()
            .await
            .expect("trigger without token transport");
        assert_eq!(resp.status(), reqwest::StatusCode::UNAUTHORIZED);
        let body: serde_json::Value = resp.json().await.expect("401 json");
        assert_eq!(body["error"], "unauthorized");

        // Wrong token: still 401.
        let resp = client
            .post(&trigger_url)
            .bearer_auth("not-the-token")
            .body("{}")
            .send()
            .await
            .expect("trigger wrong token transport");
        assert_eq!(resp.status(), reqwest::StatusCode::UNAUTHORIZED);

        // Cookie + same-origin Origin: reaches the handler and runs.
        let resp = client
            .post(&trigger_url)
            .header("cookie", &cookie)
            .header("origin", format!("http://{addr}"))
            .body("{}")
            .send()
            .await
            .expect("trigger with cookie transport");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let body: serde_json::Value = resp.json().await.expect("trigger json");
        assert_eq!(body["executed"], true, "cookie trigger executed: {body}");
        assert_eq!(body["success"], true);

        // Bearer and X-Hermes-Token headers authorize too.
        for resp in [
            client
                .post(format!("{base}/api/auth/ws-ticket"))
                .bearer_auth(&token)
                .send()
                .await
                .expect("ws-ticket bearer transport"),
            client
                .post(format!("{base}/api/auth/ws-ticket"))
                .header("x-hermes-token", &token)
                .send()
                .await
                .expect("ws-ticket header transport"),
        ] {
            assert_eq!(resp.status(), reqwest::StatusCode::OK);
        }

        // Cross-origin Origin refuses 403 even with a valid cookie.
        let resp = client
            .post(&trigger_url)
            .header("cookie", &cookie)
            .header("origin", "http://evil.example")
            .body("{}")
            .send()
            .await
            .expect("cross-origin trigger transport");
        assert_eq!(resp.status(), reqwest::StatusCode::FORBIDDEN);

        // Cross-site fetch metadata refuses 403 likewise.
        let resp = client
            .post(&trigger_url)
            .header("cookie", &cookie)
            .header("sec-fetch-site", "cross-site")
            .body("{}")
            .send()
            .await
            .expect("cross-site trigger transport");
        assert_eq!(resp.status(), reqwest::StatusCode::FORBIDDEN);

        // Same-site fetch metadata refuses on mutating requests too.
        let resp = client
            .post(&trigger_url)
            .header("cookie", &cookie)
            .header("sec-fetch-site", "same-site")
            .body("{}")
            .send()
            .await
            .expect("same-site trigger transport");
        assert_eq!(resp.status(), reqwest::StatusCode::FORBIDDEN);

        // A non-http(s) Origin scheme refuses even with matching
        // authority and a valid cookie.
        let resp = client
            .post(&trigger_url)
            .header("cookie", &cookie)
            .header("origin", format!("ftp://{addr}"))
            .body("{}")
            .send()
            .await
            .expect("ftp-origin trigger transport");
        assert_eq!(resp.status(), reqwest::StatusCode::FORBIDDEN);

        // Bad Host (raw request): 403 DNS-rebinding defense.
        let status_line = raw_status_line(
            addr,
            &format!(
                "POST /api/cron/jobs/{job_id}/trigger HTTP/1.1\r\n\
                 Host: evil.example\r\nCookie: {cookie}\r\n\
                 Content-Length: 2\r\nConnection: close\r\n\r\n{{}}"
            ),
        )
        .await;
        assert!(
            status_line.contains(" 403 "),
            "bad Host refused: {status_line}"
        );

        // Missing Host (HTTP/1.0 raw request): 403.
        let status_line = raw_status_line(
            addr,
            "GET /api/status HTTP/1.0\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(
            status_line.contains(" 403 "),
            "missing Host refused: {status_line}"
        );
    }

    /// Regression (H2 dashboard part + C1 guard): `GET
    /// /api/model/options` requires the dashboard token (it drives
    /// outbound provider listing), and a cross-origin websocket
    /// upgrade to `/api/pty` is refused at the guard before the
    /// handler upgrades.
    #[tokio::test]
    async fn dashboard_model_options_get_requires_token_and_ws_upgrade_browser_checks() {
        let dir = tempfile::tempdir().expect("tempdir home");
        let state = Arc::new(RuntimeState::new(31337, dir.path().to_path_buf()));
        let base = serve_on_ephemeral(dashboard_router(state.clone())).await;
        let addr = base.strip_prefix("http://").expect("base authority");
        let token = state.dashboard_session_token().to_owned();
        let cookie = format!("{DASHBOARD_TOKEN_COOKIE}={token}");
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(60))
            .build()
            .expect("client");

        // Tokenless model-options GET: 401 at the guard, before any
        // outbound listing request can be driven.
        let resp = client
            .get(format!("{base}/api/model/options"))
            .send()
            .await
            .expect("model options without token transport");
        assert_eq!(resp.status(), reqwest::StatusCode::UNAUTHORIZED);

        // Wrong token: still 401.
        let resp = client
            .get(format!("{base}/api/model/options"))
            .bearer_auth("not-the-token")
            .send()
            .await
            .expect("model options wrong token transport");
        assert_eq!(resp.status(), reqwest::StatusCode::UNAUTHORIZED);

        // Valid cookie: reaches the handler.
        let resp = client
            .get(format!("{base}/api/model/options"))
            .header("cookie", &cookie)
            .send()
            .await
            .expect("model options with cookie transport");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);

        // Other read-only GETs stay open without a token.
        let resp = client
            .get(format!("{base}/api/status"))
            .send()
            .await
            .expect("status without token transport");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);

        // Cross-origin websocket upgrade: 403 at the guard (raw
        // request, since reqwest cannot send upgrade headers).
        let status_line = raw_status_line(
            addr,
            &format!(
                "GET /api/pty?token=wrong-token-value HTTP/1.1\r\n\
                 Host: {addr}\r\n\
                 Upgrade: websocket\r\n\
                 Connection: close\r\n\
                 Origin: http://evil.example\r\n\
                 Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
                 Sec-WebSocket-Version: 13\r\n\
                 Content-Length: 0\r\n\r\n"
            ),
        )
        .await;
        assert!(
            status_line.contains(" 403 "),
            "cross-origin WS upgrade refused at guard: {status_line}"
        );
    }

    /// K01: the kanban plugin root is mounted under the dashboard
    /// guard. The preferences GET serves the four documented keys
    /// with their defaults when the profile has no
    /// `dashboard.kanban` section; a non-loopback Host is refused
    /// (403); a tokenless write to a kanban path is refused (401);
    /// and the kanban model-options GET carries the same token rule
    /// as `/api/model/options`.
    #[tokio::test]
    async fn kanban_preferences_under_dashboard_guard() {
        let dir = tempfile::tempdir().expect("tempdir home");
        let state = Arc::new(RuntimeState::new(31337, dir.path().to_path_buf()));
        let base = serve_on_ephemeral(dashboard_router(state.clone())).await;
        let addr = base.strip_prefix("http://").expect("base authority");
        let token = state.dashboard_session_token().to_owned();
        let cookie = format!("{DASHBOARD_TOKEN_COOKIE}={token}");
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(10))
            .build()
            .expect("client");
        let config_url = format!("{base}/api/plugins/kanban/config");

        // Default preferences: read-only GET, open on loopback.
        let resp = client
            .get(&config_url)
            .send()
            .await
            .expect("kanban config transport");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let body: serde_json::Value = resp.json().await.expect("kanban config json");
        assert_eq!(
            body,
            serde_json::json!({
                "default_tenant": "",
                "lane_by_profile": true,
                "include_archived_by_default": false,
                "render_markdown": true,
            })
        );

        // Non-loopback Host: 403 before the handler (raw request).
        let status_line = raw_status_line(
            addr,
            "GET /api/plugins/kanban/config HTTP/1.1\r\n\
             Host: outside.test\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(
            status_line.contains(" 403 "),
            "outside Host refused: {status_line}"
        );

        // Tokenless write to a kanban path: 401 at the guard.
        let resp = client
            .post(&config_url)
            .body("{}")
            .send()
            .await
            .expect("tokenless kanban POST transport");
        assert_eq!(resp.status(), reqwest::StatusCode::UNAUTHORIZED);
        let body: serde_json::Value = resp.json().await.expect("401 json");
        assert_eq!(body["error"], "unauthorized");

        // Kanban model options drives provider listing like the
        // core model-options route: tokenless GET is refused...
        let resp = client
            .get(format!("{base}/api/plugins/kanban/model-options"))
            .send()
            .await
            .expect("tokenless kanban model options transport");
        assert_eq!(resp.status(), reqwest::StatusCode::UNAUTHORIZED);

        // ...and a tokened GET passes the guard.
        let resp = client
            .get(format!("{base}/api/plugins/kanban/model-options"))
            .header("cookie", &cookie)
            .send()
            .await
            .expect("tokened kanban model options transport");
        assert_ne!(resp.status(), reqwest::StatusCode::UNAUTHORIZED);
    }

    // ---- gated dashboard (D5) ----

    const GATED_BASIC_YAML: &str = "dashboard:\n  public_url: https://dash.example.com\n  basic_auth:\n    username: op\n    password: s3cret!\n";
    const GATED_NOUS_YAML: &str = "dashboard:\n  public_url: https://dash.example.com\n  oauth:\n    client_id: agent:inst-7\n";
    const GATED_TOKEN: &str = "provisioned-bearer-token-0123456789abcdef";
    const GATED_HOST: &str = "dash.example.com";
    const GATED_ORIGIN: &str = "https://dash.example.com";

    fn gated_state(auth_yaml: &str) -> (tempfile::TempDir, HttpState) {
        gated_state_with_env(auth_yaml, std::collections::HashMap::new())
    }

    fn gated_state_with_env(
        auth_yaml: &str,
        env: std::collections::HashMap<String, String>,
    ) -> (tempfile::TempDir, HttpState) {
        let dir = tempfile::tempdir().expect("tempdir home");
        std::fs::write(dir.path().join("config.yaml"), auth_yaml).expect("write config");
        let auth = crate::dashboard_auth::load_with_env(dir.path(), &env).expect("auth loads");
        let state =
            Arc::new(RuntimeState::new(31337, dir.path().to_path_buf()).with_dashboard_auth(auth));
        (dir, state)
    }

    /// Basic plus a provisioned bearer (env literal): the token
    /// is env-only, YAML carries just the on/off flag.
    fn gated_basic_token_state() -> (tempfile::TempDir, HttpState) {
        gated_state_with_env(
            GATED_BASIC_YAML,
            std::collections::HashMap::from([(
                "HERMES_DASHBOARD_SESSION_TOKEN".to_owned(),
                GATED_TOKEN.to_owned(),
            )]),
        )
    }

    /// One parsed raw HTTP response: status, multi-value headers
    /// by lowercase name, and the body text.
    struct RawResponse {
        status: u16,
        headers: std::collections::HashMap<String, Vec<String>>,
        body: String,
    }

    impl RawResponse {
        fn header(&self, name: &str) -> Vec<String> {
            self.headers.get(name).cloned().unwrap_or_default()
        }

        fn json(&self) -> serde_json::Value {
            serde_json::from_str(&self.body).expect("json body")
        }
    }

    fn parse_raw_response(text: &str) -> RawResponse {
        let (head, body) = text.split_once("\r\n\r\n").unwrap_or((text, ""));
        let mut lines = head.split("\r\n");
        let status_line = lines.next().unwrap_or("");
        let status = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse::<u16>().ok())
            .expect("status code");
        let mut headers = std::collections::HashMap::new();
        for line in lines {
            let Some((name, value)) = line.split_once(':') else {
                continue;
            };
            headers
                .entry(name.trim().to_ascii_lowercase())
                .or_insert_with(Vec::new)
                .push(value.trim().to_owned());
        }
        RawResponse {
            status,
            headers,
            body: body.to_owned(),
        }
    }

    /// Build one raw HTTP/1.1 request with an explicit Host.
    fn raw_request(
        method: &str,
        path: &str,
        host: &str,
        headers: &[(&str, &str)],
        body: &str,
    ) -> String {
        let mut request = format!("{method} {path} HTTP/1.1\r\nHost: {host}\r\n");
        for (name, value) in headers {
            request.push_str(&format!("{name}: {value}\r\n"));
        }
        if !body.is_empty() {
            request.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        request.push_str("Connection: close\r\n\r\n");
        request.push_str(body);
        request
    }

    async fn raw_exchange(addr: &str, request: &str) -> RawResponse {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let mut stream = tokio::net::TcpStream::connect(addr)
            .await
            .expect("raw connect");
        stream
            .write_all(request.as_bytes())
            .await
            .expect("raw write");
        let mut buf = Vec::new();
        let _ = tokio::time::timeout(Duration::from_secs(10), stream.read_to_end(&mut buf)).await;
        parse_raw_response(&String::from_utf8_lossy(&buf))
    }

    fn cookie_header(set_cookies: &[String]) -> String {
        set_cookies
            .iter()
            .map(|cookie| cookie.split(';').next().expect("pair").to_owned())
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// Password login over raw transport with an explicit Host
    /// and optional Origin (the ephemeral loopback transport
    /// carries the public HTTPS Host/Origin instead of TLS).
    async fn raw_login(
        addr: &str,
        host: &str,
        origin: Option<&str>,
        username: &str,
        password: &str,
    ) -> RawResponse {
        let mut headers = vec![("Content-Type", "application/json")];
        if let Some(origin) = origin {
            headers.push(("Origin", origin));
        }
        let body = serde_json::json!({
            "provider": "basic",
            "username": username,
            "password": password,
        })
        .to_string();
        raw_exchange(
            addr,
            &raw_request("POST", "/auth/password-login", host, &headers, &body),
        )
        .await
    }

    #[test]
    fn gated_host_and_origin_match_is_exact() {
        let origin: reqwest::Url = "https://dash.example.com".parse().expect("origin");
        for host in [
            "dash.example.com",
            "dash.example.com:443",
            "DASH.EXAMPLE.COM",
            " dash.example.com ",
        ] {
            assert!(host_matches_origin(host, &origin), "{host}");
        }
        for host in [
            "evil.example",
            "dash.example.com:8443",
            "dash.example.com:0",
            "localhost",
            "127.0.0.1",
            "dash.example.com.evil.example",
            "[::1]",
            "dash.example.com:443:443",
            "",
            "dash.example.com/bad",
        ] {
            assert!(!host_matches_origin(host, &origin), "{host}");
        }
        let v6: reqwest::Url = "https://[::1]:8443".parse().expect("v6 origin");
        assert!(host_matches_origin("[::1]:8443", &v6));
        assert!(host_matches_origin("[::1]", &v6));
        assert!(!host_matches_origin("[::1]:443", &v6));
        assert!(!host_matches_origin("::1", &v6));

        for good in [
            "https://dash.example.com",
            "https://dash.example.com:443",
            "HTTPS://DASH.EXAMPLE.COM",
        ] {
            assert!(origin_matches_config(good, &origin), "{good}");
        }
        for bad in [
            "http://dash.example.com",
            "https://evil.example",
            "https://dash.example.com:8443",
            "https://dash.example.com/",
            "null",
            "not a url",
            "ftp://dash.example.com",
            "",
        ] {
            assert!(!origin_matches_config(bad, &origin), "{bad}");
        }
    }

    #[tokio::test]
    async fn public_dashboard_requires_login_for_every_data_route() {
        let (_dir, state) = gated_state(GATED_BASIC_YAML);
        let base = serve_on_ephemeral(dashboard_router(state.clone())).await;
        let addr = base.strip_prefix("http://").expect("base authority");
        let legacy = state.dashboard_session_token().to_owned();

        // Data reads, fallback, plugins, and a mutation: 401 with
        // the correct Host and the pinned shape.
        for (method, path, body) in [
            ("GET", "/api/config", ""),
            ("GET", "/api/does-not-exist", ""),
            ("GET", "/api/plugins/kanban/model-options", ""),
            ("PUT", "/api/config", "{}"),
            ("GET", "/health", ""),
            ("GET", "/api/health", ""),
        ] {
            let response =
                raw_exchange(addr, &raw_request(method, path, GATED_HOST, &[], body)).await;
            assert_eq!(response.status, 401, "{method} {path}");
            assert_eq!(
                response.json(),
                serde_json::json!({"error": "unauthorized", "Detail": "Unauthorized"}),
                "{method} {path}"
            );
        }

        // D9b: the four chat sockets pass the guard to handler
        // query-ticket auth — a handshake without a ticket is the
        // handler's 401, not the guard's 403.
        let upgrade = [
            ("Upgrade", "websocket"),
            ("Connection", "Upgrade"),
            ("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ=="),
            ("Sec-WebSocket-Version", "13"),
        ];
        for path in ["/api/ws", "/api/pty", "/api/pub", "/api/events"] {
            let response =
                raw_exchange(addr, &raw_request("GET", path, GATED_HOST, &upgrade, "")).await;
            assert_eq!(response.status, 401, "{path}");
        }
        // Only the kanban stream still refuses.
        let response = raw_exchange(
            addr,
            &raw_request("GET", "/api/plugins/kanban/events", GATED_HOST, &[], ""),
        )
        .await;
        assert_eq!(response.status, 403);
        // The ticket mint takes the standard gate now: 401
        // without auth, in the pinned shape.
        let response = raw_exchange(
            addr,
            &raw_request("POST", "/api/auth/ws-ticket", GATED_HOST, &[], ""),
        )
        .await;
        assert_eq!(response.status, 401);
        assert_eq!(
            response.json(),
            serde_json::json!({"error": "unauthorized", "Detail": "Unauthorized"}),
        );

        // Protected HTML navigation 302s to the login page.
        let response = raw_exchange(addr, &raw_request("GET", "/", GATED_HOST, &[], "")).await;
        assert_eq!(response.status, 302);
        assert_eq!(
            response.header("location"),
            vec!["/login?next=%2F".to_owned()]
        );

        // Untrusted Host: 403, and forged forwarding headers
        // change nothing.
        let response = raw_exchange(
            addr,
            &raw_request("GET", "/api/config", "evil.example", &[], ""),
        )
        .await;
        assert_eq!(response.status, 403);
        let response = raw_exchange(
            addr,
            &raw_request(
                "GET",
                "/api/config",
                "evil.example",
                &[
                    ("X-Forwarded-Host", GATED_HOST),
                    ("X-Forwarded-Proto", "https"),
                    ("X-Forwarded-Prefix", "/"),
                ],
                "",
            ),
        )
        .await;
        assert_eq!(response.status, 403);

        // Legacy credentials grant no access in gated mode.
        for headers in [
            vec![("Authorization", format!("Bearer {legacy}"))],
            vec![("X-Hermes-Token", legacy.clone())],
            vec![("Cookie", format!("{DASHBOARD_TOKEN_COOKIE}={legacy}"))],
        ] {
            let borrowed: Vec<(&str, &str)> = headers
                .iter()
                .map(|(name, value)| (*name, value.as_str()))
                .collect();
            let response = raw_exchange(
                addr,
                &raw_request("GET", "/api/config", GATED_HOST, &borrowed, ""),
            )
            .await;
            assert_eq!(response.status, 401, "{borrowed:?}");
        }
        let response = raw_exchange(
            addr,
            &raw_request(
                "GET",
                &format!("/api/config?token={legacy}"),
                GATED_HOST,
                &[],
                "",
            ),
        )
        .await;
        assert_eq!(response.status, 401);

        // Anonymous status carries discovery metadata only, even
        // with a profile query.
        for path in ["/api/status", "/api/status?profile=default"] {
            let response = raw_exchange(addr, &raw_request("GET", path, GATED_HOST, &[], "")).await;
            assert_eq!(response.status, 200, "{path}");
            let body = response.json();
            let mut keys: Vec<&str> = body
                .as_object()
                .expect("object")
                .keys()
                .map(String::as_str)
                .collect();
            keys.sort_unstable();
            assert_eq!(
                keys,
                ["auth_flows", "auth_providers", "auth_required", "version"],
                "{path}"
            );
            assert_eq!(body["auth_required"], true);
            assert_eq!(body["auth_providers"], serde_json::json!(["basic"]));
            assert_eq!(
                body["auth_flows"],
                serde_json::json!(["cookie", "native_pkce"])
            );
        }

        // The identity probe refuses anonymously with its own shape.
        let response = raw_exchange(
            addr,
            &raw_request("GET", "/api/auth/me", GATED_HOST, &[], ""),
        )
        .await;
        assert_eq!(response.status, 401);
        assert_eq!(
            response.json(),
            serde_json::json!({"detail": "Unauthorized"})
        );

        // Public login routes stay open.
        for path in [
            "/login",
            "/api/auth/providers",
            "/auth/login?provider=basic",
        ] {
            let response = raw_exchange(addr, &raw_request("GET", path, GATED_HOST, &[], "")).await;
            assert!(
                response.status == 200 || response.status == 302,
                "{path}: {}",
                response.status
            );
        }
    }

    #[tokio::test]
    async fn public_dashboard_origin_is_exact() {
        let (_dir, state) = gated_basic_token_state();
        let base = serve_on_ephemeral(dashboard_router(state)).await;
        let addr = base.strip_prefix("http://").expect("base authority");

        // Password login without an exact Origin refuses.
        let denied = raw_login(addr, GATED_HOST, None, "op", "s3cret!").await;
        assert_eq!(denied.status, 403);
        let denied = raw_login(
            addr,
            GATED_HOST,
            Some("http://evil.example"),
            "op",
            "s3cret!",
        )
        .await;
        assert_eq!(denied.status, 403);

        // Foreign, malformed, and doubled Origins refuse everywhere.
        for origins in [
            vec!["http://evil.example"],
            vec!["null"],
            vec!["not a url"],
            vec![GATED_ORIGIN, GATED_ORIGIN],
        ] {
            let headers: Vec<(&str, &str)> =
                origins.iter().map(|origin| ("Origin", *origin)).collect();
            let response = raw_exchange(
                addr,
                &raw_request("GET", "/api/config", GATED_HOST, &headers, ""),
            )
            .await;
            assert_eq!(response.status, 403, "{origins:?}");
        }

        // Cross-site fetch metadata refuses writes, not reads
        // (reads still need identity: 401, not 403).
        let response = raw_exchange(
            addr,
            &raw_request(
                "PUT",
                "/api/config",
                GATED_HOST,
                &[("Sec-Fetch-Site", "cross-site")],
                "{}",
            ),
        )
        .await;
        assert_eq!(response.status, 403);
        let response = raw_exchange(
            addr,
            &raw_request(
                "GET",
                "/api/config",
                GATED_HOST,
                &[("Sec-Fetch-Site", "cross-site")],
                "",
            ),
        )
        .await;
        assert_eq!(response.status, 401);

        // A legitimate cookie session reads data.
        let login = raw_login(addr, GATED_HOST, Some(GATED_ORIGIN), "op", "s3cret!").await;
        assert_eq!(login.status, 200);
        let cookies = cookie_header(&login.header("set-cookie"));
        let response = raw_exchange(
            addr,
            &raw_request(
                "GET",
                "/api/config",
                GATED_HOST,
                &[("Cookie", &cookies)],
                "",
            ),
        )
        .await;
        assert_eq!(response.status, 200);

        // A native provisioned bearer reads data and logs out
        // without an Origin.
        let response = raw_exchange(
            addr,
            &raw_request(
                "GET",
                "/api/config",
                GATED_HOST,
                &[("Authorization", &format!("Bearer {GATED_TOKEN}"))],
                "",
            ),
        )
        .await;
        assert_eq!(response.status, 200);
        let response = raw_exchange(
            addr,
            &raw_request(
                "POST",
                "/auth/logout",
                GATED_HOST,
                &[("Authorization", &format!("Bearer {GATED_TOKEN}"))],
                "",
            ),
        )
        .await;
        assert_eq!(response.status, 302);
    }

    #[tokio::test]
    async fn gated_index_has_no_boot_token() {
        let (_dir, state) = gated_state(GATED_BASIC_YAML);
        let base = serve_on_ephemeral(dashboard_router(state)).await;
        let addr = base.strip_prefix("http://").expect("base authority");

        let login = raw_login(addr, GATED_HOST, Some(GATED_ORIGIN), "op", "s3cret!").await;
        assert_eq!(login.status, 200);
        let cookies = cookie_header(&login.header("set-cookie"));
        let response = raw_exchange(
            addr,
            &raw_request("GET", "/", GATED_HOST, &[("Cookie", &cookies)], ""),
        )
        .await;
        assert_eq!(response.status, 200);
        assert!(
            response.body.contains("__HERMES_AUTH_REQUIRED__=true"),
            "gated flag set"
        );
        assert!(
            response.body.contains("__HERMES_SESSION_TOKEN__=\"\""),
            "boot token empty"
        );
        assert_eq!(
            response.header("cache-control"),
            vec!["no-store".to_owned()]
        );
        assert!(
            response.header("set-cookie").is_empty(),
            "no cookies on gated index: {:?}",
            response.header("set-cookie")
        );
    }

    #[tokio::test]
    async fn public_dashboard_concurrent_refresh_reuses_winner_cookies() {
        use crate::dashboard_auth::Channel;

        let (_dir, state) = gated_state(GATED_BASIC_YAML);
        let base = serve_on_ephemeral(dashboard_router(state.clone())).await;
        let addr = base.strip_prefix("http://").expect("base authority");

        // Expire the presented access out of band: the old access
        // dies while the fresh refresh stays redeemable.
        let login = raw_login(addr, GATED_HOST, Some(GATED_ORIGIN), "op", "s3cret!").await;
        assert_eq!(login.status, 200);
        let set = login.header("set-cookie");
        let pair = |name: &str| {
            set.iter()
                .find(|cookie| cookie.starts_with(&format!("{name}=")))
                .expect("cookie set")
                .split(';')
                .next()
                .expect("pair")
                .to_owned()
        };
        let stale_access = pair("hermes_session_at");
        let old_refresh = pair("hermes_session_rt")
            .split_once('=')
            .expect("pair")
            .1
            .to_owned();
        let rotated = state
            .dashboard_auth()
            .rotate(&old_refresh, Channel::Browser, None)
            .expect("out-of-band rotation");
        let cookies = format!(
            "{stale_access}; hermes_session_rt={}",
            rotated.refresh_token
        );

        // Two parallel requests share one refresh: both attach
        // the winner's replacement pair, byte-identical.
        let request = raw_request(
            "GET",
            "/api/status",
            GATED_HOST,
            &[("Cookie", &cookies)],
            "",
        );
        let (first, second) =
            tokio::join!(raw_exchange(addr, &request), raw_exchange(addr, &request));
        assert_eq!(first.status, 200);
        assert_eq!(second.status, 200);
        let first_cookies = first.header("set-cookie");
        let second_cookies = second.header("set-cookie");
        assert_eq!(first_cookies.len(), 2);
        assert_eq!(first_cookies, second_cookies, "identical winner cookies");
        for cookie in first_cookies.iter().chain(second_cookies.iter()) {
            assert!(!cookie.contains("Max-Age=0"), "never cleared: {cookie}");
        }
        assert!(
            first.body.contains("gateway_platforms"),
            "rotated identity attached: full status served"
        );
    }

    #[tokio::test]
    async fn dashboard_guard_renews_oauth_cookies_through_renew() {
        use crate::dashboard_auth::{Channel, Identity};
        use crate::dashboard_auth_oidc::LoginProof;

        let (_dir, state) = gated_state(GATED_NOUS_YAML);
        let base = serve_on_ephemeral(dashboard_router(state.clone())).await;
        let addr = base.strip_prefix("http://").expect("base authority");

        // No-grant OAuth family: renewal stays local, no IdP traffic.
        let epoch = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.as_secs())
            .unwrap_or(0);
        let grant = state
            .dashboard_auth()
            .mint_oauth(
                LoginProof {
                    identity: Identity {
                        user_id: "oidc-user".to_owned(),
                        email: String::new(),
                        display_name: String::new(),
                        org_id: String::new(),
                        provider: "nous".to_owned(),
                    },
                    expiry: epoch + 3600,
                    upstream: None,
                },
                Channel::Browser,
            )
            .expect("mint");
        // Expire the presented access out of band: stale access
        // plus a live refresh reaches the renewal path.
        let rotated = state
            .dashboard_auth()
            .rotate(&grant.refresh_token, Channel::Browser, None)
            .expect("out-of-band rotation");
        let cookies = format!(
            "hermes_session_at={}; hermes_session_rt={}",
            grant.access_token, rotated.refresh_token
        );
        let response = raw_exchange(
            addr,
            &raw_request(
                "GET",
                "/api/status",
                GATED_HOST,
                &[("Cookie", &cookies)],
                "",
            ),
        )
        .await;
        assert_eq!(response.status, 200);
        let set = response.header("set-cookie");
        assert_eq!(set.len(), 2);
        for cookie in &set {
            assert!(!cookie.contains("Max-Age=0"), "never cleared: {cookie}");
        }
        assert!(
            response.body.contains("gateway_platforms"),
            "rotated identity attached"
        );
        let fresh_access = set
            .iter()
            .find(|cookie| cookie.starts_with("hermes_session_at="))
            .expect("access cookie")
            .split(';')
            .next()
            .expect("pair")
            .strip_prefix("hermes_session_at=")
            .expect("value")
            .to_owned();
        assert!(
            state
                .dashboard_auth()
                .verify(&fresh_access, Channel::Browser)
                .is_some(),
            "renewed pair verifies"
        );
    }

    #[tokio::test]
    async fn public_dashboard_logout_allows_expired_access_with_origin() {
        use crate::dashboard_auth::Channel;

        let (_dir, state) = gated_state(GATED_BASIC_YAML);
        let base = serve_on_ephemeral(dashboard_router(state.clone())).await;
        let addr = base.strip_prefix("http://").expect("base authority");

        let login = raw_login(addr, GATED_HOST, Some(GATED_ORIGIN), "op", "s3cret!").await;
        assert_eq!(login.status, 200);
        let set = login.header("set-cookie");
        let value = |name: &str| {
            set.iter()
                .find(|cookie| cookie.starts_with(&format!("{name}=")))
                .expect("cookie set")
                .split(';')
                .next()
                .expect("pair")
                .split_once('=')
                .expect("pair")
                .1
                .to_owned()
        };
        let stale_access = value("hermes_session_at");
        let old_refresh = value("hermes_session_rt");
        let rotated = state
            .dashboard_auth()
            .rotate(&old_refresh, Channel::Browser, None)
            .expect("out-of-band rotation");

        // Expired access plus a live refresh passes the exact-Origin
        // path and revokes the family.
        let cookies = format!(
            "hermes_session_at={stale_access}; hermes_session_rt={}",
            rotated.refresh_token
        );
        let response = raw_exchange(
            addr,
            &raw_request(
                "POST",
                "/auth/logout",
                GATED_HOST,
                &[("Cookie", &cookies), ("Origin", GATED_ORIGIN)],
                "",
            ),
        )
        .await;
        assert_eq!(response.status, 302);
        assert!(
            state
                .dashboard_auth()
                .verify(&rotated.access_token, Channel::Browser)
                .is_none(),
            "logged-out family revoked"
        );

        // Without the Origin the same request refuses.
        let response = raw_exchange(
            addr,
            &raw_request(
                "POST",
                "/auth/logout",
                GATED_HOST,
                &[("Cookie", &cookies)],
                "",
            ),
        )
        .await;
        assert_eq!(response.status, 403);
    }

    // ---- W3 HTTPS proxy walkthrough ----

    const PROXY_YAML: &str = "dashboard:\n  public_url: https://dashboard.example.test\n  basic_auth:\n    username: op\n    password: s3cret!\n";
    const PROXY_HOST: &str = "dashboard.example.test";
    const PROXY_ORIGIN: &str = "https://dashboard.example.test";

    /// W3 proxy state: a tempdir config plus D3's injected env
    /// lookup with an empty map (never process env; temp
    /// credentials only).
    fn proxy_state() -> (tempfile::TempDir, HttpState) {
        gated_state(PROXY_YAML)
    }

    /// Set-Cookie values of one reqwest response.
    fn proxy_set_cookies(response: &reqwest::Response) -> Vec<String> {
        response
            .headers()
            .get_all(axum::http::header::SET_COOKIE)
            .iter()
            .map(|value| value.to_str().expect("ascii cookie").to_owned())
            .collect()
    }

    /// W3: the gated HTTPS deployment end to end through the real
    /// dashboard router on an ephemeral loopback listener. The
    /// loopback transport carries the public HTTPS Host/Origin
    /// (TLS terminates at the proxy); redirects stay disabled so
    /// every 302 is observed. In order: (a) exact Host/Origin
    /// pass the guard on a public route; (b) anonymous `/` 302s
    /// to login; (c) anonymous `/api/config` 401s; (d) password
    /// login sets the session family; (e) `/api/auth/me` verifies
    /// the owner; (f) authenticated `/api/status` serves the full
    /// rollup; (g) the window ticket redeems once, then 403s on
    /// replay; (h) logout clears the family and the old cookie
    /// 401s afterwards.
    #[tokio::test]
    async fn dashboard_https_proxy_contract() {
        let (_dir, state) = proxy_state();
        assert!(state.dashboard_auth().required(), "fixture gates");
        let base = serve_on_ephemeral(dashboard_router(state)).await;
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("proxy client");

        // (a) Exact public Host/Origin pass the guard on a public route.
        let providers = client
            .get(format!("{base}/api/auth/providers"))
            .header("Host", PROXY_HOST)
            .header("Origin", PROXY_ORIGIN)
            .send()
            .await
            .expect("providers transport");
        assert_eq!(providers.status(), 200);
        assert_eq!(
            providers
                .json::<serde_json::Value>()
                .await
                .expect("providers json"),
            serde_json::json!({"providers": [{
                "name": "basic",
                "display_name": "Username & Password",
                "supports_password": true,
            }]}),
        );
        // The same route with a foreign Host still refuses: the
        // guard above passed on the exact origin, not an open gate.
        let refused = client
            .get(format!("{base}/api/auth/providers"))
            .header("Host", "evil.example")
            .header("Origin", PROXY_ORIGIN)
            .send()
            .await
            .expect("evil host transport");
        assert_eq!(refused.status(), 403);

        // (b) Anonymous `/` navigates to the login page.
        let root = client
            .get(format!("{base}/"))
            .header("Host", PROXY_HOST)
            .header("Origin", PROXY_ORIGIN)
            .send()
            .await
            .expect("root transport");
        assert_eq!(root.status(), 302);
        assert_eq!(
            root.headers()
                .get("location")
                .and_then(|value| value.to_str().ok()),
            Some("/login?next=%2F"),
        );

        // (c) Anonymous data reads 401 in the pinned shape.
        let config = client
            .get(format!("{base}/api/config"))
            .header("Host", PROXY_HOST)
            .header("Origin", PROXY_ORIGIN)
            .send()
            .await
            .expect("config transport");
        assert_eq!(config.status(), 401);
        assert_eq!(
            config
                .json::<serde_json::Value>()
                .await
                .expect("config json"),
            serde_json::json!({"error": "unauthorized", "Detail": "Unauthorized"}),
        );

        // (d) Password login with the exact Origin sets the session family.
        let login = client
            .post(format!("{base}/auth/password-login"))
            .header("Host", PROXY_HOST)
            .header("Origin", PROXY_ORIGIN)
            .json(&serde_json::json!({
                "provider": "basic",
                "username": "op",
                "password": "s3cret!",
            }))
            .send()
            .await
            .expect("login transport");
        assert_eq!(login.status(), 200);
        let set = proxy_set_cookies(&login);
        for name in ["hermes_session_at", "hermes_session_rt"] {
            let cookie = set
                .iter()
                .find(|cookie| cookie.starts_with(&format!("{name}=")))
                .unwrap_or_else(|| panic!("{name} set: {set:?}"));
            for attr in ["HttpOnly", "Secure", "SameSite=Lax", "Path=/"] {
                assert!(cookie.contains(attr), "{name} carries {attr}: {cookie}");
            }
            assert!(
                !cookie.to_ascii_lowercase().contains("domain="),
                "{name} stays host-only: {cookie}"
            );
            let value = cookie
                .split(';')
                .next()
                .expect("pair")
                .split_once('=')
                .expect("pair")
                .1;
            assert_eq!(value.len(), 43, "{name} is a 32-byte nonce");
        }
        assert_eq!(
            login.json::<serde_json::Value>().await.expect("login json"),
            serde_json::json!({"ok": true, "next": "/"}),
        );
        let cookies = cookie_header(&set);

        // (e) The session verifies as the configured owner.
        let me = client
            .get(format!("{base}/api/auth/me"))
            .header("Host", PROXY_HOST)
            .header("Origin", PROXY_ORIGIN)
            .header("Cookie", &cookies)
            .send()
            .await
            .expect("me transport");
        assert_eq!(me.status(), 200);
        let me_body: serde_json::Value = me.json().await.expect("me json");
        assert_eq!(me_body["user_id"], "op");
        assert_eq!(me_body["provider"], "basic");
        assert_eq!(me_body["display_name"], "op");
        assert_eq!(me_body["email"], "");
        assert_eq!(me_body["org_id"], "");
        assert!(
            me_body["expires_at"].as_u64().is_some_and(|exp| exp > 0),
            "expiry set: {me_body}"
        );

        // (f) Authenticated status serves the full rollup, not discovery metadata.
        let status = client
            .get(format!("{base}/api/status"))
            .header("Host", PROXY_HOST)
            .header("Origin", PROXY_ORIGIN)
            .header("Cookie", &cookies)
            .send()
            .await
            .expect("status transport");
        assert_eq!(status.status(), 200);
        let status_body: serde_json::Value = status.json().await.expect("status json");
        assert_eq!(status_body["auth_required"], true);
        assert!(
            status_body.get("gateway_platforms").is_some(),
            "full rollup served: {status_body}"
        );
        assert!(
            status_body.as_object().is_some_and(|body| body.len() > 4),
            "beyond discovery keys: {status_body}"
        );

        // (g) The window ticket mints, redeems once, then 403s on replay.
        let mint = client
            .post(format!("{base}/api/webapp/window-ticket"))
            .header("Host", PROXY_HOST)
            .header("Origin", PROXY_ORIGIN)
            .header("Cookie", &cookies)
            .send()
            .await
            .expect("mint transport");
        assert_eq!(mint.status(), 200);
        let mint_body: serde_json::Value = mint.json().await.expect("mint json");
        let ticket = mint_body["ticket"]
            .as_str()
            .expect("ticket string")
            .to_owned();
        assert_eq!(ticket.len(), 43, "32-byte opaque nonce");
        let redeem = || {
            client
                .post(format!("{base}/webapp/window-session"))
                .header("Host", PROXY_HOST)
                .header("Origin", PROXY_ORIGIN)
                .header("Cookie", &cookies)
                .header("X-Hermes-Window-Ticket", &ticket)
        };
        let first = redeem().send().await.expect("redeem transport");
        assert_eq!(first.status(), 200);
        assert_eq!(
            first
                .json::<serde_json::Value>()
                .await
                .expect("redeem json"),
            serde_json::json!({"ok": true}),
        );
        let replay = redeem().send().await.expect("replay transport");
        assert_eq!(replay.status(), 403);
        assert_eq!(
            replay
                .json::<serde_json::Value>()
                .await
                .expect("replay json"),
            serde_json::json!({"detail": "Webapp window link expired or was already used; open a new window"}),
        );

        // (h) Logout clears the family; the old cookie 401s afterwards.
        let logout = client
            .post(format!("{base}/auth/logout"))
            .header("Host", PROXY_HOST)
            .header("Origin", PROXY_ORIGIN)
            .header("Cookie", &cookies)
            .send()
            .await
            .expect("logout transport");
        assert_eq!(logout.status(), 302);
        assert_eq!(
            logout
                .headers()
                .get("location")
                .and_then(|value| value.to_str().ok()),
            Some("/login"),
        );
        let cleared = proxy_set_cookies(&logout);
        for name in ["hermes_session_at", "hermes_session_rt"] {
            assert!(
                cleared
                    .iter()
                    .any(|cookie| cookie.starts_with(&format!("{name}=;"))
                        && cookie.contains("Max-Age=0")),
                "{name} expired: {cleared:?}"
            );
        }
        let stale = client
            .get(format!("{base}/api/auth/me"))
            .header("Host", PROXY_HOST)
            .header("Origin", PROXY_ORIGIN)
            .header("Cookie", &cookies)
            .send()
            .await
            .expect("stale transport");
        assert_eq!(stale.status(), 401);
        assert_eq!(
            stale.json::<serde_json::Value>().await.expect("stale json"),
            serde_json::json!({"detail": "Unauthorized"}),
        );
    }
}
