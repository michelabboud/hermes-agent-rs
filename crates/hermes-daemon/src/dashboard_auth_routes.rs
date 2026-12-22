//! Dashboard login and browser session routes (06-D4).
//!
//! Public login surface mounted by D5 ahead of the dashboard
//! guard: the login page, provider discovery, the login redirect,
//! password login, logout, and the OAuth round trip. Every
//! response carries `Cache-Control: no-store`; errors are fixed
//! strings that never echo credentials.

// D5 mounts `routes`; until then the module is exercised by its tests.
#![allow(dead_code)]

use std::net::{IpAddr, SocketAddr};
use std::sync::Mutex;
use std::time::Instant;

use axum::extract::connect_info::{ConnectInfo, MockConnectInfo};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{
    HeaderMap, Method, Request, StatusCode,
    header::{
        AUTHORIZATION, CACHE_CONTROL, CONTENT_TYPE, COOKIE, LOCATION, REFERRER_POLICY, SET_COOKIE,
    },
};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};

use crate::dashboard_auth::{
    AuthError, Channel, DashboardAuth, Identity, OAuthSettings, SessionGrant, token_digest,
};
use crate::http::HttpState;

/// Browser OAuth round trip: start and callback handlers.
#[path = "dashboard_auth_oauth.rs"]
pub(crate) mod oauth;

/// One-use native broker: loopback codes for native clients.
#[path = "dashboard_auth_native.rs"]
pub(crate) mod native;

/// Second-window handoff: window-ticket mint and redemption.
#[path = "dashboard_webapp.rs"]
pub(crate) mod webapp;

/// Browser session cookies: access and refresh. Always Secure,
/// host-only (no Domain), Lax, Path=/.
const ACCESS_COOKIE: &str = "hermes_session_at";
const REFRESH_COOKIE: &str = "hermes_session_rt";

/// Auth JSON cap, bytes.
const AUTH_BODY_LIMIT: usize = 64 * 1024;

/// Login field byte limits.
const PROVIDER_MAX_BYTES: usize = 128;
const USERNAME_MAX_BYTES: usize = 256;
const PASSWORD_MAX_BYTES: usize = 4096;
const NEXT_MAX_BYTES: usize = 2048;

/// Verified dashboard identity, attached as a request extension
/// by the D5 guard. Logout revokes the family; D5 re-attaches on
/// rotation. No `Debug`: carries auth records.
#[derive(Clone)]
pub(crate) struct VerifiedDashboard {
    pub identity: Identity,
    pub expires_at: u64,
    pub family: Option<String>,
    pub channel: Option<Channel>,
}

/// Exact public routes: the login surface, the OAuth
/// callback, and the native PKCE trio. D5 mounts this
/// allowlist; W1/W2 extend it. Exact method and path only — no
/// prefixes.
pub(crate) fn is_public(method: &Method, path: &str) -> bool {
    match path {
        "/login"
        | "/api/auth/providers"
        | "/auth/login"
        | "/auth/callback"
        | "/auth/native/authorize"
        | "/webapp/window" => *method == Method::GET,
        "/auth/native/token" | "/auth/native/refresh" => *method == Method::POST,
        _ => false,
    }
}

/// Dashboard login routes for the dashboard listener. D5 mounts
/// this router ahead of the dashboard guard.
pub(crate) fn routes() -> Router<HttpState> {
    Router::new()
        .route("/login", get(get_login))
        .route("/api/auth/providers", get(get_providers))
        .route("/auth/login", get(get_auth_login))
        .route("/auth/callback", get(get_auth_callback))
        .route("/auth/native/authorize", get(native::get_native_authorize))
        .route("/auth/native/token", post(native::post_native_token))
        .route("/auth/native/refresh", post(native::post_native_refresh))
        .route("/auth/password-login", post(post_password_login))
        .route("/auth/logout", post(post_logout))
        .route(
            "/api/webapp/window-ticket",
            post(webapp::post_window_ticket),
        )
        .route("/webapp/window-session", post(webapp::post_window_session))
        .route("/webapp/window", get(webapp::get_window))
        .layer(DefaultBodyLimit::max(AUTH_BODY_LIMIT))
        .layer(axum::middleware::map_response(no_store))
}

/// `Cache-Control: no-store` on every response, errors included.
/// Outermost layer, so limit rejections are covered too.
async fn no_store(mut response: Response) -> Response {
    response.headers_mut().insert(
        CACHE_CONTROL,
        axum::http::HeaderValue::from_static("no-store"),
    );
    response
}

/// Fixed-detail JSON error. Details never carry values.
fn err(status: StatusCode, detail: &str) -> Response {
    (status, Json(serde_json::json!({ "detail": detail }))).into_response()
}

/// `GET /login`: Basic renders the password form, OAuth a
/// provider link, no-provider an access explanation. Only the
/// validated next and fixed error text are ever inserted.
async fn get_login(State(state): State<HttpState>, request: Request<axum::body::Body>) -> Response {
    let query = request.uri().query().unwrap_or("");
    let next = query_value(query, "next")
        .and_then(|next| safe_next_path(&next))
        .unwrap_or_else(|| "/".to_owned());
    let error = query_value(query, "error")
        .and_then(|code| login_error_text(&code))
        .unwrap_or("");
    let body = match state.dashboard_auth().interactive() {
        Some(("basic", _, _)) => login_form_html(&next, error),
        Some((name, display, _)) => oauth_link_html(name, display, &next),
        None => access_explanation_html(),
    };
    (
        [
            (CONTENT_TYPE, "text/html; charset=utf-8"),
            (REFERRER_POLICY, "no-referrer"),
        ],
        Html(body),
    )
        .into_response()
}

/// `GET /api/auth/providers`: interactive providers only.
/// Token-only and off serve an empty array.
async fn get_providers(State(state): State<HttpState>) -> Response {
    let auth = state.dashboard_auth();
    let mut providers = Vec::new();
    if matches!(auth.interactive(), Some(("basic", _, _))) {
        providers.push(serde_json::json!({
            "name": "basic",
            "display_name": "Username & Password",
            "supports_password": true,
        }));
    }
    match auth.oauth() {
        Some(OAuthSettings::Nous { .. }) => providers.push(serde_json::json!({
            "name": "nous",
            "display_name": "Nous Research",
            "supports_password": false,
        })),
        Some(OAuthSettings::SelfHosted { .. }) => providers.push(serde_json::json!({
            "name": "self-hosted",
            "display_name": "Self-Hosted OIDC",
            "supports_password": false,
        })),
        None => {}
    }
    (
        StatusCode::OK,
        Json(serde_json::json!({ "providers": providers })),
    )
        .into_response()
}

/// `GET /auth/login`: Basic redirects to the login page with the
/// encoded safe next; the configured OAuth provider starts its
/// round trip. Unknown providers are 404.
async fn get_auth_login(
    State(state): State<HttpState>,
    request: Request<axum::body::Body>,
) -> Response {
    let query = request.uri().query().unwrap_or("");
    let next = query_value(query, "next")
        .and_then(|next| safe_next_path(&next))
        .unwrap_or_else(|| "/".to_owned());
    let basic = matches!(state.dashboard_auth().interactive(), Some(("basic", _, _)));
    let oauth_name = match state.dashboard_auth().oauth() {
        Some(OAuthSettings::Nous { .. }) => Some("nous"),
        Some(OAuthSettings::SelfHosted { .. }) => Some("self-hosted"),
        None => None,
    };
    match query_value(query, "provider") {
        Some(provider) if provider == "basic" && basic => {
            let location = format!("/login?next={}", percent_encode(&next));
            (StatusCode::FOUND, [(LOCATION, location)]).into_response()
        }
        Some(provider) if Some(provider.as_str()) == oauth_name => {
            let native = query_value(query, "native");
            oauth::start(&state, next, native).await
        }
        _ => err(StatusCode::NOT_FOUND, "Unknown provider"),
    }
}

/// `GET /auth/callback`: the OAuth round trip lands here; the
/// handler consumes the pending row once and mints a session.
async fn get_auth_callback(
    State(state): State<HttpState>,
    request: Request<axum::body::Body>,
) -> Response {
    oauth::callback(&state, request).await
}

/// One JSON string field: missing is `None`, over-limit or
/// mistyped is a generic 400.
fn login_field<'a>(
    body: &'a serde_json::Value,
    name: &str,
    max_bytes: usize,
) -> Result<Option<&'a str>, Response> {
    match body.get(name) {
        None => Ok(None),
        Some(serde_json::Value::String(value)) if value.len() <= max_bytes => Ok(Some(value)),
        Some(_) => Err(err(StatusCode::BAD_REQUEST, "Invalid request")),
    }
}

/// `POST /auth/password-login`: Basic JSON login. Field limits,
/// then the provider gate, then limiter and KDF inside
/// `password_login`. Missing credentials fail the KDF like wrong
/// ones — no oracle. The D5 guard adds the same-origin check.
async fn post_password_login(
    State(state): State<HttpState>,
    request: Request<axum::body::Body>,
) -> Response {
    let auth = state.dashboard_auth();
    let peer = peer_ip(&request);
    let headers = request.headers().clone();
    let bytes = match axum::body::to_bytes(request.into_body(), AUTH_BODY_LIMIT).await {
        Ok(bytes) => bytes,
        Err(_) => return err(StatusCode::PAYLOAD_TOO_LARGE, "Request body too large"),
    };
    let body: serde_json::Value = match serde_json::from_slice::<serde_json::Value>(&bytes) {
        Ok(body) if body.is_object() => body,
        _ => return err(StatusCode::BAD_REQUEST, "Invalid request"),
    };
    let provider = match login_field(&body, "provider", PROVIDER_MAX_BYTES) {
        Ok(provider) => provider,
        Err(response) => return response,
    };
    let username = match login_field(&body, "username", USERNAME_MAX_BYTES) {
        Ok(username) => username,
        Err(response) => return response,
    };
    let password = match login_field(&body, "password", PASSWORD_MAX_BYTES) {
        Ok(password) => password,
        Err(response) => return response,
    };
    let next = match login_field(&body, "next", NEXT_MAX_BYTES) {
        Ok(next) => next,
        Err(response) => return response,
    };
    let basic = matches!(auth.interactive(), Some(("basic", _, _)));
    match provider {
        Some("basic") if basic => {}
        _ => return err(StatusCode::NOT_FOUND, "Unknown provider"),
    }
    let next = next
        .and_then(safe_next_path)
        .unwrap_or_else(|| "/".to_owned());
    let identity = match auth
        .password_login(username.unwrap_or(""), password.unwrap_or(""), peer)
        .await
    {
        Ok(identity) => identity,
        Err(AuthError::Invalid) => {
            return err(StatusCode::UNAUTHORIZED, "Invalid credentials");
        }
        Err(AuthError::Capacity) => {
            return err(
                StatusCode::TOO_MANY_REQUESTS,
                "Too many login attempts. Try again shortly.",
            );
        }
        Err(AuthError::Unavailable | AuthError::Expired) => {
            return err(
                StatusCode::SERVICE_UNAVAILABLE,
                "Authentication temporarily unavailable",
            );
        }
    };
    // Native handoff: a broker cookie binds this login to a
    // loopback code instead of a browser session. Malformed
    // cookies fall through to the browser path; an expired
    // broker never reverts into a browser login.
    if let Some(handle) = request_cookies(&headers)
        .unwrap_or_default()
        .get(native::BROKER_COOKIE)
        .cloned()
    {
        match auth.native_broker().complete(
            &handle,
            "basic",
            native::NativeProof::Password(identity),
        ) {
            Ok(url) => {
                return with_cookies(
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({ "ok": true, "next": url })),
                    )
                        .into_response(),
                    &[expire_cookie(native::BROKER_COOKIE)],
                );
            }
            Err(_) => {
                return with_cookies(
                    err(StatusCode::BAD_REQUEST, "Invalid request"),
                    &[expire_cookie(native::BROKER_COOKIE)],
                );
            }
        }
    }
    let grant = match auth.mint(identity, Channel::Browser, None) {
        Ok(grant) => grant,
        Err(_) => {
            return err(
                StatusCode::SERVICE_UNAVAILABLE,
                "Authentication temporarily unavailable",
            );
        }
    };
    let now = epoch_now();
    let cookies = [
        session_cookie(
            ACCESS_COOKIE,
            &grant.access_token,
            grant.expires_at.saturating_sub(now),
        ),
        session_cookie(
            REFRESH_COOKIE,
            &grant.refresh_token,
            grant.refresh_expires_at.saturating_sub(now),
        ),
    ];
    with_cookies(
        (
            StatusCode::OK,
            Json(serde_json::json!({ "ok": true, "next": next })),
        )
            .into_response(),
        &cookies,
    )
}

/// `POST /auth/logout`: revoke the verified family, or the family
/// behind the presented browser cookies. Either way expire both
/// session cookies plus any PKCE handle at Path=/ and 302 to
/// `/login`. Never refreshes.
async fn post_logout(
    State(state): State<HttpState>,
    request: Request<axum::body::Body>,
) -> Response {
    let auth = state.dashboard_auth();
    match request.extensions().get::<VerifiedDashboard>() {
        Some(verified) => {
            if let Some(family) = verified.family.as_deref() {
                auth.revoke_family(family);
            }
        }
        None => {
            let cookies = match request_cookies(request.headers()) {
                Ok(cookies) => cookies,
                Err(response) => return response,
            };
            auth.revoke(
                cookies.get(ACCESS_COOKIE).map(String::as_str),
                cookies.get(REFRESH_COOKIE).map(String::as_str),
                Channel::Browser,
            );
        }
    }
    let expired = [
        expire_cookie(ACCESS_COOKIE),
        expire_cookie(REFRESH_COOKIE),
        expire_cookie(oauth::PKCE_COOKIE),
    ];
    with_cookies(
        (StatusCode::FOUND, [(LOCATION, "/login")]).into_response(),
        &expired,
    )
}

/// Proxy peer for limit keys: `ConnectInfo`, test
/// `MockConnectInfo`, else the loopback default (this daemon
/// binds loopback). Forwarding headers are never trusted.
fn peer_ip(request: &Request<axum::body::Body>) -> IpAddr {
    request
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|info| info.0.ip())
        .or_else(|| {
            request
                .extensions()
                .get::<MockConnectInfo<SocketAddr>>()
                .map(|info| info.0.ip())
        })
        .unwrap_or(IpAddr::from([127, 0, 0, 1]))
}

fn epoch_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0)
}

/// One session cookie: Secure, host-only, Lax, Path=/, with the
/// D2 lifetime as Max-Age. Tokens are base64url, always ASCII.
fn session_cookie(name: &str, value: &str, max_age_secs: u64) -> String {
    format!("{name}={value}; HttpOnly; Secure; SameSite=Lax; Path=/; Max-Age={max_age_secs}")
}

/// Expire one session cookie at its exact issuance path.
fn expire_cookie(name: &str) -> String {
    format!("{name}=; HttpOnly; Secure; SameSite=Lax; Path=/; Max-Age=0")
}

fn with_cookies(mut response: Response, cookies: &[String]) -> Response {
    for cookie in cookies {
        response.headers_mut().append(
            SET_COOKIE,
            axum::http::HeaderValue::from_str(cookie).expect("ascii session cookie"),
        );
    }
    response
}

/// Request cookies by name, first wins. A non-UTF-8 Cookie header
/// is a generic 400 — never echoed.
fn request_cookies(
    headers: &HeaderMap,
) -> Result<std::collections::HashMap<String, String>, Response> {
    let mut out = std::collections::HashMap::new();
    for value in headers.get_all(COOKIE) {
        let text = match value.to_str() {
            Ok(text) => text,
            Err(_) => return Err(err(StatusCode::BAD_REQUEST, "Invalid request")),
        };
        for pair in text.split(';') {
            let Some((name, val)) = pair.split_once('=') else {
                continue;
            };
            out.entry(name.trim().to_owned())
                .or_insert_with(|| val.trim().to_owned());
        }
    }
    Ok(out)
}

/// Last-wins query value, form-decoded, mirroring
/// `dashboard_api::parse_query` (`+` is a space, lenient `%`).
fn query_value(query: &str, key: &str) -> Option<String> {
    let mut out = None;
    for pair in query.split('&') {
        let Some((name, value)) = pair.split_once('=') else {
            continue;
        };
        if name == key {
            out = Some(form_decode(value));
        }
    }
    out
}

fn form_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                match u8::from_str_radix(hex, 16) {
                    Ok(byte) => {
                        out.push(byte);
                        i += 3;
                    }
                    Err(_) => {
                        out.push(bytes[i]);
                        i += 1;
                    }
                }
            }
            byte => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Validated echo of a post-login `next` path: one leading slash,
/// never two, no backslash, whitespace, control, userinfo `@`, or
/// scheme `:`. Every percent-decoding round must pass the same
/// checks, so nested encodings cannot smuggle delimiters in.
fn safe_next_path(next: &str) -> Option<String> {
    if !next_shape_ok(next) {
        return None;
    }
    let mut current = next.to_owned();
    for _ in 0..4 {
        if !current.contains('%') {
            break;
        }
        let decoded = percent_decode(&current)?;
        if !next_shape_ok(&decoded) {
            return None;
        }
        current = decoded;
    }
    if current.contains('%') {
        return None;
    }
    Some(next.to_owned())
}

fn next_shape_ok(next: &str) -> bool {
    next.starts_with('/')
        && !next.starts_with("//")
        && !next.bytes().any(|byte| byte == b'\\')
        && !next.chars().any(|ch| ch.is_whitespace() || ch.is_control())
        && !next.contains('@')
        && !next.contains(':')
}

/// Strict percent-decoding: every `%` needs two hex digits and
/// the result must be UTF-8.
fn percent_decode(next: &str) -> Option<String> {
    let bytes = next.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hi = bytes.get(i + 1).and_then(|byte| hex_val(*byte))?;
            let lo = bytes.get(i + 2).and_then(|byte| hex_val(*byte))?;
            out.push(hi << 4 | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn hex_val(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Query-embed escaping: everything but unreserved becomes `%XX`.
fn percent_encode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// HTML text escaping for echoed values. Credentials never reach here.
fn escape_html(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Fixed login-page error text by code. Unknown codes show nothing.
fn login_error_text(code: &str) -> Option<&'static str> {
    match code {
        "invalid" => Some("Invalid username or password."),
        "rate_limited" => Some("Too many login attempts. Try again shortly."),
        "unavailable" => Some("Authentication is temporarily unavailable."),
        _ => None,
    }
}

/// Basic login page: a form whose script posts JSON to
/// password-login, with the validated next and fixed error text.
fn login_form_html(next: &str, error: &str) -> String {
    let error_div = if error.is_empty() {
        String::new()
    } else {
        format!("<p class=\"error\">{}</p>", escape_html(error))
    };
    format!(
        "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">\
         <title>Sign in — Hermes</title></head><body><h1>Sign in</h1>{error_div}\
         <form id=\"login\" method=\"post\" action=\"/auth/password-login\">\
         <input type=\"hidden\" name=\"provider\" value=\"basic\">\
         <input type=\"hidden\" name=\"next\" value=\"{}\">\
         <label>Username <input type=\"text\" name=\"username\" autocomplete=\"username\"></label>\
         <label>Password <input type=\"password\" name=\"password\" autocomplete=\"current-password\"></label>\
         <button type=\"submit\">Sign in</button></form>\
         <script>document.getElementById('login').addEventListener('submit', async (event) => {{\n\
         event.preventDefault();\n\
         const form = event.target;\n\
         const payload = {{ provider: 'basic', username: form.username.value, \
         password: form.password.value, next: form.next.value }};\n\
         const response = await fetch('/auth/password-login', {{ method: 'POST', \
         headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify(payload) }});\n\
         if (response.ok) {{ const data = await response.json(); \
         window.location.assign(data.next || '/'); return; }}\n\
         const code = response.status === 429 ? 'rate_limited' : \
         response.status === 503 ? 'unavailable' : 'invalid';\n\
         window.location.assign('/login?next=' + encodeURIComponent(form.next.value) + \
         '&error=' + code);\n}});</script></body></html>",
        escape_html(next),
    )
}

/// OAuth login page: one link per configured provider via the
/// login redirect. The OAuth arm itself lands in D7b.
fn oauth_link_html(name: &str, display: &str, next: &str) -> String {
    format!(
        "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">\
         <title>Sign in — Hermes</title></head><body><h1>Sign in</h1>\
         <p>Continue with {} to sign in.</p>\
         <a href=\"/auth/login?provider={}&next={}\">Sign in with {}</a></body></html>",
        escape_html(display),
        percent_encode(name),
        percent_encode(next),
        escape_html(display),
    )
}

/// No-provider login page: an access explanation, never a form.
fn access_explanation_html() -> String {
    "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">\
     <title>Sign in — Hermes</title></head><body><h1>Dashboard login</h1>\
     <p>Dashboard login is not configured on this server: no sign-in \
     provider is available.</p></body></html>"
        .to_owned()
}

// ---- guard helpers (D5) ----

/// Whether native PKCE login is available: an interactive
/// provider on a gated listener.
pub(crate) fn native_enabled(auth: &DashboardAuth) -> bool {
    auth.required() && auth.interactive().is_some()
}

/// Auth discovery for gated status: registered provider IDs in
/// fixed order, plus the cookie flow (and native PKCE in D8b).
pub(crate) fn auth_discovery(auth: &DashboardAuth) -> (Vec<String>, Vec<String>) {
    let mut providers = Vec::new();
    if matches!(auth.interactive(), Some(("basic", _, _))) {
        providers.push("basic".to_owned());
    }
    match auth.oauth() {
        Some(OAuthSettings::Nous { .. }) => providers.push("nous".to_owned()),
        Some(OAuthSettings::SelfHosted { .. }) => providers.push("self-hosted".to_owned()),
        None => {}
    }
    if auth.has_session_token() {
        providers.push("session-token".to_owned());
    }
    let mut flows = vec!["cookie".to_owned()];
    if native_enabled(auth) {
        flows.push("native_pkce".to_owned());
    }
    (providers, flows)
}

/// Gated identity refusal: the D5-pinned API shape.
pub(crate) fn gated_unauthorized() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        Json(serde_json::json!({"error": "unauthorized", "Detail": "Unauthorized"})),
    )
        .into_response()
}

/// Protected-HTML redirect: 302 to the login page with the
/// encoded safe path, root on unsafe input.
pub(crate) fn login_redirect(path_and_query: &str) -> Response {
    let next = safe_next_path(path_and_query).unwrap_or_else(|| "/".to_owned());
    let location = format!("/login?next={}", percent_encode(&next));
    (StatusCode::FOUND, [(LOCATION, location)]).into_response()
}

/// Short identical-result window for concurrent browser
/// rotations, seconds. Parallel requests sharing one refresh
/// redeem the same replacement pair instead of racing the
/// ledger: losers re-attach the winner's grant and set the same
/// cookies, so no response ever clears a winner's cookies.
const ROTATION_WINDOW_SECS: u64 = 5;

/// Live rotation window: presented-refresh digests to their
/// replacement grants and rotation instants.
type RotationWindow = std::collections::HashMap<[u8; 32], (SessionGrant, Instant)>;

/// Concurrent-rotation dedup, shared by one listener's guard.
/// No `Debug`: holds live session grants.
#[derive(Clone)]
pub(crate) struct RotationCache {
    inner: std::sync::Arc<Mutex<RotationWindow>>,
}

impl RotationCache {
    pub(crate) fn new() -> Self {
        RotationCache {
            inner: std::sync::Arc::new(Mutex::new(std::collections::HashMap::new())),
        }
    }

    /// Record a fresh rotation under the presented refresh's
    /// digest, sweeping stale entries.
    fn store(&self, refresh_digest: [u8; 32], grant: &SessionGrant) {
        let mut window = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        window.retain(|_, (_, at)| at.elapsed().as_secs() < ROTATION_WINDOW_SECS);
        window.insert(refresh_digest, (grant.clone(), Instant::now()));
    }

    /// Replay a still-fresh rotation for a consumed refresh.
    fn replay(&self, refresh_digest: [u8; 32]) -> Option<SessionGrant> {
        self.inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .get(&refresh_digest)
            .filter(|(_, at)| at.elapsed().as_secs() < ROTATION_WINDOW_SECS)
            .map(|(grant, _)| grant.clone())
    }
}

impl Default for RotationCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Guard verification outcome: a verified identity with any
/// replacement cookies, or anonymous. Replacement cookies are
/// only ever set — never cleared — so concurrent rotations
/// cannot clobber each other.
pub(crate) enum GatedIdentity {
    Verified(VerifiedDashboard, Vec<String>),
    Anonymous,
}

/// Verify one gated request: a provisioned bearer first, then a
/// native ledger bearer, then browser cookies with rotation. An
/// explicit bearer that verifies nothing ends the search — no
/// fallthrough to cookies. The legacy dashboard secret is never
/// consulted here: no query, legacy cookie, or `X-Hermes-Token`.
/// Verify an explicit bearer only: provisioned token, then
/// native ledger session. `None` when absent or unverified. The
/// logout path uses this so it never rotates: the handler
/// revokes through the presented cookies instead.
pub(crate) fn verify_gated_bearer(
    auth: &DashboardAuth,
    headers: &HeaderMap,
) -> Option<VerifiedDashboard> {
    let token = bearer_token(headers)?;
    if auth.verify_session_token(&token) {
        return Some(provisioned_identity());
    }
    auth.verify(&token, Channel::Native)
        .map(|grant| native_verified(&grant))
}

pub(crate) fn verify_gated_request(
    auth: &DashboardAuth,
    headers: &HeaderMap,
    rotations: &RotationCache,
) -> GatedIdentity {
    if bearer_token(headers).is_some() {
        return match verify_gated_bearer(auth, headers) {
            Some(verified) => GatedIdentity::Verified(verified, Vec::new()),
            None => GatedIdentity::Anonymous,
        };
    }
    let cookies = match request_cookies(headers) {
        Ok(cookies) => cookies,
        Err(_) => return GatedIdentity::Anonymous,
    };
    let access = cookies.get(ACCESS_COOKIE).map(String::as_str);
    let refresh = cookies.get(REFRESH_COOKIE).map(String::as_str);
    if let Some(token) = access
        && let Some(grant) = auth.verify(token, Channel::Browser)
    {
        return GatedIdentity::Verified(browser_verified(&grant), Vec::new());
    }
    let Some(refresh) = refresh else {
        return GatedIdentity::Anonymous;
    };
    match auth.rotate(refresh, Channel::Browser, None) {
        Ok(grant) => {
            rotations.store(token_digest(refresh), &grant);
            GatedIdentity::Verified(browser_verified(&grant), grant_cookies(&grant))
        }
        Err(_) => match rotations.replay(token_digest(refresh)) {
            Some(grant) => GatedIdentity::Verified(browser_verified(&grant), grant_cookies(&grant)),
            None => GatedIdentity::Anonymous,
        },
    }
}

/// Synthetic identity for provisioned-bearer requests: fixed
/// fields, no family, never expiring.
fn provisioned_identity() -> VerifiedDashboard {
    VerifiedDashboard {
        identity: Identity {
            user_id: "session-token".to_owned(),
            email: String::new(),
            display_name: "Session token".to_owned(),
            org_id: String::new(),
            provider: "session-token".to_owned(),
        },
        expires_at: 0,
        family: None,
        channel: None,
    }
}

fn browser_verified(grant: &SessionGrant) -> VerifiedDashboard {
    VerifiedDashboard {
        identity: grant.identity.clone(),
        expires_at: grant.expires_at,
        family: Some(grant.family.clone()),
        channel: Some(Channel::Browser),
    }
}

fn native_verified(grant: &SessionGrant) -> VerifiedDashboard {
    VerifiedDashboard {
        identity: grant.identity.clone(),
        expires_at: grant.expires_at,
        family: Some(grant.family.clone()),
        channel: Some(Channel::Native),
    }
}

fn grant_cookies(grant: &SessionGrant) -> Vec<String> {
    let now = epoch_now();
    vec![
        session_cookie(
            ACCESS_COOKIE,
            &grant.access_token,
            grant.expires_at.saturating_sub(now),
        ),
        session_cookie(
            REFRESH_COOKIE,
            &grant.refresh_token,
            grant.refresh_expires_at.saturating_sub(now),
        ),
    ]
}

/// `Authorization: Bearer` credential, either scheme case. Empty
/// values count as absent.
fn bearer_token(headers: &HeaderMap) -> Option<String> {
    let value = headers.get(AUTHORIZATION)?.to_str().ok()?.trim().to_owned();
    let token = value
        .strip_prefix("Bearer ")
        .or_else(|| value.strip_prefix("bearer "))?;
    let token = token.trim();
    (!token.is_empty()).then(|| token.to_owned())
}

/// Whether session cookies are presented (valid or not). Cookie
/// writes require an exact Origin on that basis alone.
pub(crate) fn has_session_cookies(headers: &HeaderMap) -> bool {
    headers.get_all(COOKIE).iter().any(|value| {
        value.to_str().is_ok_and(|text| {
            text.split(';').any(|pair| {
                matches!(
                    pair.split_once('=').map(|(name, _)| name.trim()),
                    Some(ACCESS_COOKIE | REFRESH_COOKIE)
                )
            })
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASIC_YAML: &str = "dashboard:\n  public_url: https://dash.example.com\n  basic_auth:\n    username: op\n    password: s3cret!\n";

    fn test_home(auth_yaml: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.yaml"), auth_yaml).expect("write config");
        dir
    }

    fn authed_state(dir: &tempfile::TempDir) -> HttpState {
        let auth =
            crate::dashboard_auth::load_with_env(dir.path(), &std::collections::HashMap::new())
                .expect("auth loads");
        std::sync::Arc::new(
            crate::state::RuntimeState::new(std::process::id(), dir.path().to_path_buf())
                .with_dashboard_auth(auth),
        )
    }

    /// Test middleware: pin the proxy peer for one listener, so
    /// limiter buckets stay hermetic without trusting forwarding
    /// headers.
    async fn inject_peer(
        State(peer): State<[u8; 4]>,
        mut request: Request<axum::body::Body>,
    ) -> Request<axum::body::Body> {
        request
            .extensions_mut()
            .insert(MockConnectInfo(SocketAddr::from((peer, 5000))));
        request
    }

    /// Serve the routes on an ephemeral port behind the peer middleware.
    async fn serve(state: HttpState, peer: [u8; 4]) -> (String, tokio::task::JoinHandle<()>) {
        let app = routes()
            .with_state(state)
            .layer(axum::middleware::map_request_with_state(peer, inject_peer));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("ephemeral bind");
        let base = format!("http://{}", listener.local_addr().expect("local addr"));
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (base, server)
    }

    fn client() -> reqwest::Client {
        reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("client")
    }

    fn set_cookies(response: &reqwest::Response) -> Vec<String> {
        response
            .headers()
            .get_all(SET_COOKIE)
            .iter()
            .map(|value| value.to_str().expect("ascii cookie").to_owned())
            .collect()
    }

    fn cookie_pair(set_cookie: &str) -> (String, String) {
        let (pair, _) = set_cookie.split_once(';').unwrap_or((set_cookie, ""));
        let (name, value) = pair.split_once('=').expect("name=value");
        (name.to_owned(), value.to_owned())
    }

    #[tokio::test]
    async fn dashboard_password_login_contract() {
        let dir = test_home(BASIC_YAML);
        let (base, server) = serve(authed_state(&dir), [127, 0, 0, 11]).await;
        let client = client();

        // Valid login: ok, echoed safe next, session cookie pair.
        let login = client
            .post(format!("{base}/auth/password-login"))
            .json(&serde_json::json!({
                "provider": "basic",
                "username": "op",
                "password": "s3cret!",
                "next": "/dash",
            }))
            .send()
            .await
            .expect("login posts");
        assert_eq!(login.status(), 200);
        assert_eq!(
            login.headers().get(CACHE_CONTROL).expect("no-store"),
            "no-store"
        );
        let body: serde_json::Value = login.json().await.expect("json");
        assert_eq!(body, serde_json::json!({ "ok": true, "next": "/dash" }));

        // Unsafe next falls back to root.
        let login = client
            .post(format!("{base}/auth/password-login"))
            .json(&serde_json::json!({
                "provider": "basic",
                "username": "op",
                "password": "s3cret!",
                "next": "//evil.example.com",
            }))
            .send()
            .await
            .expect("login posts");
        assert_eq!(login.status(), 200);
        let cookies = set_cookies(&login);
        assert_eq!(cookies.len(), 2);
        let names: Vec<String> = cookies.iter().map(|cookie| cookie_pair(cookie).0).collect();
        assert!(names.contains(&ACCESS_COOKIE.to_owned()), "{names:?}");
        assert!(names.contains(&REFRESH_COOKIE.to_owned()), "{names:?}");
        for cookie in &cookies {
            for flag in ["HttpOnly", "Secure", "SameSite=Lax", "Path=/", "Max-Age="] {
                assert!(cookie.contains(flag), "{flag} in {cookie}");
            }
            assert!(!cookie.contains("Domain="), "host-only {cookie}");
        }
        let body: serde_json::Value = login.json().await.expect("json");
        assert_eq!(body["next"], "/");

        // Wrong credentials refuse without detail.
        let denied = client
            .post(format!("{base}/auth/password-login"))
            .json(&serde_json::json!({
                "provider": "basic",
                "username": "op",
                "password": "wrong",
            }))
            .send()
            .await
            .expect("login posts");
        assert_eq!(denied.status(), 401);
        let body: serde_json::Value = denied.json().await.expect("json");
        assert_eq!(body, serde_json::json!({ "detail": "Invalid credentials" }));

        // Unknown providers and malformed bodies never reach the KDF.
        let unknown = client
            .post(format!("{base}/auth/password-login"))
            .json(&serde_json::json!({
                "provider": "saml",
                "username": "op",
                "password": "s3cret!",
            }))
            .send()
            .await
            .expect("login posts");
        assert_eq!(unknown.status(), 404);
        let body: serde_json::Value = unknown.json().await.expect("json");
        assert_eq!(body, serde_json::json!({ "detail": "Unknown provider" }));
        let malformed = client
            .post(format!("{base}/auth/password-login"))
            .header("content-type", "application/json")
            .body("{not json")
            .send()
            .await
            .expect("login posts");
        assert_eq!(malformed.status(), 400);

        // Oversized bodies refuse past the 64 KiB cap.
        let huge = client
            .post(format!("{base}/auth/password-login"))
            .header("content-type", "application/json")
            .body(format!(
                "{{\"provider\":\"basic\",\"username\":\"op\",\"password\":\"{}\"}}",
                "x".repeat(70 * 1024)
            ))
            .send()
            .await
            .expect("login posts");
        assert_eq!(huge.status(), 413);
        server.abort();
    }

    #[tokio::test]
    async fn dashboard_password_is_rate_limited() {
        let dir = test_home(BASIC_YAML);
        let (base, server) = serve(authed_state(&dir), [127, 0, 0, 12]).await;
        let client = client();

        for attempt in 1..=10 {
            let login = client
                .post(format!("{base}/auth/password-login"))
                .json(&serde_json::json!({
                    "provider": "basic",
                    "username": "op",
                    "password": "s3cret!",
                }))
                .send()
                .await
                .expect("login posts");
            assert_eq!(login.status(), 200, "attempt {attempt}");
        }
        let limited = client
            .post(format!("{base}/auth/password-login"))
            .json(&serde_json::json!({
                "provider": "basic",
                "username": "op",
                "password": "s3cret!",
            }))
            .send()
            .await
            .expect("login posts");
        assert_eq!(limited.status(), 429);
        let body: serde_json::Value = limited.json().await.expect("json");
        assert_eq!(
            body,
            serde_json::json!({ "detail": "Too many login attempts. Try again shortly." })
        );
        server.abort();
    }

    #[tokio::test]
    async fn dashboard_logout_revokes_family() {
        use crate::dashboard_auth::Channel;

        let dir = test_home(BASIC_YAML);
        let state = authed_state(&dir);
        let (base, server) = serve(state.clone(), [127, 0, 0, 13]).await;
        let client = client();

        let login = client
            .post(format!("{base}/auth/password-login"))
            .json(&serde_json::json!({
                "provider": "basic",
                "username": "op",
                "password": "s3cret!",
            }))
            .send()
            .await
            .expect("login posts");
        assert_eq!(login.status(), 200);
        let pairs: Vec<(String, String)> = set_cookies(&login)
            .iter()
            .map(|cookie| cookie_pair(cookie))
            .collect();
        let value = |name: &str| {
            pairs
                .iter()
                .find(|(key, _)| key == name)
                .expect("cookie set")
                .1
                .clone()
        };
        let access = value(ACCESS_COOKIE);
        let cookie_header = pairs
            .iter()
            .map(|(name, val)| format!("{name}={val}"))
            .collect::<Vec<_>>()
            .join("; ");
        assert!(
            state
                .dashboard_auth()
                .verify(&access, Channel::Browser)
                .is_some(),
            "fresh session verifies"
        );

        // Logout revokes the family, expires both session
        // cookies plus any PKCE handle, 302s.
        let logout = client
            .post(format!("{base}/auth/logout"))
            .header("cookie", &cookie_header)
            .send()
            .await
            .expect("logout posts");
        assert_eq!(logout.status(), 302);
        assert_eq!(logout.headers().get(LOCATION).expect("location"), "/login");
        let cleared = set_cookies(&logout);
        assert_eq!(cleared.len(), 3);
        for cookie in &cleared {
            assert!(cookie.contains("Max-Age=0"), "cleared {cookie}");
            assert!(cookie.contains("Path=/"), "exact path {cookie}");
        }
        for name in ["hermes_session_at", "hermes_session_rt", oauth::PKCE_COOKIE] {
            assert!(
                cleared.iter().any(|cookie| cookie.starts_with(name)),
                "expires {name}: {cleared:?}"
            );
        }
        assert!(
            state
                .dashboard_auth()
                .verify(&access, Channel::Browser)
                .is_none(),
            "revoked session stops verifying"
        );

        // Cookieless logout answers the same fixed 302.
        let bare = client
            .post(format!("{base}/auth/logout"))
            .send()
            .await
            .expect("logout posts");
        assert_eq!(bare.status(), 302);

        // A non-UTF-8 Cookie header is a generic 400.
        let garbage = client
            .post(format!("{base}/auth/logout"))
            .header(
                "cookie",
                reqwest::header::HeaderValue::from_bytes(&[0xff]).expect("raw"),
            )
            .send()
            .await
            .expect("logout posts");
        assert_eq!(garbage.status(), 400);
        server.abort();
    }

    #[tokio::test]
    async fn dashboard_auth_providers_lists_basic_and_empty() {
        let dir = test_home(BASIC_YAML);
        let (base, server) = serve(authed_state(&dir), [127, 0, 0, 14]).await;
        let client = client();

        let providers = client
            .get(format!("{base}/api/auth/providers"))
            .send()
            .await
            .expect("providers get");
        assert_eq!(providers.status(), 200);
        let body: serde_json::Value = providers.json().await.expect("json");
        assert_eq!(
            body,
            serde_json::json!({
                "providers": [{
                    "name": "basic",
                    "display_name": "Username & Password",
                    "supports_password": true,
                }]
            })
        );
        server.abort();

        // Token-only and off serve an empty array.
        let dir = test_home("{}\n");
        let (base, server) = serve(authed_state(&dir), [127, 0, 0, 15]).await;
        let providers = client
            .get(format!("{base}/api/auth/providers"))
            .send()
            .await
            .expect("providers get");
        assert_eq!(providers.status(), 200);
        let body: serde_json::Value = providers.json().await.expect("json");
        assert_eq!(body, serde_json::json!({ "providers": [] }));
        server.abort();
    }

    #[tokio::test]
    async fn dashboard_auth_login_redirect_validates_next() {
        let dir = test_home(BASIC_YAML);
        let (base, server) = serve(authed_state(&dir), [127, 0, 0, 16]).await;
        let client = client();

        // Basic redirects to the login page with the encoded safe next.
        let redirect = client
            .get(format!("{base}/auth/login?provider=basic&next=/dash"))
            .send()
            .await
            .expect("login get");
        assert_eq!(redirect.status(), 302);
        assert_eq!(
            redirect.headers().get(LOCATION).expect("location"),
            "/login?next=%2Fdash"
        );

        // Unsafe next falls back to root before encoding.
        let redirect = client
            .get(format!(
                "{base}/auth/login?provider=basic&next=//evil.example.com"
            ))
            .send()
            .await
            .expect("login get");
        assert_eq!(redirect.status(), 302);
        assert_eq!(
            redirect.headers().get(LOCATION).expect("location"),
            "/login?next=%2F"
        );

        // Unknown and missing providers are 404.
        for query in ["provider=saml&next=/dash", "next=/dash"] {
            let unknown = client
                .get(format!("{base}/auth/login?{query}"))
                .send()
                .await
                .expect("login get");
            assert_eq!(unknown.status(), 404, "{query}");
            let body: serde_json::Value = unknown.json().await.expect("json");
            assert_eq!(body, serde_json::json!({ "detail": "Unknown provider" }));
        }
        server.abort();
    }

    #[tokio::test]
    async fn dashboard_login_page_renders_form_and_explanation() {
        let dir = test_home(BASIC_YAML);
        let (base, server) = serve(authed_state(&dir), [127, 0, 0, 17]).await;
        let client = client();

        // Basic renders a form with the escaped next, no-referrer.
        let page = client
            .get(format!("{base}/login?next=/dash"))
            .send()
            .await
            .expect("login get");
        assert_eq!(page.status(), 200);
        assert_eq!(
            page.headers().get(REFERRER_POLICY).expect("referrer"),
            "no-referrer"
        );
        assert!(
            page.headers()
                .get(CONTENT_TYPE)
                .expect("content type")
                .to_str()
                .expect("ascii")
                .starts_with("text/html")
        );
        let html = page.text().await.expect("html");
        assert!(html.contains("<form"), "form rendered");
        assert!(html.contains("value=\"/dash\""), "next echoed");

        // Server errors render fixed text; unknown codes echo nothing.
        let page = client
            .get(format!("{base}/login?error=invalid"))
            .send()
            .await
            .expect("login get");
        let html = page.text().await.expect("html");
        assert!(html.contains("Invalid username or password."));
        let page = client
            .get(format!("{base}/login?error=<script>alert(1)</script>"))
            .send()
            .await
            .expect("login get");
        let html = page.text().await.expect("html");
        assert!(!html.contains("<script>alert(1)"), "error never echoed");
        server.abort();

        // No provider renders an access explanation, never a form.
        let dir = test_home("{}\n");
        let (base, server) = serve(authed_state(&dir), [127, 0, 0, 18]).await;
        let page = client
            .get(format!("{base}/login"))
            .send()
            .await
            .expect("login get");
        assert_eq!(page.status(), 200);
        let html = page.text().await.expect("html");
        assert!(!html.contains("<form"), "no form without provider");
        assert!(html.contains("not configured"), "explanation rendered");
        server.abort();
    }

    #[tokio::test]
    async fn dashboard_logout_with_verified_family_revokes() {
        use crate::dashboard_auth::{Channel, Identity};

        let dir = test_home(BASIC_YAML);
        let state = authed_state(&dir);
        let grant = state
            .dashboard_auth()
            .mint(
                Identity {
                    user_id: "op".to_owned(),
                    email: String::new(),
                    display_name: "op".to_owned(),
                    org_id: String::new(),
                    provider: "basic".to_owned(),
                },
                Channel::Browser,
                None,
            )
            .expect("mint");
        let mut request = Request::builder()
            .method("POST")
            .uri("/auth/logout")
            .body(axum::body::Body::empty())
            .expect("request");
        request.extensions_mut().insert(VerifiedDashboard {
            identity: grant.identity.clone(),
            expires_at: grant.expires_at,
            family: Some(grant.family.clone()),
            channel: Some(Channel::Browser),
        });
        let response = post_logout(State(state.clone()), request).await;
        assert_eq!(response.status(), StatusCode::FOUND);
        assert!(
            !state.dashboard_auth().family_active(&grant.family),
            "verified family revoked"
        );
    }

    #[test]
    fn dashboard_safe_next_rejects_nested_encodings() {
        for safe in [
            "/",
            "/dash",
            "/a/b",
            "/dash?tab=1",
            "/a%2Fb",
            "/%2e%2e/%2e%2e/evil",
        ] {
            assert_eq!(safe_next_path(safe).as_deref(), Some(safe), "{safe}");
        }
        for unsafe_next in [
            "",
            "dash",
            "//evil.example.com",
            "/\\evil",
            "/a b",
            "/a@b",
            "/a:b",
            "http://evil.example.com",
            "/%2Fevil",
            "/%252Fevil",
            "/%5cevil",
            "/100%sure",
        ] {
            assert_eq!(safe_next_path(unsafe_next), None, "{unsafe_next}");
        }
    }

    #[test]
    fn dashboard_auth_public_routes_are_exact() {
        for path in [
            "/login",
            "/api/auth/providers",
            "/auth/login",
            "/auth/callback",
            "/auth/native/authorize",
        ] {
            assert!(is_public(&Method::GET, path), "{path}");
            assert!(!is_public(&Method::POST, path), "POST {path}");
        }
        for path in ["/auth/native/token", "/auth/native/refresh"] {
            assert!(is_public(&Method::POST, path), "{path}");
            assert!(!is_public(&Method::GET, path), "GET {path}");
        }
        for (method, path) in [
            (Method::POST, "/auth/password-login"),
            (Method::POST, "/auth/logout"),
            (Method::POST, "/api/webapp/window-ticket"),
            (Method::POST, "/webapp/window-session"),
            (Method::GET, "/"),
            (Method::GET, "/api/status"),
            (Method::GET, "/login/"),
            (Method::GET, "/api/auth/providers/"),
            (Method::GET, "/auth/native/token"),
            (Method::POST, "/auth/native/authorize"),
        ] {
            assert!(!is_public(&method, path), "{method} {path}");
        }
    }

    #[test]
    fn dashboard_peer_ip_prefers_connect_info() {
        // No extension: the loopback default.
        let bare = Request::builder()
            .uri("/")
            .body(axum::body::Body::empty())
            .expect("request");
        assert_eq!(peer_ip(&bare), IpAddr::from([127, 0, 0, 1]));

        // Mock peer honored; real ConnectInfo wins over the mock.
        let mut mocked = Request::builder()
            .uri("/")
            .body(axum::body::Body::empty())
            .expect("request");
        mocked
            .extensions_mut()
            .insert(MockConnectInfo(SocketAddr::from(([10, 0, 0, 9], 5000))));
        assert_eq!(peer_ip(&mocked), IpAddr::from([10, 0, 0, 9]));
        mocked
            .extensions_mut()
            .insert(ConnectInfo(SocketAddr::from(([192, 168, 1, 2], 5001))));
        assert_eq!(peer_ip(&mocked), IpAddr::from([192, 168, 1, 2]));
    }
}
