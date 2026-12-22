//! Dashboard webapp window handoff (06-W1).
//!
//! Second-window grants: `POST /api/webapp/window-ticket` mints
//! a short-lived ticket bound to an exact origin plus either a
//! browser session family or the loopback credential generation,
//! and `POST /webapp/window-session` redeems it once for the
//! child window. Tickets never travel in URLs; the store keeps
//! digests only. Mounted through the auth router, so every
//! response carries `Cache-Control: no-store`.

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, Request, StatusCode, header::ORIGIN};
use axum::response::{IntoResponse, Response};

use crate::dashboard_auth::{Channel, WindowBinding, WindowRedeem, token_digest};
use crate::http::HttpState;

/// Redeem ticket header: exactly one required; the query string
/// is never consulted for the ticket.
const WINDOW_TICKET_HEADER: HeaderName = HeaderName::from_static("x-hermes-window-ticket");

/// Pinned redeem refusal: the header gate (missing, duplicate, or
/// mismatched Origin; missing or duplicate ticket header).
const SAME_ORIGIN_DETAIL: &str = "Webapp window handoff requires a same-origin request";
/// Pinned redeem refusal: unknown, expired, used, or wrong-family ticket.
const EXPIRED_DETAIL: &str = "Webapp window link expired or was already used; open a new window";
/// Mint refusal: the modifying mint needs one valid Origin.
const MINT_ORIGIN_DETAIL: &str = "Window ticket request requires an Origin header";
/// Mint refusal: no usable owner credential presented.
const MINT_AUTH_DETAIL: &str = "Window ticket requires a browser session or dashboard token";
/// Mint failure: the platform RNG failed, so no ticket minted.
const MINT_UNAVAILABLE_DETAIL: &str = "Window ticket service unavailable";

/// Normalized exact-origin equality: scheme plus lowercase host
/// plus effective port, so explicit default ports equal omitted
/// ones. The store calls this during redemption; http.rs keeps
/// its own private copy and stays out of scope.
pub(crate) fn origins_match(bound: &str, presented: &str) -> bool {
    match (origin_key(bound), origin_key(presented)) {
        (Some(left), Some(right)) => left == right,
        _ => false,
    }
}

/// Normalized origin identity: scheme plus lowercase host plus
/// effective port. http and https only; anything unparseable has
/// no identity.
fn origin_key(value: &str) -> Option<(String, String, u16)> {
    let url = reqwest::Url::parse(value.trim()).ok()?;
    if !matches!(url.scheme(), "http" | "https") {
        return None;
    }
    Some((
        url.scheme().to_owned(),
        url.host_str()?.to_lowercase(),
        url.port_or_known_default()?,
    ))
}

/// Exactly one Origin header with an http(s) URL value — the
/// modifying mint's CSRF anchor. Missing, duplicate,
/// unparseable, and non-HTTP(S) Origins all refuse.
fn request_origin(headers: &HeaderMap) -> Option<String> {
    let origins: Vec<_> = headers.get_all(ORIGIN).iter().collect();
    if origins.len() != 1 {
        return None;
    }
    let origin = origins[0].to_str().ok()?;
    origin_key(origin).map(|_| origin.trim().to_owned())
}

/// `POST /api/webapp/window-ticket`: mint one origin- and
/// owner-bound ticket. No body; any body is ignored. The mint
/// needs exactly one valid http(s) Origin; auth is the loopback
/// dashboard token or, on a gated listener, a verified Browser
/// session (native and provisioned callers 403). Session mints
/// bind the browser family; token mints bind the loopback
/// credential digest, so rotation invalidates them. The bound
/// origin is the configured origin when one exists, else the
/// request's validated Origin — off mode, and gated token-only
/// deployments, which configure no origin.
pub(crate) async fn post_window_ticket(
    State(state): State<HttpState>,
    request: Request<axum::body::Body>,
) -> Response {
    let auth = state.dashboard_auth();
    let headers = request.headers();
    let Some(origin) = request_origin(headers) else {
        return super::err(StatusCode::FORBIDDEN, MINT_ORIGIN_DETAIL);
    };
    if !auth.required() {
        if !crate::http::request_token_matches(&state, headers) {
            return super::err(StatusCode::FORBIDDEN, MINT_AUTH_DETAIL);
        }
        let Some(ticket) = auth.window_tickets().issue(
            origin,
            WindowBinding::Credential(token_digest(state.dashboard_session_token())),
        ) else {
            return super::err(StatusCode::SERVICE_UNAVAILABLE, MINT_UNAVAILABLE_DETAIL);
        };
        return (
            StatusCode::OK,
            Json(serde_json::json!({ "ticket": ticket })),
        )
            .into_response();
    }
    // Gated: a verified Browser session binds its family; anything
    // else falls back to the loopback token's credential binding.
    // The rotation cache is per-request — full rotate semantics,
    // but no cross-request replay sharing, since these handlers
    // run without the guard's shared GuardState.
    let rotations = super::RotationCache::new();
    let session = match super::verify_gated_request(auth, headers, &rotations) {
        super::GatedIdentity::Verified(verified, cookies)
            if verified.channel == Some(Channel::Browser) =>
        {
            verified.family.map(|family| (family, cookies))
        }
        _ => None,
    };
    let (binding, cookies) = match session {
        Some((family, cookies)) => (WindowBinding::Family(family), cookies),
        None => {
            if !crate::http::request_token_matches(&state, headers) {
                return super::err(StatusCode::FORBIDDEN, MINT_AUTH_DETAIL);
            }
            (
                WindowBinding::Credential(token_digest(state.dashboard_session_token())),
                Vec::new(),
            )
        }
    };
    let bound = auth
        .origin()
        .map(|url| url.as_str().to_owned())
        .unwrap_or(origin);
    let Some(ticket) = auth.window_tickets().issue(bound, binding) else {
        return super::err(StatusCode::SERVICE_UNAVAILABLE, MINT_UNAVAILABLE_DETAIL);
    };
    super::with_cookies(
        (
            StatusCode::OK,
            Json(serde_json::json!({ "ticket": ticket })),
        )
            .into_response(),
        &cookies,
    )
}

/// `POST /webapp/window-session`: redeem one ticket for the child
/// window. No body; the ticket rides exactly one
/// `X-Hermes-Window-Ticket` header beside exactly one Origin —
/// the query string is never consulted. Off mode returns the
/// dashboard token when the bound credential digest still
/// matches; gated mode needs the ticket's live Browser family
/// (cookies are shared between the windows) and returns ok with
/// no bearer. Only a fully valid redeem consumes the ticket.
pub(crate) async fn post_window_session(
    State(state): State<HttpState>,
    request: Request<axum::body::Body>,
) -> Response {
    let auth = state.dashboard_auth();
    let headers = request.headers();
    let origins: Vec<_> = headers.get_all(ORIGIN).iter().collect();
    let tickets: Vec<_> = headers.get_all(&WINDOW_TICKET_HEADER).iter().collect();
    if origins.len() != 1 || tickets.len() != 1 {
        return super::err(StatusCode::FORBIDDEN, SAME_ORIGIN_DETAIL);
    }
    let (Some(presented_origin), Some(ticket)) =
        (origins[0].to_str().ok(), tickets[0].to_str().ok())
    else {
        return super::err(StatusCode::FORBIDDEN, SAME_ORIGIN_DETAIL);
    };
    if !auth.required() {
        let presented = WindowBinding::Credential(token_digest(state.dashboard_session_token()));
        return match auth
            .window_tickets()
            .redeem(ticket, presented_origin, &presented, &|family| {
                auth.family_active(family)
            }) {
            WindowRedeem::Accepted => (
                StatusCode::OK,
                Json(serde_json::json!({ "token": state.dashboard_session_token() })),
            )
                .into_response(),
            WindowRedeem::WrongOrigin => super::err(StatusCode::FORBIDDEN, SAME_ORIGIN_DETAIL),
            WindowRedeem::Rejected => super::err(StatusCode::FORBIDDEN, EXPIRED_DETAIL),
        };
    }
    // Gated: the ticket must name the verified Browser family,
    // which must still be live. Anonymous, native, and
    // provisioned callers present a dummy binding that can never
    // match (real families are 43-char nonces), so only the
    // expired detail — or the origin detail for a live ticket
    // under a wrong Origin — ever answers. Rotation replacements
    // ride along like the guard's, and nothing else touches
    // cookies.
    let rotations = super::RotationCache::new();
    let (presented, cookies) = match super::verify_gated_request(auth, headers, &rotations) {
        super::GatedIdentity::Verified(verified, cookies)
            if verified.channel == Some(Channel::Browser) =>
        {
            match verified.family {
                Some(family) => (WindowBinding::Family(family), cookies),
                None => (WindowBinding::Family(String::new()), cookies),
            }
        }
        _ => (WindowBinding::Family(String::new()), Vec::new()),
    };
    let response =
        match auth
            .window_tickets()
            .redeem(ticket, presented_origin, &presented, &|family| {
                auth.family_active(family)
            }) {
            WindowRedeem::Accepted => {
                (StatusCode::OK, Json(serde_json::json!({ "ok": true }))).into_response()
            }
            WindowRedeem::WrongOrigin => super::err(StatusCode::FORBIDDEN, SAME_ORIGIN_DETAIL),
            WindowRedeem::Rejected => super::err(StatusCode::FORBIDDEN, EXPIRED_DETAIL),
        };
    super::with_cookies(response, &cookies)
}

/// Pinned child-shell Content Security Policy: nothing loads or
/// frames by default; only the self-hosted script and self
/// fetches run.
const WINDOW_PAGE_CSP: &str = "default-src 'none'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'";

/// Static child-window shell: fully fixed HTML naming only the
/// self-hosted window script. The handler takes no request input
/// at all, so no query, header, or cookie value can ever
/// interpolate into the page.
const WINDOW_PAGE_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Opening Hermes</title>
<script src="/assets/dashboard-window.js" defer></script>
</head>
<body>
<main>
<h1>Opening Hermes</h1>
<p id="hermes-window-status">Authorizing this Hermes window…</p>
</main>
</body>
</html>
"#;

/// `GET /webapp/window`: anonymous child-window shell. The page
/// carries no credential; the child clears its channel fragment
/// and redeems its ticket out-of-band over the BroadcastChannel
/// handoff. `Cache-Control: no-store` rides the auth router's
/// response layer like the W1 handlers.
pub(crate) async fn get_window() -> Response {
    (
        [
            (axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (axum::http::header::CONTENT_SECURITY_POLICY, WINDOW_PAGE_CSP),
            (axum::http::header::REFERRER_POLICY, "no-referrer"),
        ],
        WINDOW_PAGE_HTML,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::dashboard_auth::{Channel, DashboardAuth, Identity};

    const BASIC_YAML: &str = "dashboard:\n  public_url: https://dash.example.com\n  basic_auth:\n    username: op\n    password: s3cret!\n";
    const ORIGIN: &str = "https://dash.example.com";
    const OFF_ORIGIN: &str = "http://127.0.0.1:9";

    fn test_identity() -> Identity {
        Identity {
            user_id: "op".to_owned(),
            email: String::new(),
            display_name: "op".to_owned(),
            org_id: String::new(),
            provider: "basic".to_owned(),
        }
    }

    fn with_auth(dir: &tempfile::TempDir, auth: DashboardAuth) -> HttpState {
        assert!(auth.required(), "fixture must gate");
        Arc::new(
            crate::state::RuntimeState::new(std::process::id(), dir.path().to_path_buf())
                .with_dashboard_auth(auth),
        )
    }

    fn gated_state() -> (tempfile::TempDir, HttpState) {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.yaml"), BASIC_YAML).expect("config");
        let auth =
            crate::dashboard_auth::load_with_env(dir.path(), &std::collections::HashMap::new())
                .expect("auth loads");
        assert!(auth.origin().is_some(), "fixture pins an origin");
        let state = with_auth(&dir, auth);
        (dir, state)
    }

    fn off_state() -> (tempfile::TempDir, HttpState) {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = Arc::new(crate::state::RuntimeState::new(
            std::process::id(),
            dir.path().to_path_buf(),
        ));
        assert!(!state.dashboard_auth().required(), "fixture stays off");
        (dir, state)
    }

    fn token_only_state() -> (tempfile::TempDir, HttpState, String) {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.yaml"), "{}\n").expect("config");
        let provisioned = "provisioned-bearer-fixture-0123456789".to_owned();
        assert!(provisioned.len() >= 32, "provisioned length");
        let env = std::collections::HashMap::from([(
            "HERMES_DASHBOARD_SESSION_TOKEN".to_owned(),
            provisioned.clone(),
        )]);
        let auth = crate::dashboard_auth::load_with_env(dir.path(), &env).expect("auth loads");
        assert!(auth.origin().is_none(), "token-only pins no origin");
        let state = with_auth(&dir, auth);
        (dir, state, provisioned)
    }

    fn session_cookies(grant: &crate::dashboard_auth::SessionGrant) -> String {
        format!(
            "hermes_session_at={}; hermes_session_rt={}",
            grant.access_token, grant.refresh_token
        )
    }

    fn post(path: &str) -> axum::http::request::Builder {
        Request::builder().method("POST").uri(path)
    }

    async fn status_and_json(response: Response) -> (StatusCode, serde_json::Value) {
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .expect("body reads");
        let body: serde_json::Value = serde_json::from_slice(&bytes).expect("json body");
        (status, body)
    }

    async fn mint(
        state: &HttpState,
        build: axum::http::request::Builder,
    ) -> (StatusCode, serde_json::Value) {
        let request = build
            .body(axum::body::Body::empty())
            .expect("mint request builds");
        let response = post_window_ticket(State(state.clone()), request).await;
        status_and_json(response).await
    }

    async fn redeem(
        state: &HttpState,
        build: axum::http::request::Builder,
    ) -> (StatusCode, serde_json::Value) {
        let request = build
            .body(axum::body::Body::empty())
            .expect("redeem request builds");
        let response = post_window_session(State(state.clone()), request).await;
        status_and_json(response).await
    }

    fn ticket_of(body: &serde_json::Value) -> String {
        let ticket = body["ticket"].as_str().expect("ticket string").to_owned();
        assert_eq!(ticket.len(), 43, "32-byte opaque nonce");
        assert_eq!(
            body.as_object().expect("object").len(),
            1,
            "only the ticket key: {body}"
        );
        ticket
    }

    /// Pinned W1 flow on a gated listener: issue, wrong origin,
    /// wrong family, correct redeem, replay — with the exact
    /// plan-pinned JSON shapes — plus logout invalidation.
    #[tokio::test]
    async fn webapp_window_ticket_is_owner_bound_and_single_use() {
        let (_dir, state) = gated_state();
        let auth = state.dashboard_auth();
        let first = auth
            .mint(test_identity(), Channel::Browser, None)
            .expect("family one mints");
        let second = auth
            .mint(test_identity(), Channel::Browser, None)
            .expect("family two mints");
        let one = session_cookies(&first);
        let two = session_cookies(&second);

        // Mint binds the browser family to the configured origin.
        let (status, body) = mint(
            &state,
            post("/api/webapp/window-ticket")
                .header("origin", ORIGIN)
                .header("cookie", &one),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let ticket = ticket_of(&body);

        // Wrong origin refuses without consuming the ticket.
        let (status, body) = redeem(
            &state,
            post("/webapp/window-session")
                .header("origin", "https://evil.example.com")
                .header("x-hermes-window-ticket", &ticket)
                .header("cookie", &one),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(
            body,
            serde_json::json!({"detail": "Webapp window handoff requires a same-origin request"}),
            "pinned origin detail, lowercase key"
        );

        // Wrong live family refuses without consuming either.
        let (status, body) = redeem(
            &state,
            post("/webapp/window-session")
                .header("origin", ORIGIN)
                .header("x-hermes-window-ticket", &ticket)
                .header("cookie", &two),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(
            body,
            serde_json::json!({"detail": "Webapp window link expired or was already used; open a new window"}),
            "pinned expired detail, lowercase key"
        );

        // Correct origin plus family redeems once: ok, no bearer,
        // no cookie changes (fresh access, so no rotation either).
        let request = post("/webapp/window-session")
            .header("origin", ORIGIN)
            .header("x-hermes-window-ticket", &ticket)
            .header("cookie", &one)
            .body(axum::body::Body::empty())
            .expect("redeem builds");
        let response = post_window_session(State(state.clone()), request).await;
        assert_eq!(
            response
                .headers()
                .get_all(axum::http::header::SET_COOKIE)
                .iter()
                .count(),
            0,
            "no cookie changes on clean redeem"
        );
        let (status, body) = status_and_json(response).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, serde_json::json!({"ok": true}));

        // Replay refuses: the ticket is spent.
        let (status, body) = redeem(
            &state,
            post("/webapp/window-session")
                .header("origin", ORIGIN)
                .header("x-hermes-window-ticket", &ticket)
                .header("cookie", &one),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(
            body,
            serde_json::json!({"detail": "Webapp window link expired or was already used; open a new window"}),
        );

        // Logout invalidates remaining tickets by family.
        let (status, body) = mint(
            &state,
            post("/api/webapp/window-ticket")
                .header("origin", ORIGIN)
                .header("cookie", &one),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let ticket = ticket_of(&body);
        auth.revoke_family(&first.family);
        let (status, body) = redeem(
            &state,
            post("/webapp/window-session")
                .header("origin", ORIGIN)
                .header("x-hermes-window-ticket", &ticket)
                .header("cookie", &one),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(
            body,
            serde_json::json!({"detail": "Webapp window link expired or was already used; open a new window"}),
        );
    }

    /// Store rules on a fake clock: 128-entry cap with the oldest
    /// evicted, 30 s expiry with exact boundaries, expired cleanup
    /// on issue, and validate-before-consume on every rejection.
    #[test]
    fn webapp_window_ticket_expiry_and_capacity() {
        use crate::dashboard_auth::WindowBinding;

        let now = Arc::new(AtomicU64::new(1_700_000_000));
        let auth = DashboardAuth::for_tests(now.clone(), 3600, 3600);
        let store = auth.window_tickets();
        let origin = "https://dash.example.com/".to_owned();
        let family = WindowBinding::Family("fam".to_owned());
        let live = |_: &str| true;
        let dead = |_: &str| false;

        // Unknown tickets reject without touching the store.
        assert!(matches!(
            store.redeem("no-such-ticket", &origin, &family, &live),
            WindowRedeem::Rejected
        ));
        assert_eq!(store.len_for_tests(), 0);

        // Fill the cap across two issue seconds: the 129th issue
        // must evict from the oldest second, never a newer row.
        let mut old = Vec::new();
        for _ in 0..64 {
            old.push(store.issue(origin.clone(), family.clone()).expect("issue"));
        }
        now.store(1_700_000_001, Ordering::SeqCst);
        let mut young = Vec::new();
        for _ in 0..64 {
            young.push(store.issue(origin.clone(), family.clone()).expect("issue"));
        }
        assert_eq!(store.len_for_tests(), 128);
        let overflow = store.issue(origin.clone(), family.clone()).expect("issue");
        assert_eq!(store.len_for_tests(), 128, "issue always succeeds at cap");
        let mut old_hits = 0;
        for ticket in &old {
            if matches!(
                store.redeem(ticket, &origin, &family, &live),
                WindowRedeem::Accepted
            ) {
                old_hits += 1;
            }
        }
        assert_eq!(old_hits, 63, "exactly the evicted oldest is gone");
        for ticket in &young {
            assert!(matches!(
                store.redeem(ticket, &origin, &family, &live),
                WindowRedeem::Accepted
            ));
        }
        assert!(matches!(
            store.redeem(&overflow, &origin, &family, &live),
            WindowRedeem::Accepted
        ));
        assert_eq!(store.len_for_tests(), 0, "accepted redeems pop");

        // 30 s expiry with exact boundaries: live just before,
        // dead at exactly issued + 30.
        now.store(2_000_000_000, Ordering::SeqCst);
        let live_edge = store.issue(origin.clone(), family.clone()).expect("issue");
        let dead_edge = store.issue(origin.clone(), family.clone()).expect("issue");
        now.store(2_000_000_029, Ordering::SeqCst);
        assert!(matches!(
            store.redeem(&live_edge, &origin, &family, &live),
            WindowRedeem::Accepted
        ));
        now.store(2_000_000_030, Ordering::SeqCst);
        assert!(matches!(
            store.redeem(&dead_edge, &origin, &family, &live),
            WindowRedeem::Rejected
        ));

        // Expired rows are pruned on the next issue, not on redeem
        // (the rejected dead edge above lingered until this prune).
        now.store(3_000_000_000, Ordering::SeqCst);
        for _ in 0..64 {
            store.issue(origin.clone(), family.clone()).expect("issue");
        }
        now.store(3_000_000_031, Ordering::SeqCst);
        store.issue(origin.clone(), family.clone()).expect("issue");
        assert_eq!(store.len_for_tests(), 1, "issue prunes expired first");

        // Every rejection validates before consuming: failed
        // attempts never spend a usable ticket.
        let ticket = store.issue(origin.clone(), family.clone()).expect("issue");
        assert!(matches!(
            store.redeem(&ticket, "https://other.example.com", &family, &live),
            WindowRedeem::WrongOrigin
        ));
        assert!(matches!(
            store.redeem(
                &ticket,
                &origin,
                &WindowBinding::Family("someone-else".to_owned()),
                &live
            ),
            WindowRedeem::Rejected
        ));
        assert!(matches!(
            store.redeem(&ticket, &origin, &family, &dead),
            WindowRedeem::Rejected
        ));
        assert!(matches!(
            store.redeem(&ticket, &origin, &family, &live),
            WindowRedeem::Accepted
        ));

        // Origin compare is scheme plus lowercase host plus
        // effective port: serialization and case never matter.
        for presented in [
            "https://dash.example.com",
            "HTTPS://DASH.EXAMPLE.COM:443",
            "https://dash.example.com/",
        ] {
            let ticket = store.issue(origin.clone(), family.clone()).expect("issue");
            assert!(
                matches!(
                    store.redeem(&ticket, presented, &family, &live),
                    WindowRedeem::Accepted
                ),
                "{presented}"
            );
        }
        // ...but scheme, host, and port all bind.
        for presented in [
            "http://dash.example.com/",
            "https://other.example.com/",
            "https://dash.example.com:8443/",
            "not a url",
        ] {
            let ticket = store.issue(origin.clone(), family.clone()).expect("issue");
            assert!(
                matches!(
                    store.redeem(&ticket, presented, &family, &live),
                    WindowRedeem::WrongOrigin
                ),
                "{presented}"
            );
        }

        // Credential-bound tickets compare digests, never families.
        let ticket = store
            .issue(origin.clone(), WindowBinding::Credential([7; 32]))
            .expect("issue");
        assert!(matches!(
            store.redeem(&ticket, &origin, &WindowBinding::Credential([9; 32]), &live),
            WindowRedeem::Rejected
        ));
        assert!(matches!(
            store.redeem(&ticket, &origin, &family, &live),
            WindowRedeem::Rejected
        ));
        assert!(matches!(
            store.redeem(&ticket, &origin, &WindowBinding::Credential([7; 32]), &live),
            WindowRedeem::Accepted
        ));
    }

    /// Mint refusals on a gated listener: native bearers,
    /// anonymous callers, and missing or invalid Origins.
    /// (Provisioned mint refusal lives with the token-only
    /// fixture below.)
    #[tokio::test]
    async fn webapp_window_ticket_mint_refusals() {
        let (_dir, state) = gated_state();
        let auth = state.dashboard_auth();
        let native = auth
            .mint(test_identity(), Channel::Native, None)
            .expect("native mints");
        let browser = auth
            .mint(test_identity(), Channel::Browser, None)
            .expect("browser mints");
        let cookies = session_cookies(&browser);
        let auth_detail = serde_json::json!({"detail": "Window ticket requires a browser session or dashboard token"});
        let origin_detail =
            serde_json::json!({"detail": "Window ticket request requires an Origin header"});

        // Native bearers lack a browser session: 403.
        let (status, body) = mint(
            &state,
            post("/api/webapp/window-ticket")
                .header("origin", ORIGIN)
                .header("authorization", format!("Bearer {}", native.access_token)),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body, auth_detail);

        // Anonymous mint refuses even with an Origin.
        let (status, body) = mint(
            &state,
            post("/api/webapp/window-ticket").header("origin", ORIGIN),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body, auth_detail);

        // Missing, invalid, and non-HTTP(S) Origins refuse.
        for build in [
            post("/api/webapp/window-ticket").header("cookie", &cookies),
            post("/api/webapp/window-ticket")
                .header("origin", "not a url")
                .header("cookie", &cookies),
            post("/api/webapp/window-ticket")
                .header("origin", "ftp://dash.example.com/")
                .header("cookie", &cookies),
        ] {
            let (status, body) = mint(&state, build).await;
            assert_eq!(status, StatusCode::FORBIDDEN);
            assert_eq!(body, origin_detail);
        }
        let mut duplicate = post("/api/webapp/window-ticket")
            .header("origin", ORIGIN)
            .header("cookie", &cookies)
            .body(axum::body::Body::empty())
            .expect("mint builds");
        duplicate.headers_mut().append(
            axum::http::header::ORIGIN,
            axum::http::HeaderValue::from_static(ORIGIN),
        );
        let response = post_window_ticket(State(state.clone()), duplicate).await;
        let (status, body) = status_and_json(response).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body, origin_detail);
    }

    /// Off-mode handoff: the loopback token mints, redeem returns
    /// the dashboard token itself, and the header gate holds.
    #[tokio::test]
    async fn webapp_window_ticket_off_mode_returns_token() {
        let (_dir, state) = off_state();
        let token = state.dashboard_session_token().to_owned();
        let bearer = format!("Bearer {token}");
        let origin_detail =
            serde_json::json!({"detail": "Webapp window handoff requires a same-origin request"});
        let expired_detail = serde_json::json!({"detail": "Webapp window link expired or was already used; open a new window"});

        // Anonymous mint refuses even with an Origin.
        let (status, body) = mint(
            &state,
            post("/api/webapp/window-ticket").header("origin", OFF_ORIGIN),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(
            body,
            serde_json::json!({"detail": "Window ticket requires a browser session or dashboard token"})
        );

        // Token mint succeeds; any request body is ignored.
        let request = post("/api/webapp/window-ticket")
            .header("origin", OFF_ORIGIN)
            .header("authorization", &bearer)
            .body(axum::body::Body::from(r#"{"ignored":true}"#))
            .expect("mint builds");
        let (status, body) =
            status_and_json(post_window_ticket(State(state.clone()), request).await).await;
        assert_eq!(status, StatusCode::OK);
        let ticket = ticket_of(&body);

        // Redeem returns the dashboard session token itself.
        let (status, body) = redeem(
            &state,
            post("/webapp/window-session")
                .header("origin", OFF_ORIGIN)
                .header("x-hermes-window-ticket", &ticket),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, serde_json::json!({"token": token}));

        // Replay refuses.
        let (status, body) = redeem(
            &state,
            post("/webapp/window-session")
                .header("origin", OFF_ORIGIN)
                .header("x-hermes-window-ticket", &ticket),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body, expired_detail);

        // Wrong origin refuses without consuming; the retry works.
        let (status, body) = mint(
            &state,
            post("/api/webapp/window-ticket")
                .header("origin", OFF_ORIGIN)
                .header("authorization", &bearer),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let ticket = ticket_of(&body);
        let (status, body) = redeem(
            &state,
            post("/webapp/window-session")
                .header("origin", "https://evil.example.com")
                .header("x-hermes-window-ticket", &ticket),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body, origin_detail);
        let (status, body) = redeem(
            &state,
            post("/webapp/window-session")
                .header("origin", OFF_ORIGIN)
                .header("x-hermes-window-ticket", &ticket),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, serde_json::json!({"token": token}));

        // Header gate: duplicate Origin, duplicate ticket, missing
        // ticket, query-only ticket, and non-UTF-8 Origin all
        // refuse — without consuming the live ticket.
        let (status, body) = mint(
            &state,
            post("/api/webapp/window-ticket")
                .header("origin", OFF_ORIGIN)
                .header("authorization", &bearer),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let ticket = ticket_of(&body);
        let mut duplicate_origin = post("/webapp/window-session")
            .header("origin", OFF_ORIGIN)
            .header("x-hermes-window-ticket", &ticket)
            .body(axum::body::Body::empty())
            .expect("redeem builds");
        duplicate_origin.headers_mut().append(
            axum::http::header::ORIGIN,
            axum::http::HeaderValue::from_static(OFF_ORIGIN),
        );
        let (status, body) =
            status_and_json(post_window_session(State(state.clone()), duplicate_origin).await)
                .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body, origin_detail);
        let mut duplicate_ticket = post("/webapp/window-session")
            .header("origin", OFF_ORIGIN)
            .header("x-hermes-window-ticket", &ticket)
            .body(axum::body::Body::empty())
            .expect("redeem builds");
        duplicate_ticket.headers_mut().append(
            WINDOW_TICKET_HEADER.clone(),
            axum::http::HeaderValue::from_str(&ticket).expect("ticket value"),
        );
        let (status, body) =
            status_and_json(post_window_session(State(state.clone()), duplicate_ticket).await)
                .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body, origin_detail);
        let (status, body) = redeem(
            &state,
            post("/webapp/window-session").header("origin", OFF_ORIGIN),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body, origin_detail);
        let (status, body) = redeem(
            &state,
            post(&format!("/webapp/window-session?ticket={ticket}")).header("origin", OFF_ORIGIN),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body, origin_detail, "tickets never come from the query");
        let mut garbage_origin = post("/webapp/window-session")
            .header("x-hermes-window-ticket", &ticket)
            .body(axum::body::Body::empty())
            .expect("redeem builds");
        garbage_origin.headers_mut().append(
            axum::http::header::ORIGIN,
            axum::http::HeaderValue::from_bytes(&[0xff]).expect("raw value"),
        );
        let (status, body) =
            status_and_json(post_window_session(State(state.clone()), garbage_origin).await).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(body, origin_detail);

        // None of that consumed the ticket — and a bogus query
        // beside a valid header is ignored entirely.
        let (status, body) = redeem(
            &state,
            post("/webapp/window-session?ticket=bogus&x-hermes-window-ticket=bogus")
                .header("origin", OFF_ORIGIN)
                .header("x-hermes-window-ticket", &ticket),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, serde_json::json!({"token": token}));
    }

    /// Token-only gated mode: no configured origin, so loopback
    /// mints bind the request Origin — but gated redeem needs a
    /// Browser family, which cannot exist there. Provisioned
    /// bearers lack a browser session and 403.
    #[tokio::test]
    async fn webapp_window_ticket_token_only_binds_request_origin() {
        let (_dir, state, provisioned) = token_only_state();
        let loopback = format!("Bearer {}", state.dashboard_session_token());

        let (status, body) = mint(
            &state,
            post("/api/webapp/window-ticket")
                .header("origin", OFF_ORIGIN)
                .header("authorization", format!("Bearer {provisioned}")),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(
            body,
            serde_json::json!({"detail": "Window ticket requires a browser session or dashboard token"})
        );

        // The loopback token mints against the request Origin.
        let (status, body) = mint(
            &state,
            post("/api/webapp/window-ticket")
                .header("origin", OFF_ORIGIN)
                .header("authorization", &loopback),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let ticket = ticket_of(&body);

        // ...but gated redeem needs a live Browser family: with
        // none in existence the ticket cannot redeem.
        let (status, body) = redeem(
            &state,
            post("/webapp/window-session")
                .header("origin", OFF_ORIGIN)
                .header("x-hermes-window-ticket", &ticket),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(
            body,
            serde_json::json!({"detail": "Webapp window link expired or was already used; open a new window"}),
        );
    }

    /// Mount proof: both exact routes serve through the auth
    /// router with the router's no-store layer (the handlers set
    /// no caching themselves).
    #[tokio::test]
    async fn webapp_window_ticket_routes_mount_with_no_store() {
        let (_dir, state) = off_state();
        let app = crate::dashboard_auth_routes::routes().with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let base = format!("http://{}", listener.local_addr().expect("addr"));
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("client");
        let token = state.dashboard_session_token().to_owned();

        let minted = client
            .post(format!("{base}/api/webapp/window-ticket"))
            .header("origin", OFF_ORIGIN)
            .header("authorization", format!("Bearer {token}"))
            .send()
            .await
            .expect("mint posts");
        assert_eq!(minted.status(), reqwest::StatusCode::OK);
        assert_eq!(
            minted.headers().get("cache-control").expect("no-store"),
            "no-store"
        );
        let body: serde_json::Value = minted.json().await.expect("json");
        let ticket = body["ticket"].as_str().expect("ticket").to_owned();

        let redeemed = client
            .post(format!("{base}/webapp/window-session"))
            .header("origin", OFF_ORIGIN)
            .header("x-hermes-window-ticket", &ticket)
            .send()
            .await
            .expect("redeem posts");
        assert_eq!(redeemed.status(), reqwest::StatusCode::OK);
        assert_eq!(
            redeemed.headers().get("cache-control").expect("no-store"),
            "no-store"
        );
        let body: serde_json::Value = redeemed.json().await.expect("json");
        assert_eq!(body, serde_json::json!({"token": token}));
        server.abort();
    }

    /// W2 child shell: anonymous `GET /webapp/window` serves the
    /// static handoff page — pinned security headers, the child
    /// script tag, no credential value, and zero interpolation
    /// of the evil query — through the mounted auth router.
    #[tokio::test]
    async fn webapp_window_page_exposes_no_secret() {
        use axum::http::Method;

        assert!(
            crate::dashboard_auth_routes::is_public(&Method::GET, "/webapp/window"),
            "child shell is anonymous by design"
        );
        assert!(
            !crate::dashboard_auth_routes::is_public(&Method::POST, "/webapp/window"),
            "exact GET only"
        );
        let (_dir, state) = off_state();
        let app = crate::dashboard_auth_routes::routes().with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let base = format!("http://{}", listener.local_addr().expect("addr"));
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("client");
        let token = state.dashboard_session_token().to_owned();
        let evil = "%3Cscript%3Ealert(document.cookie)%3C/script%3E";

        let resp = client
            .get(format!("{base}/webapp/window?next={evil}&token={evil}"))
            .send()
            .await
            .expect("child page loads");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let headers = resp.headers().clone();
        assert_eq!(headers.get("cache-control").expect("no-store"), "no-store");
        assert_eq!(
            headers.get("content-security-policy").expect("pinned csp"),
            "default-src 'none'; script-src 'self'; connect-src 'self'; \
             frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
        );
        assert_eq!(
            headers.get("referrer-policy").expect("no-referrer"),
            "no-referrer"
        );
        assert_eq!(
            headers.get("content-type").expect("html type"),
            "text/html; charset=utf-8"
        );
        let body = resp.text().await.expect("body reads");
        assert!(body.contains("Opening Hermes"), "shell text: {body}");
        assert!(
            body.contains("Authorizing this Hermes window…"),
            "handoff text: {body}"
        );
        assert!(
            body.contains(r#"<script src="/assets/dashboard-window.js" defer></script>"#),
            "child script tag: {body}"
        );
        // ZERO interpolation: the live credential value and the
        // evil query never appear in the static shell.
        assert!(!body.contains(&token), "credential value leaked");
        assert!(
            !body.contains("alert(document.cookie)"),
            "query echoed: {body}"
        );
        assert!(!body.contains(evil), "raw query echoed: {body}");
        server.abort();
    }
}
