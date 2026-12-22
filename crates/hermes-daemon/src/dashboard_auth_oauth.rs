//! Dashboard browser OAuth round trip (06-D7b).
//!
//! `start` allocates server-side PKCE/OIDC state and redirects to
//! the IdP; `callback` consumes that state once, exchanges the
//! code via D7a, and mints a local browser session. The pending
//! store lives in [`DashboardAuth`](crate::dashboard_auth::DashboardAuth);
//! this module holds the handlers plus the exchange seam tests
//! inject a fake through.

use axum::http::{Request, StatusCode, header::LOCATION};
use axum::response::{IntoResponse, Response};

use crate::dashboard_auth::{AuthError, Channel, OAuthPending, OAuthSettings, ct_equal, nonce};
use crate::dashboard_auth_oidc::{Endpoints, LoginProof, authorize_url, endpoints, exchange_code};
use crate::http::HttpState;

/// PKCE handle cookie binding the browser to its pending row.
pub(crate) const PKCE_COOKIE: &str = "hermes_session_pkce";
/// PKCE cookie lifetime, seconds: matches the pending TTL.
const PKCE_MAX_AGE_SECS: u64 = 600;
/// Callback value caps, bytes. State and cookie handles are our
/// own 43-character nonces; the code is IdP-issued. Native
/// handles share the state cap.
const STATE_MAX_BYTES: usize = 512;
const NATIVE_HANDLE_MAX_BYTES: usize = 512;
const CODE_MAX_BYTES: usize = 4096;
const COOKIE_MAX_BYTES: usize = 512;
const ERROR_MAX_BYTES: usize = 2048;

/// Code-for-proof exchange: production runs D7a over HTTPS,
/// tests inject a fake. Arguments mirror `exchange_code`.
pub(crate) trait Exchanger: Send + Sync {
    async fn exchange(
        &self,
        cfg: &OAuthSettings,
        endpoints: &Endpoints,
        code: &str,
        verifier: &str,
        redirect: &str,
        nonce: &str,
    ) -> Result<LoginProof, AuthError>;
}

/// Production exchange over the real IdP transport.
struct IdpExchanger;

impl Exchanger for IdpExchanger {
    async fn exchange(
        &self,
        cfg: &OAuthSettings,
        endpoints: &Endpoints,
        code: &str,
        verifier: &str,
        redirect: &str,
        nonce: &str,
    ) -> Result<LoginProof, AuthError> {
        exchange_code(cfg, endpoints, code, verifier, redirect, nonce).await
    }
}

/// `GET /auth/login?provider=<oauth>` arm: pin endpoints, then
/// allocate state and 302 to the IdP with the PKCE cookie set. A
/// native handle rides along for the D8b handoff instead of
/// minting a browser session.
pub(crate) async fn start(state: &HttpState, next: String, native: Option<String>) -> Response {
    let auth = state.dashboard_auth();
    let cfg = match auth.oauth() {
        Some(cfg) => cfg,
        None => return super::err(StatusCode::NOT_FOUND, "Unknown provider"),
    };
    if let Some(handle) = &native
        && handle.len() > NATIVE_HANDLE_MAX_BYTES
    {
        return super::err(StatusCode::BAD_REQUEST, "Invalid request");
    }
    let origin = match auth.origin() {
        Some(origin) => origin,
        None => return unavailable(),
    };
    // Pin endpoints before allocating any state: a dead IdP
    // refuses without storing a row.
    let pinned = match endpoints(cfg).await {
        Ok(pinned) => pinned,
        Err(_) => return unavailable(),
    };
    let oidc_state = match nonce() {
        Ok(value) => value,
        Err(_) => return unavailable(),
    };
    let verifier = match nonce() {
        Ok(value) => value,
        Err(_) => return unavailable(),
    };
    let handle = match nonce() {
        Ok(value) => value,
        Err(_) => return unavailable(),
    };
    let oidc_nonce = match nonce() {
        Ok(value) => value,
        Err(_) => return unavailable(),
    };
    let callback_url = format!("{}/auth/callback", origin.as_str().trim_end_matches('/'));
    let url = match authorize_url(
        cfg,
        &pinned,
        &callback_url,
        &oidc_state,
        &pkce_challenge(&verifier),
        &oidc_nonce,
    ) {
        Ok(url) => url,
        Err(_) => return unavailable(),
    };
    let next = super::safe_next_path(&next).unwrap_or_else(|| "/".to_owned());
    let provider = if cfg.is_nous() { "nous" } else { "self-hosted" };
    let mut pending = OAuthPending::new(
        oidc_state,
        verifier,
        oidc_nonce,
        provider.to_owned(),
        next,
        callback_url,
        pinned,
    );
    pending.native = native;
    if auth.insert_oauth_pending(&handle, pending).is_err() {
        return unavailable();
    }
    super::with_cookies(
        (StatusCode::FOUND, [(LOCATION, url.to_string())]).into_response(),
        &[super::session_cookie(
            PKCE_COOKIE,
            &handle,
            PKCE_MAX_AGE_SECS,
        )],
    )
}

/// S256 PKCE challenge: SHA-256 over the verifier, unpadded
/// base64url like every D1 nonce.
fn pkce_challenge(verifier: &str) -> String {
    use base64::Engine as _;
    let digest = ring::digest::digest(&ring::digest::SHA256, verifier.as_bytes());
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(digest.as_ref())
}

fn unavailable() -> Response {
    super::err(
        StatusCode::SERVICE_UNAVAILABLE,
        "Authentication temporarily unavailable",
    )
}

/// `GET /auth/callback`: consume the pending row once, exchange,
/// and mint a browser session. Production exchange over HTTPS.
pub(crate) async fn callback(state: &HttpState, request: Request<axum::body::Body>) -> Response {
    callback_with(state, request, &IdpExchanger).await
}

/// Callback with an injected exchange. Tests drive the round
/// trip through this seam with a fake IdP.
pub(crate) async fn callback_with(
    state: &HttpState,
    request: Request<axum::body::Body>,
    exchanger: &impl Exchanger,
) -> Response {
    let auth = state.dashboard_auth();
    let query = request.uri().query().unwrap_or("");
    let parsed = match parse_callback_query(query) {
        Some(parsed) => parsed,
        None => return super::err(StatusCode::BAD_REQUEST, "Invalid request"),
    };
    let cookies = match super::request_cookies(request.headers()) {
        Ok(cookies) => cookies,
        Err(response) => return response,
    };
    let Some(handle) = cookies.get(PKCE_COOKIE) else {
        return super::err(StatusCode::BAD_REQUEST, "Missing PKCE state cookie");
    };
    if handle.len() > COOKIE_MAX_BYTES {
        return cleared(super::err(StatusCode::BAD_REQUEST, "Invalid request"));
    }
    // One shot: the row is gone from here on, whatever follows.
    let Some(pending) = auth.take_oauth_pending(handle) else {
        return cleared(super::err(StatusCode::BAD_REQUEST, "Invalid request"));
    };
    if parsed.error {
        return cleared(super::err(StatusCode::BAD_REQUEST, "Invalid request"));
    }
    let presented = parsed.state.unwrap_or_default();
    if !ct_equal(pending.state.as_bytes(), presented.as_bytes()) {
        return cleared(super::err(
            StatusCode::BAD_REQUEST,
            "OAuth state mismatch (CSRF check failed)",
        ));
    }
    let Some(code) = parsed.code.filter(|code| !code.is_empty()) else {
        return cleared(super::err(StatusCode::BAD_REQUEST, "Invalid request"));
    };
    let cfg = match auth.oauth() {
        Some(cfg) => cfg,
        None => return cleared(unavailable()),
    };
    let proof = match exchanger
        .exchange(
            cfg,
            &pending.endpoints,
            &code,
            &pending.verifier,
            &pending.callback_url,
            &pending.nonce,
        )
        .await
    {
        Ok(proof) => proof,
        Err(AuthError::Invalid | AuthError::Expired) => {
            return cleared(super::err(StatusCode::BAD_REQUEST, "Invalid request"));
        }
        Err(AuthError::Unavailable | AuthError::Capacity) => return cleared(unavailable()),
    };
    if proof.identity.provider != pending.provider {
        return cleared(super::err(StatusCode::BAD_REQUEST, "Invalid request"));
    }
    // Native handoff: bind the proof to a loopback code instead
    // of a browser session. An expired broker never reverts
    // into a browser login.
    if let Some(handle) = pending.native.clone() {
        let expires = [
            super::expire_cookie(PKCE_COOKIE),
            super::expire_cookie(super::native::BROKER_COOKIE),
        ];
        match auth.native_broker().complete(
            &handle,
            &pending.provider,
            super::native::NativeProof::OAuth(proof),
        ) {
            Ok(url) => {
                return super::with_cookies(
                    (StatusCode::FOUND, [(LOCATION, url)]).into_response(),
                    &expires,
                );
            }
            Err(_) => {
                return super::with_cookies(
                    super::err(StatusCode::BAD_REQUEST, "Invalid request"),
                    &expires,
                );
            }
        }
    }
    let grant = match auth.mint_oauth(proof, Channel::Browser) {
        Ok(grant) => grant,
        Err(AuthError::Invalid | AuthError::Expired) => {
            return cleared(super::err(StatusCode::BAD_REQUEST, "Invalid request"));
        }
        Err(AuthError::Unavailable | AuthError::Capacity) => return cleared(unavailable()),
    };
    let now = super::epoch_now();
    super::with_cookies(
        (StatusCode::FOUND, [(LOCATION, pending.next)]).into_response(),
        &[
            super::session_cookie(
                super::ACCESS_COOKIE,
                &grant.access_token,
                grant.expires_at.saturating_sub(now),
            ),
            super::session_cookie(
                super::REFRESH_COOKIE,
                &grant.refresh_token,
                grant.refresh_expires_at.saturating_sub(now),
            ),
            super::expire_cookie(PKCE_COOKIE),
        ],
    )
}

/// Expire the PKCE handle on settlement.
fn cleared(response: Response) -> Response {
    super::with_cookies(response, &[super::expire_cookie(PKCE_COOKIE)])
}

/// Strict callback query: duplicate keys refuse, values are
/// form-decoded and capped. Unknown keys are ignored.
struct CallbackQuery {
    code: Option<String>,
    state: Option<String>,
    error: bool,
}

fn parse_callback_query(query: &str) -> Option<CallbackQuery> {
    let mut seen = std::collections::HashSet::new();
    let mut out = CallbackQuery {
        code: None,
        state: None,
        error: false,
    };
    if query.is_empty() {
        return Some(out);
    }
    for pair in query.split('&') {
        let Some((name, value)) = pair.split_once('=') else {
            continue;
        };
        if !seen.insert(name) {
            return None;
        }
        let decoded = super::form_decode(value);
        match name {
            "code" if decoded.len() <= CODE_MAX_BYTES => out.code = Some(decoded),
            "state" if decoded.len() <= STATE_MAX_BYTES => out.state = Some(decoded),
            "error" | "error_description" if decoded.len() <= ERROR_MAX_BYTES => {
                if name == "error" {
                    out.error = true;
                }
            }
            "code" | "state" | "error" | "error_description" => return None,
            _ => {}
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dashboard_auth::Identity;
    use axum::http::header::{COOKIE, LOCATION, SET_COOKIE};

    const NOUS_YAML: &str = "dashboard:\n  public_url: https://dash.example.com\n  oauth:\n    client_id: agent:inst-7\n";

    fn epoch_plus(delta_secs: u64) -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.as_secs())
            .unwrap_or(0)
            .saturating_add(delta_secs)
    }

    fn nous_state() -> (tempfile::TempDir, HttpState) {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.yaml"), NOUS_YAML).expect("write config");
        let auth =
            crate::dashboard_auth::load_with_env(dir.path(), &std::collections::HashMap::new())
                .expect("auth loads");
        let state = std::sync::Arc::new(
            crate::state::RuntimeState::new(std::process::id(), dir.path().to_path_buf())
                .with_dashboard_auth(auth),
        );
        (dir, state)
    }

    struct ExchangeCall {
        code: String,
        verifier: String,
        redirect: String,
        nonce: String,
    }

    /// Fake IdP: records exchanges, returns a canned proof.
    struct FakeExchange {
        calls: std::sync::Mutex<Vec<ExchangeCall>>,
        provider: String,
        expiry: u64,
    }

    impl FakeExchange {
        fn new(provider: &str, expiry: u64) -> Self {
            FakeExchange {
                calls: std::sync::Mutex::new(Vec::new()),
                provider: provider.to_owned(),
                expiry,
            }
        }

        fn call_count(&self) -> usize {
            self.calls.lock().expect("calls").len()
        }
    }

    impl Exchanger for FakeExchange {
        async fn exchange(
            &self,
            _cfg: &OAuthSettings,
            _endpoints: &Endpoints,
            code: &str,
            verifier: &str,
            redirect: &str,
            nonce: &str,
        ) -> Result<LoginProof, AuthError> {
            self.calls.lock().expect("calls").push(ExchangeCall {
                code: code.to_owned(),
                verifier: verifier.to_owned(),
                redirect: redirect.to_owned(),
                nonce: nonce.to_owned(),
            });
            Ok(LoginProof {
                identity: Identity {
                    user_id: "oidc-user".to_owned(),
                    email: "user@example.com".to_owned(),
                    display_name: "OIDC User".to_owned(),
                    org_id: String::new(),
                    provider: self.provider.clone(),
                },
                expiry: self.expiry,
                upstream: None,
            })
        }
    }

    fn set_cookies(response: &Response) -> Vec<String> {
        response
            .headers()
            .get_all(SET_COOKIE)
            .iter()
            .map(|value| value.to_str().expect("ascii cookie").to_owned())
            .collect()
    }

    fn cookie_value(cookies: &[String], name: &str) -> Option<String> {
        cookies.iter().find_map(|cookie| {
            cookie
                .split(';')
                .next()
                .and_then(|pair| pair.split_once('='))
                .and_then(|(key, value)| (key.trim() == name).then(|| value.trim().to_owned()))
        })
    }

    /// Raw query lookup in the 302 Location. State, challenge,
    /// and nonce are unpadded base64url, which the URL encoder
    /// leaves untouched.
    fn location_query(response: &Response, key: &str) -> Option<String> {
        let location = response.headers().get(LOCATION)?.to_str().ok()?;
        let query = location.split_once('?')?.1;
        for pair in query.split('&') {
            if let Some((name, value)) = pair.split_once('=')
                && name == key
            {
                return Some(value.to_owned());
            }
        }
        None
    }

    fn callback_request(query: &str, cookie: Option<&str>) -> Request<axum::body::Body> {
        let mut builder = Request::builder().uri(format!("/auth/callback?{query}"));
        if let Some(cookie) = cookie {
            builder = builder.header(COOKIE, format!("{PKCE_COOKIE}={cookie}"));
        }
        builder.body(axum::body::Body::empty()).expect("request")
    }

    async fn body_detail(response: Response) -> String {
        let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .expect("body");
        let json: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
        json.get("detail")
            .and_then(serde_json::Value::as_str)
            .expect("detail")
            .to_owned()
    }

    #[tokio::test]
    async fn dashboard_oidc_roundtrip_state_is_bound_and_consumed() {
        let (_dir, state) = nous_state();
        let auth = state.dashboard_auth();

        // Native handles ride along for the D8b handoff.
        let native = start(&state, "/".to_owned(), Some("native-handle".to_owned())).await;
        assert_eq!(native.status(), StatusCode::FOUND);
        // Oversized handles still refuse.
        let big = start(&state, "/".to_owned(), Some("n".repeat(513))).await;
        assert_eq!(big.status(), StatusCode::BAD_REQUEST);

        // A valid pair mints a local session.
        let fake = FakeExchange::new("nous", epoch_plus(3600));
        let started = start(&state, "/dash".to_owned(), None).await;
        assert_eq!(started.status(), StatusCode::FOUND);
        let cookies = set_cookies(&started);
        let handle = cookie_value(&cookies, PKCE_COOKIE).expect("pkce cookie");
        assert!(
            cookies
                .iter()
                .any(|cookie| cookie.starts_with(&format!("{PKCE_COOKIE}="))
                    && cookie.contains("Max-Age=600")),
            "{cookies:?}"
        );
        let oidc_state = location_query(&started, "state").expect("state");
        let location = started
            .headers()
            .get(LOCATION)
            .expect("location")
            .to_str()
            .expect("ascii")
            .to_owned();
        assert!(location.contains("code_challenge="), "{location}");
        // Nous carries no nonce parameter (D7a ignores it there);
        // the stored nonce still reaches the exchange below.

        let settled = callback_with(
            &state,
            callback_request(
                &format!("code=spl-code-1&state={oidc_state}"),
                Some(&handle),
            ),
            &fake,
        )
        .await;
        assert_eq!(settled.status(), StatusCode::FOUND);
        assert_eq!(
            settled
                .headers()
                .get(LOCATION)
                .expect("next")
                .to_str()
                .expect("ascii"),
            "/dash"
        );
        let settled_cookies = set_cookies(&settled);
        let access = cookie_value(&settled_cookies, "hermes_session_at").expect("access cookie");
        assert!(cookie_value(&settled_cookies, "hermes_session_rt").is_some());
        assert!(
            settled_cookies
                .iter()
                .any(|cookie| cookie.starts_with(&format!("{PKCE_COOKIE}="))
                    && cookie.contains("Max-Age=0")),
            "{settled_cookies:?}"
        );
        assert!(auth.verify(&access, Channel::Browser).is_some());
        assert_eq!(fake.call_count(), 1);
        {
            let calls = fake.calls.lock().expect("calls");
            assert_eq!(calls[0].code, "spl-code-1");
            assert_eq!(calls[0].redirect, "https://dash.example.com/auth/callback");
            assert_eq!(calls[0].verifier.len(), 43);
            assert_eq!(calls[0].nonce.len(), 43);
        }

        // A replay of the consumed pair mints nothing further.
        let replay = callback_with(
            &state,
            callback_request(
                &format!("code=spl-code-1&state={oidc_state}"),
                Some(&handle),
            ),
            &fake,
        )
        .await;
        assert_eq!(replay.status(), StatusCode::BAD_REQUEST);
        assert!(cookie_value(&set_cookies(&replay), "hermes_session_at").is_none());
        assert_eq!(fake.call_count(), 1);

        // A wrong state never mints, and consumes the row.
        let started = start(&state, "/".to_owned(), None).await;
        let handle = cookie_value(&set_cookies(&started), PKCE_COOKIE).expect("pkce");
        let wrong = callback_with(
            &state,
            callback_request("code=spl-code-2&state=wrong-state-value", Some(&handle)),
            &fake,
        )
        .await;
        assert_eq!(wrong.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            body_detail(wrong).await,
            "OAuth state mismatch (CSRF check failed)"
        );

        // A missing cookie never mints.
        let started = start(&state, "/".to_owned(), None).await;
        let oidc_state = location_query(&started, "state").expect("state");
        let missing = callback_with(
            &state,
            callback_request(&format!("code=spl-code-9&state={oidc_state}"), None),
            &fake,
        )
        .await;
        assert_eq!(missing.status(), StatusCode::BAD_REQUEST);
        assert_eq!(body_detail(missing).await, "Missing PKCE state cookie");

        // A changed provider never mints.
        let started = start(&state, "/".to_owned(), None).await;
        let handle = cookie_value(&set_cookies(&started), PKCE_COOKIE).expect("pkce");
        let oidc_state = location_query(&started, "state").expect("state");
        let hostile = FakeExchange::new("self-hosted", epoch_plus(3600));
        let changed = callback_with(
            &state,
            callback_request(
                &format!("code=spl-code-3&state={oidc_state}"),
                Some(&handle),
            ),
            &hostile,
        )
        .await;
        assert_eq!(changed.status(), StatusCode::BAD_REQUEST);
        assert!(cookie_value(&set_cookies(&changed), "hermes_session_at").is_none());

        // An IdP error, a missing code, duplicate keys, and
        // oversized values refuse without any exchange call.
        let quiet = FakeExchange::new("nous", epoch_plus(3600));
        let started = start(&state, "/".to_owned(), None).await;
        let handle = cookie_value(&set_cookies(&started), PKCE_COOKIE).expect("pkce");
        let oidc_state = location_query(&started, "state").expect("state");
        let denied = callback_with(
            &state,
            callback_request(
                &format!("error=access_denied&state={oidc_state}"),
                Some(&handle),
            ),
            &quiet,
        )
        .await;
        assert_eq!(denied.status(), StatusCode::BAD_REQUEST);
        let started = start(&state, "/".to_owned(), None).await;
        let handle = cookie_value(&set_cookies(&started), PKCE_COOKIE).expect("pkce");
        let oidc_state = location_query(&started, "state").expect("state");
        let codeless = callback_with(
            &state,
            callback_request(&format!("state={oidc_state}"), Some(&handle)),
            &quiet,
        )
        .await;
        assert_eq!(codeless.status(), StatusCode::BAD_REQUEST);
        let duplicate = callback_with(
            &state,
            callback_request(&format!("code=a&code=b&state={oidc_state}"), Some(&handle)),
            &quiet,
        )
        .await;
        assert_eq!(duplicate.status(), StatusCode::BAD_REQUEST);
        let oversized = callback_with(
            &state,
            callback_request(
                &format!("code={}&state={oidc_state}", "c".repeat(5000)),
                Some(&handle),
            ),
            &quiet,
        )
        .await;
        assert_eq!(oversized.status(), StatusCode::BAD_REQUEST);
        assert_eq!(quiet.call_count(), 0);
    }

    #[tokio::test]
    async fn native_broker_oauth_callback_completes() {
        use crate::dashboard_auth::pkce_challenge;

        const VERIFIER: &str = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
        let (_dir, state) = nous_state();
        let auth = state.dashboard_auth();

        // Park a native request for the OAuth provider, then
        // start the browser round trip with the handle attached.
        let handle = auth
            .native_broker()
            .begin(
                "nous",
                &pkce_challenge(VERIFIER),
                "S256",
                "http://127.0.0.1:9/cb",
                "st-oauth-native",
            )
            .expect("begin");
        let started = start(&state, "/".to_owned(), Some(handle)).await;
        assert_eq!(started.status(), StatusCode::FOUND);
        let cookies = set_cookies(&started);
        let pkce = cookie_value(&cookies, PKCE_COOKIE).expect("pkce cookie");
        let oidc_state = location_query(&started, "state").expect("state");

        // The callback completes to loopback: no session cookies.
        let fake = FakeExchange::new("nous", epoch_plus(3600));
        let settled = callback_with(
            &state,
            callback_request(&format!("code=spl-oauth-1&state={oidc_state}"), Some(&pkce)),
            &fake,
        )
        .await;
        assert_eq!(settled.status(), StatusCode::FOUND);
        let location = settled
            .headers()
            .get(LOCATION)
            .expect("location")
            .to_str()
            .expect("ascii")
            .to_owned();
        assert!(
            location.starts_with("http://127.0.0.1:9/cb?code="),
            "{location}"
        );
        assert!(location.contains("&state=st-oauth-native"), "{location}");
        let settled_cookies = set_cookies(&settled);
        assert!(
            cookie_value(&settled_cookies, "hermes_session_at").is_none(),
            "no session cookies: {settled_cookies:?}"
        );
        assert!(
            settled_cookies.iter().any(|cookie| cookie
                .starts_with(crate::dashboard_auth_routes::native::BROKER_COOKIE)
                && cookie.contains("Max-Age=0")),
            "broker cleared: {settled_cookies:?}"
        );
        let code = location
            .split_once('?')
            .expect("query")
            .1
            .split('&')
            .find_map(|pair| {
                pair.split_once('=')
                    .and_then(|(name, value)| (name == "code").then(|| value.to_owned()))
            })
            .expect("code");
        match auth
            .native_broker()
            .redeem(&code, VERIFIER)
            .expect("redeem")
        {
            crate::dashboard_auth_routes::native::NativeProof::OAuth(proof) => {
                assert_eq!(proof.identity.provider, "nous")
            }
            crate::dashboard_auth_routes::native::NativeProof::Password(_) => {
                panic!("wrong proof arm")
            }
        }
    }
}
