//! One-use native dashboard broker (06-D8a).
//!
//! Loopback OAuth for native clients: `begin` validates the
//! client's PKCE request and parks it under a random handle,
//! `complete` binds one authorization code to the proven login
//! and renders the loopback redirect, and `redeem` spends the
//! code for the proof behind a fresh S256 check. One instance
//! per listener lives in [`DashboardAuth`](crate::dashboard_auth::DashboardAuth);
//! the HTTP routes land in D8b.

use axum::extract::State;
use axum::http::{Request, StatusCode};
use axum::response::{IntoResponse, Response};

use crate::dashboard_auth::{AuthError, Clock, Identity, ct_equal, nonce, pkce_challenge};
use crate::dashboard_auth_oidc::LoginProof;
use crate::http::HttpState;

/// Proven login bound to one native code: a password identity or
/// a browser-completed OAuth proof.
pub(crate) enum NativeProof {
    Password(Identity),
    OAuth(LoginProof),
}

/// Pending native request, server-side: the validated loopback
/// redirect plus the original state. No `Debug`: holds the
/// PKCE challenge and internal URLs.
struct PendingNative {
    provider: String,
    challenge: String,
    redirect: String,
    state: String,
    expires_at: u64,
}

/// One issued code: the bound proof plus its S256 challenge. No
/// `Debug`: holds the login proof.
struct IssuedCode {
    proof: NativeProof,
    challenge: String,
    expires_at: u64,
}

/// Pending-request TTL, seconds.
const PENDING_TTL_SECS: u64 = 600;
/// Issued-code TTL, seconds.
const CODE_TTL_SECS: u64 = 120;
/// Pending plus issued entries before `begin` reports capacity.
const BROKER_CAP: usize = 256;
/// Pending requests in the single bucket. The bucket splits per
/// proxy peer once the proxy IP is verified; until then one
/// bucket bounds unauthenticated parked requests for all.
const PENDING_BUCKET: usize = 8;
/// PKCE challenge shape: 43 unpadded base64url characters, the
/// same shape as every D1 nonce.
const CHALLENGE_LEN: usize = 43;
/// Native `state` cap, bytes.
const STATE_MAX_BYTES: usize = 512;
/// RFC 7636 verifier length bounds, characters.
const VERIFIER_MIN_LEN: usize = 43;
const VERIFIER_MAX_LEN: usize = 128;

/// Per-listener native broker. No `Debug`: holds challenges.
pub(crate) struct NativeBroker {
    clock: Clock,
    pending: std::sync::Mutex<std::collections::HashMap<String, PendingNative>>,
    codes: std::sync::Mutex<std::collections::HashMap<String, IssuedCode>>,
}

impl NativeBroker {
    /// New broker sharing its listener's clock.
    pub(crate) fn new(clock: Clock) -> Self {
        NativeBroker {
            clock,
            pending: std::sync::Mutex::new(std::collections::HashMap::new()),
            codes: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    /// Park one native request: validate PKCE and the loopback
    /// redirect, then return the random pending handle.
    pub(crate) fn begin(
        &self,
        provider: &str,
        challenge: &str,
        method: &str,
        redirect: &str,
        state: &str,
    ) -> Result<String, AuthError> {
        if method != "S256" {
            return Err(AuthError::Invalid);
        }
        if challenge.len() != CHALLENGE_LEN || !challenge.bytes().all(is_base64url) {
            return Err(AuthError::Invalid);
        }
        if state.len() > STATE_MAX_BYTES {
            return Err(AuthError::Invalid);
        }
        let redirect = validate_loopback_redirect(redirect)?;
        let now = (self.clock)();
        let mut pending = self
            .pending
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let mut codes = self
            .codes
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        pending.retain(|_, row| row.expires_at > now);
        codes.retain(|_, code| code.expires_at > now);
        if pending.len() >= PENDING_BUCKET {
            return Err(AuthError::Capacity);
        }
        if pending.len() + codes.len() >= BROKER_CAP {
            return Err(AuthError::Capacity);
        }
        let handle = nonce()?;
        pending.insert(
            handle.clone(),
            PendingNative {
                provider: provider.to_owned(),
                challenge: challenge.to_owned(),
                redirect,
                state: state.to_owned(),
                expires_at: now.saturating_add(PENDING_TTL_SECS),
            },
        );
        Ok(handle)
    }

    /// Bind one code to a proven login: consume the pending row
    /// once and render the loopback redirect with the encoded
    /// code and the original state. No tokens in the redirect.
    pub(crate) fn complete(
        &self,
        handle: &str,
        provider: &str,
        proof: NativeProof,
    ) -> Result<String, AuthError> {
        let now = (self.clock)();
        let mut pending = self
            .pending
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let mut codes = self
            .codes
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let row = pending
            .remove(handle)
            .filter(|row| row.expires_at > now)
            .ok_or(AuthError::Invalid)?;
        if row.provider != provider {
            return Err(AuthError::Invalid);
        }
        let code = nonce()?;
        codes.insert(
            code.clone(),
            IssuedCode {
                proof,
                challenge: row.challenge,
                expires_at: now.saturating_add(CODE_TTL_SECS),
            },
        );
        let separator = if row.redirect.contains('?') { '&' } else { '?' };
        Ok(format!(
            "{}{}code={}&state={}",
            row.redirect,
            separator,
            super::percent_encode(&code),
            super::percent_encode(&row.state),
        ))
    }

    /// Spend one code for its proof after a fresh S256 check.
    /// Every failure shares one `Invalid` result, and every
    /// attempt spends the code.
    pub(crate) fn redeem(&self, code: &str, verifier: &str) -> Result<NativeProof, AuthError> {
        // Take the code before anything about the verifier is
        // checked: every attempt spends it.
        let mut codes = self
            .codes
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let now = (self.clock)();
        let issued = codes
            .remove(code)
            .filter(|issued| issued.expires_at > now)
            .ok_or(AuthError::Invalid)?;
        if !(VERIFIER_MIN_LEN..=VERIFIER_MAX_LEN).contains(&verifier.len())
            || !verifier.bytes().all(is_unreserved)
        {
            return Err(AuthError::Invalid);
        }
        if !ct_equal(
            pkce_challenge(verifier).as_bytes(),
            issued.challenge.as_bytes(),
        ) {
            return Err(AuthError::Invalid);
        }
        Ok(issued.proof)
    }
}

fn is_base64url(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_')
}

/// RFC 7636 unreserved characters for verifiers.
fn is_unreserved(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~')
}

/// Validate one native loopback redirect, raw and parsed
/// together. The raw authority must read exactly the canonical
/// literal plus an explicit nonzero port, so parser
/// normalization (decimal or hex IPs, encoded hosts) cannot
/// smuggle anything past. Empty paths canonicalize to slash;
/// the stored URL is otherwise the client's own bytes.
/// Broker handle cookie: random pending handle, never a login token.
pub(crate) const BROKER_COOKIE: &str = "hermes_native_broker";
/// Broker cookie lifetime, seconds: matches the pending TTL.
const BROKER_MAX_AGE_SECS: u64 = 600;
/// Native JSON field caps, bytes. The broker enforces the real
/// shapes; these only bound memory ahead of it.
const CODE_MAX_BYTES: usize = 512;
const VERIFIER_MAX_BYTES: usize = 512;
const REFRESH_MAX_BYTES: usize = 512;

/// `GET /auth/native/authorize`: park one native request. Basic
/// answers 302 to `/login` with the broker cookie; OAuth starts
/// the D7b round trip with the handle attached.
pub(crate) async fn get_native_authorize(
    State(state): State<HttpState>,
    request: Request<axum::body::Body>,
) -> Response {
    let auth = state.dashboard_auth();
    let query = request.uri().query().unwrap_or("");
    let configured = auth.interactive().map(|(id, _, _)| id);
    let provider = match super::query_value(query, "provider") {
        None => match configured {
            Some(id) => id.to_owned(),
            None => return super::err(StatusCode::NOT_FOUND, "Unknown provider"),
        },
        Some(name) => {
            if Some(name.as_str()) != configured {
                return super::err(StatusCode::NOT_FOUND, "Unknown provider");
            }
            name
        }
    };
    if super::query_value(query, "code_challenge_method").as_deref() != Some("S256") {
        return native_err(
            StatusCode::BAD_REQUEST,
            "code_challenge_method must be S256",
        );
    }
    let challenge = super::query_value(query, "code_challenge").unwrap_or_default();
    let redirect = super::query_value(query, "redirect_uri").unwrap_or_default();
    let broker_state = super::query_value(query, "state").unwrap_or_default();
    let handle =
        match auth
            .native_broker()
            .begin(&provider, &challenge, "S256", &redirect, &broker_state)
        {
            Ok(handle) => handle,
            Err(AuthError::Capacity) => {
                return super::err(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Authentication temporarily unavailable",
                );
            }
            Err(_) => return super::err(StatusCode::BAD_REQUEST, "Invalid request"),
        };
    if provider == "basic" {
        super::with_cookies(
            (StatusCode::FOUND, [(super::LOCATION, "/login")]).into_response(),
            &[super::session_cookie(
                BROKER_COOKIE,
                &handle,
                BROKER_MAX_AGE_SECS,
            )],
        )
    } else {
        super::oauth::start(&state, "/".to_owned(), Some(handle)).await
    }
}

/// `POST /auth/native/token`: spend one code for a native
/// session. No cookies in either direction; offered bearers are
/// ignored — the one-use code is still required.
pub(crate) async fn post_native_token(
    State(state): State<HttpState>,
    request: Request<axum::body::Body>,
) -> Response {
    let auth = state.dashboard_auth();
    let bytes = match axum::body::to_bytes(request.into_body(), super::AUTH_BODY_LIMIT).await {
        Ok(bytes) => bytes,
        Err(_) => return super::err(StatusCode::PAYLOAD_TOO_LARGE, "Request body too large"),
    };
    let body: serde_json::Value = match serde_json::from_slice::<serde_json::Value>(&bytes) {
        Ok(body) if body.is_object() => body,
        _ => return super::err(StatusCode::BAD_REQUEST, "Invalid request"),
    };
    let code = match super::login_field(&body, "code", CODE_MAX_BYTES) {
        Ok(code) => code,
        Err(response) => return response,
    };
    let verifier = match super::login_field(&body, "code_verifier", VERIFIER_MAX_BYTES) {
        Ok(verifier) => verifier,
        Err(response) => return response,
    };
    let (Some(code), Some(verifier)) = (code, verifier) else {
        return native_err(
            StatusCode::BAD_REQUEST,
            "Invalid or expired authorization code.",
        );
    };
    let proof = match auth.native_broker().redeem(code, verifier) {
        Ok(proof) => proof,
        Err(_) => {
            return native_err(
                StatusCode::BAD_REQUEST,
                "Invalid or expired authorization code.",
            );
        }
    };
    let grant = match proof {
        NativeProof::Password(identity) => {
            auth.mint(identity, crate::dashboard_auth::Channel::Native, None)
        }
        NativeProof::OAuth(proof) => auth.mint_oauth(proof, crate::dashboard_auth::Channel::Native),
    };
    match grant {
        Ok(grant) => token_response(&grant),
        Err(_) => super::err(
            StatusCode::SERVICE_UNAVAILABLE,
            "Authentication temporarily unavailable",
        ),
    }
}

/// `POST /auth/native/refresh`: renew one native grant. No cookies.
pub(crate) async fn post_native_refresh(
    State(state): State<HttpState>,
    request: Request<axum::body::Body>,
) -> Response {
    let auth = state.dashboard_auth();
    let bytes = match axum::body::to_bytes(request.into_body(), super::AUTH_BODY_LIMIT).await {
        Ok(bytes) => bytes,
        Err(_) => return super::err(StatusCode::PAYLOAD_TOO_LARGE, "Request body too large"),
    };
    let body: serde_json::Value = match serde_json::from_slice::<serde_json::Value>(&bytes) {
        Ok(body) if body.is_object() => body,
        _ => return super::err(StatusCode::BAD_REQUEST, "Invalid request"),
    };
    let token = match super::login_field(&body, "refresh_token", REFRESH_MAX_BYTES) {
        Ok(token) => token,
        Err(response) => return response,
    };
    let provider = match super::login_field(&body, "provider", super::PROVIDER_MAX_BYTES) {
        Ok(provider) => provider,
        Err(response) => return response,
    };
    let Some(token) = token.filter(|token| !token.is_empty()) else {
        return native_err(StatusCode::BAD_REQUEST, "refresh_token required");
    };
    match auth
        .renew(token, crate::dashboard_auth::Channel::Native, provider)
        .await
    {
        Ok(grant) => token_response(&grant),
        Err(AuthError::Invalid | AuthError::Expired) => (
            StatusCode::UNAUTHORIZED,
            axum::Json(serde_json::json!({
                "error": "session_expired",
                "Detail": "Refresh token expired or invalid; start a new sign-in.",
            })),
        )
            .into_response(),
        Err(AuthError::Capacity | AuthError::Unavailable) => super::err(
            StatusCode::SERVICE_UNAVAILABLE,
            "Authentication temporarily unavailable",
        ),
    }
}

/// Pinned detail shape for the native routes: capital-D
/// `Detail`, unlike the login surface's lowercase helper.
fn native_err(status: StatusCode, detail: &str) -> Response {
    (status, axum::Json(serde_json::json!({ "Detail": detail }))).into_response()
}

/// Native token shape shared by the token and refresh routes.
fn token_response(grant: &crate::dashboard_auth::SessionGrant) -> Response {
    (
        StatusCode::OK,
        axum::Json(serde_json::json!({
            "access_token": grant.access_token,
            "refresh_token": grant.refresh_token,
            "token_type": "Bearer",
            "expires_at": grant.expires_at,
            "provider": grant.identity.provider,
            "user_id": grant.identity.user_id,
        })),
    )
        .into_response()
}

fn validate_loopback_redirect(redirect: &str) -> Result<String, AuthError> {
    if redirect.bytes().any(|byte| byte == b'\\')
        || redirect
            .chars()
            .any(|ch| ch.is_whitespace() || ch.is_control())
    {
        return Err(AuthError::Invalid);
    }
    let url = reqwest::Url::parse(redirect).map_err(|_| AuthError::Invalid)?;
    if url.scheme() != "http" {
        return Err(AuthError::Invalid);
    }
    if url.fragment().is_some() {
        return Err(AuthError::Invalid);
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(AuthError::Invalid);
    }
    let after_scheme = redirect
        .split_once("://")
        .map(|(_, rest)| rest)
        .ok_or(AuthError::Invalid)?;
    let raw_authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .ok_or(AuthError::Invalid)?;
    let port_digits = if let Some(digits) = raw_authority.strip_prefix("127.0.0.1:") {
        if url.host_str() != Some("127.0.0.1") {
            return Err(AuthError::Invalid);
        }
        digits
    } else if let Some(digits) = raw_authority.strip_prefix("[::1]:") {
        if url.host_str() != Some("[::1]") {
            return Err(AuthError::Invalid);
        }
        digits
    } else {
        return Err(AuthError::Invalid);
    };
    if port_digits.is_empty() || !port_digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(AuthError::Invalid);
    }
    let port: u32 = port_digits.parse().map_err(|_| AuthError::Invalid)?;
    if port == 0 || port > 65535 {
        return Err(AuthError::Invalid);
    }
    if url.port_or_known_default() != Some(port as u16) {
        return Err(AuthError::Invalid);
    }
    if let Some(query) = url.query() {
        for pair in query.split('&') {
            let name = pair.split_once('=').map(|(name, _)| name).unwrap_or(pair);
            if name == "code" || name == "state" {
                return Err(AuthError::Invalid);
            }
        }
    }
    let after_authority = &after_scheme[raw_authority.len()..];
    if after_authority.is_empty() || after_authority.starts_with('?') {
        let head = &redirect[..redirect.len() - after_scheme.len() + raw_authority.len()];
        return Ok(format!("{head}/{after_authority}"));
    }
    Ok(redirect.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dashboard_auth::DashboardAuth;
    use std::sync::Arc;

    /// RFC 7636 Appendix B vector.
    const VERIFIER: &str = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
    const VERIFIER_S256: &str = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM";
    const WRONG_VERIFIER: &str = "eBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";

    fn s256(verifier: &str) -> String {
        use base64::Engine as _;
        let digest = ring::digest::digest(&ring::digest::SHA256, verifier.as_bytes());
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(digest.as_ref())
    }

    fn test_auth() -> DashboardAuth {
        DashboardAuth::for_tests(
            Arc::new(std::sync::atomic::AtomicU64::new(1_700_000_000)),
            3600,
            3600,
        )
    }

    fn test_identity() -> Identity {
        Identity {
            user_id: "native-user".to_owned(),
            email: "native@example.com".to_owned(),
            display_name: "Native User".to_owned(),
            org_id: String::new(),
            provider: "basic".to_owned(),
        }
    }

    fn password_proof() -> NativeProof {
        NativeProof::Password(test_identity())
    }

    fn redirect_query(redirect: &str, key: &str) -> Option<String> {
        let query = redirect.split_once('?')?.1;
        for pair in query.split('&') {
            if let Some((name, value)) = pair.split_once('=')
                && name == key
            {
                return Some(value.to_owned());
            }
        }
        None
    }

    #[test]
    fn native_broker_s256_matches_rfc7636() {
        assert_eq!(s256(VERIFIER), VERIFIER_S256);
    }

    #[test]
    fn native_broker_requires_loopback_and_s256() {
        let auth = test_auth();
        let broker = auth.native_broker();
        let challenge = s256(VERIFIER);
        let begin = |redirect: &str| broker.begin("basic", &challenge, "S256", redirect, "st-1");

        // Controls: both canonical loopback literals park.
        begin("http://127.0.0.1:8080/callback").expect("v4 parks");
        begin("http://[::1]:8080/callback").expect("v6 parks");

        // DNS, userinfo, encoded and backslash hosts refuse.
        for redirect in [
            "http://localhost:8080/callback",
            "http://user@127.0.0.1:8080/callback",
            "http://user:pass@127.0.0.1:8080/callback",
            "http://%31%32%37%2E0%2E0%2E1:8080/callback",
            "http://127.0.0.1:8080\\callback",
            "http://127.0.0.1:8080/callback\\x",
            "http://127.0.0.1:8080/callback#frag",
            "http://127.0.0.1:8080/callback?code=x",
            "http://127.0.0.1:8080/callback?state=y",
            "http://127.0.0.1:8080/callback?a=1&code=x",
            "http://127.0.0.1/callback",
            "http://127.0.0.1:0/callback",
            "https://127.0.0.1:8080/callback",
            "http://192.168.1.1:8080/callback",
            "http://0.0.0.0:8080/callback",
            "http://2130706433:8080/callback",
            "http://0x7f000001:8080/callback",
            "http://127.0.0.1:8080/callback with space",
            "not a url",
        ] {
            assert_eq!(
                begin(redirect).map(|_| ()),
                Err(AuthError::Invalid),
                "{redirect}"
            );
        }

        // Method must read exactly S256.
        for method in ["plain", "", "s256", "S256 ", " S256"] {
            assert_eq!(
                broker
                    .begin(
                        "basic",
                        &challenge,
                        method,
                        "http://127.0.0.1:8080/callback",
                        "st-1",
                    )
                    .map(|_| ()),
                Err(AuthError::Invalid),
                "method {method:?}"
            );
        }

        // Challenge must read 43 base64url characters.
        for bad in [
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-c",
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cMX",
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw+cM",
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw/cM",
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw=cM",
            "",
        ] {
            assert_eq!(
                broker
                    .begin(
                        "basic",
                        bad,
                        "S256",
                        "http://127.0.0.1:8080/callback",
                        "st-1",
                    )
                    .map(|_| ()),
                Err(AuthError::Invalid),
                "challenge {bad:?}"
            );
        }

        // State past 512 bytes refuses.
        assert_eq!(
            broker
                .begin(
                    "basic",
                    &challenge,
                    "S256",
                    "http://127.0.0.1:8080/callback",
                    &"s".repeat(513),
                )
                .map(|_| ()),
            Err(AuthError::Invalid),
            "oversized state"
        );

        // Empty path canonicalizes to slash; existing queries
        // keep their pairs with `&`.
        let handle = broker
            .begin(
                "basic",
                &challenge,
                "S256",
                "http://127.0.0.1:8080",
                "st-empty",
            )
            .expect("bare authority parks");
        let redirect = broker
            .complete(&handle, "basic", password_proof())
            .expect("completes");
        assert!(
            redirect.starts_with("http://127.0.0.1:8080/?code="),
            "{redirect}"
        );
        assert!(redirect.contains("&state=st-empty"), "{redirect}");
        assert_eq!(redirect_query(&redirect, "code").expect("code").len(), 43);

        let handle = broker
            .begin(
                "basic",
                &challenge,
                "S256",
                "http://127.0.0.1:8080/cb?foo=bar",
                "st-q",
            )
            .expect("query parks");
        let redirect = broker
            .complete(&handle, "basic", password_proof())
            .expect("completes");
        assert!(redirect.contains("?foo=bar&code="), "{redirect}");
        assert!(
            !redirect.contains("native-user"),
            "no identity leaks: {redirect}"
        );

        // A mismatched provider never completes.
        let handle = begin("http://127.0.0.1:8081/other").expect("parks");
        assert_eq!(
            broker
                .complete(&handle, "nous", password_proof())
                .map(|_| ()),
            Err(AuthError::Invalid),
            "provider mismatch"
        );
    }

    #[test]
    fn native_broker_wrong_verifier_spends_code() {
        let auth = test_auth();
        let broker = auth.native_broker();
        let handle = broker
            .begin(
                "basic",
                &s256(VERIFIER),
                "S256",
                "http://127.0.0.1:8080/cb",
                "st-spend",
            )
            .expect("begin");
        let redirect = broker
            .complete(&handle, "basic", password_proof())
            .expect("complete");
        let code = redirect_query(&redirect, "code").expect("code");
        assert_eq!(
            broker.redeem(&code, WRONG_VERIFIER).map(|_| ()),
            Err(AuthError::Invalid),
            "wrong verifier"
        );
        assert_eq!(
            broker.redeem(&code, VERIFIER).map(|_| ()),
            Err(AuthError::Invalid),
            "spent code stays spent"
        );
        assert_eq!(
            broker
                .redeem("unknown-code-value-01234567890123456789012", VERIFIER)
                .map(|_| ()),
            Err(AuthError::Invalid),
            "unknown code"
        );

        // Even a malformed verifier spends the code: the code is
        // taken before anything about the verifier is checked.
        let handle = broker
            .begin(
                "basic",
                &s256(VERIFIER),
                "S256",
                "http://127.0.0.1:8080/cb",
                "st-shape",
            )
            .expect("begin");
        let redirect = broker
            .complete(&handle, "basic", password_proof())
            .expect("complete");
        let code = redirect_query(&redirect, "code").expect("code");
        assert_eq!(
            broker.redeem(&code, "short").map(|_| ()),
            Err(AuthError::Invalid),
            "malformed verifier"
        );
        assert_eq!(
            broker.redeem(&code, VERIFIER).map(|_| ()),
            Err(AuthError::Invalid),
            "shaped spend stays spent"
        );
    }

    #[test]
    fn native_broker_expires_both_stages() {
        let now = Arc::new(std::sync::atomic::AtomicU64::new(1_700_000_000));
        let auth = DashboardAuth::for_tests(now.clone(), 3600, 3600);
        let broker = auth.native_broker();
        let order = std::sync::atomic::Ordering::SeqCst;

        // A pending row lives 600 ticks.
        let pending = broker
            .begin(
                "basic",
                &s256(VERIFIER),
                "S256",
                "http://127.0.0.1:8080/cb",
                "st-pending",
            )
            .expect("begin");
        now.fetch_add(601, order);
        assert_eq!(
            broker
                .complete(&pending, "basic", password_proof())
                .map(|_| ()),
            Err(AuthError::Invalid),
            "pending expired"
        );

        // An issued code lives 120 ticks.
        let pending = broker
            .begin(
                "basic",
                &s256(VERIFIER),
                "S256",
                "http://127.0.0.1:8080/cb",
                "st-code",
            )
            .expect("begin");
        let redirect = broker
            .complete(&pending, "basic", password_proof())
            .expect("complete");
        let code = redirect_query(&redirect, "code").expect("code");
        now.fetch_add(121, order);
        assert_eq!(
            broker.redeem(&code, VERIFIER).map(|_| ()),
            Err(AuthError::Invalid),
            "code expired"
        );

        // Just inside both windows the round trip binds the proof.
        let pending = broker
            .begin(
                "basic",
                &s256(VERIFIER),
                "S256",
                "http://127.0.0.1:8080/cb",
                "st-fresh",
            )
            .expect("begin");
        now.fetch_add(599, order);
        let redirect = broker
            .complete(&pending, "basic", password_proof())
            .expect("complete inside window");
        let code = redirect_query(&redirect, "code").expect("code");
        now.fetch_add(119, order);
        match broker
            .redeem(&code, VERIFIER)
            .expect("redeem inside window")
        {
            NativeProof::Password(identity) => assert_eq!(identity.user_id, "native-user"),
            NativeProof::OAuth(_) => panic!("wrong proof arm"),
        }
    }

    #[test]
    fn native_broker_caps_pending_and_total() {
        let auth = test_auth();
        let broker = auth.native_broker();
        let challenge = s256(VERIFIER);
        let park = |state: &str| {
            broker.begin(
                "basic",
                &challenge,
                "S256",
                "http://127.0.0.1:8080/cb",
                state,
            )
        };

        // Eight pending park in the single bucket; the ninth refuses.
        let mut handles = Vec::new();
        for i in 0..8 {
            handles.push(park(&format!("st-{i}")).expect("parks"));
        }
        assert_eq!(
            park("st-9").map(|_| ()),
            Err(AuthError::Capacity),
            "bucket full"
        );
        for handle in handles {
            broker
                .complete(&handle, "basic", password_proof())
                .expect("complete");
        }

        // Eight codes live; topping up to the shared cap refuses next.
        for i in 8..256 {
            let handle = park(&format!("st-{i}")).expect("parks under cap");
            broker
                .complete(&handle, "basic", password_proof())
                .expect("complete");
        }
        assert_eq!(
            park("st-full").map(|_| ()),
            Err(AuthError::Capacity),
            "shared cap"
        );
    }

    const ROUNDTRIP_YAML: &str = "dashboard:\n  public_url: https://dash.example.com\n  basic_auth:\n    username: op\n    password: s3cret!\n";
    const ROUNDTRIP_ORIGIN: &str = "https://dash.example.com";

    fn roundtrip_state() -> (tempfile::TempDir, crate::http::HttpState) {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.yaml"), ROUNDTRIP_YAML).expect("write config");
        let auth =
            crate::dashboard_auth::load_with_env(dir.path(), &std::collections::HashMap::new())
                .expect("auth loads");
        let state = std::sync::Arc::new(
            crate::state::RuntimeState::new(std::process::id(), dir.path().to_path_buf())
                .with_dashboard_auth(auth),
        );
        (dir, state)
    }

    async fn serve_dashboard(
        state: crate::http::HttpState,
    ) -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("ephemeral bind");
        let base = format!("http://{}", listener.local_addr().expect("local addr"));
        let app = crate::http::dashboard_router(state);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (base, server)
    }

    fn http_client() -> reqwest::Client {
        reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("client")
    }

    fn set_cookies(response: &reqwest::Response) -> Vec<String> {
        response
            .headers()
            .get_all(axum::http::header::SET_COOKIE)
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

    fn post_json(path: &str, body: serde_json::Value) -> Request<axum::body::Body> {
        Request::builder()
            .method("POST")
            .uri(path)
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .expect("request")
    }

    async fn read_json(response: Response) -> serde_json::Value {
        let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .expect("body");
        serde_json::from_slice(&bytes).expect("json")
    }

    #[tokio::test]
    async fn native_broker_http_roundtrip() {
        let (_dir, state) = roundtrip_state();
        let (base, _server) = serve_dashboard(state).await;
        let client = http_client();
        let challenge = s256(VERIFIER);

        // Authorize parks the request: broker cookie plus 302 to /login.
        let authorize = client
            .get(format!(
                "{base}/auth/native/authorize?provider=basic&code_challenge={challenge}&code_challenge_method=S256&redirect_uri=http%3A%2F%2F127.0.0.1%3A9%2Fcb&state=st-roundtrip"
            ))
            .header("Host", "dash.example.com")
            .send()
            .await
            .expect("authorize");
        assert_eq!(authorize.status(), 302);
        assert_eq!(
            authorize
                .headers()
                .get(axum::http::header::LOCATION)
                .expect("location")
                .to_str()
                .expect("ascii"),
            "/login"
        );
        let cookies = set_cookies(&authorize);
        let broker = cookie_value(&cookies, BROKER_COOKIE).expect("broker cookie");
        assert!(
            cookies
                .iter()
                .any(|cookie| cookie.starts_with(&format!("{BROKER_COOKIE}="))
                    && cookie.contains("Max-Age=600")
                    && cookie.contains("HttpOnly")
                    && cookie.contains("Secure")
                    && cookie.contains("SameSite=Lax")),
            "{cookies:?}"
        );

        // Password login with the broker cookie completes to
        // loopback: no session cookies issued.
        let login = client
            .post(format!("{base}/auth/password-login"))
            .header("Origin", ROUNDTRIP_ORIGIN)
            .header("Host", "dash.example.com")
            .header("Cookie", format!("{BROKER_COOKIE}={broker}"))
            .json(&serde_json::json!({
                "provider": "basic",
                "username": "op",
                "password": "s3cret!",
                "next": "/",
            }))
            .send()
            .await
            .expect("login");
        assert_eq!(login.status(), 200);
        let login_cookies = set_cookies(&login);
        assert!(
            cookie_value(&login_cookies, "hermes_session_at").is_none(),
            "no session cookies: {login_cookies:?}"
        );
        assert!(
            cookie_value(&login_cookies, "hermes_session_rt").is_none(),
            "no session cookies: {login_cookies:?}"
        );
        let body: serde_json::Value = login.json().await.expect("json");
        assert_eq!(body.get("ok"), Some(&serde_json::Value::Bool(true)));
        let next = body.get("next").and_then(|v| v.as_str()).expect("next");
        assert!(next.starts_with("http://127.0.0.1:9/cb?code="), "{next}");
        assert!(next.contains("&state=st-roundtrip"), "{next}");
        let code = redirect_query(next, "code").expect("code");

        // The code redeems to native tokens with no cookies at
        // all, even when the peer offers a bearer.
        let token = client
            .post(format!("{base}/auth/native/token"))
            .header("Host", "dash.example.com")
            .header("Authorization", "Bearer invalid")
            .json(&serde_json::json!({"code": code, "code_verifier": VERIFIER}))
            .send()
            .await
            .expect("token");
        assert_eq!(token.status(), 200);
        assert!(set_cookies(&token).is_empty(), "no cookies");
        let body: serde_json::Value = token.json().await.expect("json");
        assert_eq!(
            body.get("token_type").and_then(|v| v.as_str()),
            Some("Bearer")
        );
        assert_eq!(body.get("provider").and_then(|v| v.as_str()), Some("basic"));
        assert_eq!(body.get("user_id").and_then(|v| v.as_str()), Some("op"));
        let access = body
            .get("access_token")
            .and_then(|v| v.as_str())
            .expect("access")
            .to_owned();
        assert!(body.get("refresh_token").and_then(|v| v.as_str()).is_some());
        assert!(body.get("expires_at").and_then(|v| v.as_u64()).is_some());

        // A bearer without a code still refuses.
        let denied = client
            .post(format!("{base}/auth/native/token"))
            .header("Host", "dash.example.com")
            .header("Authorization", format!("Bearer {access}"))
            .json(&serde_json::json!({
                "code": "spent-or-bogus-code-01234567890123456789012",
                "code_verifier": VERIFIER,
            }))
            .send()
            .await
            .expect("denied");
        assert_eq!(denied.status(), 400);
        assert_eq!(
            denied.json::<serde_json::Value>().await.expect("json"),
            serde_json::json!({"Detail": "Invalid or expired authorization code."})
        );

        // The minted bearer verifies on auth/me.
        let me = client
            .get(format!("{base}/api/auth/me"))
            .header("Host", "dash.example.com")
            .header("Authorization", format!("Bearer {access}"))
            .send()
            .await
            .expect("me");
        assert_eq!(me.status(), 200);
        let body: serde_json::Value = me.json().await.expect("json");
        assert_eq!(body.get("user_id").and_then(|v| v.as_str()), Some("op"));
        assert_eq!(body.get("provider").and_then(|v| v.as_str()), Some("basic"));
    }

    #[tokio::test]
    async fn native_broker_refresh_requires_native_grant() {
        let (_dir, state) = roundtrip_state();
        let auth = state.dashboard_auth();
        let identity = || Identity {
            user_id: "op".to_owned(),
            email: String::new(),
            display_name: String::new(),
            org_id: String::new(),
            provider: "basic".to_owned(),
        };
        let native = auth
            .mint(identity(), crate::dashboard_auth::Channel::Native, None)
            .expect("mint native");

        // Refresh returns new tokens in the token shape.
        let response = post_native_refresh(
            State(state.clone()),
            post_json(
                "/auth/native/refresh",
                serde_json::json!({"refresh_token": native.refresh_token}),
            ),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(response.headers().get_all("set-cookie").iter().count() == 0);
        let body = read_json(response).await;
        assert_eq!(
            body.get("token_type").and_then(|v| v.as_str()),
            Some("Bearer")
        );
        let access = body
            .get("access_token")
            .and_then(|v| v.as_str())
            .expect("access");
        let refresh = body
            .get("refresh_token")
            .and_then(|v| v.as_str())
            .expect("refresh");
        assert_ne!(access, native.access_token);
        assert_ne!(refresh, native.refresh_token);

        // The consumed grant refuses with the expired shape.
        let response = post_native_refresh(
            State(state.clone()),
            post_json(
                "/auth/native/refresh",
                serde_json::json!({"refresh_token": native.refresh_token}),
            ),
        )
        .await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            read_json(response).await,
            serde_json::json!({
                "error": "session_expired",
                "Detail": "Refresh token expired or invalid; start a new sign-in.",
            })
        );

        // Browser grants refuse on the native endpoint.
        let browser = auth
            .mint(identity(), crate::dashboard_auth::Channel::Browser, None)
            .expect("mint browser");
        let response = post_native_refresh(
            State(state.clone()),
            post_json(
                "/auth/native/refresh",
                serde_json::json!({"refresh_token": browser.refresh_token}),
            ),
        )
        .await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

        // Missing and empty tokens refuse plainly.
        for body in [
            serde_json::json!({}),
            serde_json::json!({"refresh_token": ""}),
        ] {
            let response = post_native_refresh(
                State(state.clone()),
                post_json("/auth/native/refresh", body),
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(
                read_json(response).await,
                serde_json::json!({"Detail": "refresh_token required"})
            );
        }
    }
}
