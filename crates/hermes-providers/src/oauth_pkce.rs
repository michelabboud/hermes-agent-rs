//! OAuth2 authorization-code + PKCE helpers (feature `oauth2-pkce`).
//!
//! Built on the `oauth2` crate (5.0.0): challenge/state generation,
//! authorize-URL construction, and token exchange over a
//! caller-supplied [`AsyncHttpClient`](oauth2::AsyncHttpClient)
//! (the integrator supplies its reqwest-backed client; tests supply
//! a fake — no network in unit tests).
//!
//! Troll constraint: the loopback listener binds `127.0.0.1:0` only.
//! The operating system assigns the port; the redirect URI is built
//! from the read-back address. No port is hardcoded, reserved, or
//! leased here. Secrets (verifier, client secret, tokens) travel as
//! [`SecretString`] and never appear in error text.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use oauth2::basic::BasicClient;
use oauth2::{
    AuthUrl, AuthorizationCode, ClientId, ClientSecret, CsrfToken, EndpointNotSet, EndpointSet,
    PkceCodeChallenge, PkceCodeVerifier, RedirectUrl, Scope, TokenResponse, TokenUrl,
};

/// Fully-configured basic client for one PKCE flow.
type PkceClient =
    BasicClient<EndpointSet, EndpointNotSet, EndpointNotSet, EndpointNotSet, EndpointSet>;
use secrecy::{ExposeSecret, SecretString};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// OAuth PKCE helper errors. Messages never contain secrets.
#[derive(Debug, thiserror::Error)]
pub enum PkceError {
    /// Invalid configuration (bad URL, non-loopback redirect, ...).
    #[error("pkce configuration error: {0}")]
    Configuration(String),
    /// Loopback listener I/O failure.
    #[error("pkce loopback io error: {0}")]
    Io(std::io::Error),
    /// No callback arrived before the deadline.
    #[error("pkce loopback callback timed out")]
    Timeout,
    /// Callback `state` did not match the generated CSRF token.
    #[error("pkce state mismatch")]
    StateMismatch,
    /// Provider returned an OAuth error instead of a code.
    #[error("pkce provider error: {0}")]
    ProviderError(String),
    /// Malformed callback request.
    #[error("pkce malformed callback: {0}")]
    MalformedCallback(String),
    /// Token exchange failed.
    #[error("pkce token exchange failed: {0}")]
    TokenExchange(String),
}

/// Provider OAuth endpoints plus client identity.
#[derive(Debug, Clone)]
pub struct PkceConfig {
    /// OAuth client id.
    pub client_id: String,
    /// Optional confidential client secret (public clients use PKCE
    /// with no secret).
    pub client_secret: Option<SecretString>,
    /// Authorization endpoint URL.
    pub auth_url: String,
    /// Token endpoint URL.
    pub token_url: String,
    /// Requested scopes.
    pub scopes: Vec<String>,
}

/// An in-flight PKCE authorization: what to open in the browser and
/// what to keep for the exchange. The verifier is secret and is
/// redacted by `SecretString`'s `Debug`.
#[derive(Debug, Clone)]
pub struct PkceAuthorization {
    /// URL to open in the user's browser.
    pub authorization_url: String,
    /// Loopback redirect URI the provider returns to.
    pub redirect_uri: String,
    /// CSRF state token to validate on callback.
    pub state: String,
    /// PKCE verifier for the token exchange (SHA-256 challenge
    /// already embedded in `authorization_url`).
    pub verifier: SecretString,
}

/// Exchanged tokens. Tokens are secret; `Debug` redacts them.
#[derive(Clone)]
pub struct AccessTokenSet {
    /// OAuth access token.
    pub access_token: SecretString,
    /// Refresh token, when the provider issued one.
    pub refresh_token: Option<SecretString>,
    /// Token lifetime in seconds, when reported.
    pub expires_in: Option<u64>,
}

impl std::fmt::Debug for AccessTokenSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AccessTokenSet")
            .field("access_token", &"[redacted]")
            .field(
                "refresh_token",
                &self.refresh_token.as_ref().map(|_| "[redacted]"),
            )
            .field("expires_in", &self.expires_in)
            .finish()
    }
}

fn build_client(config: &PkceConfig, redirect_uri: &str) -> Result<PkceClient, PkceError> {
    let auth_url = AuthUrl::new(config.auth_url.clone())
        .map_err(|e| PkceError::Configuration(format!("bad auth_url: {e}")))?;
    let token_url = TokenUrl::new(config.token_url.clone())
        .map_err(|e| PkceError::Configuration(format!("bad token_url: {e}")))?;
    let redirect = RedirectUrl::new(redirect_uri.to_owned())
        .map_err(|e| PkceError::Configuration(format!("bad redirect_uri: {e}")))?;
    assert_loopback_redirect(redirect_uri)?;
    let mut client = BasicClient::new(ClientId::new(config.client_id.clone()))
        .set_auth_uri(auth_url)
        .set_token_uri(token_url)
        .set_redirect_uri(redirect);
    if let Some(secret) = &config.client_secret {
        client = client.set_client_secret(ClientSecret::new(secret.expose_secret().to_owned()));
    }
    Ok(client)
}

fn assert_loopback_redirect(redirect_uri: &str) -> Result<(), PkceError> {
    let host = redirect_uri
        .split("://")
        .nth(1)
        .unwrap_or("")
        .split('/')
        .next()
        .unwrap_or("")
        .rsplit('@')
        .next()
        .unwrap_or("")
        .split(':')
        .next()
        .unwrap_or("");
    if host == "127.0.0.1" || host == "localhost" || host == "[::1]" {
        Ok(())
    } else {
        Err(PkceError::Configuration(
            "redirect_uri must target the loopback interface".to_owned(),
        ))
    }
}

/// Start a PKCE flow: fresh CSRF state + SHA-256 challenge, and the
/// authorize URL embedding both.
pub fn begin_pkce(config: &PkceConfig, redirect_uri: &str) -> Result<PkceAuthorization, PkceError> {
    let client = build_client(config, redirect_uri)?;
    let (pkce_challenge, pkce_verifier) = PkceCodeChallenge::new_random_sha256();
    let mut request = client
        .authorize_url(CsrfToken::new_random)
        .set_pkce_challenge(pkce_challenge);
    if !config.scopes.is_empty() {
        let scopes: Vec<Scope> = config
            .scopes
            .iter()
            .map(|s| Scope::new(s.clone()))
            .collect();
        request = request.add_scopes(scopes);
    }
    let (url, state) = request.url();
    Ok(PkceAuthorization {
        authorization_url: url.to_string(),
        redirect_uri: redirect_uri.to_owned(),
        state: state.secret().clone(),
        verifier: SecretString::new(pkce_verifier.secret().clone().into_boxed_str()),
    })
}

/// Bind the loopback listener on `127.0.0.1:0` and return it with the
/// redirect URI built from the assigned address. The only bind this
/// module ever performs.
pub async fn bind_loopback() -> Result<(TcpListener, String), PkceError> {
    let listener = TcpListener::bind(("127.0.0.1", 0u16))
        .await
        .map_err(PkceError::Io)?;
    let addr: SocketAddr = listener.local_addr().map_err(PkceError::Io)?;
    Ok((
        listener,
        format!("http://127.0.0.1:{}/callback", addr.port()),
    ))
}

/// Wait for the provider redirect on `listener`, validate `state`,
/// and return the authorization code. Responds `200` on success and
/// `400` on any mismatch, then closes the connection. One request
/// only — a stray browser probe (favicon) is rejected, not retried;
/// callers that need probe tolerance should retry around this.
pub async fn wait_for_code(
    listener: TcpListener,
    expected_state: &str,
    timeout: Duration,
) -> Result<String, PkceError> {
    let accept = listener.accept();
    let (mut stream, _peer) = match tokio::time::timeout(timeout, accept).await {
        Ok(Ok(pair)) => pair,
        Ok(Err(e)) => return Err(PkceError::Io(e)),
        Err(_) => return Err(PkceError::Timeout),
    };
    let mut buffer = vec![0u8; 8192];
    let read = tokio::time::timeout(timeout, stream.read(&mut buffer)).await;
    let n = match read {
        Ok(Ok(n)) => n,
        Ok(Err(e)) => return Err(PkceError::Io(e)),
        Err(_) => return Err(PkceError::Timeout),
    };
    if n == 0 {
        let _ = respond(&mut stream, 400, "empty callback").await;
        return Err(PkceError::MalformedCallback("empty request".to_owned()));
    }
    let request = String::from_utf8_lossy(&buffer[..n]).into_owned();
    match parse_callback(&request, expected_state) {
        Ok(code) => {
            let _ = respond(
                &mut stream,
                200,
                "Sign-in complete. You can close this tab.",
            )
            .await;
            Ok(code)
        }
        Err(error) => {
            let status = 400;
            let _ = respond(&mut stream, status, "Sign-in failed.").await;
            Err(error)
        }
    }
}

async fn respond(stream: &mut TcpStream, status: u16, body: &str) -> std::io::Result<()> {
    let reason = if status == 200 { "OK" } else { "Bad Request" };
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\ncontent-type: text/plain; charset=utf-8\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(response.as_bytes()).await?;
    stream.flush().await
}

fn parse_callback(request: &str, expected_state: &str) -> Result<String, PkceError> {
    let request_line = request
        .lines()
        .next()
        .ok_or_else(|| PkceError::MalformedCallback("missing request line".to_owned()))?;
    let target = request_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| PkceError::MalformedCallback("missing request target".to_owned()))?;
    let query = target.split('?').nth(1).unwrap_or("");
    let mut code: Option<String> = None;
    let mut state: Option<String> = None;
    let mut error: Option<String> = None;
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        let decoded = percent_decode(value);
        match key {
            "code" => code = Some(decoded),
            "state" => state = Some(decoded),
            "error" => error = Some(decoded),
            _ => {}
        }
    }
    if let Some(error) = error {
        return Err(PkceError::ProviderError(error));
    }
    let code = code
        .filter(|c| !c.is_empty())
        .ok_or_else(|| PkceError::MalformedCallback("missing code parameter".to_owned()))?;
    match state {
        Some(returned) if states_match(&returned, expected_state) => Ok(code),
        _ => Err(PkceError::StateMismatch),
    }
}

fn states_match(returned: &str, expected: &str) -> bool {
    // Length-independent comparison intent: state tokens are
    // high-entropy; a plain equality plus length check is the
    // documented behavior here (no secret comparison oracle beyond
    // the provider's own redirect).
    returned == expected
}

fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
            if let Ok(byte) = u8::from_str_radix(hex, 16) {
                out.push(byte);
                i += 3;
                continue;
            }
        }
        out.push(if bytes[i] == b'+' { b' ' } else { bytes[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Single-use, expiring store for in-flight PKCE authorizations,
/// keyed by the CSRF `state`. The integrator stores the
/// [`PkceAuthorization`] returned by [`begin_pkce`] when the flow
/// starts and [`take`](PkceFlowStore::take)s it exactly once when
/// the provider redirects back: a taken or expired entry can never
/// be replayed, and the verifier inside is dropped with the entry.
/// Expired entries are pruned lazily on store/take.
#[derive(Debug, Default)]
pub struct PkceFlowStore {
    entries: Mutex<HashMap<String, (PkceAuthorization, Instant)>>,
}

impl PkceFlowStore {
    /// Empty store.
    pub fn new() -> Self {
        PkceFlowStore::default()
    }

    /// Store `authorization` under its `state`, expiring after `ttl`.
    /// Storing under an existing state replaces the previous entry.
    pub fn store(&self, authorization: PkceAuthorization, ttl: Duration) {
        let deadline = Instant::now() + ttl;
        let mut entries = self.entries.lock().expect("pkce flow store poisoned");
        prune_expired(&mut entries, Instant::now());
        entries.insert(authorization.state.clone(), (authorization, deadline));
    }

    /// Begin a flow and store it: returns the stored authorization
    /// (open `authorization_url` in the browser), keyed for a later
    /// single-use [`take`](PkceFlowStore::take) by its `state`.
    pub fn begin_and_store(
        &self,
        config: &PkceConfig,
        redirect_uri: &str,
        ttl: Duration,
    ) -> Result<PkceAuthorization, PkceError> {
        let authorization = begin_pkce(config, redirect_uri)?;
        self.store(authorization.clone(), ttl);
        Ok(authorization)
    }

    /// Take (and remove) the authorization for `state`. Returns
    /// `None` for unknown, already-taken, or expired states; the
    /// wrong-state probe never consumes the real entry.
    pub fn take(&self, state: &str) -> Option<PkceAuthorization> {
        let mut entries = self.entries.lock().expect("pkce flow store poisoned");
        let (authorization, deadline) = entries.remove(state)?;
        if Instant::now() >= deadline {
            None
        } else {
            Some(authorization)
        }
    }

    /// Number of live (unexpired, untaken) entries.
    pub fn len(&self) -> usize {
        let mut entries = self.entries.lock().expect("pkce flow store poisoned");
        prune_expired(&mut entries, Instant::now());
        entries.len()
    }

    /// Whether no live entries remain.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn prune_expired(entries: &mut HashMap<String, (PkceAuthorization, Instant)>, now: Instant) {
    entries.retain(|_, (_, deadline)| *deadline > now);
}

/// Exchange an authorization code for tokens using the caller's HTTP
/// client (any [`AsyncHttpClient`](oauth2::AsyncHttpClient), e.g. a
/// closure over `reqwest::Client`). Error text is the oauth2 error's
/// display form; it carries provider error codes, never secrets.
pub async fn exchange_code<C>(
    http_client: &C,
    config: &PkceConfig,
    authorization: &PkceAuthorization,
    code: &str,
) -> Result<AccessTokenSet, PkceError>
where
    C: for<'c> oauth2::AsyncHttpClient<'c>,
{
    let client = build_client(config, &authorization.redirect_uri)?;
    let verifier = PkceCodeVerifier::new(authorization.verifier.expose_secret().to_owned());
    let token = client
        .exchange_code(AuthorizationCode::new(code.to_owned()))
        .set_pkce_verifier(verifier)
        .request_async(http_client)
        .await
        .map_err(|e| PkceError::TokenExchange(e.to_string()))?;
    Ok(AccessTokenSet {
        access_token: SecretString::new(token.access_token().secret().clone().into_boxed_str()),
        refresh_token: token
            .refresh_token()
            .map(|t| SecretString::new(t.secret().clone().into_boxed_str())),
        expires_in: token.expires_in().map(|d| d.as_secs()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;
    use std::sync::{Arc, Mutex};

    fn config() -> PkceConfig {
        PkceConfig {
            client_id: "test-client".to_owned(),
            client_secret: None,
            auth_url: "http://127.0.0.1:9/authorize".to_owned(),
            token_url: "http://127.0.0.1:9/token".to_owned(),
            scopes: vec!["openid".to_owned()],
        }
    }

    #[tokio::test]
    async fn begin_pkce_embeds_challenge_state_and_loopback_redirect() {
        let (_listener, redirect_uri) = bind_loopback().await.unwrap();
        let auth = begin_pkce(&config(), &redirect_uri).unwrap();
        assert!(
            auth.authorization_url.contains("code_challenge="),
            "{}",
            auth.authorization_url
        );
        assert!(
            auth.authorization_url
                .contains("code_challenge_method=S256")
        );
        assert!(
            auth.authorization_url
                .contains(&format!("state={}", auth.state))
        );
        assert!(
            auth.authorization_url
                .contains("redirect_uri=http%3A%2F%2F127.0.0.1%3A")
        );
        assert!(!auth.state.is_empty());
        assert!(!auth.verifier.expose_secret().is_empty());
    }

    #[test]
    fn non_loopback_redirect_rejected() {
        let err = begin_pkce(&config(), "http://203.0.113.9/callback").unwrap_err();
        assert!(matches!(err, PkceError::Configuration(_)), "{err:?}");
        let err = begin_pkce(&config(), "https://evil.example/callback").unwrap_err();
        assert!(matches!(err, PkceError::Configuration(_)), "{err:?}");
    }

    #[tokio::test]
    async fn loopback_binds_port_zero_and_reads_back() {
        let (listener, redirect_uri) = bind_loopback().await.unwrap();
        let addr = listener.local_addr().unwrap();
        assert_eq!(addr.ip().to_string(), "127.0.0.1");
        assert_ne!(
            addr.port(),
            0,
            "OS-assigned port read back, never hardcoded"
        );
        assert_eq!(
            redirect_uri,
            format!("http://127.0.0.1:{}/callback", addr.port())
        );
    }

    async fn drive_callback(redirect_uri: &str, state: &str, code_query: &str) -> String {
        let port: u16 = redirect_uri
            .split(':')
            .nth(2)
            .and_then(|s| s.split('/').next())
            .and_then(|s| s.parse().ok())
            .unwrap();
        let mut stream = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        let request = format!(
            "GET /callback?code={code_query}&state={state} HTTP/1.1\r\nhost: 127.0.0.1\r\n\r\n"
        );
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut response = String::new();
        let _ = tokio::time::timeout(Duration::from_secs(2), stream.read_to_string(&mut response))
            .await;
        response
    }

    #[tokio::test]
    async fn wait_for_code_returns_code_and_answers_200() {
        let (listener, redirect_uri) = bind_loopback().await.unwrap();
        let state = "csrf-state-token";
        let driver_uri = redirect_uri.clone();
        let driver = drive_callback(&driver_uri, state, "authcode123");
        let code_fut = wait_for_code(listener, state, Duration::from_secs(5));
        let (code, response) = tokio::join!(code_fut, driver);
        assert_eq!(code.unwrap(), "authcode123");
        assert!(response.contains("200"), "{response}");
    }

    #[tokio::test]
    async fn wait_for_code_rejects_wrong_state() {
        let (listener, redirect_uri) = bind_loopback().await.unwrap();
        let driver_uri = redirect_uri.clone();
        let driver = drive_callback(&driver_uri, "wrong-state", "authcode123");
        let result_fut = wait_for_code(listener, "expected-state", Duration::from_secs(5));
        let (result, response) = tokio::join!(result_fut, driver);
        assert!(matches!(result.unwrap_err(), PkceError::StateMismatch));
        assert!(response.contains("400"), "{response}");
    }

    #[tokio::test]
    async fn exchange_code_with_fake_http_client() {
        let seen_body: Arc<Mutex<String>> = Arc::default();
        let seen = seen_body.clone();
        let http_client = move |request: oauth2::HttpRequest| {
            let seen = seen.clone();
            async move {
                let body = String::from_utf8_lossy(request.body()).into_owned();
                *seen.lock().unwrap() = body;
                Ok::<oauth2::HttpResponse, Infallible>(
                    oauth2::http::Response::builder()
                        .status(200)
                        .header("content-type", "application/json")
                        .body(
                            br#"{"access_token":"tok-abc","token_type":"Bearer","expires_in":3600,"refresh_token":"ref-xyz"}"#
                                .to_vec(),
                        )
                        .unwrap(),
                )
            }
        };
        let cfg = config();
        let (_listener, redirect_uri) = bind_loopback().await.unwrap();
        let auth = begin_pkce(&cfg, &redirect_uri).unwrap();
        let tokens = exchange_code(&http_client, &cfg, &auth, "the-code")
            .await
            .unwrap();
        assert_eq!(tokens.access_token.expose_secret(), "tok-abc");
        assert_eq!(
            tokens.refresh_token.as_ref().unwrap().expose_secret(),
            "ref-xyz"
        );
        assert_eq!(tokens.expires_in, Some(3600));
        let body = seen_body.lock().unwrap().clone();
        assert!(body.contains("grant_type=authorization_code"), "{body}");
        assert!(body.contains("code_verifier="), "{body}");
        assert!(
            body.contains(&format!("code_verifier={}", auth.verifier.expose_secret())),
            "{body}"
        );
        assert!(body.contains("code=the-code"), "{body}");
        // Debug must never leak token material.
        let debug = format!("{:?}", tokens);
        assert!(
            !debug.contains("tok-abc") && !debug.contains("ref-xyz"),
            "{debug}"
        );
    }

    #[tokio::test]
    async fn flow_store_take_is_single_use_and_state_keyed() {
        let store = PkceFlowStore::new();
        let (_listener, redirect_uri) = bind_loopback().await.unwrap();
        let auth = store
            .begin_and_store(&config(), &redirect_uri, Duration::from_secs(60))
            .unwrap();
        assert_eq!(store.len(), 1);
        // Wrong state: no entry, real entry untouched.
        assert!(store.take("wrong-state").is_none());
        assert_eq!(store.len(), 1);
        let taken = store.take(&auth.state).expect("live entry");
        assert_eq!(taken.state, auth.state);
        assert_eq!(
            taken.verifier.expose_secret(),
            auth.verifier.expose_secret()
        );
        // Single-use: the same state can never be taken twice.
        assert!(store.take(&auth.state).is_none());
        assert!(store.is_empty());
    }

    #[tokio::test]
    async fn flow_store_expired_entries_are_refused() {
        let store = PkceFlowStore::new();
        let (_listener, redirect_uri) = bind_loopback().await.unwrap();
        let auth = begin_pkce(&config(), &redirect_uri).unwrap();
        store.store(auth.clone(), Duration::ZERO);
        assert!(store.take(&auth.state).is_none(), "expired at store time");
        assert!(store.is_empty());
    }
}
