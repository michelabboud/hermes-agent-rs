//! OAuth2 authorization-code + PKCE helpers (feature `oauth2-pkce`).
//!
//! Built on the `oauth2` crate (5.0.0): challenge/state generation,
//! authorize-URL construction, and token exchange over a
//! caller-supplied [`AsyncHttpClient`](oauth2::AsyncHttpClient)
//! (the integrator supplies its reqwest-backed client; tests supply
//! a fake — no network beyond loopback in unit tests).
//!
//! Engine semantics mirror Python
//! `hermes_cli/auth_oauth_pkce_plugin.py` (`PKCELoopbackSession`,
//! `validate_config`, `parse_oauth_callback_url`,
//! `_validate_callback_params`) and the `providers/base.py`
//! `PKCESession` protocol: validate config before any bind/network,
//! serve the loopback listener until a valid callback, the deadline,
//! or cancellation (wrong-path probes such as favicon requests get
//! a 404 and serving continues), support pasting a bare code or a
//! full callback URL as the exchange trigger, and exchange exactly
//! once — callback XOR paste wins, the loser observes
//! [`PkceError::AlreadyExchanged`]. The listener is owned by
//! [`PkceSession`] and closed on every exit path.
//!
//! Manual-paste mode: a config with `manual_redirect_uri` set
//! (Anthropic's Hermes-native flow) uses that fixed HTTPS redirect
//! verbatim and binds no listener; the user pastes `code#state`
//! (or the callback URL) back through
//! [`parse_pasted_code`]/[`PkceSession::submit_code`] semantics.
//!
//! Troll constraint: the loopback listener binds `127.0.0.1:0` only.
//! The operating system assigns the port; the redirect URI is built
//! from the read-back address. No port is hardcoded, reserved, or
//! leased here, and a pinned `redirect_port` in config is refused
//! outright (never bound, never probe-close-rebound). Secrets
//! (verifier, client secret, tokens) travel as [`SecretString`] and
//! never appear in error text or `Debug` output.

use std::collections::HashMap;
use std::fmt;
use std::net::SocketAddr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use oauth2::basic::BasicClient;
use oauth2::{
    AuthUrl, AuthorizationCode, ClientId, ClientSecret, CsrfToken, EndpointNotSet, EndpointSet,
    PkceCodeChallenge, PkceCodeVerifier, RedirectUrl, Scope, TokenResponse, TokenUrl,
};

/// Fully-configured basic client for one PKCE flow.
type PkceClient =
    BasicClient<EndpointSet, EndpointNotSet, EndpointNotSet, EndpointNotSet, EndpointSet>;
pub use secrecy::{ExposeSecret, SecretString};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// Default loopback redirect path (Python `redirect_path="/callback"`).
pub const DEFAULT_REDIRECT_PATH: &str = "/callback";

/// Default callback wait timeout (Python
/// `DEFAULT_OAUTH_TIMEOUT_SECONDS`: 10 minutes).
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(600);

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
    /// User declined consent (`error=access_denied`); Python's
    /// retryable `OAuthLoginCancelled` analogue.
    #[error("pkce authorization denied by user")]
    AccessDenied,
    /// Malformed callback request.
    #[error("pkce malformed callback: {0}")]
    MalformedCallback(String),
    /// Token exchange failed.
    #[error("pkce token exchange failed: {0}")]
    TokenExchange(String),
    /// The single exchange slot was already claimed (callback XOR
    /// paste; the loser observes this, never a second exchange).
    #[error("pkce authorization code already exchanged")]
    AlreadyExchanged,
    /// The session was closed before a callback arrived.
    #[error("pkce loopback flow cancelled")]
    Cancelled,
}

/// Provider OAuth endpoints plus client identity. `Debug` redacts
/// the client secret.
#[derive(Clone)]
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
    /// Loopback redirect path (`/callback` by default).
    pub redirect_path: String,
    /// Callback wait timeout (600s by default).
    pub timeout: Duration,
    /// Hosts the token endpoint may live on; empty means the
    /// authorize URL's host (and its subdomains), mirroring Python
    /// `validate_config`'s default allowlist.
    pub allowed_hosts: Vec<String>,
    /// Loopback host written into the redirect URI (`127.0.0.1` by
    /// default, or `localhost` for IdPs that refuse IP redirect
    /// URIs). The listener always binds `127.0.0.1`.
    pub redirect_host: String,
    /// Pinned redirect port. `None`/`Some(0)` = OS-assigned
    /// `127.0.0.1:0` read-back (the only bind this module performs);
    /// `Some(non-zero)` is refused by
    /// [`validate_config`](PkceConfig::validate_config).
    pub redirect_port: Option<u16>,
    /// Fixed HTTPS redirect URI for manual-paste flows (no
    /// loopback listener is bound in this mode). `None` (the
    /// default) is the loopback flow. Carries no secret.
    pub manual_redirect_uri: Option<String>,
    /// Extra authorize-endpoint query parameters (e.g.
    /// Anthropic's `code=true`). Never carries secrets.
    pub authorize_extra_params: Vec<(String, String)>,
    /// Secondary token endpoints tried after `token_url` by
    /// callers that walk fallbacks (Python `_OAUTH_TOKEN_URLS`).
    pub fallback_token_urls: Vec<String>,
}

impl fmt::Debug for PkceConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PkceConfig")
            .field("client_id", &self.client_id)
            .field(
                "client_secret",
                &self.client_secret.as_ref().map(|_| "[redacted]"),
            )
            .field("auth_url", &self.auth_url)
            .field("token_url", &self.token_url)
            .field("scopes", &self.scopes)
            .field("redirect_path", &self.redirect_path)
            .field("timeout", &self.timeout)
            .field("allowed_hosts", &self.allowed_hosts)
            .field("redirect_host", &self.redirect_host)
            .field("redirect_port", &self.redirect_port)
            .field("manual_redirect_uri", &self.manual_redirect_uri)
            .field("authorize_extra_params", &self.authorize_extra_params)
            .field("fallback_token_urls", &self.fallback_token_urls)
            .finish()
    }
}

impl Default for PkceConfig {
    fn default() -> Self {
        PkceConfig {
            client_id: String::new(),
            client_secret: None,
            auth_url: String::new(),
            token_url: String::new(),
            scopes: Vec::new(),
            redirect_path: DEFAULT_REDIRECT_PATH.to_owned(),
            timeout: DEFAULT_TIMEOUT,
            allowed_hosts: Vec::new(),
            redirect_host: "127.0.0.1".to_owned(),
            redirect_port: None,
            manual_redirect_uri: None,
            authorize_extra_params: Vec::new(),
            fallback_token_urls: Vec::new(),
        }
    }
}

impl PkceConfig {
    /// Config for `client_id`/`auth_url`/`token_url` with every
    /// other field at its default (public client, `/callback`
    /// redirect path, 600s timeout, OS-assigned port).
    pub fn new(
        client_id: impl Into<String>,
        auth_url: impl Into<String>,
        token_url: impl Into<String>,
    ) -> Self {
        PkceConfig {
            client_id: client_id.into(),
            auth_url: auth_url.into(),
            token_url: token_url.into(),
            ..PkceConfig::default()
        }
    }

    /// Refuse a misdeclared config before any bind or network
    /// request (mirrors Python `validate_config`): client id
    /// present; auth/token URLs HTTPS (plain HTTP only for a
    /// loopback-literal host, i.e. a local development IdP); token
    /// host on the authorize-host allowlist (explicit
    /// `allowed_hosts`, else the authorize host and its
    /// subdomains); loopback redirect host; absolute redirect
    /// path; positive timeout; no pinned redirect port. Error
    /// text carries host names only — never secrets.
    pub fn validate_config(&self) -> Result<(), PkceError> {
        if self.client_id.trim().is_empty() {
            return Err(PkceError::Configuration("client_id is missing".to_owned()));
        }
        let authorize_host = endpoint_host(&self.auth_url, "auth_url")?;
        let token_host = endpoint_host(&self.token_url, "token_url")?;
        let mut allowlist: Vec<String> = self
            .allowed_hosts
            .iter()
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| !h.is_empty())
            .collect();
        if allowlist.is_empty() {
            allowlist.push(authorize_host.clone());
        }
        if !host_allowed(&token_host, &allowlist) {
            return Err(PkceError::Configuration(format!(
                "token_url host '{token_host}' is not on the allowlist for the authorize host '{authorize_host}'"
            )));
        }
        if let Some(manual) = &self.manual_redirect_uri {
            // Manual-paste mode: the redirect is the provider's
            // registered HTTPS web callback (Anthropic console);
            // loopback host/path/port rules do not apply and no
            // listener is ever bound for it. Plain HTTP is refused
            // even for loopback literals — the pasted code travels
            // through the user's browser on the provider's page.
            if !manual.trim().to_ascii_lowercase().starts_with("https://") {
                return Err(PkceError::Configuration(
                    "manual_redirect_uri must use HTTPS".to_owned(),
                ));
            }
            endpoint_host(manual, "manual_redirect_uri")?;
        } else {
            if matches!(self.redirect_port, Some(port) if port != 0) {
                return Err(PkceError::Configuration(
                    "pinned redirect_port is not supported; only OS-assigned loopback ports \
                     (127.0.0.1:0 read-back) are bound"
                        .to_owned(),
                ));
            }
            if self.redirect_host != "127.0.0.1" && self.redirect_host != "localhost" {
                return Err(PkceError::Configuration(
                    "redirect_host must be a loopback host (127.0.0.1 or localhost)".to_owned(),
                ));
            }
            if self.redirect_path.is_empty()
                || !self.redirect_path.starts_with('/')
                || self.redirect_path.contains(['?', '#'])
                || self.redirect_path.chars().any(char::is_whitespace)
            {
                return Err(PkceError::Configuration(
                    "redirect_path must be an absolute path starting with '/'".to_owned(),
                ));
            }
        }
        if self.timeout.is_zero() {
            return Err(PkceError::Configuration(
                "timeout must be greater than zero".to_owned(),
            ));
        }
        Ok(())
    }

    /// Token endpoints in try order: primary first, then the
    /// configured fallbacks.
    pub fn token_urls(&self) -> Vec<String> {
        let mut urls = vec![self.token_url.clone()];
        urls.extend(self.fallback_token_urls.iter().cloned());
        urls
    }
}

/// Host of an endpoint URL, enforcing HTTPS-or-loopback-literal
/// (Python `_endpoint_host`). Returns the lowercased host.
fn endpoint_host(url: &str, name: &str) -> Result<String, PkceError> {
    let Some((scheme, rest)) = url.split_once("://") else {
        return Err(PkceError::Configuration(format!("{name} has no host")));
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = authority_host(authority);
    if host.is_empty() {
        return Err(PkceError::Configuration(format!("{name} has no host")));
    }
    let scheme = scheme.trim().to_ascii_lowercase();
    // Python `_LOOPBACK_LITERALS`: plain HTTP only for these hosts.
    let loopback_literal = host == "127.0.0.1" || host == "::1";
    if scheme != "https" && !(scheme == "http" && loopback_literal) {
        return Err(PkceError::Configuration(format!("{name} must use HTTPS")));
    }
    Ok(host)
}

/// Lowercased host part of a URL authority (userinfo and port
/// stripped, IPv6 brackets removed).
fn authority_host(authority: &str) -> String {
    let hostport = authority.rsplit('@').next().unwrap_or("");
    let host = if let Some(rest) = hostport.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        hostport.split(':').next().unwrap_or("")
    };
    host.trim().to_ascii_lowercase()
}

fn host_allowed(host: &str, allowlist: &[String]) -> bool {
    allowlist
        .iter()
        .any(|apex| host == apex || host.ends_with(&format!(".{apex}")))
}

/// An in-flight PKCE authorization: what to open in the browser and
/// what to keep for the exchange. `Debug` redacts the verifier,
/// the CSRF state, and the authorize URL (which embeds the state).
#[derive(Clone)]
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

impl fmt::Debug for PkceAuthorization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PkceAuthorization")
            .field("authorization_url", &"[redacted]")
            .field("redirect_uri", &self.redirect_uri)
            .field("state", &"[redacted]")
            .field("verifier", &"[redacted]")
            .finish()
    }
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

impl fmt::Debug for AccessTokenSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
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
    // Validation first: no client construction (and no network, in
    // the exchange path) happens for a refused config.
    config.validate_config()?;
    let auth_url = AuthUrl::new(config.auth_url.clone())
        .map_err(|e| PkceError::Configuration(format!("bad auth_url: {e}")))?;
    let token_url = TokenUrl::new(config.token_url.clone())
        .map_err(|e| PkceError::Configuration(format!("bad token_url: {e}")))?;
    let redirect = RedirectUrl::new(redirect_uri.to_owned())
        .map_err(|e| PkceError::Configuration(format!("bad redirect_uri: {e}")))?;
    // Manual-paste mode uses the provider's registered HTTPS
    // callback verbatim; the loopback assertion guards only the
    // listener-backed flow.
    if config.manual_redirect_uri.is_none() {
        assert_loopback_redirect(redirect_uri)?;
    }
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
    let authority = redirect_uri
        .split("://")
        .nth(1)
        .unwrap_or("")
        .split('/')
        .next()
        .unwrap_or("");
    match authority_host(authority).as_str() {
        "127.0.0.1" | "localhost" | "::1" => Ok(()),
        _ => Err(PkceError::Configuration(
            "redirect_uri must target the loopback interface".to_owned(),
        )),
    }
}

/// Start a PKCE flow: fresh CSRF state + SHA-256 challenge, and the
/// authorize URL embedding both. Refuses an invalid `config`
/// (see [`PkceConfig::validate_config`]) before anything else.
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
    for (name, value) in &config.authorize_extra_params {
        request = request.add_extra_param(name.as_str(), value.as_str());
    }
    let (url, state) = request.url();
    Ok(PkceAuthorization {
        authorization_url: url.to_string(),
        redirect_uri: redirect_uri.to_owned(),
        state: state.secret().clone(),
        verifier: SecretString::new(pkce_verifier.secret().clone().into_boxed_str()),
    })
}

/// Start a manual-paste PKCE flow: like [`begin_pkce`] but the
/// redirect URI is the config's fixed `manual_redirect_uri`
/// (Anthropic's console callback), used verbatim. Refuses a
/// config without one instead of silently falling back to a
/// loopback redirect the provider never registered. No listener
/// is bound in this mode — completion arrives via
/// [`parse_pasted_code`] on the pasted `code#state` (or callback
/// URL), validated in constant time.
pub fn begin_pkce_manual(config: &PkceConfig) -> Result<PkceAuthorization, PkceError> {
    let Some(redirect_uri) = config.manual_redirect_uri.clone() else {
        return Err(PkceError::Configuration(
            "manual_redirect_uri is not configured".to_owned(),
        ));
    };
    begin_pkce(config, &redirect_uri)
}

/// Bind the loopback listener on `127.0.0.1:0` and return it with the
/// redirect URI built from the assigned address and
/// [`DEFAULT_REDIRECT_PATH`]. The only bind this module ever
/// performs. Prefer [`PkceSession::start`] for full flows (it
/// validates config first and owns the listener).
pub async fn bind_loopback() -> Result<(TcpListener, String), PkceError> {
    let listener = TcpListener::bind(("127.0.0.1", 0u16))
        .await
        .map_err(PkceError::Io)?;
    let addr: SocketAddr = listener.local_addr().map_err(PkceError::Io)?;
    Ok((
        listener,
        format!("http://127.0.0.1:{}{}", addr.port(), DEFAULT_REDIRECT_PATH),
    ))
}

/// What a serve loop should abort with, when its owner reports
/// (via the poll closure) that the session was closed or the
/// exchange was already claimed elsewhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ServePoll {
    Cancelled,
    AlreadyExchanged,
}

impl ServePoll {
    fn error(self) -> PkceError {
        match self {
            ServePoll::Cancelled => PkceError::Cancelled,
            ServePoll::AlreadyExchanged => PkceError::AlreadyExchanged,
        }
    }
}

/// Serve `listener` until a valid callback on `expected_path`
/// arrives, `deadline` passes, or `poll` reports an abort. Wrong
/// paths and stray probes (favicon, empty connections) get a 404
/// (or are dropped) and serving CONTINUES; a callback on the right
/// path is terminal — its code is returned after constant-time
/// state validation, and any state/provider error is terminal too.
/// The listener is consumed and dropped (closed) on EVERY exit.
async fn serve_until_callback<F: Fn() -> Option<ServePoll>>(
    listener: TcpListener,
    expected_state: &str,
    expected_path: &str,
    deadline: Instant,
    poll: &F,
) -> Result<String, PkceError> {
    loop {
        if let Some(abort) = poll() {
            return Err(abort.error());
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(PkceError::Timeout);
        }
        // Accept in short slices so a session owner can cancel or
        // lose the exchange race promptly (Python polls likewise).
        let accept_wait = (deadline - now).min(Duration::from_millis(50));
        let (mut stream, _peer) = match tokio::time::timeout(accept_wait, listener.accept()).await {
            Ok(Ok(pair)) => pair,
            Ok(Err(e)) => return Err(PkceError::Io(e)),
            Err(_) => continue,
        };
        if let Some(abort) = poll() {
            return Err(abort.error());
        }
        let read_wait = deadline.saturating_duration_since(Instant::now());
        if read_wait.is_zero() {
            return Err(PkceError::Timeout);
        }
        let mut buffer = vec![0u8; 8192];
        let n = match tokio::time::timeout(read_wait, stream.read(&mut buffer)).await {
            Ok(Ok(n)) => n,
            // A probe that stalls or resets: keep serving until
            // the deadline instead of aborting the flow.
            Ok(Err(_)) => continue,
            Err(_) => continue,
        };
        if n == 0 {
            continue;
        }
        let request = String::from_utf8_lossy(&buffer[..n]).into_owned();
        let Some(target) = request
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
        else {
            let _ = respond(&mut stream, 400, "Sign-in failed.").await;
            continue;
        };
        let path = target.split('?').next().unwrap_or("");
        if path != expected_path {
            let _ = respond(&mut stream, 404, "Not found.").await;
            continue;
        }
        let query = target.split_once('?').map(|(_, q)| q).unwrap_or("");
        let params = parse_query(query);
        match validate_callback_params(&params, expected_state) {
            Ok(code) => {
                let _ = respond(
                    &mut stream,
                    200,
                    "Sign-in complete. You can close this tab.",
                )
                .await;
                return Ok(code);
            }
            Err(error) => {
                let _ = respond(&mut stream, 400, "Sign-in failed.").await;
                return Err(error);
            }
        }
    }
}

/// Wait for the provider redirect on `listener` at
/// [`DEFAULT_REDIRECT_PATH`], validate `state`, and return the
/// authorization code. Serves until a valid callback or the
/// deadline: wrong-path requests and stray probes (favicon) are
/// answered 404 and serving continues; a right-path callback with
/// a wrong state or a provider error is terminal. The listener is
/// consumed and closed on every exit. Prefer [`PkceSession`],
/// which also owns cancellation and the paste fallback.
pub async fn wait_for_code(
    listener: TcpListener,
    expected_state: &str,
    timeout: Duration,
) -> Result<String, PkceError> {
    serve_until_callback(
        listener,
        expected_state,
        DEFAULT_REDIRECT_PATH,
        Instant::now() + timeout,
        &|| None,
    )
    .await
}

async fn respond(stream: &mut TcpStream, status: u16, body: &str) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        404 => "Not Found",
        _ => "Bad Request",
    };
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\ncontent-type: text/plain; charset=utf-8\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(response.as_bytes()).await?;
    stream.flush().await
}

#[derive(Default)]
struct CallbackParams {
    code: Option<String>,
    state: Option<String>,
    error: Option<String>,
    // `error_description` is parsed by the key match below but
    // intentionally not retained: provider-supplied free text
    // never enters errors or logs.
}

fn parse_query(query: &str) -> CallbackParams {
    let query = query.split('#').next().unwrap_or("");
    let mut params = CallbackParams::default();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        let decoded = percent_decode(value);
        match percent_decode(key).as_str() {
            "code" => params.code = Some(decoded),
            "state" => params.state = Some(decoded),
            "error" => params.error = Some(decoded),
            // error_description deliberately not retained (see
            // CallbackParams).
            _ => {}
        }
    }
    params
}

/// Validate callback params against the expected state, in
/// Python `_validate_callback_params` order: constant-time state
/// first, then `access_denied` cancellation, then provider error,
/// then the code. Returns the authorization code.
fn validate_callback_params(
    params: &CallbackParams,
    expected_state: &str,
) -> Result<String, PkceError> {
    match &params.state {
        Some(returned) if !expected_state.is_empty() && states_match(returned, expected_state) => {}
        _ => return Err(PkceError::StateMismatch),
    }
    if let Some(error) = &params.error {
        if error == "access_denied" {
            return Err(PkceError::AccessDenied);
        }
        return Err(PkceError::ProviderError(error.clone()));
    }
    match &params.code {
        Some(code) if !code.is_empty() => Ok(code.clone()),
        _ => Err(PkceError::MalformedCallback(
            "missing code parameter".to_owned(),
        )),
    }
}

/// Constant-time state comparison (mirrors Python
/// `hmac.compare_digest`). `subtle` 2.6.1 is already present in
/// `Cargo.lock` transitively, but this crate carries no direct
/// `subtle` dependency edge and its manifest is outside this
/// cluster's owned files, so the compare is hand-rolled here
/// rather than adding an edge: the length difference is folded
/// into the accumulator and the scan always runs to the longer
/// input with no early exit.
fn states_match(returned: &str, expected: &str) -> bool {
    let a = returned.as_bytes();
    let b = expected.as_bytes();
    let mut diff: u32 = (a.len() ^ b.len()) as u32;
    let n = a.len().max(b.len());
    for i in 0..n {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= u32::from(x ^ y);
    }
    diff == 0
}

/// Parse a pasted authorization code or callback URL into the
/// bare authorization code (mirrors Python
/// `parse_oauth_callback_url` + `submit_code`): a full callback
/// URL is parsed and its `state` validated in constant time
/// before the code is handed back; a bare code (no URL scheme, no
/// query) is accepted as-is, since there is no state to check.
/// URL-shaped text carrying neither `code` nor `error` is refused
/// rather than sent to the token endpoint as a bare code.
pub fn parse_pasted_code(raw: &str, expected_state: &str) -> Result<String, PkceError> {
    let cleaned = raw
        .trim()
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '<' | '>'));
    if cleaned.is_empty() {
        return Err(PkceError::MalformedCallback(
            "authorization code or callback URL is required".to_owned(),
        ));
    }
    let lowered = cleaned.to_ascii_lowercase();
    let url_shaped =
        cleaned.contains("://") || lowered.starts_with("http:") || lowered.starts_with("https:");
    let query = cleaned.split_once('?').map(|(_, q)| q);
    if url_shaped || query.is_some() {
        let params = parse_query(query.unwrap_or(""));
        if params.code.is_none() && params.error.is_none() {
            return Err(PkceError::MalformedCallback(
                "callback URL must include ?code=...&state=... (or an ?error=... from the provider)"
                    .to_owned(),
            ));
        }
        return validate_callback_params(&params, expected_state);
    }
    // Anthropic manual paste: the console callback page shows
    // `<code>#<state>` (Python `run_hermes_oauth_login_pure`
    // splits on '#'); the state half is validated in constant
    // time exactly like a callback URL. A '#' with an empty or
    // mismatching state half is a refusal, never a bare code.
    if let Some((code, state)) = cleaned.split_once('#') {
        if code.is_empty() || !states_match(state, expected_state) {
            return Err(PkceError::StateMismatch);
        }
        return Ok(code.to_owned());
    }
    Ok(cleaned.to_owned())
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

impl From<&crate::profile::PkceProfileConfig> for PkceConfig {
    /// Profile-carried PKCE config as an engine config. Profile
    /// configs are public-client only (no client secret); the
    /// pinned-port refusal does not apply (no port is carried).
    fn from(profile: &crate::profile::PkceProfileConfig) -> Self {
        PkceConfig {
            client_id: profile.client_id.clone(),
            client_secret: None,
            auth_url: profile.auth_url.clone(),
            token_url: profile.token_url.clone(),
            scopes: profile.scopes.clone(),
            redirect_path: profile.redirect_path.clone(),
            timeout: Duration::from_secs(profile.timeout_seconds),
            allowed_hosts: profile.allowed_hosts.clone(),
            redirect_host: profile.redirect_host.clone(),
            redirect_port: None,
            manual_redirect_uri: profile.manual_redirect_uri.clone(),
            authorize_extra_params: profile
                .authorize_extra_params
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            fallback_token_urls: profile.fallback_token_urls.clone(),
        }
    }
}

impl From<crate::profile::PkceProfileConfig> for PkceConfig {
    fn from(profile: crate::profile::PkceProfileConfig) -> Self {
        PkceConfig::from(&profile)
    }
}

/// The single PKCE engine session (Python `PKCELoopbackSession`):
/// owns the loopback listener, the verifier/state, and the
/// authorize URL; exchanges the authorization code exactly once
/// via either the loopback callback or a pasted code/URL. It
/// never persists credentials — callers save the returned tokens
/// (Python `providers/base.py`: `on_complete` is the only save).
///
/// The listener is closed on EVERY exit: valid callback, state or
/// provider error, deadline, cancellation via
/// [`close`](PkceSession::close), and both exchange paths.
pub struct PkceSession {
    config: PkceConfig,
    authorization: PkceAuthorization,
    listener: Mutex<Option<TcpListener>>,
    redirect_path: String,
    local_addr: SocketAddr,
    exchanged: AtomicBool,
    closed: AtomicBool,
}

impl fmt::Debug for PkceSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let has_listener = self
            .listener
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false);
        f.debug_struct("PkceSession")
            .field("config", &self.config)
            .field("authorization", &self.authorization)
            .field("redirect_path", &self.redirect_path)
            .field("local_addr", &self.local_addr)
            .field("listener_open", &has_listener)
            .field("exchanged", &self.exchanged.load(Ordering::SeqCst))
            .field("closed", &self.closed.load(Ordering::SeqCst))
            .finish()
    }
}

impl PkceSession {
    /// Validate `config`, bind `127.0.0.1:0`, build the redirect
    /// URI from the read-back port, and generate the authorize
    /// URL. Validation runs BEFORE the bind, so a refused config
    /// never opens a listener.
    pub async fn start(config: PkceConfig) -> Result<Self, PkceError> {
        config.validate_config()?;
        let listener = TcpListener::bind(("127.0.0.1", 0u16))
            .await
            .map_err(PkceError::Io)?;
        let addr: SocketAddr = listener.local_addr().map_err(PkceError::Io)?;
        let redirect_uri = format!(
            "http://{}:{}{}",
            config.redirect_host,
            addr.port(),
            config.redirect_path
        );
        let authorization = begin_pkce(&config, &redirect_uri)?;
        Ok(PkceSession {
            redirect_path: config.redirect_path.clone(),
            config,
            authorization,
            listener: Mutex::new(Some(listener)),
            local_addr: addr,
            exchanged: AtomicBool::new(false),
            closed: AtomicBool::new(false),
        })
    }

    /// The in-flight authorization (URL to open, state, verifier).
    pub fn authorization(&self) -> &PkceAuthorization {
        &self.authorization
    }

    /// The engine config this session was started with.
    pub fn config(&self) -> &PkceConfig {
        &self.config
    }

    /// Loopback redirect URI the provider returns to.
    pub fn redirect_uri(&self) -> &str {
        &self.authorization.redirect_uri
    }

    /// Read-back loopback address (OS-assigned port).
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    fn claim_exchange(&self) -> Result<(), PkceError> {
        if self.exchanged.swap(true, Ordering::SeqCst) {
            Err(PkceError::AlreadyExchanged)
        } else {
            Ok(())
        }
    }

    /// Close the loopback listener. Idempotent; a wait in
    /// progress observes the close and exits
    /// [`PkceError::Cancelled`] (or
    /// [`PkceError::AlreadyExchanged`] if the exchange slot was
    /// already claimed by a paste).
    pub fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        let mut guard = match self.listener.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(listener) = guard.take() {
            drop(listener);
        }
    }

    /// Serve the loopback listener until a valid callback arrives
    /// at the configured redirect path, the configured timeout
    /// elapses, or the session is closed/exchanged elsewhere.
    /// Wrong-path probes (favicon) are 404s and serving continues;
    /// a right-path wrong-state/provider-error callback is
    /// terminal. On success the exchange slot is claimed for this
    /// session, so a racing
    /// [`submit_code`](PkceSession::submit_code) observes
    /// [`PkceError::AlreadyExchanged`]; pass the returned code to
    /// [`complete_exchange`](PkceSession::complete_exchange)
    /// exactly once. The listener is closed on every exit.
    pub async fn wait_for_callback(&self) -> Result<String, PkceError> {
        if self.exchanged.load(Ordering::SeqCst) {
            self.close();
            return Err(PkceError::AlreadyExchanged);
        }
        if self.closed.load(Ordering::SeqCst) {
            return Err(PkceError::Cancelled);
        }
        let listener = {
            let mut guard = match self.listener.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.take()
        };
        let Some(listener) = listener else {
            return Err(if self.exchanged.load(Ordering::SeqCst) {
                PkceError::AlreadyExchanged
            } else {
                PkceError::Cancelled
            });
        };
        let result = serve_until_callback(
            listener,
            &self.authorization.state,
            &self.redirect_path,
            Instant::now() + self.config.timeout,
            &|| {
                if self.exchanged.load(Ordering::SeqCst) {
                    Some(ServePoll::AlreadyExchanged)
                } else if self.closed.load(Ordering::SeqCst) {
                    Some(ServePoll::Cancelled)
                } else {
                    None
                }
            },
        )
        .await;
        // The listener moved into the serve loop and was dropped
        // there; mark closed so no later wait can resurrect it.
        self.closed.store(true, Ordering::SeqCst);
        let code = result?;
        self.claim_exchange()?;
        Ok(code)
    }

    /// Exchange a code previously returned by
    /// [`wait_for_callback`](PkceSession::wait_for_callback) on
    /// this session (the exchange slot is already claimed there)
    /// using the caller's HTTP client; closes the session.
    pub async fn complete_exchange<C>(
        &self,
        http_client: &C,
        code: &str,
    ) -> Result<AccessTokenSet, PkceError>
    where
        C: for<'c> oauth2::AsyncHttpClient<'c>,
    {
        let result = exchange_code(http_client, &self.config, &self.authorization, code).await;
        self.close();
        result
    }

    /// Serve until a valid callback arrives, then exchange its
    /// code exactly once using the caller's HTTP client.
    pub async fn wait_and_exchange<C>(&self, http_client: &C) -> Result<AccessTokenSet, PkceError>
    where
        C: for<'c> oauth2::AsyncHttpClient<'c>,
    {
        let code = self.wait_for_callback().await?;
        self.complete_exchange(http_client, &code).await
    }

    /// Exchange a pasted bare authorization code or a full
    /// callback URL (`?code=...&state=...`, state validated in
    /// constant time) using the caller's HTTP client. Claims the
    /// single exchange slot: if the loopback callback (or an
    /// earlier paste) already claimed it, returns
    /// [`PkceError::AlreadyExchanged`] and exchanges nothing. The
    /// listener is closed on every exit, success or refusal
    /// (mirrors Python `submit_code`'s `finally: close()`).
    pub async fn submit_code<C>(
        &self,
        http_client: &C,
        raw_code_or_url: &str,
    ) -> Result<AccessTokenSet, PkceError>
    where
        C: for<'c> oauth2::AsyncHttpClient<'c>,
    {
        let result = match parse_pasted_code(raw_code_or_url, &self.authorization.state) {
            Ok(code) => match self.claim_exchange() {
                Ok(()) => {
                    exchange_code(http_client, &self.config, &self.authorization, &code).await
                }
                Err(error) => Err(error),
            },
            Err(error) => Err(error),
        };
        self.close();
        result
    }
}

impl Drop for PkceSession {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = self.listener.lock()
            && let Some(listener) = guard.take()
        {
            drop(listener);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;
    use std::sync::{Arc, Mutex};

    fn config() -> PkceConfig {
        let mut cfg = PkceConfig::new(
            "test-client",
            "http://127.0.0.1:9/authorize",
            "http://127.0.0.1:9/token",
        );
        cfg.scopes = vec!["openid".to_owned()];
        cfg
    }

    fn https_config() -> PkceConfig {
        PkceConfig::new(
            "test-client",
            "https://auth.example.com/authorize",
            "https://auth.example.com/token",
        )
    }

    async fn start_session(timeout: Duration) -> Arc<PkceSession> {
        let mut cfg = config();
        cfg.timeout = timeout;
        Arc::new(PkceSession::start(cfg).await.unwrap())
    }

    async fn drive_raw(redirect_uri: &str, target: &str) -> String {
        let port: u16 = redirect_uri
            .split(':')
            .nth(2)
            .and_then(|s| s.split('/').next())
            .and_then(|s| s.parse().ok())
            .unwrap();
        let mut stream = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        let request = format!("GET {target} HTTP/1.1\r\nhost: 127.0.0.1\r\n\r\n");
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut response = String::new();
        let _ = tokio::time::timeout(Duration::from_secs(2), stream.read_to_string(&mut response))
            .await;
        response
    }

    async fn drive_callback(redirect_uri: &str, state: &str, code_query: &str) -> String {
        drive_raw(
            redirect_uri,
            &format!("/callback?code={code_query}&state={state}"),
        )
        .await
    }

    async fn assert_connect_refused(addr: SocketAddr) {
        assert!(
            TcpStream::connect(addr).await.is_err(),
            "listener at {addr} should be closed"
        );
    }

    type Counter = Arc<Mutex<usize>>;

    /// Submit through a counting fake token client; returns the
    /// submit result plus (exchange attempts, last request body).
    async fn submit_counting(
        session: &PkceSession,
        raw: &str,
    ) -> (
        Result<AccessTokenSet, PkceError>,
        Counter,
        Arc<Mutex<String>>,
    ) {
        let counter: Counter = Arc::default();
        let seen: Arc<Mutex<String>> = Arc::default();
        let c = counter.clone();
        let s = seen.clone();
        let http_client = move |request: oauth2::HttpRequest| {
            let c = c.clone();
            let s = s.clone();
            async move {
                *c.lock().unwrap() += 1;
                *s.lock().unwrap() = String::from_utf8_lossy(request.body()).into_owned();
                Ok::<oauth2::HttpResponse, Infallible>(
                    oauth2::http::Response::builder()
                        .status(200)
                        .header("content-type", "application/json")
                        .body(
                            br#"{"access_token":"tok-secret-value","token_type":"Bearer","expires_in":3600,"refresh_token":"ref-secret-value"}"#
                                .to_vec(),
                        )
                        .unwrap(),
                )
            }
        };
        let result = session.submit_code(&http_client, raw).await;
        (result, counter, seen)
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
    async fn wait_for_code_favicon_probe_then_real_callback_succeeds() {
        let (listener, redirect_uri) = bind_loopback().await.unwrap();
        let state = "csrf-state-token";
        let driver_uri = redirect_uri.clone();
        let driver = async move {
            let probe = drive_raw(&driver_uri, "/favicon.ico").await;
            let real = drive_callback(&driver_uri, state, "authcode123").await;
            (probe, real)
        };
        let code_fut = wait_for_code(listener, state, Duration::from_secs(5));
        let (code, (probe_response, real_response)) = tokio::join!(code_fut, driver);
        assert!(probe_response.contains("404"), "{probe_response}");
        assert_eq!(code.unwrap(), "authcode123");
        assert!(real_response.contains("200"), "{real_response}");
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

    #[tokio::test]
    async fn session_favicon_first_then_real_callback_succeeds() {
        let session = start_session(Duration::from_secs(5)).await;
        let state = session.authorization().state.clone();
        let redirect_uri = session.redirect_uri().to_owned();
        let serving = session.clone();
        let handle = tokio::spawn(async move { serving.wait_for_callback().await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let probe = drive_raw(&redirect_uri, "/favicon.ico").await;
        assert!(probe.contains("404"), "{probe}");
        let response = drive_callback(&redirect_uri, &state, "session-code").await;
        assert!(response.contains("200"), "{response}");
        assert_eq!(handle.await.unwrap().unwrap(), "session-code");
        assert_connect_refused(session.local_addr()).await;
    }

    #[tokio::test]
    async fn session_wrong_path_continues_serving() {
        let session = start_session(Duration::from_secs(5)).await;
        let state = session.authorization().state.clone();
        let redirect_uri = session.redirect_uri().to_owned();
        let serving = session.clone();
        let handle = tokio::spawn(async move { serving.wait_for_callback().await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        // Even a callback-shaped query on the wrong path is a 404
        // probe, not the real callback (Python handler checks the
        // path first).
        let probe = drive_raw(
            &redirect_uri,
            &format!("/not-the-callback?code=probe-code&state={state}"),
        )
        .await;
        assert!(probe.contains("404"), "{probe}");
        let response = drive_callback(&redirect_uri, &state, "real-code").await;
        assert!(response.contains("200"), "{response}");
        assert_eq!(handle.await.unwrap().unwrap(), "real-code");
    }

    #[tokio::test]
    async fn session_wrong_state_refused_and_listener_closed() {
        let session = start_session(Duration::from_secs(5)).await;
        let redirect_uri = session.redirect_uri().to_owned();
        let serving = session.clone();
        let handle = tokio::spawn(async move { serving.wait_for_callback().await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let response = drive_callback(&redirect_uri, "wrong-state", "some-code").await;
        assert!(response.contains("400"), "{response}");
        let result = handle.await.unwrap();
        assert!(matches!(result.unwrap_err(), PkceError::StateMismatch));
        assert_connect_refused(session.local_addr()).await;
    }

    #[tokio::test]
    async fn paste_bare_code_wins_over_waiting_callback() {
        let session = start_session(Duration::from_secs(5)).await;
        let serving = session.clone();
        let handle = tokio::spawn(async move { serving.wait_for_callback().await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let (result, counter, seen) = submit_counting(&session, "bare-code-123").await;
        let tokens = result.unwrap();
        assert_eq!(tokens.access_token.expose_secret(), "tok-secret-value");
        assert_eq!(*counter.lock().unwrap(), 1);
        assert!(
            seen.lock().unwrap().contains("code=bare-code-123"),
            "{}",
            seen.lock().unwrap()
        );
        // The waiting callback loses with already-exchanged.
        let waited = handle.await.unwrap();
        assert!(matches!(waited.unwrap_err(), PkceError::AlreadyExchanged));
        assert_connect_refused(session.local_addr()).await;
    }

    #[tokio::test]
    async fn paste_callback_url_wins_and_state_is_validated() {
        let session = start_session(Duration::from_secs(5)).await;
        let url = format!(
            "{}?code=url-code&state={}",
            session.redirect_uri(),
            session.authorization().state
        );
        let (result, counter, seen) = submit_counting(&session, &url).await;
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(*counter.lock().unwrap(), 1);
        assert!(
            seen.lock().unwrap().contains("code=url-code"),
            "{}",
            seen.lock().unwrap()
        );
        assert_connect_refused(session.local_addr()).await;
    }

    #[tokio::test]
    async fn paste_callback_url_wrong_state_refused_without_exchange() {
        let session = start_session(Duration::from_secs(5)).await;
        let url = format!(
            "{}?code=secret-code-value&state=wrong-state",
            session.redirect_uri()
        );
        let (result, counter, _seen) = submit_counting(&session, &url).await;
        let err = result.unwrap_err();
        assert!(matches!(err, PkceError::StateMismatch), "{err:?}");
        assert_eq!(*counter.lock().unwrap(), 0, "no token exchange attempted");
        assert!(
            !format!("{err:?}").contains("secret-code-value")
                && !err.to_string().contains("secret-code-value"),
            "{err:?}"
        );
        // Submit closes the listener even on refusal (Python finally).
        assert_connect_refused(session.local_addr()).await;
    }

    #[tokio::test]
    async fn double_exchange_refused_for_second_submit_and_wait() {
        let session = start_session(Duration::from_secs(5)).await;
        let (first, counter1, _seen1) = submit_counting(&session, "first-code").await;
        assert!(first.is_ok());
        assert_eq!(*counter1.lock().unwrap(), 1);
        let (second, counter2, _seen2) = submit_counting(&session, "second-code").await;
        assert!(matches!(second.unwrap_err(), PkceError::AlreadyExchanged));
        assert_eq!(*counter2.lock().unwrap(), 0, "loser never exchanges");
        let waited = session.wait_for_callback().await;
        assert!(matches!(waited.unwrap_err(), PkceError::AlreadyExchanged));
        assert_connect_refused(session.local_addr()).await;
    }

    #[tokio::test]
    async fn callback_exchange_then_paste_is_already_exchanged() {
        let session = start_session(Duration::from_secs(5)).await;
        let counter: Counter = Arc::default();
        let seen: Arc<Mutex<String>> = Arc::default();
        let c = counter.clone();
        let s = seen.clone();
        let http_client = move |request: oauth2::HttpRequest| {
            let c = c.clone();
            let s = s.clone();
            async move {
                *c.lock().unwrap() += 1;
                *s.lock().unwrap() = String::from_utf8_lossy(request.body()).into_owned();
                Ok::<oauth2::HttpResponse, Infallible>(
                    oauth2::http::Response::builder()
                        .status(200)
                        .header("content-type", "application/json")
                        .body(
                            br#"{"access_token":"tok-secret-value","token_type":"Bearer","expires_in":3600}"#
                                .to_vec(),
                        )
                        .unwrap(),
                )
            }
        };
        let serving = session.clone();
        let state = session.authorization().state.clone();
        let redirect_uri = session.redirect_uri().to_owned();
        let handle = tokio::spawn(async move { serving.wait_and_exchange(&http_client).await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let response = drive_callback(&redirect_uri, &state, "callback-code").await;
        assert!(response.contains("200"), "{response}");
        let tokens = handle.await.unwrap().unwrap();
        assert_eq!(tokens.access_token.expose_secret(), "tok-secret-value");
        assert_eq!(*counter.lock().unwrap(), 1);
        assert!(
            seen.lock().unwrap().contains("code=callback-code"),
            "{}",
            seen.lock().unwrap()
        );
        let (second, counter2, _seen2) = submit_counting(&session, "late-code").await;
        assert!(matches!(second.unwrap_err(), PkceError::AlreadyExchanged));
        assert_eq!(*counter2.lock().unwrap(), 0);
    }

    #[tokio::test]
    async fn cancel_closes_listener_and_wait_reports_cancelled() {
        let session = start_session(Duration::from_secs(5)).await;
        let serving = session.clone();
        let handle = tokio::spawn(async move { serving.wait_for_callback().await });
        tokio::time::sleep(Duration::from_millis(100)).await;
        session.close();
        let result = handle.await.unwrap();
        assert!(matches!(result.unwrap_err(), PkceError::Cancelled));
        assert_connect_refused(session.local_addr()).await;
        // Close is idempotent; a later wait reports cancelled.
        session.close();
    }

    #[tokio::test]
    async fn deadline_closes_listener_and_wait_times_out() {
        let session = start_session(Duration::from_millis(150)).await;
        let result = session.wait_for_callback().await;
        assert!(matches!(result.unwrap_err(), PkceError::Timeout));
        assert_connect_refused(session.local_addr()).await;
    }

    #[test]
    fn validate_config_refusals_and_allowlist_rules() {
        // Baseline HTTPS config validates.
        assert!(https_config().validate_config().is_ok());
        // Loopback-literal HTTP endpoints validate (local IdP).
        assert!(config().validate_config().is_ok());

        // http non-loopback token URL refused.
        let mut cfg = https_config();
        cfg.token_url = "http://auth.example.com/token".to_owned();
        let err = cfg.validate_config().unwrap_err();
        assert!(matches!(err, PkceError::Configuration(_)), "{err:?}");
        // http non-loopback auth URL refused.
        let mut cfg = https_config();
        cfg.auth_url = "http://auth.example.com/authorize".to_owned();
        assert!(matches!(
            cfg.validate_config().unwrap_err(),
            PkceError::Configuration(_)
        ));

        // Token host off the authorize-host allowlist refused.
        let mut cfg = https_config();
        cfg.token_url = "https://tokens.other-example.net/token".to_owned();
        let err = cfg.validate_config().unwrap_err();
        assert!(matches!(err, PkceError::Configuration(_)), "{err:?}");
        assert!(err.to_string().contains("tokens.other-example.net"));

        // Subdomain of the authorize host allowed by default.
        let mut cfg = https_config();
        cfg.token_url = "https://api.auth.example.com/token".to_owned();
        assert!(cfg.validate_config().is_ok());

        // Explicit allowlist permits a foreign token host...
        let mut cfg = https_config();
        cfg.token_url = "https://tokens.other-example.net/token".to_owned();
        cfg.allowed_hosts = vec!["other-example.net".to_owned()];
        assert!(cfg.validate_config().is_ok());
        // ...and replaces the default (authorize host then refused).
        let mut cfg = https_config();
        cfg.allowed_hosts = vec!["other-example.net".to_owned()];
        assert!(matches!(
            cfg.validate_config().unwrap_err(),
            PkceError::Configuration(_)
        ));

        // Pinned port refused by exact name; Some(0) is OS-assigned.
        let mut cfg = https_config();
        cfg.redirect_port = Some(8080);
        let err = cfg.validate_config().unwrap_err();
        assert!(err.to_string().contains("pinned redirect_port"), "{err}");
        let mut cfg = https_config();
        cfg.redirect_port = Some(0);
        assert!(cfg.validate_config().is_ok());

        // Missing client id, non-loopback redirect host, relative
        // redirect path, zero timeout: all refused.
        let mut cfg = https_config();
        cfg.client_id = "  ".to_owned();
        assert!(matches!(
            cfg.validate_config().unwrap_err(),
            PkceError::Configuration(_)
        ));
        let mut cfg = https_config();
        cfg.redirect_host = "203.0.113.9".to_owned();
        assert!(matches!(
            cfg.validate_config().unwrap_err(),
            PkceError::Configuration(_)
        ));
        let mut cfg = https_config();
        cfg.redirect_path = "callback".to_owned();
        assert!(matches!(
            cfg.validate_config().unwrap_err(),
            PkceError::Configuration(_)
        ));
        let mut cfg = https_config();
        cfg.timeout = Duration::ZERO;
        assert!(matches!(
            cfg.validate_config().unwrap_err(),
            PkceError::Configuration(_)
        ));
    }

    #[tokio::test]
    async fn validate_refusals_happen_before_bind() {
        // A pinned port would bind fine on :0 if validation ran
        // after the bind; a Configuration refusal proves the
        // check fired first and no listener was opened.
        let mut cfg = https_config();
        cfg.redirect_port = Some(8080);
        let err = PkceSession::start(cfg).await.unwrap_err();
        assert!(matches!(err, PkceError::Configuration(_)), "{err:?}");
        assert!(err.to_string().contains("pinned redirect_port"));

        let mut cfg = https_config();
        cfg.token_url = "http://auth.example.com/token".to_owned();
        let err = PkceSession::start(cfg).await.unwrap_err();
        assert!(matches!(err, PkceError::Configuration(_)), "{err:?}");
    }

    #[test]
    fn parse_pasted_code_bare_url_and_malformed() {
        assert_eq!(
            parse_pasted_code("bare-code", "state-1").unwrap(),
            "bare-code"
        );
        assert_eq!(
            parse_pasted_code(
                "http://127.0.0.1:9/callback?code=url-code&state=state-1",
                "state-1"
            )
            .unwrap(),
            "url-code"
        );
        assert!(matches!(
            parse_pasted_code(
                "http://127.0.0.1:9/callback?code=url-code&state=other",
                "state-1"
            )
            .unwrap_err(),
            PkceError::StateMismatch
        ));
        // URL-shaped text without code/error is refused, never
        // sent to the token endpoint as a bare code.
        assert!(matches!(
            parse_pasted_code("http://127.0.0.1:9/callback", "state-1").unwrap_err(),
            PkceError::MalformedCallback(_)
        ));
        assert!(matches!(
            parse_pasted_code("   ", "state-1").unwrap_err(),
            PkceError::MalformedCallback(_)
        ));
        assert!(matches!(
            parse_pasted_code(
                "http://127.0.0.1:9/callback?error=access_denied&state=state-1",
                "state-1"
            )
            .unwrap_err(),
            PkceError::AccessDenied
        ));
    }

    #[tokio::test]
    async fn secrets_absent_from_errors_and_debug() {
        let secret = "super-secret-value";
        // Config Debug redacts the client secret.
        let mut cfg = config();
        cfg.client_secret = Some(SecretString::new(secret.into()));
        let cfg_debug = format!("{:?}", cfg);
        assert!(!cfg_debug.contains(secret), "{cfg_debug}");
        // Validation errors carry no secret.
        cfg.token_url = "https://tokens.other-example.net/token".to_owned();
        let err = cfg.validate_config().unwrap_err();
        assert!(!format!("{err:?}").contains(secret), "{err:?}");
        assert!(!err.to_string().contains(secret), "{err}");

        // Authorization Debug redacts verifier and state.
        let mut good = config();
        good.client_secret = Some(SecretString::new(secret.into()));
        let (_listener, redirect_uri) = bind_loopback().await.unwrap();
        let auth = begin_pkce(&good, &redirect_uri).unwrap();
        let auth_debug = format!("{:?}", auth);
        assert!(
            !auth_debug.contains(auth.verifier.expose_secret()),
            "{auth_debug}"
        );
        assert!(!auth_debug.contains(&auth.state), "{auth_debug}");
        assert!(!auth_debug.contains(secret), "{auth_debug}");

        // Wrong-state wait errors carry neither code nor verifier
        // nor the real state.
        let session = start_session(Duration::from_secs(5)).await;
        let real_state = session.authorization().state.clone();
        let verifier = session.authorization().verifier.expose_secret().to_owned();
        let redirect_uri = session.redirect_uri().to_owned();
        let serving = session.clone();
        let handle = tokio::spawn(async move { serving.wait_for_callback().await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let _ = drive_callback(&redirect_uri, "wrong-state", "secret-code-value").await;
        let err = handle.await.unwrap().unwrap_err();
        for rendered in [format!("{err:?}"), err.to_string()] {
            assert!(!rendered.contains("secret-code-value"), "{rendered}");
            assert!(!rendered.contains(&verifier), "{rendered}");
            assert!(!rendered.contains(&real_state), "{rendered}");
        }

        // Token Debug redacts access/refresh token values.
        let session = start_session(Duration::from_secs(5)).await;
        let (result, _counter, _seen) = submit_counting(&session, "bare-code").await;
        let tokens = result.unwrap();
        let token_debug = format!("{:?}", tokens);
        assert!(!token_debug.contains("tok-secret-value"), "{token_debug}");
        assert!(!token_debug.contains("ref-secret-value"), "{token_debug}");
    }

    fn manual_config() -> PkceConfig {
        let mut cfg = PkceConfig::new(
            "9d1c250a-e61b-44d9-88ed-5944d1962f5e",
            "https://claude.ai/oauth/authorize",
            "https://platform.claude.com/v1/oauth/token",
        );
        cfg.scopes = vec![
            "org:create_api_key".to_owned(),
            "user:profile".to_owned(),
            "user:inference".to_owned(),
        ];
        cfg.allowed_hosts = vec!["claude.com".to_owned()];
        cfg.manual_redirect_uri =
            Some("https://console.anthropic.com/oauth/code/callback".to_owned());
        cfg.authorize_extra_params = vec![("code".to_owned(), "true".to_owned())];
        cfg.fallback_token_urls = vec!["https://console.anthropic.com/v1/oauth/token".to_owned()];
        cfg
    }

    #[test]
    fn manual_begin_embeds_console_redirect_code_true_and_s256() {
        let cfg = manual_config();
        assert!(cfg.validate_config().is_ok());
        let auth = begin_pkce_manual(&cfg).unwrap();
        assert_eq!(
            auth.redirect_uri,
            "https://console.anthropic.com/oauth/code/callback"
        );
        let url = &auth.authorization_url;
        assert!(
            url.starts_with("https://claude.ai/oauth/authorize?"),
            "{url}"
        );
        assert!(url.contains("code=true"), "{url}");
        assert!(url.contains("code_challenge_method=S256"), "{url}");
        assert!(url.contains("code_challenge="), "{url}");
        assert!(url.contains(&format!("state={}", auth.state)), "{url}");
        assert!(
            url.contains(
                "redirect_uri=https%3A%2F%2Fconsole.anthropic.com%2Foauth%2Fcode%2Fcallback"
            ),
            "{url}"
        );
        assert!(url.contains("user%3Ainference"), "{url}");
        assert!(
            !auth.verifier.expose_secret().is_empty(),
            "verifier retained for the exchange"
        );
        assert_eq!(cfg.token_urls().len(), 2);
    }

    #[test]
    fn manual_redirect_refusals_are_named() {
        // No manual redirect configured: begin_pkce_manual refuses
        // instead of inventing a loopback redirect.
        let err = begin_pkce_manual(&https_config()).unwrap_err();
        assert!(matches!(err, PkceError::Configuration(_)), "{err:?}");
        assert!(err.to_string().contains("manual_redirect_uri"), "{err}");
        // Plain-HTTP manual redirect refused even on loopback.
        let mut cfg = manual_config();
        cfg.manual_redirect_uri = Some("http://127.0.0.1:9/callback".to_owned());
        let err = cfg.validate_config().unwrap_err();
        assert!(matches!(err, PkceError::Configuration(_)), "{err:?}");
        assert!(err.to_string().contains("HTTPS"), "{err}");
    }

    #[test]
    fn parse_pasted_code_hash_state_form() {
        // Anthropic paste shape: `<code>#<state>`.
        assert_eq!(
            parse_pasted_code("the-code#state-1", "state-1").unwrap(),
            "the-code"
        );
        assert!(matches!(
            parse_pasted_code("the-code#wrong-state", "state-1").unwrap_err(),
            PkceError::StateMismatch
        ));
        assert!(matches!(
            parse_pasted_code("the-code#", "state-1").unwrap_err(),
            PkceError::StateMismatch
        ));
        assert!(matches!(
            parse_pasted_code("#state-1", "state-1").unwrap_err(),
            PkceError::StateMismatch
        ));
        // Bare codes (no '#') keep the existing accepted shape.
        assert_eq!(
            parse_pasted_code("bare-code", "state-1").unwrap(),
            "bare-code"
        );
    }

    #[test]
    fn bundled_anthropic_profile_maps_to_manual_engine_config() {
        let profile = crate::bundled_profiles()
            .into_iter()
            .find(|p| p.name == "anthropic")
            .expect("bundled anthropic");
        let profile_cfg = profile.pkce_config().expect("anthropic pkce config");
        let cfg = PkceConfig::from(profile_cfg);
        assert_eq!(cfg.client_id, "9d1c250a-e61b-44d9-88ed-5944d1962f5e");
        assert_eq!(cfg.auth_url, "https://claude.ai/oauth/authorize");
        assert_eq!(
            cfg.token_urls(),
            [
                "https://platform.claude.com/v1/oauth/token",
                "https://console.anthropic.com/v1/oauth/token"
            ]
        );
        let auth = begin_pkce_manual(&cfg).unwrap();
        assert!(
            auth.authorization_url.contains("code=true"),
            "{}",
            auth.authorization_url
        );
        assert_eq!(
            parse_pasted_code(&format!("some-code#{}", auth.state), &auth.state).unwrap(),
            "some-code"
        );
    }
}
