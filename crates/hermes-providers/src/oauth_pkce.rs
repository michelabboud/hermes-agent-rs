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
//! [`PkceError::AlreadyExchanged`]. Every exchange path
//! (callback, paste, [`PkceSession::complete_exchange`])
//! transitions the session state machine exactly once; token
//! exchange targets only the validated token origin and its
//! errors are sanitized (see [`exchange_code`]). The
//! listener is owned by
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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use oauth2::basic::BasicClient;
use oauth2::url::Url;
use oauth2::{
    AuthUrl, AuthorizationCode, ClientId, ClientSecret, CsrfToken, EndpointNotSet, EndpointSet,
    ErrorResponse, PkceCodeChallenge, PkceCodeVerifier, RedirectUrl, RequestTokenError, Scope,
    TokenResponse, TokenUrl,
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
        // Endpoint URLs render host-only: path, query, fragment,
        // port, and userinfo (which may embed a credential) never
        // reach logs through `Debug`.
        f.debug_struct("PkceConfig")
            .field("client_id", &self.client_id)
            .field(
                "client_secret",
                &self.client_secret.as_ref().map(|_| "[redacted]"),
            )
            .field("auth_url", &endpoint_host_for_debug(&self.auth_url))
            .field("token_url", &endpoint_host_for_debug(&self.token_url))
            .field("scopes", &self.scopes)
            .field("redirect_path", &self.redirect_path)
            .field("timeout", &self.timeout)
            .field("allowed_hosts", &self.allowed_hosts)
            .field("redirect_host", &self.redirect_host)
            .field("redirect_port", &self.redirect_port)
            .field(
                "manual_redirect_uri",
                &self
                    .manual_redirect_uri
                    .as_ref()
                    .map(|url| endpoint_host_for_debug(url)),
            )
            .field("authorize_extra_params", &self.authorize_extra_params)
            .field(
                "fallback_token_urls",
                &self
                    .fallback_token_urls
                    .iter()
                    .map(|url| endpoint_host_for_debug(url))
                    .collect::<Vec<_>>(),
            )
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
    /// request (mirrors Python `validate_config`, parsed with the
    /// same `url` parser `oauth2` applies to these strings):
    /// client id present; auth/token/fallback/manual URLs HTTPS
    /// (plain HTTP only for a loopback-literal host, i.e. a local
    /// development IdP), with a host and no userinfo or fragment;
    /// token origin (scheme, host, effective port) on the
    /// authorize-host allowlist — explicit `allowed_hosts`
    /// entries (bare host, `host:port`, or full origin), else the
    /// authorize origin itself (host or subdomain, same scheme,
    /// same effective port); loopback redirect host; absolute
    /// redirect path; positive timeout; no pinned redirect port.
    /// Error text carries host names only — never secrets, paths,
    /// queries, or userinfo.
    pub fn validate_config(&self) -> Result<(), PkceError> {
        if self.client_id.trim().is_empty() {
            return Err(PkceError::Configuration("client_id is missing".to_owned()));
        }
        let authorize = parse_endpoint(&self.auth_url, "auth_url")?;
        let token = parse_endpoint(&self.token_url, "token_url")?;
        for fallback in &self.fallback_token_urls {
            // Fallbacks are explicit integrator-chosen endpoints:
            // they get the same origin-form rules (scheme, host,
            // no userinfo/fragment) as the primary endpoints, but
            // are not allowlist-checked — the bundled Anthropic
            // console fallback legitimately lives off the
            // `claude.com` authorize-host allowlist.
            parse_endpoint(fallback, "fallback_token_url")?;
        }
        let entries = self.allowlist_entries(&authorize);
        if !token_origin_allowed(&token, &entries) {
            return Err(PkceError::Configuration(format!(
                "token_url host '{}' is not on the allowlist for the authorize host '{}'",
                token.host, authorize.host
            )));
        }
        if let Some(manual) = &self.manual_redirect_uri {
            // Manual-paste mode: the redirect is the provider's
            // registered HTTPS web callback (Anthropic console);
            // loopback host/path/port rules do not apply and no
            // listener is ever bound for it. Plain HTTP is refused
            // even for loopback literals — the pasted code travels
            // through the user's browser on the provider's page.
            let manual_parsed = parse_endpoint(manual, "manual_redirect_uri")?;
            if manual_parsed.scheme != "https" {
                return Err(PkceError::Configuration(
                    "manual_redirect_uri must use HTTPS".to_owned(),
                ));
            }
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

    /// Allowlist entries for the token origin check: the parsed
    /// `allowed_hosts` when any non-empty entry is configured,
    /// else the authorize origin (host, effective port, scheme).
    fn allowlist_entries(&self, authorize: &ParsedEndpoint) -> Vec<AllowEntry> {
        let mut entries: Vec<AllowEntry> = self
            .allowed_hosts
            .iter()
            .filter_map(|raw| parse_allow_entry(raw))
            .collect();
        let any_configured = self.allowed_hosts.iter().any(|h| !h.trim().is_empty());
        if !any_configured {
            entries.push(AllowEntry {
                host: authorize.host.clone(),
                port: Some(authorize.effective_port),
                scheme: Some(authorize.scheme.clone()),
            });
        }
        entries
    }
}

/// Parsed endpoint origin: scheme, lowercased host, and the
/// effective port (explicit or scheme default).
struct ParsedEndpoint {
    scheme: String,
    host: String,
    effective_port: u16,
}

fn default_port(scheme: &str) -> u16 {
    if scheme == "https" { 443 } else { 80 }
}

/// Parse and origin-check an endpoint URL (Python
/// `_endpoint_host`, hardened): delegates to the `url` parser
/// `oauth2` itself uses, so validation cannot disagree with the
/// client later built from the same strings. Refuses userinfo
/// (including the lookalike-host form `https://good@evil/` and
/// empty userinfo), fragments, a missing host, and any scheme
/// other than HTTPS — or plain HTTP for a loopback-literal host
/// (a local development IdP). Error text names the field only;
/// the raw URL (which may embed a credential) is never echoed.
fn normalize_url_host(host: &str) -> String {
    let trimmed = host.trim();
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    unbracketed.to_ascii_lowercase()
}

fn parse_endpoint(raw: &str, name: &str) -> Result<ParsedEndpoint, PkceError> {
    let url = Url::parse(raw)
        .map_err(|_| PkceError::Configuration(format!("{name} is not a valid URL")))?;
    if has_userinfo(raw, &url) {
        return Err(PkceError::Configuration(format!(
            "{name} must not contain userinfo"
        )));
    }
    if url.fragment().is_some() {
        return Err(PkceError::Configuration(format!(
            "{name} must not contain a fragment"
        )));
    }
    let Some(raw_host) = url.host_str().filter(|h| !h.is_empty()) else {
        return Err(PkceError::Configuration(format!("{name} has no host")));
    };
    let host = normalize_url_host(raw_host);
    let scheme = url.scheme().to_ascii_lowercase();
    // Python `_LOOPBACK_LITERALS`: plain HTTP only for these
    // hosts. `localhost` is deliberately not a literal — the
    // redirect URI may name it, endpoint URLs may not use it.
    let loopback_literal = host == "127.0.0.1" || host == "::1";
    if scheme != "https" && !(scheme == "http" && loopback_literal) {
        return Err(PkceError::Configuration(format!("{name} must use HTTPS")));
    }
    let effective_port = url
        .port_or_known_default()
        .unwrap_or_else(|| default_port(&scheme));
    Ok(ParsedEndpoint {
        scheme,
        host,
        effective_port,
    })
}

fn has_userinfo(raw: &str, url: &Url) -> bool {
    if !url.username().is_empty() || url.password().is_some() {
        return true;
    }
    // Empty userinfo (`https://@host/...`) parses to an empty
    // username; refuse it too by inspecting the raw authority.
    let Some((_, rest)) = raw.split_once("://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    authority.contains('@')
}

/// One parsed `allowed_hosts` entry: host, optional effective
/// port (`None` = the token scheme's default port), and optional
/// scheme (`None` for bare-host entries).
struct AllowEntry {
    host: String,
    port: Option<u16>,
    scheme: Option<String>,
}

fn parse_allow_entry(raw: &str) -> Option<AllowEntry> {
    let entry = raw.trim();
    if entry.is_empty() {
        return None;
    }
    if entry.contains("://") {
        let url = Url::parse(entry).ok()?;
        let host = normalize_url_host(url.host_str()?);
        return Some(AllowEntry {
            host,
            port: url.port_or_known_default(),
            scheme: Some(url.scheme().to_ascii_lowercase()),
        });
    }
    // Bare host or host:port (bracketed IPv6 supported; a bare
    // IPv6 literal keeps its colons as part of the host).
    let (host, port): (&str, Option<u16>) = if let Some(rest) = entry.strip_prefix('[') {
        let (host, tail) = rest.split_once(']')?;
        let port = if tail.is_empty() {
            None
        } else {
            Some(tail.strip_prefix(':')?.parse::<u16>().ok()?)
        };
        (host, port)
    } else if entry.matches(':').count() == 1 {
        let (host, port_str) = entry.split_once(':')?;
        (host, Some(port_str.parse::<u16>().ok()?))
    } else {
        (entry, None)
    };
    let host = host.trim().to_ascii_lowercase();
    if host.is_empty() {
        return None;
    }
    Some(AllowEntry {
        host,
        port,
        scheme: None,
    })
}

fn host_allowed(host: &str, apex: &str) -> bool {
    host == apex || host.ends_with(&format!(".{apex}"))
}

/// True when the token origin (scheme, host, effective port)
/// matches an allowlist entry. Host matching keeps the Python
/// rule (exact or subdomain of the entry host); a `None` entry
/// port pins the token to its scheme's default port.
fn token_origin_allowed(token: &ParsedEndpoint, entries: &[AllowEntry]) -> bool {
    entries.iter().any(|entry| {
        host_allowed(&token.host, &entry.host)
            && entry
                .scheme
                .as_deref()
                .is_none_or(|scheme| scheme == token.scheme)
            && match entry.port {
                Some(port) => token.effective_port == port,
                None => token.effective_port == default_port(&token.scheme),
            }
    })
}

/// Host-only rendering of an endpoint URL for `Debug`: never the
/// path, query, fragment, port, or userinfo (which may carry a
/// credential), and never the raw string when parsing fails.
fn endpoint_host_for_debug(raw: &str) -> String {
    match Url::parse(raw) {
        Ok(url) => url
            .host_str()
            .filter(|h| !h.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| "[no host]".to_owned()),
        Err(_) => "[invalid url]".to_owned(),
    }
}

/// Scrub provider/transport error text before it reaches
/// `PkceError`: known secret values (authorization code, PKCE
/// verifier, client secret) are removed, URLs are replaced
/// wholesale, control characters and repeated whitespace
/// collapse, and the result is capped. Provider
/// `error_description`/`error_uri` text is
/// attacker-influenced; none of it survives verbatim.
fn sanitize_error_text(text: &str, secrets: &[&str]) -> String {
    let mut out = text.to_owned();
    for secret in secrets {
        if !secret.is_empty() {
            out = out.replace(secret, "[redacted]");
        }
    }
    out = strip_urls(&out);
    let collapsed: String = out
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let collapsed = collapsed.split_whitespace().collect::<Vec<_>>().join(" ");
    const MAX_ERROR_CHARS: usize = 200;
    if collapsed.chars().count() > MAX_ERROR_CHARS {
        let truncated: String = collapsed.chars().take(MAX_ERROR_CHARS).collect();
        format!("{truncated}…")
    } else {
        collapsed
    }
}

fn strip_urls(text: &str) -> String {
    // `to_ascii_lowercase` preserves byte length, so indices
    // found in the folded copy address the original string.
    let lowered = text.to_ascii_lowercase();
    let mut out = String::with_capacity(text.len());
    let mut pos = 0;
    loop {
        let next = ["http://", "https://"]
            .iter()
            .filter_map(|scheme| lowered[pos..].find(scheme).map(|offset| pos + offset))
            .min();
        let Some(start) = next else {
            out.push_str(&text[pos..]);
            break;
        };
        out.push_str(&text[pos..start]);
        let mut end = start;
        while end < text.len()
            && !matches!(
                text.as_bytes()[end],
                b' ' | b'\t'
                    | b'\r'
                    | b'\n'
                    | b'"'
                    | b'\''
                    | b'<'
                    | b'>'
                    | b')'
                    | b']'
                    | b','
                    | b';'
            )
        {
            end += 1;
        }
        out.push_str("[url]");
        pos = end;
    }
    out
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
    let auth_url = AuthUrl::new(config.auth_url.clone()).map_err(|e| {
        PkceError::Configuration(format!(
            "bad auth_url: {}",
            sanitize_error_text(&e.to_string(), &[])
        ))
    })?;
    let token_url = TokenUrl::new(config.token_url.clone()).map_err(|e| {
        PkceError::Configuration(format!(
            "bad token_url: {}",
            sanitize_error_text(&e.to_string(), &[])
        ))
    })?;
    let redirect = RedirectUrl::new(redirect_uri.to_owned()).map_err(|e| {
        PkceError::Configuration(format!(
            "bad redirect_uri: {}",
            sanitize_error_text(&e.to_string(), &[])
        ))
    })?;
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
    let url = Url::parse(redirect_uri).map_err(|_| {
        PkceError::Configuration("redirect_uri must target the loopback interface".to_owned())
    })?;
    if has_userinfo(redirect_uri, &url) {
        return Err(PkceError::Configuration(
            "redirect_uri must not contain userinfo".to_owned(),
        ));
    }
    match url.host_str().map(normalize_url_host).as_deref() {
        Some("127.0.0.1" | "localhost" | "::1") => Ok(()),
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

/// How long one socket read slice waits before the serve loop
/// re-checks the abort poll and the deadline. Bounds cancellation
/// latency during a stalled connection to this interval instead
/// of the full remaining callback timeout.
const READ_POLL_INTERVAL: Duration = Duration::from_millis(250);

/// Serve `listener` until a valid callback on `expected_path`
/// arrives, `deadline` passes, or `poll` reports an abort. Wrong
/// paths and stray probes (favicon, empty connections) get a 404
/// (or are dropped) and serving CONTINUES; a callback on the right
/// path is terminal — its code is returned after constant-time
/// state validation and a won exchange claim, and any
/// state/provider error is terminal too. The browser is answered
/// 200 only when the session claim wins the exchange slot; a loser
/// gets 409 and the loop reports
/// [`PkceError::AlreadyExchanged`], so success is never shown
/// before the claim is won. The listener is consumed and dropped
/// (closed) on EVERY exit.
async fn serve_until_callback<F>(
    listener: TcpListener,
    expected_state: &str,
    expected_path: &str,
    deadline: Instant,
    poll: &F,
    session: Option<&PkceSession>,
) -> Result<String, PkceError>
where
    F: Fn() -> Option<ServePoll>,
{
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
        // Read until the header block completes, in short slices:
        // a peer that connects and stalls must not delay an abort
        // (close / lost race) or the deadline by the full timeout.
        let mut request_bytes: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 8192];
        let request: String = loop {
            if let Some(abort) = poll() {
                return Err(abort.error());
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(PkceError::Timeout);
            }
            let read_wait = READ_POLL_INTERVAL.min(deadline - now);
            match tokio::time::timeout(read_wait, stream.read(&mut chunk)).await {
                Ok(Ok(0)) => {
                    break String::from_utf8_lossy(&request_bytes).into_owned();
                }
                Ok(Ok(n)) => {
                    request_bytes.extend_from_slice(&chunk[..n]);
                    if request_bytes.windows(4).any(|w| w == b"\r\n\r\n")
                        || request_bytes.len() >= 8192
                    {
                        break String::from_utf8_lossy(&request_bytes).into_owned();
                    }
                }
                Ok(Err(_)) => {
                    // A probe that resets: process whatever arrived
                    // (empty stays an empty probe below) and keep
                    // serving instead of aborting the flow.
                    break String::from_utf8_lossy(&request_bytes).into_owned();
                }
                Err(_) => {
                    // Slice expired with no data: loop to re-check
                    // the abort poll and the deadline.
                }
            }
        };
        if request.is_empty() {
            // Empty/stalled probe connection: keep serving.
            continue;
        }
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
                let claim = match session {
                    Some(session) => session.try_claim(Some(code.clone())),
                    None => Ok(()),
                };
                match claim {
                    Ok(()) => {
                        let _ = respond(
                            &mut stream,
                            200,
                            "Sign-in complete. You can close this tab.",
                        )
                        .await;
                        return Ok(code);
                    }
                    Err(PkceError::Cancelled) => {
                        let _ = respond(
                            &mut stream,
                            409,
                            "Sign-in cancelled. You can close this tab.",
                        )
                        .await;
                        return Err(PkceError::Cancelled);
                    }
                    Err(other) => {
                        let _ = respond(
                            &mut stream,
                            409,
                            "Sign-in already completed. You can close this tab.",
                        )
                        .await;
                        return Err(other);
                    }
                }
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
        None,
    )
    .await
}

async fn respond(stream: &mut TcpStream, status: u16, body: &'static str) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        404 => "Not Found",
        409 => "Conflict",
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
        return Err(PkceError::ProviderError(sanitize_error_text(error, &[])));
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

/// Map an `oauth2` token-exchange failure to [`PkceError`]
/// without leaking provider- or transport-controlled text: a
/// server error keeps only its (sanitized) display form — the
/// `error` code plus a scrubbed description, with any
/// `error_uri` URL stripped by the sanitizer — parse failures
/// (including a redirect response, which `oauth2` refuses as
/// any non-200) keep no body bytes, and transport failures are
/// prefixed without their raw text surviving verbatim. The
/// whole result runs through [`sanitize_error_text`] with the
/// known secret values.
fn token_exchange_error<RE, TE>(error: RequestTokenError<RE, TE>, secrets: &[&str]) -> PkceError
where
    RE: std::error::Error + 'static,
    TE: ErrorResponse,
{
    let text = match error {
        RequestTokenError::ServerResponse(response) => response.to_string(),
        RequestTokenError::Request(inner) => format!("request failed: {inner}"),
        RequestTokenError::Parse(_, _) => "failed to parse token response".to_owned(),
        RequestTokenError::Other(message) => message,
    };
    PkceError::TokenExchange(sanitize_error_text(&text, secrets))
}

/// Exchange an authorization code for tokens using the caller's
/// HTTP client (any [`AsyncHttpClient`](oauth2::AsyncHttpClient),
/// e.g. a closure over `reqwest::Client`). The client is built
/// from the validated `token_url` origin only, `oauth2` refuses
/// any non-200 response (redirects included) before issuing
/// tokens, and error text is sanitized — provider error codes
/// survive, descriptions are scrubbed of URLs and known secret
/// values and capped, and response bodies never surface. A
/// redirect-refusing client shim cannot wrap the caller's
/// client without breaking `Send` generality at spawn sites
/// (the higher-ranked `AsyncHttpClient<'c>` trait shape admits
/// no stored-reference wrapper there), so integrators should
/// configure their transport with redirects disabled — hops a
/// transport follows internally are invisible above this seam.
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
    // No redirect-refusing shim can wrap `http_client` here:
    // `oauth2`'s `AsyncHttpClient<'c>` is higher-ranked over
    // `'c`, and every stored-reference wrapper shape (struct or
    // closure) fails `Send` generality at `tokio::spawn` sites
    // for `wait_and_exchange` — the documented usage. The
    // protections that do hold: the client is built from the
    // validated `token_url` origin only (`build_client` ran
    // `validate_config`), `oauth2` refuses any non-200 response
    // (redirects included) before issuing tokens, and every
    // error path is sanitized by `token_exchange_error`.
    // Integrators should still configure their transport with
    // redirects disabled, since hops a transport follows
    // internally are invisible above this seam.
    let verifier_value = authorization.verifier.expose_secret().to_owned();
    let secret_value = config
        .client_secret
        .as_ref()
        .map(|secret| secret.expose_secret().to_owned());
    // Owned copies: borrowed `&str`s here would be captured
    // across the exchange `.await` below and break the future's
    // `Send` generality at spawn sites.
    let mut secrets: Vec<String> = vec![code.to_owned(), verifier_value.clone()];
    if let Some(secret) = secret_value {
        secrets.push(secret);
    }
    let verifier = PkceCodeVerifier::new(verifier_value);
    let token = client
        .exchange_code(AuthorizationCode::new(code.to_owned()))
        .set_pkce_verifier(verifier)
        .request_async(http_client)
        .await
        .map_err(|e| {
            let secrets: Vec<&str> = secrets.iter().map(String::as_str).collect();
            token_exchange_error(e, &secrets)
        })?;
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
    state: Mutex<SessionState>,
    closed_flag: AtomicBool,
}

/// Session lifecycle: `Listening` (no claim yet) → `Claimed`
/// (exactly one of callback/paste won the exchange slot) →
/// `Exchanged` (the winning exchange ran); `Closed` is reached
/// from `Listening` by an explicit close or the deadline. A
/// claimed session is never clobbered back to `Closed` by a
/// losing path — its winner still completes the exchange.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionPhase {
    Listening,
    Claimed,
    Exchanged,
    Closed,
}

impl SessionPhase {
    fn as_str(self) -> &'static str {
        match self {
            SessionPhase::Listening => "listening",
            SessionPhase::Claimed => "claimed",
            SessionPhase::Exchanged => "exchanged",
            SessionPhase::Closed => "closed",
        }
    }
}

struct SessionState {
    phase: SessionPhase,
    /// Code carried by the winning callback claim, when the
    /// claim came from the loopback listener; `complete_exchange`
    /// refuses any other code against a claimed session.
    claimed_code: Option<String>,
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
            .field("phase", &self.phase().as_str())
            .field("closed", &self.closed_flag.load(Ordering::SeqCst))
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
            state: Mutex::new(SessionState {
                phase: SessionPhase::Listening,
                claimed_code: None,
            }),
            closed_flag: AtomicBool::new(false),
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

    fn lock_state(&self) -> MutexGuard<'_, SessionState> {
        match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn phase(&self) -> SessionPhase {
        self.lock_state().phase
    }

    fn drop_listener(&self) {
        let mut guard = match self.listener.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(listener) = guard.take() {
            drop(listener);
        }
    }

    /// `Listening` → `Claimed`: win the single exchange slot for
    /// a validated callback code (`Some`) or a paste (`None`,
    /// exchanged immediately by the claimer). Every later claim
    /// observes [`PkceError::AlreadyExchanged`]; a closed session
    /// observes [`PkceError::Cancelled`].
    fn try_claim(&self, code: Option<String>) -> Result<(), PkceError> {
        let mut state = self.lock_state();
        match state.phase {
            SessionPhase::Listening => {
                state.phase = SessionPhase::Claimed;
                state.claimed_code = code;
                Ok(())
            }
            SessionPhase::Claimed | SessionPhase::Exchanged => Err(PkceError::AlreadyExchanged),
            SessionPhase::Closed => Err(PkceError::Cancelled),
        }
    }

    /// The claim transition behind
    /// [`complete_exchange`](PkceSession::complete_exchange):
    /// `Listening` claims and finishes in one step (a direct
    /// caller that never waited), `Claimed` finishes — refusing
    /// a code other than the claimed callback's — and
    /// `Exchanged` refuses a second exchange.
    fn complete_claim(&self, code: &str) -> Result<(), PkceError> {
        let mut state = self.lock_state();
        match state.phase {
            SessionPhase::Listening => {
                state.phase = SessionPhase::Exchanged;
                state.claimed_code = Some(code.to_owned());
                Ok(())
            }
            SessionPhase::Claimed => {
                let Some(claimed) = state.claimed_code.as_deref() else {
                    return Err(PkceError::AlreadyExchanged);
                };
                if claimed != code {
                    return Err(PkceError::MalformedCallback(
                        "authorization code does not match the claimed callback".to_owned(),
                    ));
                }
                state.phase = SessionPhase::Exchanged;
                Ok(())
            }
            SessionPhase::Exchanged => Err(PkceError::AlreadyExchanged),
            SessionPhase::Closed => Err(PkceError::Cancelled),
        }
    }

    /// After a paste-claimed exchange ran: `Claimed` →
    /// `Exchanged`, flag set, listener dropped.
    fn finish_exchange(&self) {
        {
            let mut state = self.lock_state();
            if state.phase == SessionPhase::Claimed {
                state.phase = SessionPhase::Exchanged;
            }
        }
        self.closed_flag.store(true, Ordering::SeqCst);
        self.drop_listener();
    }

    /// Close the loopback listener. Idempotent; a wait in
    /// progress observes the close and exits
    /// [`PkceError::Cancelled`] (or
    /// [`PkceError::AlreadyExchanged`] if the exchange slot was
    /// already claimed by a paste). Closing never clobbers a
    /// `Claimed`/`Exchanged` session — the winning path still
    /// completes its exchange.
    pub fn close(&self) {
        self.closed_flag.store(true, Ordering::SeqCst);
        {
            let mut state = self.lock_state();
            if state.phase == SessionPhase::Listening {
                state.phase = SessionPhase::Closed;
            }
        }
        self.drop_listener();
    }

    /// Serve the loopback listener until a valid callback arrives
    /// at the configured redirect path, the configured timeout
    /// elapses, or the session is closed/exchanged elsewhere.
    /// Wrong-path probes (favicon) are 404s and serving continues;
    /// a right-path wrong-state/provider-error callback is
    /// terminal for the listener but does NOT claim the exchange
    /// slot — a later
    /// [`submit_code`](PkceSession::submit_code) can still win it.
    /// On a valid callback the slot is claimed here, inside the
    /// serve loop, before the browser is answered 200 (a racing
    /// paste wins instead and the browser gets 409); pass the
    /// returned code to
    /// [`complete_exchange`](PkceSession::complete_exchange)
    /// exactly once. The listener is closed on every exit.
    pub async fn wait_for_callback(&self) -> Result<String, PkceError> {
        match self.phase() {
            SessionPhase::Claimed | SessionPhase::Exchanged => {
                self.close();
                return Err(PkceError::AlreadyExchanged);
            }
            SessionPhase::Closed => return Err(PkceError::Cancelled),
            SessionPhase::Listening => {}
        }
        let listener = {
            let mut guard = match self.listener.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.take()
        };
        let Some(listener) = listener else {
            return Err(match self.phase() {
                SessionPhase::Claimed | SessionPhase::Exchanged => PkceError::AlreadyExchanged,
                _ => PkceError::Cancelled,
            });
        };
        let result = serve_until_callback(
            listener,
            &self.authorization.state,
            &self.redirect_path,
            Instant::now() + self.config.timeout,
            &|| match self.phase() {
                SessionPhase::Listening => None,
                SessionPhase::Claimed | SessionPhase::Exchanged => {
                    Some(ServePoll::AlreadyExchanged)
                }
                SessionPhase::Closed => Some(ServePoll::Cancelled),
            },
            Some(self),
        )
        .await;
        // The listener moved into the serve loop and was dropped
        // there. A won claim stays `Claimed` for
        // `complete_exchange`; a timeout closes the session; a
        // state/provider refusal leaves it `Listening` (unclaimed,
        // listener gone) so the paste path can still win.
        match result {
            Ok(code) => Ok(code),
            Err(PkceError::Timeout) => {
                self.close();
                Err(PkceError::Timeout)
            }
            Err(error) => Err(error),
        }
    }

    /// Exchange a code on this session using the caller's HTTP
    /// client; closes the session. The exchange slot is claimed
    /// through the same state machine as the callback and paste
    /// paths, before any network call: a session claimed by
    /// [`wait_for_callback`](PkceSession::wait_for_callback)
    /// finishes here (the code must be the claimed callback's),
    /// a still-listening session claims atomically here, and a
    /// second call observes
    /// [`PkceError::AlreadyExchanged`] without exchanging. A
    /// closed session observes [`PkceError::Cancelled`].
    pub async fn complete_exchange<C>(
        &self,
        http_client: &C,
        code: &str,
    ) -> Result<AccessTokenSet, PkceError>
    where
        C: for<'c> oauth2::AsyncHttpClient<'c>,
    {
        self.complete_claim(code)?;
        let result = exchange_code(http_client, &self.config, &self.authorization, code).await;
        self.closed_flag.store(true, Ordering::SeqCst);
        self.drop_listener();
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
    /// single exchange slot through the session state machine:
    /// if the loopback callback (or an earlier paste) already
    /// claimed it, returns [`PkceError::AlreadyExchanged`] and
    /// exchanges nothing; if the session was closed first,
    /// returns [`PkceError::Cancelled`] and exchanges nothing.
    /// The listener is closed on every exit, success or refusal
    /// (mirrors Python `submit_code`'s `finally: close()`),
    /// without clobbering a session another path claimed — its
    /// winner still completes the exchange.
    pub async fn submit_code<C>(
        &self,
        http_client: &C,
        raw_code_or_url: &str,
    ) -> Result<AccessTokenSet, PkceError>
    where
        C: for<'c> oauth2::AsyncHttpClient<'c>,
    {
        let result = match parse_pasted_code(raw_code_or_url, &self.authorization.state) {
            Ok(code) => match self.try_claim(None) {
                Ok(()) => {
                    let exchanged =
                        exchange_code(http_client, &self.config, &self.authorization, &code).await;
                    self.finish_exchange();
                    exchanged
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
        self.closed_flag.store(true, Ordering::SeqCst);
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

    /// Counting fake token client with a canned status/body, for
    /// exchange-path tests that need non-200 responses.
    struct FakeTokenClient {
        counter: Counter,
        status: u16,
        location: Option<String>,
        body: Vec<u8>,
    }

    impl FakeTokenClient {
        fn success(counter: Counter) -> Self {
            Self::respond(
                counter,
                200,
                None,
                br#"{"access_token":"tok-secret-value","token_type":"Bearer","expires_in":3600}"#
                    .to_vec(),
            )
        }

        fn respond(counter: Counter, status: u16, location: Option<&str>, body: Vec<u8>) -> Self {
            FakeTokenClient {
                counter,
                status,
                location: location.map(ToOwned::to_owned),
                body,
            }
        }
    }

    impl<'c> oauth2::AsyncHttpClient<'c> for FakeTokenClient {
        type Error = Infallible;
        type Future = std::pin::Pin<
            Box<
                dyn std::future::Future<Output = Result<oauth2::HttpResponse, Infallible>>
                    + Send
                    + 'c,
            >,
        >;

        fn call(&'c self, _request: oauth2::HttpRequest) -> Self::Future {
            *self.counter.lock().unwrap() += 1;
            let mut builder = oauth2::http::Response::builder()
                .status(self.status)
                .header("content-type", "application/json");
            if let Some(location) = &self.location {
                builder = builder.header("location", location.as_str());
            }
            let response = builder.body(self.body.clone()).unwrap();
            Box::pin(async move { Ok(response) })
        }
    }

    #[tokio::test]
    async fn complete_exchange_twice_second_refused() {
        // Callback-claimed session: the claimed code completes
        // once; a foreign code is refused without consuming the
        // claim; a second completion is already-exchanged.
        let session = start_session(Duration::from_secs(5)).await;
        let state = session.authorization().state.clone();
        let redirect_uri = session.redirect_uri().to_owned();
        let serving = session.clone();
        let handle = tokio::spawn(async move { serving.wait_for_callback().await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let response = drive_callback(&redirect_uri, &state, "cb-code").await;
        assert!(response.contains("200"), "{response}");
        assert_eq!(handle.await.unwrap().unwrap(), "cb-code");
        let counter = Counter::default();
        let client = FakeTokenClient::success(counter.clone());
        let err = session
            .complete_exchange(&client, "foreign-code")
            .await
            .unwrap_err();
        assert!(matches!(err, PkceError::MalformedCallback(_)), "{err:?}");
        assert_eq!(*counter.lock().unwrap(), 0, "foreign code never exchanges");
        let tokens = session.complete_exchange(&client, "cb-code").await.unwrap();
        assert_eq!(tokens.access_token.expose_secret(), "tok-secret-value");
        assert_eq!(*counter.lock().unwrap(), 1);
        let counter2 = Counter::default();
        let client2 = FakeTokenClient::success(counter2.clone());
        let err = session
            .complete_exchange(&client2, "cb-code")
            .await
            .unwrap_err();
        assert!(matches!(err, PkceError::AlreadyExchanged), "{err:?}");
        assert_eq!(*counter2.lock().unwrap(), 0, "second exchange never runs");

        // Direct session (never waited): first call claims and
        // completes atomically; the second is refused.
        let session = start_session(Duration::from_secs(5)).await;
        let counter3 = Counter::default();
        let client3 = FakeTokenClient::success(counter3.clone());
        assert!(
            session
                .complete_exchange(&client3, "direct-code")
                .await
                .is_ok()
        );
        assert_eq!(*counter3.lock().unwrap(), 1);
        let counter4 = Counter::default();
        let client4 = FakeTokenClient::success(counter4.clone());
        let err = session
            .complete_exchange(&client4, "direct-code")
            .await
            .unwrap_err();
        assert!(matches!(err, PkceError::AlreadyExchanged), "{err:?}");
        assert_eq!(*counter4.lock().unwrap(), 0);
    }

    #[tokio::test]
    async fn paste_and_complete_after_close_refused() {
        let session = start_session(Duration::from_secs(5)).await;
        session.close();
        let counter = Counter::default();
        let client = FakeTokenClient::success(counter.clone());
        let err = session.submit_code(&client, "bare-code").await.unwrap_err();
        assert!(matches!(err, PkceError::Cancelled), "{err:?}");
        assert_eq!(*counter.lock().unwrap(), 0, "closed paste never exchanges");
        let err = session
            .complete_exchange(&client, "bare-code")
            .await
            .unwrap_err();
        assert!(matches!(err, PkceError::Cancelled), "{err:?}");
        assert_eq!(*counter.lock().unwrap(), 0);
        let waited = session.wait_for_callback().await;
        assert!(matches!(waited.unwrap_err(), PkceError::Cancelled));
    }

    #[tokio::test]
    async fn cancel_during_stalled_socket_closes_promptly() {
        let session = start_session(Duration::from_secs(30)).await;
        let serving = session.clone();
        let handle = tokio::spawn(async move { serving.wait_for_callback().await });
        tokio::time::sleep(Duration::from_millis(100)).await;
        // Connect and stall mid-headers: no terminator, no more
        // bytes. The read must poll in slices, not wait out the
        // 30s deadline.
        let mut stream = TcpStream::connect(session.local_addr()).await.unwrap();
        stream
            .write_all(b"GET /callback?code=stalled&state=x HTTP/1.1\r\nhost: 127.0.0.1\r\n")
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(150)).await;
        let started = Instant::now();
        session.close();
        let result = tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("wait must observe close promptly, not at the deadline");
        assert!(matches!(result.unwrap().unwrap_err(), PkceError::Cancelled));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{:?}",
            started.elapsed()
        );
        drop(stream);
    }

    #[tokio::test]
    async fn callback_wrong_state_does_not_claim_submit_still_works() {
        let session = start_session(Duration::from_secs(5)).await;
        let redirect_uri = session.redirect_uri().to_owned();
        let serving = session.clone();
        let handle = tokio::spawn(async move { serving.wait_for_callback().await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let response = drive_callback(&redirect_uri, "wrong-state", "probe-code").await;
        assert!(response.contains("400"), "{response}");
        let waited = handle.await.unwrap();
        assert!(matches!(waited.unwrap_err(), PkceError::StateMismatch));
        // The wrong-state probe claimed nothing: paste still wins.
        let (result, counter, _seen) = submit_counting(&session, "real-bare-code").await;
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(*counter.lock().unwrap(), 1);
    }

    #[tokio::test]
    async fn concurrent_callback_and_paste_exactly_one_wins() {
        let session = start_session(Duration::from_secs(10)).await;
        let state = session.authorization().state.clone();
        let counter: Counter = Arc::default();
        let callback_client = FakeTokenClient::success(counter.clone());
        let paste_client = FakeTokenClient::success(counter.clone());
        let serving = session.clone();
        let wait_handle = tokio::spawn(async move { serving.wait_for_callback().await });
        tokio::time::sleep(Duration::from_millis(100)).await;
        // Establish the browser connection and stall mid-headers
        // so the serve loop has accepted it before the paste
        // races the callback claim.
        let mut stream = TcpStream::connect(session.local_addr()).await.unwrap();
        stream
            .write_all(
                format!("GET /callback?code=cb-code&state={state} HTTP/1.1\r\nhost: 127.0.0.1\r\n")
                    .as_bytes(),
            )
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(150)).await;
        let paste_session = session.clone();
        let paste_handle =
            tokio::spawn(
                async move { paste_session.submit_code(&paste_client, "paste-code").await },
            );
        stream.write_all(b"\r\n").await.unwrap();
        let mut browser = String::new();
        let _ =
            tokio::time::timeout(Duration::from_secs(3), stream.read_to_string(&mut browser)).await;
        let wait_result = wait_handle.await.unwrap();
        let paste_result = paste_handle.await.unwrap();
        let callback_won = wait_result.is_ok();
        assert_ne!(
            callback_won,
            paste_result.is_ok(),
            "exactly one winner: wait={wait_result:?} browser={browser}"
        );
        if callback_won {
            // Success response only from the claim winner.
            assert!(browser.contains("200"), "{browser}");
            assert!(matches!(
                paste_result.unwrap_err(),
                PkceError::AlreadyExchanged
            ));
            let code = wait_result.unwrap();
            let tokens = session
                .complete_exchange(&callback_client, &code)
                .await
                .unwrap();
            assert_eq!(tokens.access_token.expose_secret(), "tok-secret-value");
        } else {
            // Loser callback: 409 already-completed (or, if the
            // serve loop's abort poll won the scheduling race,
            // a dropped connection) — never a 200 approval.
            assert!(!browser.contains("200"), "{browser}");
            assert!(browser.contains("409") || browser.is_empty(), "{browser}");
            assert!(matches!(
                wait_result.unwrap_err(),
                PkceError::AlreadyExchanged
            ));
            assert!(paste_result.is_ok(), "{paste_result:?}");
        }
        assert_eq!(*counter.lock().unwrap(), 1, "exactly one exchange ran");
    }

    #[test]
    fn endpoint_userinfo_and_origin_mismatch_refused() {
        // Userinfo on the auth URL refused, password never echoed.
        let mut cfg = https_config();
        cfg.auth_url = "https://user@auth.example.com/authorize".to_owned();
        let err = cfg.validate_config().unwrap_err();
        assert!(matches!(err, PkceError::Configuration(_)), "{err:?}");
        assert!(err.to_string().contains("userinfo"), "{err}");
        assert!(!err.to_string().contains("user@"), "{err}");
        // Userinfo on the token URL refused.
        let mut cfg = https_config();
        cfg.token_url = "https://user:pass-distinctive@auth.example.com/token".to_owned();
        let err = cfg.validate_config().unwrap_err();
        assert!(err.to_string().contains("userinfo"), "{err}");
        assert!(!err.to_string().contains("pass-distinctive"), "{err}");
        // Lookalike-host trick: good name as userinfo, evil host.
        let mut cfg = https_config();
        cfg.token_url = "https://auth.example.com@evil.example.net/token".to_owned();
        assert!(matches!(
            cfg.validate_config().unwrap_err(),
            PkceError::Configuration(_)
        ));
        // Empty userinfo refused too.
        let mut cfg = https_config();
        cfg.token_url = "https://@auth.example.com/token".to_owned();
        assert!(matches!(
            cfg.validate_config().unwrap_err(),
            PkceError::Configuration(_)
        ));
        // Non-default token port vs the authorize effective port.
        let mut cfg = https_config();
        cfg.token_url = "https://auth.example.com:8443/token".to_owned();
        assert!(matches!(
            cfg.validate_config().unwrap_err(),
            PkceError::Configuration(_)
        ));
        // Explicit allowlist entry with a port pins that port.
        let mut cfg = https_config();
        cfg.token_url = "https://auth.example.com:8443/token".to_owned();
        cfg.allowed_hosts = vec!["auth.example.com:8443".to_owned()];
        assert!(cfg.validate_config().is_ok());
        let mut cfg = https_config();
        cfg.allowed_hosts = vec!["auth.example.com:8443".to_owned()];
        assert!(matches!(
            cfg.validate_config().unwrap_err(),
            PkceError::Configuration(_)
        ));
        // http://localhost endpoints are not loopback literals.
        let mut cfg = https_config();
        cfg.token_url = "http://localhost:9/token".to_owned();
        let err = cfg.validate_config().unwrap_err();
        assert!(err.to_string().contains("HTTPS"), "{err}");
        // Fragment refused.
        let mut cfg = https_config();
        cfg.token_url = "https://auth.example.com/token#frag".to_owned();
        let err = cfg.validate_config().unwrap_err();
        assert!(err.to_string().contains("fragment"), "{err}");
        // Userinfo redirect URI refused at begin.
        let err = begin_pkce(&config(), "http://user@127.0.0.1:9/callback").unwrap_err();
        assert!(matches!(err, PkceError::Configuration(_)), "{err:?}");
        assert!(err.to_string().contains("userinfo"), "{err}");
    }

    #[test]
    fn config_debug_renders_endpoint_hosts_only() {
        let mut cfg = PkceConfig::new(
            "test-client",
            "https://user:pw-distinctive@auth.example.com/authorize-secret-path?tok=query-distinctive",
            "https://auth.example.com/token-secret-path",
        );
        cfg.client_secret = Some(SecretString::new("client-secret-distinctive".into()));
        cfg.manual_redirect_uri = Some("https://console.example.com/manual-secret-path".to_owned());
        cfg.fallback_token_urls =
            vec!["https://fallback.example.com/fallback-secret-path".to_owned()];
        let debug = format!("{cfg:?}");
        for host in [
            "auth.example.com",
            "console.example.com",
            "fallback.example.com",
        ] {
            assert!(debug.contains(host), "{debug}");
        }
        for secret in [
            "pw-distinctive",
            "query-distinctive",
            "authorize-secret-path",
            "token-secret-path",
            "manual-secret-path",
            "fallback-secret-path",
            "client-secret-distinctive",
            "user@",
        ] {
            assert!(!debug.contains(secret), "{debug}");
        }
    }

    #[tokio::test]
    async fn exchange_provider_error_description_is_sanitized() {
        let cfg = config();
        let (_listener, redirect_uri) = bind_loopback().await.unwrap();
        let auth = begin_pkce(&cfg, &redirect_uri).unwrap();
        let padding = "x".repeat(400);
        let body = format!(
            r#"{{"error":"invalid_grant","error_description":"bad code code-value-123 https://provider.example/errors/1 {padding}","error_uri":"https://provider.example/help"}}"#
        );
        let counter = Counter::default();
        let client = FakeTokenClient::respond(counter, 400, None, body.into_bytes());
        let err = exchange_code(&client, &cfg, &auth, "code-value-123")
            .await
            .unwrap_err();
        assert!(matches!(err, PkceError::TokenExchange(_)), "{err:?}");
        let text = err.to_string();
        assert!(text.contains("invalid_grant"), "{text}");
        assert!(!text.contains("https://"), "{text}");
        assert!(!text.contains("provider.example"), "{text}");
        assert!(!text.contains("code-value-123"), "{text}");
        assert!(text.chars().count() < 300, "capped: {text}");
    }

    #[tokio::test]
    async fn exchange_redirect_response_refused_without_leak() {
        let cfg = config();
        let (_listener, redirect_uri) = bind_loopback().await.unwrap();
        let auth = begin_pkce(&cfg, &redirect_uri).unwrap();
        let counter = Counter::default();
        let client = FakeTokenClient::respond(
            counter.clone(),
            302,
            Some("https://evil.example/steal-code"),
            b"redirect-secret-body".to_vec(),
        );
        let err = exchange_code(&client, &cfg, &auth, "some-code")
            .await
            .unwrap_err();
        assert!(matches!(err, PkceError::TokenExchange(_)), "{err:?}");
        assert_eq!(*counter.lock().unwrap(), 1);
        for rendered in [format!("{err:?}"), err.to_string()] {
            assert!(!rendered.contains("evil.example"), "{rendered}");
            assert!(!rendered.contains("steal-code"), "{rendered}");
            assert!(!rendered.contains("redirect-secret-body"), "{rendered}");
        }
    }

    #[test]
    fn ipv6_loopback_endpoints_redirect_and_allowlist_validate() {
        let mut cfg = PkceConfig::new(
            "test-client",
            "http://[::1]:8080/authorize",
            "http://[::1]:8080/token",
        );
        cfg.allowed_hosts = vec!["[::1]:8080".to_owned()];
        cfg.validate_config()
            .expect("bracketed IPv6 loopback allowed");
        assert_loopback_redirect("http://[::1]:9000/callback")
            .expect("IPv6 loopback redirect allowed");
        begin_pkce(&cfg, "http://[::1]:9000/callback").expect("IPv6 begin_pkce succeeds");
    }

    #[tokio::test]
    async fn concurrent_submit_code_and_complete_exchange_runs_at_most_one_exchange() {
        let session = start_session(Duration::from_secs(5)).await;
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let hits = Counter::default();
        let entered_s = entered.clone();
        let release_s = release.clone();
        let hits_s = hits.clone();
        let client_submit = move |_request: oauth2::HttpRequest| {
            let entered_s = entered_s.clone();
            let release_s = release_s.clone();
            let hits_s = hits_s.clone();
            async move {
                *hits_s.lock().unwrap() += 1;
                entered_s.notify_one();
                release_s.notified().await;
                Ok::<oauth2::HttpResponse, std::convert::Infallible>(
                    oauth2::http::Response::builder()
                        .status(200)
                        .header("content-type", "application/json")
                        .body(br#"{"access_token":"tok-1","token_type":"Bearer"}"#.to_vec())
                        .unwrap(),
                )
            }
        };
        let hits_c = hits.clone();
        let client_complete = move |_request: oauth2::HttpRequest| {
            let hits_c = hits_c.clone();
            async move {
                *hits_c.lock().unwrap() += 1;
                Ok::<oauth2::HttpResponse, std::convert::Infallible>(
                    oauth2::http::Response::builder()
                        .status(200)
                        .header("content-type", "application/json")
                        .body(br#"{"access_token":"tok-2","token_type":"Bearer"}"#.to_vec())
                        .unwrap(),
                )
            }
        };
        let sess_for_submit = session.clone();
        let submit_fut = tokio::spawn(async move {
            sess_for_submit
                .submit_code(&client_submit, "paste-code")
                .await
        });
        entered.notified().await;
        let err = session
            .complete_exchange(&client_complete, "other-code")
            .await
            .expect_err("complete_exchange must refuse while submit_code is in flight");
        assert!(matches!(err, PkceError::AlreadyExchanged), "{err:?}");
        release.notify_one();
        let ok = submit_fut.await.expect("join").expect("submit wins");
        assert_eq!(ok.access_token.expose_secret(), "tok-1");
        assert_eq!(*hits.lock().unwrap(), 1, "only one token exchange ran");
    }

    #[tokio::test]
    async fn callback_after_close_returns_cancelled_not_already_exchanged() {
        let (listener, redirect_uri) = bind_loopback().await.unwrap();
        let session = start_session(Duration::from_secs(5)).await;
        session.close();
        let state = session.authorization().state.clone();
        let drive =
            tokio::spawn(async move { drive_callback(&redirect_uri, &state, "cb-code").await });
        let err = serve_until_callback(
            listener,
            &session.authorization().state,
            DEFAULT_REDIRECT_PATH,
            Instant::now() + Duration::from_secs(2),
            &|| None,
            Some(&session),
        )
        .await
        .expect_err("closed session must reject callback as Cancelled");
        assert!(matches!(err, PkceError::Cancelled), "{err:?}");
        let resp = drive.await.expect("drive");
        assert!(resp.contains("cancelled"), "{resp}");
    }
}
