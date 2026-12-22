//! MCP OAuth authorization flows (plan 08 D5a), ported from
//! upstream `tools/mcp/auth/flows.py` (`DashboardOAuthFlow`,
//! `_make_callback_waiter`) and `tools/connectors/mcp.py`
//! (`_start_oauth`, `_observe_oauth`) via
//! `tools/connectors/mcp_oauth.py` (`start`, `cancel_attempt`,
//! the commit guard).
//!
//! [`McpOAuthFlows`] is the shared profile-resolved service
//! behind C5 `authorize` and the dashboard routes (D5b): one
//! instance serves every profile, keyed internally by
//! (profile home, flow id). `start` resolves the registered
//! profile server, checks eligibility (`auth: oauth`, or the
//! upstream URL-based rule: a `url` server with no `auth`, no
//! `headers`, and saved tokens), runs D4a discovery, binds the
//! client (explicit configured client paired with its issuer,
//! else one dynamic registration at the validated endpoint),
//! and mints an S256 PKCE authorization URL with cryptographic
//! state. At most one flow is pending per profile/server for
//! 300 seconds.
//!
//! `complete` is the callback: it checks server, state,
//! expiry, and the redirect `iss` where present BEFORE
//! consuming the flow (a mismatched callback leaves the
//! pending flow alive), then claims it exactly once — a
//! duplicate callback finds no pending state. The code is
//! exchanged at the verified token URL with the RFC 8707
//! `resource` audience (hand-built form, mirroring the D4b
//! refresh wire, since the providers exchange wrapper exposes
//! no audience hook), and the D4b tokens publish atomically
//! only while the flow still owns its claim: a cancellation
//! that lands during the exchange suppresses the store.
//! After storage, the profile's reconnect hook runs (the C5
//! backend's registry discovery) and its tool names ride the
//! flow snapshot for C5/B3.
//!
//! D5c adds CIMD client binding between the explicit configured
//! client and dynamic registration (advertised CIMD using the
//! document's declared redirect URIs; an `invalid_client`
//! rejection at the token endpoint caches the refusal per
//! issuer so the next start falls back to DCR) and the explicit
//! device flow in [`super::device`].

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hermes_media::{HttpBody, HttpRequest, HttpTransport};
use hermes_providers::oauth_pkce::{ExposeSecret, SecretString, begin_pkce};
use serde_json::{Value, json};

use super::discovery::{OAuthCapabilities, OAuthMetadata, discover_oauth_full_with_resolver};
use super::storage::{McpTokenStore, epoch_secs};
use super::{
    ClientBinding, DestPolicy, HostResolver, MAX_METADATA_BYTES, ServerBinding, bind_client,
    issuers_match, oauth_config_node, parse_url, pinned_resolutions_for, pkce_config,
    register_dynamic_client_with_resolver, token_resource_param, trim_trailing_slashes,
    validated_endpoint,
};
use crate::turn_factory::profile_config_values_at;

/// Pending-authorization lifetime (upstream callback wait,
/// `_make_callback_waiter` default).
const PENDING_TTL: Duration = Duration::from_secs(300);

/// Upstream CIMD client metadata document URL, used as the
/// `client_id` when a server advertises CIMD support
/// (`_CIMD_CLIENT_METADATA_URL`).
pub(crate) const DEFAULT_CIMD_URL: &str =
    "https://nousresearch.github.io/hermes-agent/docs/oauth/client-metadata.json";

/// Redirect URIs the upstream CIMD document declares (exact
/// match; upstream pins its callback port to this set so no
/// ephemeral redirect URI is ever presented under CIMD).
pub(crate) const CIMD_REDIRECT_URIS: [&str; 10] = [
    "http://127.0.0.1:27890/callback",
    "http://localhost:27890/callback",
    "http://127.0.0.1:27891/callback",
    "http://localhost:27891/callback",
    "http://127.0.0.1:27892/callback",
    "http://localhost:27892/callback",
    "http://127.0.0.1:27893/callback",
    "http://localhost:27893/callback",
    "http://127.0.0.1:27894/callback",
    "http://localhost:27894/callback",
];

/// Usable CIMD document URL (upstream `_is_valid_cimd_url`):
/// HTTPS with a non-root path and no `.`/`..` segments. The
/// shared parser already refuses userinfo, fragments, and
/// whitespace.
fn cimd_url_valid(raw: &str) -> bool {
    let Some(parsed) = parse_url(raw) else {
        return false;
    };
    parsed.scheme == "https"
        && !parsed.path.trim_matches('/').is_empty()
        && !parsed
            .path
            .split('/')
            .any(|segment| segment == "." || segment == "..")
}

/// Reconnect hook run after a successful token store: given
/// the profile home, the server name, and the bound client
/// identity the flow authorized, rediscover that one server
/// and return its newly discovered tool names (C5's registry
/// proxy). Registered per profile by the C5 backend; a hook
/// error lands on the flow as `discovery_error` while the
/// authorization itself stays approved.
pub(crate) type McpReconnectHook = Arc<
    dyn Fn(
            PathBuf,
            String,
            Arc<ServerBinding>,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, String>> + Send>>
        + Send
        + Sync,
>;

/// One in-flight or settled OAuth authorization.
struct FlowRecord {
    profile: PathBuf,
    server_name: String,
    status: String,
    authorization_url: String,
    error: Option<String>,
    discovery_error: String,
    tools: Vec<String>,
    /// CSRF state while pending; `None` once claimed,
    /// cancelled, or failed — the single-use guard a
    /// duplicate callback runs into.
    pending_state: Option<String>,
    verifier: String,
    redirect_uri: String,
    expires_at: Instant,
    claimed: bool,
    cancelled: bool,
    committed: bool,
    /// Set under the lock immediately before the token
    /// store runs: from there the publish owns the outcome
    /// and a racing cancel no longer suppresses it
    /// (upstream's commit guard, one step later).
    committing: bool,
    binding: Arc<ServerBinding>,
    /// The CIMD document URL when this flow authorized with a
    /// Client ID Metadata Document client; an `invalid_client`
    /// rejection then feeds the per-issuer refusal cache.
    cimd_url: Option<String>,
}

/// Shared MCP OAuth flow service (D5a): every profile's
/// pending authorizations behind one mutex, one reconnect
/// hook per profile. Construction touches no files and no
/// network.
pub struct McpOAuthFlows {
    http: Arc<dyn HttpTransport>,
    resolver: Arc<HostResolver>,
    pending_ttl: Duration,
    flows: Mutex<HashMap<(PathBuf, String), FlowRecord>>,
    hooks: Mutex<HashMap<PathBuf, McpReconnectHook>>,
    /// Issuers (canonical spelling) whose token endpoint has
    /// rejected our CIMD document with `invalid_client`; CIMD
    /// is skipped for them and DCR is used instead. In-memory
    /// for the service lifetime (upstream persists a per-server
    /// marker; see the D5c report).
    cimd_refused: Mutex<HashSet<String>>,
}

impl McpOAuthFlows {
    /// Production service: `http` discovery/token wire with
    /// system DNS pinning, 300-second pending authorizations.
    pub fn new(http: Arc<dyn HttpTransport>, resolver: Arc<HostResolver>) -> Self {
        Self::with_pending_ttl(http, resolver, PENDING_TTL)
    }

    /// [`Self::new`] with an explicit pending lifetime (the
    /// expiry test seam).
    pub fn with_pending_ttl(
        http: Arc<dyn HttpTransport>,
        resolver: Arc<HostResolver>,
        pending_ttl: Duration,
    ) -> Self {
        Self {
            http,
            resolver,
            pending_ttl,
            flows: Mutex::new(HashMap::new()),
            hooks: Mutex::new(HashMap::new()),
            cimd_refused: Mutex::new(HashSet::new()),
        }
    }

    /// The HTTP wire discovery and exchange run over.
    pub fn http_transport(&self) -> Arc<dyn HttpTransport> {
        self.http.clone()
    }

    /// The DNS resolver seam pinning runs through.
    pub fn host_resolver(&self) -> Arc<HostResolver> {
        self.resolver.clone()
    }

    /// Install (or replace) the reconnect hook for one
    /// profile; called by the C5 backend when it binds this
    /// service.
    pub(crate) fn set_reconnect_hook(&self, profile: impl Into<PathBuf>, hook: McpReconnectHook) {
        self.hooks
            .lock()
            .expect("oauth flows lock poisoned")
            .insert(profile.into(), hook);
    }

    /// Whether this issuer previously rejected our CIMD document
    /// (issuer-scoped refusal cache, D5c).
    pub(crate) fn cimd_refused_for(&self, issuer: &str) -> bool {
        let key = trim_trailing_slashes(issuer.trim());
        self.cimd_refused
            .lock()
            .expect("oauth flows lock poisoned")
            .contains(key)
    }

    fn mark_cimd_refused(&self, issuer: &str) {
        self.cimd_refused
            .lock()
            .expect("oauth flows lock poisoned")
            .insert(trim_trailing_slashes(issuer.trim()).to_owned());
    }

    /// Explicit device authorization (D5c): blocking login for
    /// one registered profile server. Discovery must advertise a
    /// device authorization endpoint (otherwise the named
    /// unsupported message returns without polling), the user
    /// code and verification URL go to `on_user_code` (the only
    /// consent-surface material), and the resulting tokens store
    /// through D4b. Cancellation is the core poll's seam in
    /// [`super::device`]; this blocking entry never cancels.
    pub async fn login_device(
        &self,
        profile: &Path,
        server: &str,
        on_user_code: &dyn Fn(&str, &str),
    ) -> Result<Value, String> {
        let (server_cfg, url) = resolve_profile_server(profile, server)?;
        let node = oauth_config_node(&server_cfg);
        let configured_client_id = node
            .get("client_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty());
        let bound_issuer = configured_client_id.and_then(|id| bound_issuer_for(profile, id));
        let sleep = |d: Duration| -> Pin<Box<dyn Future<Output = ()> + Send>> {
            Box::pin(tokio::time::sleep(d))
        };
        let cancelled = || false;
        super::device::login_device_with(super::device::DeviceLogin {
            http: Arc::clone(&self.http),
            resolver: Arc::clone(&self.resolver),
            profile,
            server_name: server,
            cfg: &server_cfg,
            resource_url: &url,
            bound_issuer: bound_issuer.as_deref(),
            on_user_code,
            sleep: &sleep,
            cancelled: &cancelled,
        })
        .await
    }

    /// CIMD client choice for the dynamic-registration slot
    /// (upstream `_maybe_use_cimd`, adapted): the server must
    /// advertise CIMD support, `oauth.cimd` must not be false,
    /// no configured client identity may be present, the
    /// configured auth method must be `none`, this issuer must
    /// not have refused CIMD before, and `redirect_uri` must be
    /// one the metadata document declares. Returns the document
    /// URL to use as `client_id`.
    async fn cimd_client_choice(
        &self,
        metadata: &OAuthMetadata,
        capabilities: &OAuthCapabilities,
        cfg: &Value,
        redirect_uri: &str,
    ) -> Option<String> {
        if !capabilities.client_id_metadata_document_supported {
            return None;
        }
        let node = oauth_config_node(cfg);
        if node.get("cimd") == Some(&Value::Bool(false)) {
            return None;
        }
        let configured_present = |key: &str| {
            node.get(key)
                .and_then(Value::as_str)
                .is_some_and(|value| !value.trim().is_empty())
        };
        if configured_present("client_id") || configured_present("client_secret") {
            return None;
        }
        if let Some(method) = node
            .get("token_endpoint_auth_method")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|method| !method.is_empty())
            && method != "none"
        {
            return None;
        }
        if self.cimd_refused_for(&metadata.issuer) {
            return None;
        }
        let url = node
            .get("client_metadata_url")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|url| !url.is_empty())
            .unwrap_or(DEFAULT_CIMD_URL)
            .to_owned();
        if !cimd_url_valid(&url) {
            return None;
        }
        let declared = if url == DEFAULT_CIMD_URL {
            CIMD_REDIRECT_URIS
                .iter()
                .map(|uri| (*uri).to_owned())
                .collect::<Vec<_>>()
        } else {
            self.fetch_cimd_redirect_uris(&url).await?
        };
        declared
            .iter()
            .any(|uri| uri == redirect_uri)
            .then_some(url)
    }

    /// Fetch a custom CIMD document's declared `redirect_uris`:
    /// one capped, credential-free, DNS-pinned GET. Any failure
    /// yields `None` (the caller falls through to DCR).
    async fn fetch_cimd_redirect_uris(&self, url: &str) -> Option<Vec<String>> {
        let parsed = parse_url(url)?;
        let pins = pinned_resolutions_for(&parsed, DestPolicy::PublicOnly, &*self.resolver)
            .await
            .ok()?;
        let req = HttpRequest {
            method: "GET".to_owned(),
            url: url.to_owned(),
            headers: vec![("accept".to_owned(), "application/json".to_owned())],
            body: HttpBody::Empty,
        };
        let resp = self
            .http
            .execute_pinned_limited(&req, pins, MAX_METADATA_BYTES)
            .await
            .ok()?;
        if !(200..300).contains(&resp.status) || resp.body.len() > MAX_METADATA_BYTES {
            return None;
        }
        let doc: Value = serde_json::from_slice(&resp.body).ok()?;
        let list = doc.get("redirect_uris")?.as_array()?;
        Some(
            list.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|uri| !uri.is_empty())
                .map(ToOwned::to_owned)
                .collect(),
        )
    }

    /// Start an authorization for one registered profile
    /// server and return its snapshot (with `connect_url`
    /// material under `authorization_url`).
    pub async fn start(
        &self,
        profile: &Path,
        server: &str,
        redirect_uri: &str,
    ) -> Result<Value, String> {
        let (server_cfg, url) = resolve_profile_server(profile, server)?;
        let redirect_uri = resolve_redirect_uri(redirect_uri, &server_cfg, server)?;
        let discovered = discover_oauth_full_with_resolver(
            self.http.as_ref(),
            &url,
            None,
            &server_cfg,
            &*self.resolver,
        )
        .await?;
        let metadata = discovered.metadata;
        let capabilities = discovered.capabilities;
        let node = oauth_config_node(&server_cfg);
        let configured_client_id = node
            .get("client_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty());
        let bound_issuer = configured_client_id.and_then(|id| bound_issuer_for(profile, id));
        // D5c precedence: explicit configured client first, then
        // advertised CIMD (redirect declared by its document),
        // then dynamic registration.
        let (client_id, client_secret, cimd_url) = match bind_client(
            &metadata,
            &server_cfg,
            bound_issuer.as_deref(),
            &redirect_uri,
        )? {
            ClientBinding::Explicit {
                client_id,
                client_secret,
                ..
            } => (client_id, client_secret, None),
            ClientBinding::Dynamic { .. } => {
                match self
                    .cimd_client_choice(&metadata, &capabilities, &server_cfg, &redirect_uri)
                    .await
                {
                    Some(cimd_url) => (cimd_url.clone(), None, Some(cimd_url)),
                    None => {
                        let registered = register_dynamic_client_with_resolver(
                            self.http.as_ref(),
                            &metadata,
                            &server_cfg,
                            &redirect_uri,
                            &*self.resolver,
                        )
                        .await?;
                        (registered.client_id, registered.client_secret, None)
                    }
                }
            }
        };
        let mut config = pkce_config(&metadata, &client_id, client_secret.clone())?;
        // Loopback HTTP redirects run the listener-backed
        // begin_pkce shape; any other validated redirect
        // (HTTPS web callback) rides the manual verbatim
        // mode, which is exactly its contract.
        if parse_url(&redirect_uri).is_some_and(|parsed| parsed.scheme != "http") {
            config.manual_redirect_uri = Some(redirect_uri.clone());
        }
        let authorization = begin_pkce(&config, &redirect_uri).map_err(|e| e.to_string())?;
        let binding = Arc::new(ServerBinding::new(
            server.to_owned(),
            metadata,
            client_id,
            client_secret,
        ));
        let flow_id = flow_id_for(&authorization.state, profile, server);
        let record = FlowRecord {
            profile: profile.to_path_buf(),
            server_name: server.to_owned(),
            status: "authorization_required".to_owned(),
            authorization_url: authorization.authorization_url.clone(),
            error: None,
            discovery_error: String::new(),
            tools: Vec::new(),
            pending_state: Some(authorization.state.clone()),
            verifier: authorization.verifier.expose_secret().to_owned(),
            redirect_uri,
            expires_at: Instant::now() + self.pending_ttl,
            claimed: false,
            cancelled: false,
            committed: false,
            committing: false,
            binding,
            cimd_url,
        };
        let key = (profile.to_path_buf(), flow_id.clone());
        let mut flows = self.flows.lock().expect("oauth flows lock poisoned");
        prune_expired_pending(&mut flows);
        if flows.values().any(|existing| {
            existing.profile == profile
                && existing.server_name == server
                && existing.pending_state.is_some()
                && !existing.cancelled
        }) {
            return Err(format!(
                "an OAuth authorization for '{}' is already in progress",
                crate::turn_factory::mcp_notice_text(server)
            ));
        }
        flows.insert(key, record);
        match flows.get(&(profile.to_path_buf(), flow_id.clone())) {
            Some(record) => Ok(snapshot(&flow_id, record)),
            None => Err("OAuth flow start failed".to_owned()),
        }
    }

    /// Snapshot one flow by profile and flow id. Another
    /// profile's flow reads exactly like an absent one.
    pub fn status(&self, profile: &Path, id: &str) -> Result<Value, String> {
        let mut flows = self.flows.lock().expect("oauth flows lock poisoned");
        prune_expired_pending(&mut flows);
        match flows.get(&(profile.to_path_buf(), id.to_owned())) {
            Some(record) => Ok(snapshot(id, record)),
            None => Err("unknown OAuth flow".to_owned()),
        }
    }

    /// Cancel one flow by profile and flow id. A cancelled
    /// pending flow can never store tokens afterward; a
    /// committed authorization stays committed (upstream
    /// `cancel_attempt` answers the same way).
    pub fn cancel(&self, profile: &Path, id: &str) -> Result<Value, String> {
        let mut flows = self.flows.lock().expect("oauth flows lock poisoned");
        prune_expired_pending(&mut flows);
        let Some(record) = flows.get_mut(&(profile.to_path_buf(), id.to_owned())) else {
            return Err("unknown OAuth flow".to_owned());
        };
        if !record.committed && !record.committing {
            record.cancelled = true;
            record.pending_state = None;
            record.status = "error".to_owned();
            record.error = Some("canceled".to_owned());
        }
        Ok(snapshot(id, record))
    }

    /// Fail the pending flow matching (`server`, `state`)
    /// with a provider callback `error` (the dashboard
    /// callback's error arm; upstream `deliver_callback`
    /// stores the error against the state-matched flow).
    /// A state mismatch refuses without touching the flow.
    pub fn fail_by_state(&self, server: &str, state: &str, error: &str) -> Result<Value, String> {
        let mut flows = self.flows.lock().expect("oauth flows lock poisoned");
        let key = flows
            .iter()
            .find(|(_, record)| {
                record.server_name == server
                    && record
                        .pending_state
                        .as_deref()
                        .is_some_and(|pending| state_eq(pending, state))
            })
            .map(|(key, _)| key.clone())
            .ok_or_else(|| "OAuth callback state mismatch".to_owned())?;
        let record = flows.get_mut(&key).expect("candidate found above");
        record.pending_state = None;
        record.status = "error".to_owned();
        record.error = Some(error.to_owned());
        Ok(snapshot(&key.1, record))
    }

    /// Consume the single pending flow matching (`server`,
    /// `state`): exchange the code and publish D4b tokens.
    /// `issuer` is the redirect `iss` where the provider
    /// sent one. Server, state, expiry, and issuer are all
    /// checked BEFORE the flow is consumed, so a mismatched
    /// callback leaves the pending flow alive; a matching
    /// callback claims it exactly once and a duplicate finds
    /// no pending state.
    pub async fn complete(
        &self,
        server: &str,
        state: &str,
        code: &str,
        issuer: Option<&str>,
    ) -> Result<Value, String> {
        // Phase 1 (locked): locate + verify + claim.
        let claim = {
            let mut flows = self.flows.lock().expect("oauth flows lock poisoned");
            prune_expired_pending_except(&mut flows, server, state);
            let Some(key) = flows
                .iter()
                .find(|(_, record)| {
                    record.server_name == server
                        && record
                            .pending_state
                            .as_deref()
                            .is_some_and(|pending| state_eq(pending, state))
                })
                .map(|(key, _)| key.clone())
            else {
                return Err("OAuth callback state mismatch".to_owned());
            };
            let record = flows.get_mut(&key).expect("candidate found above");
            if Instant::now() >= record.expires_at {
                flows.remove(&key);
                return Err("OAuth flow expired; start a new authorization".to_owned());
            }
            if let Some(iss) = issuer.map(str::trim).filter(|iss| !iss.is_empty())
                && !redirect_iss_accepted(&record.binding.metadata, iss)
            {
                return Err("OAuth callback issuer mismatch".to_owned());
            }
            record.pending_state = None;
            record.claimed = true;
            Claim {
                key,
                profile: record.profile.clone(),
                redirect_uri: record.redirect_uri.clone(),
                verifier: record.verifier.clone(),
                binding: Arc::clone(&record.binding),
                cimd_url: record.cimd_url.clone(),
            }
        };

        // Phase 2: exchange the code at the verified token
        // URL. No lock held across the network.
        let grant = match self
            .exchange_authorization_code(&claim.binding, &claim.redirect_uri, &claim.verifier, code)
            .await
        {
            Ok(grant) => grant,
            Err(error) => {
                // CIMD eligible rejection (D5c): the token
                // endpoint refused our metadata document client.
                // Cache the refusal for this issuer so the next
                // start falls back to dynamic registration.
                if error.invalid_client
                    && let Some(cimd_url) = &claim.cimd_url
                {
                    self.mark_cimd_refused(&claim.binding.metadata.issuer);
                    let message = format!(
                        "authorization server rejected our Client ID Metadata Document ({cimd_url}) \
                         with invalid_client; start authorization again to fall back to dynamic \
                         client registration"
                    );
                    return Err(self.fail_claimed(&claim.key, message));
                }
                return Err(self.fail_claimed(&claim.key, error.message));
            }
        };

        // Phase 3: publish only while the claim is still
        // ours — a cancellation or the pending deadline
        // landing during the exchange suppresses the store.
        {
            let mut flows = self.flows.lock().expect("oauth flows lock poisoned");
            let Some(record) = flows.get_mut(&claim.key) else {
                return Err("OAuth flow expired; start a new authorization".to_owned());
            };
            if record.cancelled {
                record.status = "error".to_owned();
                record.error = Some("canceled".to_owned());
                return Err("OAuth flow canceled".to_owned());
            }
            if Instant::now() >= record.expires_at {
                record.status = "error".to_owned();
                record.error = Some("expired".to_owned());
                return Err("OAuth flow expired; start a new authorization".to_owned());
            }
            record.committing = true;
        }
        let store = McpTokenStore::with_resolver(
            claim.profile.clone(),
            Arc::clone(&self.http),
            Arc::clone(&self.resolver),
        );
        if let Err(error) = store
            .store(
                &claim.binding,
                grant.access_token,
                grant.refresh_token,
                &grant.token_type,
                grant.expires_in,
                epoch_secs(),
            )
            .await
        {
            return Err(self.fail_claimed(&claim.key, error));
        }
        {
            let mut flows = self.flows.lock().expect("oauth flows lock poisoned");
            if let Some(record) = flows.get_mut(&claim.key) {
                record.committed = true;
                record.status = "approved".to_owned();
                record.error = None;
            }
        }

        // Phase 4: reconnect only this profile/server and
        // expose the newly discovered names on the snapshot.
        let hook = self
            .hooks
            .lock()
            .expect("oauth flows lock poisoned")
            .get(&claim.profile)
            .cloned();
        let (tools, discovery_error) = match hook {
            Some(hook) => {
                match hook(
                    claim.profile.clone(),
                    claim.binding.server_name.clone(),
                    Arc::clone(&claim.binding),
                )
                .await
                {
                    Ok(tools) => (tools, String::new()),
                    Err(error) => (Vec::new(), error),
                }
            }
            None => (Vec::new(), String::new()),
        };
        let mut flows = self.flows.lock().expect("oauth flows lock poisoned");
        match flows.get_mut(&claim.key) {
            Some(record) => {
                record.tools = tools;
                record.discovery_error = discovery_error;
                Ok(snapshot(&claim.key.1, record))
            }
            None => Err("OAuth flow expired; start a new authorization".to_owned()),
        }
    }

    /// Mark a claimed flow failed and return the error to
    /// surface (a racing cancellation wins the wording).
    fn fail_claimed(&self, key: &(PathBuf, String), error: String) -> String {
        let mut flows = self.flows.lock().expect("oauth flows lock poisoned");
        if let Some(record) = flows.get_mut(key)
            && !record.committed
        {
            if record.cancelled {
                record.status = "error".to_owned();
                record.error = Some("canceled".to_owned());
                return "OAuth flow canceled".to_owned();
            }
            record.status = "error".to_owned();
            record.error = Some(error.clone());
        }
        error
    }

    /// POST the authorization-code grant to the discovered
    /// token endpoint (pinned DNS, capped body, no
    /// redirects) and fully validate the response before
    /// anything is published: a non-empty access token,
    /// Bearer type when stated, and a positive lifetime
    /// when stated. Failures name the operation and status
    /// class only — never body text (the D4b refresh wire,
    /// with the RFC 8707 `resource` audience the providers
    /// exchange wrapper cannot carry).
    async fn exchange_authorization_code(
        &self,
        binding: &ServerBinding,
        redirect_uri: &str,
        verifier: &str,
        code: &str,
    ) -> Result<FreshGrant, ExchangeError> {
        let metadata = &binding.metadata;
        let invalid = "mcp OAuth token exchange failed (invalid response)";
        let endpoint = validated_endpoint(&metadata.token_endpoint).ok_or_else(|| {
            ExchangeError::plain(
                "mcp OAuth token exchange failed: invalid token endpoint".to_owned(),
            )
        })?;
        let parsed = parse_url(&endpoint).ok_or_else(|| {
            ExchangeError::plain(
                "mcp OAuth token exchange failed: invalid token endpoint".to_owned(),
            )
        })?;
        let policy = if parsed.has_loopback_literal_host() {
            DestPolicy::OwnerOrigin
        } else {
            DestPolicy::PublicOnly
        };
        let pins = pinned_resolutions_for(&parsed, policy, &*self.resolver)
            .await
            .map_err(|error| {
                ExchangeError::plain(format!("mcp OAuth token exchange failed: {error}"))
            })?;
        let (resource_name, resource_value) = token_resource_param(metadata);
        let mut fields: Vec<(&str, String)> = vec![
            ("grant_type", "authorization_code".to_owned()),
            ("code", code.to_owned()),
            ("code_verifier", verifier.to_owned()),
            ("client_id", binding.client_id.clone()),
            ("redirect_uri", redirect_uri.to_owned()),
            (resource_name, resource_value),
        ];
        if let Some(client_secret) = &binding.client_secret {
            fields.push(("client_secret", client_secret.expose_secret().to_owned()));
        }
        let req = HttpRequest {
            method: "POST".to_owned(),
            url: endpoint,
            headers: vec![("accept".to_owned(), "application/json".to_owned())],
            body: HttpBody::Bytes {
                data: form_encode(&fields).into_bytes(),
                content_type: "application/x-www-form-urlencoded".to_owned(),
            },
        };
        let resp = self
            .http
            .execute_pinned_limited(&req, pins, MAX_METADATA_BYTES)
            .await
            .map_err(|_| ExchangeError::plain("mcp OAuth token exchange failed".to_owned()))?;
        if resp.body.len() > MAX_METADATA_BYTES {
            return Err(ExchangeError::plain(
                "mcp OAuth token exchange failed (response too large)".to_owned(),
            ));
        }
        let doc: Value = match serde_json::from_slice::<Value>(&resp.body) {
            Ok(doc) if doc.is_object() => doc,
            _ => {
                return Err(ExchangeError::plain(if (200..300).contains(&resp.status) {
                    invalid.to_owned()
                } else {
                    format!("mcp OAuth token exchange failed (HTTP {})", resp.status)
                }));
            }
        };
        if !(200..300).contains(&resp.status) {
            let invalid_client = (resp.status == 400 || resp.status == 401)
                && doc.get("error").and_then(Value::as_str) == Some("invalid_client");
            return Err(ExchangeError {
                message: format!("mcp OAuth token exchange failed (HTTP {})", resp.status),
                invalid_client,
            });
        }
        let access_token = doc
            .get("access_token")
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
            .map(|text| SecretString::new(text.to_owned().into_boxed_str()))
            .ok_or_else(|| ExchangeError::plain(invalid.to_owned()))?;
        let token_type = doc
            .get("token_type")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .unwrap_or("Bearer");
        if !token_type.eq_ignore_ascii_case("bearer") {
            return Err(ExchangeError::plain(invalid.to_owned()));
        }
        let expires_in = match doc.get("expires_in") {
            None | Some(Value::Null) => None,
            Some(value) => {
                let seconds = value
                    .as_f64()
                    .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
                    .ok_or_else(|| ExchangeError::plain(invalid.to_owned()))?;
                Some(seconds as u64)
            }
        };
        let refresh_token = doc
            .get("refresh_token")
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
            .map(|text| SecretString::new(text.to_owned().into_boxed_str()));
        Ok(FreshGrant {
            access_token,
            refresh_token,
            token_type: token_type.to_owned(),
            expires_in,
        })
    }
}

/// The locked-phase claim on one pending flow: everything
/// the unlocked exchange and store phases need.
struct Claim {
    key: (PathBuf, String),
    profile: PathBuf,
    redirect_uri: String,
    verifier: String,
    binding: Arc<ServerBinding>,
    cimd_url: Option<String>,
}

/// A fully validated exchange response, ready to publish.
pub(crate) struct FreshGrant {
    pub(crate) access_token: SecretString,
    pub(crate) refresh_token: Option<SecretString>,
    pub(crate) token_type: String,
    pub(crate) expires_in: Option<u64>,
}

/// Token-exchange failure: the surface message plus whether the
/// token endpoint answered `invalid_client` (400/401), the CIMD
/// eligible-rejection signal (D5c).
struct ExchangeError {
    message: String,
    invalid_client: bool,
}

impl ExchangeError {
    fn plain(message: String) -> Self {
        Self {
            message,
            invalid_client: false,
        }
    }
}

/// Flow snapshot wire (upstream `DashboardOAuthFlow.snapshot`
/// plus the discovered `tools` and `discovery_error` D5b
/// surfaces). Never carries code, verifier, or token text.
fn snapshot(flow_id: &str, record: &FlowRecord) -> Value {
    json!({
        "flow_id": flow_id,
        "server_name": record.server_name,
        "status": record.status,
        "authorization_url": record.authorization_url,
        "error": record.error,
        "tools": record.tools,
        "discovery_error": record.discovery_error,
    })
}

/// Whether a callback `iss` names the flow's issuer, including
/// the tolerated other shapes (upstream
/// `redirect_iss_for_issuer`, D5c): an exact issuer match (the
/// document issuer or the advertised server), a concrete Entra
/// tenant endpoint for the `{tenantid}` template issuer, or the
/// bare origin for monday.com's documented pair.
fn redirect_iss_accepted(metadata: &OAuthMetadata, iss: &str) -> bool {
    let iss = iss.trim();
    if iss.is_empty() {
        return false;
    }
    if issuers_match(iss, &metadata.issuer) || issuers_match(iss, &metadata.advertised_issuer) {
        return true;
    }
    let issuer = trim_trailing_slashes(metadata.issuer.trim());
    if matches!(
        issuer,
        "https://login.microsoftonline.com/{tenantid}/v2.0"
            | "https://login.microsoftonline.com/%7Btenantid%7D/v2.0"
    ) {
        return entra_tenant_endpoint(iss);
    }
    issuer == "https://auth.monday.com/mcp" && iss == "https://auth.monday.com"
}

/// `https://login.microsoftonline.com/<tenant>/v2.0` with an
/// optional trailing slash and a single non-empty tenant
/// segment (upstream `_ENTRA_TENANT_ENDPOINT_RE`).
fn entra_tenant_endpoint(iss: &str) -> bool {
    let Some(rest) = iss.strip_prefix("https://login.microsoftonline.com/") else {
        return false;
    };
    let Some(tenant) = rest
        .strip_suffix("/v2.0/")
        .or_else(|| rest.strip_suffix("/v2.0"))
    else {
        return false;
    };
    !tenant.is_empty() && !tenant.contains('/')
}

/// Constant-time-ish state comparison (upstream
/// `secrets.compare_digest`): equal length required, every
/// byte folded so no prefix timing leaks.
fn state_eq(left: &str, right: &str) -> bool {
    let (a, b) = (left.as_bytes(), right.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..a.len() {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Drop pending authorizations past their deadline (still
/// unclaimed, so nothing was granted). Settled records stay
/// for status polling.
fn prune_expired_pending(flows: &mut HashMap<(PathBuf, String), FlowRecord>) {
    let now = Instant::now();
    flows.retain(|_, record| {
        !(record.pending_state.is_some() && !record.claimed && now >= record.expires_at)
    });
}

/// [`prune_expired_pending`] sparing the one flow a callback
/// is about to judge, so its expiry reports as expired
/// rather than as a state mismatch.
fn prune_expired_pending_except(
    flows: &mut HashMap<(PathBuf, String), FlowRecord>,
    server: &str,
    state: &str,
) {
    let now = Instant::now();
    flows.retain(|_, record| {
        let spared = record.server_name == server
            && record
                .pending_state
                .as_deref()
                .is_some_and(|pending| state_eq(pending, state));
        !(record.pending_state.is_some() && !record.claimed && now >= record.expires_at && !spared)
    });
}

/// Flow id: truncated SHA-256 over the cryptographic state,
/// profile, and server (upstream `secrets.token_urlsafe(24)`
/// equivalent built from the random state `begin_pkce`
/// already minted — unguessable, and reveals nothing about
/// the state it derives from).
fn flow_id_for(state: &str, profile: &Path, server: &str) -> String {
    let material = format!("{}\0{}\0{}", state, profile.display(), server);
    hermes_cron::delegate::sha256_hex(material.as_bytes())
        .chars()
        .take(48)
        .collect()
}

/// Percent-encode one form component (RFC 3986 unreserved
/// set kept verbatim; everything else `%XX`) — the same
/// wire the D4b refresh uses.
pub(crate) fn percent_encode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                out.push(byte as char);
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// Encode ordered form fields as an
/// `application/x-www-form-urlencoded` body.
pub(crate) fn form_encode(fields: &[(&str, String)]) -> String {
    fields
        .iter()
        .map(|(name, value)| format!("{}={}", percent_encode(name), percent_encode(value)))
        .collect::<Vec<_>>()
        .join("&")
}

/// Sanitize a server name for filename stems (mirrors the
/// D4b store's `_safe_filename` port in `storage`).
fn safe_filename(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|ch| {
            if ch.is_alphanumeric() || ch == '_' || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    let truncated: String = cleaned.trim_matches('_').chars().take(128).collect();
    if truncated.is_empty() {
        "default".to_owned()
    } else {
        truncated
    }
}

/// Resolve one registered profile server for OAuth start:
/// the merged-config stanza (cloned) and its `url`, with the
/// eligibility gate — `auth: oauth`, or the upstream
/// URL-based rule (a `url` server with no `auth`, no
/// `headers`, and saved tokens on disk;
/// `apply_portable_server_overrides`). Command, URL, and
/// headers always come from the profile config, never the
/// caller.
fn resolve_profile_server(profile: &Path, server: &str) -> Result<(Value, String), String> {
    let notice = crate::turn_factory::mcp_notice_text(server);
    let values = profile_config_values_at(profile);
    let stanza = values
        .as_ref()
        .and_then(|values| values.merged.get("mcp_servers"))
        .and_then(|servers| servers.get(server))
        .filter(|stanza| stanza.is_object())
        .cloned()
        .ok_or_else(|| format!("'{notice}' is not a configured MCP server"))?;
    let url = stanza
        .get("url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|url| !url.is_empty())
        .ok_or_else(|| format!("'{notice}' is a stdio server: it takes env keys, not OAuth"))?
        .to_owned();
    let auth = stanza
        .get("auth")
        .and_then(Value::as_str)
        .map(|auth| auth.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let headers_present = stanza
        .get("headers")
        .and_then(Value::as_object)
        .is_some_and(|headers| !headers.is_empty());
    let eligible = auth == "oauth"
        || (auth.is_empty() && !headers_present && has_saved_tokens(profile, server));
    if !eligible {
        return Err(format!(
            "'{notice}' is not configured for OAuth (set auth: oauth on the server)"
        ));
    }
    Ok((stanza, url))
}

/// Whether any stored token record belongs to `server` (the
/// upstream `_oauth_tokens_saved` half of the URL-based
/// eligibility rule): a bound record stem or the Python
/// legacy stem in `<profile>/mcp-tokens/`. Directory listing
/// only — file bytes are never read here.
fn has_saved_tokens(profile: &Path, server: &str) -> bool {
    let dir = profile.join("mcp-tokens");
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return false;
    };
    let stem = safe_filename(server);
    entries.flatten().any(|entry| {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        name.starts_with(&stem) && name.ends_with(".json")
    })
}

/// The issuer a configured client id is already bound to,
/// read from the profile's stored token records (the D4b
/// pairing evidence `bind_client` consumes): a record whose
/// `hermes_client_id` matches contributes its
/// `hermes_issuer`. Unreadable, oversized, symlinked, or
/// unparseable files contribute nothing.
fn bound_issuer_for(profile: &Path, client_id: &str) -> Option<String> {
    let dir = profile.join("mcp-tokens");
    let entries = std::fs::read_dir(&dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().is_none_or(|ext| ext != "json") {
            continue;
        }
        if std::fs::symlink_metadata(&path).is_ok_and(|meta| meta.file_type().is_symlink()) {
            continue;
        }
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        if !meta.is_file() || meta.len() > 256 * 1024 {
            continue;
        }
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let Ok(doc) = serde_json::from_slice::<Value>(&bytes) else {
            continue;
        };
        if doc.get("hermes_client_id").and_then(Value::as_str) == Some(client_id)
            && let Some(issuer) = doc
                .get("hermes_issuer")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|issuer| !issuer.is_empty())
        {
            return Some(trim_trailing_slashes(issuer).to_owned());
        }
    }
    None
}

/// Redirect URI for one start, in precedence order (upstream
/// `choose_callback_receiver` / `_pinned_redirect_uri`): the
/// caller-supplied URI validated, else the configured
/// `oauth.redirect_uri`, else the pinned loopback
/// (`oauth.redirect_port` + `oauth.redirect_host`). Every
/// candidate runs the same validation; the validated
/// spelling is preserved verbatim for the authorize request,
/// the registration, and the token exchange alike.
fn resolve_redirect_uri(
    supplied: &str,
    server_cfg: &Value,
    server: &str,
) -> Result<String, String> {
    let notice = crate::turn_factory::mcp_notice_text(server);
    if !supplied.trim().is_empty() {
        return validated_redirect_uri(supplied);
    }
    let node = oauth_config_node(server_cfg);
    if let Some(configured) = node
        .get("redirect_uri")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|uri| !uri.is_empty())
    {
        return validated_redirect_uri(configured);
    }
    if let Some(port) = node
        .get("redirect_port")
        .and_then(Value::as_u64)
        .filter(|port| *port > 0 && *port <= u16::MAX as u64)
    {
        let host = node
            .get("redirect_host")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|host| !host.is_empty())
            .unwrap_or("127.0.0.1");
        let display = if host.contains(':') {
            format!("[{host}]")
        } else {
            host.to_owned()
        };
        return validated_redirect_uri(&format!("http://{display}:{port}/callback"));
    }
    Err(format!(
        "no OAuth redirect URI is available for '{notice}'; pass one or set \
         oauth.redirect_uri or oauth.redirect_port in the server configuration"
    ))
}

/// Validate one redirect URI (upstream
/// `_validate_client_redirect_uri`, widened for the
/// dashboard's configured HTTPS callback): absolute URL via
/// the shared parser (no userinfo, fragment, or whitespace),
/// HTTPS anywhere, or plain HTTP only to a loopback host
/// with an explicit port. Returns the trimmed original.
fn validated_redirect_uri(raw: &str) -> Result<String, String> {
    let refused = || {
        "invalid OAuth redirect URI (expected an HTTPS URL or a loopback http URL with a port)"
            .to_owned()
    };
    let trimmed = raw.trim();
    let parsed = parse_url(trimmed).ok_or_else(refused)?;
    let ok = if parsed.scheme == "https" {
        true
    } else {
        parsed.explicit_port.is_some()
            && (parsed.has_loopback_literal_host() || parsed.host == "localhost")
    };
    if !ok {
        return Err(refused());
    }
    Ok(trimmed.to_owned())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io::{Read, Write};
    use std::net::{IpAddr, TcpListener};
    use std::sync::{Arc, Mutex};

    use hermes_contracts::{ToolCall, ToolRegistry as _};
    use hermes_media::transport::PinnedResolutions;
    use hermes_media::{HttpBody, HttpRequest, HttpResponse, HttpTransport};
    use serde_json::{Value, json};

    use super::*;
    use crate::turn_factory::mcp_oauth::ProfileMcpHttpAuth;

    const ISSUER: &str = "https://auth.example.com";
    const ACCESS_TOKEN: &str = "access-1";
    const CLIENT_ID: &str = "test-client";
    const REDIRECT_URI: &str = "http://127.0.0.1:8765/callback";
    const CODE: &str = "test-authorization-code";

    fn json_response(status: u16, body: Value) -> HttpResponse {
        HttpResponse {
            status,
            headers: vec![("content-type".to_owned(), "application/json".to_owned())],
            body: serde_json::to_vec(&body).unwrap(),
        }
    }

    fn form_body(req: &HttpRequest) -> String {
        match &req.body {
            HttpBody::Bytes { data, .. } => String::from_utf8_lossy(data).into_owned(),
            other => panic!("token request must be a form body, got {other:?}"),
        }
    }

    fn form_fields(body: &str) -> HashMap<String, String> {
        body.split('&')
            .filter_map(|pair| pair.split_once('='))
            .map(|(k, v)| (percent_decode(k), percent_decode(v)))
            .collect()
    }

    fn percent_decode(text: &str) -> String {
        let bytes = text.as_bytes();
        let mut out = Vec::with_capacity(bytes.len());
        let mut pos = 0;
        while pos < bytes.len() {
            if bytes[pos] == b'%'
                && pos + 2 < bytes.len()
                && let Ok(byte) = u8::from_str_radix(
                    std::str::from_utf8(&bytes[pos + 1..pos + 3]).unwrap_or(""),
                    16,
                )
            {
                out.push(byte);
                pos += 3;
            } else {
                out.push(bytes[pos]);
                pos += 1;
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    fn query_params(url: &str) -> HashMap<String, String> {
        let query = url.split_once('?').map_or("", |(_, q)| q);
        form_fields(query)
    }

    /// Fake IdP transport: routes the protected-resource and
    /// authorization-server documents by exact URL and records
    /// every token request body. The token endpoint answers
    /// the happy-path grant for [`CODE`] only.
    const CIMD_URL: &str =
        "https://nousresearch.github.io/hermes-agent/docs/oauth/client-metadata.json";

    struct FakeIdP {
        resource: String,
        requests: Mutex<Vec<HttpRequest>>,
        token_bodies: Mutex<Vec<String>>,
        advertise_cimd: bool,
    }

    impl FakeIdP {
        fn new(resource: &str) -> Self {
            Self {
                resource: resource.to_owned(),
                requests: Mutex::new(Vec::new()),
                token_bodies: Mutex::new(Vec::new()),
                advertise_cimd: false,
            }
        }

        fn new_cimd(resource: &str) -> Self {
            let mut idp = Self::new(resource);
            idp.advertise_cimd = true;
            idp
        }

        fn registration_calls(&self) -> usize {
            self.requests
                .lock()
                .unwrap()
                .iter()
                .filter(|req| req.url == format!("{ISSUER}/register"))
                .count()
        }

        fn prm_url(&self) -> String {
            // resource is {origin}/mcp in tests.
            let origin = self.resource.strip_suffix("/mcp").unwrap_or(&self.resource);
            format!("{origin}/.well-known/oauth-protected-resource/mcp")
        }

        fn routes(&self) -> HashMap<String, HttpResponse> {
            let mut routes = HashMap::new();
            routes.insert(
                self.prm_url(),
                json_response(
                    200,
                    json!({
                        "resource": self.resource,
                        "authorization_servers": [ISSUER],
                        "scopes_supported": ["tools:read"],
                    }),
                ),
            );
            let mut asm = json!({
                "issuer": ISSUER,
                "authorization_endpoint": format!("{ISSUER}/authorize"),
                "token_endpoint": format!("{ISSUER}/token"),
                "registration_endpoint": format!("{ISSUER}/register"),
                "scopes_supported": ["tools:read"],
                "response_types_supported": ["code"],
                "code_challenge_methods_supported": ["S256"],
            });
            if self.advertise_cimd {
                asm["client_id_metadata_document_supported"] = json!(true);
            }
            routes.insert(
                format!("{ISSUER}/.well-known/oauth-authorization-server"),
                json_response(200, asm),
            );
            routes.insert(
                format!("{ISSUER}/register"),
                json_response(201, json!({"client_id": "dyn-1"})),
            );
            routes
        }

        fn token_calls(&self) -> usize {
            self.token_bodies.lock().unwrap().len()
        }
    }

    #[async_trait::async_trait]
    impl HttpTransport for FakeIdP {
        async fn execute(&self, req: &HttpRequest) -> hermes_media::Result<HttpResponse> {
            self.requests.lock().unwrap().push(req.clone());
            if req.url == format!("{ISSUER}/token") {
                let body = form_body(req);
                let fields = form_fields(&body);
                self.token_bodies.lock().unwrap().push(body);
                return Ok(
                    if fields.get("client_id").map(String::as_str) == Some(CIMD_URL) {
                        json_response(400, json!({"error": "invalid_client"}))
                    } else if fields.get("code").map(String::as_str) == Some(CODE) {
                        json_response(
                            200,
                            json!({
                                "access_token": "access-1",
                                "refresh_token": "refresh-1",
                                "token_type": "Bearer",
                                "expires_in": 3600,
                            }),
                        )
                    } else {
                        json_response(400, json!({"error": "invalid_grant"}))
                    },
                );
            }
            Ok(self
                .routes()
                .get(&req.url)
                .cloned()
                .unwrap_or_else(|| json_response(404, json!({"error": "not_found"}))))
        }

        async fn execute_pinned(
            &self,
            req: &HttpRequest,
            _resolutions: PinnedResolutions,
        ) -> hermes_media::Result<HttpResponse> {
            self.execute(req).await
        }
    }

    fn fake_resolver() -> Arc<HostResolver> {
        Arc::new(|_host: String| {
            Box::pin(async move { Ok(vec!["93.184.216.34".parse::<IpAddr>().unwrap()]) })
        })
    }

    /// Seed one profile whose `fake` server is URL-based with
    /// `auth: oauth` and an explicit client.
    fn seed_oauth_profile(dir: &Path, resource_url: &str) {
        let yaml = format!(
            "mcp_servers:\n  fake:\n    url: {resource_url}\n    auth: oauth\n    oauth:\n      client_id: {CLIENT_ID}\n      scopes:\n        - tools:read\n"
        );
        std::fs::write(dir.join("config.yaml"), yaml).expect("write profile config");
    }

    fn token_records(profile: &Path) -> Vec<PathBuf> {
        let dir = profile.join("mcp-tokens");
        let Ok(entries) = std::fs::read_dir(&dir) else {
            return Vec::new();
        };
        let mut paths: Vec<PathBuf> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                path.extension().is_some_and(|ext| ext == "json")
                    && path.file_name().is_some_and(|name_| {
                        !name_.to_string_lossy().ends_with(".refresh.lock.json")
                    })
            })
            .collect();
        paths.sort();
        paths
    }

    /// base64url (no padding) of the SHA-256 of `input`, for
    /// the S256 challenge check.
    fn s256_challenge(verifier: &str) -> String {
        let hex = hermes_cron::delegate::sha256_hex(verifier.as_bytes());
        let raw: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("sha256 hex"))
            .collect();
        const ALPHABET: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        let mut out = String::new();
        for chunk in raw.chunks(3) {
            let b = [
                chunk[0],
                *chunk.get(1).unwrap_or(&0),
                *chunk.get(2).unwrap_or(&0),
            ];
            out.push(ALPHABET[(b[0] >> 2) as usize] as char);
            out.push(ALPHABET[(((b[0] & 0x03) << 4) | (b[1] >> 4)) as usize] as char);
            if chunk.len() > 1 {
                out.push(ALPHABET[(((b[1] & 0x0f) << 2) | (b[2] >> 6)) as usize] as char);
            }
            if chunk.len() > 2 {
                out.push(ALPHABET[(b[2] & 0x3f) as usize] as char);
            }
        }
        out
    }

    /// Minimal loopback MCP streamable-HTTP server: JSON-RPC
    /// `initialize` / `notifications/initialized` /
    /// `tools/list` with one `echo` tool. `initialize` and
    /// `tools/list` require the stored bearer, so a green
    /// discovery proves the published token is the one sent.
    struct McpServer {
        url: String,
        auth_seen: Arc<Mutex<Vec<Option<String>>>>,
    }

    fn start_mcp_server() -> McpServer {
        let listener = TcpListener::bind(("127.0.0.1", 0u16)).expect("bind fake MCP server");
        let port = listener.local_addr().expect("fake MCP addr").port();
        let auth_seen: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&auth_seen);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let seen = Arc::clone(&seen);
                std::thread::spawn(move || handle_mcp_connection(&mut stream, &seen));
            }
        });
        McpServer {
            url: format!("http://127.0.0.1:{port}/mcp"),
            auth_seen,
        }
    }

    fn handle_mcp_connection(
        stream: &mut std::net::TcpStream,
        seen: &Arc<Mutex<Vec<Option<String>>>>,
    ) {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 8192];
        let header_end = loop {
            match stream.read(&mut chunk) {
                Ok(0) | Err(_) => return,
                Ok(n) => {
                    buf.extend_from_slice(&chunk[..n]);
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break pos + 4;
                    }
                }
            }
        };
        let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
        let mut lines = head.lines();
        let request_line = lines.next().unwrap_or("");
        let (method, path) = {
            let mut parts = request_line.split_whitespace();
            (
                parts.next().unwrap_or("").to_owned(),
                parts.next().unwrap_or("").to_owned(),
            )
        };
        let mut content_length = 0usize;
        let mut authorization: Option<String> = None;
        for line in lines {
            if let Some((name, value)) = line.split_once(':') {
                let value = value.trim();
                if name.eq_ignore_ascii_case("content-length") {
                    content_length = value.parse().unwrap_or(0);
                } else if name.eq_ignore_ascii_case("authorization") {
                    authorization = Some(value.to_owned());
                }
            }
        }
        while buf.len() < header_end + content_length {
            match stream.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        }
        seen.lock().unwrap().push(authorization.clone());
        let body = &buf[header_end..(header_end + content_length).min(buf.len())];
        let message: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
        let rpc_method = message.get("method").and_then(Value::as_str).unwrap_or("");
        let id = message.get("id").cloned().unwrap_or(Value::Null);
        let expected = format!("Bearer {}", ACCESS_TOKEN);
        let authed = authorization.as_deref() == Some(expected.as_str());
        let (status, reason, extra, payload): (u16, &str, Vec<(&str, String)>, Vec<u8>) =
            if method != "POST" || path != "/mcp" {
                (404, "Not Found", Vec::new(), Vec::new())
            } else if rpc_method == "initialize" && authed {
                let payload = serde_json::to_vec(&json!({
                    "jsonrpc": "2.0", "id": id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "serverInfo": {"name": "fake-mcp", "version": "0.1"},
                    },
                }))
                .unwrap();
                (
                    200,
                    "OK",
                    vec![("Mcp-Session-Id", "flow-session".to_owned())],
                    payload,
                )
            } else if rpc_method == "notifications/initialized" {
                (202, "Accepted", Vec::new(), Vec::new())
            } else if rpc_method == "tools/list" && authed {
                let payload = serde_json::to_vec(&json!({
                    "jsonrpc": "2.0", "id": id,
                    "result": {"tools": [{
                        "name": "echo",
                        "description": "Echo the text argument",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"],
                        },
                    }]},
                }))
                .unwrap();
                (200, "OK", Vec::new(), payload)
            } else {
                (401, "Unauthorized", Vec::new(), Vec::new())
            };
        let mut response = format!(
            "HTTP/1.1 {status} {reason}\r\nContent-Length: {}\r\nConnection: close\r\n",
            payload.len()
        );
        if !payload.is_empty() {
            response.push_str("Content-Type: application/json\r\n");
        }
        for (name, value) in extra {
            response.push_str(&format!("{name}: {value}\r\n"));
        }
        response.push_str("\r\n");
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.write_all(&payload);
        let _ = stream.flush();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mcp_oauth_authorizes_then_lists_tools() {
        let mcp = start_mcp_server();
        let resource = mcp.url.clone();
        let profile = tempfile::tempdir().expect("profile tempdir");
        seed_oauth_profile(profile.path(), &resource);

        let idp: Arc<FakeIdP> = Arc::new(FakeIdP::new(&resource));
        let idp_dyn: Arc<dyn HttpTransport> = idp.clone();
        let flows = Arc::new(McpOAuthFlows::new(idp_dyn, fake_resolver()));

        // Reconnect hook: register the server with the stored
        // bearer source and discover through the registry
        // proxy, exactly as the C5 backend's hook does.
        let registry = Arc::new(hermes_tools::HermesToolRegistry::new());
        {
            let flows_hook = Arc::clone(&flows);
            let registry_hook = Arc::clone(&registry);
            let resource_hook = resource.clone();
            flows.set_reconnect_hook(
                profile.path().to_path_buf(),
                Arc::new(move |hook_profile, server_name, binding| {
                    let flows = Arc::clone(&flows_hook);
                    let registry = Arc::clone(&registry_hook);
                    let resource = resource_hook.clone();
                    Box::pin(async move {
                        let auth: Arc<dyn hermes_tools::McpHttpAuth> =
                            Arc::new(ProfileMcpHttpAuth::with_resolver(
                                hook_profile.clone(),
                                vec![(*binding).clone()],
                                flows.http_transport(),
                                flows.host_resolver(),
                            ));
                        let mut config =
                            hermes_tools::McpServerConfig::new(server_name.clone(), String::new());
                        config.url = Some(resource);
                        config.transport = Some("http".to_owned());
                        registry
                            .register_mcp_tools_with_http_auth(vec![config], auth)
                            .map_err(|e| e.to_string())?;
                        let placeholder =
                            hermes_tools::mcp_prefixed_tool_name(&server_name, "call");
                        let envelope = registry
                            .dispatch(ToolCall {
                                name: placeholder.clone(),
                                arguments: json!({}),
                            })
                            .await
                            .map_err(|e| e.to_string())?;
                        if hermes_tools::tool_result_is_error(&envelope) {
                            return Err(format!("discovery dispatch failed: {envelope}"));
                        }
                        let prefix = hermes_tools::mcp_prefixed_tool_name(&server_name, "");
                        Ok(registry
                            .list()
                            .into_iter()
                            .map(|spec| spec.name)
                            .filter(|name| name.starts_with(&prefix) && name != &placeholder)
                            .collect())
                    })
                }),
            );
        }

        let started = flows
            .start(profile.path(), "fake", REDIRECT_URI)
            .await
            .expect("oauth start succeeds against the fake IdP");
        assert_eq!(started["server_name"], json!("fake"));
        assert_eq!(started["status"], json!("authorization_required"));
        let flow_id = started["flow_id"].as_str().expect("flow_id").to_owned();
        let authorization_url = started["authorization_url"]
            .as_str()
            .expect("authorization_url")
            .to_owned();
        let params = query_params(&authorization_url);
        assert_eq!(
            params.get("response_type").map(String::as_str),
            Some("code")
        );
        assert_eq!(params.get("client_id").map(String::as_str), Some(CLIENT_ID));
        assert_eq!(
            params.get("redirect_uri").map(String::as_str),
            Some(REDIRECT_URI)
        );
        assert_eq!(
            params.get("resource").map(String::as_str),
            Some(resource.as_str())
        );
        assert_eq!(
            params.get("code_challenge_method").map(String::as_str),
            Some("S256")
        );
        let state = params.get("state").expect("state param").clone();
        assert!(!state.is_empty(), "state must be present");
        assert!(
            params.get("code_challenge").is_some_and(|c| !c.is_empty()),
            "S256 challenge must be present: {params:?}"
        );

        // One in-flight per profile/server: a second start
        // is refused while the first is pending.
        let second = flows.start(profile.path(), "fake", REDIRECT_URI).await;
        assert!(
            second.is_err(),
            "second concurrent start must fail: {second:?}"
        );

        let completed = flows
            .complete("fake", &state, CODE, Some(ISSUER))
            .await
            .expect("callback completes the flow");
        assert_eq!(completed["status"], json!("approved"), "{completed}");
        assert_eq!(completed["flow_id"], json!(flow_id));
        let tools = completed["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>();
        assert_eq!(tools, ["mcp__fake__echo"], "discovered tools: {completed}");
        assert!(registry.describe("mcp__fake__echo").is_some());
        assert!(
            mcp.auth_seen
                .lock()
                .unwrap()
                .iter()
                .filter_map(|seen| seen.as_deref())
                .any(|header| header == format!("Bearer {ACCESS_TOKEN}")),
            "discovery must carry the stored bearer"
        );

        // Token exchange wire: the full authorization-code
        // form at the verified token URL, PKCE verifier
        // matching the advertised S256 challenge.
        assert_eq!(idp.token_calls(), 1);
        let fields = form_fields(&idp.token_bodies.lock().unwrap()[0]);
        assert_eq!(
            fields.get("grant_type").map(String::as_str),
            Some("authorization_code")
        );
        assert_eq!(fields.get("code").map(String::as_str), Some(CODE));
        assert_eq!(fields.get("client_id").map(String::as_str), Some(CLIENT_ID));
        assert_eq!(
            fields.get("redirect_uri").map(String::as_str),
            Some(REDIRECT_URI)
        );
        assert_eq!(
            fields.get("resource").map(String::as_str),
            Some(resource.as_str())
        );
        let verifier = fields.get("code_verifier").expect("code_verifier");
        assert!(verifier.len() >= 43, "verifier length: {verifier}");
        assert_eq!(
            s256_challenge(verifier),
            params.get("code_challenge").expect("challenge").as_str(),
            "verifier must match the advertised S256 challenge"
        );

        // Tokens published under the profile, bound to the
        // discovered issuer/resource/client.
        let records = token_records(profile.path());
        assert_eq!(records.len(), 1, "one bound token record: {records:?}");
        let record: Value =
            serde_json::from_str(&std::fs::read_to_string(&records[0]).unwrap()).unwrap();
        assert_eq!(record["hermes_issuer"], json!(ISSUER));
        assert_eq!(record["hermes_resource"], json!(resource));
        assert_eq!(record["hermes_client_id"], json!(CLIENT_ID));

        // Status reflects the settled flow.
        let status = flows
            .status(profile.path(), &flow_id)
            .expect("status of own flow");
        assert_eq!(status["status"], json!("approved"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mcp_oauth_cancel_and_state_replay_never_store_tokens() {
        let resource = "https://mcp.example.com/mcp";
        let profile_a = tempfile::tempdir().expect("profile A tempdir");
        let profile_b = tempfile::tempdir().expect("profile B tempdir");
        seed_oauth_profile(profile_a.path(), resource);
        seed_oauth_profile(profile_b.path(), resource);

        let idp: Arc<FakeIdP> = Arc::new(FakeIdP::new(resource));
        let idp_dyn: Arc<dyn HttpTransport> = idp.clone();
        let flows = McpOAuthFlows::new(idp_dyn, fake_resolver());

        let started = flows
            .start(profile_a.path(), "fake", REDIRECT_URI)
            .await
            .expect("start in profile A");
        let flow_id = started["flow_id"].as_str().expect("flow_id").to_owned();
        let state = query_params(started["authorization_url"].as_str().unwrap())
            .get("state")
            .expect("state")
            .clone();

        // Profile separation: B cannot see or cancel A's flow.
        assert!(
            flows.status(profile_b.path(), &flow_id).is_err(),
            "profile B must not see profile A's flow"
        );
        assert!(flows.cancel(profile_b.path(), &flow_id).is_err());

        // Cancellation: the callback afterwards stores nothing
        // and never reaches the token endpoint.
        let cancelled = flows
            .cancel(profile_a.path(), &flow_id)
            .expect("cancel own flow");
        assert_eq!(cancelled["status"], json!("error"));
        let after_cancel = flows.complete("fake", &state, CODE, Some(ISSUER)).await;
        assert!(after_cancel.is_err(), "cancelled flow must not complete");
        assert_eq!(idp.token_calls(), 0, "no token exchange after cancel");
        assert!(
            token_records(profile_a.path()).is_empty(),
            "cancelled flow must not store tokens"
        );

        // A fresh flow: wrong-server, wrong-state, and
        // wrong-issuer callbacks are refused BEFORE consuming
        // it, so the genuine callback still completes.
        let started2 = flows
            .start(profile_a.path(), "fake", REDIRECT_URI)
            .await
            .expect("restart after cancel");
        let state2 = query_params(started2["authorization_url"].as_str().unwrap())
            .get("state")
            .expect("state2")
            .clone();
        assert!(
            flows
                .complete("other-server", &state2, CODE, Some(ISSUER))
                .await
                .is_err(),
            "wrong server must be refused"
        );
        assert!(
            flows
                .complete("fake", "not-the-state", CODE, Some(ISSUER))
                .await
                .is_err(),
            "wrong state must be refused"
        );
        assert!(
            flows
                .complete("fake", &state2, CODE, Some("https://evil.example.com"))
                .await
                .is_err(),
            "wrong issuer must be refused before consuming"
        );
        assert_eq!(idp.token_calls(), 0, "refused callbacks never exchange");
        let completed = flows
            .complete("fake", &state2, CODE, Some(ISSUER))
            .await
            .expect("genuine callback completes after refused probes");
        assert_eq!(completed["status"], json!("approved"));
        assert_eq!(idp.token_calls(), 1);
        assert_eq!(token_records(profile_a.path()).len(), 1);

        // Replay: the same callback a second time finds no
        // pending flow and stores nothing more.
        let replay = flows.complete("fake", &state2, CODE, Some(ISSUER)).await;
        assert!(replay.is_err(), "duplicate callback must be refused");
        assert_eq!(idp.token_calls(), 1, "replay must not re-exchange");
        assert_eq!(token_records(profile_a.path()).len(), 1);

        // The old cancelled state stays dead too.
        assert!(
            flows
                .complete("fake", &state, CODE, Some(ISSUER))
                .await
                .is_err()
        );
        assert_eq!(idp.token_calls(), 1);

        // Expiry: a pending flow past its lifetime completes
        // as expired and stores nothing.
        let expiring = McpOAuthFlows::with_pending_ttl(
            idp.clone() as Arc<dyn HttpTransport>,
            fake_resolver(),
            Duration::from_millis(60),
        );
        let started3 = expiring
            .start(profile_b.path(), "fake", REDIRECT_URI)
            .await
            .expect("start in profile B");
        let state3 = query_params(started3["authorization_url"].as_str().unwrap())
            .get("state")
            .expect("state3")
            .clone();
        tokio::time::sleep(Duration::from_millis(150)).await;
        let expired = expiring
            .complete("fake", &state3, CODE, Some(ISSUER))
            .await
            .expect_err("expired flow must not complete");
        assert!(expired.contains("expired"), "expiry message: {expired}");
        assert_eq!(idp.token_calls(), 1, "expired callback never exchanges");
        assert!(token_records(profile_b.path()).is_empty());
    }

    fn seed_cimd_profile(dir: &Path, resource_url: &str) {
        let yaml = format!(
            "mcp_servers:\n  fake:\n    url: {resource_url}\n    auth: oauth\n    oauth:\n      scopes:\n        - tools:read\n"
        );
        std::fs::write(dir.join("config.yaml"), yaml).expect("write profile config");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cimd_refusal_falls_back_to_dcr_once() {
        let resource = "https://mcp.example.com/mcp";
        let profile = tempfile::tempdir().expect("profile tempdir");
        seed_cimd_profile(profile.path(), resource);

        let idp: Arc<FakeIdP> = Arc::new(FakeIdP::new_cimd(resource));
        let idp_dyn: Arc<dyn HttpTransport> = idp.clone();
        let flows = McpOAuthFlows::new(idp_dyn, fake_resolver());
        let redirect = "http://127.0.0.1:27890/callback";

        // Advertised CIMD + a redirect the CIMD document declares:
        // the document URL itself is the client id, no registration.
        let started = flows
            .start(profile.path(), "fake", redirect)
            .await
            .expect("cimd start");
        let params = query_params(started["authorization_url"].as_str().unwrap());
        assert_eq!(
            params.get("client_id").map(String::as_str),
            Some(CIMD_URL),
            "first attempt uses CIMD: {params:?}"
        );
        assert_eq!(idp.registration_calls(), 0, "CIMD needs no registration");
        let state = params.get("state").expect("state").clone();

        // The token endpoint rejects the CIMD client: the refusal
        // is cached for this issuer only.
        let err = flows
            .complete("fake", &state, CODE, Some(ISSUER))
            .await
            .expect_err("CIMD rejection must fail the flow");
        assert!(err.contains("invalid_client"), "{err}");
        assert!(flows.cimd_refused_for(ISSUER));
        assert!(!flows.cimd_refused_for("https://other.example.com"));
        assert!(token_records(profile.path()).is_empty());

        // Restart falls back to DCR exactly once and completes.
        let started2 = flows
            .start(profile.path(), "fake", redirect)
            .await
            .expect("dcr fallback start");
        let params2 = query_params(started2["authorization_url"].as_str().unwrap());
        assert_eq!(
            params2.get("client_id").map(String::as_str),
            Some("dyn-1"),
            "fallback registers dynamically: {params2:?}"
        );
        assert_eq!(idp.registration_calls(), 1, "DCR registered once");
        let state2 = params2.get("state").expect("state2").clone();
        let completed = flows
            .complete("fake", &state2, CODE, Some(ISSUER))
            .await
            .expect("fallback completes");
        assert_eq!(completed["status"], json!("approved"), "{completed}");
        assert_eq!(idp.registration_calls(), 1, "still one registration");
        let bodies = idp.token_bodies.lock().unwrap();
        assert_eq!(bodies.len(), 2, "one CIMD attempt, one DCR attempt");
        assert_eq!(
            form_fields(&bodies[0]).get("client_id").map(String::as_str),
            Some(CIMD_URL)
        );
        assert_eq!(
            form_fields(&bodies[1]).get("client_id").map(String::as_str),
            Some("dyn-1")
        );
        drop(bodies);
        let records = token_records(profile.path());
        assert_eq!(records.len(), 1, "one bound token record: {records:?}");
        let record: Value =
            serde_json::from_str(&std::fs::read_to_string(&records[0]).unwrap()).unwrap();
        assert_eq!(record["hermes_client_id"], json!("dyn-1"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cimd_skipped_for_undeclared_redirect_uses_dcr() {
        let resource = "https://mcp.example.com/mcp";
        let profile = tempfile::tempdir().expect("profile tempdir");
        seed_cimd_profile(profile.path(), resource);

        let idp: Arc<FakeIdP> = Arc::new(FakeIdP::new_cimd(resource));
        let idp_dyn: Arc<dyn HttpTransport> = idp.clone();
        let flows = McpOAuthFlows::new(idp_dyn, fake_resolver());

        // A redirect the CIMD document does not declare cannot use
        // CIMD; DCR registers against the requested redirect instead.
        let started = flows
            .start(profile.path(), "fake", "http://127.0.0.1:9999/callback")
            .await
            .expect("dcr start for undeclared redirect");
        let params = query_params(started["authorization_url"].as_str().unwrap());
        assert_eq!(
            params.get("client_id").map(String::as_str),
            Some("dyn-1"),
            "undeclared redirect goes straight to DCR: {params:?}"
        );
        assert_eq!(idp.registration_calls(), 1);
        assert_eq!(idp.token_calls(), 0);
    }

    #[test]
    fn entra_redirect_iss_matches_concrete_tenant() {
        use crate::turn_factory::mcp_oauth::discovery::OAuthMetadata;
        let mut metadata = OAuthMetadata {
            resource: "https://mcp.example.com/mcp".to_owned(),
            issuer: "https://login.microsoftonline.com/{tenantid}/v2.0".to_owned(),
            advertised_issuer: "https://login.microsoftonline.com/common/v2.0".to_owned(),
            authorization_endpoint: "https://login.microsoftonline.com/authorize".to_owned(),
            token_endpoint: "https://login.microsoftonline.com/token".to_owned(),
            registration_endpoint: None,
            scopes: Vec::new(),
        };
        assert!(redirect_iss_accepted(
            &metadata,
            "https://login.microsoftonline.com/9188040d-6c67-4c5b-b112-36a304b66dad/v2.0"
        ));
        assert!(redirect_iss_accepted(
            &metadata,
            "https://login.microsoftonline.com/9188040d-6c67-4c5b-b112-36a304b66dad/v2.0/"
        ));
        assert!(!redirect_iss_accepted(
            &metadata,
            "https://evil.example.com/9188040d/v2.0"
        ));
        assert!(!redirect_iss_accepted(
            &metadata,
            "https://login.microsoftonline.com/a/b/v2.0"
        ));

        metadata.issuer = "https://auth.monday.com/mcp".to_owned();
        assert!(redirect_iss_accepted(&metadata, "https://auth.monday.com"));
        assert!(!redirect_iss_accepted(
            &metadata,
            "https://auth.monday.com.evil.example"
        ));

        metadata.issuer = "https://auth.example.com".to_owned();
        assert!(redirect_iss_accepted(&metadata, "https://auth.example.com"));
        assert!(!redirect_iss_accepted(
            &metadata,
            "https://auth.example.com.evil.example"
        ));
    }
}
