//! MCP OAuth device authorization flow (plan 08 D5c), ported
//! from upstream `tools/mcp/auth/flows.py` (`_device_metadata`,
//! `_register`, `_authorize`, `login_device`).
//!
//! Explicit device login: discovery must advertise a device
//! authorization endpoint (otherwise the named unsupported
//! message returns without any polling). The device request
//! POSTs `client_id`, `scope`, and `resource`; only the user
//! code and verification URI reach the consent surface (the
//! `on_user_code` callback) while `device_code` stays a
//! redacted secret that never surfaces in `Debug`, results, or
//! errors. Polling posts the device-code grant at the
//! provided interval, adds five seconds on `slow_down`, and
//! stops at deadline expiry, denial, or cancellation. A
//! successful grant stores through the D4b token store.

use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use hermes_media::{HttpBody, HttpRequest, HttpTransport};
use hermes_providers::oauth_pkce::{ExposeSecret, SecretString};
use serde_json::{Map, Value, json};

use super::discovery::{OAuthMetadata, discover_oauth_full_with_resolver};
use super::flow::{FreshGrant, form_encode};
use super::storage::{McpTokenStore, epoch_secs};
use super::{
    ClientBinding, DestPolicy, HostResolver, MAX_METADATA_BYTES, RegisteredClient, ServerBinding,
    bind_client, oauth_config_node, parse_url, pinned_resolutions_for, validated_endpoint,
};

/// RFC 8628 device-code grant type (upstream `DEVICE_GRANT`).
pub(crate) const DEVICE_GRANT_TYPE: &str = "urn:ietf:params:oauth:grant-type:device_code";

/// Named unsupported message when discovery advertises no
/// device authorization endpoint (upstream `_device_metadata`;
/// plan 08 D5c "If").
pub(crate) const DEVICE_UNSUPPORTED_MESSAGE: &str =
    "Server does not advertise device authorization; use --flow browser if supported";

/// Deadline expiry before approval (upstream `_authorize`).
const EXPIRED_BEFORE_APPROVAL: &str =
    "Device authorization expired before approval; run login again";

/// Cancellation stop for the poll loop.
const DEVICE_CANCELED: &str = "Device authorization canceled";

/// Sleep seam for polling: production sleeps for real, tests
/// record durations and return immediately.
pub(crate) type DeviceSleep =
    dyn Fn(Duration) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send + Sync;

/// One device authorization: the consent-surface pair
/// (`user_code`, `verification_uri`) plus the secret poll
/// material. `Debug` redacts `device_code`; no accessor exposes
/// it outside this module's poll path.
pub(crate) struct DeviceAuthorization {
    device_code: SecretString,
    pub(crate) user_code: String,
    pub(crate) verification_uri: String,
    interval: Duration,
    expires_in: Duration,
}

impl std::fmt::Debug for DeviceAuthorization {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceAuthorization")
            .field("device_code", &"[redacted]")
            .field("user_code", &self.user_code)
            .field("verification_uri", &self.verification_uri)
            .field("interval", &self.interval)
            .field("expires_in", &self.expires_in)
            .finish()
    }
}

/// Pinned endpoint policy (the flow.rs/storage pattern):
/// loopback-literal hosts may run plain HTTP for a local IdP,
/// everything else is public HTTPS only.
fn endpoint_policy(parsed: &super::ParsedUrl) -> DestPolicy {
    if parsed.has_loopback_literal_host() {
        DestPolicy::OwnerOrigin
    } else {
        DestPolicy::PublicOnly
    }
}

/// POST one capped JSON response and return (status, body).
/// Errors name the operation only.
async fn post_capped(
    http: &dyn HttpTransport,
    resolver: &HostResolver,
    endpoint: &str,
    label: &str,
    body: HttpBody,
) -> Result<(u16, Vec<u8>), String> {
    let endpoint =
        validated_endpoint(endpoint).ok_or_else(|| format!("{label} failed: invalid endpoint"))?;
    let parsed = parse_url(&endpoint).ok_or_else(|| format!("{label} failed: invalid endpoint"))?;
    let pins = pinned_resolutions_for(&parsed, endpoint_policy(&parsed), resolver)
        .await
        .map_err(|error| format!("{label} failed: {error}"))?;
    let req = HttpRequest {
        method: "POST".to_owned(),
        url: endpoint,
        headers: vec![("accept".to_owned(), "application/json".to_owned())],
        body,
    };
    let resp = http
        .execute_pinned_limited(&req, pins, MAX_METADATA_BYTES)
        .await
        .map_err(|_| format!("{label} failed"))?;
    if resp.body.len() > MAX_METADATA_BYTES {
        return Err(format!("{label} failed (response too large)"));
    }
    Ok((resp.status, resp.body))
}

fn parse_object(body: &[u8]) -> Option<Value> {
    serde_json::from_slice::<Value>(body)
        .ok()
        .filter(Value::is_object)
}

fn doc_nonempty_string<'a>(doc: &'a Value, key: &str) -> Option<&'a str> {
    doc.get(key)
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
}

/// Positive finite seconds from a JSON number (upstream
/// `_positive_seconds`).
fn positive_seconds(value: Option<&Value>) -> Option<Duration> {
    let seconds = value?.as_f64()?;
    (seconds.is_finite() && seconds > 0.0).then(|| Duration::from_secs_f64(seconds))
}

/// POST the device authorization request (upstream
/// `_authorize`): form fields `client_id`, `scope` (when any),
/// `resource`, and `client_secret` for a confidential client.
/// The response must carry `device_code`, `user_code`, and a
/// valid `verification_uri`; `interval` defaults to five
/// seconds and `expires_in` is required.
pub(crate) async fn request_device_authorization(
    http: &dyn HttpTransport,
    resolver: &HostResolver,
    device_endpoint: &str,
    client_id: &str,
    client_secret: Option<&SecretString>,
    scopes: &[String],
    resource: &str,
) -> Result<DeviceAuthorization, String> {
    let mut fields: Vec<(&str, String)> = vec![("client_id", client_id.to_owned())];
    if !scopes.is_empty() {
        fields.push(("scope", scopes.join(" ")));
    }
    fields.push(("resource", resource.to_owned()));
    if let Some(client_secret) = client_secret {
        fields.push(("client_secret", client_secret.expose_secret().to_owned()));
    }
    let body = HttpBody::Bytes {
        data: form_encode(&fields).into_bytes(),
        content_type: "application/x-www-form-urlencoded".to_owned(),
    };
    let (status, bytes) = post_capped(
        http,
        resolver,
        device_endpoint,
        "Device authorization",
        body,
    )
    .await?;
    if !(200..300).contains(&status) {
        return Err(format!("Device authorization failed (HTTP {status})"));
    }
    let doc = parse_object(&bytes)
        .ok_or_else(|| "Device authorization failed (invalid response)".to_owned())?;
    for key in ["device_code", "user_code", "verification_uri"] {
        if doc_nonempty_string(&doc, key).is_none() {
            return Err(format!("Device authorization is missing {key}"));
        }
    }
    let verification_uri = doc_nonempty_string(&doc, "verification_uri")
        .expect("checked above")
        .to_owned();
    if validated_endpoint(&verification_uri).is_none() {
        return Err("Device OAuth response has invalid fields".to_owned());
    }
    let interval = match doc.get("interval") {
        None | Some(Value::Null) => Duration::from_secs(5),
        Some(value) => positive_seconds(Some(value))
            .ok_or_else(|| "Device authorization has invalid interval".to_owned())?,
    };
    let expires_in = positive_seconds(doc.get("expires_in"))
        .ok_or_else(|| "Device authorization has invalid expires_in".to_owned())?;
    Ok(DeviceAuthorization {
        device_code: SecretString::new(
            doc_nonempty_string(&doc, "device_code")
                .expect("checked above")
                .to_owned()
                .into_boxed_str(),
        ),
        user_code: doc_nonempty_string(&doc, "user_code")
            .expect("checked above")
            .to_owned(),
        verification_uri,
        interval,
        expires_in,
    })
}

/// Validate one successful device token response into a grant
/// ready to publish (the flow.rs exchange rules).
fn grant_from_response(doc: &Value) -> Result<FreshGrant, String> {
    let invalid = "Device token response failed (invalid response)";
    let access_token = doc_nonempty_string(doc, "access_token")
        .ok_or_else(|| "Device token response has no access token".to_owned())?;
    let token_type = doc
        .get("token_type")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("Bearer");
    if !token_type.eq_ignore_ascii_case("bearer") {
        return Err(invalid.to_owned());
    }
    let expires_in = match doc.get("expires_in") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let seconds = value
                .as_f64()
                .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
                .ok_or_else(|| invalid.to_owned())?;
            Some(seconds as u64)
        }
    };
    Ok(FreshGrant {
        access_token: SecretString::new(access_token.to_owned().into_boxed_str()),
        refresh_token: doc_nonempty_string(doc, "refresh_token")
            .map(|text| SecretString::new(text.to_owned().into_boxed_str())),
        token_type: token_type.to_owned(),
        expires_in,
    })
}

/// Poll the token endpoint with the device-code grant until
/// approval, deadline expiry, denial, or cancellation
/// (upstream `_authorize` poll loop): sleep first, then POST;
/// `authorization_pending` keeps the interval, `slow_down`
/// adds five seconds, transport failures double the interval,
/// and the deadline is accounted in slept time (request time
/// excluded, so a slow endpoint can only make the server the
/// final expiry arbiter via `expired_token`).
pub(crate) async fn poll_device_token(
    http: &dyn HttpTransport,
    resolver: &HostResolver,
    binding: &ServerBinding,
    authorization: &DeviceAuthorization,
    sleep: &DeviceSleep,
    cancelled: &dyn Fn() -> bool,
) -> Result<FreshGrant, String> {
    let metadata = &binding.metadata;
    let mut interval = authorization.interval;
    let mut elapsed = Duration::ZERO;
    loop {
        if cancelled() {
            return Err(DEVICE_CANCELED.to_owned());
        }
        let remaining = authorization.expires_in.saturating_sub(elapsed);
        if remaining <= interval {
            return Err(EXPIRED_BEFORE_APPROVAL.to_owned());
        }
        sleep(interval).await;
        elapsed += interval;
        if cancelled() {
            return Err(DEVICE_CANCELED.to_owned());
        }
        let mut fields: Vec<(&str, String)> = vec![
            ("grant_type", DEVICE_GRANT_TYPE.to_owned()),
            (
                "device_code",
                authorization.device_code.expose_secret().to_owned(),
            ),
            ("client_id", binding.client_id.clone()),
            ("resource", metadata.resource.clone()),
        ];
        if let Some(client_secret) = &binding.client_secret {
            fields.push(("client_secret", client_secret.expose_secret().to_owned()));
        }
        let body = HttpBody::Bytes {
            data: form_encode(&fields).into_bytes(),
            content_type: "application/x-www-form-urlencoded".to_owned(),
        };
        let outcome = post_capped(
            http,
            resolver,
            &metadata.token_endpoint,
            "Device token",
            body,
        )
        .await;
        let (status, bytes) = match outcome {
            Ok(pair) => pair,
            Err(_) => {
                interval = interval.saturating_mul(2);
                continue;
            }
        };
        if (200..300).contains(&status) {
            let doc = parse_object(&bytes)
                .ok_or_else(|| "Device token response failed (invalid response)".to_owned())?;
            return grant_from_response(&doc);
        }
        let error = parse_object(&bytes)
            .and_then(|doc| doc_nonempty_string(&doc, "error").map(ToOwned::to_owned));
        match error.as_deref() {
            Some("authorization_pending") => continue,
            Some("slow_down") => {
                interval += Duration::from_secs(5);
                continue;
            }
            Some("access_denied") => {
                return Err("Device authorization failed: access_denied".to_owned());
            }
            Some("expired_token") => {
                return Err("Device authorization failed: expired_token".to_owned());
            }
            _ => {
                return Err(format!("Device authorization failed: HTTP {status}"));
            }
        }
    }
}

/// Dynamic registration for the device grant (upstream device
/// `_register`): `grant_types [device_code, refresh_token]`,
/// no response types, no redirect URIs, public client
/// authentication. Exactly one POST to the validated endpoint.
async fn register_device_client(
    http: &dyn HttpTransport,
    resolver: &HostResolver,
    metadata: &OAuthMetadata,
    cfg: &Value,
) -> Result<RegisteredClient, String> {
    let endpoint = metadata.registration_endpoint.as_deref().ok_or_else(|| {
        "Server has no registration endpoint; configure oauth.client_id \
         (and client_secret if required)"
            .to_owned()
    })?;
    let node = oauth_config_node(cfg);
    let client_name = node
        .get("client_name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .unwrap_or("Hermes Agent");
    let mut request = Map::new();
    request.insert(
        "client_name".to_owned(),
        Value::String(client_name.to_owned()),
    );
    request.insert(
        "grant_types".to_owned(),
        json!([DEVICE_GRANT_TYPE, "refresh_token"]),
    );
    request.insert("response_types".to_owned(), json!([]));
    request.insert(
        "token_endpoint_auth_method".to_owned(),
        Value::String("none".to_owned()),
    );
    request.insert(
        "application_type".to_owned(),
        Value::String("native".to_owned()),
    );
    if !metadata.scopes.is_empty() {
        request.insert("scope".to_owned(), Value::String(metadata.scopes.join(" ")));
    }
    let (status, bytes) = post_capped(
        http,
        resolver,
        endpoint,
        "Client registration",
        HttpBody::Json(Value::Object(request)),
    )
    .await?;
    if !(200..300).contains(&status) {
        return Err(format!("Client registration failed (HTTP {status})"));
    }
    let doc = parse_object(&bytes)
        .ok_or_else(|| "Client registration failed (invalid response)".to_owned())?;
    let client_id = doc_nonempty_string(&doc, "client_id")
        .ok_or_else(|| "Client registration failed (invalid response)".to_owned())?
        .trim()
        .to_owned();
    let client_secret = doc_nonempty_string(&doc, "client_secret")
        .map(|secret| SecretString::new(secret.to_owned().into_boxed_str()));
    Ok(RegisteredClient {
        client_id,
        client_secret,
        issuer: metadata.issuer.clone(),
    })
}

/// Inputs for one explicit device login (see
/// [`login_device_with`]).
pub(crate) struct DeviceLogin<'a> {
    pub http: Arc<dyn HttpTransport>,
    pub resolver: Arc<HostResolver>,
    pub profile: &'a Path,
    pub server_name: &'a str,
    pub cfg: &'a Value,
    pub resource_url: &'a str,
    pub bound_issuer: Option<&'a str>,
    pub on_user_code: &'a dyn Fn(&str, &str),
    pub sleep: &'a DeviceSleep,
    pub cancelled: &'a dyn Fn() -> bool,
}

/// Full explicit device login (upstream `login_device`):
/// discover (device endpoint required), bind the client
/// (explicit configured client paired with its issuer, else
/// one device-grant registration), request the device
/// authorization, hand only user code + verification URL to
/// `on_user_code`, poll, and store through D4b.
pub(crate) async fn login_device_with(login: DeviceLogin<'_>) -> Result<Value, String> {
    let DeviceLogin {
        http,
        resolver,
        profile,
        server_name,
        cfg,
        resource_url,
        bound_issuer,
        on_user_code,
        sleep,
        cancelled,
    } = login;
    let discovered =
        discover_oauth_full_with_resolver(http.as_ref(), resource_url, None, cfg, &*resolver)
            .await?;
    let metadata = discovered.metadata;
    let capabilities = discovered.capabilities;
    let Some(device_endpoint) = capabilities.device_authorization_endpoint.clone() else {
        return Err(DEVICE_UNSUPPORTED_MESSAGE.to_owned());
    };
    if !capabilities.grant_types_supported.is_empty()
        && !capabilities
            .grant_types_supported
            .iter()
            .any(|grant| grant == DEVICE_GRANT_TYPE)
    {
        return Err("Server does not advertise the device_code grant".to_owned());
    }
    // The redirect URI is unused here: an explicit binding
    // ignores it and a dynamic binding is replaced by the
    // device-grant registration below.
    let (client_id, client_secret) = match bind_client(&metadata, cfg, bound_issuer, "")? {
        ClientBinding::Explicit {
            client_id,
            client_secret,
            ..
        } => (client_id, client_secret),
        ClientBinding::Dynamic { .. } => {
            let registered =
                register_device_client(http.as_ref(), &*resolver, &metadata, cfg).await?;
            (registered.client_id, registered.client_secret)
        }
    };
    let authorization = request_device_authorization(
        http.as_ref(),
        &*resolver,
        &device_endpoint,
        &client_id,
        client_secret.as_ref(),
        &metadata.scopes,
        &metadata.resource,
    )
    .await?;
    on_user_code(&authorization.user_code, &authorization.verification_uri);
    let binding = ServerBinding::new(server_name.to_owned(), metadata, client_id, client_secret);
    let grant = poll_device_token(
        http.as_ref(),
        &*resolver,
        &binding,
        &authorization,
        sleep,
        cancelled,
    )
    .await?;
    let store = McpTokenStore::with_resolver(
        profile.to_path_buf(),
        Arc::clone(&http),
        Arc::clone(&resolver),
    );
    store
        .store(
            &binding,
            grant.access_token,
            grant.refresh_token,
            &grant.token_type,
            grant.expires_in,
            epoch_secs(),
        )
        .await?;
    Ok(json!({
        "server_name": server_name,
        "status": "approved",
    }))
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, VecDeque};
    use std::net::IpAddr;
    use std::path::PathBuf;
    use std::pin::Pin;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use hermes_media::transport::PinnedResolutions;
    use hermes_media::{HttpBody, HttpRequest, HttpResponse, HttpTransport};
    use serde_json::{Value, json};

    use super::{DeviceLogin, login_device_with};
    use crate::turn_factory::mcp_oauth::HostResolver;

    const RESOURCE: &str = "https://mcp.example.com/mcp";
    const PRM_URL: &str = "https://mcp.example.com/.well-known/oauth-protected-resource/mcp";
    const ISSUER: &str = "https://auth.example.com";
    const ASM_URL: &str = "https://auth.example.com/.well-known/oauth-authorization-server";
    const DEVICE_URL: &str = "https://auth.example.com/device";
    const TOKEN_URL: &str = "https://auth.example.com/token";
    const DEVICE_GRANT: &str = "urn:ietf:params:oauth:grant-type:device_code";
    const DEVICE_CODE: &str = "dev-secret-code";
    const USER_CODE: &str = "ABCD-1234";
    const VERIFICATION_URI: &str = "https://auth.example.com/device/verify";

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
            other => panic!("expected a form body, got {other:?}"),
        }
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

    fn form_fields(body: &str) -> HashMap<String, String> {
        body.split('&')
            .filter_map(|pair| pair.split_once('='))
            .map(|(k, v)| (percent_decode(k), percent_decode(v)))
            .collect()
    }

    struct ScriptedTransport {
        routes: HashMap<String, HttpResponse>,
        token_script: Mutex<VecDeque<HttpResponse>>,
        requests: Mutex<Vec<HttpRequest>>,
        token_bodies: Mutex<Vec<String>>,
    }

    impl ScriptedTransport {
        fn lookup(&self, req: &HttpRequest) -> hermes_media::Result<HttpResponse> {
            self.requests.lock().unwrap().push(req.clone());
            if req.url == TOKEN_URL {
                let body = form_body(req);
                self.token_bodies.lock().unwrap().push(body);
                let scripted = self.token_script.lock().unwrap().pop_front();
                return Ok(scripted
                    .unwrap_or_else(|| json_response(500, json!({"error": "unexpected_poll"}))));
            }
            Ok(self
                .routes
                .get(&req.url)
                .cloned()
                .unwrap_or_else(|| json_response(404, json!({"error": "not_found"}))))
        }

        fn requests_to(&self, url: &str) -> usize {
            self.requests
                .lock()
                .unwrap()
                .iter()
                .filter(|req| req.url == url)
                .count()
        }
    }

    #[async_trait::async_trait]
    impl HttpTransport for ScriptedTransport {
        async fn execute(&self, req: &HttpRequest) -> hermes_media::Result<HttpResponse> {
            self.lookup(req)
        }

        async fn execute_pinned(
            &self,
            req: &HttpRequest,
            _resolutions: PinnedResolutions,
        ) -> hermes_media::Result<HttpResponse> {
            self.lookup(req)
        }
    }

    fn fake_resolver() -> Arc<HostResolver> {
        Arc::new(|_host: String| {
            Box::pin(async move { Ok(vec!["93.184.216.34".parse::<IpAddr>().unwrap()]) })
        })
    }

    fn transport(
        advertise_device: bool,
        interval: u64,
        expires_in: u64,
        token_script: Vec<HttpResponse>,
    ) -> Arc<ScriptedTransport> {
        let mut asm = json!({
            "issuer": ISSUER,
            "authorization_endpoint": format!("{ISSUER}/authorize"),
            "token_endpoint": TOKEN_URL,
            "registration_endpoint": format!("{ISSUER}/register"),
            "scopes_supported": ["tools:read"],
            "grant_types_supported": [DEVICE_GRANT, "refresh_token"],
        });
        if advertise_device {
            asm["device_authorization_endpoint"] = json!(DEVICE_URL);
        }
        let mut routes = HashMap::new();
        routes.insert(
            PRM_URL.to_owned(),
            json_response(
                200,
                json!({
                    "resource": RESOURCE,
                    "authorization_servers": [ISSUER],
                    "scopes_supported": ["tools:read"],
                }),
            ),
        );
        routes.insert(ASM_URL.to_owned(), json_response(200, asm));
        routes.insert(
            DEVICE_URL.to_owned(),
            json_response(
                200,
                json!({
                    "device_code": DEVICE_CODE,
                    "user_code": USER_CODE,
                    "verification_uri": VERIFICATION_URI,
                    "interval": interval,
                    "expires_in": expires_in,
                }),
            ),
        );
        Arc::new(ScriptedTransport {
            routes,
            token_script: Mutex::new(token_script.into()),
            requests: Mutex::new(Vec::new()),
            token_bodies: Mutex::new(Vec::new()),
        })
    }

    fn explicit_cfg() -> Value {
        json!({"oauth": {"client_id": "test-client", "scopes": ["tools:read"]}})
    }

    fn token_records(profile: &std::path::Path) -> Vec<PathBuf> {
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

    struct Harness {
        sleeps: Arc<Mutex<Vec<Duration>>>,
        shown: Arc<Mutex<Vec<(String, String)>>>,
    }

    fn run_device(
        http: &Arc<ScriptedTransport>,
        profile: &std::path::Path,
    ) -> (
        Harness,
        impl std::future::Future<Output = Result<Value, String>>,
    ) {
        let sleeps = Arc::new(Mutex::new(Vec::new()));
        let shown = Arc::new(Mutex::new(Vec::new()));
        let sleeps_for_sleep = Arc::clone(&sleeps);
        let sleep = move |d: Duration| {
            let sleeps_for_sleep = Arc::clone(&sleeps_for_sleep);
            Box::pin(async move {
                sleeps_for_sleep.lock().unwrap().push(d);
            }) as Pin<Box<dyn std::future::Future<Output = ()> + Send>>
        };
        let shown_for_cb = Arc::clone(&shown);
        let on_user_code = move |user_code: &str, verification_uri: &str| {
            shown_for_cb
                .lock()
                .unwrap()
                .push((user_code.to_owned(), verification_uri.to_owned()));
        };
        let cancelled = || false;
        let http_dyn: Arc<dyn HttpTransport> = http.clone();
        let resolver = fake_resolver();
        let cfg = explicit_cfg();
        let profile = profile.to_path_buf();
        let fut = async move {
            login_device_with(DeviceLogin {
                http: http_dyn,
                resolver,
                profile: &profile,
                server_name: "fake",
                cfg: &cfg,
                resource_url: RESOURCE,
                bound_issuer: None,
                on_user_code: &on_user_code,
                sleep: &sleep,
                cancelled: &cancelled,
            })
            .await
        };
        (Harness { sleeps, shown }, fut)
    }

    #[tokio::test]
    async fn device_code_polls_pending_and_slow_down_then_succeeds() {
        let profile = tempfile::tempdir().expect("profile tempdir");
        let http = transport(
            true,
            2,
            300,
            vec![
                json_response(400, json!({"error": "authorization_pending"})),
                json_response(400, json!({"error": "slow_down"})),
                json_response(
                    200,
                    json!({
                        "access_token": "dev-access-1",
                        "refresh_token": "dev-refresh-1",
                        "token_type": "Bearer",
                        "expires_in": 3600,
                    }),
                ),
            ],
        );
        let (harness, fut) = run_device(&http, profile.path());
        let result = fut.await.expect("device login succeeds");
        assert_eq!(result["status"], json!("approved"), "{result}");
        assert_eq!(result["server_name"], json!("fake"));

        // Consent surface saw only the user code and verification URL.
        assert_eq!(
            *harness.shown.lock().unwrap(),
            [(USER_CODE.to_owned(), VERIFICATION_URI.to_owned())]
        );
        assert!(
            !result.to_string().contains(DEVICE_CODE),
            "result must not carry the device_code: {result}"
        );
        assert!(
            !result.to_string().contains("dev-access-1"),
            "result must not carry token text: {result}"
        );

        // Poll cadence: provided interval, +5s after slow_down.
        assert_eq!(
            *harness.sleeps.lock().unwrap(),
            [
                Duration::from_secs(2),
                Duration::from_secs(2),
                Duration::from_secs(7)
            ]
        );

        // Device authorization POST carried client_id, scope, resource.
        let device_requests: Vec<String> = http
            .requests
            .lock()
            .unwrap()
            .iter()
            .filter(|req| req.url == DEVICE_URL)
            .map(form_body)
            .collect();
        assert_eq!(device_requests.len(), 1);
        let device_fields = form_fields(&device_requests[0]);
        assert_eq!(
            device_fields.get("client_id").map(String::as_str),
            Some("test-client")
        );
        assert_eq!(
            device_fields.get("scope").map(String::as_str),
            Some("tools:read")
        );
        assert_eq!(
            device_fields.get("resource").map(String::as_str),
            Some(RESOURCE)
        );

        // Token polls used the device grant and kept device_code on the wire only.
        let token_bodies = http.token_bodies.lock().unwrap();
        assert_eq!(token_bodies.len(), 3);
        for body in token_bodies.iter() {
            let fields = form_fields(body);
            assert_eq!(
                fields.get("grant_type").map(String::as_str),
                Some(DEVICE_GRANT)
            );
            assert_eq!(
                fields.get("device_code").map(String::as_str),
                Some(DEVICE_CODE)
            );
            assert_eq!(
                fields.get("client_id").map(String::as_str),
                Some("test-client")
            );
            assert_eq!(fields.get("resource").map(String::as_str), Some(RESOURCE));
        }

        // Stored through D4b under the profile.
        let records = token_records(profile.path());
        assert_eq!(records.len(), 1, "one bound token record: {records:?}");
        let record: Value =
            serde_json::from_str(&std::fs::read_to_string(&records[0]).unwrap()).unwrap();
        assert_eq!(record["access_token"], json!("dev-access-1"));
        assert_eq!(record["hermes_issuer"], json!(ISSUER));
        assert_eq!(record["hermes_resource"], json!(RESOURCE));
        assert_eq!(record["hermes_client_id"], json!("test-client"));
    }

    #[tokio::test]
    async fn device_code_expiration_and_denial_stop_polling() {
        // Expiry by deadline: interval 5s against a 6s lifetime allows one poll.
        let profile = tempfile::tempdir().expect("profile tempdir");
        let http = transport(
            true,
            5,
            6,
            vec![json_response(
                400,
                json!({"error": "authorization_pending"}),
            )],
        );
        let (_harness, fut) = run_device(&http, profile.path());
        let err = fut.await.expect_err("deadline expiry must fail");
        assert!(err.contains("expired"), "{err}");
        assert_eq!(http.token_bodies.lock().unwrap().len(), 1);
        assert!(token_records(profile.path()).is_empty());

        // expired_token from the token endpoint also stops polling.
        let profile = tempfile::tempdir().expect("profile tempdir");
        let http = transport(
            true,
            1,
            300,
            vec![json_response(400, json!({"error": "expired_token"}))],
        );
        let (_harness, fut) = run_device(&http, profile.path());
        let err = fut.await.expect_err("expired_token must fail");
        assert!(err.contains("expired_token"), "{err}");
        assert_eq!(http.token_bodies.lock().unwrap().len(), 1);
        assert!(token_records(profile.path()).is_empty());

        // Denial stops polling and stores nothing.
        let profile = tempfile::tempdir().expect("profile tempdir");
        let http = transport(
            true,
            1,
            300,
            vec![json_response(400, json!({"error": "access_denied"}))],
        );
        let (_harness, fut) = run_device(&http, profile.path());
        let err = fut.await.expect_err("denial must fail");
        assert!(err.contains("access_denied"), "{err}");
        assert_eq!(http.token_bodies.lock().unwrap().len(), 1);
        assert!(token_records(profile.path()).is_empty());
    }

    #[tokio::test]
    async fn device_code_unsupported_without_advertised_endpoint() {
        let profile = tempfile::tempdir().expect("profile tempdir");
        let http = transport(false, 1, 300, vec![]);
        let (_harness, fut) = run_device(&http, profile.path());
        let err = fut.await.expect_err("missing device endpoint must fail");
        assert_eq!(
            err,
            "Server does not advertise device authorization; use --flow browser if supported"
        );
        assert_eq!(http.requests_to(DEVICE_URL), 0, "no device POST");
        assert!(http.token_bodies.lock().unwrap().is_empty(), "no polling");
    }
}
