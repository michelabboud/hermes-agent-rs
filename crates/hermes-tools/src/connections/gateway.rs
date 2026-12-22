//! Hosted connector gateway and portal wire client (plan 08 C2).
//!
//! [`ConnectorGateway`] speaks the two hosted origins directly: the
//! connector gateway (`/v1/connectors/...`) for toolkit listing and
//! connection mints, and the Nous portal
//! (`/api/v1/connectors/...`) for account inventory and renames.
//! Origins are validated and pinned at construction, every call
//! carries the bearer token, and the transport must not follow
//! redirects: any 3xx is an error. Responses are size-capped (2 MiB)
//! and each request has its own timeout; failures carry
//! status-only diagnostics — never request or response bodies or
//! headers. Mutations are never retried, including on timeout.

use std::sync::Arc;
use std::time::Duration;

use hermes_media::{HttpBody, HttpRequest, HttpResponse, HttpTransport};
use serde_json::{Value, json};

/// Response body cap per request: 2 MiB, enforced by the transport's
/// streaming read where supported.
const MAX_BODY_BYTES: usize = 2 * 1024 * 1024;
/// Per-request timeout (upstream `DEFAULT_TIMEOUT_SECONDS`); the
/// connector list applies it per page.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Page size for the connector list (upstream `list_connectors`).
const LIST_PAGE_LIMIT: usize = 50;
/// Maximum list pages per call; a still-open cursor after this fails
/// the call (upstream raises the same message).
const MAX_LIST_PAGES: usize = 20;
/// The six gateway account statuses (upstream `ConnectionStatus` in
/// `gateway/wire.py`); anything else is a contract break.
const CONNECTION_STATUSES: [&str; 6] = [
    "pending", "active", "failed", "expired", "revoked", "inactive",
];
/// Mint result states (upstream `ConnectorConnectionResult.status`).
const MINT_STATUSES: [&str; 3] = ["active", "initiated", "failed"];

/// Wire client for the hosted connector gateway and portal.
///
/// Built only through [`ConnectorGateway::new`], which validates and
/// pins both origins; every URL below is joined onto one of them, so
/// requests cannot leave the two configured destinations. The bearer
/// token travels only on calls this client builds. There is
/// deliberately no `Debug` impl: a derived one would print the
/// bearer.
pub struct ConnectorGateway {
    http: Arc<dyn HttpTransport>,
    gateway_origin: String,
    portal_origin: String,
    bearer: String,
    #[cfg(test)]
    request_timeout: Duration,
}

impl ConnectorGateway {
    /// Build a client pinned to `gateway_origin` and `portal_origin`.
    ///
    /// Both origins must be HTTPS URLs with a host and no userinfo,
    /// query or fragment; plain HTTP is accepted for loopback test
    /// hosts only. A path prefix on either origin is kept once by
    /// the join rule below. The bearer token must be non-empty.
    pub fn new(
        http: Arc<dyn HttpTransport>,
        gateway_origin: String,
        portal_origin: String,
        bearer: String,
    ) -> Result<Self, String> {
        let gateway_origin = parse_origin(&gateway_origin, "gateway")?;
        let portal_origin = parse_origin(&portal_origin, "portal")?;
        if bearer.trim().is_empty() {
            return Err("connector gateway bearer token is missing".to_string());
        }
        Ok(Self {
            http,
            gateway_origin,
            portal_origin,
            bearer,
            #[cfg(test)]
            request_timeout: REQUEST_TIMEOUT,
        })
    }

    /// Every toolkit of the session, aggregated across list pages.
    ///
    /// Ports upstream `list_connectors`: GETs
    /// `v1/connectors?limit=50`, following `nextCursor` for at most
    /// 20 pages, and returns the concatenated items as an array.
    pub async fn list(&self) -> Result<Value, String> {
        let mut items: Vec<Value> = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_LIST_PAGES {
            let mut path = format!("v1/connectors?limit={LIST_PAGE_LIMIT}");
            if let Some(cursor) = &cursor {
                path.push_str("&cursor=");
                path.push_str(&percent_encode(cursor));
            }
            let response = self
                .send_raw("GET", &self.gateway_origin, &path, None, "connector list")
                .await?;
            let raw = Self::check_ok(&response, "connector list")?;
            let page = Self::parse_object(raw, "connector list")?;
            let page_items = page.get("items").and_then(Value::as_array).ok_or_else(|| {
                "invalid connector list response: items is not an array".to_string()
            })?;
            for item in page_items {
                validate_list_item(item)?;
                items.push(item.clone());
            }
            match page.get("nextCursor") {
                None | Some(Value::Null) => return Ok(Value::Array(items)),
                Some(Value::String(next)) if next.is_empty() => {
                    return Ok(Value::Array(items));
                }
                Some(Value::String(next)) => cursor = Some(next.clone()),
                Some(_) => {
                    return Err(
                        "invalid connector list response: nextCursor is not a string".to_string(),
                    );
                }
            }
        }
        Err("connector list pagination incomplete".to_string())
    }

    /// Every portal account of the session as an array.
    ///
    /// Ports upstream `PortalConnectorClient.list_accounts`: GETs
    /// `api/v1/connectors/accounts` and returns the validated
    /// `accounts` array.
    pub async fn accounts(&self) -> Result<Value, String> {
        let response = self
            .send_raw(
                "GET",
                &self.portal_origin,
                "api/v1/connectors/accounts",
                None,
                "portal accounts",
            )
            .await?;
        let raw = Self::check_ok(&response, "portal accounts")?;
        let inventory = Self::parse_object(raw, "portal accounts")?;
        let accounts = inventory
            .get("accounts")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                "invalid portal accounts response: accounts is not an array".to_string()
            })?;
        for account in accounts {
            validate_account(account, "portal accounts")?;
        }
        Ok(Value::Array(accounts.clone()))
    }

    /// Mint (or repair, with `reinitiate`) connector authorizations.
    ///
    /// Ports upstream `ConnectorClient.connections`: POSTs
    /// `v1/connectors/connections` with `connectors`, `reinitiate`,
    /// an optional `alias` or `connectionId`, and
    /// `initiator: "agent_tool"`, and returns the validated
    /// `results`/`summary` envelope. Never retried, including on
    /// timeout: the gateway cannot deduplicate authorization
    /// starts.
    pub async fn mint(&self, body: Value) -> Result<Value, String> {
        let mut body = body;
        let obj = body
            .as_object_mut()
            .ok_or_else(|| "connector connections body must be an object".to_string())?;
        match obj.get("connectors") {
            Some(Value::Array(connectors)) if connectors.iter().all(Value::is_string) => {}
            _ => {
                return Err(
                    "connector connections body needs 'connectors': [<slug>, ...]".to_string(),
                );
            }
        }
        if let Some(reinitiate) = obj.get("reinitiate")
            && !reinitiate.is_boolean()
        {
            return Err(
                "connector connections body field 'reinitiate' must be a boolean".to_string(),
            );
        }
        // This client is the agent tool, so its initiator attribution
        // is fixed: a caller-supplied value never reaches the wire.
        obj.insert(
            "initiator".to_string(),
            Value::String("agent_tool".to_string()),
        );
        let response = self
            .send_raw(
                "POST",
                &self.gateway_origin,
                "v1/connectors/connections",
                Some(body),
                "connector connections",
            )
            .await?;
        let raw = Self::check_ok(&response, "connector connections")?;
        let envelope = Self::parse_object(raw, "connector connections")?;
        validate_connections_envelope(&envelope)?;
        Ok(envelope)
    }

    /// Rename one portal account, returning the updated account.
    ///
    /// Ports upstream `PortalConnectorClient.rename_account`:
    /// PATCHes `api/v1/connectors/accounts/{connectionId}` with
    /// `{"alias": ...}`. A missing account and an alias conflict
    /// keep distinct machine-readable messages for C3. Never
    /// retried, including on timeout.
    pub async fn rename(&self, id: &str, alias: &str) -> Result<Value, String> {
        if id.is_empty() {
            return Err("portal rename needs a non-empty connection id".to_string());
        }
        if alias.is_empty() {
            return Err("portal rename needs a non-empty alias".to_string());
        }
        let path = format!("api/v1/connectors/accounts/{}", percent_encode(id));
        let response = self
            .send_raw(
                "PATCH",
                &self.portal_origin,
                &path,
                Some(json!({"alias": alias})),
                "portal rename",
            )
            .await?;
        // Distinct machine-readable outcomes for C3: a missing
        // account versus an alias another account already holds.
        let status = response.status;
        match status {
            404 => {
                return Err(format!(
                    "portal rename: connector account not found (HTTP {status})"
                ));
            }
            409 => {
                return Err(format!(
                    "portal rename: connector account alias conflict (HTTP {status})"
                ));
            }
            _ => {}
        }
        let raw = Self::check_ok(&response, "portal rename")?;
        let account = Self::parse_object(raw, "portal rename")?;
        validate_account(&account, "portal rename")?;
        Ok(account)
    }

    #[cfg(test)]
    fn set_request_timeout(&mut self, timeout: Duration) {
        self.request_timeout = timeout;
    }

    #[cfg(test)]
    fn timeout(&self) -> Duration {
        self.request_timeout
    }

    #[cfg(not(test))]
    fn timeout(&self) -> Duration {
        REQUEST_TIMEOUT
    }
}

impl ConnectorGateway {
    /// One HTTP round trip with no retry: per-request timeout,
    /// capped body, and static failure classes. The URL is joined
    /// onto a pinned origin below, so the bearer never leaves the
    /// two configured destinations.
    async fn send_raw(
        &self,
        method: &str,
        origin: &str,
        path: &str,
        body: Option<Value>,
        what: &str,
    ) -> Result<HttpResponse, String> {
        let url = join_origin(origin, path);
        if !url.starts_with(origin) {
            return Err(format!(
                "{what} refused: destination left the pinned origin"
            ));
        }
        let request = HttpRequest {
            method: method.to_string(),
            url,
            headers: self.auth_headers(body.is_some()),
            body: body.map_or(HttpBody::Empty, HttpBody::Json),
        };
        match tokio::time::timeout(
            self.timeout(),
            self.http.execute_limited(&request, MAX_BODY_BYTES),
        )
        .await
        {
            Err(_) => Err(format!("{what} timed out")),
            Ok(Err(_)) => Err(format!("{what} failed: transport error")),
            Ok(Ok(response)) => Ok(response),
        }
    }

    /// Headers for one client-built call: the bearer plus JSON
    /// framing, never anything caller-supplied.
    fn auth_headers(&self, with_json_body: bool) -> Vec<(String, String)> {
        let bearer = &self.bearer;
        let mut headers = vec![
            ("accept".to_string(), "application/json".to_string()),
            ("authorization".to_string(), format!("Bearer {bearer}")),
        ];
        if with_json_body {
            headers.push(("content-type".to_string(), "application/json".to_string()));
        }
        headers
    }

    /// Accept a 2xx body; every other status is a status-only error.
    /// Redirects are refused, never followed: the caller revalidates
    /// nothing and the bearer stays on the pinned origin.
    fn check_ok<'a>(response: &'a HttpResponse, what: &str) -> Result<&'a [u8], String> {
        let status = response.status;
        match status {
            200..=299 => Ok(&response.body),
            300..=399 => Err(format!("{what} refused redirect with HTTP {status}")),
            _ => Err(format!("{what} failed with HTTP {status}")),
        }
    }

    /// Parse a 2xx body as a JSON object without echoing any bytes.
    fn parse_object(raw: &[u8], what: &str) -> Result<Value, String> {
        let value: Value = serde_json::from_slice(raw)
            .map_err(|_| format!("invalid {what} response: body is not JSON"))?;
        if !value.is_object() {
            return Err(format!("invalid {what} response: body is not an object"));
        }
        Ok(value)
    }
}

/// Validate one configured origin, returning its normalized
/// `scheme://authority[/prefix]` form with no trailing slash.
/// HTTPS is required; plain HTTP is accepted for loopback test
/// hosts only. The host is required; userinfo, queries and
/// fragments are refused.
fn parse_origin(origin: &str, which: &str) -> Result<String, String> {
    let origin = origin.trim();
    let (scheme, rest) = origin
        .split_once("://")
        .ok_or_else(|| format!("connector {which} origin must be an https URL"))?;
    if scheme != "https" && scheme != "http" {
        return Err(format!(
            "connector {which} origin must use https (got {scheme:?}://)"
        ));
    }
    if origin.chars().any(|c| c.is_whitespace()) {
        return Err(format!(
            "connector {which} origin must not contain whitespace"
        ));
    }
    if rest.contains(['?', '#']) {
        return Err(format!(
            "connector {which} origin must not carry a query or fragment"
        ));
    }
    let authority_len = rest.find('/').unwrap_or(rest.len());
    let (authority, prefix) = rest.split_at(authority_len);
    if authority.is_empty() {
        return Err(format!("connector {which} origin has no host"));
    }
    if authority.contains('@') {
        return Err(format!(
            "connector {which} origin must not contain userinfo"
        ));
    }
    let host =
        host_of(authority).ok_or_else(|| format!("connector {which} origin host is malformed"))?;
    if host.is_empty() {
        return Err(format!("connector {which} origin has no host"));
    }
    if scheme == "http" && !is_loopback_host(&host) {
        return Err(format!(
            "connector {which} origin must use https \
             (http is accepted for loopback test hosts only)"
        ));
    }
    Ok(format!(
        "{scheme}://{authority}{}",
        prefix.trim_end_matches('/')
    ))
}

/// Split an authority into its lowercased host, validating an
/// optional `:port` suffix and bracketed IPv6.
fn host_of(authority: &str) -> Option<String> {
    if let Some(bracketed) = authority.strip_prefix('[') {
        let (inside, rest) = bracketed.split_once(']')?;
        if inside.is_empty() || inside.chars().any(|c| c.is_whitespace()) {
            return None;
        }
        match rest.strip_prefix(':') {
            None if rest.is_empty() => {}
            Some(port) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => {}
            _ => return None,
        }
        return Some(inside.to_lowercase());
    }
    let host = match authority.rsplit_once(':') {
        Some((host, port)) => {
            if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            host
        }
        None => authority,
    };
    if host.is_empty() || host.contains(':') || host.chars().any(|c| c.is_whitespace()) {
        return None;
    }
    Some(host.to_lowercase())
}

/// Whether a lowercased host is loopback: `localhost`, a
/// `*.localhost` name, or a loopback IP literal.
fn is_loopback_host(host: &str) -> bool {
    if host == "localhost" || host.ends_with(".localhost") {
        return true;
    }
    host.parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

/// Join a normalized origin with a route path, keeping one origin
/// path prefix exactly once (upstream `ConnectorClient._request`).
fn join_origin(origin: &str, path: &str) -> String {
    format!(
        "{}/{}",
        origin.trim_end_matches('/'),
        path.trim_start_matches('/')
    )
}

/// Percent-encode one path segment or query value: RFC 3986
/// unreserved bytes pass through, every other byte becomes
/// uppercase `%XX` (matching Python's `urllib.parse.quote`, so a
/// cursor `+` or space can never be misread as a separator).
fn percent_encode(raw: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(raw.len());
    for byte in raw.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(*byte as char);
        } else {
            out.push('%');
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0xF) as usize] as char);
        }
    }
    out
}

/// Validate one list item: a connector slug is required, and a
/// present `connectionStatus` must be one of the six gateway
/// states. Added gateway fields are tolerated.
fn validate_list_item(item: &Value) -> Result<(), String> {
    if !nonempty_str(item, "connector") {
        return Err("invalid connector list response: an item has no connector slug".to_string());
    }
    if let Some(status) = item.get("connectionStatus")
        && !status.is_null()
        && !status
            .as_str()
            .is_some_and(|name| CONNECTION_STATUSES.contains(&name))
    {
        return Err(
            "invalid connector list response: an item has an unknown connectionStatus".to_string(),
        );
    }
    Ok(())
}

/// Validate the mint envelope: every result names a connector slug
/// and one of the three mint states, and the summary is an object
/// whose counters stay counts.
fn validate_connections_envelope(envelope: &Value) -> Result<(), String> {
    let results = envelope
        .get("results")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            "invalid connector connections response: results is not an array".to_string()
        })?;
    for result in results {
        if !nonempty_str(result, "connector") {
            return Err(
                "invalid connector connections response: a result has no connector slug"
                    .to_string(),
            );
        }
        if !result
            .get("status")
            .and_then(Value::as_str)
            .is_some_and(|name| MINT_STATUSES.contains(&name))
        {
            return Err(
                "invalid connector connections response: a result has an unknown status"
                    .to_string(),
            );
        }
    }
    let summary = envelope
        .get("summary")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            "invalid connector connections response: summary is not an object".to_string()
        })?;
    for key in ["total", "active", "initiated", "failed"] {
        if let Some(count) = summary.get(key)
            && !count.is_u64()
        {
            return Err(format!(
                "invalid connector connections response: summary field {key:?} is not a count"
            ));
        }
    }
    Ok(())
}

/// Validate one account against the upstream `ConnectorAccount` wire
/// shape: identity, slug, one of the six statuses, label, active
/// flag and timestamps. Added gateway fields are tolerated.
fn validate_account(account: &Value, what: &str) -> Result<(), String> {
    let invalid = |detail: &str| format!("invalid {what} response: {detail}");
    for key in ["connectionId", "connector", "label"] {
        if !nonempty_str(account, key) {
            return Err(invalid(&format!("an account has no {key}")));
        }
    }
    if !account
        .get("status")
        .and_then(Value::as_str)
        .is_some_and(|name| CONNECTION_STATUSES.contains(&name))
    {
        return Err(invalid("an account has an unknown status"));
    }
    if !account.get("active").is_some_and(Value::is_boolean) {
        return Err(invalid("an account has no active flag"));
    }
    for key in ["createdAt", "updatedAt"] {
        if !account.get(key).is_some_and(Value::is_string) {
            return Err(invalid(&format!("an account has no {key}")));
        }
    }
    Ok(())
}

/// Whether `key` holds a non-empty string on a JSON object.
fn nonempty_str(value: &Value, key: &str) -> bool {
    value
        .get(key)
        .and_then(Value::as_str)
        .is_some_and(|text| !text.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_media::{MediaError, Result as MediaResult};
    use std::collections::VecDeque;
    use std::sync::Mutex;

    /// Recording fake transport with queued answers. Like a
    /// policy-`none` transport it never follows redirects: a 3xx is
    /// returned to the caller as the response it is.
    struct FakeHttp {
        requests: Mutex<Vec<HttpRequest>>,
        queued: Mutex<VecDeque<Result<HttpResponse, MediaError>>>,
    }

    impl FakeHttp {
        fn new(queued: Vec<Result<HttpResponse, MediaError>>) -> Arc<Self> {
            Arc::new(Self {
                requests: Mutex::new(Vec::new()),
                queued: Mutex::new(queued.into()),
            })
        }

        fn ok(status: u16, body: Value) -> Result<HttpResponse, MediaError> {
            Ok(HttpResponse {
                status,
                headers: vec![("content-type".into(), "application/json".into())],
                body: serde_json::to_vec(&body).unwrap(),
            })
        }

        fn requests(&self) -> Vec<HttpRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    #[async_trait::async_trait]
    impl HttpTransport for FakeHttp {
        async fn execute(&self, req: &HttpRequest) -> MediaResult<HttpResponse> {
            self.requests.lock().unwrap().push(req.clone());
            self.queued.lock().unwrap().pop_front().unwrap_or_else(|| {
                Err(MediaError::Transport {
                    provider: "fake-http".into(),
                    detail: "no queued response".into(),
                })
            })
        }
    }

    /// A transport that answers only after `delay`, to prove the
    /// client times out (and does not retry) without waiting 30 s.
    struct SlowFake {
        requests: Mutex<Vec<HttpRequest>>,
        delay: Duration,
    }

    #[async_trait::async_trait]
    impl HttpTransport for SlowFake {
        async fn execute(&self, req: &HttpRequest) -> MediaResult<HttpResponse> {
            self.requests.lock().unwrap().push(req.clone());
            tokio::time::sleep(self.delay).await;
            Ok(HttpResponse {
                status: 200,
                headers: Vec::new(),
                body: br#"{"results":[],"summary":{}}"#.to_vec(),
            })
        }
    }

    fn gateway_with(fake: Arc<dyn HttpTransport>) -> ConnectorGateway {
        ConnectorGateway::new(
            fake,
            "https://gateway.example.test".to_string(),
            "https://portal.example.test".to_string(),
            "test-bearer".to_string(),
        )
        .expect("test origins parse")
    }

    fn auth_of(req: &HttpRequest) -> Option<&str> {
        req.headers
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("authorization"))
            .map(|(_, value)| value.as_str())
    }

    fn json_body_of(req: &HttpRequest) -> &Value {
        match &req.body {
            HttpBody::Json(body) => body,
            other => panic!("expected a JSON body, got {other:?}"),
        }
    }

    fn list_item(connector: &str) -> Value {
        json!({"connector": connector, "enabled": true, "connected": false})
    }

    fn account(connection_id: &str) -> Value {
        json!({
            "connectionId": connection_id,
            "connector": "gmail",
            "status": "active",
            "label": "Work Gmail",
            "alias": null,
            "active": true,
            "createdAt": "2026-01-01T00:00:00Z",
            "updatedAt": "2026-01-02T00:00:00Z",
        })
    }

    #[tokio::test]
    async fn connector_list_uses_cursors_and_twenty_page_limit() {
        // Two pages aggregate, and the cursor travels as one
        // query-encoded value.
        let fake = FakeHttp::new(vec![
            FakeHttp::ok(
                200,
                json!({"items": [list_item("gmail")], "nextCursor": "a/b?c=d&e=f f"}),
            ),
            FakeHttp::ok(
                200,
                json!({"items": [list_item("notion")], "nextCursor": null}),
            ),
        ]);
        let gateway = gateway_with(fake.clone());
        let listed = gateway.list().await.expect("two pages aggregate");
        assert_eq!(
            listed,
            Value::Array(vec![list_item("gmail"), list_item("notion")])
        );
        let requests = fake.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[0].url,
            "https://gateway.example.test/v1/connectors?limit=50"
        );
        assert_eq!(requests[0].method, "GET");
        assert_eq!(
            requests[1].url,
            "https://gateway.example.test/v1/connectors?limit=50&cursor=a%2Fb%3Fc%3Dd%26e%3Df%20f"
        );
        assert_eq!(auth_of(&requests[0]), Some("Bearer test-bearer"));
        assert_eq!(auth_of(&requests[1]), Some("Bearer test-bearer"));

        // A redirect to another host is an error with no follow-up
        // request, and the Location header never reaches the error.
        let redirect = HttpResponse {
            status: 307,
            headers: vec![(
                "location".into(),
                "https://evil.example.test/v1/connectors".into(),
            )],
            body: Vec::new(),
        };
        let fake = FakeHttp::new(vec![Ok(redirect)]);
        let gateway = gateway_with(fake.clone());
        let err = gateway.list().await.expect_err("307 must fail");
        assert!(err.contains("307"), "{err}");
        assert!(err.contains("redirect"), "{err}");
        assert!(
            !err.contains("evil.example.test"),
            "Location header leaked: {err}"
        );
        assert_eq!(fake.requests().len(), 1);

        // Twenty open pages exhaust the walk: the call fails rather
        // than paging forever.
        let pages: Vec<Result<HttpResponse, MediaError>> = (0..MAX_LIST_PAGES)
            .map(|_| FakeHttp::ok(200, json!({"items": [], "nextCursor": "more"})))
            .collect();
        let fake = FakeHttp::new(pages);
        let gateway = gateway_with(fake.clone());
        let err = gateway.list().await.expect_err("open cursor must fail");
        assert_eq!(err, "connector list pagination incomplete");
        assert_eq!(fake.requests().len(), 20);
    }

    #[tokio::test]
    async fn connector_mint_never_retries() {
        // A 503 mint is one request and one error; the call already
        // carried initiator agent_tool.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            503,
            json!({"error": {"code": "GATEWAY_ERROR", "message": "down"}}),
        )]);
        let gateway = gateway_with(fake.clone());
        let err = gateway
            .mint(json!({"connectors": ["gmail"], "reinitiate": false}))
            .await
            .expect_err("503 mint must fail");
        assert!(err.contains("503"), "{err}");
        assert!(!err.contains("down"), "response body leaked: {err}");
        let requests = fake.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].method, "POST");
        assert_eq!(
            requests[0].url,
            "https://gateway.example.test/v1/connectors/connections"
        );
        assert_eq!(auth_of(&requests[0]), Some("Bearer test-bearer"));
        let sent = json_body_of(&requests[0]);
        assert_eq!(sent["connectors"], json!(["gmail"]));
        assert_eq!(sent["reinitiate"], json!(false));
        assert_eq!(sent["initiator"], json!("agent_tool"));

        // A transport failure is not retried either.
        let fake = FakeHttp::new(vec![Err(MediaError::Transport {
            provider: "fake-http".into(),
            detail: "connection reset".into(),
        })]);
        let gateway = gateway_with(fake.clone());
        gateway
            .mint(json!({"connectors": ["gmail"]}))
            .await
            .expect_err("transport failure must fail");
        assert_eq!(fake.requests().len(), 1);

        // A timeout is not retried either: one slow attempt, one error.
        let slow = Arc::new(SlowFake {
            requests: Mutex::new(Vec::new()),
            delay: Duration::from_millis(200),
        });
        let mut gateway = gateway_with(slow.clone());
        gateway.set_request_timeout(Duration::from_millis(5));
        let err = gateway
            .mint(json!({"connectors": ["gmail"]}))
            .await
            .expect_err("timeout must fail");
        assert!(err.contains("timed out"), "{err}");
        assert_eq!(slow.requests.lock().unwrap().len(), 1);

        // A caller-supplied initiator never reaches the wire: this
        // client is the agent tool.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            200,
            json!({
                "results": [{"connector": "gmail", "status": "initiated"}],
                "summary": {"total": 1, "active": 0, "initiated": 1, "failed": 0},
            }),
        )]);
        let gateway = gateway_with(fake.clone());
        let minted = gateway
            .mint(json!({"connectors": ["gmail"], "initiator": "portal"}))
            .await
            .expect("mint validates and returns the envelope");
        assert_eq!(minted["summary"]["initiated"], json!(1));
        assert_eq!(minted["results"][0]["status"], json!("initiated"));
        let requests = fake.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(json_body_of(&requests[0])["initiator"], json!("agent_tool"));
    }

    #[tokio::test]
    async fn connector_account_path_is_encoded_once() {
        // The account id is one path segment: its slash is encoded
        // exactly once, never double-encoded or left raw.
        let fake = FakeHttp::new(vec![FakeHttp::ok(200, account("conn/abc"))]);
        let gateway = gateway_with(fake.clone());
        let renamed = gateway
            .rename("conn/abc", "work")
            .await
            .expect("rename returns the account");
        assert_eq!(renamed["connectionId"], json!("conn/abc"));
        let requests = fake.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].method, "PATCH");
        assert_eq!(
            requests[0].url,
            "https://portal.example.test/api/v1/connectors/accounts/conn%2Fabc"
        );
        assert!(
            !requests[0].url.contains("%252F"),
            "double-encoded: {}",
            requests[0].url
        );
        assert_eq!(auth_of(&requests[0]), Some("Bearer test-bearer"));
        assert_eq!(json_body_of(&requests[0]), &json!({"alias": "work"}));

        // The accounts inventory is a plain GET returning the array.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            200,
            json!({"accounts": [account("one"), account("two")]}),
        )]);
        let gateway = gateway_with(fake.clone());
        let accounts = gateway
            .accounts()
            .await
            .expect("accounts returns the array");
        assert_eq!(accounts.as_array().unwrap().len(), 2);
        let requests = fake.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].method, "GET");
        assert_eq!(
            requests[0].url,
            "https://portal.example.test/api/v1/connectors/accounts"
        );
        assert_eq!(auth_of(&requests[0]), Some("Bearer test-bearer"));
    }

    #[tokio::test]
    async fn connector_origin_validation() {
        let fake = FakeHttp::new(vec![]);
        let http: Arc<dyn HttpTransport> = fake;
        let portal = "https://portal.example.test".to_string();
        let gateway = "https://gateway.example.test".to_string();
        let bearer = "test-bearer".to_string();

        // Plain HTTP to a non-loopback host is refused, as are
        // missing schemes, userinfo, queries, fragments and hosts.
        for bad in [
            "http://gateway.example.test",
            "gateway.example.test",
            "ftp://gateway.example.test",
            "https://user@gateway.example.test",
            "https://user:pass@gateway.example.test:443/x",
            "https://gateway.example.test/?x=1",
            "https://gateway.example.test/#frag",
            "https://",
            "https:// ",
            "",
        ] {
            assert!(
                ConnectorGateway::new(
                    http.clone(),
                    bad.to_string(),
                    portal.clone(),
                    bearer.clone()
                )
                .is_err(),
                "gateway origin {bad:?} must fail"
            );
        }
        // The portal origin is held to the same rule.
        assert!(
            ConnectorGateway::new(
                http.clone(),
                gateway.clone(),
                "http://portal.example.test".to_string(),
                bearer.clone(),
            )
            .is_err(),
            "portal http must fail"
        );
        // The bearer must be present: an empty token fails fast.
        assert!(
            ConnectorGateway::new(
                http.clone(),
                gateway.clone(),
                portal.clone(),
                "  ".to_string()
            )
            .is_err(),
            "blank bearer must fail"
        );

        // Loopback HTTP exists for tests, brackets included.
        for good in [
            "http://127.0.0.1:9",
            "http://localhost:9",
            "http://[::1]:9",
            "https://gateway.example.test",
            "https://gateway.example.test:8443/deep/prefix/",
        ] {
            assert!(
                ConnectorGateway::new(
                    http.clone(),
                    good.to_string(),
                    portal.clone(),
                    bearer.clone(),
                )
                .is_ok(),
                "gateway origin {good:?} must parse"
            );
        }
    }

    #[tokio::test]
    async fn connector_prefix_join_and_response_cap() {
        // A path prefix on either origin is kept exactly once.
        let fake = FakeHttp::new(vec![
            FakeHttp::ok(200, json!({"items": [], "nextCursor": null})),
            FakeHttp::ok(200, json!({"accounts": []})),
        ]);
        let prefixed = ConnectorGateway::new(
            fake.clone(),
            "https://gateway.example.test/deep/prefix/".to_string(),
            "https://portal.example.test/base".to_string(),
            "test-bearer".to_string(),
        )
        .expect("prefixed origins parse");
        prefixed.list().await.expect("prefixed list works");
        prefixed.accounts().await.expect("prefixed accounts work");
        let requests = fake.requests();
        assert_eq!(
            requests[0].url,
            "https://gateway.example.test/deep/prefix/v1/connectors?limit=50"
        );
        assert_eq!(
            requests[1].url,
            "https://portal.example.test/base/api/v1/connectors/accounts"
        );

        // A body over the 2 MiB cap never reaches the caller.
        let big = FakeHttp::new(vec![Ok(HttpResponse {
            status: 200,
            headers: Vec::new(),
            body: vec![b'x'; 2 * 1024 * 1024 + 1],
        })]);
        let gateway = gateway_with(big.clone());
        gateway
            .accounts()
            .await
            .expect_err("oversize body must fail");
        assert_eq!(big.requests().len(), 1);
    }

    #[tokio::test]
    async fn connector_rename_conflict_vs_missing() {
        // A missing account keeps its own machine-readable message.
        let fake = FakeHttp::new(vec![FakeHttp::ok(404, json!({"error": "not_found"}))]);
        let gateway = gateway_with(fake.clone());
        let err = gateway
            .rename("gone", "work")
            .await
            .expect_err("404 rename must fail");
        assert!(err.contains("connector account not found"), "{err}");
        assert!(!err.contains("not_found"), "response body leaked: {err}");

        // An alias conflict keeps its own message, distinct from missing.
        let fake = FakeHttp::new(vec![FakeHttp::ok(409, json!({"error": "conflict"}))]);
        let gateway = gateway_with(fake.clone());
        let err = gateway
            .rename("conn/abc", "taken")
            .await
            .expect_err("409 rename must fail");
        assert!(err.contains("connector account alias conflict"), "{err}");

        // Other failures stay status-only.
        let fake = FakeHttp::new(vec![FakeHttp::ok(500, json!({"error": "boom"}))]);
        let gateway = gateway_with(fake.clone());
        let err = gateway
            .rename("conn/abc", "work")
            .await
            .expect_err("500 rename must fail");
        assert!(err.contains("500"), "{err}");
        assert!(!err.contains("boom"), "response body leaked: {err}");
    }

    #[tokio::test]
    async fn connector_responses_validate_shapes() {
        // A list page without an items array is refused.
        let fake = FakeHttp::new(vec![FakeHttp::ok(200, json!({"items": {}}))]);
        let gateway = gateway_with(fake.clone());
        let err = gateway.list().await.expect_err("bad items must fail");
        assert!(err.contains("invalid connector list response"), "{err}");

        // An item without a connector slug is refused.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            200,
            json!({"items": [{"enabled": true}], "nextCursor": null}),
        )]);
        let gateway = gateway_with(fake.clone());
        gateway
            .list()
            .await
            .expect_err("item without slug must fail");

        // An unknown connectionStatus breaks the page contract.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            200,
            json!({"items": [{"connector": "gmail", "connectionStatus": "bogus"}]}),
        )]);
        let gateway = gateway_with(fake.clone());
        let err = gateway.list().await.expect_err("bogus status must fail");
        assert!(err.contains("unknown connectionStatus"), "{err}");
        assert!(!err.contains("bogus"), "payload value leaked: {err}");

        // An account outside the six gateway statuses is refused.
        let mut bad = account("one");
        bad["status"] = json!("bogus");
        let fake = FakeHttp::new(vec![FakeHttp::ok(200, json!({"accounts": [bad]}))]);
        let gateway = gateway_with(fake.clone());
        let err = gateway
            .accounts()
            .await
            .expect_err("bogus status must fail");
        assert!(err.contains("unknown status"), "{err}");

        // A mint result outside its three states is refused.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            200,
            json!({
                "results": [{"connector": "gmail", "status": "bogus"}],
                "summary": {},
            }),
        )]);
        let gateway = gateway_with(fake.clone());
        gateway
            .mint(json!({"connectors": ["gmail"]}))
            .await
            .expect_err("bogus mint status must fail");

        // A non-JSON body is refused without echoing bytes.
        let fake = FakeHttp::new(vec![Ok(HttpResponse {
            status: 200,
            headers: Vec::new(),
            body: b"<html>nope</html>".to_vec(),
        })]);
        let gateway = gateway_with(fake.clone());
        let err = gateway.accounts().await.expect_err("html must fail");
        assert!(err.contains("not JSON"), "{err}");
        assert!(!err.contains("nope"), "payload bytes leaked: {err}");
    }
}
