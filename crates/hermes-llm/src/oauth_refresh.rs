//! OAuth refresh-token exchanges (06-P2): the shared HTTP
//! boundary plus the xAI adapter.
//!
//! Every exchange validates its token endpoint before any
//! request (HTTPS, strict port 443, provider-owned host, no
//! userinfo/backslash/fragment), disables redirects, caps
//! responses at 64 KiB, and reports fixed-string errors that
//! never carry bodies, URLs, or tokens.

use serde_json::Value;

/// Successful refresh: the new access token, an optional
/// rotation, and kept reply fields (`token_type` defaulting to
/// `Bearer`, plus `id_token` / `expires_in` when present).
///
/// No `Debug`: tokens must never leak through logs.
#[derive(Clone, PartialEq, Eq)]
pub struct RefreshReply {
    pub access_token: String,
    pub refresh_token: Option<String>,
    pub fields: Value,
}

/// Refresh failure. `Display` emits only fixed strings — never
/// response bodies, URLs, or tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefreshError {
    /// No refresh grant was supplied.
    MissingGrant,
    /// The token endpoint is missing, retired past recovery, or
    /// fails origin validation.
    Endpoint,
    /// Retryable: rate-limited, timed out, unreachable, or 5xx.
    Temporary,
    /// The grant is valid but not entitled (HTTP 403).
    Entitlement,
    /// The grant was refused; re-login is required (400/401).
    Rejected,
    /// Oversized, non-JSON, or schema-breaking payload.
    InvalidPayload,
}

impl std::fmt::Display for RefreshError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            RefreshError::MissingGrant => "missing refresh-token grant",
            RefreshError::Endpoint => "unusable token endpoint",
            RefreshError::Temporary => "temporary refresh failure",
            RefreshError::Entitlement => "refresh not entitled",
            RefreshError::Rejected => "refresh rejected; re-login required",
            RefreshError::InvalidPayload => "invalid refresh response",
        };
        f.write_str(text)
    }
}

impl std::error::Error for RefreshError {}

/// One planned HTTP fetch: `None` body is a GET (discovery),
/// `Some` is a form POST (token exchange), with extra headers.
struct PlannedFetch {
    url: String,
    body: Option<String>,
    headers: Vec<(String, String)>,
}

/// Executor outcome: status, `x-vercel-mitigated` presence, and
/// the JSON body (null for a non-JSON error).
type PostOutcome = (u16, bool, Value);

/// Maximum refresh response body: streamed chunks past this
/// refuse as [`RefreshError::InvalidPayload`].
const REFRESH_RESPONSE_MAX_BYTES: usize = 64 * 1024;

/// Per-exchange and per-discovery timeout, seconds.
const REFRESH_TIMEOUT_SECS: u64 = 20;

/// xAI OIDC discovery document: the only discovery URL.
const XAI_DISCOVERY_URL: &str = "https://auth.x.ai/.well-known/openid-configuration";

/// xAI native OAuth client id (upstream `auth_xai` constant).
const XAI_CLIENT_ID: &str = "b1a00492-073a-47ea-816f-4c329264a828";

/// Retired xAI token endpoint: a cached copy rediscovers rather
/// than posting (optional trailing slash).
const XAI_RETIRED_TOKEN_PATH: &str = "/oauth/token";

/// Validate one xAI endpoint URL under the exact P2 origin
/// rules (HTTPS, strict 443, apex `x.ai` or `.x.ai`, no
/// userinfo/backslash/fragment) and refuse the retired token
/// path. Device flows (06-P3b) apply this to live discovery
/// documents, where there is no older cache to rediscover.
pub fn validate_xai_endpoint(url: &str) -> Result<(), RefreshError> {
    let parsed = reqwest::Url::parse(url).map_err(|_| RefreshError::Endpoint)?;
    if !xai_origin_ok(&parsed, url) || is_xai_retired_endpoint(&parsed) {
        return Err(RefreshError::Endpoint);
    }
    Ok(())
}

/// Refresh one xAI grant, discovering the token endpoint when
/// the cached one is missing, unparseable, or retired. An
/// off-origin cached endpoint is rejected before any request.
pub async fn refresh_xai(
    refresh: &str,
    cached_endpoint: Option<&str>,
) -> Result<RefreshReply, RefreshError> {
    let client = refresh_client(REFRESH_TIMEOUT_SECS)?;
    refresh_xai_with(refresh, cached_endpoint, |fetch| {
        send_planned(&client, fetch)
    })
    .await
}

/// Execute one planned fetch over a redirect-less client.
async fn send_planned(
    client: &reqwest::Client,
    fetch: PlannedFetch,
) -> Result<PostOutcome, RefreshError> {
    let mut builder = match &fetch.body {
        Some(body) => client
            .post(&fetch.url)
            .header(
                reqwest::header::CONTENT_TYPE,
                "application/x-www-form-urlencoded",
            )
            .body(body.clone()),
        None => client.get(&fetch.url),
    };
    for (name, value) in &fetch.headers {
        builder = builder.header(name.as_str(), value.as_str());
    }
    send_json(builder).await
}

/// One redirect-less client with a per-exchange timeout.
fn refresh_client(timeout_secs: u64) -> Result<reqwest::Client, RefreshError> {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(std::time::Duration::from_secs(timeout_secs))
        .build()
        .map_err(|_| RefreshError::Temporary)
}

/// [`refresh_xai`] with an injected request executor (unit
/// tests drive this with a fake; production passes `send_json`
/// over a redirect-less client).
async fn refresh_xai_with<F, Fut>(
    refresh: &str,
    cached_endpoint: Option<&str>,
    execute: F,
) -> Result<RefreshReply, RefreshError>
where
    F: Fn(PlannedFetch) -> Fut,
    Fut: std::future::Future<Output = Result<PostOutcome, RefreshError>>,
{
    if refresh.trim().is_empty() {
        return Err(RefreshError::MissingGrant);
    }
    let endpoint = match classify_xai_endpoint(cached_endpoint) {
        CachedEndpoint::Use(url) => url,
        CachedEndpoint::Rediscover => discover_xai_endpoint(&execute).await?,
        CachedEndpoint::Reject => return Err(RefreshError::Endpoint),
    };
    let body = format!(
        "grant_type=refresh_token&client_id={}&refresh_token={}",
        crate::client::form_urlencode_value(XAI_CLIENT_ID),
        crate::client::form_urlencode_value(refresh),
    );
    let (status, _mitigated, value) = execute(PlannedFetch {
        url: endpoint,
        body: Some(body),
        headers: Vec::new(),
    })
    .await?;
    map_token_outcome(status, &value)
}

/// Canonical Nous Portal token URL: the only Nous endpoint.
const NOUS_TOKEN_URL: &str = "https://portal.nousresearch.com/api/oauth/token";

/// Nous native OAuth client id (upstream `auth_nous` constant).
const NOUS_CLIENT_ID: &str = "hermes-cli";

/// Grant header carrying the Nous refresh token.
const NOUS_REFRESH_HEADER: &str = "x-nous-refresh-token";

/// Nous exchange timeout, seconds.
const NOUS_TIMEOUT_SECS: u64 = 15;

/// Canonical paid Nous inference base (also the heal target).
const NOUS_PAID_BASE: &str = "https://inference-api.nousresearch.com/v1";

/// Canonical welcome-tier Nous inference base.
const NOUS_WELCOME_BASE: &str = "https://welcome-api.nousresearch.com/v1";

/// Refresh one Nous grant at the canonical Portal (15s). The
/// grant travels in the `x-nous-refresh-token` header, never in
/// the form. On 400 `invalid_scope` retry once without scope.
pub async fn refresh_nous(
    refresh: &str,
    scope: Option<&str>,
) -> Result<RefreshReply, RefreshError> {
    let client = refresh_client(NOUS_TIMEOUT_SECS)?;
    refresh_nous_with(refresh, scope, |fetch| send_planned(&client, fetch)).await
}

/// [`refresh_nous`] with an injected request executor.
async fn refresh_nous_with<F, Fut>(
    refresh: &str,
    scope: Option<&str>,
    execute: F,
) -> Result<RefreshReply, RefreshError>
where
    F: Fn(PlannedFetch) -> Fut,
    Fut: std::future::Future<Output = Result<PostOutcome, RefreshError>>,
{
    if refresh.trim().is_empty() {
        return Err(RefreshError::MissingGrant);
    }
    let outcome = execute(nous_fetch(refresh, scope)).await?;
    // Explicit invalid_scope retries once without scope; any
    // second verdict stands (a repeated invalid_scope is an
    // invalid response, not a grant verdict).
    if scope.is_some() && outcome.0 == 400 && error_code(&outcome.2) == Some("invalid_scope") {
        let retry = execute(nous_fetch(refresh, None)).await?;
        return map_nous_outcome(retry.0, retry.1, &retry.2);
    }
    map_nous_outcome(outcome.0, outcome.1, &outcome.2)
}

fn nous_fetch(refresh: &str, scope: Option<&str>) -> PlannedFetch {
    let mut body = format!(
        "grant_type=refresh_token&client_id={}",
        crate::client::form_urlencode_value(NOUS_CLIENT_ID),
    );
    if let Some(scope) = scope {
        body.push_str(&format!(
            "&scope={}",
            crate::client::form_urlencode_value(scope)
        ));
    }
    PlannedFetch {
        url: NOUS_TOKEN_URL.to_owned(),
        body: Some(body),
        headers: vec![(NOUS_REFRESH_HEADER.to_owned(), refresh.to_owned())],
    }
}

fn error_code(value: &Value) -> Option<&str> {
    value.get("error").and_then(Value::as_str)
}

/// Map one Nous outcome: an explicit grant-dead code always
/// needs re-login; mitigated 403/429 and 408/429/5xx are
/// temporary; bare 401/403 are rejections; anything else is an
/// invalid response.
fn map_nous_outcome(
    status: u16,
    mitigated: bool,
    value: &Value,
) -> Result<RefreshReply, RefreshError> {
    if matches!(
        error_code(value),
        Some("invalid_grant" | "invalid_token" | "refresh_token_reused")
    ) {
        return Err(RefreshError::Rejected);
    }
    if mitigated && matches!(status, 403 | 429) {
        return Err(RefreshError::Temporary);
    }
    match status {
        200 => parse_refresh_reply(value),
        401 | 403 => Err(RefreshError::Rejected),
        408 | 429 | 500..=599 => Err(RefreshError::Temporary),
        _ => Err(RefreshError::InvalidPayload),
    }
}

/// Normalize a candidate Nous inference base to one of the two
/// canonical literals, else the paid URL (unknown, unparseable,
/// wrong port/path/query, or foreign hosts all heal here).
pub fn nous_inference_base(candidate: Option<&str>) -> &'static str {
    let Some(raw) = candidate else {
        return NOUS_PAID_BASE;
    };
    let Ok(url) = reqwest::Url::parse(raw) else {
        return NOUS_PAID_BASE;
    };
    if url.scheme() != "https"
        || url.port_or_known_default() != Some(443)
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || !matches!(url.path(), "" | "/" | "/v1" | "/v1/")
    {
        return NOUS_PAID_BASE;
    }
    match url.host_str().map(str::to_ascii_lowercase).as_deref() {
        Some("inference-api.nousresearch.com") => NOUS_PAID_BASE,
        Some("welcome-api.nousresearch.com") => NOUS_WELCOME_BASE,
        _ => NOUS_PAID_BASE,
    }
}

/// Legacy Qwen token URL: the only Qwen endpoint.
const QWEN_TOKEN_URL: &str = "https://chat.qwen.ai/api/v1/oauth2/token";

/// Legacy Qwen OAuth client id (upstream `auth_qwen` constant).
const QWEN_CLIENT_ID: &str = "f0304373b74a44d2b584a3fb70ca9e56";

/// Refresh one legacy Qwen grant (20s). HTTP >= 400 is
/// temporary for 408/429/5xx and rejected for other 4xx.
pub async fn refresh_qwen(refresh: &str) -> Result<RefreshReply, RefreshError> {
    let client = refresh_client(REFRESH_TIMEOUT_SECS)?;
    refresh_qwen_with(refresh, |fetch| send_planned(&client, fetch)).await
}

/// [`refresh_qwen`] with an injected request executor.
async fn refresh_qwen_with<F, Fut>(refresh: &str, execute: F) -> Result<RefreshReply, RefreshError>
where
    F: Fn(PlannedFetch) -> Fut,
    Fut: std::future::Future<Output = Result<PostOutcome, RefreshError>>,
{
    if refresh.trim().is_empty() {
        return Err(RefreshError::MissingGrant);
    }
    let body = format!(
        "grant_type=refresh_token&refresh_token={}&client_id={}",
        crate::client::form_urlencode_value(refresh),
        crate::client::form_urlencode_value(QWEN_CLIENT_ID),
    );
    let (status, _mitigated, value) = execute(PlannedFetch {
        url: QWEN_TOKEN_URL.to_owned(),
        body: Some(body),
        headers: Vec::new(),
    })
    .await?;
    match status {
        200 => parse_qwen_reply(&value),
        408 | 429 | 500..=599 => Err(RefreshError::Temporary),
        400..=499 => Err(RefreshError::Rejected),
        _ => Err(RefreshError::InvalidPayload),
    }
}

/// Qwen success: nonblank access plus rotation and the supplied
/// optional fields (`expires_in`, `resource_url`, `token_type`;
/// no defaults — the store layer clamps and retains).
fn parse_qwen_reply(value: &Value) -> Result<RefreshReply, RefreshError> {
    let access_token = value
        .get("access_token")
        .and_then(nonblank)
        .ok_or(RefreshError::InvalidPayload)?;
    let refresh_token = value.get("refresh_token").and_then(nonblank);
    let mut fields = serde_json::Map::new();
    for key in ["expires_in", "resource_url", "token_type"] {
        if let Some(present) = value.get(key).filter(|found| !found.is_null()) {
            fields.insert(key.to_owned(), present.clone());
        }
    }
    Ok(RefreshReply {
        access_token,
        refresh_token,
        fields: Value::Object(fields),
    })
}

/// Execute one built request: stream at most 64 KiB, report the
/// status, `x-vercel-mitigated` presence, and the JSON body
/// (null for a non-JSON error).
async fn send_json(request: reqwest::RequestBuilder) -> Result<PostOutcome, RefreshError> {
    let mut response = request.send().await.map_err(|_| RefreshError::Temporary)?;
    let status = response.status().as_u16();
    let mitigated = response.headers().contains_key("x-vercel-mitigated");
    let mut body = Vec::new();
    loop {
        match response.chunk().await {
            Ok(Some(chunk)) => {
                if body.len() + chunk.len() > REFRESH_RESPONSE_MAX_BYTES {
                    return Err(RefreshError::InvalidPayload);
                }
                body.extend_from_slice(&chunk);
            }
            Ok(None) => break,
            Err(_) => return Err(RefreshError::Temporary),
        }
    }
    let value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    Ok((status, mitigated, value))
}

/// Cached-endpoint decisions: use it, rediscover it, or reject
/// it before any request leaves.
enum CachedEndpoint {
    Use(String),
    Rediscover,
    Reject,
}

fn classify_xai_endpoint(cached: Option<&str>) -> CachedEndpoint {
    let Some(raw) = cached else {
        return CachedEndpoint::Rediscover;
    };
    let Ok(url) = reqwest::Url::parse(raw) else {
        return CachedEndpoint::Rediscover;
    };
    if !xai_origin_ok(&url, raw) {
        return CachedEndpoint::Reject;
    }
    if is_xai_retired_endpoint(&url) {
        return CachedEndpoint::Rediscover;
    }
    CachedEndpoint::Use(url.to_string())
}

/// Origin rules: HTTPS, effective port 443, apex `x.ai` or a
/// `.x.ai` host, no userinfo, no backslash, no fragment. Strict
/// 443 and zero redirects are Rust restrictions.
fn xai_origin_ok(url: &reqwest::Url, raw: &str) -> bool {
    if raw.contains('\\') {
        return false;
    }
    if url.scheme() != "https" {
        return false;
    }
    if url.port_or_known_default() != Some(443) {
        return false;
    }
    let host_ok = url.host_str().is_some_and(|host| {
        let lower = host.to_ascii_lowercase();
        lower == "x.ai" || lower.ends_with(".x.ai")
    });
    if !host_ok {
        return false;
    }
    if !url.username().is_empty() || url.password().is_some() {
        return false;
    }
    if url.fragment().is_some() {
        return false;
    }
    true
}

fn is_xai_retired_endpoint(url: &reqwest::Url) -> bool {
    url.host_str()
        .is_some_and(|host| host.eq_ignore_ascii_case("auth.x.ai"))
        && url.path().trim_end_matches('/') == XAI_RETIRED_TOKEN_PATH
}

/// Read the token endpoint from xAI OIDC discovery and validate
/// it under the same origin rules.
async fn discover_xai_endpoint<F, Fut>(execute: &F) -> Result<String, RefreshError>
where
    F: Fn(PlannedFetch) -> Fut,
    Fut: std::future::Future<Output = Result<PostOutcome, RefreshError>>,
{
    let (status, _mitigated, value) = execute(PlannedFetch {
        url: XAI_DISCOVERY_URL.to_owned(),
        body: None,
        headers: Vec::new(),
    })
    .await?;
    if status != 200 {
        return Err(RefreshError::Endpoint);
    }
    let endpoint = value
        .get("token_endpoint")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .ok_or(RefreshError::InvalidPayload)?;
    let url = reqwest::Url::parse(endpoint).map_err(|_| RefreshError::Endpoint)?;
    if !xai_origin_ok(&url, endpoint) || is_xai_retired_endpoint(&url) {
        return Err(RefreshError::Endpoint);
    }
    Ok(url.to_string())
}

/// Map one token-exchange outcome: 200 requires a nonblank
/// access token; 403 is entitlement; 408/429/5xx are
/// temporary; 400/401 need re-login; anything else is an
/// invalid payload.
fn map_token_outcome(status: u16, value: &Value) -> Result<RefreshReply, RefreshError> {
    match status {
        200 => parse_refresh_reply(value),
        403 => Err(RefreshError::Entitlement),
        408 | 429 | 500..=599 => Err(RefreshError::Temporary),
        400 | 401 => Err(RefreshError::Rejected),
        _ => Err(RefreshError::InvalidPayload),
    }
}

fn nonblank(value: &Value) -> Option<String> {
    value
        .as_str()
        .filter(|text| !text.trim().is_empty())
        .map(str::to_owned)
}

fn parse_refresh_reply(value: &Value) -> Result<RefreshReply, RefreshError> {
    let access_token = value
        .get("access_token")
        .and_then(nonblank)
        .ok_or(RefreshError::InvalidPayload)?;
    let refresh_token = value.get("refresh_token").and_then(nonblank);
    let mut fields = serde_json::Map::new();
    fields.insert(
        "token_type".to_owned(),
        value
            .get("token_type")
            .and_then(nonblank)
            .map(Value::String)
            .unwrap_or(Value::String("Bearer".to_owned())),
    );
    for key in [
        "id_token",
        "expires_in",
        "scope",
        "refresh_token_expires_in",
    ] {
        if let Some(present) = value.get(key).filter(|found| !found.is_null()) {
            fields.insert(key.to_owned(), present.clone());
        }
    }
    Ok(RefreshReply {
        access_token,
        refresh_token,
        fields: Value::Object(fields),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    const CLIENT_ID: &str = "b1a00492-073a-47ea-816f-4c329264a828";
    const DISCOVERY: &str = "https://auth.x.ai/.well-known/openid-configuration";

    /// Unwrap a reply (`RefreshReply` has no `Debug` by design,
    /// so `expect` cannot be used).
    fn ok_reply(reply: Result<RefreshReply, RefreshError>) -> RefreshReply {
        match reply {
            Ok(reply) => reply,
            Err(error) => panic!("expected reply, got {error:?}"),
        }
    }

    /// Assert one refresh error variant.
    async fn expect_refresh_err<Fut>(fut: Fut, expected: RefreshError)
    where
        Fut: std::future::Future<Output = Result<RefreshReply, RefreshError>>,
    {
        match fut.await {
            Err(error) => assert_eq!(error, expected),
            Ok(_) => panic!("expected {expected:?}"),
        }
    }

    /// Scripted executor: records every fetch, replays outcomes.
    struct Script {
        calls: Vec<PlannedFetch>,
        replies: VecDeque<Result<PostOutcome, RefreshError>>,
    }

    impl Script {
        fn run(&mut self, fetch: PlannedFetch) -> Result<PostOutcome, RefreshError> {
            self.calls.push(fetch);
            self.replies.pop_front().expect("scripted reply")
        }
    }

    #[tokio::test]
    async fn xai_refresh_request_rejects_foreign_and_rediscovers_retired() {
        // An off-origin cached endpoint sends nothing.
        let script = Arc::new(Mutex::new(Script {
            calls: Vec::new(),
            replies: VecDeque::new(),
        }));
        let task = script.clone();
        expect_refresh_err(
            refresh_xai_with(
                "refresh-grant",
                Some("https://x.ai.invalid/token"),
                move |fetch| {
                    let task = task.clone();
                    async move { task.lock().expect("lock").run(fetch) }
                },
            ),
            RefreshError::Endpoint,
        )
        .await;
        assert!(
            script.lock().expect("lock").calls.is_empty(),
            "no request leaves for an off-origin endpoint"
        );
        // A missing endpoint first reads discovery, then posts
        // the form to the discovered token URL.
        let discovery_doc = serde_json::json!({
            "token_endpoint": "https://auth.x.ai/oauth2/token",
        });
        let token_ok: PostOutcome = (
            200,
            false,
            serde_json::json!({ "access_token": "new-access" }),
        );
        for cached in [None, Some("https://auth.x.ai/oauth/token")] {
            let script = Arc::new(Mutex::new(Script {
                calls: Vec::new(),
                replies: VecDeque::from([
                    Ok((200, false, discovery_doc.clone())),
                    Ok(token_ok.clone()),
                ]),
            }));
            let task = script.clone();
            let reply = ok_reply(
                refresh_xai_with("refresh-grant", cached, move |fetch| {
                    let task = task.clone();
                    async move { task.lock().expect("lock").run(fetch) }
                })
                .await,
            );
            assert_eq!(reply.access_token, "new-access");
            assert_eq!(reply.refresh_token, None);
            let calls = &script.lock().expect("lock").calls;
            assert_eq!(calls.len(), 2, "{cached:?}");
            assert_eq!(calls[0].url, DISCOVERY);
            assert!(calls[0].body.is_none(), "discovery is a GET");
            assert_eq!(calls[1].url, "https://auth.x.ai/oauth2/token");
            let body = calls[1].body.as_deref().expect("form body");
            assert!(body.contains("grant_type=refresh_token"), "{body}");
            assert!(body.contains(&format!("client_id={CLIENT_ID}")), "{body}");
            assert!(body.contains("refresh_token=refresh-grant"), "{body}");
        }
    }

    #[tokio::test]
    async fn xai_refresh_wire_and_errors() {
        let endpoint = "https://auth.x.ai/oauth2/token";
        // Scripted wire: 200 access-only (rotation optional),
        // 403 entitlement, 429 temporary, executor-level
        // invalid payload (oversized at the HTTP boundary).
        let script = Arc::new(Mutex::new(Script {
            calls: Vec::new(),
            replies: VecDeque::from([
                Ok((200, false, serde_json::json!({ "access_token": "a1" }))),
                Ok((403, false, serde_json::json!({ "error": "x" }))),
                Ok((429, false, serde_json::Value::Null)),
                Err(RefreshError::InvalidPayload),
                Ok((400, false, serde_json::json!({ "error": "invalid_grant" }))),
                Ok((401, false, serde_json::json!({ "error": "x" }))),
            ]),
        }));
        let run = |task: Arc<Mutex<Script>>| {
            refresh_xai_with("refresh-grant", Some(endpoint), move |fetch| {
                let task = task.clone();
                async move { task.lock().expect("lock").run(fetch) }
            })
        };
        let reply = ok_reply(run(script.clone()).await);
        assert_eq!(reply.access_token, "a1");
        assert_eq!(reply.refresh_token, None);
        assert_eq!(reply.fields["token_type"], "Bearer");
        expect_refresh_err(run(script.clone()), RefreshError::Entitlement).await;
        expect_refresh_err(run(script.clone()), RefreshError::Temporary).await;
        expect_refresh_err(run(script.clone()), RefreshError::InvalidPayload).await;
        expect_refresh_err(run(script.clone()), RefreshError::Rejected).await;
        expect_refresh_err(run(script.clone()), RefreshError::Rejected).await;
        for call in &script.lock().expect("lock").calls {
            assert_eq!(call.url, endpoint);
        }
        // The HTTP boundary itself: oversized bodies refuse, a
        // non-JSON error yields null, and the mitigation flag
        // surfaces — against a local plain-HTTP test server.
        let big = "x".repeat(70 * 1024);
        let (status, mitigated, value) = send_json(reqwest::Client::new().post(serve_once(
            200,
            &[("x-vercel-mitigated", "1")],
            "not json{{",
        )))
        .await
        .expect("non-JSON error maps");
        assert_eq!(status, 200);
        assert!(mitigated);
        assert_eq!(value, serde_json::Value::Null);
        let err = send_json(reqwest::Client::new().post(serve_once(200, &[], big.as_str())))
            .await
            .expect_err("oversized refuses");
        assert_eq!(err, RefreshError::InvalidPayload);
    }

    const NOUS_TOKEN: &str = "https://portal.nousresearch.com/api/oauth/token";
    const NOUS_PAID: &str = "https://inference-api.nousresearch.com/v1";
    const NOUS_WELCOME: &str = "https://welcome-api.nousresearch.com/v1";
    const QWEN_TOKEN: &str = "https://chat.qwen.ai/api/v1/oauth2/token";
    const QWEN_CLIENT_ID: &str = "f0304373b74a44d2b584a3fb70ca9e56";

    fn header<'a>(fetch: &'a PlannedFetch, name: &str) -> Option<&'a str> {
        fetch
            .headers
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    #[tokio::test]
    async fn nous_refresh_places_grant_in_header() {
        // Explicit invalid_scope retries once without scope.
        let script = Arc::new(Mutex::new(Script {
            calls: Vec::new(),
            replies: VecDeque::from([
                Ok((400, false, serde_json::json!({ "error": "invalid_scope" }))),
                Ok((
                    200,
                    false,
                    serde_json::json!({ "access_token": "nous-access" }),
                )),
            ]),
        }));
        let task = script.clone();
        let reply = ok_reply(
            refresh_nous_with("nous-grant", Some("a b"), move |fetch| {
                let task = task.clone();
                async move { task.lock().expect("lock").run(fetch) }
            })
            .await,
        );
        assert_eq!(reply.access_token, "nous-access");
        // The guard drops at the block end, before the awaits
        // below.
        {
            let calls = &script.lock().expect("lock").calls;
            assert_eq!(calls.len(), 2);
            for call in calls.iter() {
                assert_eq!(call.url, NOUS_TOKEN);
                assert_eq!(header(call, "x-nous-refresh-token"), Some("nous-grant"));
                let body = call.body.as_deref().expect("form body");
                assert!(body.contains("grant_type=refresh_token"), "{body}");
                assert!(body.contains("client_id=hermes-cli"), "{body}");
                assert!(!body.contains("nous-grant"), "grant only in header: {body}");
            }
            let first = calls[0].body.as_deref().expect("scoped form");
            assert!(first.contains("scope=a+b"), "{first}");
            let second = calls[1].body.as_deref().expect("scopeless form");
            assert!(!second.contains("scope="), "{second}");
        }
        // Grant-dead codes and bare 401/403 need re-login;
        // mitigation and 5xx stay temporary.
        let script = Arc::new(Mutex::new(Script {
            calls: Vec::new(),
            replies: VecDeque::from([
                Ok((400, false, serde_json::json!({ "error": "invalid_grant" }))),
                Ok((
                    400,
                    false,
                    serde_json::json!({ "error": "refresh_token_reused" }),
                )),
                Ok((401, false, serde_json::json!({ "error": "x" }))),
                Ok((403, false, serde_json::json!({ "error": "x" }))),
                Ok((403, true, serde_json::json!({ "error": "x" }))),
                Ok((503, false, serde_json::Value::Null)),
            ]),
        }));
        let run = |task: Arc<Mutex<Script>>| {
            refresh_nous_with("nous-grant", None, move |fetch| {
                let task = task.clone();
                async move { task.lock().expect("lock").run(fetch) }
            })
        };
        expect_refresh_err(run(script.clone()), RefreshError::Rejected).await;
        expect_refresh_err(run(script.clone()), RefreshError::Rejected).await;
        expect_refresh_err(run(script.clone()), RefreshError::Rejected).await;
        expect_refresh_err(run(script.clone()), RefreshError::Rejected).await;
        expect_refresh_err(run(script.clone()), RefreshError::Temporary).await;
        expect_refresh_err(run(script.clone()), RefreshError::Temporary).await;
    }

    #[test]
    fn nous_refresh_drops_untrusted_inference_endpoint() {
        assert_eq!(nous_inference_base(None), NOUS_PAID);
        assert_eq!(
            nous_inference_base(Some("https://inference-api.nousresearch.com/v1")),
            NOUS_PAID
        );
        assert_eq!(
            nous_inference_base(Some("https://welcome-api.nousresearch.com/")),
            NOUS_WELCOME
        );
        assert_eq!(
            nous_inference_base(Some("https://welcome-api.nousresearch.com")),
            NOUS_WELCOME
        );
        // Everything else heals to the paid URL.
        for candidate in [
            "https://evil.example.com/v1",
            "https://inference-api.nousresearch.com.evil.example.com/v1",
            "http://inference-api.nousresearch.com/v1",
            "https://inference-api.nousresearch.com:8443/v1",
            "https://inference-api.nousresearch.com/v1/extra",
            "https://inference-api.nousresearch.com/v1?x=1",
            "https://user@inference-api.nousresearch.com/v1",
            "https://inference-api.nousresearch.com/v1#frag",
            "not a url",
            "",
        ] {
            assert_eq!(
                nous_inference_base(Some(candidate)),
                NOUS_PAID,
                "{candidate}"
            );
        }
    }

    #[tokio::test]
    async fn qwen_refresh_preserves_optional_fields() {
        let script = Arc::new(Mutex::new(Script {
            calls: Vec::new(),
            replies: VecDeque::from([
                Ok((
                    200,
                    false,
                    serde_json::json!({ "access_token": "qwen-access" }),
                )),
                Ok((
                    200,
                    false,
                    serde_json::json!({
                        "access_token": "qwen-access-2",
                        "refresh_token": "qwen-rotated",
                        "expires_in": 3600,
                        "resource_url": "https://chat.qwen.ai/r",
                        "token_type": "Bearer",
                    }),
                )),
                Ok((429, false, serde_json::Value::Null)),
                Ok((400, false, serde_json::json!({ "error": "vendor-says-no" }))),
            ]),
        }));
        let run = |task: Arc<Mutex<Script>>| {
            refresh_qwen_with("qwen-grant", move |fetch| {
                let task = task.clone();
                async move { task.lock().expect("lock").run(fetch) }
            })
        };
        let access_only = ok_reply(run(script.clone()).await);
        assert_eq!(access_only.access_token, "qwen-access");
        assert_eq!(access_only.refresh_token, None);
        let full = ok_reply(run(script.clone()).await);
        assert_eq!(full.refresh_token.as_deref(), Some("qwen-rotated"));
        assert_eq!(full.fields["expires_in"], 3600);
        assert_eq!(full.fields["resource_url"], "https://chat.qwen.ai/r");
        assert_eq!(full.fields["token_type"], "Bearer");
        expect_refresh_err(run(script.clone()), RefreshError::Temporary).await;
        expect_refresh_err(run(script.clone()), RefreshError::Rejected).await;
        for call in &script.lock().expect("lock").calls {
            assert_eq!(call.url, QWEN_TOKEN);
            let body = call.body.as_deref().expect("form body");
            assert!(body.contains("grant_type=refresh_token"), "{body}");
            assert!(
                body.contains(&format!("client_id={QWEN_CLIENT_ID}")),
                "{body}"
            );
            assert!(body.contains("refresh_token=qwen-grant"), "{body}");
        }
    }

    /// Serve one response body on loopback, then close. Returns
    /// the URL (plain `std` threads: this crate's tokio build
    /// has no `net` feature).
    fn serve_once(status: u16, headers: &[(&str, &str)], body: &str) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let url = format!("http://{}/", listener.local_addr().expect("addr"));
        let mut header_block =
            format!("HTTP/1.1 {status} OK\r\nContent-Length: {}\r\n", body.len());
        for (name, value) in headers {
            header_block.push_str(&format!("{name}: {value}\r\n"));
        }
        header_block.push_str("Connection: close\r\n\r\n");
        let response = format!("{header_block}{body}");
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            let (mut socket, _) = listener.accept().expect("accept");
            let _ = socket.set_read_timeout(Some(std::time::Duration::from_secs(5)));
            let mut drain = [0u8; 8192];
            let _ = socket.read(&mut drain);
            let _ = socket.write_all(response.as_bytes());
        });
        url
    }
}
