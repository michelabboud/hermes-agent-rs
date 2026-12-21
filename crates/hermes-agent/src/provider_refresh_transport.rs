//! Refreshing OAuth inference transport (06-P7a): resolve the
//! login before each request, rebuild the P6 wire transport when
//! it rotates, and retry once on a leading 401 that arrived
//! before any event or metadata. Never retries after output or
//! on 403. Routing prefixes (`xai-oauth/`, `qwen-oauth/`) are
//! stripped once on the way out; Nous catalog IDs pass through.

// The chat router that calls `build` lands in P7b; until then
// the module is exercised by its tests.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use hermes_llm::{
    EventObserver, NormalizedEvent, NormalizedRequest, NormalizedResponse, Transport,
    TransportError,
};

use super::provider_refresh::{Provider, UsableCredential, current, initial_base, load};

type ResolveFuture = std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<UsableCredential, TransportError>> + Send>,
>;
/// Credential resolver: fresh login, or a forced renewal when
/// the rejected access token is passed after a 401.
type CredentialResolver = Arc<dyn Fn(Option<String>) -> ResolveFuture + Send + Sync>;
/// Transport factory over `(slug, base, access, model)`.
type TransportFactory =
    Arc<dyn Fn(&str, &str, &str, &str) -> Result<Arc<dyn Transport>, TransportError> + Send + Sync>;

/// OAuth transport with per-request renewal. No `Debug`: holds
/// the current access token.
struct RefreshingOAuthTransport {
    inner: Mutex<Arc<dyn Transport>>,
    access: Mutex<String>,
    provider: Provider,
    /// Default model with one routing prefix stripped.
    model: String,
    resolve: CredentialResolver,
    rebuild: TransportFactory,
}

/// Build the refreshing transport for one provider login. Reads
/// the stored snapshot (refusing missing auth) and a validated
/// canonical base; makes no network call.
pub(crate) fn build(
    home: &Path,
    provider: Provider,
    model: &str,
) -> Result<Arc<dyn Transport>, String> {
    let name = provider.display_name();
    let qwen_file = qwen_file_for(provider);
    let snapshot = load(home, qwen_file.as_deref(), provider).map_err(|error| {
        if error.kind() == std::io::ErrorKind::InvalidData {
            format!("{name} OAuth login data is corrupt; sign in again")
        } else {
            format!("{name} OAuth credential storage is unavailable")
        }
    })?;
    let Some(snapshot) = snapshot else {
        return Err(format!("{name} OAuth login is not connected"));
    };
    let base = initial_base(home, provider)?;
    let model = strip_route_prefix(provider, model);
    let resolve_home = home.to_path_buf();
    let resolve_qwen = qwen_file.clone();
    let resolve: CredentialResolver = Arc::new(move |rejected| {
        let home = resolve_home.clone();
        let qwen_file = resolve_qwen.clone();
        Box::pin(async move {
            current(&home, qwen_file.as_deref(), provider, rejected.as_deref()).await
        })
    });
    let rebuild: TransportFactory = Arc::new(move |slug, base, access, model| {
        hermes_llm::oauth_refresh::oauth_chat_transport(slug, base, access.to_owned(), model)
    });
    let inner = rebuild(provider.slug(), &base, snapshot.access(), &model)
        .map_err(|error| error.to_string())?;
    Ok(Arc::new(RefreshingOAuthTransport {
        inner: Mutex::new(inner),
        access: Mutex::new(snapshot.access().to_owned()),
        provider,
        model,
        resolve,
        rebuild,
    }))
}

/// Optional legacy Qwen credential path from the home directory.
#[allow(deprecated)]
fn qwen_file_for(provider: Provider) -> Option<PathBuf> {
    if provider != Provider::Qwen {
        return None;
    }
    std::env::home_dir().map(|home| home.join(".qwen/oauth_creds.json"))
}

/// Strip one leading routing prefix on the xAI/Qwen routes.
/// Nous catalog IDs are never provider prefixes.
fn strip_route_prefix(provider: Provider, model: &str) -> String {
    let prefix = match provider {
        Provider::Xai => "xai-oauth/",
        Provider::Qwen => "qwen-oauth/",
        Provider::Nous => return model.to_owned(),
    };
    model.strip_prefix(prefix).unwrap_or(model).to_owned()
}

/// A 401 worth one renewal-and-retry: a provider error with a
/// leading `HTTP 401:` or `HTTP 401 `.
fn is_oauth_auth_failure(error: &TransportError) -> bool {
    let TransportError::Provider(message) = error else {
        return false;
    };
    let Some(rest) = message.strip_prefix("HTTP 401") else {
        return false;
    };
    rest.starts_with(' ') || rest.starts_with(':')
}

/// Counting observer for the retry guard: a request that already
/// delivered an event or metadata is never replayed.
struct CountingObserver<'a> {
    inner: Option<&'a dyn EventObserver>,
    delivered: Arc<AtomicUsize>,
}

impl EventObserver for CountingObserver<'_> {
    fn on_event(&self, event: &NormalizedEvent) {
        self.delivered.fetch_add(1, Ordering::SeqCst);
        if let Some(observe) = self.inner {
            observe.on_event(event);
        }
    }

    fn on_response_metadata(
        &self,
        usage: Option<&serde_json::Value>,
        reasoning: &[serde_json::Value],
    ) {
        self.delivered.fetch_add(1, Ordering::SeqCst);
        if let Some(observe) = self.inner {
            observe.on_response_metadata(usage, reasoning);
        }
    }
}

fn lock<T>(guarded: &Mutex<T>) -> MutexGuard<'_, T> {
    guarded.lock().unwrap_or_else(|poison| poison.into_inner())
}

impl RefreshingOAuthTransport {
    fn with_injected(
        inner: Arc<dyn Transport>,
        access: String,
        provider: Provider,
        model: &str,
        resolve: CredentialResolver,
        rebuild: TransportFactory,
    ) -> Self {
        RefreshingOAuthTransport {
            inner: Mutex::new(inner),
            access: Mutex::new(access),
            provider,
            model: strip_route_prefix(provider, model),
            resolve,
            rebuild,
        }
    }

    fn current(&self) -> Arc<dyn Transport> {
        lock(&self.inner).clone()
    }

    fn stripped_request(&self, req: &NormalizedRequest) -> NormalizedRequest {
        let mut stripped = req.clone();
        stripped.model = strip_route_prefix(self.provider, &req.model);
        stripped
    }

    /// Resolve the login before each request, rebuilding the
    /// inner transport when the access token changed. A failed
    /// resolution keeps the old transport; the request itself
    /// decides whether a 401 is worth one renewal.
    async fn preflight(&self) {
        let Ok(credential) = (self.resolve)(None).await else {
            return;
        };
        if *lock(&self.access) == credential.access {
            return;
        }
        let rebuilt = (self.rebuild)(
            self.provider.slug(),
            &credential.base,
            &credential.access,
            &self.model,
        );
        let Ok(transport) = rebuilt else {
            return;
        };
        *lock(&self.access) = credential.access;
        *lock(&self.inner) = transport;
    }

    /// Renew once after a 401: resolve with the rejected token,
    /// rebuild, and swap the inner transport. `None` when the
    /// renewal or rebuild fails.
    async fn try_renew(&self) -> Option<Arc<dyn Transport>> {
        let old = lock(&self.access).clone();
        let credential = (self.resolve)(Some(old)).await.ok()?;
        let transport = (self.rebuild)(
            self.provider.slug(),
            &credential.base,
            &credential.access,
            &self.model,
        )
        .ok()?;
        *lock(&self.access) = credential.access;
        *lock(&self.inner) = transport.clone();
        Some(transport)
    }
}

#[async_trait::async_trait]
impl Transport for RefreshingOAuthTransport {
    async fn complete(
        &self,
        req: &NormalizedRequest,
    ) -> Result<NormalizedResponse, TransportError> {
        self.complete_observed(req, None).await
    }

    async fn complete_observed(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn EventObserver>,
    ) -> Result<NormalizedResponse, TransportError> {
        self.preflight().await;
        let stripped = self.stripped_request(req);
        let delivered = Arc::new(AtomicUsize::new(0));
        let counting = CountingObserver {
            inner: observer,
            delivered: delivered.clone(),
        };
        match self
            .current()
            .complete_observed(&stripped, Some(&counting))
            .await
        {
            Ok(response) => Ok(response),
            Err(error)
                if is_oauth_auth_failure(&error) && delivered.load(Ordering::SeqCst) == 0 =>
            {
                match self.try_renew().await {
                    Some(transport) => transport.complete_observed(&stripped, observer).await,
                    None => Err(error),
                }
            }
            Err(error) => Err(error),
        }
    }

    async fn stream(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        self.preflight().await;
        let stripped = self.stripped_request(req);
        match self.current().stream(&stripped).await {
            Ok(events) => Ok(events),
            Err(error) if is_oauth_auth_failure(&error) => match self.try_renew().await {
                Some(transport) => transport.stream(&stripped).await,
                None => Err(error),
            },
            Err(error) => Err(error),
        }
    }

    async fn stream_observed(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn EventObserver>,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        self.preflight().await;
        let stripped = self.stripped_request(req);
        let delivered = Arc::new(AtomicUsize::new(0));
        let counting = CountingObserver {
            inner: observer,
            delivered: delivered.clone(),
        };
        match self
            .current()
            .stream_observed(&stripped, Some(&counting))
            .await
        {
            Ok(events) => Ok(events),
            Err(error)
                if is_oauth_auth_failure(&error) && delivered.load(Ordering::SeqCst) == 0 =>
            {
                match self.try_renew().await {
                    Some(transport) => transport.stream_observed(&stripped, observer).await,
                    None => Err(error),
                }
            }
            Err(error) => Err(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    fn unauthorized() -> TransportError {
        TransportError::Provider("HTTP 401: invalid token".to_owned())
    }

    fn forbidden() -> TransportError {
        TransportError::Provider("HTTP 403: not entitled".to_owned())
    }

    enum Script {
        Fail(TransportError),
        Stream(Vec<NormalizedEvent>),
        DeliverThenFail(NormalizedEvent, TransportError),
    }

    /// Scripted inner transport with a request log.
    struct ScriptTransport {
        steps: Mutex<VecDeque<Script>>,
        requests: Mutex<Vec<String>>,
    }

    impl ScriptTransport {
        fn new(steps: Vec<Script>) -> Self {
            ScriptTransport {
                steps: Mutex::new(steps.into()),
                requests: Mutex::new(Vec::new()),
            }
        }

        fn run(
            &self,
            req: &NormalizedRequest,
            observer: Option<&dyn EventObserver>,
        ) -> Result<Vec<NormalizedEvent>, TransportError> {
            lock(&self.requests).push(req.model.clone());
            match lock(&self.steps).pop_front() {
                Some(Script::Fail(error)) => Err(error),
                Some(Script::Stream(events)) => {
                    if let Some(observe) = observer {
                        for event in &events {
                            observe.on_event(event);
                        }
                    }
                    Ok(events)
                }
                Some(Script::DeliverThenFail(event, error)) => {
                    if let Some(observe) = observer {
                        observe.on_event(&event);
                    }
                    Err(error)
                }
                None => panic!("script exhausted"),
            }
        }
    }

    #[async_trait::async_trait]
    impl Transport for ScriptTransport {
        async fn complete(
            &self,
            req: &NormalizedRequest,
        ) -> Result<NormalizedResponse, TransportError> {
            self.complete_observed(req, None).await
        }

        async fn complete_observed(
            &self,
            req: &NormalizedRequest,
            observer: Option<&dyn EventObserver>,
        ) -> Result<NormalizedResponse, TransportError> {
            let _ = self.run(req, observer)?;
            Ok(NormalizedResponse::text("done"))
        }

        async fn stream(
            &self,
            req: &NormalizedRequest,
        ) -> Result<Vec<NormalizedEvent>, TransportError> {
            self.run(req, None)
        }

        async fn stream_observed(
            &self,
            req: &NormalizedRequest,
            observer: Option<&dyn EventObserver>,
        ) -> Result<Vec<NormalizedEvent>, TransportError> {
            self.run(req, observer)
        }
    }

    struct RecordingObserver {
        events: Mutex<Vec<String>>,
    }

    impl RecordingObserver {
        fn new() -> Self {
            RecordingObserver {
                events: Mutex::new(Vec::new()),
            }
        }
    }

    impl EventObserver for RecordingObserver {
        fn on_event(&self, event: &NormalizedEvent) {
            if let NormalizedEvent::TextDelta(text) = event {
                lock(&self.events).push(text.clone());
            }
        }

        fn on_response_metadata(
            &self,
            _usage: Option<&serde_json::Value>,
            _reasoning: &[serde_json::Value],
        ) {
        }
    }

    /// One rebuild call: `(slug, base, access, model)`.
    type RebuildCall = (String, String, String, String);

    struct Harness {
        transport: RefreshingOAuthTransport,
        inner: Arc<ScriptTransport>,
        resolved: Arc<Mutex<Vec<Option<String>>>>,
        rebuilt: Arc<Mutex<Vec<RebuildCall>>>,
        seen: RecordingObserver,
    }

    impl Harness {
        fn new(provider: Provider, model: &str, steps: Vec<Script>) -> Self {
            let inner = Arc::new(ScriptTransport::new(steps));
            let resolved = Arc::new(Mutex::new(Vec::new()));
            let rebuilt = Arc::new(Mutex::new(Vec::new()));
            let resolving = Arc::clone(&resolved);
            let resolve: CredentialResolver = Arc::new(move |rejected| {
                // Preflight is a no-op like production; only a
                // forced renewal rotates the token.
                let rotated = rejected.is_some();
                lock(&resolving).push(rejected);
                Box::pin(async move {
                    Ok(UsableCredential {
                        access: if rotated { "new-access" } else { "old-access" }.to_owned(),
                        base: "https://inference-api.nousresearch.com/v1".to_owned(),
                    })
                })
            });
            let rebuilding = Arc::clone(&rebuilt);
            let rebuilt_inner = Arc::clone(&inner);
            let rebuild: TransportFactory = Arc::new(move |slug, base, access, model| {
                lock(&rebuilding).push((
                    slug.to_owned(),
                    base.to_owned(),
                    access.to_owned(),
                    model.to_owned(),
                ));
                Ok(rebuilt_inner.clone() as Arc<dyn Transport>)
            });
            let transport = RefreshingOAuthTransport::with_injected(
                inner.clone() as Arc<dyn Transport>,
                "old-access".to_owned(),
                provider,
                model,
                resolve,
                rebuild,
            );
            Harness {
                transport,
                inner,
                resolved,
                rebuilt,
                seen: RecordingObserver::new(),
            }
        }
    }

    #[tokio::test]
    async fn oauth_chat_retries_only_before_delivery() {
        // 401 before any event: two requests, each event once.
        let harness = Harness::new(
            Provider::Nous,
            "nous/welcome",
            vec![
                Script::Fail(unauthorized()),
                Script::Stream(vec![
                    NormalizedEvent::TextDelta("a".to_owned()),
                    NormalizedEvent::TextDelta("b".to_owned()),
                ]),
            ],
        );
        let req = NormalizedRequest::new("nous/welcome", Vec::new());
        let events = harness
            .transport
            .stream_observed(&req, Some(&harness.seen))
            .await
            .expect("retry succeeds");
        assert_eq!(events.len(), 2);
        assert_eq!(lock(&harness.inner.requests).len(), 2);
        assert_eq!(
            lock(&harness.seen.events).as_slice(),
            &["a".to_owned(), "b".to_owned()]
        );
        assert_eq!(
            lock(&harness.resolved).as_slice(),
            &[None, Some("old-access".to_owned())]
        );

        // One event, then 401: a single request, no replay.
        let harness = Harness::new(
            Provider::Nous,
            "nous/welcome",
            vec![Script::DeliverThenFail(
                NormalizedEvent::TextDelta("a".to_owned()),
                unauthorized(),
            )],
        );
        let req = NormalizedRequest::new("nous/welcome", Vec::new());
        let error = harness
            .transport
            .stream_observed(&req, Some(&harness.seen))
            .await
            .expect_err("no retry after delivery");
        assert_eq!(error.to_string(), "provider error: HTTP 401: invalid token");
        assert_eq!(lock(&harness.inner.requests).len(), 1);
        assert_eq!(lock(&harness.seen.events).as_slice(), &["a".to_owned()]);
        assert_eq!(lock(&harness.resolved).as_slice(), &[None]);
    }

    #[test]
    fn oauth_chat_matches_leading_401_only() {
        for message in ["HTTP 401: invalid token", "HTTP 401 expired"] {
            assert!(
                is_oauth_auth_failure(&TransportError::Provider(message.to_owned())),
                "retry {message}"
            );
        }
        for message in [
            "HTTP 401",
            "HTTP 4010: invalid token",
            "HTTP 403: not entitled",
            "boom HTTP 401: late",
            "",
        ] {
            assert!(
                !is_oauth_auth_failure(&TransportError::Provider(message.to_owned())),
                "no retry {message:?}"
            );
        }
        assert!(!is_oauth_auth_failure(&TransportError::Transport(
            "HTTP 401: connect failed".to_owned()
        )));
    }

    #[tokio::test]
    async fn oauth_chat_strips_routing_prefix_once() {
        // The xAI route strips one routing prefix from the live
        // request and from the rebuilt default model.
        let harness = Harness::new(
            Provider::Xai,
            "xai-oauth/grok-4",
            vec![
                Script::Fail(unauthorized()),
                Script::Stream(vec![NormalizedEvent::TextDelta("a".to_owned())]),
            ],
        );
        let req = NormalizedRequest::new("xai-oauth/grok-4", Vec::new());
        harness
            .transport
            .stream(&req)
            .await
            .expect("retry succeeds");
        assert_eq!(
            lock(&harness.inner.requests).as_slice(),
            &["grok-4".to_owned(), "grok-4".to_owned()]
        );
        assert_eq!(
            lock(&harness.rebuilt).as_slice(),
            &[(
                "xai-oauth".to_owned(),
                "https://inference-api.nousresearch.com/v1".to_owned(),
                "new-access".to_owned(),
                "grok-4".to_owned(),
            )]
        );

        // Nous catalog IDs pass through untouched.
        let harness = Harness::new(
            Provider::Nous,
            "nous/welcome",
            vec![Script::Stream(vec![NormalizedEvent::TextDelta(
                "a".to_owned(),
            )])],
        );
        let req = NormalizedRequest::new("nous/welcome", Vec::new());
        harness.transport.stream(&req).await.expect("streams");
        assert_eq!(
            lock(&harness.inner.requests).as_slice(),
            &["nous/welcome".to_owned()]
        );
        assert!(lock(&harness.rebuilt).is_empty());
    }

    #[test]
    fn oauth_chat_build_refuses_missing_auth() {
        let dir = tempfile::tempdir().expect("tempdir");
        let Err(error) = build(dir.path(), Provider::Nous, "nous/welcome") else {
            panic!("missing auth refuses");
        };
        assert_eq!(error, "Nous OAuth login is not connected");

        hermes_config::atomic_write_with_mode(
            &dir.path().join("auth.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "providers": {"nous": {
                    "access_token": "a",
                    "refresh_token": "g",
                }},
            }))
            .expect("json")
            .as_slice(),
            0o600,
        )
        .expect("write auth");
        assert!(
            build(dir.path(), Provider::Nous, "nous/welcome").is_ok(),
            "stored login builds without network"
        );
    }

    #[test]
    fn oauth_chat_qwen_path_is_home_scoped() {
        assert_eq!(qwen_file_for(Provider::Nous), None);
        assert_eq!(qwen_file_for(Provider::Xai), None);
        if let Some(path) = qwen_file_for(Provider::Qwen) {
            assert!(path.ends_with(".qwen/oauth_creds.json"));
        }
    }

    #[tokio::test]
    async fn oauth_chat_does_not_spend_grant_on_403() {
        let harness = Harness::new(
            Provider::Nous,
            "nous/welcome",
            vec![Script::Fail(forbidden())],
        );
        let req = NormalizedRequest::new("nous/welcome", Vec::new());
        let error = harness
            .transport
            .complete(&req)
            .await
            .expect_err("403 returns directly");
        assert_eq!(error.to_string(), "provider error: HTTP 403: not entitled");
        assert_eq!(lock(&harness.inner.requests).len(), 1);
        // Preflight only: no renewal resolve, no rebuild.
        assert_eq!(lock(&harness.resolved).as_slice(), &[None]);
        assert!(lock(&harness.rebuilt).is_empty());
    }
}
