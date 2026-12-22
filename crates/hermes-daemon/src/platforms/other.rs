//! Shared helpers for the Plan 03 platform factories: scoped setting
//! resolution, the literal webhook path, one production HTTP
//! transport, and the guarded route wrapper (body cap plus a
//! nonblocking per-binding permit).
//!
//! Every helper reads only the factory's [`Boot`]: the profile's
//! `config.yaml` and its isolated secrets. Nothing here reads the
//! process environment or another profile. Config keys resolve
//! under `platforms.<id>.extra` unless a helper names its own spot
//! ([`enabled`] reads `platforms.<id>.enabled`).

// Consumed by the Plan 03 factories starting with P03-02; until then
// the helpers are exercised by this module's tests only.
#![allow(dead_code)]

use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use tokio::sync::Semaphore;

use super::Boot;

/// Default webhook body cap: 1 MiB of actual bytes, chunked bodies
/// included. Providers with a smaller documented limit pass their
/// own cap to [`guard_routes`].
pub(super) const DEFAULT_BODY_LIMIT: usize = 1 << 20;
/// The profile name is not a literal webhook path segment.
pub(super) const ERR_PROFILE_SEGMENT: &str =
    "platforms: profile name is not a valid webhook path segment";
/// A platform id is not a literal webhook path segment.
pub(super) const ERR_PLATFORM_SEGMENT: &str =
    "platforms: platform id is not a valid webhook path segment";
/// The production HTTP transport could not be constructed. The
/// underlying error is dropped: it may embed a request URL.
pub(super) const ERR_TRANSPORT: &str = "platforms: HTTP transport could not be constructed";

/// Longest accepted literal path segment, in bytes.
const MAX_SEGMENT_BYTES: usize = 64;

/// A literal path segment: 1..=64 bytes of ASCII letters, digits,
/// underscore or dash. Anything else — slashes, braces, percent
/// escapes, dots, non-ASCII — is refused, so a segment can never
/// turn into a dynamic route pattern or a second path.
fn is_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment.len() <= MAX_SEGMENT_BYTES
        && segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// One scoped text setting for platform `id`: a nonblank value from
/// the profile's isolated secrets under `env` wins, else the text at
/// `platforms.<id>.extra.<key>` in the profile's `config.yaml`.
/// Blank counts as unset in both spots; a non-text config value
/// counts as unset. Never reads the process environment or another
/// profile.
pub(super) fn setting(boot: &Boot<'_>, id: &str, key: &str, env: &str) -> Option<String> {
    if let Some(value) = boot
        .secrets
        .get(env)
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return Some(value.to_owned());
    }
    boot.config
        .get("platforms")?
        .get(id)?
        .get("extra")?
        .get(key)?
        .as_str()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

/// The explicit enablement at `platforms.<id>.enabled`: a boolean,
/// or the text spellings `true`/`false` (also `1`/`0`, `yes`/`no`,
/// `on`/`off`). Absent, null, or anything else is `None` and leaves
/// the decision to the factory's credential gate. An explicit
/// `Some(false)` wins over every credential.
pub(super) fn enabled(boot: &Boot<'_>, id: &str) -> Option<bool> {
    match boot.config.get("platforms")?.get(id)?.get("enabled")? {
        serde_json::Value::Bool(on) => Some(*on),
        serde_json::Value::String(raw) => parse_flag(raw),
        _ => None,
    }
}

fn parse_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// The one production HTTP transport, or [`ERR_TRANSPORT`].
pub(super) fn transport()
-> Result<Arc<dyn hermes_platforms::transport::HttpTransport>, &'static str> {
    let transport: Arc<dyn hermes_platforms::transport::HttpTransport> =
        Arc::new(hermes_platforms::transport::ReqwestTransport::new().map_err(|_| ERR_TRANSPORT)?);
    Ok(transport)
}

/// The literal webhook path `/webhooks/<id>/<profile>` for this
/// boot's profile. Both segments must be literal (see
/// `is_segment`); there is no dynamic matcher anywhere in the
/// route. Fixed provider suffixes (query-token paths and the like)
/// are composed by the factory that owns them, after this prefix.
pub(super) fn hook_path(boot: &Boot<'_>, id: &str) -> Result<String, &'static str> {
    if !is_segment(id) {
        return Err(ERR_PLATFORM_SEGMENT);
    }
    let profile = boot.profile.name.as_str();
    if !is_segment(profile) {
        return Err(ERR_PROFILE_SEGMENT);
    }
    Ok(format!("/webhooks/{id}/{profile}"))
}

/// Guard one binding's webhook router: cap request bodies at
/// `max_bytes` actual bytes and serialize ingress to one in-flight
/// request per binding.
///
/// - **Body cap.** [`DefaultBodyLimit::max`] bounds what a `Bytes`
///   (or `String`/`Json`) extractor accepts, chunked bodies
///   included: an oversize delivery is refused 413 by the extractor
///   and the handler never runs. Accepted bytes reach the handler
///   exactly, CR/LF and all.
/// - **Permit.** A route-layer middleware acquires the binding's
///   single permit with `try_acquire_owned` — nonblocking — before
///   the handler (and therefore before any body extraction) runs.
///   A concurrent second request is refused 503 at once. The permit
///   is held until the handler settles, which is what makes
///   acknowledged intake (P03-01b) serialize per binding.
///
/// No fallback is attached: unmatched paths stay the gateway's 404,
/// never a provider catch-all. The one exemption is the long-held
/// A2A handler, which must not use this guard: it reserves its own
/// bounded slots before enqueue. That exemption lands with P03-19.
pub(super) fn guard_routes(router: axum::Router, max_bytes: usize) -> axum::Router {
    let permits = Arc::new(Semaphore::new(1));
    router
        .layer(DefaultBodyLimit::max(max_bytes))
        .route_layer(middleware::from_fn_with_state(permits, refuse_when_busy))
}

/// Refuse 503 while the binding's one request is in flight.
async fn refuse_when_busy(
    State(permits): State<Arc<Semaphore>>,
    request: Request,
    next: Next,
) -> Response {
    let _permit = match permits.try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                axum::Json(serde_json::json!({"ok": false})),
            )
                .into_response();
        }
    };
    next.run(request).await
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use axum::Router;
    use axum::body::Bytes;
    use axum::extract::State;
    use axum::http::StatusCode;
    use axum::routing::post;
    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};

    use super::{Boot, guard_routes, hook_path};
    use crate::cron_ticker::ProfileInfo;

    fn profile_info(name: &str, home: &std::path::Path) -> ProfileInfo {
        ProfileInfo {
            name: name.to_owned(),
            home: home.to_path_buf(),
            root: home.to_path_buf(),
            python_root: None,
        }
    }

    #[test]
    fn paths_require_literal_profile() {
        let root = tempfile::tempdir().expect("root");
        let path_for = |profile: &str| -> Result<String, &'static str> {
            let info = profile_info(profile, root.path());
            let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), root.path(), None);
            let config = serde_json::Value::Null;
            let boot = Boot {
                profile: &info,
                config: &config,
                secrets: &secrets,
            };
            hook_path(&boot, "whatsapp_cloud")
        };
        assert_eq!(
            path_for("default"),
            Ok("/webhooks/whatsapp_cloud/default".to_owned())
        );
        assert_eq!(
            path_for("Work_1-x"),
            Ok("/webhooks/whatsapp_cloud/Work_1-x".to_owned())
        );
        for rejected in ["x/{y}", "a/b", "", "a.b", "a%2Fb", "a b", "héllo"] {
            assert!(path_for(rejected).is_err(), "{rejected:?} must be refused");
        }
        assert!(path_for(&"a".repeat(64)).is_ok(), "64 bytes is the bound");
        assert!(path_for(&"a".repeat(65)).is_err(), "65 bytes is refused");
    }

    /// One ingest-recording handler over `Bytes`: records exactly the
    /// bytes extraction delivered and echoes them back.
    async fn ingest(
        State(recorded): State<Arc<Mutex<Vec<Vec<u8>>>>>,
        body: Bytes,
    ) -> (StatusCode, Bytes) {
        recorded.lock().unwrap().push(body.to_vec());
        (StatusCode::OK, body)
    }

    fn chunked(parts: Vec<Vec<u8>>) -> reqwest::Body {
        reqwest::Body::wrap_stream(futures::stream::iter(
            parts.into_iter().map(Ok::<Vec<u8>, std::io::Error>),
        ))
    }

    async fn serve_ephemeral(router: Router) -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("ephemeral bind");
        let addr = listener.local_addr().expect("local addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (format!("http://{addr}"), server)
    }

    #[tokio::test]
    async fn hook_caps_chunked_and_preserves_bytes() {
        let recorded: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
        let app = guard_routes(
            Router::new()
                .route("/webhooks/demo/default", post(ingest))
                .with_state(Arc::clone(&recorded)),
            4,
        );
        let (base, server) = serve_ephemeral(app).await;
        let client = reqwest::Client::new();
        let url = format!("{base}/webhooks/demo/default");

        // One 3-byte chunk incl. CR/LF under a 4-byte cap: accepted,
        // and the handler sees the bytes exactly.
        let accepted = client
            .post(&url)
            .body(chunked(vec![b"a\r\n".to_vec()]))
            .send()
            .await
            .expect("first delivery answered");
        assert_eq!(accepted.status(), 200);
        assert_eq!(
            accepted.bytes().await.expect("echo body").as_ref(),
            b"a\r\n"
        );
        assert_eq!(
            recorded.lock().unwrap().as_slice(),
            [b"a\r\n".to_vec()].as_slice()
        );

        // Two 3-byte chunks (6 actual bytes) over the cap: 413 and
        // the ingest handler never ran.
        let oversize = client
            .post(&url)
            .body(chunked(vec![b"xxx".to_vec(), b"yyy".to_vec()]))
            .send()
            .await
            .expect("second delivery answered");
        assert_eq!(oversize.status(), 413, "chunked bytes over the cap");
        assert_eq!(
            recorded.lock().unwrap().len(),
            1,
            "oversize must not execute ingest"
        );
        server.abort();
    }

    struct GateState {
        recorded: Arc<Mutex<Vec<Vec<u8>>>>,
        entered: tokio::sync::watch::Sender<bool>,
        gate: Arc<tokio::sync::Semaphore>,
    }

    async fn gated_ingest(State(state): State<Arc<GateState>>, body: Bytes) -> (StatusCode, Bytes) {
        state.entered.send_replace(true);
        let _permit = state.gate.clone().acquire_owned().await.expect("gate");
        state.recorded.lock().unwrap().push(body.to_vec());
        (StatusCode::OK, body)
    }

    #[tokio::test]
    async fn guard_routes_serializes_per_binding() {
        let (entered_tx, mut entered_rx) = tokio::sync::watch::channel(false);
        let state = Arc::new(GateState {
            recorded: Arc::new(Mutex::new(Vec::new())),
            entered: entered_tx,
            gate: Arc::new(tokio::sync::Semaphore::new(0)),
        });
        let app = guard_routes(
            Router::new()
                .route("/webhooks/demo/default", post(gated_ingest))
                .with_state(Arc::clone(&state)),
            1024,
        );
        let (base, server) = serve_ephemeral(app).await;
        let client = reqwest::Client::new();
        let url = format!("{base}/webhooks/demo/default");

        let first_client = client.clone();
        let first_url = url.clone();
        let first = tokio::spawn(async move {
            first_client
                .post(&first_url)
                .body("one")
                .send()
                .await
                .expect("first answered")
        });
        tokio::time::timeout(Duration::from_secs(10), entered_rx.wait_for(|v| *v))
            .await
            .expect("first request entered its handler")
            .expect("entered watch stays alive");

        // The permit is held: a concurrent second request is refused
        // before extraction or ingest, without waiting.
        let second = client
            .post(&url)
            .body("two")
            .send()
            .await
            .expect("second answered");
        assert_eq!(second.status(), 503, "one in-flight request per binding");
        assert!(
            state.recorded.lock().unwrap().is_empty(),
            "the refused request never reached ingest"
        );

        state.gate.add_permits(1);
        let first = tokio::time::timeout(Duration::from_secs(10), first)
            .await
            .expect("first completes")
            .expect("first task joins");
        assert_eq!(first.status(), 200);
        assert_eq!(first.bytes().await.expect("first body").as_ref(), b"one");
        assert_eq!(
            state.recorded.lock().unwrap().as_slice(),
            [b"one".to_vec()].as_slice()
        );
        server.abort();
    }
}
