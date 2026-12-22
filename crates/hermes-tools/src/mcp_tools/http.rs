//! Streamable HTTP and legacy SSE transports for MCP servers
//! (plan 08, tasks D1 and D2).
//!
//! The blocking [`Conn`](super::Conn) machinery stays shared: an HTTP
//! connection POSTs one JSON-RPC message per exchange and the worker
//! pushes the parsed reply back into the same bounded inbound queue,
//! so [`Conn::exchange`](super::Conn::exchange) matches replies by
//! JSON-RPC ID exactly as it does for stdio. Streamable replies
//! arrive as JSON or as SSE through [`feed_sse_response`], which
//! queues each `message` event the moment its frame completes —
//! never waiting for the stream to close.
//!
//! Shape: [`connect_http`] parses the endpoint once, builds an
//! explicit no-redirect no-proxy client, and spawns one worker task
//! on the serving runtime's handle. The blocking caller admits each
//! message into a bounded outbound queue (waiting at most until its
//! absolute deadline) and then waits on the shared inbound queue;
//! every POST runs sequentially in admission order with its own
//! independent bounded reader, so one slow reply cannot corrupt
//! another's framing. Dropping the wire aborts the worker (and any
//! GET stream) and fires one best-effort farewell session DELETE.
//!
//! After a Streamable initialize, one optional same-origin GET
//! stream carries session notifications; any GET failure ends that
//! task silently and POST exchanges continue. Explicit `sse`
//! transport (and the initial Streamable→SSE fallback) instead
//! opens the GET stream first, awaits its `endpoint` event, and
//! POSTs JSON-RPC to that same-origin endpoint while `message`
//! events stream back on the GET connection.
//!
//! Nothing here logs or returns raw URLs, response bodies, or
//! configured header values: failures name the server, the HTTP
//! status class, and the failed phase only.

use std::str::FromStr;
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use reqwest::StatusCode;
use reqwest::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use reqwest::redirect::Policy;
use serde_json::Value;

use super::{
    Conn, HttpSettings, MAX_LINE_BYTES, MAX_PENDING_MESSAGES, McpHttpAuth, RpcFailure, SpawnSpec,
    Wire, http_header_is_reserved, http_header_is_valid, initialize_handshake, mcp_notice_text,
    short_error, shutdown_conn,
};

/// SSE framing (plan 08, task D2). Declared by path so D2 stays
/// inside its two owned files; the integrator may lift this to
/// `mcp_tools.rs` once the parallel lanes land.
#[path = "sse.rs"]
mod sse;

use sse::{SseDecoder, SseEvent};

/// Bound on outbound POSTs waiting for admission. Calls are
/// serialized above us, so one slot would do; the slack absorbs a
/// notification immediately followed by its request.
const MAX_HTTP_OUTBOUND: usize = 16;
/// Timeout for the best-effort farewell session DELETE.
const HTTP_DELETE_TIMEOUT: Duration = Duration::from_secs(5);
/// `Accept` on every Streamable HTTP POST: JSON replies now, SSE
/// streams through the D2 reader.
const HTTP_ACCEPT: &str = "application/json, text/event-stream";
/// `Accept` on SSE GET streams (legacy transport and the
/// optional Streamable notification stream).
const SSE_ACCEPT: &str = "text/event-stream";
/// HTTP statuses by which an SSE-only server (or its balancer)
/// rejects the Streamable `initialize` POST: Bad Request, Method
/// Not Allowed, Not Acceptable, Length Required (upstream
/// `_STREAMABLE_REJECT_STATUSES`, `tools/mcp/errors.py`).
const STREAMABLE_REJECT_STATUSES: [u16; 4] = [400, 405, 406, 411];
/// The SDK's opaque mapping of such rejections to JSON-RPC
/// `INTERNAL_ERROR` (`-32603 Server returned an error
/// response`), which qualifies for the fallback the same way.
const SDK_INTERNAL_ERROR_CODE: i64 = -32603;
/// Cap on a carried `Mcp-Session-Id` value (server-supplied).
const MAX_SESSION_ID_CHARS: usize = 512;
/// Cap on a carried `MCP-Protocol-Version` value (server-supplied).
const MAX_PROTOCOL_VERSION_CHARS: usize = 64;

/// An HTTP endpoint parsed once at connect time. Holds the request
/// URL for the client only; it is never logged or echoed into
/// errors (no `Debug`, no `Display`).
#[derive(Clone)]
struct HttpEndpoint {
    url: reqwest::Url,
}

/// Parse and validate one configured endpoint: absolute
/// `http`/`https`, no userinfo, no fragment, no whitespace or
/// controls, a well-formed host with an optional numeric port.
/// Plain HTTP is refused except to owner-configured loopback.
fn parse_http_endpoint(url: &str, server_name: &str) -> Result<HttpEndpoint, String> {
    let invalid = || {
        format!(
            "mcp server '{server_name}' has an invalid HTTP endpoint \
             (must be an absolute http(s) URL without userinfo or fragment); \
             nothing was connected"
        )
    };
    if url.bytes().any(|b| b <= b' ' || b == 0x7f) || url.contains('#') {
        return Err(invalid());
    }
    let Some((scheme, after)) = url.split_once("://") else {
        return Err(invalid());
    };
    let https = scheme.eq_ignore_ascii_case("https");
    let plain_http = scheme.eq_ignore_ascii_case("http");
    if !https && !plain_http {
        return Err(invalid());
    }
    let authority = after.split(['/', '?']).next().unwrap_or_default();
    if authority.is_empty() || authority.contains('@') {
        return Err(invalid());
    }
    let host = split_host(authority).ok_or_else(invalid)?;
    if plain_http && !host_is_loopback(&host) {
        return Err(format!(
            "mcp server '{server_name}' HTTP endpoint uses plain HTTP to a \
             non-loopback host; only https or owner-configured loopback http \
             is allowed; nothing was connected"
        ));
    }
    reqwest::Url::parse(url)
        .map(|url| HttpEndpoint { url })
        .map_err(|_| invalid())
}

/// Host part of an authority (brackets stripped), validating an
/// optional numeric port. `None` never names an endpoint.
fn split_host(authority: &str) -> Option<String> {
    if let Some(rest) = authority.strip_prefix('[') {
        let (inner, after) = rest.split_once(']')?;
        if inner.is_empty() {
            return None;
        }
        if after.is_empty() {
            return Some(inner.to_string());
        }
        let port = after.strip_prefix(':')?;
        if port.parse::<u16>().ok().is_none_or(|port| port == 0) {
            return None;
        }
        return Some(inner.to_string());
    }
    if authority.contains(':') {
        let (host, port) = authority.split_once(':')?;
        if host.is_empty()
            || host.contains(':')
            || port.parse::<u16>().ok().is_none_or(|port| port == 0)
        {
            return None;
        }
        return Some(host.to_string());
    }
    Some(authority.to_string())
}

/// Owner-configured loopback for the plain-HTTP exception:
/// `localhost`, the `127/8` range, and `::1`.
fn host_is_loopback(host: &str) -> bool {
    let lower = host.to_ascii_lowercase();
    if lower == "localhost" || lower == "::1" {
        return true;
    }
    lower.strip_prefix("127.").is_some_and(|rest| {
        !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit() || b == b'.')
    })
}

/// Whether a server-supplied session/protocol value is safe to
/// carry back as a header: short visible ASCII without whitespace.
fn header_token_is_valid(value: &str, max_chars: usize) -> bool {
    let len = value.chars().count();
    len > 0 && len <= max_chars && value.bytes().all(|b| (0x21..=0x7e).contains(&b))
}

/// How the `initialize` POST failed, when it did. Recorded by
/// the worker for the handshake job only, read once by the
/// connect-time Streamable→SSE fallback, never consulted
/// mid-call. A set value proves the handshake never succeeded:
/// one initialize runs per connect, and only its own failure
/// records.
#[derive(Clone, Copy)]
enum InitRejection {
    HttpStatus(u16),
    RpcCode(i64),
}

/// Whether an initialize refusal looks like a transport
/// mismatch rather than a broken server (upstream
/// `_is_streamable_http_rejection`, `tools/mcp/errors.py`):
/// one of the rejection statuses, or the SDK's opaque -32603.
/// Timeouts never record, and auth failures (401/403) never
/// qualify, so a slow or credential-rejecting server is not
/// retried on the wrong transport.
fn is_streamable_http_rejection(rejection: InitRejection) -> bool {
    match rejection {
        InitRejection::HttpStatus(status) => STREAMABLE_REJECT_STATUSES.contains(&status),
        InitRejection::RpcCode(code) => code == SDK_INTERNAL_ERROR_CODE,
    }
}

/// Session state shared between the connection (handshake) and the
/// worker (per-response headers). Short critical sections only;
/// never held across `.await`. No `Debug`: the id is bearer-class.
#[derive(Default)]
struct HttpSession {
    id: Option<String>,
    protocol_version: Option<String>,
    /// A 404 on a sessioned request proved the session gone
    /// server-side; skip the farewell DELETE for it.
    invalidated: bool,
    /// Last validated SSE event id, scoped to `id`: cleared
    /// whenever the session id changes or invalidates, carried
    /// as `Last-Event-ID` only alongside that same session id,
    /// and never replayed after a disconnect.
    last_event_id: Option<String>,
    /// How the `initialize` POST failed, when it did. See
    /// [`InitRejection`].
    init_rejection: Option<InitRejection>,
}

/// One outbound POST: the full JSON-RPC message plus the caller's
/// absolute deadline. No `Debug`: bodies may carry secrets.
struct HttpJob {
    body: Value,
    deadline: Instant,
}

/// Everything the farewell session DELETE needs, taken exactly
/// once in `Drop`. No `Debug`: URL plus credentials.
struct PendingDelete {
    client: reqwest::Client,
    url: reqwest::Url,
    headers: HeaderMap,
    /// Bound OAuth source (D4b), consulted once at drop time
    /// so the DELETE carries the current bearer.
    auth: Option<Arc<dyn McpHttpAuth>>,
    /// Configured server URL passed to the auth source.
    server_url: String,
}

/// The HTTP half of [`Wire`]: a bounded outbound queue feeding a
/// worker task on the serving runtime, session state shared with
/// that worker, and the once-only farewell DELETE. No `Debug`:
/// endpoint URL plus configured credentials.
pub(crate) struct HttpWire {
    jobs: Option<tokio::sync::mpsc::Sender<HttpJob>>,
    worker: Option<tokio::task::JoinHandle<()>>,
    /// The GET stream reader: the transport stream for legacy
    /// SSE, the optional notification stream for Streamable
    /// HTTP. Aborted with the wire; dropped with the session.
    get_stream: Option<tokio::task::JoinHandle<()>>,
    session: Arc<Mutex<HttpSession>>,
    delete: Option<PendingDelete>,
    handle: Option<tokio::runtime::Handle>,
}

impl HttpWire {
    /// Admit one message into the bounded outbound queue, waiting
    /// at most until `deadline`; the reply arrives on the shared
    /// inbound queue. Admission runs through a waiter task spawned
    /// on the serving runtime (the handlers hop to
    /// `spawn_blocking` first, and blocking-pool threads carry an
    /// entered runtime context where `block_on` would panic), so
    /// this works from any thread; the waiter itself applies the
    /// same remaining budget, and the blocking wait re-applies it.
    pub(crate) fn send(
        &self,
        value: &Value,
        deadline: Instant,
        server_name: &str,
    ) -> Result<(), RpcFailure> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(RpcFailure::Timeout);
        }
        let (jobs, handle) = match (&self.jobs, &self.handle) {
            (Some(jobs), Some(handle)) => (jobs.clone(), handle.clone()),
            _ => {
                return Err(RpcFailure::Died(format!(
                    "mcp server '{server_name}' HTTP connection is closed"
                )));
            }
        };
        let job = HttpJob {
            body: value.clone(),
            deadline,
        };
        let (tx, rx) = mpsc::channel::<bool>();
        handle.spawn(async move {
            // `true` admits the message; a closed queue reports
            // `false`. On timeout the waiter just lapses and the
            // blocking wait below expires on the same budget — the
            // exchange loop then classifies its own `Timeout`.
            let admitted = jobs.send_timeout(job, remaining).await.is_ok();
            if admitted || jobs.is_closed() {
                let _ = tx.send(admitted);
            }
        });
        match rx.recv_timeout(remaining) {
            Ok(true) => Ok(()),
            Ok(false) => Err(RpcFailure::Died(format!(
                "mcp server '{server_name}' HTTP worker is gone; connection reset"
            ))),
            Err(_) => Err(RpcFailure::Timeout),
        }
    }

    /// Stop the worker and the GET stream, and close the
    /// queue. The farewell DELETE still fires once when the wire
    /// drops.
    pub(crate) fn shutdown(&mut self) {
        self.jobs.take();
        if let Some(worker) = self.worker.take() {
            worker.abort();
        }
        if let Some(get_stream) = self.get_stream.take() {
            get_stream.abort();
        }
    }
}

impl Drop for HttpWire {
    /// Best-effort session DELETE, once: a live session id is
    /// taken (never retried, never logged) and the DELETE fires on
    /// the serving runtime with a short bounded timeout. Every
    /// teardown failure — no runtime, no live session, a poisoned
    /// lock, a drained runtime swallowing the spawn — is silently
    /// skipped: teardown never panics and never blocks.
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            worker.abort();
        }
        if let Some(get_stream) = self.get_stream.take() {
            get_stream.abort();
        }
        let Some(delete) = self.delete.take() else {
            return;
        };
        let session_id = self.session.lock().ok().and_then(|mut session| {
            if session.invalidated {
                None
            } else {
                session.id.take()
            }
        });
        let (Some(session_id), Some(handle)) = (session_id, self.handle.clone()) else {
            return;
        };
        handle.spawn(async move {
            let mut headers = delete.headers;
            if let Ok(Some(value)) =
                bearer_header_for(delete.auth.as_ref(), &delete.server_url, false).await
            {
                headers.insert(AUTHORIZATION, value);
            }
            let Ok(id) = HeaderValue::from_str(&session_id) else {
                return;
            };
            headers.insert(HeaderName::from_static("mcp-session-id"), id);
            let _ = tokio::time::timeout(HTTP_DELETE_TIMEOUT, async {
                let _ = delete
                    .client
                    .delete(delete.url)
                    .headers(headers)
                    .send()
                    .await;
            })
            .await;
        });
    }
}

/// Worker context: everything the POST loop holds (no `Debug`).
struct WorkerCtx {
    server_name: String,
    client: reqwest::Client,
    url: reqwest::Url,
    headers: HeaderMap,
    session: Arc<Mutex<HttpSession>>,
    inbox: tokio::sync::mpsc::Receiver<HttpJob>,
    outbox: mpsc::SyncSender<Result<Value, String>>,
    /// Bound OAuth bearer source (D4b), consulted per POST so
    /// rotations are picked up without reconnecting.
    auth: Option<Arc<dyn McpHttpAuth>>,
    /// Configured MCP endpoint URL as written in profile
    /// config: the key the auth source validates the request
    /// origin against before releasing a bearer. Never logged.
    server_url: String,
}

/// POST loop: jobs run sequentially in admission order (calls are
/// serialized above us anyway), each with its own independent
/// bounded reader, so one slow reply cannot corrupt another's
/// framing. Ends when the queue closes or the task is aborted.
async fn worker_loop(mut ctx: WorkerCtx) {
    while let Some(job) = ctx.inbox.recv().await {
        worker_job(&ctx, job).await;
    }
}

/// Hand one reply (or fatal failure) to the blocking caller.
/// `try_send`: a full queue means the caller already gave up (its
/// absolute deadline passed), so the reply is dropped rather than
/// wedging the worker.
fn push_outcome(ctx: &WorkerCtx, outcome: Result<Value, String>) {
    let _ = ctx.outbox.try_send(outcome);
}

/// Fetch one bearer header value from a bound auth source
/// (D4b): `Ok(None)` when no source is bound or the source
/// holds no token for this server URL (the request then goes
/// out without an injected bearer). Source errors are
/// flattened and capped ([`short_error`]) so no token
/// material can surface through them; a token that is not
/// header-safe is refused by name and never sent.
async fn bearer_header_for(
    auth: Option<&Arc<dyn McpHttpAuth>>,
    server_url: &str,
    after_401: bool,
) -> Result<Option<HeaderValue>, String> {
    let Some(auth) = auth else {
        return Ok(None);
    };
    let token = auth
        .bearer(server_url, after_401)
        .await
        .map_err(|error| short_error(&error))?;
    match token {
        None => Ok(None),
        Some(token) => HeaderValue::from_str(&format!("Bearer {token}"))
            .map(Some)
            .map_err(|_| "authorization token was not header-safe".to_owned()),
    }
}

/// [`bearer_header_for`] for the POST worker, naming the
/// server in any failure.
async fn bearer_header(ctx: &WorkerCtx, after_401: bool) -> Result<Option<HeaderValue>, String> {
    bearer_header_for(ctx.auth.as_ref(), &ctx.server_url, after_401)
        .await
        .map_err(|detail| {
            format!(
                "mcp server '{}' authorization failed: {detail}",
                ctx.server_name
            )
        })
}

/// Name a failed POST without echoing the URL, headers, or body:
/// reqwest's display strings carry the request URL.
fn http_transport_error(server_name: &str, error: &reqwest::Error) -> String {
    if let Some(status) = error.status() {
        return format!(
            "mcp server '{server_name}' HTTP request failed ({status}); connection reset"
        );
    }
    let kind = if error.is_timeout() {
        "timed out"
    } else if error.is_connect() {
        "connection failed"
    } else if error.is_body() || error.is_decode() {
        "body transfer failed"
    } else {
        "request failed"
    };
    format!("mcp server '{server_name}' HTTP request {kind}; connection reset")
}

/// One POST and its bounded reply read. Quiet expiry (at the
/// caller's absolute deadline) pushes nothing: the caller times
/// out on the same instant and gets the correctly classified
/// `Timeout`. Anything pushed as `Err` is fatal for the
/// connection; the caller drops it and reconnects on the next
/// call. A `tools/call` is never replayed here.
///
/// OAuth bearer (D4b): with an auth source bound, each attempt
/// carries `Authorization: Bearer …` from the source for the
/// configured server URL. A 401 answer before any tool
/// execution refreshes once (`after_401`) and retries the
/// request once — safe for `initialize` and `tools/list`. A
/// 401 on a sent `tools/call` instead refreshes once for the
/// next call and fails this one by name: a sent tool call is
/// never replayed, whatever the status.
async fn worker_job(ctx: &WorkerCtx, job: HttpJob) {
    let remaining = job.deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return;
    }
    let is_tools_call = job.body.get("method").and_then(Value::as_str) == Some("tools/call");
    let mut after_401 = false;
    let mut response = loop {
        let remaining = job.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return;
        }
        // Wire-managed framing wins over configured headers via
        // insert: the handshake requires exactly this `Accept` and a
        // JSON body. (Registration already refuses session, protocol,
        // and host overrides.)
        let mut wire_headers = ctx.headers.clone();
        wire_headers.insert(ACCEPT, HeaderValue::from_static(HTTP_ACCEPT));
        wire_headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        match bearer_header(ctx, after_401).await {
            Ok(Some(value)) => {
                wire_headers.insert(AUTHORIZATION, value);
            }
            Ok(None) => {}
            Err(detail) => {
                push_outcome(ctx, Err(detail));
                return;
            }
        }
        let (session_id, protocol_version, last_event_id) = ctx
            .session
            .lock()
            .map(|session| {
                (
                    session.id.clone(),
                    session.protocol_version.clone(),
                    session.last_event_id.clone(),
                )
            })
            .unwrap_or_default();
        if let Some(id) = session_id
            && let Ok(value) = HeaderValue::from_str(&id)
        {
            wire_headers.insert(HeaderName::from_static("mcp-session-id"), value);
        }
        if let Some(version) = protocol_version
            && let Ok(value) = HeaderValue::from_str(&version)
        {
            wire_headers.insert(HeaderName::from_static("mcp-protocol-version"), value);
        }
        // The resumption id rides only alongside the session id it
        // was scoped to; both were validated before storage.
        if wire_headers.contains_key("mcp-session-id")
            && let Some(last) = last_event_id
            && let Ok(value) = HeaderValue::from_str(&last)
        {
            wire_headers.insert(HeaderName::from_static("last-event-id"), value);
        }
        let request = ctx
            .client
            .post(ctx.url.clone())
            .headers(wire_headers)
            .json(&job.body);
        let sent = match tokio::time::timeout(remaining, request.send()).await {
            Err(_) => return,
            Ok(Err(error)) => {
                push_outcome(ctx, Err(http_transport_error(&ctx.server_name, &error)));
                return;
            }
            Ok(Ok(response)) => response,
        };
        if sent.status() == StatusCode::UNAUTHORIZED && ctx.auth.is_some() {
            if is_tools_call {
                // Refresh once so the next call can succeed; this
                // already-sent tools/call is never replayed.
                let _ = bearer_header(ctx, true).await;
                push_outcome(
                    ctx,
                    Err(format!(
                        "mcp server '{}' authorization required (401); \
                         the tool call was not replayed",
                        ctx.server_name
                    )),
                );
                return;
            }
            if !after_401 {
                // 401 before any tool execution: refresh once
                // and retry this request once with the new bearer.
                after_401 = true;
                continue;
            }
        }
        break sent;
    };
    // Track the latest validated session id before the reply is
    // queued, so the handshake sees it as soon as `exchange`
    // returns. An invalid id is a protocol violation: the id
    // would ride every later request, so the connection resets.
    if let Some(value) = response.headers().get("mcp-session-id") {
        match value.to_str() {
            Ok(id) if header_token_is_valid(id, MAX_SESSION_ID_CHARS) => {
                if let Ok(mut session) = ctx.session.lock() {
                    if session.id.as_deref() != Some(id) {
                        session.last_event_id = None;
                    }
                    session.id = Some(id.to_string());
                }
            }
            _ => {
                push_outcome(
                    ctx,
                    Err(format!(
                        "mcp server '{}' HTTP reply carried an invalid Mcp-Session-Id; \
                         connection reset",
                        ctx.server_name
                    )),
                );
                return;
            }
        }
    }
    let status = response.status();
    if status.is_redirection() {
        push_outcome(
            ctx,
            Err(format!(
                "mcp server '{}' HTTP request refused: server returned redirect \
                 ({status}); redirects are never followed",
                ctx.server_name
            )),
        );
        return;
    }
    if status == StatusCode::NOT_FOUND {
        let had_session = ctx
            .session
            .lock()
            .map(|session| session.id.is_some())
            .unwrap_or(false);
        if had_session {
            if let Ok(mut session) = ctx.session.lock() {
                session.invalidated = true;
                session.id = None;
                session.last_event_id = None;
            }
            push_outcome(
                ctx,
                Err(format!(
                    "mcp server '{}' HTTP session expired (404); disconnected, \
                     will reconnect on the next call",
                    ctx.server_name
                )),
            );
        } else {
            push_outcome(
                ctx,
                Err(format!(
                    "mcp server '{}' HTTP request failed (404 Not Found); \
                     connection reset",
                    ctx.server_name
                )),
            );
        }
        return;
    }
    if status == StatusCode::ACCEPTED {
        // Empty 202s are accepted for notifications and replies:
        // notifications complete here, while request replies
        // stream back on the SSE readers (nothing is queued, so
        // the caller's absolute deadline still governs). A rare
        // non-empty 202 body parses as JSON below.
        match read_capped_body(&mut response, &ctx.server_name, job.deadline).await {
            BodyRead::Done(body) if body.is_empty() => {}
            BodyRead::Done(body) => parse_and_push(ctx, &job, &body),
            BodyRead::Expired => {}
            BodyRead::Failed(detail) => push_outcome(ctx, Err(detail)),
        }
        return;
    }
    if !status.is_success() {
        if job_is_initialize(&job)
            && let Ok(mut session) = ctx.session.lock()
        {
            session.init_rejection = Some(InitRejection::HttpStatus(status.as_u16()));
        }
        let reason = status
            .canonical_reason()
            .map(|reason| format!(" {reason}"))
            .unwrap_or_default();
        push_outcome(
            ctx,
            Err(format!(
                "mcp server '{}' HTTP request failed ({status}{reason}); connection reset",
                ctx.server_name
            )),
        );
        return;
    }
    if reply_is_sse(response.headers()) {
        feed_sse_response(ctx, &job, response).await;
        return;
    }
    match read_capped_body(&mut response, &ctx.server_name, job.deadline).await {
        BodyRead::Done(body) => parse_and_push(ctx, &job, &body),
        BodyRead::Expired => {}
        BodyRead::Failed(detail) => push_outcome(ctx, Err(detail)),
    }
}

/// Whether the job is the `initialize` handshake request, whose
/// failure mode the connect-time fallback reads back.
fn job_is_initialize(job: &HttpJob) -> bool {
    job.body.get("method").and_then(Value::as_str) == Some("initialize")
}

/// Whether a reply's content type frames it as SSE.
fn reply_is_sse(headers: &HeaderMap) -> bool {
    headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase()
        .contains("text/event-stream")
}

/// Remember one SSE-delivered event id for resumption, after
/// validating it as a header token: an unvalidated event id is
/// never carried back. Stored ids stay scoped to the session id
/// they arrived under (see [`HttpSession`]).
fn remember_event_id(session: &Mutex<HttpSession>, event: &SseEvent) {
    let Some(id) = event.id.as_deref() else {
        return;
    };
    if !header_token_is_valid(id, MAX_SESSION_ID_CHARS) {
        return;
    }
    if let Ok(mut session) = session.lock() {
        session.last_event_id = Some(id.to_string());
    }
}

/// Record the JSON-RPC error code carried by an `initialize`
/// reply, so the connect-time fallback can recognize the SDK's
/// opaque -32603 mapping of a Streamable rejection.
fn record_init_rpc_rejection(session: &Mutex<HttpSession>, message: &Value) {
    fn code_of(message: &Value) -> Option<i64> {
        message.get("error")?.get("code")?.as_i64()
    }
    let codes: Vec<i64> = match message {
        Value::Array(items) => items.iter().filter_map(code_of).collect(),
        other => code_of(other).into_iter().collect(),
    };
    let Some(code) = codes.into_iter().next() else {
        return;
    };
    if let Ok(mut session) = session.lock() {
        session.init_rejection = Some(InitRejection::RpcCode(code));
    }
}

/// Outcome of one bounded body read: `Expired` (at the caller's
/// deadline) pushes nothing — the caller classifies its own
/// `Timeout` — while `Failed` carries a named fatal error.
enum BodyRead {
    Done(Vec<u8>),
    Expired,
    Failed(String),
}

/// Read one response body with the NDJSON byte cap enforced during
/// the read (plus a fail-fast on a declared over-cap length),
/// giving up at `deadline`.
async fn read_capped_body(
    response: &mut reqwest::Response,
    server_name: &str,
    deadline: Instant,
) -> BodyRead {
    if response
        .content_length()
        .is_some_and(|len| len > MAX_LINE_BYTES as u64)
    {
        return BodyRead::Failed(format!(
            "mcp server '{server_name}' HTTP reply declared a body larger than the \
             {MAX_LINE_BYTES}-byte cap; connection reset"
        ));
    }
    let mut body = Vec::new();
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return BodyRead::Expired;
        }
        match tokio::time::timeout(remaining, response.chunk()).await {
            Err(_) => return BodyRead::Expired,
            Ok(Err(_)) => {
                return BodyRead::Failed(format!(
                    "mcp server '{server_name}' HTTP reply body transfer failed; \
                     connection reset"
                ));
            }
            Ok(Ok(None)) => return BodyRead::Done(body),
            Ok(Ok(Some(chunk))) => {
                body.extend_from_slice(&chunk);
                if body.len() > MAX_LINE_BYTES {
                    return BodyRead::Failed(format!(
                        "mcp server '{server_name}' HTTP reply exceeded the \
                         {MAX_LINE_BYTES}-byte cap; connection reset"
                    ));
                }
            }
        }
    }
}

/// Queue one parsed JSON reply for the ID-matching exchange loop.
/// Batch replies fan out item by item; a notification's stray body
/// is dropped (nothing waits for it). Non-JSON-RPC shapes are a
/// protocol violation and reset the connection.
fn parse_and_push(ctx: &WorkerCtx, job: &HttpJob, body: &[u8]) {
    if job.body.get("id").is_none() {
        return;
    }
    if body.is_empty() {
        push_outcome(
            ctx,
            Err(format!(
                "mcp server '{}' HTTP reply had an empty body; connection reset",
                ctx.server_name
            )),
        );
        return;
    }
    let message: Value = match serde_json::from_slice(body) {
        Ok(message) => message,
        Err(_) => {
            push_outcome(
                ctx,
                Err(format!(
                    "mcp server '{}' HTTP reply was not valid JSON; connection reset",
                    ctx.server_name
                )),
            );
            return;
        }
    };
    if job_is_initialize(job) {
        record_init_rpc_rejection(&ctx.session, &message);
    }
    if let Some(batch) = message.as_array() {
        for item in batch {
            if item.is_object() {
                push_outcome(ctx, Ok(item.clone()));
            } else {
                push_outcome(
                    ctx,
                    Err(format!(
                        "mcp server '{}' HTTP reply batch held a non-object item; \
                         connection reset",
                        ctx.server_name
                    )),
                );
                return;
            }
        }
        return;
    }
    if !message.is_object() {
        push_outcome(
            ctx,
            Err(format!(
                "mcp server '{}' HTTP reply was not a JSON-RPC object; connection reset",
                ctx.server_name
            )),
        );
        return;
    }
    push_outcome(ctx, Ok(message));
}

/// What one SSE-delivered JSON value did on the shared queue:
/// the POST job's own reply arrived, a value queued for the
/// ID-matching loop (or dropped on a full queue), or the value
/// violated the JSON-RPC shape with the named fatal detail.
enum SseQueueOutcome {
    Matched,
    Queued,
    Violation(String),
}

/// Queue one SSE-delivered JSON value with JSON-reply
/// semantics: objects queue, batches fan out item by item, and
/// anything else is a protocol violation the caller reports in
/// its stream's own way. `want_id` (the POST path) turns the
/// job's own reply into [`SseQueueOutcome::Matched`].
fn queue_sse_message(
    outbox: &mpsc::SyncSender<Result<Value, String>>,
    server_name: &str,
    message: &Value,
    want_id: Option<&Value>,
) -> SseQueueOutcome {
    let is_wanted = |item: &Value| want_id.is_some_and(|id| item.get("id") == Some(id));
    if let Some(batch) = message.as_array() {
        let mut matched = false;
        for item in batch {
            if !item.is_object() {
                return SseQueueOutcome::Violation(format!(
                    "mcp server '{server_name}' SSE message batch held a non-object item; \
                     connection reset"
                ));
            }
            matched = matched || is_wanted(item);
            let _ = outbox.try_send(Ok(item.clone()));
        }
        return if matched {
            SseQueueOutcome::Matched
        } else {
            SseQueueOutcome::Queued
        };
    }
    if !message.is_object() {
        return SseQueueOutcome::Violation(format!(
            "mcp server '{server_name}' SSE message was not a JSON-RPC object; \
             connection reset"
        ));
    }
    let _ = outbox.try_send(Ok(message.clone()));
    if is_wanted(message) {
        SseQueueOutcome::Matched
    } else {
        SseQueueOutcome::Queued
    }
}

/// Feed one Streamable-HTTP reply framed as SSE into the common
/// reader queue immediately: each `message` event parses and
/// queues the moment its frame completes, and the job's own
/// reply (matched by JSON-RPC id) ends the read — the call
/// never waits for the stream to close. Quiet expiry (at the
/// caller's absolute deadline) pushes nothing; anything pushed
/// as `Err` is fatal for the connection. A `tools/call` is
/// never replayed here.
async fn feed_sse_response(ctx: &WorkerCtx, job: &HttpJob, mut response: reqwest::Response) {
    let want_id = job.body.get("id").cloned();
    let wants_reply = want_id.is_some();
    let mut decoder = SseDecoder::new();
    loop {
        let remaining = job.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return;
        }
        match tokio::time::timeout(remaining, response.chunk()).await {
            Err(_) => return,
            Ok(Err(_)) => {
                push_outcome(
                    ctx,
                    Err(format!(
                        "mcp server '{}' SSE reply body transfer failed; connection reset",
                        ctx.server_name
                    )),
                );
                return;
            }
            Ok(Ok(None)) => break,
            Ok(Ok(Some(chunk))) => {
                let events = match decoder.push(&chunk) {
                    Ok(events) => events,
                    Err(detail) => {
                        push_outcome(ctx, Err(detail));
                        return;
                    }
                };
                for event in events {
                    if event.event != "message" {
                        continue;
                    }
                    remember_event_id(&ctx.session, &event);
                    let message: Value = match serde_json::from_str(&event.data) {
                        Ok(message) => message,
                        Err(_) => {
                            push_outcome(
                                ctx,
                                Err(format!(
                                    "mcp server '{}' SSE message was not valid JSON; \
                                     connection reset",
                                    ctx.server_name
                                )),
                            );
                            return;
                        }
                    };
                    if job_is_initialize(job) {
                        record_init_rpc_rejection(&ctx.session, &message);
                    }
                    match queue_sse_message(
                        &ctx.outbox,
                        &ctx.server_name,
                        &message,
                        want_id.as_ref(),
                    ) {
                        SseQueueOutcome::Matched => return,
                        SseQueueOutcome::Queued => {}
                        SseQueueOutcome::Violation(detail) => {
                            push_outcome(ctx, Err(detail));
                            return;
                        }
                    }
                }
            }
        }
    }
    if wants_reply {
        push_outcome(
            ctx,
            Err(format!(
                "mcp server '{}' SSE reply stream closed without a reply; connection reset",
                ctx.server_name
            )),
        );
    }
}

/// Store the negotiated protocol version from the initialize
/// result; later requests carry it as `MCP-Protocol-Version`. A
/// missing or unsafe value is a protocol violation: without it the
/// wire cannot speak for the session.
fn store_protocol_version(
    session: &Mutex<HttpSession>,
    server_name: &str,
    result: &Value,
) -> Result<(), String> {
    let version = result
        .get("protocolVersion")
        .and_then(Value::as_str)
        .unwrap_or("");
    if !header_token_is_valid(version, MAX_PROTOCOL_VERSION_CHARS) {
        return Err(format!(
            "mcp server '{server_name}' HTTP initialize returned no usable \
             protocolVersion; connection reset"
        ));
    }
    if let Ok(mut session) = session.lock() {
        session.protocol_version = Some(version.to_string());
    }
    Ok(())
}

/// The serving runtime's handle for spawning the wire's tasks,
/// captured by the async handlers before they hop to
/// `spawn_blocking` (which runs without a runtime context).
fn serving_handle(spec: &SpawnSpec, server_name: &str) -> Result<tokio::runtime::Handle, String> {
    spec.call_handle
        .lock()
        .ok()
        .and_then(|slot| slot.clone())
        .ok_or_else(|| {
            format!(
                "mcp server '{server_name}' HTTP transport needs the serving Tokio runtime; \
                 calls must run under the registry dispatcher; nothing was connected"
            )
        })
}

/// Configured headers, re-validated at connect (registration is
/// the gate; this is defense in depth — a reserved or
/// control-carrying header is refused, never sent), plus the
/// explicit no-redirect no-proxy client shared by both HTTP
/// transports. Names and values are validated before conversion,
/// so these cannot fail; the fallbacks name the refusal instead
/// of panicking.
fn build_http_client(
    server_name: &str,
    http: &HttpSettings,
) -> Result<(reqwest::Client, HeaderMap), String> {
    let mut headers = HeaderMap::new();
    for (header_name, header_value) in &http.headers {
        // A bound OAuth source owns `Authorization` (D4b): a
        // static configured value is dropped so it can never
        // ride alongside (or instead of) the injected bearer.
        if http.auth.is_some() && header_name.eq_ignore_ascii_case("authorization") {
            continue;
        }
        if http_header_is_reserved(header_name) || !http_header_is_valid(header_name, header_value)
        {
            return Err(format!(
                "mcp server '{server_name}' carries refused header '{}'; nothing was connected",
                mcp_notice_text(header_name)
            ));
        }
        let (Ok(name), Ok(value)) = (
            HeaderName::from_str(&header_name.to_ascii_lowercase()),
            HeaderValue::from_str(header_value),
        ) else {
            return Err(format!(
                "mcp server '{server_name}' carries refused header '{}'; nothing was connected",
                mcp_notice_text(header_name)
            ));
        };
        headers.insert(name, value);
    }
    let client = reqwest::Client::builder()
        .redirect(Policy::none())
        .no_proxy()
        .connect_timeout(http.connect_timeout)
        .read_timeout(http.read_timeout)
        .build()
        .map_err(|error| {
            format!("mcp server '{server_name}' HTTP client failed to build: {error}")
        })?;
    Ok((client, headers))
}

/// Open an HTTP connection for `spec`: explicit `sse` transport
/// goes to [`connect_sse`], anything else tries Streamable HTTP
/// first. On a Streamable handshake refusal that matches
/// [`is_streamable_http_rejection`] — and only then, with the
/// handshake never succeeded and strict header mode off — the
/// connect retries once over legacy SSE. A failure before
/// discovery affects only the named server: registration already
/// succeeded, and the next call reconnects from scratch.
pub(crate) fn connect_http(spec: &SpawnSpec, deadline: Instant) -> Result<Conn, String> {
    let name = spec.name.clone();
    let http = spec.http.as_ref().ok_or_else(|| {
        format!("mcp server '{name}' has no HTTP settings; nothing was connected")
    })?;
    if http.transport == "sse" {
        return connect_sse(spec, &name, http, deadline);
    }
    let endpoint = parse_http_endpoint(&http.url, &name)?;
    let handle = serving_handle(spec, &name)?;
    let (client, headers) = build_http_client(&name, http)?;
    let (jobs_tx, jobs_rx) = tokio::sync::mpsc::channel::<HttpJob>(MAX_HTTP_OUTBOUND);
    let (tx, rx) = mpsc::sync_channel::<Result<Value, String>>(MAX_PENDING_MESSAGES);
    let session = Arc::new(Mutex::new(HttpSession::default()));
    let stream_outbox = tx.clone();
    let worker = handle.spawn(worker_loop(WorkerCtx {
        server_name: name.clone(),
        client: client.clone(),
        url: endpoint.url.clone(),
        headers: headers.clone(),
        session: Arc::clone(&session),
        inbox: jobs_rx,
        outbox: tx,
        auth: http.auth.clone(),
        server_url: http.url.clone(),
    }));
    let mut conn = Conn {
        server_name: name.clone(),
        wire: Wire::Http(HttpWire {
            jobs: Some(jobs_tx),
            worker: Some(worker),
            get_stream: None,
            session: Arc::clone(&session),
            delete: Some(PendingDelete {
                client: client.clone(),
                url: endpoint.url.clone(),
                headers: headers.clone(),
                auth: http.auth.clone(),
                server_url: http.url.clone(),
            }),
            handle: Some(handle.clone()),
        }),
        rx,
        next_id: 0,
    };
    match initialize_handshake(&mut conn, &name, spec.timeout, deadline) {
        Ok(result) => {
            if let Err(detail) = store_protocol_version(&session, &name, &result) {
                shutdown_conn(conn);
                return Err(detail);
            }
            // The optional notification stream opens only after
            // the handshake proves the session live.
            if let Wire::Http(wire) = &mut conn.wire {
                wire.get_stream = Some(handle.spawn(get_stream_task(GetStreamCtx {
                    server_name: name.clone(),
                    client,
                    url: endpoint.url,
                    headers,
                    session: Arc::clone(&session),
                    outbox: stream_outbox,
                    read_timeout: http.read_timeout,
                    auth: http.auth.clone(),
                    server_url: http.url.clone(),
                })));
            }
            Ok(conn)
        }
        Err(detail) => {
            let rejection = session.lock().ok().and_then(|held| held.init_rejection);
            shutdown_conn(conn);
            if !http.strict_redirect_headers && rejection.is_some_and(is_streamable_http_rejection)
            {
                return match connect_sse(spec, &name, http, deadline) {
                    Ok(conn) => Ok(conn),
                    Err(sse_detail) => Err(format!(
                        "mcp server '{name}': both Streamable HTTP and SSE transports failed \
                         (Streamable HTTP: {detail}; SSE: {sse_detail})"
                    )),
                };
            }
            Err(detail)
        }
    }
}

/// Open a legacy SSE connection: refuse strict header mode, GET
/// the configured URL as an event stream, await its `endpoint`
/// event, and POST JSON-RPC to that same-origin endpoint while
/// `message` events stream back on the GET connection. Serves
/// explicit `sse` transport and the initial Streamable→SSE
/// fallback; a failure names the server and the phase, and
/// connects nothing.
fn connect_sse(
    spec: &SpawnSpec,
    server_name: &str,
    http: &HttpSettings,
    deadline: Instant,
) -> Result<Conn, String> {
    if http.strict_redirect_headers {
        return Err(format!(
            "mcp server '{server_name}': strict_redirect_headers is not supported on the SSE \
             transport; nothing was connected"
        ));
    }
    let endpoint = parse_http_endpoint(&http.url, server_name)?;
    let handle = serving_handle(spec, server_name)?;
    let (client, headers) = build_http_client(server_name, http)?;
    // The endpoint wait runs on the serving runtime (blocking
    // threads must not `block_on`); the waiter pattern matches
    // `HttpWire::send`. The open stream — response plus decoder
    // state — crosses back so no already-read byte is lost; a
    // late success after our own timeout just drops it.
    let (tx, rx) = mpsc::channel::<Result<OpenedSseStream, String>>();
    let open = (
        client.clone(),
        endpoint.url.clone(),
        headers.clone(),
        server_name.to_string(),
        spec.timeout,
        http.auth.clone(),
        http.url.clone(),
    );
    handle.spawn(async move {
        let opened = sse_open_stream(
            open.0, open.1, open.2, open.3, open.4, deadline, open.5, open.6,
        )
        .await;
        let _ = tx.send(opened);
    });
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(format!(
            "mcp server '{server_name}' SSE endpoint wait timed out after {:?}; \
             nothing was connected",
            spec.timeout
        ));
    }
    let opened = match rx.recv_timeout(remaining) {
        Ok(Ok(opened)) => opened,
        Ok(Err(detail)) => return Err(detail),
        Err(_) => {
            return Err(format!(
                "mcp server '{server_name}' SSE endpoint wait timed out after {:?}; \
                 nothing was connected",
                spec.timeout
            ));
        }
    };
    let (jobs_tx, jobs_rx) = tokio::sync::mpsc::channel::<HttpJob>(MAX_HTTP_OUTBOUND);
    let (tx, rx) = mpsc::sync_channel::<Result<Value, String>>(MAX_PENDING_MESSAGES);
    let session = Arc::new(Mutex::new(HttpSession::default()));
    let worker = handle.spawn(worker_loop(WorkerCtx {
        server_name: server_name.to_string(),
        client,
        url: opened.post_url,
        headers,
        session: Arc::clone(&session),
        inbox: jobs_rx,
        outbox: tx.clone(),
        auth: http.auth.clone(),
        server_url: http.url.clone(),
    }));
    let reader = handle.spawn(sse_reader_task(SseReaderCtx {
        server_name: server_name.to_string(),
        response: opened.response,
        decoder: opened.decoder,
        session: Arc::clone(&session),
        outbox: tx,
        read_timeout: http.read_timeout,
    }));
    let mut conn = Conn {
        server_name: server_name.to_string(),
        wire: Wire::Http(HttpWire {
            jobs: Some(jobs_tx),
            worker: Some(worker),
            get_stream: Some(reader),
            session: Arc::clone(&session),
            // Legacy SSE carries no session id: no farewell
            // DELETE exists, and dropping the wire closes the
            // GET stream the session lives on.
            delete: None,
            handle: Some(handle),
        }),
        rx,
        next_id: 0,
    };
    match initialize_handshake(&mut conn, server_name, spec.timeout, deadline) {
        Ok(result) => {
            if let Err(detail) = store_protocol_version(&session, server_name, &result) {
                shutdown_conn(conn);
                return Err(detail);
            }
            Ok(conn)
        }
        Err(detail) => {
            shutdown_conn(conn);
            Err(detail)
        }
    }
}

/// The opened legacy SSE stream: the validated POST endpoint
/// plus the live GET response and the decoder already holding
/// any bytes read past the `endpoint` event.
struct OpenedSseStream {
    post_url: reqwest::Url,
    response: reqwest::Response,
    decoder: SseDecoder,
}

/// GET the configured URL as an event stream and await its
/// `endpoint` event, resolving the POST endpoint against the
/// configured URL. Deadline-bounded; anything else the stream
/// carries first is ignored.
#[allow(clippy::too_many_arguments)] // one-shot opener; params mirror the connect inputs
async fn sse_open_stream(
    client: reqwest::Client,
    url: reqwest::Url,
    headers: HeaderMap,
    server_name: String,
    tool_timeout: Duration,
    deadline: Instant,
    auth: Option<Arc<dyn McpHttpAuth>>,
    server_url: String,
) -> Result<OpenedSseStream, String> {
    let timed_out = || {
        format!(
            "mcp server '{server_name}' SSE endpoint wait timed out after {tool_timeout:?}; \
             nothing was connected"
        )
    };
    // The GET is safe to retry: a 401 with a bound auth
    // source refreshes once and reopens with the new bearer
    // (D4b), still before any tool execution.
    let mut after_401 = false;
    let mut response = loop {
        let mut get_headers = headers.clone();
        get_headers.insert(ACCEPT, HeaderValue::from_static(SSE_ACCEPT));
        match bearer_header_for(auth.as_ref(), &server_url, after_401).await {
            Ok(Some(value)) => {
                get_headers.insert(AUTHORIZATION, value);
            }
            Ok(None) => {}
            Err(detail) => {
                return Err(format!(
                    "mcp server '{server_name}' authorization failed: {detail}"
                ));
            }
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(timed_out());
        }
        let send = client.get(url.clone()).headers(get_headers).send();
        let sent = match tokio::time::timeout(remaining, send).await {
            Err(_) => return Err(timed_out()),
            Ok(Err(error)) => return Err(http_transport_error(&server_name, &error)),
            Ok(Ok(response)) => response,
        };
        if sent.status() == StatusCode::UNAUTHORIZED && auth.is_some() && !after_401 {
            after_401 = true;
            continue;
        }
        break sent;
    };
    let status = response.status();
    if status.is_redirection() {
        return Err(format!(
            "mcp server '{server_name}' SSE stream request refused: server returned redirect \
             ({status}); redirects are never followed"
        ));
    }
    if !status.is_success() {
        let reason = status
            .canonical_reason()
            .map(|reason| format!(" {reason}"))
            .unwrap_or_default();
        return Err(format!(
            "mcp server '{server_name}' SSE stream request failed ({status}{reason}); \
             nothing was connected"
        ));
    }
    let mut decoder = SseDecoder::new();
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(timed_out());
        }
        match tokio::time::timeout(remaining, response.chunk()).await {
            Err(_) => return Err(timed_out()),
            Ok(Err(_)) => {
                return Err(format!(
                    "mcp server '{server_name}' SSE stream body transfer failed; \
                     nothing was connected"
                ));
            }
            Ok(Ok(None)) => {
                return Err(format!(
                    "mcp server '{server_name}' SSE stream closed before the endpoint event \
                     arrived; nothing was connected"
                ));
            }
            Ok(Ok(Some(chunk))) => {
                let events = decoder.push(&chunk)?;
                for event in events {
                    if event.event != "endpoint" {
                        continue;
                    }
                    let post_url = resolve_sse_endpoint(&url, &event.data, &server_name)?;
                    return Ok(OpenedSseStream {
                        post_url,
                        response,
                        decoder,
                    });
                }
            }
        }
    }
}

/// Resolve the legacy SSE `endpoint` event payload against the
/// configured URL, requiring an exact origin match (scheme,
/// host, port) and refusing userinfo: anything else is refused
/// before any request is sent there.
fn resolve_sse_endpoint(
    configured: &reqwest::Url,
    payload: &str,
    server_name: &str,
) -> Result<reqwest::Url, String> {
    let refused = |why: &str| {
        format!(
            "mcp server '{server_name}' SSE endpoint refused ({why}); no request was sent \
             there; nothing was connected"
        )
    };
    let trimmed = payload.trim();
    if trimmed.is_empty() {
        return Err(refused("the endpoint event carried no endpoint"));
    }
    let url = configured
        .join(trimmed)
        .map_err(|_| refused("the endpoint event carried an unusable endpoint"))?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(refused("the endpoint is not an http(s) URL"));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(refused("the endpoint carries userinfo"));
    }
    let same_origin = url.scheme() == configured.scheme()
        && url.host_str().map(str::to_ascii_lowercase)
            == configured.host_str().map(str::to_ascii_lowercase)
        && url.port_or_known_default() == configured.port_or_known_default();
    if !same_origin {
        return Err(refused(
            "the endpoint origin differs from the configured endpoint origin",
        ));
    }
    Ok(url)
}

/// Reader context for the legacy SSE transport GET stream: the
/// live response plus the decoder handed over by the endpoint
/// wait. No `Debug`: the session id is bearer-class.
struct SseReaderCtx {
    server_name: String,
    response: reqwest::Response,
    decoder: SseDecoder,
    session: Arc<Mutex<HttpSession>>,
    outbox: mpsc::SyncSender<Result<Value, String>>,
    read_timeout: Duration,
}

/// Consume `message` events from the legacy SSE transport
/// stream into the common reader queue. A legacy SSE session
/// cannot continue without its GET: any end — close, error,
/// idle timeout, or protocol violation — queues one fatal error
/// so the pending exchange fails and the next call reconnects
/// from scratch.
async fn sse_reader_task(mut ctx: SseReaderCtx) {
    let fatal = |server_name: &str, what: &str| {
        format!("mcp server '{server_name}' SSE stream {what}; connection reset")
    };
    loop {
        match tokio::time::timeout(ctx.read_timeout, ctx.response.chunk()).await {
            Err(_) => {
                let _ = ctx.outbox.try_send(Err(fatal(
                    &ctx.server_name,
                    "went idle past the read timeout",
                )));
                return;
            }
            Ok(Err(_)) => {
                let _ = ctx
                    .outbox
                    .try_send(Err(fatal(&ctx.server_name, "body transfer failed")));
                return;
            }
            Ok(Ok(None)) => {
                let _ = ctx.outbox.try_send(Err(fatal(&ctx.server_name, "closed")));
                return;
            }
            Ok(Ok(Some(chunk))) => {
                let events = match ctx.decoder.push(&chunk) {
                    Ok(events) => events,
                    Err(detail) => {
                        let _ = ctx.outbox.try_send(Err(detail));
                        return;
                    }
                };
                for event in events {
                    if event.event != "message" {
                        continue;
                    }
                    remember_event_id(&ctx.session, &event);
                    let message: Value = match serde_json::from_str(&event.data) {
                        Ok(message) => message,
                        Err(_) => {
                            let _ = ctx.outbox.try_send(Err(fatal(
                                &ctx.server_name,
                                "message was not valid JSON",
                            )));
                            return;
                        }
                    };
                    if let SseQueueOutcome::Violation(detail) =
                        queue_sse_message(&ctx.outbox, &ctx.server_name, &message, None)
                    {
                        let _ = ctx.outbox.try_send(Err(detail));
                        return;
                    }
                }
            }
        }
    }
}

/// Context for the optional Streamable notification GET
/// stream. No `Debug`: URL plus configured credentials.
struct GetStreamCtx {
    server_name: String,
    client: reqwest::Client,
    url: reqwest::Url,
    headers: HeaderMap,
    session: Arc<Mutex<HttpSession>>,
    outbox: mpsc::SyncSender<Result<Value, String>>,
    read_timeout: Duration,
    /// Bound OAuth bearer source (D4b) for the opening GET.
    auth: Option<Arc<dyn McpHttpAuth>>,
    /// Configured server URL passed to the auth source.
    server_url: String,
}

/// Read the optional same-origin notification GET stream into
/// the common reader queue. The stream is best-effort: any
/// failure — refusal (a 405 closes it at once), close, error,
/// idle timeout, or malformed event — ends this task silently
/// and POST exchanges continue. The task is never reopened, so
/// nothing replays after a disconnect.
async fn get_stream_task(ctx: GetStreamCtx) {
    let mut get_headers = ctx.headers.clone();
    get_headers.insert(ACCEPT, HeaderValue::from_static(SSE_ACCEPT));
    // Best-effort stream: a bearer failure simply leaves the
    // stream unopened, exactly like every other GET failure.
    if let Ok(Some(value)) = bearer_header_for(ctx.auth.as_ref(), &ctx.server_url, false).await {
        get_headers.insert(AUTHORIZATION, value);
    }
    let (session_id, protocol_version) = ctx
        .session
        .lock()
        .map(|session| (session.id.clone(), session.protocol_version.clone()))
        .unwrap_or_default();
    if let Some(id) = session_id
        && let Ok(value) = HeaderValue::from_str(&id)
    {
        get_headers.insert(HeaderName::from_static("mcp-session-id"), value);
    }
    if let Some(version) = protocol_version
        && let Ok(value) = HeaderValue::from_str(&version)
    {
        get_headers.insert(HeaderName::from_static("mcp-protocol-version"), value);
    }
    let send = ctx.client.get(ctx.url.clone()).headers(get_headers).send();
    let mut response = match tokio::time::timeout(ctx.read_timeout, send).await {
        Ok(Ok(response)) => response,
        _ => return,
    };
    if response.status() != StatusCode::OK || !reply_is_sse(response.headers()) {
        return;
    }
    let mut decoder = SseDecoder::new();
    loop {
        match tokio::time::timeout(ctx.read_timeout, response.chunk()).await {
            Err(_) | Ok(Err(_)) | Ok(Ok(None)) => return,
            Ok(Ok(Some(chunk))) => {
                let events = match decoder.push(&chunk) {
                    Ok(events) => events,
                    Err(_) => return,
                };
                for event in events {
                    if event.event != "message" {
                        continue;
                    }
                    remember_event_id(&ctx.session, &event);
                    let Ok(message) = serde_json::from_str::<Value>(&event.data) else {
                        return;
                    };
                    if matches!(
                        queue_sse_message(&ctx.outbox, &ctx.server_name, &message, None),
                        SseQueueOutcome::Violation(_)
                    ) {
                        return;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        DEFAULT_MCP_CONNECT_TIMEOUT_SECS, McpHttpAuth, McpServerConfig, mcp_http_read_timeout,
    };
    use crate::registry::HermesToolRegistry;
    use hermes_contracts::{ToolCall, ToolRegistry as _};
    use serde_json::{Value, json};
    use std::collections::HashMap;
    use std::net::SocketAddr;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    struct RecordedRequest {
        method: String,
        path: String,
        headers: HashMap<String, String>,
        body: Vec<u8>,
    }

    impl RecordedRequest {
        fn rpc_method(&self) -> Option<String> {
            serde_json::from_slice::<Value>(&self.body)
                .ok()?
                .get("method")?
                .as_str()
                .map(str::to_string)
        }

        fn header(&self, name: &str) -> Option<&str> {
            self.headers.get(name).map(String::as_str)
        }
    }

    struct FakeResponse {
        status: u16,
        reason: &'static str,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    }

    type Responder = Arc<dyn Fn(&RecordedRequest) -> FakeResponse + Send + Sync>;

    struct FakeHttpServer {
        addr: SocketAddr,
        requests: Arc<Mutex<Vec<RecordedRequest>>>,
    }

    async fn serve_one(
        socket: tokio::net::TcpStream,
        requests: Arc<Mutex<Vec<RecordedRequest>>>,
        respond: Responder,
    ) {
        let (reader_half, mut writer_half) = socket.into_split();
        let mut reader = BufReader::new(reader_half);
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line).await {
                Ok(0) => break,
                Ok(_) => {}
                Err(_) => break,
            }
            let line = line.trim_end().to_string();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.splitn(3, ' ');
            let method = parts.next().unwrap_or("").to_string();
            let path = parts.next().unwrap_or("").to_string();
            let mut headers = HashMap::new();
            let mut content_length: usize = 0;
            loop {
                let mut header_line = String::new();
                match reader.read_line(&mut header_line).await {
                    Ok(0) => break,
                    Ok(_) => {}
                    Err(_) => break,
                }
                let header_line = header_line.trim_end();
                if header_line.is_empty() {
                    break;
                }
                if let Some((name, value)) = header_line.split_once(':') {
                    let key = name.trim().to_ascii_lowercase();
                    if key == "content-length" {
                        content_length = value.trim().parse().unwrap_or(0);
                    }
                    headers.insert(key, value.trim().to_string());
                }
            }
            if content_length > 64 * 1024 * 1024 {
                break;
            }
            let mut body = vec![0u8; content_length];
            if content_length > 0
                && let Err(_) = tokio::io::AsyncReadExt::read_exact(&mut reader, &mut body).await
            {
                break;
            }
            let recorded = RecordedRequest {
                method,
                path,
                headers,
                body,
            };
            let response = respond(&recorded);
            requests.lock().expect("requests lock").push(recorded);
            let mut head = format!(
                "HTTP/1.1 {} {}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n",
                response.status,
                response.reason,
                response.body.len()
            );
            for (name, value) in &response.headers {
                head.push_str(&format!("{name}: {value}\r\n"));
            }
            head.push_str("\r\n");
            if writer_half.write_all(head.as_bytes()).await.is_err() {
                break;
            }
            if writer_half.write_all(&response.body).await.is_err() {
                break;
            }
            if writer_half.flush().await.is_err() {
                break;
            }
        }
    }

    async fn start_fake_server(respond: Responder) -> FakeHttpServer {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let requests: Arc<Mutex<Vec<RecordedRequest>>> = Arc::new(Mutex::new(Vec::new()));
        let pending = Arc::clone(&requests);
        tokio::spawn(async move {
            loop {
                let Ok((socket, _)) = listener.accept().await else {
                    break;
                };
                let pending = Arc::clone(&pending);
                let respond = Arc::clone(&respond);
                tokio::spawn(async move { serve_one(socket, pending, respond).await });
            }
        });
        FakeHttpServer { addr, requests }
    }

    fn json_response(id: Value, result: Value, headers: Vec<(String, String)>) -> FakeResponse {
        let body = json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string();
        FakeResponse {
            status: 200,
            reason: "OK",
            headers,
            body: body.into_bytes(),
        }
    }

    fn mcp_responder() -> Responder {
        Arc::new(|request: &RecordedRequest| -> FakeResponse {
            if request.method == "DELETE" && request.path == "/mcp" {
                return FakeResponse {
                    status: 200,
                    reason: "OK",
                    headers: Vec::new(),
                    body: Vec::new(),
                };
            }
            if request.method != "POST" || request.path != "/mcp" {
                return FakeResponse {
                    status: 404,
                    reason: "Not Found",
                    headers: Vec::new(),
                    body: Vec::new(),
                };
            }
            let message: Value = serde_json::from_slice(&request.body).unwrap_or(Value::Null);
            let method = message.get("method").and_then(Value::as_str).unwrap_or("");
            let id = message.get("id").cloned().unwrap_or(Value::Null);
            match method {
                "initialize" => json_response(
                    id,
                    json!({
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "serverInfo": {"name": "fake-http", "version": "0.1"},
                    }),
                    vec![("Mcp-Session-Id".to_string(), "test-session-1".to_string())],
                ),
                "notifications/initialized" => FakeResponse {
                    status: 202,
                    reason: "Accepted",
                    headers: Vec::new(),
                    body: Vec::new(),
                },
                "tools/list" => {
                    if request.header("mcp-session-id") != Some("test-session-1") {
                        return FakeResponse {
                            status: 400,
                            reason: "Bad Request",
                            headers: Vec::new(),
                            body: Vec::new(),
                        };
                    }
                    json_response(
                        id,
                        json!({"tools": [{
                            "name": "echo",
                            "description": "Echo the text",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"text": {"type": "string"}},
                                "required": ["text"],
                            },
                        }]}),
                        Vec::new(),
                    )
                }
                "tools/call" => {
                    if request.header("mcp-session-id") != Some("test-session-1") {
                        return FakeResponse {
                            status: 400,
                            reason: "Bad Request",
                            headers: Vec::new(),
                            body: Vec::new(),
                        };
                    }
                    let text = message
                        .pointer("/params/arguments/text")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    json_response(
                        id,
                        json!({
                            "content": [{"type": "text", "text": format!("echo:{text}")}],
                            "isError": false,
                        }),
                        Vec::new(),
                    )
                }
                _ => {
                    let body = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": {"code": -32601, "message": "method not found"},
                    })
                    .to_string();
                    FakeResponse {
                        status: 200,
                        reason: "OK",
                        headers: Vec::new(),
                        body: body.into_bytes(),
                    }
                }
            }
        })
    }

    async fn dispatch(registry: &HermesToolRegistry, name: &str, args: Value) -> Value {
        registry
            .dispatch(ToolCall {
                name: name.to_string(),
                arguments: args,
            })
            .await
            .expect("dispatch returns an envelope")
    }

    fn http_config(name: &str, server: &FakeHttpServer) -> McpServerConfig {
        McpServerConfig {
            name: name.to_string(),
            command: String::new(),
            args: Vec::new(),
            env: std::collections::BTreeMap::new(),
            timeout: Duration::from_secs(15),
            enabled: true,
            url: Some(format!("http://{}/mcp", server.addr)),
            transport: None,
            headers: std::collections::BTreeMap::new(),
            connect_timeout: Duration::from_secs(DEFAULT_MCP_CONNECT_TIMEOUT_SECS),
            read_timeout: mcp_http_read_timeout(Duration::from_secs(15)),
            strict_redirect_headers: false,
            ssl_verify: true,
            client_cert: None,
            client_key: None,
        }
    }

    /// Wire assertions for [`http_json_initialize_list_call`]:
    /// every POST negotiates JSON-with-SSE-fallback and carries
    /// configured headers; the session and negotiated protocol
    /// version propagate after initialize answers.
    fn assert_post_wiring(requests: &[RecordedRequest]) {
        let posts: Vec<&RecordedRequest> = requests.iter().filter(|r| r.method == "POST").collect();
        assert!(
            posts.len() >= 4,
            "expected initialize, initialized, list, call posts, got {}",
            posts.len()
        );
        for post in &posts {
            assert_eq!(
                post.header("accept"),
                Some("application/json, text/event-stream"),
                "every POST negotiates JSON with an SSE fallback"
            );
            assert_eq!(
                post.header("x-test-auth"),
                Some("s3cret-value"),
                "configured headers ride every POST"
            );
        }
        let initialize = posts
            .iter()
            .find(|post| post.rpc_method().as_deref() == Some("initialize"))
            .expect("initialize post");
        assert_eq!(
            initialize.header("mcp-session-id"),
            None,
            "no session exists before initialize answers"
        );
        for post in posts
            .iter()
            .filter(|post| post.rpc_method().as_deref() == Some("tools/list"))
        {
            assert_eq!(
                post.header("mcp-session-id"),
                Some("test-session-1"),
                "session propagates after initialize"
            );
            assert_eq!(
                post.header("mcp-protocol-version"),
                Some("2025-03-26"),
                "negotiated protocol version propagates after initialize"
            );
        }
        assert!(
            posts
                .iter()
                .any(|post| post.rpc_method().as_deref() == Some("tools/list")),
            "a tools/list post must exist"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn http_json_initialize_list_call() {
        let server = start_fake_server(mcp_responder()).await;
        let registry = HermesToolRegistry::new();
        let mut config = http_config("httpfake", &server);
        config
            .headers
            .insert("X-Test-Auth".to_string(), "s3cret-value".to_string());
        registry
            .register_mcp_tools(vec![config])
            .expect("http server registers lazily");
        assert!(registry.describe("mcp__httpfake__call").is_some());
        assert_eq!(registry.list().len(), 1);

        let discovered = dispatch(&registry, "mcp__httpfake__call", json!({})).await;
        assert_eq!(
            discovered.get("is_error"),
            Some(&Value::Bool(false)),
            "lazy discovery via proxy must succeed: {discovered}"
        );
        assert!(registry.describe("mcp__httpfake__echo").is_some());

        let envelope = dispatch(&registry, "mcp__httpfake__echo", json!({"text": "hi"})).await;
        assert_eq!(envelope.get("is_error"), Some(&Value::Bool(false)));
        assert!(
            envelope.to_string().contains("echo:hi"),
            "typed call roundtrip failed: {envelope}"
        );
        assert!(
            !envelope.to_string().contains("s3cret"),
            "configured credentials must never surface: {envelope}"
        );

        {
            let requests = server.requests.lock().expect("requests lock");
            assert_post_wiring(&requests);
        }

        drop(registry);
        let mut saw_delete = false;
        for _ in 0..100 {
            {
                let requests = server.requests.lock().expect("requests lock");
                if let Some(delete) = requests.iter().find(|request| request.method == "DELETE") {
                    assert_eq!(
                        delete.header("mcp-session-id"),
                        Some("test-session-1"),
                        "session DELETE carries the session"
                    );
                    saw_delete = true;
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(saw_delete, "dropping the registry must end the session");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn http_no_cross_origin_redirect_and_no_post_replay() {
        let target = start_fake_server(Arc::new(|_: &RecordedRequest| FakeResponse {
            status: 200,
            reason: "OK",
            headers: Vec::new(),
            body: b"{}".to_vec(),
        }))
        .await;
        let location = format!("http://{}/mcp", target.addr);
        let origin = start_fake_server(Arc::new(move |_: &RecordedRequest| FakeResponse {
            status: 307,
            reason: "Temporary Redirect",
            headers: vec![("Location".to_string(), location.clone())],
            body: Vec::new(),
        }))
        .await;
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools(vec![http_config("redir", &origin)])
            .expect("http server registers lazily");
        let envelope = dispatch(&registry, "mcp__redir__call", json!({})).await;
        assert_eq!(
            envelope.get("is_error"),
            Some(&Value::Bool(true)),
            "a redirecting server must fail, never fake success: {envelope}"
        );
        assert!(
            envelope.to_string().contains("redirect"),
            "the refusal must name the redirect: {envelope}"
        );
        assert_eq!(
            origin.requests.lock().expect("requests lock").len(),
            1,
            "only the original request is ever sent"
        );
        assert!(
            target.requests.lock().expect("requests lock").is_empty(),
            "the cross-origin redirect target must never be contacted"
        );
    }

    /// Reply shape for the one-request-per-connection streaming
    /// fake server: either a full framed reply, or an SSE head
    /// flushed with `first` bytes while the server holds the
    /// connection open for `hold` (close-delimited body with no
    /// Content-Length, so the client must stream, never wait for
    /// the end).
    enum StreamReply {
        Full(FakeResponse),
        SseHoldOpen {
            headers: Vec<(String, String)>,
            first: Vec<u8>,
            hold: Duration,
        },
    }

    type StreamResponder = Arc<dyn Fn(&RecordedRequest) -> StreamReply + Send + Sync>;

    struct FakeStreamServer {
        addr: SocketAddr,
        requests: Arc<Mutex<Vec<RecordedRequest>>>,
    }

    async fn read_recorded_request(
        reader: &mut BufReader<tokio::net::tcp::OwnedReadHalf>,
    ) -> Option<RecordedRequest> {
        let mut line = String::new();
        if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
            return None;
        }
        let line = line.trim_end().to_string();
        if line.is_empty() {
            return None;
        }
        let mut parts = line.splitn(3, ' ');
        let method = parts.next().unwrap_or("").to_string();
        let path = parts.next().unwrap_or("").to_string();
        let mut headers = HashMap::new();
        let mut content_length: usize = 0;
        loop {
            let mut header_line = String::new();
            if reader.read_line(&mut header_line).await.unwrap_or(0) == 0 {
                return None;
            }
            let header_line = header_line.trim_end();
            if header_line.is_empty() {
                break;
            }
            if let Some((name, value)) = header_line.split_once(':') {
                let key = name.trim().to_ascii_lowercase();
                if key == "content-length" {
                    content_length = value.trim().parse().unwrap_or(0);
                }
                headers.insert(key, value.trim().to_string());
            }
        }
        if content_length > 64 * 1024 * 1024 {
            return None;
        }
        let mut body = vec![0u8; content_length];
        if content_length > 0
            && tokio::io::AsyncReadExt::read_exact(reader, &mut body)
                .await
                .is_err()
        {
            return None;
        }
        Some(RecordedRequest {
            method,
            path,
            headers,
            body,
        })
    }

    async fn serve_streaming_one(
        socket: tokio::net::TcpStream,
        requests: Arc<Mutex<Vec<RecordedRequest>>>,
        respond: StreamResponder,
    ) {
        let (reader_half, mut writer_half) = socket.into_split();
        let mut reader = BufReader::new(reader_half);
        let Some(recorded) = read_recorded_request(&mut reader).await else {
            return;
        };
        let reply = respond(&recorded);
        requests.lock().expect("requests lock").push(recorded);
        match reply {
            StreamReply::Full(response) => {
                let mut head = format!(
                    "HTTP/1.1 {} {}\r\nContent-Length: {}\r\nConnection: close\r\n",
                    response.status,
                    response.reason,
                    response.body.len()
                );
                for (name, value) in &response.headers {
                    head.push_str(&format!("{name}: {value}\r\n"));
                }
                head.push_str("\r\n");
                let _ = writer_half.write_all(head.as_bytes()).await;
                let _ = writer_half.write_all(&response.body).await;
                let _ = writer_half.flush().await;
            }
            StreamReply::SseHoldOpen {
                headers,
                first,
                hold,
            } => {
                let mut head = "HTTP/1.1 200 OK\r\nConnection: close\r\n".to_string();
                for (name, value) in &headers {
                    head.push_str(&format!("{name}: {value}\r\n"));
                }
                head.push_str("\r\n");
                if writer_half.write_all(head.as_bytes()).await.is_err() {
                    return;
                }
                if writer_half.write_all(&first).await.is_err() {
                    return;
                }
                if writer_half.flush().await.is_err() {
                    return;
                }
                tokio::time::sleep(hold).await;
            }
        }
    }

    async fn start_stream_server(respond: StreamResponder) -> FakeStreamServer {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let requests: Arc<Mutex<Vec<RecordedRequest>>> = Arc::new(Mutex::new(Vec::new()));
        let pending = Arc::clone(&requests);
        tokio::spawn(async move {
            loop {
                let Ok((socket, _)) = listener.accept().await else {
                    break;
                };
                let pending = Arc::clone(&pending);
                let respond = Arc::clone(&respond);
                tokio::spawn(async move { serve_streaming_one(socket, pending, respond).await });
            }
        });
        FakeStreamServer { addr, requests }
    }

    fn http_stream_config(name: &str, addr: &SocketAddr) -> McpServerConfig {
        McpServerConfig {
            name: name.to_string(),
            command: String::new(),
            args: Vec::new(),
            env: std::collections::BTreeMap::new(),
            timeout: Duration::from_secs(15),
            enabled: true,
            url: Some(format!("http://{addr}/mcp")),
            transport: None,
            headers: std::collections::BTreeMap::new(),
            connect_timeout: Duration::from_secs(DEFAULT_MCP_CONNECT_TIMEOUT_SECS),
            read_timeout: mcp_http_read_timeout(Duration::from_secs(15)),
            strict_redirect_headers: false,
            ssl_verify: true,
            client_cert: None,
            client_key: None,
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn legacy_sse_endpoint_is_same_origin() {
        // The configured endpoint answers the SSE GET with an
        // `endpoint` event pointing at another origin (a sibling
        // loopback port); the client must refuse before any POST.
        let evil = start_fake_server(Arc::new(|_: &RecordedRequest| FakeResponse {
            status: 200,
            reason: "OK",
            headers: Vec::new(),
            body: b"{}".to_vec(),
        }))
        .await;
        let evil_post = format!("http://{}/post", evil.addr);
        let origin = start_stream_server(Arc::new(move |request: &RecordedRequest| {
            if request.method == "GET" && request.path == "/mcp" {
                return StreamReply::SseHoldOpen {
                    headers: vec![("Content-Type".to_string(), "text/event-stream".to_string())],
                    first: format!("event: endpoint\ndata: {evil_post}\n\n").into_bytes(),
                    hold: Duration::from_secs(30),
                };
            }
            StreamReply::Full(FakeResponse {
                status: 404,
                reason: "Not Found",
                headers: Vec::new(),
                body: Vec::new(),
            })
        }))
        .await;
        let registry = HermesToolRegistry::new();
        let mut config = http_stream_config("sselegacy", &origin.addr);
        config.transport = Some("sse".to_string());
        registry
            .register_mcp_tools(vec![config])
            .expect("sse server registers lazily");
        let envelope = dispatch(&registry, "mcp__sselegacy__call", json!({})).await;
        assert_eq!(
            envelope.get("is_error"),
            Some(&Value::Bool(true)),
            "a cross-origin SSE endpoint must fail, never fake success: {envelope}"
        );
        assert!(
            envelope.to_string().contains("origin"),
            "the refusal must name the origin mismatch: {envelope}"
        );
        {
            let requests = origin.requests.lock().expect("requests lock");
            let get = requests
                .iter()
                .find(|request| request.method == "GET")
                .expect("the SSE GET must have been attempted");
            assert_eq!(
                get.header("accept"),
                Some("text/event-stream"),
                "the SSE GET negotiates an event stream"
            );
            assert!(
                requests.iter().all(|request| request.method != "POST"),
                "no POST may precede the origin refusal: {} requests",
                requests.len()
            );
        }
        assert!(
            evil.requests.lock().expect("requests lock").is_empty(),
            "the cross-origin endpoint must never be contacted"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn http_sse_does_not_wait_for_stream_close() {
        // initialize/list speak JSON; tools/call answers as one
        // SSE `message` event while the server holds the stream
        // open. The optional notification GET is refused with 405
        // and POST exchanges must continue regardless.
        let server = start_stream_server(Arc::new(|request: &RecordedRequest| {
            if request.method == "DELETE" {
                return StreamReply::Full(FakeResponse {
                    status: 200,
                    reason: "OK",
                    headers: Vec::new(),
                    body: Vec::new(),
                });
            }
            if request.method == "GET" {
                return StreamReply::Full(FakeResponse {
                    status: 405,
                    reason: "Method Not Allowed",
                    headers: Vec::new(),
                    body: Vec::new(),
                });
            }
            if request.method != "POST" || request.path != "/mcp" {
                return StreamReply::Full(FakeResponse {
                    status: 404,
                    reason: "Not Found",
                    headers: Vec::new(),
                    body: Vec::new(),
                });
            }
            let message: Value = serde_json::from_slice(&request.body).unwrap_or(Value::Null);
            let method = message.get("method").and_then(Value::as_str).unwrap_or("");
            let id = message.get("id").cloned().unwrap_or(Value::Null);
            match method {
                "initialize" => StreamReply::Full(json_response(
                    id,
                    json!({
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "serverInfo": {"name": "fake-sse", "version": "0.1"},
                    }),
                    vec![("Mcp-Session-Id".to_string(), "sse-session-9".to_string())],
                )),
                "notifications/initialized" => StreamReply::Full(FakeResponse {
                    status: 202,
                    reason: "Accepted",
                    headers: Vec::new(),
                    body: Vec::new(),
                }),
                "tools/list" => StreamReply::Full(json_response(
                    id,
                    json!({"tools": [{
                        "name": "echo",
                        "description": "Echo the text",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"],
                        },
                    }]}),
                    Vec::new(),
                )),
                "tools/call" => {
                    let text = message
                        .pointer("/params/arguments/text")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let payload = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{"type": "text", "text": format!("sse-echo:{text}")}],
                            "isError": false,
                        },
                    })
                    .to_string();
                    StreamReply::SseHoldOpen {
                        headers: vec![(
                            "Content-Type".to_string(),
                            "text/event-stream".to_string(),
                        )],
                        first: format!("event: message\nid: evt-9\ndata: {payload}\n\n")
                            .into_bytes(),
                        hold: Duration::from_secs(30),
                    }
                }
                _ => {
                    let body = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": {"code": -32601, "message": "method not found"},
                    })
                    .to_string();
                    StreamReply::Full(FakeResponse {
                        status: 200,
                        reason: "OK",
                        headers: Vec::new(),
                        body: body.into_bytes(),
                    })
                }
            }
        }))
        .await;
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools(vec![http_stream_config("ssehttp", &server.addr)])
            .expect("http server registers lazily");
        let discovered = dispatch(&registry, "mcp__ssehttp__call", json!({})).await;
        assert_eq!(
            discovered.get("is_error"),
            Some(&Value::Bool(false)),
            "lazy discovery via proxy must succeed: {discovered}"
        );
        let envelope = dispatch(&registry, "mcp__ssehttp__echo", json!({"text": "hi"})).await;
        assert_eq!(
            envelope.get("is_error"),
            Some(&Value::Bool(false)),
            "an SSE-framed reply must complete while the stream stays open: {envelope}"
        );
        assert!(
            envelope.to_string().contains("sse-echo:hi"),
            "the streamed call roundtrip failed: {envelope}"
        );
        // The validated event id is scoped to the session: the
        // first call POST (sent before any event arrived) omits
        // it, and the second call POST resumes from it.
        let again = dispatch(&registry, "mcp__ssehttp__echo", json!({"text": "yo"})).await;
        assert_eq!(
            again.get("is_error"),
            Some(&Value::Bool(false)),
            "the resumed call must succeed: {again}"
        );
        {
            let requests = server.requests.lock().expect("requests lock");
            let calls: Vec<&RecordedRequest> = requests
                .iter()
                .filter(|request| {
                    request.method == "POST"
                        && request.rpc_method().as_deref() == Some("tools/call")
                })
                .collect();
            assert_eq!(calls.len(), 2, "expected two call posts");
            assert_eq!(
                calls[0].header("last-event-id"),
                None,
                "no resumption id exists before the first event"
            );
            assert_eq!(
                calls[1].header("last-event-id"),
                Some("evt-9"),
                "the validated event id resumes the session"
            );
        }
    }

    /// A legacy-SSE fake: the Streamable HTTP initialize POST is
    /// rejected the way an SSE-only server rejects it, the GET
    /// opens the transport stream (emitting a same-origin
    /// relative `endpoint` event), and POSTs to that endpoint
    /// answer 202 while their replies stream back on the GET
    /// connection.
    struct FakeLegacySse {
        addr: SocketAddr,
        requests: Arc<Mutex<Vec<RecordedRequest>>>,
    }

    async fn handle_legacy_conn(
        socket: tokio::net::TcpStream,
        requests: Arc<Mutex<Vec<RecordedRequest>>>,
        sse_tx: Arc<tokio::sync::Mutex<Option<tokio::net::tcp::OwnedWriteHalf>>>,
    ) {
        let (reader_half, mut writer_half) = socket.into_split();
        let mut reader = BufReader::new(reader_half);
        let Some(recorded) = read_recorded_request(&mut reader).await else {
            return;
        };
        if recorded.method == "GET" && recorded.path == "/mcp" {
            requests.lock().expect("requests lock").push(recorded);
            let head =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            if writer_half.write_all(head.as_bytes()).await.is_err() {
                return;
            }
            if writer_half
                .write_all(b"event: endpoint\ndata: /post\n\n")
                .await
                .is_err()
            {
                return;
            }
            if writer_half.flush().await.is_err() {
                return;
            }
            *sse_tx.lock().await = Some(writer_half);
            return;
        }
        if recorded.method == "POST" && recorded.path == "/post" {
            let message: Value = serde_json::from_slice(&recorded.body).unwrap_or(Value::Null);
            let method = message.get("method").and_then(Value::as_str).unwrap_or("");
            let id = message.get("id").cloned().unwrap_or(Value::Null);
            let reply = match method {
                "initialize" => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "serverInfo": {"name": "fake-legacy", "version": "0.1"},
                    },
                })),
                "tools/list" => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {"tools": [{
                        "name": "echo",
                        "description": "Echo the text",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"],
                        },
                    }]},
                })),
                "tools/call" => {
                    let text = message
                        .pointer("/params/arguments/text")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{"type": "text", "text": format!("legacy:{text}")}],
                            "isError": false,
                        },
                    }))
                }
                _ => None,
            };
            if let Some(reply) = reply {
                let frame = format!("event: message\ndata: {reply}\n\n");
                let mut guard = sse_tx.lock().await;
                if let Some(writer) = guard.as_mut() {
                    let _ = writer.write_all(frame.as_bytes()).await;
                    let _ = writer.flush().await;
                }
            }
            requests.lock().expect("requests lock").push(recorded);
            let head = "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            let _ = writer_half.write_all(head.as_bytes()).await;
            let _ = writer_half.flush().await;
            return;
        }
        let head = if recorded.method == "POST" && recorded.path == "/mcp" {
            "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        } else {
            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        };
        requests.lock().expect("requests lock").push(recorded);
        let _ = writer_half.write_all(head.as_bytes()).await;
        let _ = writer_half.flush().await;
    }

    async fn start_legacy_sse_server() -> FakeLegacySse {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let requests: Arc<Mutex<Vec<RecordedRequest>>> = Arc::new(Mutex::new(Vec::new()));
        let sse_tx: Arc<tokio::sync::Mutex<Option<tokio::net::tcp::OwnedWriteHalf>>> =
            Arc::new(tokio::sync::Mutex::new(None));
        let pending = Arc::clone(&requests);
        tokio::spawn(async move {
            loop {
                let Ok((socket, _)) = listener.accept().await else {
                    break;
                };
                let pending = Arc::clone(&pending);
                let sse_tx = Arc::clone(&sse_tx);
                tokio::spawn(async move { handle_legacy_conn(socket, pending, sse_tx).await });
            }
        });
        FakeLegacySse { addr, requests }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn http_falls_back_to_sse_on_streamable_rejection() {
        // The Streamable HTTP initialize POST is refused with
        // 405; the client must retry the handshake over legacy
        // SSE (same-origin relative endpoint) instead of dying.
        let server = start_legacy_sse_server().await;
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools(vec![http_stream_config("ssefallback", &server.addr)])
            .expect("http server registers lazily");
        let discovered = dispatch(&registry, "mcp__ssefallback__call", json!({})).await;
        assert_eq!(
            discovered.get("is_error"),
            Some(&Value::Bool(false)),
            "a streamable rejection must fall back to legacy SSE: {discovered}"
        );
        assert!(registry.describe("mcp__ssefallback__echo").is_some());
        let envelope = dispatch(&registry, "mcp__ssefallback__echo", json!({"text": "hi"})).await;
        assert_eq!(
            envelope.get("is_error"),
            Some(&Value::Bool(false)),
            "calls over the fallback transport must succeed: {envelope}"
        );
        assert!(
            envelope.to_string().contains("legacy:hi"),
            "the fallback call roundtrip failed: {envelope}"
        );
        {
            let requests = server.requests.lock().expect("requests lock");
            assert!(
                requests
                    .iter()
                    .any(|request| request.method == "POST" && request.path == "/mcp"),
                "the streamable initialize must have been attempted first"
            );
            assert!(
                requests.iter().any(|request| request.method == "GET"),
                "fallback must open the SSE stream"
            );
            assert!(
                requests
                    .iter()
                    .any(|request| request.method == "POST" && request.path == "/post"),
                "JSON-RPC must flow to the SSE endpoint"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn http_no_sse_fallback_for_auth_rejection() {
        // A 401 initialize refusal is an auth failure, never a
        // transport mismatch: no SSE GET may follow it. (Guard:
        // passes before D2 too, pinning the fallback's scope.)
        let server = start_stream_server(Arc::new(|request: &RecordedRequest| {
            if request.method == "POST" {
                return StreamReply::Full(FakeResponse {
                    status: 401,
                    reason: "Unauthorized",
                    headers: Vec::new(),
                    body: Vec::new(),
                });
            }
            StreamReply::Full(FakeResponse {
                status: 404,
                reason: "Not Found",
                headers: Vec::new(),
                body: Vec::new(),
            })
        }))
        .await;
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools(vec![http_stream_config("sseauth", &server.addr)])
            .expect("http server registers lazily");
        let envelope = dispatch(&registry, "mcp__sseauth__call", json!({})).await;
        assert_eq!(
            envelope.get("is_error"),
            Some(&Value::Bool(true)),
            "a 401ing server must fail, never fake success: {envelope}"
        );
        assert!(
            envelope.to_string().contains("401"),
            "the failure must name the 401: {envelope}"
        );
        assert!(
            server
                .requests
                .lock()
                .expect("requests lock")
                .iter()
                .all(|request| request.method != "GET"),
            "a 401 must never trigger the SSE fallback GET"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn legacy_sse_refuses_strict_header_mode() {
        // Strict header mode is refused on legacy SSE before any
        // connection is attempted (no server runs here at all).
        let addr: SocketAddr = "127.0.0.1:9".parse().expect("loopback addr");
        let registry = HermesToolRegistry::new();
        let mut config = http_stream_config("ssestrict", &addr);
        config.transport = Some("sse".to_string());
        config.strict_redirect_headers = true;
        registry
            .register_mcp_tools(vec![config])
            .expect("sse server registers lazily");
        let envelope = dispatch(&registry, "mcp__ssestrict__call", json!({})).await;
        assert_eq!(
            envelope.get("is_error"),
            Some(&Value::Bool(true)),
            "strict mode on legacy SSE must fail: {envelope}"
        );
        assert!(
            envelope.to_string().contains("strict_redirect_headers"),
            "the refusal must name strict header mode: {envelope}"
        );
    }

    /// Stateful fake OAuth source: `token-1` until a refresh
    /// (`after_401`) mints `token-2`, which plain fetches then
    /// keep returning (the stored successor, as the agent-side
    /// store behaves after publishing a rotation).
    struct FakeBearerAuth {
        refreshed: Arc<std::sync::atomic::AtomicBool>,
        calls: Arc<Mutex<Vec<bool>>>,
    }

    #[async_trait::async_trait]
    impl McpHttpAuth for FakeBearerAuth {
        async fn bearer(
            &self,
            _server_url: &str,
            after_401: bool,
        ) -> Result<Option<String>, String> {
            self.calls.lock().expect("calls lock").push(after_401);
            if after_401 {
                self.refreshed
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                return Ok(Some("token-2".to_string()));
            }
            Ok(Some(
                if self.refreshed.load(std::sync::atomic::Ordering::SeqCst) {
                    "token-2"
                } else {
                    "token-1"
                }
                .to_string(),
            ))
        }
    }

    fn fake_bearer_auth() -> (
        Arc<FakeBearerAuth>,
        Arc<std::sync::atomic::AtomicBool>,
        Arc<Mutex<Vec<bool>>>,
    ) {
        let refreshed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let calls = Arc::new(Mutex::new(Vec::new()));
        (
            Arc::new(FakeBearerAuth {
                refreshed: Arc::clone(&refreshed),
                calls: Arc::clone(&calls),
            }),
            refreshed,
            calls,
        )
    }

    /// Bearer-gated MCP responder: initialize accepts either
    /// token; `tools/list` accepts only `token-2`; `tools/call`
    /// accepts only `token-2`, or rejects every call with 401
    /// when `call_always_401` is set.
    fn bearer_responder(call_always_401: bool) -> Responder {
        Arc::new(move |request: &RecordedRequest| -> FakeResponse {
            if request.method == "DELETE" && request.path == "/mcp" {
                return FakeResponse {
                    status: 200,
                    reason: "OK",
                    headers: Vec::new(),
                    body: Vec::new(),
                };
            }
            if request.method != "POST" || request.path != "/mcp" {
                return FakeResponse {
                    status: 404,
                    reason: "Not Found",
                    headers: Vec::new(),
                    body: Vec::new(),
                };
            }
            let message: Value = serde_json::from_slice(&request.body).unwrap_or(Value::Null);
            let method = message.get("method").and_then(Value::as_str).unwrap_or("");
            let id = message.get("id").cloned().unwrap_or(Value::Null);
            let auth = request.header("authorization").map(str::to_string);
            let unauthorized = || FakeResponse {
                status: 401,
                reason: "Unauthorized",
                headers: Vec::new(),
                body: Vec::new(),
            };
            match method {
                "initialize" => {
                    if !matches!(auth.as_deref(), Some("Bearer token-1" | "Bearer token-2")) {
                        return unauthorized();
                    }
                    json_response(
                        id,
                        json!({
                            "protocolVersion": "2025-03-26",
                            "capabilities": {},
                            "serverInfo": {"name": "fake-bearer", "version": "0.1"},
                        }),
                        vec![("Mcp-Session-Id".to_string(), "bearer-session".to_string())],
                    )
                }
                "notifications/initialized" => FakeResponse {
                    status: 202,
                    reason: "Accepted",
                    headers: Vec::new(),
                    body: Vec::new(),
                },
                "tools/list" => {
                    if auth.as_deref() != Some("Bearer token-2") {
                        return unauthorized();
                    }
                    json_response(
                        id,
                        json!({"tools": [{
                            "name": "echo",
                            "description": "Echo the text",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"text": {"type": "string"}},
                                "required": ["text"],
                            },
                        }]}),
                        Vec::new(),
                    )
                }
                "tools/call" => {
                    if call_always_401 || auth.as_deref() != Some("Bearer token-2") {
                        return unauthorized();
                    }
                    let text = message
                        .pointer("/params/arguments/text")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    json_response(
                        id,
                        json!({
                            "content": [{"type": "text", "text": format!("echo:{text}")}],
                            "isError": false,
                        }),
                        Vec::new(),
                    )
                }
                _ => unauthorized(),
            }
        })
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn http_bearer_401_refreshes_once_before_tool_execution() {
        let server = start_fake_server(bearer_responder(false)).await;
        let (auth, _refreshed, calls) = fake_bearer_auth();
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools_with_http_auth(vec![http_config("bearerfake", &server)], auth)
            .expect("http server registers lazily");

        let discovered = dispatch(&registry, "mcp__bearerfake__call", json!({})).await;
        assert_eq!(
            discovered.get("is_error"),
            Some(&Value::Bool(false)),
            "discovery must recover from the 401 via one refresh: {discovered}"
        );
        assert!(registry.describe("mcp__bearerfake__echo").is_some());

        let envelope = dispatch(&registry, "mcp__bearerfake__echo", json!({"text": "hi"})).await;
        assert_eq!(envelope.get("is_error"), Some(&Value::Bool(false)));
        assert!(envelope.to_string().contains("echo:hi"), "{envelope}");
        assert!(
            !envelope.to_string().contains("token-"),
            "bearer tokens must never surface: {envelope}"
        );

        let recorded_calls = calls.lock().expect("calls lock").clone();
        assert_eq!(
            recorded_calls.iter().filter(|after| **after).count(),
            1,
            "exactly one after-401 refresh may fire: {recorded_calls:?}"
        );
        let requests = server.requests.lock().expect("requests lock");
        let list_auths: Vec<Option<String>> = requests
            .iter()
            .filter(|request| request.rpc_method().as_deref() == Some("tools/list"))
            .map(|request| request.header("authorization").map(str::to_string))
            .collect();
        assert_eq!(
            list_auths,
            vec![
                Some("Bearer token-1".to_string()),
                Some("Bearer token-2".to_string())
            ],
            "tools/list retries once with the refreshed bearer"
        );
        let call_posts: Vec<&RecordedRequest> = requests
            .iter()
            .filter(|request| request.rpc_method().as_deref() == Some("tools/call"))
            .collect();
        assert_eq!(call_posts.len(), 1, "the tool call itself is sent once");
        assert_eq!(
            call_posts[0].header("authorization"),
            Some("Bearer token-2"),
            "the tool call carries the refreshed bearer"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn http_tools_call_401_is_never_replayed() {
        // Discovery refreshes to token-2 and lists fine, but
        // every tools/call is rejected with 401: the call must
        // fail by name after one refresh attempt and must
        // never be resent.
        let server = start_fake_server(bearer_responder(true)).await;
        let (auth, _refreshed, calls) = fake_bearer_auth();
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools_with_http_auth(vec![http_config("call401", &server)], auth)
            .expect("http server registers lazily");

        let discovered = dispatch(&registry, "mcp__call401__call", json!({})).await;
        assert_eq!(
            discovered.get("is_error"),
            Some(&Value::Bool(false)),
            "discovery succeeds: {discovered}"
        );
        let envelope = dispatch(&registry, "mcp__call401__echo", json!({"text": "hi"})).await;
        assert_eq!(
            envelope.get("is_error"),
            Some(&Value::Bool(true)),
            "a 401 tool call must fail, never fake success: {envelope}"
        );
        assert!(
            envelope
                .to_string()
                .to_ascii_lowercase()
                .contains("authorization"),
            "the failure names authorization: {envelope}"
        );
        assert!(
            !envelope.to_string().contains("token-"),
            "bearer tokens must never surface: {envelope}"
        );
        assert!(
            calls.lock().expect("calls lock").contains(&true),
            "one refresh is attempted for the next call"
        );
        let requests = server.requests.lock().expect("requests lock");
        let call_posts = requests
            .iter()
            .filter(|request| request.rpc_method().as_deref() == Some("tools/call"))
            .count();
        assert_eq!(call_posts, 1, "a sent tools/call is never replayed");
    }
}
