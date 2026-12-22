//! Streamable HTTP transport for MCP servers (plan 08, task D1).
//!
//! The blocking [`Conn`](super::Conn) machinery stays shared: an HTTP
//! connection POSTs one JSON-RPC message per exchange and the worker
//! pushes the parsed reply back into the same bounded inbound queue,
//! so [`Conn::exchange`](super::Conn::exchange) matches replies by
//! JSON-RPC ID exactly as it does for stdio. SSE replies arrive in
//! D2 through [`feed_sse_response`]; this stage speaks JSON only.
//!
//! Shape: [`connect_http`] parses the endpoint once, builds an
//! explicit no-redirect no-proxy client, and spawns one worker task
//! on the serving runtime's handle. The blocking caller admits each
//! message into a bounded outbound queue (waiting at most until its
//! absolute deadline) and then waits on the shared inbound queue;
//! every POST runs sequentially in admission order with its own
//! independent bounded reader, so one slow reply cannot corrupt
//! another's framing. Dropping the wire aborts the worker and fires
//! one best-effort farewell session DELETE.
//!
//! Nothing here logs or returns raw URLs, response bodies, or
//! configured header values: failures name the server, the HTTP
//! status class, and the failed phase only.

use std::str::FromStr;
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use reqwest::StatusCode;
use reqwest::header::{ACCEPT, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use reqwest::redirect::Policy;
use serde_json::Value;

use super::{
    Conn, MAX_LINE_BYTES, MAX_PENDING_MESSAGES, RpcFailure, SpawnSpec, Wire,
    http_header_is_reserved, http_header_is_valid, initialize_handshake, mcp_notice_text,
    shutdown_conn,
};

/// Bound on outbound POSTs waiting for admission. Calls are
/// serialized above us, so one slot would do; the slack absorbs a
/// notification immediately followed by its request.
const MAX_HTTP_OUTBOUND: usize = 16;
/// Timeout for the best-effort farewell session DELETE.
const HTTP_DELETE_TIMEOUT: Duration = Duration::from_secs(5);
/// `Accept` on every Streamable HTTP POST: JSON replies now, SSE
/// streams once D2 lands its reader.
const HTTP_ACCEPT: &str = "application/json, text/event-stream";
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
}

/// The HTTP half of [`Wire`]: a bounded outbound queue feeding a
/// worker task on the serving runtime, session state shared with
/// that worker, and the once-only farewell DELETE. No `Debug`:
/// endpoint URL plus configured credentials.
pub(crate) struct HttpWire {
    jobs: Option<tokio::sync::mpsc::Sender<HttpJob>>,
    worker: Option<tokio::task::JoinHandle<()>>,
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

    /// Stop the worker and close the queue. The farewell DELETE
    /// still fires once when the wire drops.
    pub(crate) fn shutdown(&mut self) {
        self.jobs.take();
        if let Some(worker) = self.worker.take() {
            worker.abort();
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
async fn worker_job(ctx: &WorkerCtx, job: HttpJob) {
    let remaining = job.deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return;
    }
    let wants_reply = job.body.get("id").is_some();
    // Wire-managed framing wins over configured headers via
    // insert: the handshake requires exactly this `Accept` and a
    // JSON body. (Registration already refuses session, protocol,
    // and host overrides.)
    let mut wire_headers = ctx.headers.clone();
    wire_headers.insert(ACCEPT, HeaderValue::from_static(HTTP_ACCEPT));
    wire_headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    let (session_id, protocol_version) = ctx
        .session
        .lock()
        .map(|session| (session.id.clone(), session.protocol_version.clone()))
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
    let request = ctx
        .client
        .post(ctx.url.clone())
        .headers(wire_headers)
        .json(&job.body);
    let mut response = match tokio::time::timeout(remaining, request.send()).await {
        Err(_) => return,
        Ok(Err(error)) => {
            push_outcome(ctx, Err(http_transport_error(&ctx.server_name, &error)));
            return;
        }
        Ok(Ok(response)) => response,
    };
    // Track the latest validated session id before the reply is
    // queued, so the handshake sees it as soon as `exchange`
    // returns. An invalid id is a protocol violation: the id
    // would ride every later request, so the connection resets.
    if let Some(value) = response.headers().get("mcp-session-id") {
        match value.to_str() {
            Ok(id) if header_token_is_valid(id, MAX_SESSION_ID_CHARS) => {
                if let Ok(mut session) = ctx.session.lock() {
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
        // notifications complete here, while request replies stream
        // back once D2 lands (nothing is queued, so the caller's
        // absolute deadline still governs). A rare non-empty 202
        // body parses as JSON below.
        match read_capped_body(&mut response, &ctx.server_name, job.deadline).await {
            BodyRead::Done(body) if body.is_empty() => {}
            BodyRead::Done(body) => parse_and_push(ctx, &body, wants_reply),
            BodyRead::Expired => {}
            BodyRead::Failed(detail) => push_outcome(ctx, Err(detail)),
        }
        return;
    }
    if !status.is_success() {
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
    if response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase()
        .contains("text/event-stream")
    {
        push_outcome(ctx, Err(feed_sse_response(&ctx.server_name)));
        return;
    }
    match read_capped_body(&mut response, &ctx.server_name, job.deadline).await {
        BodyRead::Done(body) => parse_and_push(ctx, &body, wants_reply),
        BodyRead::Expired => {}
        BodyRead::Failed(detail) => push_outcome(ctx, Err(detail)),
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
fn parse_and_push(ctx: &WorkerCtx, body: &[u8], wants_reply: bool) {
    if !wants_reply {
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

/// D2 feed point: a Streamable-HTTP reply arrived framed as SSE.
/// D2 plugs its incremental decoder and GET-stream reader here and
/// feeds parsed messages into the shared queue; until then the
/// reply is a named error and the connection resets.
fn feed_sse_response(server_name: &str) -> String {
    format!(
        "mcp server '{server_name}' HTTP reply arrived as SSE (text/event-stream); \
         streamed replies arrive in D2; connection reset"
    )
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

/// Open an HTTP connection for `spec`: parse the endpoint once,
/// build an explicit no-redirect no-proxy client, spawn the worker
/// on the serving runtime's handle, and run the `initialize`
/// handshake plus `notifications/initialized` through the shared
/// exchange path. A failure before discovery affects only the named
/// server: registration already succeeded, and the next call
/// reconnects from scratch.
pub(crate) fn connect_http(spec: &SpawnSpec, deadline: Instant) -> Result<Conn, String> {
    let name = spec.name.clone();
    let http = spec.http.as_ref().ok_or_else(|| {
        format!("mcp server '{name}' has no HTTP settings; nothing was connected")
    })?;
    if http.transport == "sse" {
        return Err(format!(
            "mcp server '{name}' HTTP transport (sse) is not connected in this build; \
             legacy SSE arrives in D2; no connection was attempted"
        ));
    }
    let endpoint = parse_http_endpoint(&http.url, &name)?;
    let handle = spec
        .call_handle
        .lock()
        .ok()
        .and_then(|slot| slot.clone())
        .ok_or_else(|| {
            format!(
                "mcp server '{name}' HTTP transport needs the serving Tokio runtime; \
                 calls must run under the registry dispatcher; nothing was connected"
            )
        })?;
    // Configured headers, re-validated at connect (registration is
    // the gate; this is defense in depth — a reserved or
    // control-carrying header is refused, never sent). Names and
    // values are validated before conversion, so these cannot fail;
    // the fallbacks name the refusal instead of panicking.
    let mut headers = HeaderMap::new();
    for (header_name, header_value) in &http.headers {
        if http_header_is_reserved(header_name) || !http_header_is_valid(header_name, header_value)
        {
            return Err(format!(
                "mcp server '{name}' carries refused header '{}'; nothing was connected",
                mcp_notice_text(header_name)
            ));
        }
        let (Ok(name), Ok(value)) = (
            HeaderName::from_str(&header_name.to_ascii_lowercase()),
            HeaderValue::from_str(header_value),
        ) else {
            return Err(format!(
                "mcp server '{name}' carries refused header '{}'; nothing was connected",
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
        .map_err(|error| format!("mcp server '{name}' HTTP client failed to build: {error}"))?;
    let (jobs_tx, jobs_rx) = tokio::sync::mpsc::channel::<HttpJob>(MAX_HTTP_OUTBOUND);
    let (tx, rx) = mpsc::sync_channel::<Result<Value, String>>(MAX_PENDING_MESSAGES);
    let session = Arc::new(Mutex::new(HttpSession::default()));
    let worker = handle.spawn(worker_loop(WorkerCtx {
        server_name: name.clone(),
        client: client.clone(),
        url: endpoint.url.clone(),
        headers: headers.clone(),
        session: Arc::clone(&session),
        inbox: jobs_rx,
        outbox: tx,
    }));
    let mut conn = Conn {
        server_name: name.clone(),
        wire: Wire::Http(HttpWire {
            jobs: Some(jobs_tx),
            worker: Some(worker),
            session: Arc::clone(&session),
            delete: Some(PendingDelete {
                client,
                url: endpoint.url,
                headers,
            }),
            handle: Some(handle),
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
            Ok(conn)
        }
        Err(detail) => {
            shutdown_conn(conn);
            Err(detail)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{DEFAULT_MCP_CONNECT_TIMEOUT_SECS, McpServerConfig, mcp_http_read_timeout};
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
}
