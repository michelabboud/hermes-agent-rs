//! Chat transport for the embedded dashboard SPA: WS ticket minting,
//! the `/api/ws` proxy to the Rust tui-gateway, and the `/api/pty`
//! terminal websocket. Mirrors the Python surface
//! (`hermes_cli/web_routers/chat_ws.py`, `web_server_chat.py`,
//! `dashboard_auth/ws_tickets.py`) and the SPA protocol in
//! `web/src/lib/api.ts` + `web/src/pages/ChatPage.tsx`:
//!
//! - `POST /api/auth/ws-ticket` mints a single-use 30 s HMAC ticket
//!   (`{ticket, ttl_seconds}`), backed by the `hermes-desktop-bridge`
//!   ticket types under a per-process random key. On loopback the
//!   ticket binds no user: subject `loopback`, scopes `chat-ws`/`pty`.
//! - `GET /api/ws` verifies the `?ticket=` credential (or a
//!   `?token=` value matching the dashboard token), then proxies frames verbatim
//!   to the tui-gateway at `PORT_TUI_WS` (tui-ws component; bare port
//!   or `host:port`). Unset/invalid env is a structured 503 before the
//!   upgrade; an unreachable upstream after upgrade is a JSON error
//!   frame plus close 1011.
//! - `GET /api/pty` spawns the configured TUI command
//!   (`HERMES_TUI_BIN`, else a `hermes-agent` sibling of the current exe,
//!   else `hermes-agent`) with arg `chat` behind a portable-pty. Client
//!   binary/text frames are terminal input; the resize escape
//!   `\x1b[RESIZE:cols;rows]` (and a JSON `{"type":"resize",...}`
//!   frame) is consumed locally. Child output is binary frames.
//!   Spawn/validation failure sends the red ANSI failure line Python
//!   writes (`Chat could not start: ...`) and closes 1011.
//!
//! - `GET /api/chat/workspaces` returns the honest empty workspace
//!   state (`projects`/`repos` empty, `scan_enabled: false`, real
//!   `default_cwd`/`home`): this port has no projects DB or repo
//!   discovery yet (Python `web_routers/chat_workspaces.py:76`).
//!
//! Keep-alive attach + pub/events sidecars (Python
//! `web_routers/chat_ws.py` + `pty_session.PtySessionRegistry`):
//! `/api/ws?attach=<token>` (and plain connects) resume through an
//! in-process registry keyed by ticket subject + upstream, replaying
//! buffered outbound frames; the registry lives in a `OnceLock`
//! singleton ([`bus`]) because `routes()` is stateless. `/api/pub`
//! (WS publisher, as the PTY child drives it, and `POST` raw text)
//! fans verbatim payloads out to `/api/events` subscribers (WS, as
//! the SPA's `EventsFeedClient` dials it, and SSE `GET` with
//! heartbeats + `Last-Event-ID` resume) on the same `?channel=`.
//! The PTY pump stays legacy 1:1; `?resume=` is validated against
//! the profile's own `state.db` before it is passed to the child.

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use axum::Json;
use axum::Router;
use axum::extract::ws::{
    CloseFrame as AxCloseFrame, Message as AxMessage, WebSocket, WebSocketUpgrade,
};
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use futures::{SinkExt, StreamExt};
use hermes_desktop_bridge::ticket::{TicketClaims, TicketError, TicketIssuer, TicketVerifier};
use hermes_desktop_bridge::{Clock, SystemClock};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite;

use crate::dashboard_api::{DashboardState, profile_home};
use crate::dashboard_auth::token_digest;
use crate::dashboard_socket_auth::{
    SOCKET_REVOKED_CLOSE_CODE, SOCKET_REVOKED_CLOSE_REASON, SocketLease,
};

/// Ticket lifetime, matching Python `ws_tickets.TTL_SECONDS` and the
/// SPA's `getWsTicket` contract.
pub const TICKET_TTL_SECONDS: i64 = 30;

const TICKET_SCOPES: [&str; 2] = ["chat-ws", "pty"];
const LOOPBACK_SUBJECT: &str = "loopback";
/// Distinct browser-facing claim minted for `POST /api/auth/ws-ticket`
/// when authenticated with the desktop operator bearer. Kept disjoint
/// from dashboard-only scopes (`chat-ws`, `pty`) and from the internal
/// gateway bridge ticket scope (`desktop:attach`).
const DESKTOP_OPERATOR_SUBJECT: &str = "desktop-operator";
const DESKTOP_OPERATOR_WS_SCOPE: &str = "desktop-operator:ws";
/// Attach-registry subject namespace for desktop-operator connections
/// so they never collide with `loopback` or gated subjects.
const DESKTOP_OPERATOR_ATTACH_SUBJECT: &str = "desktop-operator:ws";
/// Header and claim values expected by `hermes-tui-gateway` on `GET /ws`.
const DESKTOP_BRIDGE_HEADER: &str = "x-hermes-desktop-bridge";
const DESKTOP_ATTACH_SCOPE: &str = "desktop:attach";
const PTY_READ_CHUNK: usize = 8192;

// ---- ticket core (hermes-desktop-bridge HMAC tickets) --------------------

fn signing_key() -> &'static Vec<u8> {
    static KEY: OnceLock<Vec<u8>> = OnceLock::new();
    KEY.get_or_init(|| {
        let mut key = random_bytes(32);
        if key.iter().all(|b| *b == 0) {
            // Degenerate entropy fallback (urandom unreadable): mix
            // time/pid so the key is never the zero key.
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let seed = now ^ (u128::from(std::process::id()) << 64);
            for (i, byte) in key.iter_mut().enumerate() {
                let mut x = seed ^ (i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                x ^= x >> 29;
                *byte = x as u8;
            }
        }
        key
    })
}

fn random_bytes(n: usize) -> Vec<u8> {
    let mut buf = vec![0u8; n];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        let _ = f.read_exact(&mut buf);
    }
    buf
}

fn random_jti() -> String {
    random_bytes(16)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn ticket_issuer() -> &'static TicketIssuer<SystemClock> {
    static ISSUER: OnceLock<TicketIssuer<SystemClock>> = OnceLock::new();
    ISSUER.get_or_init(|| {
        TicketIssuer::new(signing_key().clone(), SystemClock).expect("non-empty signing key")
    })
}

fn ticket_verifier() -> &'static TicketVerifier<SystemClock> {
    static VERIFIER: OnceLock<TicketVerifier<SystemClock>> = OnceLock::new();
    VERIFIER.get_or_init(|| {
        TicketVerifier::new(signing_key().clone(), SystemClock).expect("non-empty signing key")
    })
}

fn issue_ticket_with<C: Clock>(issuer: &TicketIssuer<C>, jti: &str) -> Result<String, TicketError> {
    issuer.issue(LOOPBACK_SUBJECT, &TICKET_SCOPES, TICKET_TTL_SECONDS, jti)
}

fn issue_desktop_operator_ticket_with<C: Clock>(
    issuer: &TicketIssuer<C>,
    jti: &str,
) -> Result<String, TicketError> {
    issuer.issue(
        DESKTOP_OPERATOR_SUBJECT,
        &[DESKTOP_OPERATOR_WS_SCOPE],
        TICKET_TTL_SECONDS,
        jti,
    )
}

fn issue_desktop_bridge_ticket(key: &[u8]) -> Result<String, TicketError> {
    let issuer = TicketIssuer::new(key.to_vec(), SystemClock)?;
    issuer.issue(
        DESKTOP_OPERATOR_SUBJECT,
        &[DESKTOP_ATTACH_SCOPE],
        TICKET_TTL_SECONDS,
        &random_jti(),
    )
}

fn is_desktop_operator_ws_claims(claims: &TicketClaims) -> bool {
    claims.subject == DESKTOP_OPERATOR_SUBJECT
        && claims.has_scope(DESKTOP_OPERATOR_WS_SCOPE)
        && !TICKET_SCOPES.iter().any(|s| claims.has_scope(s))
        && claims.expires_at > claims.issued_at
        && claims.expires_at.saturating_sub(claims.issued_at) <= TICKET_TTL_SECONDS
}

fn verify_ticket_with<C: Clock>(
    verifier: &TicketVerifier<C>,
    token: &str,
) -> Result<TicketClaims, TicketError> {
    // Check the scope before consuming the single-use slot, so a ticket
    // minted for another surface is refused without being burned.
    let claims = verifier.verify(token)?;
    if !TICKET_SCOPES.iter().any(|s| claims.has_scope(s)) {
        return Err(TicketError::MissingScope {
            scope: TICKET_SCOPES[0].to_string(),
        });
    }
    verifier.verify_with_replay(token)
}

/// Verify one `/api/ws` signed ticket (single-use) and classify
/// whether it carries desktop-operator authority (`true`) or
/// dashboard-only authority (`false`). Checks claims before consuming
/// the replay slot.
fn verify_ws_ticket_with<C: Clock>(
    verifier: &TicketVerifier<C>,
    token: &str,
) -> Result<(TicketClaims, bool), TicketError> {
    let claims = verifier.verify(token)?;
    let desktop_operator = if is_desktop_operator_ws_claims(&claims) {
        true
    } else if TICKET_SCOPES.iter().any(|s| claims.has_scope(s)) {
        false
    } else {
        return Err(TicketError::MissingScope {
            scope: TICKET_SCOPES[0].to_string(),
        });
    };
    let claims = verifier.verify_with_replay(token)?;
    Ok((claims, desktop_operator))
}

// ---- gated socket tickets (single-use, family-bound) -----------------------

/// Gated socket-ticket lifetime, matching the SPA's `getWsTicket`
/// contract (`{ticket, ttl_seconds}`). Separate from the signed
/// [`TICKET_TTL_SECONDS`]: socket tickets are opaque store
/// entries, not HMAC tokens.
pub(crate) const SOCKET_TICKET_TTL_SECONDS: u64 = 30;

/// Live-socket cap for provisioned-bearer grants, whose identity
/// never expires (`VerifiedDashboard.expires_at` 0): their grant
/// carries mint-time + this cap for the D9b lease.
pub(crate) const SOCKET_PROVISIONED_CAP_SECONDS: u64 = 24 * 60 * 60;

/// Process-scoped subject for provisioned-bearer sockets: no
/// session family exists to scope them to.
const SOCKET_PROVISIONED_SUBJECT: &str = "provisioned";

/// Max outstanding socket tickets; minting past it (after
/// purging expired entries) is a 503, never an eviction.
const SOCKET_TICKET_CAP: usize = 256;

/// Epoch-seconds clock for socket-ticket lifetimes; swappable in
/// tests so ticket expiry stays hermetic.
type SocketClock = Arc<dyn Fn() -> u64 + Send + Sync>;

fn system_socket_clock() -> SocketClock {
    Arc::new(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.as_secs())
            .unwrap_or(0)
    })
}

/// Verified socket grant from the verifying function: the bus
/// subject for attach replay and event fan-out, the session
/// family it stays bound to (`None` for provisioned bearers and
/// off-mode loopback), and the socket lifetime the D9b lease
/// enforces (`u64::MAX` = governed by family liveness, not the
/// grant).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SocketGrant {
    pub subject: String,
    pub family: Option<String>,
    pub expires_at: u64,
}

/// One outstanding ticket: the minted bus subject, the family it
/// is bound to (`None` = provisioned, never family-checked),
/// and its redemption window.
struct SocketEntry {
    subject: String,
    family: Option<String>,
    issued_at: u64,
    expires_at: u64,
}

struct SocketTicketsInner {
    clock: SocketClock,
    entries: HashMap<[u8; 32], SocketEntry>,
}

/// Single-use gated socket-ticket store. Entries are keyed by
/// ticket digest (raw tickets never rest here); one mutex guards
/// the clock and the map, expired entries purge on every use
/// path, and redemption pops. No ties to the signed
/// [`TicketVerifier`] flow.
pub(crate) struct SocketTickets {
    inner: Mutex<SocketTicketsInner>,
}

impl SocketTickets {
    fn new(clock: SocketClock) -> Self {
        Self {
            inner: Mutex::new(SocketTicketsInner {
                clock,
                entries: HashMap::new(),
            }),
        }
    }

    /// Mint one ticket for `subject`, bound to `family`. `None`
    /// at capacity (after purging expired entries).
    fn issue(&self, subject: String, family: Option<String>) -> Option<(String, u64)> {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let now = (inner.clock)();
        inner.entries.retain(|_, entry| entry.expires_at > now);
        if inner.entries.len() >= SOCKET_TICKET_CAP {
            return None;
        }
        let ticket: String = random_bytes(32)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        inner.entries.insert(
            token_digest(&ticket),
            SocketEntry {
                subject,
                family,
                issued_at: now,
                expires_at: now.saturating_add(SOCKET_TICKET_TTL_SECONDS),
            },
        );
        Some((ticket, SOCKET_TICKET_TTL_SECONDS))
    }

    /// Redeem one ticket, single-use: unknown and expired tickets
    /// are rejected (expired entries are consumed), and
    /// family-bound tickets additionally require `family_live`.
    /// A dead family's ticket is consumed too: it can never
    /// redeem again. Family-bound grants carry no independent
    /// expiry (family liveness governs); provisioned grants
    /// carry the 24 h socket cap from mint.
    fn redeem(&self, ticket: &str, family_live: impl Fn(&str) -> bool) -> Option<SocketGrant> {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let now = (inner.clock)();
        inner.entries.retain(|_, entry| entry.expires_at > now);
        let entry = inner.entries.remove(&token_digest(ticket))?;
        if let Some(family) = &entry.family
            && !family_live(family)
        {
            return None;
        }
        let expires_at = if entry.family.is_some() {
            u64::MAX
        } else {
            entry
                .issued_at
                .saturating_add(SOCKET_PROVISIONED_CAP_SECONDS)
        };
        Some(SocketGrant {
            subject: entry.subject,
            family: entry.family,
            expires_at,
        })
    }

    /// Swap the clock and drop every entry. Tests only: the
    /// store is a process singleton, so gated socket tests
    /// serialize on `SOCKET_TICKETS_TEST_LOCK` and reset here.
    #[cfg(test)]
    fn test_reset(&self, clock: SocketClock) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        inner.clock = clock;
        inner.entries.clear();
    }
}

/// Process socket-ticket store. `routes()` is stateless, so —
/// like the ticket issuer and the pub/events bus — the store
/// lives in a `OnceLock` singleton.
fn socket_tickets() -> &'static SocketTickets {
    static STORE: OnceLock<SocketTickets> = OnceLock::new();
    STORE.get_or_init(|| SocketTickets::new(system_socket_clock()))
}

/// Authenticate a chat query credential and return the verified
/// socket grant. Strict priority chain, mode-aware:
///
/// - A present `ticket` key is authoritative: gated mode redeems
///   ONLY single-use socket tickets (expiry, then family liveness
///   for family-bound tickets), while off mode verifies ONLY the
///   legacy single-use signed ticket (compat). A failed redeem
///   returns `None` — never a fallback to another credential.
/// - Without a `ticket` key, off mode keeps its legacy behavior:
///   a `?token=` whose value actually matches the dashboard token
///   (constant-time compare in `RuntimeState`) yields the
///   `loopback` subject. Mere presence of the `token` key is NOT
///   a credential: browsers cannot set `Authorization` on a
///   websocket handshake, so the ticket flow (minted only behind
///   the guarded `POST /api/auth/ws-ticket`) is primary and the
///   token value is the fallback.
/// - Gated mode without a socket ticket rejects: legacy
///   `?token=` values and signed tickets authenticate nothing.
///
/// Pub/events and the attach registry key by the grant subject,
/// so named subjects, provisioned, and loopback never
/// cross-deliver. `None` = rejected.
pub(crate) fn authenticate_subject(
    state: &DashboardState,
    query: &HashMap<String, String>,
) -> Option<SocketGrant> {
    let gated = state.dashboard_auth().required();
    if let Some(ticket) = query.get("ticket") {
        if gated {
            let auth = state.dashboard_auth();
            return socket_tickets().redeem(ticket, |family| auth.family_active(family));
        }
        let claims = verify_ticket_with(ticket_verifier(), ticket).ok()?;
        return Some(SocketGrant {
            subject: claims.subject,
            family: None,
            expires_at: claims.expires_at.max(0) as u64,
        });
    }
    if gated {
        return None;
    }
    if query
        .get("token")
        .is_some_and(|value| state.dashboard_token_matches(value))
    {
        Some(SocketGrant {
            subject: LOOPBACK_SUBJECT.to_string(),
            family: None,
            expires_at: u64::MAX,
        })
    } else {
        None
    }
}

/// Authenticated `/api/ws` grant, keeping desktop-operator authority
/// strictly distinct from dashboard-only grants.
struct WsGrant {
    grant: SocketGrant,
    desktop_operator: bool,
}

/// Authenticate a `GET /api/ws` query credential: in off mode,
/// accepts either a single-use signed ticket (desktop-operator or
/// dashboard-only, checked disjointly) or `?token=` matching either
/// the desktop operator token or the dashboard session token. Gated
/// mode delegates exclusively to single-use socket tickets.
fn authenticate_ws_subject(
    state: &DashboardState,
    query: &HashMap<String, String>,
) -> Option<WsGrant> {
    let gated = state.dashboard_auth().required();
    if let Some(ticket) = query.get("ticket") {
        if gated {
            let auth = state.dashboard_auth();
            let grant = socket_tickets().redeem(ticket, |family| auth.family_active(family))?;
            return Some(WsGrant {
                grant,
                desktop_operator: false,
            });
        }
        let (claims, desktop_operator) = verify_ws_ticket_with(ticket_verifier(), ticket).ok()?;
        let subject = if desktop_operator {
            DESKTOP_OPERATOR_ATTACH_SUBJECT.to_owned()
        } else {
            claims.subject
        };
        return Some(WsGrant {
            grant: SocketGrant {
                subject,
                family: None,
                expires_at: claims.expires_at.max(0) as u64,
            },
            desktop_operator,
        });
    }
    if gated {
        return None;
    }
    let token = query.get("token")?;
    if state.desktop_operator_token_matches(token) {
        return Some(WsGrant {
            grant: SocketGrant {
                subject: DESKTOP_OPERATOR_ATTACH_SUBJECT.to_owned(),
                family: None,
                expires_at: u64::MAX,
            },
            desktop_operator: true,
        });
    }
    if state.dashboard_token_matches(token) {
        return Some(WsGrant {
            grant: SocketGrant {
                subject: LOOPBACK_SUBJECT.to_owned(),
                family: None,
                expires_at: u64::MAX,
            },
            desktop_operator: false,
        });
    }
    None
}

/// Browser-origin refusal for a chat upgrade/subscription, applied
/// BEFORE `on_upgrade`: a present `Origin` must be same-origin with
/// the `Host` authority, and `Sec-Fetch-Site: cross-site` or
/// `same-site` refuses (absent headers stay allowed for
/// non-browser clients; the credential check still gates them).
/// Shares the router guard's helper so direct handler calls and
/// routed calls agree.
pub(crate) fn ws_browser_refusal(headers: &HeaderMap) -> Option<Response> {
    let host_authority = headers
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok());
    crate::http::browser_request_refusal(headers, host_authority)
        .map(|detail| err_response(StatusCode::FORBIDDEN, detail))
}

/// `POST /api/auth/ws-ticket` — SPA shape `{ticket, ttl_seconds}`.
///
/// A present `VerifiedDashboard` extension mints a single-use
/// socket ticket: session bearers (family `Some`) mint tickets
/// bound to that family after a family-liveness check —
/// revoked/expired families get 401 without issuing — while
/// provisioned bearers (family `None`, whose `expires_at` 0
/// means never expiring) mint unbound tickets. Gated mints
/// answer `{ticket, ttl_seconds: 30}` with `no-store`; a full
/// store is 503. Without the extension, off mode keeps the
/// legacy HMAC issuer byte-for-byte, and gated mode answers 401
/// (a guard bypass must never mint).
pub async fn post_ws_ticket(State(state): State<DashboardState>, request: Request) -> Response {
    if let Some(verified) = request
        .extensions()
        .get::<crate::dashboard_auth_routes::VerifiedDashboard>()
    {
        let (subject, family) = match &verified.family {
            Some(family) => {
                if !state.dashboard_auth().family_active(family) {
                    return err_response(
                        StatusCode::UNAUTHORIZED,
                        "dashboard session ended; sign in again",
                    );
                }
                (
                    format!("{}:{}", verified.identity.user_id, family),
                    Some(family.clone()),
                )
            }
            // Provisioned bearer: no family to bind to, and its
            // `expires_at` 0 means never expiring — never min it
            // into the ticket TTL.
            None => (SOCKET_PROVISIONED_SUBJECT.to_owned(), None),
        };
        return match socket_tickets().issue(subject, family) {
            Some((ticket, ttl_seconds)) => {
                let mut resp = Json(json!({
                    "ticket": ticket,
                    "ttl_seconds": ttl_seconds,
                }))
                .into_response();
                resp.headers_mut().insert(
                    axum::http::header::CACHE_CONTROL,
                    axum::http::HeaderValue::from_static("no-store"),
                );
                resp
            }
            None => err_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "socket ticket store at capacity",
            ),
        };
    }
    if state.dashboard_auth().required() {
        return err_response(StatusCode::UNAUTHORIZED, "authentication required");
    }
    if crate::http::request_operator_bearer_matches(&state, request.headers()) {
        match axum::body::to_bytes(request.into_body(), 1024).await {
            Ok(bytes) if bytes.is_empty() => {}
            _ => {
                return err_response(
                    StatusCode::BAD_REQUEST,
                    "desktop operator ws-ticket request body must be empty",
                );
            }
        }
        return match issue_desktop_operator_ticket_with(ticket_issuer(), &random_jti()) {
            Ok(ticket) => {
                let mut resp = Json(json!({
                    "ticket": ticket,
                    "ttl_seconds": TICKET_TTL_SECONDS,
                }))
                .into_response();
                resp.headers_mut().insert(
                    axum::http::header::CACHE_CONTROL,
                    axum::http::HeaderValue::from_static("no-store"),
                );
                resp
            }
            Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, format!("ws ticket: {e}")),
        };
    }
    match issue_ticket_with(ticket_issuer(), &random_jti()) {
        Ok(ticket) => Json(json!({
            "ticket": ticket,
            "ttl_seconds": TICKET_TTL_SECONDS,
        }))
        .into_response(),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, format!("ws ticket: {e}")),
    }
}

fn err_response(status: StatusCode, detail: impl Into<String>) -> Response {
    (
        status,
        Json(json!({ "detail": detail.into(), "error": "api_error" })),
    )
        .into_response()
}

/// Final close frame for a socket whose lease fired (logout,
/// terminal refresh failure, expiry): 4401 `Unauthorized`.
fn revoked_close() -> AxCloseFrame {
    AxCloseFrame {
        code: SOCKET_REVOKED_CLOSE_CODE,
        reason: SOCKET_REVOKED_CLOSE_REASON.to_string().into(),
    }
}

/// Bind a revocation lease to a redeemed grant: a family watch
/// in gated mode, a provisioned-cap timer for provisioned
/// grants, perpetually live off mode.
fn lease_for(state: &DashboardState, grant: &SocketGrant) -> SocketLease {
    SocketLease::for_grant(state.dashboard_auth(), grant)
}

// ---- query + credential helpers ------------------------------------------

fn url_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                match u8::from_str_radix(hex, 16) {
                    Ok(byte) => {
                        out.push(byte);
                        i += 3;
                    }
                    Err(_) => {
                        out.push(bytes[i]);
                        i += 1;
                    }
                }
            }
            byte => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub(crate) fn parse_query_map(query: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        match pair.split_once('=') {
            Some((k, v)) => {
                out.insert(k.to_owned(), url_decode(v));
            }
            None => {
                out.insert(pair.to_owned(), String::new());
            }
        }
    }
    out
}

/// Verdict-only credential classifier. Test-only since D9b:
/// every production call site needs the redeemed grant (its
/// subject and family for the bus key and the revocation
/// lease), and single-use tickets cannot be redeemed twice, so
/// production calls `authenticate_subject` once and keeps the
/// grant instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(test)]
enum Credential {
    Ticket,
    LoopbackToken,
    Rejected,
}

/// A presented ticket must verify (single-use); when no ticket is
/// presented the SPA's injected `?token=` is accepted only in off
/// mode and only when its value matches the dashboard token — in
/// gated mode even the correct dashboard token is rejected. A
/// wrong or empty token value is rejected — presence of the key
/// alone authenticates nothing. `?internal=` is rejected: this
/// daemon mints no internal credential. An external PTY child can
/// attach to the tui-gateway directly via `HERMES_TUI_GATEWAY_URL`.
#[cfg(test)]
fn ws_credential(state: &DashboardState, query: &HashMap<String, String>) -> Credential {
    if query.contains_key("ticket") {
        if authenticate_subject(state, query).is_some() {
            Credential::Ticket
        } else {
            Credential::Rejected
        }
    } else if !state.dashboard_auth().required()
        && query
            .get("token")
            .is_some_and(|value| state.dashboard_token_matches(value))
    {
        Credential::LoopbackToken
    } else {
        Credential::Rejected
    }
}

// ---- in-process bus: /api/pub + /api/events and the ?attach= registry ----
//
// `routes()` is stateless (merged by the integrator with only
// `DashboardState`), so the pub/events fan-out and the keep-alive
// attach registry live in one `OnceLock` process singleton. Keys are
// `(subject, channel)` for the bus and `(subject, upstream, attach)`
// for the registry: ticket subjects (loopback vs named) and distinct
// gateways never cross-deliver. Python shapes mirrored here:
// channel regex `^[A-Za-z0-9._-]{1,128}$`, verbatim text fan-out,
// keep-alive TTL 30 min (`pty_session.PtySessionRegistry(ttl=30*60)`),
// 1 MiB ring-buffer cap. Heartbeats, SSE framing, and event-id resume
// are additive over Python's WS-only sidecars.

const EVENT_HISTORY_CAP: usize = 256;
const EVENT_SUBSCRIBER_CAP: usize = 256;
const MAX_EVENT_PAYLOAD_BYTES: usize = 1024 * 1024;
const ATTACH_TTL: Duration = Duration::from_secs(30 * 60);
const ATTACH_FRAME_CAP: usize = 512;
const ATTACH_BYTES_CAP: usize = 1024 * 1024;
const SSE_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(15);

fn valid_channel(channel: &str) -> bool {
    !channel.is_empty()
        && channel.len() <= 128
        && channel
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn valid_attach_token(token: &str) -> bool {
    !token.is_empty() && token.len() <= 256 && !token.chars().any(|c| c == '\0' || c.is_control())
}

#[derive(Debug, Clone)]
struct BusEvent {
    id: u64,
    payload: String,
}

#[derive(Debug)]
struct AttachEntry {
    gateway_session_id: Option<String>,
    // Kept per the registry entry contract; expiry runs off last_seen.
    #[allow(dead_code)]
    created_at: Instant,
    last_seen: Instant,
    frames: VecDeque<String>,
    bytes: usize,
}

type SubjectChannel = (String, String);
type AttachKey = (String, String, String);

#[derive(Debug, Default)]
struct BusInner {
    history: HashMap<SubjectChannel, VecDeque<BusEvent>>,
    subscribers: HashMap<SubjectChannel, Vec<(u64, mpsc::Sender<BusEvent>)>>,
    next_event_id: u64,
    next_subscriber_token: u64,
    attach: HashMap<AttachKey, AttachEntry>,
    active_attach: HashMap<SubjectChannel, String>,
}

#[derive(Debug, Default)]
struct Bus {
    inner: Mutex<BusInner>,
}

fn bus() -> &'static Bus {
    static BUS: OnceLock<Bus> = OnceLock::new();
    BUS.get_or_init(Bus::default)
}

impl Bus {
    fn lock(&self) -> std::sync::MutexGuard<'_, BusInner> {
        // Poisoned lock (a panicked holder) must not cascade: recover.
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Publish one verbatim payload to `(subject, channel)`; returns its
/// monotonic event id (SSE `Last-Event-ID` resume currency).
fn bus_publish(subject: &str, channel: &str, payload: String) -> u64 {
    let (id, targets) = {
        let mut inner = bus().lock();
        inner.next_event_id += 1;
        let id = inner.next_event_id;
        let ring = inner
            .history
            .entry((subject.to_owned(), channel.to_owned()))
            .or_default();
        ring.push_back(BusEvent {
            id,
            payload: payload.clone(),
        });
        while ring.len() > EVENT_HISTORY_CAP {
            ring.pop_front();
        }
        let targets = inner
            .subscribers
            .get(&(subject.to_owned(), channel.to_owned()))
            .map(|subs| subs.iter().map(|(_, tx)| tx.clone()).collect::<Vec<_>>())
            .unwrap_or_default();
        (id, targets)
    };
    for tx in targets {
        // Lagging/closed subscribers drop the event; history keeps it
        // for SSE resume.
        let _ = tx.try_send(BusEvent {
            id,
            payload: payload.clone(),
        });
    }
    id
}

/// Register a subscriber and snapshot history under the same lock, so
/// no event falls between the replay snapshot and live delivery.
fn bus_subscribe(subject: &str, channel: &str) -> (u64, mpsc::Receiver<BusEvent>, Vec<BusEvent>) {
    let (tx, rx) = mpsc::channel(EVENT_SUBSCRIBER_CAP);
    let mut inner = bus().lock();
    inner.next_subscriber_token += 1;
    let token = inner.next_subscriber_token;
    inner
        .subscribers
        .entry((subject.to_owned(), channel.to_owned()))
        .or_default()
        .push((token, tx));
    let history = inner
        .history
        .get(&(subject.to_owned(), channel.to_owned()))
        .map(|ring| ring.iter().cloned().collect())
        .unwrap_or_default();
    (token, rx, history)
}

fn bus_unsubscribe(subject: &str, channel: &str, token: u64) {
    let mut inner = bus().lock();
    let key = (subject.to_owned(), channel.to_owned());
    if let Some(subs) = inner.subscribers.get_mut(&key) {
        subs.retain(|(t, _)| *t != token);
        if subs.is_empty() {
            inner.subscribers.remove(&key);
        }
    }
}

fn attach_prune_locked(inner: &mut BusInner, now: Instant) {
    inner
        .attach
        .retain(|_, entry| now.duration_since(entry.last_seen) < ATTACH_TTL);
    inner.active_attach.retain(|key, attach_id| {
        inner
            .attach
            .contains_key(&(key.0.clone(), key.1.clone(), attach_id.clone()))
    });
}

/// Resolve the attach entry for this connect: an explicit
/// `?attach=` resumes its entry; a plain connect resumes the
/// subject's live active entry (implicit active-session resume) or
/// mints a fresh implicit entry. Returns the attach id, a replay
/// snapshot of buffered outbound frames, and the entry's already
/// known gateway session id, if any.
///
/// When `fence` is given and the resumed entry already knows its
/// gateway session, that session is registered in the bulk-delete
/// in-flight registry here, at attach time — before the pump
/// forwards (or replays) any frame — closing the window between
/// a gateway turn starting and this pump first observing a frame
/// for an already-known session. The registration is owned by
/// the returned [`FenceRegistration`], which unregisters it on drop; a fresh entry with no known session
/// registers nothing here and is fenced by the pump's first
/// observed frame as before. Residual window (documented): a
/// turn started by another process for a session this registry
/// has never attached to stays invisible until a frame is
/// observed here or the session becomes a known attach entry;
/// bulk-delete's DB activity predicate still covers those.
fn attach_resolve(
    subject: &str,
    upstream: &str,
    attach: Option<&str>,
    now: Instant,
    fence: Option<(DashboardState, PathBuf)>,
) -> (String, Vec<String>, FenceRegistration) {
    let mut inner = bus().lock();
    attach_prune_locked(&mut inner, now);
    let active_key = (subject.to_owned(), upstream.to_owned());
    let attach_id = match attach {
        Some(id) => id.to_owned(),
        None => match inner.active_attach.get(&active_key) {
            Some(existing)
                if inner.attach.contains_key(&(
                    subject.to_owned(),
                    upstream.to_owned(),
                    existing.clone(),
                )) =>
            {
                existing.clone()
            }
            _ => {
                let minted = format!("implicit-{}", hex_id());
                inner
                    .active_attach
                    .insert(active_key.clone(), minted.clone());
                minted
            }
        },
    };
    let key = (subject.to_owned(), upstream.to_owned(), attach_id.clone());
    let entry = inner.attach.entry(key).or_insert_with(|| AttachEntry {
        gateway_session_id: None,
        created_at: now,
        last_seen: now,
        frames: VecDeque::new(),
        bytes: 0,
    });
    entry.last_seen = now;
    let known_session = entry.gateway_session_id.clone();
    let replay: Vec<String> = entry.frames.iter().cloned().collect();
    inner.active_attach.insert(active_key, attach_id.clone());
    drop(inner);
    let mut registration = FenceRegistration::new(fence);
    if let Some(session_id) = known_session {
        registration.track(session_id);
    }
    (attach_id, replay, registration)
}

/// Passively observe one outbound (gateway -> browser) text frame:
/// record the mapped gateway session from any `result.session_id`
/// reply (the `session.create` response through the proxy) and ring
/// the frame for replay on reattach.
fn attach_observe_outbound(subject: &str, upstream: &str, attach_id: &str, frame: &str) {
    let Ok(value) = serde_json::from_str::<Value>(frame) else {
        return;
    };
    if !value.is_object() {
        return;
    }
    let session_id = value
        .get("result")
        .and_then(|r| r.get("session_id"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let mut inner = bus().lock();
    if session_id.is_some() {
        inner.active_attach.insert(
            (subject.to_owned(), upstream.to_owned()),
            attach_id.to_owned(),
        );
    }
    let key = (
        subject.to_owned(),
        upstream.to_owned(),
        attach_id.to_owned(),
    );
    let Some(entry) = inner.attach.get_mut(&key) else {
        return;
    };
    entry.last_seen = Instant::now();
    if let Some(session_id) = session_id {
        entry.gateway_session_id = Some(session_id);
    }
    entry.bytes += frame.len();
    entry.frames.push_back(frame.to_owned());
    while entry.frames.len() > ATTACH_FRAME_CAP || entry.bytes > ATTACH_BYTES_CAP {
        match entry.frames.pop_front() {
            Some(evicted) => entry.bytes = entry.bytes.saturating_sub(evicted.len()),
            None => break,
        }
    }
}

#[cfg(test)]
fn attach_gateway_session(subject: &str, upstream: &str, attach_id: &str) -> Option<String> {
    let inner = bus().lock();
    inner
        .attach
        .get(&(
            subject.to_owned(),
            upstream.to_owned(),
            attach_id.to_owned(),
        ))
        .and_then(|entry| entry.gateway_session_id.clone())
}

fn hex_id() -> String {
    random_bytes(8).iter().map(|b| format!("{b:02x}")).collect()
}

// ---- /api/ws proxy ---------------------------------------------------------

/// Env var naming the tui-gateway upstream (`PORT_TUI_WS`; bare port
/// or `host:port`). Shared with `serve.rs`'s startup warning so the
/// warning and the proxy can never drift apart.
pub const PORT_TUI_WS_ENV: &str = "PORT_TUI_WS";

/// Upstream tui-gateway URL from a `PORT_TUI_WS` value: bare port or
/// `host:port`, endpoint `/ws` (the hermes-tui-gateway router path).
/// `None` when unset/empty/unparseable.
pub(crate) fn upstream_url_from_value(raw: Option<&str>) -> Option<String> {
    let raw = raw?.trim();
    if raw.is_empty() {
        return None;
    }
    if let Ok(addr) = raw.parse::<SocketAddr>() {
        Some(format!("ws://{addr}/ws"))
    } else if let Ok(port) = raw.parse::<u16>() {
        Some(format!("ws://127.0.0.1:{port}/ws"))
    } else {
        None
    }
}

fn upstream_url() -> Option<String> {
    // Troll lease default when the shell did not export PORT_TUI_WS.
    upstream_url_from_value(crate::config::env_or_troll(PORT_TUI_WS_ENV).as_deref())
}

/// Whether an upstream `PORT_TUI_WS` URL targets a literal loopback
/// IP over `ws://` with no userinfo (hostnames like `localhost` are
/// rejected to avoid DNS/hosts indirection).
fn upstream_is_loopback(upstream: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(upstream) else {
        return false;
    };
    if url.scheme() != "ws" || !url.username().is_empty() || url.password().is_some() {
        return false;
    }
    let Some(host) = url.host_str() else {
        return false;
    };
    let host = host
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(host);
    host.parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

async fn connect_upstream_ws(
    upstream: &str,
    bridge_ticket: Option<&str>,
) -> Result<
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>,
    String,
> {
    use tungstenite::client::IntoClientRequest as _;
    // Build a clean request so no browser-supplied headers ever cross
    // to the gateway; attach only the daemon-minted bridge ticket.
    let mut request = upstream
        .into_client_request()
        .map_err(|e| format!("invalid upstream request: {e}"))?;
    request.headers_mut().remove(DESKTOP_BRIDGE_HEADER);
    if let Some(ticket) = bridge_ticket {
        let value = axum::http::HeaderValue::from_str(ticket)
            .map_err(|_| "invalid desktop bridge ticket header".to_owned())?;
        request.headers_mut().insert(
            axum::http::header::HeaderName::from_static(DESKTOP_BRIDGE_HEADER),
            value,
        );
    }
    let (ws_stream, _resp) = tokio_tungstenite::connect_async(request)
        .await
        .map_err(|e| e.to_string())?;
    Ok(ws_stream)
}

fn ax_close_to_tungstenite(frame: AxCloseFrame) -> tungstenite::protocol::CloseFrame {
    tungstenite::protocol::CloseFrame {
        code: frame.code.into(),
        reason: frame.reason.to_string().into(),
    }
}

fn tungstenite_close_to_ax(frame: tungstenite::protocol::CloseFrame) -> AxCloseFrame {
    AxCloseFrame {
        code: u16::from(frame.code),
        reason: frame.reason.to_string().into(),
    }
}

fn ax_to_tungstenite(msg: AxMessage) -> Option<tungstenite::Message> {
    match msg {
        AxMessage::Text(t) => Some(tungstenite::Message::Text(t.to_string().into())),
        AxMessage::Binary(b) => Some(tungstenite::Message::Binary(b)),
        AxMessage::Ping(p) => Some(tungstenite::Message::Ping(p)),
        AxMessage::Pong(p) => Some(tungstenite::Message::Pong(p)),
        AxMessage::Close(frame) => Some(tungstenite::Message::Close(
            frame.map(ax_close_to_tungstenite),
        )),
    }
}

fn tungstenite_to_ax(msg: tungstenite::Message) -> Option<AxMessage> {
    match msg {
        tungstenite::Message::Text(t) => Some(AxMessage::Text(t.to_string().into())),
        tungstenite::Message::Binary(b) => Some(AxMessage::Binary(b)),
        tungstenite::Message::Ping(p) => Some(AxMessage::Ping(p)),
        tungstenite::Message::Pong(p) => Some(AxMessage::Pong(p)),
        tungstenite::Message::Close(frame) => {
            Some(AxMessage::Close(frame.map(tungstenite_close_to_ax)))
        }
        tungstenite::Message::Frame(_) => None,
    }
}

/// Bidirectional frame pump between the browser socket and the
/// tui-gateway upstream. First side to end closes the other.
/// Outbound text frames are passively observed into the attach
/// registry (session mapping + replay ring); a reattach's buffered
/// frames are replayed to the client before live pumping starts.
/// Session id from one outbound frame's `result.session_id`
/// (the same field [`attach_observe_outbound`] records).
fn frame_session_id(frame: &str) -> Option<String> {
    let value = serde_json::from_str::<Value>(frame).ok()?;
    value
        .get("result")
        .and_then(|r| r.get("session_id"))
        .and_then(Value::as_str)
        .map(str::to_owned)
}

/// Keep the bulk-delete in-flight fence (RuntimeState per-session
/// registry) in sync with the session this connection is attached
/// to: register on first observation, re-register on session
/// change, unregister on drop (pump end or cancellation).
/// Cross-process turns (gateway process, cron ticker) are not
/// visible here; those stay covered by the writer lock plus the
/// 300s DB activity predicate in bulk-delete.
///
/// `attach_resolve` seeds the fence before returning. A new entry
/// with no session is registered when the pump observes its first id.
struct FenceRegistration {
    fence: Option<(DashboardState, PathBuf)>,
    registered: Option<(String, crate::state::InflightSessionGuard)>,
}

impl FenceRegistration {
    fn new(fence: Option<(DashboardState, PathBuf)>) -> Self {
        Self {
            fence,
            registered: None,
        }
    }

    fn observe(&mut self, frame: &str) {
        if let Some(session_id) = frame_session_id(frame) {
            self.track(session_id);
        }
    }

    fn track(&mut self, session_id: String) {
        let Some((state, home)) = self.fence.as_ref() else {
            return;
        };
        if self
            .registered
            .as_ref()
            .is_some_and(|(current, _)| *current == session_id)
        {
            return;
        }
        let guard = state.track_inflight_session(home, &session_id);
        self.registered = Some((session_id, guard));
    }
}

struct ProxyContext {
    upstream: String,
    subject: String,
    attach_id: String,
    replay: Vec<String>,
    bridge_ticket: Option<String>,
}

async fn proxy_socket(
    socket: WebSocket,
    ctx: ProxyContext,
    fence: FenceRegistration,
    mut lease: SocketLease,
) {
    let ProxyContext {
        upstream,
        subject,
        attach_id,
        replay,
        bridge_ticket,
    } = ctx;
    // A lease dead before pump setup never dials upstream: the
    // fence registration drops with the return and unregisters.
    if !lease.is_live() {
        let mut socket = socket;
        let _ = socket.send(AxMessage::Close(Some(revoked_close()))).await;
        return;
    }
    let ws_stream = match connect_upstream_ws(&upstream, bridge_ticket.as_deref()).await {
        Ok(stream) => stream,
        Err(e) => {
            let mut socket = socket;
            let frame = json!({
                "error": "tui_gateway_unavailable",
                "detail": format!("could not reach tui gateway at {upstream}: {e}"),
            });
            let _ = socket.send(AxMessage::Text(frame.to_string().into())).await;
            let _ = socket
                .send(AxMessage::Close(Some(AxCloseFrame {
                    code: 1011,
                    reason: "tui gateway unavailable".to_string().into(),
                })))
                .await;
            return;
        }
    };
    let (mut client_tx, mut client_rx) = socket.split();
    let (mut upstream_tx, mut upstream_rx) = ws_stream.split();

    // A revocation that landed during the upstream dial must not
    // serve the replay backlog: close before the first frame.
    if !lease.is_live() {
        let _ = client_tx
            .send(AxMessage::Close(Some(revoked_close())))
            .await;
        let _ = upstream_tx.send(tungstenite::Message::Close(None)).await;
        return;
    }

    // Reattach replay first, before any live upstream frame is pumped.
    for frame in &replay {
        if client_tx
            .send(AxMessage::Text(frame.clone().into()))
            .await
            .is_err()
        {
            return;
        }
    }

    let client_to_upstream = async {
        while let Some(Ok(msg)) = client_rx.next().await {
            let is_close = matches!(msg, AxMessage::Close(_));
            let Some(out) = ax_to_tungstenite(msg) else {
                continue;
            };
            if upstream_tx.send(out).await.is_err() || is_close {
                break;
            }
        }
    };
    let observed_upstream = upstream.clone();
    let observed_subject = subject.clone();
    let observed_attach = attach_id.clone();
    let upstream_to_client = async {
        let mut fence = fence;
        while let Some(Ok(msg)) = upstream_rx.next().await {
            let is_close = matches!(msg, tungstenite::Message::Close(_));
            if let tungstenite::Message::Text(text) = &msg {
                // Observe BEFORE forwarding: once the client sees the
                // reply, the registry mapping is already recorded.
                attach_observe_outbound(
                    &observed_subject,
                    &observed_upstream,
                    &observed_attach,
                    text,
                );
                fence.observe(text);
            }
            let Some(out) = tungstenite_to_ax(msg) else {
                continue;
            };
            if client_tx.send(out).await.is_err() || is_close {
                break;
            }
        }
    };
    let mut revoked = false;
    tokio::select! {
        _ = client_to_upstream => {}
        _ = upstream_to_client => {}
        _ = lease.wait() => {
            revoked = true;
        }
    }
    // Revocation ends with the 4401 as the final client frame —
    // never a trailing `Close(None)` after it. The fence drops
    // with the return and unregisters either way.
    if revoked {
        let _ = client_tx
            .send(AxMessage::Close(Some(revoked_close())))
            .await;
    } else {
        let _ = client_tx.send(AxMessage::Close(None)).await;
    }
    let _ = upstream_tx.send(tungstenite::Message::Close(None)).await;
}

async fn ws_with_upstream(
    state: &DashboardState,
    headers: &HeaderMap,
    uri: Uri,
    ws: WebSocketUpgrade,
    upstream: Option<String>,
) -> Response {
    if let Some(refusal) = ws_browser_refusal(headers) {
        return refusal;
    }
    let query = parse_query_map(uri.query().unwrap_or(""));
    let Some(ws_grant) = authenticate_ws_subject(state, &query) else {
        return err_response(
            StatusCode::UNAUTHORIZED,
            "invalid or missing websocket ticket",
        );
    };
    // A lease dead between redemption and setup never reaches
    // the pump: no attach entry, no replay, no dial.
    let lease = lease_for(state, &ws_grant.grant);
    if !lease.is_live() {
        return err_response(
            StatusCode::UNAUTHORIZED,
            "dashboard session ended; sign in again",
        );
    }
    let subject = ws_grant.grant.subject;
    let Some(upstream) = upstream else {
        return err_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "tui gateway unavailable: PORT_TUI_WS is unset or invalid",
        );
    };
    let attach = query.get("attach").filter(|v| !v.is_empty());
    if let Some(token) = attach
        && !valid_attach_token(token)
    {
        return err_response(StatusCode::BAD_REQUEST, "invalid attach token");
    }
    let bridge_ticket = if ws_grant.desktop_operator {
        if !upstream_is_loopback(&upstream) {
            return err_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "desktop bridge requires a loopback tui gateway upstream",
            );
        }
        let Some(bridge_key) = state.desktop_bridge_key() else {
            return err_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "desktop bridge unavailable: HERMES_DESKTOP_BRIDGE_KEY is unset",
            );
        };
        match issue_desktop_bridge_ticket(bridge_key) {
            Ok(ticket) => Some(ticket),
            Err(_) => {
                return err_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "desktop bridge unavailable: failed to mint bridge ticket",
                );
            }
        }
    } else {
        None
    };
    // Bulk-delete fence context: the profile this socket serves
    // (same resolution bulk-delete uses), so an attached session
    // registers in the per-session in-flight registry for exactly
    // this profile. Unresolvable profile = no registration (the
    // 300s DB predicate still fences). Resolved before
    // `attach_resolve` so a known session registers at attach
    // time; the seeded fence below owns that registration and
    // unregisters it on drop (upgrade never runs, pump end, or
    // cancellation — the `on_upgrade` closure owns it until the
    // pump takes it).
    let fence_ctx = profile_home(state, query.get("profile").map(String::as_str))
        .ok()
        .map(|home| ((*state).clone(), home));
    let (attach_id, replay, fence) = attach_resolve(
        &subject,
        &upstream,
        attach.map(String::as_str),
        Instant::now(),
        fence_ctx,
    );
    let ctx = ProxyContext {
        upstream,
        subject,
        attach_id,
        replay,
        bridge_ticket,
    };
    ws.on_upgrade(move |socket| proxy_socket(socket, ctx, fence, lease))
        .into_response()
}

/// `GET /api/ws` — proxy to the Rust tui-gateway (`PORT_TUI_WS`).
pub async fn get_ws(
    State(state): State<DashboardState>,
    headers: HeaderMap,
    uri: Uri,
    ws: WebSocketUpgrade,
) -> Response {
    ws_with_upstream(&state, &headers, uri, ws, upstream_url()).await
}

// ---- /api/pty --------------------------------------------------------------

/// Terminal input from the browser socket to the blocking PTY writer.
enum PtyInput {
    Bytes(Vec<u8>),
    Resize(u16, u16),
}

/// A spawned PTY child plus its master ends. Split into threads by
/// [`handle_pty_socket`]: reader thread, writer thread (owns the
/// master for resize + the child handle for kill-on-EOF).
struct SpawnedPty {
    master: Box<dyn portable_pty::MasterPty + Send>,
    reader: Box<dyn Read + Send>,
    writer: Box<dyn Write + Send>,
    child: Box<dyn portable_pty::Child + Send + Sync>,
}

/// Spawn `program args` behind a fresh PTY. Internal test seam: tests
/// pass `/bin/sh -c ...` here; production passes the resolved TUI
/// command. Env entries containing NUL are rejected, never panicked.
fn spawn_pty_command(
    program: &str,
    args: &[String],
    cwd: Option<&Path>,
    envs: &[(String, String)],
    size: portable_pty::PtySize,
) -> Result<SpawnedPty, String> {
    for (k, v) in envs {
        if k.contains('\0') || v.contains('\0') {
            return Err("invalid environment entry for PTY child".to_string());
        }
    }
    if program.contains('\0') || args.iter().any(|a| a.contains('\0')) {
        return Err("invalid command for PTY child".to_string());
    }
    let system = portable_pty::native_pty_system();
    let pair = system
        .openpty(size)
        .map_err(|e| format!("could not open PTY: {e}"))?;
    let mut cmd = portable_pty::CommandBuilder::new(program);
    cmd.args(args.iter().map(String::as_str));
    if let Some(dir) = cwd {
        cmd.cwd(dir);
    }
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let child = pair
        .slave
        .spawn_command(cmd)
        .map_err(|e| format!("could not spawn `{program}`: {e}"))?;
    let reader = pair
        .master
        .try_clone_reader()
        .map_err(|e| format!("could not clone PTY reader: {e}"))?;
    let writer = pair
        .master
        .take_writer()
        .map_err(|e| format!("could not take PTY writer: {e}"))?;
    Ok(SpawnedPty {
        master: pair.master,
        reader,
        writer,
        child,
    })
}

enum PtyCommand {
    BuiltIn(String),
    External(String, Vec<String>),
}

/// Use the configured external program, or find the Rust CLI beside
/// the daemon and fall back to PATH.
fn resolve_tui_command() -> PtyCommand {
    if let Ok(bin) = std::env::var("HERMES_TUI_BIN") {
        let bin = bin.trim();
        if !bin.is_empty() {
            return PtyCommand::External(bin.to_owned(), vec!["chat".to_owned()]);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("hermes-agent");
        if sibling.exists() {
            return PtyCommand::BuiltIn(sibling.display().to_string());
        }
    }
    PtyCommand::BuiltIn("hermes-agent".to_owned())
}

/// Full-frame resize escape `\x1b[RESIZE:cols;rows]` (Python
/// `_RESIZE_RE` with `match.end() == len(raw)`), consumed locally and
/// never written to the PTY. Dims clamp into u16; zero is rejected.
fn parse_resize_escape(bytes: &[u8]) -> Option<(u16, u16)> {
    let text = std::str::from_utf8(bytes).ok()?;
    let inner = text.strip_prefix("\x1b[RESIZE:")?.strip_suffix(']')?;
    let (cols, rows) = inner.split_once(';')?;
    let cols: u16 = cols.parse().ok()?;
    let rows: u16 = rows.parse().ok()?;
    if cols == 0 || rows == 0 {
        return None;
    }
    Some((cols, rows))
}

/// JSON resize control frame `{"type":"resize","cols":n,"rows":n}`.
fn parse_json_resize(text: &str) -> Option<(u16, u16)> {
    let value: Value = serde_json::from_str(text).ok()?;
    if value.get("type").and_then(Value::as_str) != Some("resize") {
        return None;
    }
    let cols = u16::try_from(value.get("cols").and_then(Value::as_u64)?).ok()?;
    let rows = u16::try_from(value.get("rows").and_then(Value::as_u64)?).ok()?;
    if cols == 0 || rows == 0 {
        return None;
    }
    Some((cols, rows))
}

fn classify_client_frame(text: Option<&str>, binary: Option<&[u8]>) -> Option<PtyInput> {
    let bytes: &[u8] = match (text, binary) {
        (_, Some(b)) => b,
        (Some(t), None) => t.as_bytes(),
        (None, None) => return None,
    };
    if bytes.is_empty() {
        return None;
    }
    if let Some((cols, rows)) = parse_resize_escape(bytes) {
        return Some(PtyInput::Resize(cols, rows));
    }
    if let Some(t) = text
        && let Some((cols, rows)) = parse_json_resize(t)
    {
        return Some(PtyInput::Resize(cols, rows));
    }
    Some(PtyInput::Bytes(bytes.to_vec()))
}

/// Python `_pty_fail` line shape: red ANSI sentence, then close 1011.
fn pty_fail_text(detail: &str) -> String {
    let text = detail.trim();
    let sentence = if text.is_empty() {
        "the terminal process could not be launched.".to_string()
    } else if text.ends_with(['.', '!', '?']) {
        text.to_string()
    } else {
        format!("{text}.")
    };
    format!(
        "\r\n\x1b[31mChat could not start: {sentence} Check the server log \
         (`hermes dashboard` terminal) and click Start new session.\x1b[0m\r\n"
    )
}

fn fail_close() -> AxMessage {
    AxMessage::Close(Some(AxCloseFrame {
        code: 1011,
        reason: "chat start failed".to_string().into(),
    }))
}

/// Legacy 1:1 pump (Python `_legacy_pump`): child output → binary WS
/// frames; WS input → PTY bytes; resize frames consumed locally.
/// Socket end or child EOF tears down both directions and kills the
/// child (writer thread owns the child handle and kills on exit).
async fn handle_pty_socket(socket: WebSocket, plan: PtyPlan, mut lease: SocketLease) {
    // A lease dead before setup never spawns: browser-facing
    // auth failure never starts a child.
    if !lease.is_live() {
        let mut socket = socket;
        let _ = socket.send(AxMessage::Close(Some(revoked_close()))).await;
        return;
    }
    let spawned = match plan {
        PtyPlan::Fail(detail) => {
            let mut socket = socket;
            let _ = socket
                .send(AxMessage::Text(pty_fail_text(&detail).into()))
                .await;
            let _ = socket.send(fail_close()).await;
            return;
        }
        PtyPlan::Spawn {
            program,
            args,
            cwd,
            envs,
        } => match spawn_pty_command(
            &program,
            &args,
            cwd.as_deref(),
            &envs,
            portable_pty::PtySize::default(),
        ) {
            Ok(spawned) => spawned,
            Err(e) => {
                let mut socket = socket;
                let _ = socket.send(AxMessage::Text(pty_fail_text(&e).into())).await;
                let _ = socket.send(fail_close()).await;
                return;
            }
        },
    };

    let SpawnedPty {
        master,
        mut reader,
        mut writer,
        mut child,
    } = spawned;

    // PTY -> async pump: blocking reads on a worker thread.
    let (out_tx, mut out_rx) = mpsc::channel::<Vec<u8>>(32);
    tokio::task::spawn_blocking(move || {
        let mut buf = [0u8; PTY_READ_CHUNK];
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if out_tx.blocking_send(buf[..n].to_vec()).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    // Async pump -> PTY: blocking writes/resizes on a worker thread.
    // Owns the master + child, so closing the channel kills the child.
    let (in_tx, mut in_rx) = mpsc::channel::<PtyInput>(32);
    tokio::task::spawn_blocking(move || {
        while let Some(input) = in_rx.blocking_recv() {
            match input {
                PtyInput::Bytes(bytes) => {
                    if writer.write_all(&bytes).is_err() {
                        break;
                    }
                    let _ = writer.flush();
                }
                PtyInput::Resize(cols, rows) => {
                    let _ = master.resize(portable_pty::PtySize {
                        rows,
                        cols,
                        pixel_width: 0,
                        pixel_height: 0,
                    });
                }
            }
        }
        let _ = child.kill();
        let _ = child.wait();
    });

    let (mut ws_tx, mut ws_rx) = socket.split();
    let mut revoked = false;
    loop {
        tokio::select! {
            chunk = out_rx.recv() => {
                match chunk {
                    Some(bytes) => {
                        if ws_tx.send(AxMessage::Binary(bytes.into())).await.is_err() {
                            break;
                        }
                    }
                    None => break, // child EOF: close below unparks ws_rx
                }
            }
            msg = ws_rx.next() => {
                match msg {
                    Some(Ok(AxMessage::Text(t))) => {
                        if let Some(input) = classify_client_frame(Some(&t), None)
                            && in_tx.send(input).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(AxMessage::Binary(b))) => {
                        if let Some(input) = classify_client_frame(None, Some(&b))
                            && in_tx.send(input).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(AxMessage::Close(_))) | None => break,
                    Some(Ok(_)) => {}
                    Some(Err(_)) => break,
                }
            }
            _ = lease.wait() => {
                revoked = true;
                break;
            }
        }
    }
    // Revocation ends with the 4401 as the final frame — never a
    // trailing `Close(None)` after it.
    if revoked {
        let _ = ws_tx.send(AxMessage::Close(Some(revoked_close()))).await;
    } else {
        let _ = ws_tx.send(AxMessage::Close(None)).await;
    }
    // Dropping in_tx ends the writer thread, which kills the child;
    // the reader then hits EOF and the read thread exits.
}

/// Resolved spawn (or pre-spawn failure) for one `/api/pty` connect.
enum PtyPlan {
    Fail(String),
    Spawn {
        program: String,
        args: Vec<String>,
        cwd: Option<PathBuf>,
        envs: Vec<(String, String)>,
    },
}

fn bad_value(query: &HashMap<String, String>, key: &str) -> bool {
    query
        .get(key)
        .is_some_and(|v| v.chars().any(|c| c == '\0' || c.is_control()))
}

/// Validate a `?resume=` session id against the owning profile's
/// `state.db` (read-only door: never creates, never writes). Python
/// resolves the newest descendant leaf; the read-only store exposes
/// no continuation-edge lineage walk, so existence is validated here
/// and the id passes through verbatim. Unknown/unreadable sessions
/// are a typed failure detail (red line + close 1011 upstream).
fn validate_resume_session(home: &Path, resume: &str) -> Result<String, String> {
    let db_path = home.join("state.db");
    let store = hermes_store::ReadOnlyStore::open_read_only(&db_path).map_err(|_| {
        format!(
            "chat session `{resume}` could not be validated against this profile's session store"
        )
    })?;
    let session_id = hermes_contracts::SessionId::new(resume.to_owned());
    match store.load_session(&session_id) {
        Ok(Some(_record)) => Ok(resume.to_owned()),
        Ok(None) => Err(format!("chat session `{resume}` not found in this profile")),
        Err(_) => Err(format!(
            "chat session `{resume}` could not be validated against this profile's session store"
        )),
    }
}

/// Resolve query params (`resume`, `profile`, `cwd`) to a spawn plan.
/// `profile` is validated by the owning dashboard helper and scopes
/// the child via `HERMES_HOME` (that profile's own home only).
/// `resume` is validated against that profile's own session DB and
/// passed as an argument to the Rust CLI or as an environment variable
/// to the external program.
fn pty_plan(
    state: &DashboardState,
    query: &HashMap<String, String>,
    command: PtyCommand,
) -> PtyPlan {
    if bad_value(query, "resume") || bad_value(query, "profile") || bad_value(query, "cwd") {
        return PtyPlan::Fail("invalid chat parameters".to_string());
    }
    let (program, mut args, external) = match command {
        PtyCommand::BuiltIn(program) => (program, vec!["chat".to_owned()], false),
        PtyCommand::External(program, args) => (program, args, true),
    };
    let mut envs = vec![
        ("HERMES_TUI_DISABLE_MOUSE".to_owned(), "1".to_owned()),
        ("COLORTERM".to_owned(), "truecolor".to_owned()),
    ];
    if external {
        envs.extend([
            ("HERMES_TUI_DASHBOARD".to_owned(), "1".to_owned()),
            ("HERMES_TUI_INLINE".to_owned(), "1".to_owned()),
        ]);
    }
    let profile_name = query.get("profile").filter(|v| !v.is_empty());
    let home = match crate::dashboard_api::profile_home(state, profile_name.map(String::as_str)) {
        Ok(home) => home,
        Err(_resp) => {
            return PtyPlan::Fail(format!(
                "invalid profile `{}`",
                profile_name.map_or("current", |v| v.as_str())
            ));
        }
    };
    if let Some(resume) = query.get("resume").filter(|v| !v.trim().is_empty()) {
        let resume = resume.trim();
        match validate_resume_session(&home, resume) {
            Ok(validated) if external => envs.push(("HERMES_TUI_RESUME".to_owned(), validated)),
            Ok(validated) => args.extend(["--resume".to_owned(), validated]),
            Err(detail) => return PtyPlan::Fail(detail),
        }
    }
    if let Some(_profile) = profile_name {
        envs.push(("HERMES_HOME".to_string(), home.display().to_string()));
    }
    let mut cwd: Option<PathBuf> = None;
    if let Some(raw) = query.get("cwd").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(raw);
        if !path.is_absolute() || !path.is_dir() {
            return PtyPlan::Fail(format!("workspace `{raw}` is not an existing directory"));
        }
        if external {
            envs.push(("HERMES_TUI_CWD".to_owned(), raw.clone()));
            envs.push(("HERMES_CWD".to_owned(), raw.clone()));
        } else {
            // The process directory alone reads as an incidental launch folder;
            // `--in` tells the chat that the user chose this workspace.
            args.extend(["--in".to_owned(), raw.clone()]);
        }
        cwd = Some(path);
    }
    if external && let Some(url) = upstream_url() {
        envs.push(("HERMES_TUI_GATEWAY_URL".to_owned(), url));
    }
    PtyPlan::Spawn {
        program,
        args,
        cwd,
        envs,
    }
}

async fn get_pty_with_program(
    state: DashboardState,
    headers: &HeaderMap,
    uri: Uri,
    ws: WebSocketUpgrade,
    command: PtyCommand,
) -> Response {
    if let Some(refusal) = ws_browser_refusal(headers) {
        return refusal;
    }
    let query = parse_query_map(uri.query().unwrap_or(""));
    // One redemption: the verdict-only classifier would consume
    // the single-use ticket and discard the grant the lease
    // needs, so authenticate once and keep the grant.
    let Some(grant) = authenticate_subject(&state, &query) else {
        return err_response(
            StatusCode::UNAUTHORIZED,
            "invalid or missing websocket ticket",
        );
    };
    let lease = lease_for(&state, &grant);
    if !lease.is_live() {
        return err_response(
            StatusCode::UNAUTHORIZED,
            "dashboard session ended; sign in again",
        );
    }
    let plan = pty_plan(&state, &query, command);
    ws.on_upgrade(move |socket| handle_pty_socket(socket, plan, lease))
        .into_response()
}

/// `GET /api/pty` — terminal websocket over the configured TUI command.
pub async fn get_pty(
    State(state): State<DashboardState>,
    headers: HeaderMap,
    uri: Uri,
    ws: WebSocketUpgrade,
) -> Response {
    get_pty_with_program(state, &headers, uri, ws, resolve_tui_command()).await
}

// ---- /api/pub + /api/events ------------------------------------------------

/// Resolve `(grant, channel)` for a pub/events request, or the
/// pre-upgrade error response (401 bad credential, 400 bad channel).
/// The full grant travels on: subscribers key the bus by its
/// subject and bind their revocation lease to its family.
fn pub_events_key(
    state: &DashboardState,
    query: &HashMap<String, String>,
) -> Result<(SocketGrant, String), Response> {
    let Some(grant) = authenticate_subject(state, query) else {
        return Err(err_response(
            StatusCode::UNAUTHORIZED,
            "invalid or missing websocket ticket",
        ));
    };
    let channel = query.get("channel").map(String::as_str).unwrap_or("");
    if !valid_channel(channel) {
        return Err(err_response(StatusCode::BAD_REQUEST, "invalid channel"));
    }
    Ok((grant, channel.to_owned()))
}

/// `POST /api/pub?channel=<id>` — publish one raw-text event into the
/// `(subject, channel)` bus. Returns `202 {id, channel}`.
///
/// Gated mode publishes as the verified extension the guard
/// inserted: sessions publish under `{user_id}:{family}` —
/// identical to the D9a socket-ticket derivation, so publisher
/// and subscriber key the same bus entry — and provisioned
/// bearers under the process-scoped provisioned subject. There
/// is no profile scoping on this path: subject plus channel is
/// the whole bus key. Off mode keeps the query-credential path
/// below byte-for-byte.
pub async fn post_pub(State(state): State<DashboardState>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    if let Some(refusal) = ws_browser_refusal(&parts.headers) {
        return refusal;
    }
    let query = parse_query_map(parts.uri.query().unwrap_or(""));
    let (subject, channel) = if state.dashboard_auth().required() {
        let Some(verified) = parts
            .extensions
            .get::<crate::dashboard_auth_routes::VerifiedDashboard>()
        else {
            return err_response(StatusCode::UNAUTHORIZED, "authentication required");
        };
        let subject = match &verified.family {
            Some(family) => {
                if !state.dashboard_auth().family_active(family) {
                    return err_response(
                        StatusCode::UNAUTHORIZED,
                        "dashboard session ended; sign in again",
                    );
                }
                format!("{}:{}", verified.identity.user_id, family)
            }
            None => SOCKET_PROVISIONED_SUBJECT.to_owned(),
        };
        let channel = query.get("channel").map(String::as_str).unwrap_or("");
        if !valid_channel(channel) {
            return err_response(StatusCode::BAD_REQUEST, "invalid channel");
        }
        (subject, channel.to_owned())
    } else {
        match pub_events_key(&state, &query) {
            Ok((grant, channel)) => (grant.subject, channel),
            Err(resp) => return resp,
        }
    };
    let body = match axum::body::to_bytes(body, MAX_EVENT_PAYLOAD_BYTES).await {
        Ok(body) => body,
        Err(_) => {
            return err_response(StatusCode::PAYLOAD_TOO_LARGE, "event payload too large");
        }
    };
    let body = match String::from_utf8(body.to_vec()) {
        Ok(body) => body,
        Err(_) => return err_response(StatusCode::BAD_REQUEST, "invalid event payload"),
    };
    if body.is_empty() {
        return err_response(StatusCode::BAD_REQUEST, "empty event payload");
    }
    let id = bus_publish(&subject, &channel, body);
    (
        StatusCode::ACCEPTED,
        Json(json!({ "id": id, "channel": channel })),
    )
        .into_response()
}

/// `GET /api/pub?channel=<id>` (websocket) — the PTY-side publisher:
/// every text frame is fanned out verbatim to `(subject, channel)`
/// subscribers, mirroring Python `pub_ws`.
pub async fn get_pub_ws(
    State(state): State<DashboardState>,
    headers: HeaderMap,
    uri: Uri,
    ws: WebSocketUpgrade,
) -> Response {
    if let Some(refusal) = ws_browser_refusal(&headers) {
        return refusal;
    }
    let query = parse_query_map(uri.query().unwrap_or(""));
    let (grant, channel) = match pub_events_key(&state, &query) {
        Ok(key) => key,
        Err(resp) => return resp,
    };
    let lease = lease_for(&state, &grant);
    if !lease.is_live() {
        return err_response(
            StatusCode::UNAUTHORIZED,
            "dashboard session ended; sign in again",
        );
    }
    let subject = grant.subject;
    ws.on_upgrade(move |mut socket| async move {
        let mut lease = lease;
        loop {
            tokio::select! {
                msg = socket.next() => {
                    match msg {
                        Some(Ok(AxMessage::Text(text))) => {
                            let payload = text.to_string();
                            if payload.len() <= MAX_EVENT_PAYLOAD_BYTES {
                                bus_publish(&subject, &channel, payload);
                            }
                        }
                        Some(Ok(AxMessage::Binary(bytes))) => {
                            bus_publish(
                                &subject,
                                &channel,
                                String::from_utf8_lossy(&bytes).into_owned(),
                            );
                        }
                        Some(Ok(AxMessage::Close(_))) | None | Some(Err(_)) => break,
                        Some(Ok(_)) => {}
                    }
                }
                _ = lease.wait() => {
                    let _ = socket
                        .send(AxMessage::Close(Some(revoked_close())))
                        .await;
                    break;
                }
            }
        }
    })
    .into_response()
}

/// SSE stream state: replay backlog first, then live events, with a
/// heartbeat comment whenever the bus is idle. Owns the subscriber
/// registration; dropping the stream unsubscribes. The lease ends
/// the stream when the session family dies.
struct EventsStreamState {
    subject: String,
    channel: String,
    token: u64,
    rx: mpsc::Receiver<BusEvent>,
    replay: VecDeque<BusEvent>,
    lease: SocketLease,
}

impl Drop for EventsStreamState {
    fn drop(&mut self) {
        bus_unsubscribe(&self.subject, &self.channel, self.token);
    }
}

fn bus_event_to_sse(event: &BusEvent) -> Result<SseEvent, std::convert::Infallible> {
    Ok(SseEvent::default()
        .id(event.id.to_string())
        .event("message")
        .data(event.payload.clone()))
}

/// `GET /api/events?channel=<id>` — websocket subscribers (Python /
/// SPA shape) when the request is a WS upgrade, otherwise an SSE
/// stream: `id:`/`data:` per published event, `: heartbeat` comments
/// while idle, and `Last-Event-ID` (header or `?last_event_id=`)
/// resume replay from the bounded per-channel history.
pub async fn get_events(
    State(state): State<DashboardState>,
    req: axum::extract::Request,
) -> Response {
    let headers = req.headers().clone();
    if let Some(refusal) = ws_browser_refusal(&headers) {
        return refusal;
    }
    let query = parse_query_map(req.uri().query().unwrap_or(""));
    let (grant, channel) = match pub_events_key(&state, &query) {
        Ok(key) => key,
        Err(resp) => return resp,
    };
    let lease = lease_for(&state, &grant);
    if !lease.is_live() {
        return err_response(
            StatusCode::UNAUTHORIZED,
            "dashboard session ended; sign in again",
        );
    }
    let subject = grant.subject;
    let is_ws_upgrade = headers
        .get("upgrade")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("websocket"));
    if is_ws_upgrade {
        use axum::extract::FromRequestParts;
        let (mut parts, _body) = req.into_parts();
        let ws = match WebSocketUpgrade::from_request_parts(&mut parts, &state).await {
            Ok(ws) => ws,
            Err(rejection) => return rejection.into_response(),
        };
        return ws
            .on_upgrade(move |mut socket| async move {
                let mut lease = lease;
                if !lease.is_live() {
                    let _ = socket
                        .send(AxMessage::Close(Some(revoked_close())))
                        .await;
                    return;
                }
                let (token, mut rx, _history) = bus_subscribe(&subject, &channel);
                let mut revoked = false;
                loop {
                    tokio::select! {
                        event = rx.recv() => {
                            match event {
                                Some(event) => {
                                    if socket.send(AxMessage::Text(event.payload.into())).await.is_err() {
                                        break;
                                    }
                                }
                                None => break,
                            }
                        }
                        msg = socket.next() => {
                            match msg {
                                // Subscribers don't speak; drain until disconnect.
                                Some(Ok(AxMessage::Close(_))) | None | Some(Err(_)) => break,
                                Some(Ok(_)) => {}
                            }
                        }
                        _ = lease.wait() => {
                            revoked = true;
                            break;
                        }
                    }
                }
                if revoked {
                    let _ = socket
                        .send(AxMessage::Close(Some(revoked_close())))
                        .await;
                }
                bus_unsubscribe(&subject, &channel, token);
            })
            .into_response();
    }
    let last_seen_id: u64 = headers
        .get("Last-Event-ID")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse().ok())
        .or_else(|| {
            query
                .get("last_event_id")
                .and_then(|v| v.trim().parse().ok())
        })
        .unwrap_or(0);
    let (token, rx, history) = bus_subscribe(&subject, &channel);
    let replay: VecDeque<BusEvent> = history
        .into_iter()
        .filter(|event| event.id > last_seen_id)
        .collect();
    let state = EventsStreamState {
        subject,
        channel,
        token,
        rx,
        replay,
        lease,
    };
    let stream = futures::stream::unfold(state, |mut st| async move {
        // A revocation between subscribe and this poll ends the
        // stream before the first replayed event; dropping the
        // state unsubscribes.
        if !st.lease.is_live() {
            return None;
        }
        if let Some(event) = st.replay.pop_front() {
            return Some((bus_event_to_sse(&event), st));
        }
        enum Next {
            Event(BusEvent),
            Heartbeat,
            End,
        }
        let next = tokio::select! {
            event = st.rx.recv() => event.map(Next::Event).unwrap_or(Next::End),
            _ = tokio::time::sleep(SSE_HEARTBEAT_INTERVAL) => Next::Heartbeat,
            _ = st.lease.wait() => Next::End,
        };
        match next {
            Next::Event(event) => Some((bus_event_to_sse(&event), st)),
            Next::Heartbeat => Some((Ok(SseEvent::default().comment("heartbeat")), st)),
            // Revocation (or a dropped bus) ends the stream: no
            // error page, and the state drop unsubscribes.
            Next::End => None,
        }
    });
    Sse::new(stream)
        .keep_alive(
            axum::response::sse::KeepAlive::new()
                .interval(SSE_HEARTBEAT_INTERVAL)
                .text("heartbeat"),
        )
        .into_response()
}

/// Account (OS user) home directory, mirroring Python `Path.home()`
/// in `chat_workspaces.py:73` — NOT the hermes profile home. Via
/// `hermes-home`'s process env source (the `dirs` lookup), so this
/// crate needs no extra home-dir dependency.
fn account_home() -> Option<PathBuf> {
    hermes_home::EnvSource::home_dir(&hermes_home::ProcessEnv)
}

/// `GET /api/chat/workspaces` — SPA shape `ChatWorkspacesResponse`
/// (`web/src/lib/api.ts:1865`): `{projects, repos, default_cwd, home,
/// scan_enabled}`, mirroring Python `chat_workspaces.py:76`. This port
/// has no projects DB or repo discovery yet, so this returns the
/// honest empty state: no projects/repos, `scan_enabled: false` (a
/// `?scan=1` request is accepted and ignored — there is nothing to
/// rescan), `default_cwd` = the daemon's current working directory,
/// and `home` = the account home. The `?profile=` parameter is parsed
/// and validated exactly like the `dashboard_api.rs` siblings (an
/// invalid name is a 400); it does not change the empty payload yet.
pub async fn get_chat_workspaces(State(state): State<DashboardState>, uri: Uri) -> Response {
    let query = crate::dashboard_api::parse_query(uri.query().unwrap_or(""));
    if let Err(err) = crate::dashboard_api::profile_home(&state, query.profile.as_deref()) {
        return err;
    }
    let default_cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    let home = account_home()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| state.home().display().to_string());
    Json(json!({
        "projects": [],
        "repos": [],
        "default_cwd": default_cwd,
        "home": home,
        "scan_enabled": false,
    }))
    .into_response()
}

/// Chat transport routes (`/api/auth/ws-ticket`, `/api/ws`, `/api/pty`,
/// `/api/pub`, `/api/events`, `/api/chat/workspaces`).
pub fn routes() -> Router<DashboardState> {
    Router::new()
        .route("/api/auth/ws-ticket", post(post_ws_ticket))
        .route("/api/chat/workspaces", get(get_chat_workspaces))
        .route("/api/ws", get(get_ws))
        .route("/api/pty", get(get_pty))
        .route("/api/pub", get(get_pub_ws).post(post_pub))
        .route("/api/events", get(get_events))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dashboard_auth::{Channel, DashboardAuth, Identity, OAuthSettings, SessionGrant};
    use crate::dashboard_auth_routes::VerifiedDashboard;
    use hermes_desktop_bridge::FakeClock;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::state::RuntimeState;

    fn test_state(home: &Path) -> DashboardState {
        Arc::new(RuntimeState::new(4242, home.to_path_buf()))
    }

    /// Serialize the gated socket-ticket tests: the store is a
    /// process singleton with a test-swapped clock. Async-aware:
    /// the guard spans awaits across the whole test body.
    static SOCKET_TICKETS_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    /// Gated ledger on a fake clock. `for_tests` alone leaves
    /// `required()` false, so the fixture pins a (never
    /// contacted) OAuth provider to flip the gate.
    fn gated_test_auth(now: &Arc<AtomicU64>) -> DashboardAuth {
        DashboardAuth::for_tests(now.clone(), 3600, 3600).with_oauth_for_tests(
            OAuthSettings::Nous {
                client_id: "agent:d9a-test".to_owned(),
                portal_url: "https://portal.example.invalid/"
                    .parse()
                    .expect("portal url"),
            },
        )
    }

    fn gated_test_state(home: &Path, now: &Arc<AtomicU64>) -> DashboardState {
        let auth = gated_test_auth(now);
        assert!(auth.required(), "gated fixture must require auth");
        Arc::new(RuntimeState::new(4242, home.to_path_buf()).with_dashboard_auth(auth))
    }

    fn socket_test_clock(now: &Arc<AtomicU64>) -> SocketClock {
        let now = now.clone();
        Arc::new(move || now.load(Ordering::SeqCst))
    }

    fn socket_test_identity() -> Identity {
        Identity {
            user_id: "d9a-op".to_owned(),
            email: "d9a-op@example.com".to_owned(),
            display_name: "D9a Op".to_owned(),
            org_id: String::new(),
            provider: "basic".to_owned(),
        }
    }

    fn ws_ticket_request(verified: Option<VerifiedDashboard>) -> Request {
        let mut request = Request::builder()
            .method("POST")
            .uri("/api/auth/ws-ticket")
            .body(axum::body::Body::empty())
            .expect("ticket request");
        if let Some(verified) = verified {
            request.extensions_mut().insert(verified);
        }
        request
    }

    fn session_verified(grant: &SessionGrant) -> VerifiedDashboard {
        VerifiedDashboard {
            identity: grant.identity.clone(),
            expires_at: grant.expires_at,
            family: Some(grant.family.clone()),
            channel: Some(Channel::Browser),
        }
    }

    #[test]
    fn fence_registration_tracks_observed_session_and_unregisters_on_drop() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("profiles").join("default");
        std::fs::create_dir_all(&home).expect("home");
        let state = test_state(&home);
        let mut fence = FenceRegistration::new(Some((state.clone(), home.clone())));
        // Non-session frames register nothing.
        fence.observe(r#"{"method":"session/update","params":{}}"#);
        assert!(!state.has_inflight_session(&home, "sess-a"));
        // First result.session_id observation registers.
        fence.observe(r#"{"result":{"session_id":"sess-a"}}"#);
        assert!(state.has_inflight_session(&home, "sess-a"));
        // Repeat observation is a no-op (still one registration).
        fence.observe(r#"{"result":{"session_id":"sess-a"}}"#);
        assert!(state.has_inflight_session(&home, "sess-a"));
        // Session change moves the registration.
        fence.observe(r#"{"result":{"session_id":"sess-b"}}"#);
        assert!(!state.has_inflight_session(&home, "sess-a"));
        assert!(state.has_inflight_session(&home, "sess-b"));
        // Drop (pump end / cancellation) unregisters.
        drop(fence);
        assert!(!state.has_inflight_session(&home, "sess-b"));
        assert_eq!(frame_session_id("not json"), None);
        assert_eq!(frame_session_id("{}"), None);
    }

    /// Attach-time fence (X11): a resumed entry that already
    /// knows its gateway session registers at `attach_resolve`
    /// — before any pump frame — and the seeded pump fence owns
    /// exactly that one registration (drop unregisters it, a
    /// repeat observation of the same session does not
    /// double-register).
    #[test]
    fn attach_resolve_returns_the_guard_for_its_registration() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("profiles").join("default");
        std::fs::create_dir_all(&home).expect("home");
        let state = test_state(&home);
        let subject = "subject-attach-fence";
        let upstream = "ws://127.0.0.1:9/ws";
        let t0 = Instant::now();
        let (attach_id, _replay, _fence) =
            attach_resolve(subject, upstream, Some("fence-attach-1"), t0, None);
        attach_observe_outbound(
            subject,
            upstream,
            &attach_id,
            r#"{"result":{"session_id":"sess-known"}}"#,
        );
        // Observation alone records the mapping; it does not fence.
        assert!(!state.has_inflight_session(&home, "sess-known"));
        let (_again, _replay2, mut seeded) = attach_resolve(
            subject,
            upstream,
            Some("fence-attach-1"),
            t0 + Duration::from_secs(1),
            Some((state.clone(), home.clone())),
        );
        assert!(
            state.has_inflight_session(&home, "sess-known"),
            "known session registers at attach_resolve time"
        );
        // The seeded pump fence owns the one registration: a
        // repeat frame observation is a no-op, and a single drop
        // fully unregisters (proving there was no double count).
        seeded.observe(r#"{"result":{"session_id":"sess-known"}}"#);
        assert!(state.has_inflight_session(&home, "sess-known"));
        drop(seeded);
        assert!(
            !state.has_inflight_session(&home, "sess-known"),
            "seeded fence drop unregisters the attach-time registration"
        );
    }

    async fn body_json(resp: Response) -> Value {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body bytes");
        serde_json::from_slice(&bytes).expect("json body")
    }

    fn local_issuer_verifier(
        clock: FakeClock,
    ) -> (TicketIssuer<FakeClock>, TicketVerifier<FakeClock>) {
        let key = b"test-signing-key-0123456789".to_vec();
        (
            TicketIssuer::new(key.clone(), FakeClock::new(clock.now_unix_secs())).expect("issuer"),
            TicketVerifier::new(key, FakeClock::new(clock.now_unix_secs())).expect("verifier"),
        )
    }

    #[test]
    fn ticket_issue_verify_roundtrip() {
        let clock = FakeClock::new(1_700_000_000);
        let (issuer, verifier) = local_issuer_verifier(clock);
        let token = issue_ticket_with(&issuer, "jti-1").expect("issue");
        let claims = verify_ticket_with(&verifier, &token).expect("verify");
        assert_eq!(claims.subject, "loopback");
        assert!(claims.has_scope("chat-ws"));
        assert!(claims.has_scope("pty"));
        assert_eq!(claims.expires_at - claims.issued_at, TICKET_TTL_SECONDS);
    }

    #[test]
    fn ticket_tamper_rejected() {
        let clock = FakeClock::new(1_700_000_000);
        let (issuer, verifier) = local_issuer_verifier(clock);
        let token = issue_ticket_with(&issuer, "jti-2").expect("issue");
        let mut tampered = token.clone();
        let last = tampered.pop().expect("last char");
        tampered.push(if last == 'A' { 'B' } else { 'A' });
        assert!(verify_ticket_with(&verifier, &tampered).is_err());
        // Garbage inputs must error, never panic.
        for garbage in ["", ".", "a.b.c", "not-a-ticket", ".."] {
            assert!(verify_ticket_with(&verifier, garbage).is_err(), "{garbage}");
        }
    }

    #[test]
    fn ticket_expiry_and_replay_rejected() {
        let clock = FakeClock::new(1_700_000_000);
        let key = b"test-signing-key-0123456789".to_vec();
        let issuer = TicketIssuer::new(key.clone(), FakeClock::new(1_700_000_000)).expect("issuer");
        let verifier = TicketVerifier::new(key, FakeClock::new(1_700_000_000)).expect("verifier");
        let token = issue_ticket_with(&issuer, "jti-3").expect("issue");
        // Single-use: second presentation is a replay.
        assert!(verifier.verify_with_replay(&token).is_ok());
        assert!(verifier.verify_with_replay(&token).is_err());
        // Expired: a verifier whose clock passed the TTL rejects.
        let late = TicketVerifier::new(
            b"test-signing-key-0123456789".to_vec(),
            FakeClock::new(1_700_000_000 + TICKET_TTL_SECONDS),
        )
        .expect("late verifier");
        assert!(matches!(
            verify_ticket_with(&late, &token),
            Err(TicketError::Expired { .. })
        ));
        let _ = clock;
    }

    #[tokio::test]
    async fn ws_ticket_handler_shape_and_production_verify() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let body =
            body_json(post_ws_ticket(State(state.clone()), ws_ticket_request(None)).await).await;
        assert_eq!(body["ttl_seconds"], TICKET_TTL_SECONDS);
        let ticket = body["ticket"].as_str().expect("ticket string").to_string();
        assert!(!ticket.is_empty());
        // Production verifier accepts once, then replay-rejects.
        let mut q = HashMap::new();
        q.insert("ticket".to_string(), ticket.clone());
        assert_eq!(ws_credential(&state, &q), Credential::Ticket);
        let mut q2 = HashMap::new();
        q2.insert("ticket".to_string(), ticket);
        assert_eq!(ws_credential(&state, &q2), Credential::Rejected);
    }

    #[test]
    fn credential_rules_never_panic() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let mut q: HashMap<String, String> = HashMap::new();
        assert_eq!(ws_credential(&state, &q), Credential::Rejected);
        // Empty and wrong token values authenticate nothing; only
        // the actual dashboard token value does.
        q.insert("token".to_string(), String::new());
        assert_eq!(ws_credential(&state, &q), Credential::Rejected);
        q.insert("token".to_string(), "not-the-dashboard-token".to_string());
        assert_eq!(ws_credential(&state, &q), Credential::Rejected);
        q.insert(
            "token".to_string(),
            state.dashboard_session_token().to_owned(),
        );
        assert_eq!(ws_credential(&state, &q), Credential::LoopbackToken);
        q.clear();
        q.insert("ticket".to_string(), "garbage.ticket".to_string());
        assert_eq!(ws_credential(&state, &q), Credential::Rejected);
        q.clear();
        q.insert("internal".to_string(), "whatever".to_string());
        assert_eq!(ws_credential(&state, &q), Credential::Rejected);
    }

    #[tokio::test]
    async fn gated_ws_ticket_one_use_expiry_and_logout() {
        let _lock = SOCKET_TICKETS_TEST_LOCK.lock().await;
        let now = Arc::new(AtomicU64::new(1_700_000_000));
        socket_tickets().test_reset(socket_test_clock(&now));
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("profiles").join("default");
        std::fs::create_dir_all(&home).expect("home");
        let state = gated_test_state(&home, &now);
        let grant = state
            .dashboard_auth()
            .mint(socket_test_identity(), Channel::Browser, None)
            .expect("mint");
        let family = grant.family.clone();

        // Mint behind the verified session family.
        let resp = post_ws_ticket(
            State(state.clone()),
            ws_ticket_request(Some(session_verified(&grant))),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get(axum::http::header::CACHE_CONTROL)
                .and_then(|v| v.to_str().ok()),
            Some("no-store"),
        );
        let body = body_json(resp).await;
        assert_eq!(body["ttl_seconds"], SOCKET_TICKET_TTL_SECONDS);
        let ticket = body["ticket"].as_str().expect("ticket string").to_owned();

        // Single-use: first redeem resolves the identity+family
        // subject, replay fails.
        let mut q = HashMap::new();
        q.insert("ticket".to_string(), ticket.clone());
        let redeemed = authenticate_subject(&state, &q).expect("first redeem");
        assert_eq!(redeemed.subject, format!("d9a-op:{family}"));
        assert_eq!(redeemed.family, Some(family.clone()));
        assert!(
            authenticate_subject(&state, &q).is_none(),
            "replay rejected"
        );

        // Expiry: a fresh ticket past its TTL is rejected.
        let resp = post_ws_ticket(
            State(state.clone()),
            ws_ticket_request(Some(session_verified(&grant))),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp).await;
        let ticket = body["ticket"].as_str().expect("ticket string").to_owned();
        now.fetch_add(SOCKET_TICKET_TTL_SECONDS + 1, Ordering::SeqCst);
        let mut q = HashMap::new();
        q.insert("ticket".to_string(), ticket);
        assert!(
            authenticate_subject(&state, &q).is_none(),
            "expired ticket rejected"
        );

        // Logout kills outstanding tickets and blocks new mints.
        let resp = post_ws_ticket(
            State(state.clone()),
            ws_ticket_request(Some(session_verified(&grant))),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp).await;
        let ticket = body["ticket"].as_str().expect("ticket string").to_owned();
        state.dashboard_auth().revoke_family(&family);
        let mut q = HashMap::new();
        q.insert("ticket".to_string(), ticket);
        assert!(
            authenticate_subject(&state, &q).is_none(),
            "logout kills tickets"
        );
        let resp = post_ws_ticket(
            State(state.clone()),
            ws_ticket_request(Some(session_verified(&grant))),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // Provisioned bearer (family None, expires_at 0 = never
        // expiring): mints a ticket that redeems fine — the zero
        // expiry must not zero the ticket TTL.
        let provisioned = VerifiedDashboard {
            identity: socket_test_identity(),
            expires_at: 0,
            family: None,
            channel: None,
        };
        let resp = post_ws_ticket(State(state.clone()), ws_ticket_request(Some(provisioned))).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp).await;
        assert_eq!(body["ttl_seconds"], SOCKET_TICKET_TTL_SECONDS);
        let ticket = body["ticket"].as_str().expect("ticket string").to_owned();
        let mut q = HashMap::new();
        q.insert("ticket".to_string(), ticket);
        let redeemed = authenticate_subject(&state, &q).expect("provisioned redeems");
        assert_eq!(redeemed.subject, "provisioned");
        assert_eq!(redeemed.family, None);
        assert_eq!(
            redeemed.expires_at,
            now.load(Ordering::SeqCst) + SOCKET_PROVISIONED_CAP_SECONDS,
        );
    }

    #[tokio::test]
    async fn gated_ws_rejects_legacy() {
        let _lock = SOCKET_TICKETS_TEST_LOCK.lock().await;
        let now = Arc::new(AtomicU64::new(1_700_000_000));
        socket_tickets().test_reset(socket_test_clock(&now));
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("profiles").join("default");
        std::fs::create_dir_all(&home).expect("home");
        let state = gated_test_state(&home, &now);
        let grant = state
            .dashboard_auth()
            .mint(socket_test_identity(), Channel::Browser, None)
            .expect("mint");

        // A guard bypass must not mint: no extension in gated
        // mode is 401.
        let resp = post_ws_ticket(State(state.clone()), ws_ticket_request(None)).await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // Correct dashboard token alone: rejected in gated mode.
        let mut q = HashMap::new();
        q.insert(
            "token".to_string(),
            state.dashboard_session_token().to_owned(),
        );
        assert!(authenticate_subject(&state, &q).is_none());
        assert_eq!(ws_credential(&state, &q), Credential::Rejected);

        // Signed legacy ticket from the old issuer path: rejected
        // in gated mode.
        let legacy = issue_ticket_with(ticket_issuer(), &random_jti()).expect("legacy ticket");
        let mut q = HashMap::new();
        q.insert("ticket".to_string(), legacy);
        assert!(authenticate_subject(&state, &q).is_none());
        assert_eq!(ws_credential(&state, &q), Credential::Rejected);

        // A present `ticket` key never falls back: a consumed
        // ticket plus the correct token still rejects.
        let resp = post_ws_ticket(
            State(state.clone()),
            ws_ticket_request(Some(session_verified(&grant))),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp).await;
        let ticket = body["ticket"].as_str().expect("ticket string").to_owned();
        let mut q = HashMap::new();
        q.insert("ticket".to_string(), ticket);
        assert!(
            authenticate_subject(&state, &q).is_some(),
            "fresh socket ticket redeems"
        );
        q.insert(
            "token".to_string(),
            state.dashboard_session_token().to_owned(),
        );
        assert!(
            authenticate_subject(&state, &q).is_none(),
            "consumed ticket never falls back to token"
        );
        assert_eq!(ws_credential(&state, &q), Credential::Rejected);

        // Garbage ticket plus the correct token: same, no fallback.
        let mut q = HashMap::new();
        q.insert("ticket".to_string(), "not-a-socket-ticket".to_string());
        q.insert(
            "token".to_string(),
            state.dashboard_session_token().to_owned(),
        );
        assert!(authenticate_subject(&state, &q).is_none());
        assert_eq!(ws_credential(&state, &q), Credential::Rejected);
    }

    #[test]
    fn upstream_url_from_value_parses_env_shapes() {
        assert_eq!(upstream_url_from_value(None), None);
        assert_eq!(upstream_url_from_value(Some("")), None);
        assert_eq!(upstream_url_from_value(Some("  ")), None);
        assert_eq!(upstream_url_from_value(Some("not a port")), None);
        assert_eq!(
            upstream_url_from_value(Some("0")),
            Some("ws://127.0.0.1:0/ws".to_string())
        );
        assert_eq!(
            upstream_url_from_value(Some("127.0.0.1:0")),
            Some("ws://127.0.0.1:0/ws".to_string())
        );
        assert_eq!(
            upstream_url_from_value(Some("[::1]:0")),
            Some("ws://[::1]:0/ws".to_string())
        );
    }

    #[tokio::test]
    async fn chat_workspaces_handler_shape_is_honest_empty_state() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        // SPA call shape: ?profile= + ?scan=1 (web/src/lib/api.ts
        // getChatWorkspaces). scan is accepted, nothing to rescan.
        let uri: Uri = "/api/chat/workspaces?profile=default&scan=1"
            .parse()
            .expect("uri");
        let resp = get_chat_workspaces(State(state.clone()), uri).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp).await;
        assert_eq!(body["projects"], json!([]));
        assert_eq!(body["repos"], json!([]));
        assert_eq!(body["scan_enabled"], json!(false));
        let expected_cwd = std::env::current_dir().expect("cwd").display().to_string();
        assert_eq!(body["default_cwd"], json!(expected_cwd));
        // home is the ACCOUNT home (Python Path.home()), never the
        // temp hermes profile home backing this test state.
        #[cfg(unix)]
        {
            if let Some(home_env) = std::env::var("HOME").ok().filter(|v| !v.is_empty()) {
                let home = body["home"].as_str().expect("home string");
                assert_eq!(home, home_env);
                assert_ne!(home, dir.path().display().to_string());
            }
        }
        // No query at all takes the same honest empty state.
        let uri: Uri = "/api/chat/workspaces".parse().expect("uri");
        let resp = get_chat_workspaces(State(state.clone()), uri).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(body_json(resp).await["scan_enabled"], json!(false));
        // Profile parsing mirrors dashboard_api.rs siblings: an
        // invalid profile name is a 400, never a silent default.
        let uri: Uri = "/api/chat/workspaces?profile=NOPE".parse().expect("uri");
        let resp = get_chat_workspaces(State(state), uri).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn resize_escape_and_json_classify() {
        assert_eq!(parse_resize_escape(b"\x1b[RESIZE:132;43]"), Some((132, 43)));
        assert_eq!(parse_resize_escape(b"\x1b[RESIZE:0;43]"), None);
        assert_eq!(parse_resize_escape(b"hello"), None);
        assert_eq!(parse_resize_escape(b"\x1b[RESIZE:1;2]extra"), None);
        assert_eq!(parse_resize_escape(&[0xff, 0xfe]), None);
        assert_eq!(
            parse_json_resize("{\"type\":\"resize\",\"cols\":100,\"rows\":30}"),
            Some((100, 30))
        );
        assert_eq!(parse_json_resize("{\"type\":\"input\"}"), None);
        assert_eq!(parse_json_resize("not json"), None);
        // Escape frames are resize, never terminal bytes.
        assert!(matches!(
            classify_client_frame(Some("\x1b[RESIZE:80;24]"), None),
            Some(PtyInput::Resize(80, 24))
        ));
        assert!(matches!(
            classify_client_frame(None, Some(b"ls -la\r")),
            Some(PtyInput::Bytes(_))
        ));
        assert!(classify_client_frame(Some(""), None).is_none());
        assert!(classify_client_frame(None, Some(&[])).is_none());
    }

    #[test]
    fn pty_spawn_helper_runs_shell_echo() {
        let args = vec!["-c".to_string(), "echo pty-marker-42".to_string()];
        let mut spawned = spawn_pty_command(
            "/bin/sh",
            &args,
            None,
            &[],
            portable_pty::PtySize::default(),
        )
        .expect("spawn sh");
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let mut chunk = [0u8; 1024];
            loop {
                match spawned.reader.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                    Err(_) => break,
                }
            }
            let _ = tx.send(String::from_utf8_lossy(&buf).into_owned());
        });
        let out = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("pty output within timeout");
        assert!(out.contains("pty-marker-42"), "pty output: {out:?}");
    }

    #[test]
    fn pty_spawn_missing_program_errors_not_panics() {
        let err = spawn_pty_command(
            "/nonexistent/hermes-no-such-bin-xyz",
            &["chat".to_string()],
            None,
            &[],
            portable_pty::PtySize::default(),
        );
        assert!(err.is_err());
    }

    async fn serve_on_ephemeral(router: Router) -> SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral");
        let addr = listener.local_addr().expect("local addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        addr
    }

    async fn echo_ws_handler(ws: WebSocketUpgrade) -> Response {
        ws.on_upgrade(|mut socket| async move {
            while let Some(Ok(msg)) = socket.next().await {
                match msg {
                    AxMessage::Text(_) | AxMessage::Binary(_) => {
                        if socket.send(msg).await.is_err() {
                            break;
                        }
                    }
                    AxMessage::Close(_) => break,
                    _ => {}
                }
            }
        })
        .into_response()
    }

    async fn proxy_test_handler(
        State(state): State<DashboardState>,
        headers: HeaderMap,
        axum::extract::Extension(upstream): axum::extract::Extension<String>,
        uri: Uri,
        ws: WebSocketUpgrade,
    ) -> Response {
        ws_with_upstream(&state, &headers, uri, ws, Some(upstream)).await
    }

    #[tokio::test]
    async fn ws_proxy_echoes_text_and_binary_and_rejects_bad_ticket() {
        let upstream_addr =
            serve_on_ephemeral(Router::new().route("/ws", get(echo_ws_handler))).await;
        let upstream_url = format!("ws://{upstream_addr}/ws");
        let dir = tempfile::tempdir().expect("tempdir");
        let proxy_addr = serve_on_ephemeral(
            Router::new()
                .route("/api/ws", get(proxy_test_handler))
                .layer(axum::extract::Extension(upstream_url))
                .with_state(test_state(dir.path())),
        )
        .await;

        // A fresh production ticket passes the gate end to end.
        let ticket = issue_ticket_with(ticket_issuer(), &random_jti()).expect("mint");
        let url = format!("ws://{proxy_addr}/api/ws?ticket={ticket}");
        let (mut client, _resp) = tokio_tungstenite::connect_async(&url)
            .await
            .expect("connect proxied ws");
        client
            .send(tungstenite::Message::Text("hello-proxy".into()))
            .await
            .expect("send text");
        client
            .send(tungstenite::Message::Binary(vec![1, 2, 3].into()))
            .await
            .expect("send binary");
        let first = tokio::time::timeout(std::time::Duration::from_secs(10), client.next())
            .await
            .expect("text echo in time")
            .expect("text echo frame")
            .expect("text echo ok");
        assert_eq!(first, tungstenite::Message::Text("hello-proxy".into()));
        let second = tokio::time::timeout(std::time::Duration::from_secs(10), client.next())
            .await
            .expect("binary echo in time")
            .expect("binary echo frame")
            .expect("binary echo ok");
        assert_eq!(second, tungstenite::Message::Binary(vec![1, 2, 3].into()));
        let _ = client.send(tungstenite::Message::Close(None)).await;

        // Bad ticket / wrong token value / no credential: handshake
        // refused before upgrade.
        for bad_url in [
            format!("ws://{proxy_addr}/api/ws?ticket=bogus.ticket"),
            format!("ws://{proxy_addr}/api/ws?token=wrong-token-value"),
            format!("ws://{proxy_addr}/api/ws?token="),
            format!("ws://{proxy_addr}/api/ws"),
        ] {
            assert!(
                tokio_tungstenite::connect_async(&bad_url).await.is_err(),
                "must reject: {bad_url}"
            );
        }
    }

    async fn pty_test_handler(
        State(state): State<DashboardState>,
        headers: HeaderMap,
        axum::extract::Extension(program): axum::extract::Extension<(String, Vec<String>)>,
        uri: Uri,
        ws: WebSocketUpgrade,
    ) -> Response {
        let (program, args) = program;
        get_pty_with_program(
            state,
            &headers,
            uri,
            ws,
            PtyCommand::External(program, args),
        )
        .await
    }

    fn pty_test_router(state: DashboardState, program: (String, Vec<String>)) -> Router {
        Router::new()
            .route("/api/pty", get(pty_test_handler))
            .layer(axum::extract::Extension(program))
            .with_state(state)
    }

    #[tokio::test]
    async fn pty_handler_streams_child_output_as_binary() {
        let dir = tempfile::tempdir().expect("tempdir");
        let program = (
            "/bin/sh".to_string(),
            vec!["-c".to_string(), "echo pty-ws-marker".to_string()],
        );
        let state = test_state(dir.path());
        let token = state.dashboard_session_token().to_owned();
        let addr = serve_on_ephemeral(pty_test_router(state, program)).await;
        let url = format!("ws://{addr}/api/pty?token={token}");
        let (mut client, _resp) = tokio_tungstenite::connect_async(&url)
            .await
            .expect("connect pty");
        // Resize escape is consumed locally; output arrives as binary.
        client
            .send(tungstenite::Message::Text("\x1b[RESIZE:100;30]".into()))
            .await
            .expect("send resize");
        let mut collected: Vec<u8> = Vec::new();
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
        while tokio::time::Instant::now() < deadline {
            match tokio::time::timeout(std::time::Duration::from_secs(5), client.next()).await {
                Ok(Some(Ok(tungstenite::Message::Binary(b)))) => {
                    collected.extend_from_slice(&b);
                    if String::from_utf8_lossy(&collected).contains("pty-ws-marker") {
                        break;
                    }
                }
                Ok(Some(Ok(tungstenite::Message::Close(_)))) => break,
                Ok(_) => {}
                Err(_) => break,
            }
        }
        let text = String::from_utf8_lossy(&collected).into_owned();
        assert!(text.contains("pty-ws-marker"), "pty ws output: {text:?}");
        let _ = client.send(tungstenite::Message::Close(None)).await;
    }

    #[tokio::test]
    async fn pty_handler_spawn_failure_surfaces_red_line_and_1011() {
        let dir = tempfile::tempdir().expect("tempdir");
        let program = (
            "/nonexistent/hermes-no-such-bin-xyz".to_string(),
            vec!["chat".to_string()],
        );
        let state = test_state(dir.path());
        let token = state.dashboard_session_token().to_owned();
        let addr = serve_on_ephemeral(pty_test_router(state, program)).await;
        let url = format!("ws://{addr}/api/pty?token={token}");
        let (mut client, _resp) = tokio_tungstenite::connect_async(&url)
            .await
            .expect("connect pty");
        let first = tokio::time::timeout(std::time::Duration::from_secs(10), client.next())
            .await
            .expect("failure frame in time")
            .expect("failure frame")
            .expect("failure ok");
        match first {
            tungstenite::Message::Text(t) => {
                assert!(t.contains("Chat could not start"), "failure line: {t:?}");
            }
            other => panic!("expected text failure line, got {other:?}"),
        }
        let second = tokio::time::timeout(std::time::Duration::from_secs(10), client.next())
            .await
            .expect("close frame in time")
            .expect("close frame")
            .expect("close ok");
        match second {
            tungstenite::Message::Close(Some(frame)) => {
                assert_eq!(u16::from(frame.code), 1011);
            }
            other => panic!("expected close 1011, got {other:?}"),
        }
    }

    /// Regression (C1): a PTY upgrade with a wrong `?token=` value,
    /// a cross-origin `Origin`, or a same-site fetch metadata
    /// header is refused before the upgrade; a verified ticket
    /// (minted behind the guarded ticket POST) and a same-origin
    /// upgrade are accepted.
    #[tokio::test]
    async fn pty_upgrade_rejects_wrong_token_and_cross_origin_accepts_valid_ticket() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let program = (
            "/bin/sh".to_string(),
            vec!["-c".to_string(), "echo pty-gate-marker".to_string()],
        );
        let addr = serve_on_ephemeral(pty_test_router(state.clone(), program)).await;

        // Wrong and empty token values refuse the handshake.
        for bad_url in [
            format!("ws://{addr}/api/pty?token=wrong-token-value"),
            format!("ws://{addr}/api/pty?token="),
            format!("ws://{addr}/api/pty"),
        ] {
            assert!(
                tokio_tungstenite::connect_async(&bad_url).await.is_err(),
                "must reject: {bad_url}"
            );
        }

        // Cross-origin Origin refuses even with the valid token value.
        // (Upgrade headers are set explicitly: a hand-built client
        // request does not get them synthesized.)
        let valid_token = state.dashboard_session_token();
        let host = addr.to_string();
        let upgrade_request = |uri: String| {
            axum::http::Request::builder()
                .uri(uri)
                .header("host", host.clone())
                .header("upgrade", "websocket")
                .header("connection", "Upgrade")
                .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==")
                .header("sec-websocket-version", "13")
        };
        let cross_origin = upgrade_request(format!("ws://{addr}/api/pty?token={valid_token}"))
            .header("origin", "http://evil.example")
            .body(())
            .expect("request");
        assert!(
            tokio_tungstenite::connect_async(cross_origin)
                .await
                .is_err(),
            "cross-origin upgrade must be refused"
        );

        // Same-site fetch metadata refuses likewise.
        let same_site = upgrade_request(format!("ws://{addr}/api/pty?token={valid_token}"))
            .header("sec-fetch-site", "same-site")
            .body(())
            .expect("request");
        assert!(
            tokio_tungstenite::connect_async(same_site).await.is_err(),
            "same-site upgrade must be refused"
        );

        // A verified ticket is accepted (handshake succeeds).
        let ticket = issue_ticket_with(ticket_issuer(), &random_jti()).expect("mint ticket");
        let (mut client, _resp) =
            tokio_tungstenite::connect_async(format!("ws://{addr}/api/pty?ticket={ticket}"))
                .await
                .expect("connect pty with ticket");
        let _ = client.send(tungstenite::Message::Close(None)).await;

        // A same-origin Origin with the valid token value is accepted.
        let same_origin = upgrade_request(format!("ws://{addr}/api/pty?token={valid_token}"))
            .header("origin", format!("http://{addr}"))
            .body(())
            .expect("request");
        let (mut client, _resp) = tokio_tungstenite::connect_async(same_origin)
            .await
            .expect("connect pty same-origin with token");
        let _ = client.send(tungstenite::Message::Close(None)).await;
    }

    #[test]
    fn routes_exposes_chat_endpoints() {
        // routes() is typed Router<DashboardState>; merged by the
        // integrator. Here we only assert it builds with state.
        let dir = tempfile::tempdir().expect("tempdir");
        let _router: Router = routes().with_state(test_state(dir.path()));
    }

    // ---- real tui-gateway end-to-end through routes() ----------------------
    //
    // The tests below spin the actual `hermes-tui-gateway` (`serve` on
    // 127.0.0.1:0 with the echo responder its own live tests use), mount
    // this module's `routes()` on an ephemeral port, point the proxy at
    // the gateway via `PORT_TUI_WS` (bare-port shape, as production
    // does), mint a ticket through the real `POST /api/auth/ws-ticket`
    // handler over HTTP, and run the JSON-RPC conversation the SPA's
    // `GatewayClient` performs (`gateway.ready` event, `initialize`
    // alias of `client.hello`, `session.create`/`session.list`,
    // `prompt.submit`, replay fetch) through the `/api/ws` proxy.

    type TestWsClient = tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >;

    async fn recv_ws_json(client: &mut TestWsClient) -> Value {
        let frame = tokio::time::timeout(std::time::Duration::from_secs(10), client.next())
            .await
            .expect("ws frame within timeout")
            .expect("ws frame present")
            .expect("ws frame ok");
        match frame {
            tungstenite::Message::Text(text) => {
                serde_json::from_str(&text).expect("gateway frame is json")
            }
            other => panic!("expected text json frame, got {other:?}"),
        }
    }

    /// Send one JSON-RPC request (string ids, as the SPA's
    /// `JsonRpcGatewayClient` uses its `w` prefix) and await the reply
    /// carrying the same id, skipping any interleaved event frames.
    async fn rpc_call(client: &mut TestWsClient, id: &str, method: &str, params: Value) -> Value {
        let req = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        client
            .send(tungstenite::Message::Text(req.to_string().into()))
            .await
            .expect("send rpc request");
        loop {
            let frame = recv_ws_json(client).await;
            if frame.get("id") == Some(&json!(id)) {
                return frame;
            }
        }
    }

    #[tokio::test]
    async fn ws_routes_real_gateway_jsonrpc_conversation_and_ticket_gate() {
        // Real gateway on an ephemeral loopback port, echo responder.
        let (gw_addr, gw_handle) = hermes_tui_gateway::serve(
            hermes_tui_gateway::AppState::with_echo(),
            "127.0.0.1:0".parse().expect("loopback addr"),
        )
        .await
        .expect("serve tui gateway");

        // routes() resolves its upstream from PORT_TUI_WS at request
        // time (bare port -> ws://127.0.0.1:<port>/ws). This is the only
        // test that mutates the variable; the prior value is restored
        // before the server/gateway handles are torn down.
        // SAFETY: edition 2024 makes env mutation unsafe because other
        // threads may read the environment concurrently. No other test
        // in this module connects upstream via the env value (the proxy
        // echo test injects its upstream; PTY tests only forward it
        // as a child env string), so the race window is benign here.
        let prev_port_tui_ws = std::env::var("PORT_TUI_WS").ok();
        unsafe { std::env::set_var("PORT_TUI_WS", gw_addr.port().to_string()) };

        let dir = tempfile::tempdir().expect("tempdir");
        let addr = serve_on_ephemeral(routes().with_state(test_state(dir.path()))).await;

        // Wrong ticket and missing credential are rejected before the
        // websocket upgrade (handshake error, no socket).
        for bad_url in [
            format!("ws://{addr}/api/ws?ticket=bogus.ticket"),
            format!("ws://{addr}/api/ws"),
            format!("ws://{addr}/api/ws?internal=whatever"),
        ] {
            assert!(
                tokio_tungstenite::connect_async(&bad_url).await.is_err(),
                "must reject before upgrade: {bad_url}"
            );
        }

        // Mint a ticket through the real HTTP handler route.
        let minted: Value = reqwest::Client::new()
            .post(format!("http://{addr}/api/auth/ws-ticket"))
            .send()
            .await
            .expect("mint ticket request")
            .error_for_status()
            .expect("mint ticket status ok")
            .json()
            .await
            .expect("mint ticket json");
        assert_eq!(minted["ttl_seconds"], TICKET_TTL_SECONDS);
        let ticket = minted["ticket"].as_str().expect("ticket string").to_owned();
        assert!(!ticket.is_empty());

        // Connect through the proxy exactly as the SPA does:
        // /api/ws?ticket=<minted> (base64url ticket is query-safe).
        let url = format!("ws://{addr}/api/ws?ticket={ticket}");
        let (mut client, _resp) = tokio_tungstenite::connect_async(&url)
            .await
            .expect("connect proxied ws with minted ticket");

        // The gateway's unsolicited ready event arrives first.
        let ready = recv_ws_json(&mut client).await;
        assert_eq!(ready["method"], "event");
        assert_eq!(ready["params"]["type"], "gateway.ready");
        let epoch = ready["params"]["replay_epoch"]
            .as_str()
            .expect("replay epoch")
            .to_owned();
        assert!(!epoch.is_empty());

        // initialize (alias of client.hello) negotiates the protocol.
        let hello = rpc_call(&mut client, "w1", "initialize", json!({})).await;
        assert!(hello.get("error").is_none(), "initialize reply: {hello}");
        assert_eq!(hello["result"]["protocol"], "hermes-gateway-v1");
        assert_eq!(hello["result"]["replay_epoch"].as_str().unwrap(), epoch);

        // Session create + list, as ChatSidebar's sidecar flow does.
        let created = rpc_call(
            &mut client,
            "w2",
            "session.create",
            json!({"title": "p4-proxy-test"}),
        )
        .await;
        let session_id = created["result"]["session_id"]
            .as_str()
            .expect("session id")
            .to_owned();
        assert!(!session_id.is_empty());

        let listed = rpc_call(&mut client, "w3", "session.list", json!({})).await;
        let sessions = listed["result"]["sessions"].as_array().expect("sessions");
        assert!(
            sessions
                .iter()
                .any(|s| s["session_id"].as_str() == Some(&session_id)),
            "session.list must contain the created session: {listed}"
        );

        // Prompt submit against the gateway's echo responder.
        let submit = rpc_call(
            &mut client,
            "w4",
            "prompt.submit",
            json!({"session_id": session_id, "text": "ping over ws"}),
        )
        .await;
        assert!(
            submit.get("error").is_none(),
            "prompt.submit reply: {submit}"
        );
        assert_eq!(submit["result"]["status"], "streaming");
        assert_eq!(submit["result"]["assistant_text"], "echo: ping over ws");
        assert!(
            submit["result"]["admission_id"]
                .as_str()
                .is_some_and(|s| !s.is_empty()),
            "admission id present: {submit}"
        );

        // Replay fetch proves the turn events were produced upstream
        // and streamed back through the proxy intact.
        let replay = rpc_call(
            &mut client,
            "w5",
            "session.events.since",
            json!({"session_id": session_id, "last_seen": 0}),
        )
        .await;
        let events = replay["result"]["events"].as_array().expect("events array");
        assert_eq!(events.len(), 3, "replay events: {replay}");
        assert_eq!(events[0]["type"], "message.start");
        assert_eq!(events[1]["type"], "message.delta");
        assert_eq!(events[1]["payload"]["text"], "echo: ping over ws");
        assert_eq!(events[2]["type"], "message.complete");

        // gateway.ping is answered by the gateway transport.
        let ping = rpc_call(&mut client, "w6", "gateway.ping", json!({})).await;
        assert_eq!(ping["result"]["ok"], true);

        let _ = client.send(tungstenite::Message::Close(None)).await;

        // SAFETY: same rationale as the set above; restoring the prior
        // value before the (env-independent) replay-rejection check.
        unsafe {
            match &prev_port_tui_ws {
                Some(v) => std::env::set_var("PORT_TUI_WS", v),
                None => std::env::remove_var("PORT_TUI_WS"),
            }
        }

        // The minted ticket was single-use: presenting it again is
        // rejected at the dashboard gate before any upgrade.
        assert!(
            tokio_tungstenite::connect_async(&url).await.is_err(),
            "replayed ticket must be rejected"
        );

        gw_handle.abort();
    }

    async fn ws_refusal_status(req: axum::http::Request<()>) -> u16 {
        match tokio_tungstenite::connect_async(req).await {
            Ok(_) => panic!("expected HTTP refusal before upgrade"),
            Err(tungstenite::Error::Http(resp)) => resp.status().as_u16(),
            Err(other) => panic!("expected HTTP refusal, got {other}"),
        }
    }

    fn ws_upgrade_req(addr: SocketAddr, path_and_query: &str) -> axum::http::Request<()> {
        axum::http::Request::builder()
            .uri(format!("ws://{addr}{path_and_query}"))
            .header("host", addr.to_string())
            .header("upgrade", "websocket")
            .header("connection", "Upgrade")
            .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==")
            .header("sec-websocket-version", "13")
            .body(())
            .expect("upgrade request")
    }

    async fn capture_headers_ws_handler(
        headers: HeaderMap,
        axum::extract::Extension(tx): axum::extract::Extension<
            tokio::sync::mpsc::Sender<HeaderMap>,
        >,
        ws: WebSocketUpgrade,
    ) -> Response {
        let _ = tx.send(headers).await;
        ws.on_upgrade(|mut socket| async move {
            let _ = socket.send(AxMessage::Close(None)).await;
        })
        .into_response()
    }

    async fn no_upstream_proxy_test_handler(
        State(state): State<DashboardState>,
        headers: HeaderMap,
        uri: Uri,
        ws: WebSocketUpgrade,
    ) -> Response {
        ws_with_upstream(&state, &headers, uri, ws, None).await
    }

    #[tokio::test]
    async fn desktop_proxy_mints_internal_ticket_only_for_operator() {
        use base64::Engine as _;

        let op_token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x55u8; 32]);
        let bridge_key_hex = "42".repeat(32);
        let bridge_key = [0x42u8; 32];
        let bearer_prefix = format!("{} ", "Bearer");

        let dir = tempfile::tempdir().expect("tempdir");
        let creds = crate::state::DesktopCredentials::parse(Some(&op_token), Some(&bridge_key_hex))
            .expect("valid desktop credentials");
        let state: DashboardState = Arc::new(
            RuntimeState::new(4242, dir.path().to_path_buf()).with_desktop_credentials(creds),
        );
        let dash_token = state.dashboard_session_token().to_owned();

        // Dashboard HTML and public status must never expose operator secrets.
        let dash_addr = serve_on_ephemeral(crate::http::dashboard_router(state.clone())).await;
        let http_client = reqwest::Client::new();
        let html = http_client
            .get(format!("http://{dash_addr}/"))
            .send()
            .await
            .expect("GET /")
            .text()
            .await
            .expect("html body");
        assert!(!html.contains(&op_token));
        assert!(!html.contains(&bridge_key_hex));
        let status_text = http_client
            .get(format!("http://{dash_addr}/api/status"))
            .send()
            .await
            .expect("GET /api/status")
            .text()
            .await
            .expect("status body");
        assert!(!status_text.contains(&op_token));
        assert!(!status_text.contains(&bridge_key_hex));

        // Mint tickets via the real dashboard guard + POST /api/auth/ws-ticket.
        let op_ticket_resp = http_client
            .post(format!("http://{dash_addr}/api/auth/ws-ticket"))
            .header("authorization", format!("{bearer_prefix}{op_token}"))
            .send()
            .await
            .expect("operator ticket request");
        assert_eq!(op_ticket_resp.status(), reqwest::StatusCode::OK);
        assert_eq!(
            op_ticket_resp
                .headers()
                .get("cache-control")
                .and_then(|v| v.to_str().ok()),
            Some("no-store")
        );
        let op_ticket_json = op_ticket_resp.json::<Value>().await.expect("ticket json");
        assert_eq!(op_ticket_json["ttl_seconds"], TICKET_TTL_SECONDS);
        let op_ticket = op_ticket_json["ticket"]
            .as_str()
            .expect("operator ticket string")
            .to_owned();

        // Non-empty body with operator bearer is rejected.
        let bad_body_status = http_client
            .post(format!("http://{dash_addr}/api/auth/ws-ticket"))
            .header("authorization", format!("{bearer_prefix}{op_token}"))
            .body("{}")
            .send()
            .await
            .expect("operator non-empty body request")
            .status();
        assert_eq!(bad_body_status, reqwest::StatusCode::BAD_REQUEST);

        // Cross-origin Origin with operator bearer is refused by the guard.
        let cross_origin_status = http_client
            .post(format!("http://{dash_addr}/api/auth/ws-ticket"))
            .header("authorization", format!("{bearer_prefix}{op_token}"))
            .header("origin", "http://evil.example")
            .send()
            .await
            .expect("cross-origin operator ticket request")
            .status();
        assert_eq!(cross_origin_status, reqwest::StatusCode::FORBIDDEN);

        // Operator token is rejected as cookie and X-Hermes-Token.
        assert_eq!(
            http_client
                .post(format!("http://{dash_addr}/api/auth/ws-ticket"))
                .header("cookie", format!("hermes_dashboard_token={op_token}"))
                .send()
                .await
                .expect("operator cookie ticket request")
                .status(),
            reqwest::StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            http_client
                .post(format!("http://{dash_addr}/api/auth/ws-ticket"))
                .header("x-hermes-token", &op_token)
                .send()
                .await
                .expect("operator x-hermes-token request")
                .status(),
            reqwest::StatusCode::UNAUTHORIZED
        );

        // Malformed bearer is rejected.
        assert_eq!(
            http_client
                .post(format!("http://{dash_addr}/api/auth/ws-ticket"))
                .header("authorization", format!("{bearer_prefix}malformed"))
                .send()
                .await
                .expect("malformed bearer request")
                .status(),
            reqwest::StatusCode::UNAUTHORIZED
        );

        // Regular dashboard bearer mints a dashboard-only ticket.
        let dash_ticket_json = http_client
            .post(format!("http://{dash_addr}/api/auth/ws-ticket"))
            .header("authorization", format!("{bearer_prefix}{dash_token}"))
            .send()
            .await
            .expect("dashboard bearer ticket request")
            .error_for_status()
            .expect("dashboard ticket ok")
            .json::<Value>()
            .await
            .expect("dashboard ticket json");
        let dash_ticket = dash_ticket_json["ticket"]
            .as_str()
            .expect("dashboard ticket string")
            .to_owned();

        // Operator ticket/token must not authorize dashboard-only sockets.
        let mut op_query = HashMap::new();
        op_query.insert("ticket".to_owned(), op_ticket.clone());
        assert!(authenticate_subject(&state, &op_query).is_none());
        let mut op_tok_query = HashMap::new();
        op_tok_query.insert("token".to_owned(), op_token.clone());
        assert!(authenticate_subject(&state, &op_tok_query).is_none());

        // Attach-registry subject separation between operator and dashboard.
        let mut dash_tok_query = HashMap::new();
        dash_tok_query.insert("token".to_owned(), dash_token.clone());
        let op_ws_grant =
            authenticate_ws_subject(&state, &op_tok_query).expect("operator ws grant");
        let dash_ws_grant =
            authenticate_ws_subject(&state, &dash_tok_query).expect("dashboard ws grant");
        assert!(op_ws_grant.desktop_operator);
        assert!(!dash_ws_grant.desktop_operator);
        assert_ne!(op_ws_grant.grant.subject, dash_ws_grant.grant.subject);

        // Fake loopback upstream capturing every upgrade header.
        let (hdr_tx, mut hdr_rx) = tokio::sync::mpsc::channel::<HeaderMap>(8);
        let upstream_addr = serve_on_ephemeral(
            Router::new()
                .route("/ws", get(capture_headers_ws_handler))
                .layer(axum::extract::Extension(hdr_tx)),
        )
        .await;
        let upstream_url = format!("ws://{upstream_addr}/ws");
        let proxy_addr = serve_on_ephemeral(
            Router::new()
                .route("/api/ws", get(proxy_test_handler))
                .layer(axum::extract::Extension(upstream_url))
                .with_state(state.clone()),
        )
        .await;

        let verifier = TicketVerifier::new(bridge_key.to_vec(), SystemClock).expect("verifier");

        // 1. Operator ticket + spoofed headers -> valid freshly minted bridge ticket, browser headers stripped.
        let mut req = ws_upgrade_req(proxy_addr, &format!("/api/ws?ticket={op_ticket}"));
        req.headers_mut().insert(
            DESKTOP_BRIDGE_HEADER,
            axum::http::HeaderValue::from_static("spoofed-client-value"),
        );
        req.headers_mut().insert(
            axum::http::header::AUTHORIZATION,
            axum::http::HeaderValue::from_str(&format!("{bearer_prefix}{op_token}"))
                .expect("auth header"),
        );
        req.headers_mut().insert(
            axum::http::header::COOKIE,
            axum::http::HeaderValue::from_static("hermes_dashboard_token=spoof"),
        );
        req.headers_mut().insert(
            "x-hermes-token",
            axum::http::HeaderValue::from_static("spoof"),
        );
        let (mut client, _) = tokio_tungstenite::connect_async(req)
            .await
            .expect("operator ticket upgrade");
        let captured = tokio::time::timeout(Duration::from_secs(5), hdr_rx.recv())
            .await
            .expect("upstream headers timeout")
            .expect("upstream headers present");
        let bridge_hdr = captured
            .get(DESKTOP_BRIDGE_HEADER)
            .and_then(|v| v.to_str().ok())
            .expect("bridge header sent for operator ticket");
        assert_ne!(bridge_hdr, "spoofed-client-value");
        assert!(captured.get(axum::http::header::AUTHORIZATION).is_none());
        assert!(captured.get(axum::http::header::COOKIE).is_none());
        assert!(captured.get("x-hermes-token").is_none());
        let claims = verifier
            .verify_with_replay(bridge_hdr)
            .expect("valid bridge HMAC ticket");
        assert_eq!(claims.subject, DESKTOP_OPERATOR_SUBJECT);
        assert!(claims.has_scope(DESKTOP_ATTACH_SCOPE));
        assert_eq!(claims.expires_at - claims.issued_at, TICKET_TTL_SECONDS);
        let _ = client.send(tungstenite::Message::Close(None)).await;

        // Replaying the operator ticket fails with 401 and never dials upstream.
        assert_eq!(
            ws_refusal_status(ws_upgrade_req(
                proxy_addr,
                &format!("/api/ws?ticket={op_ticket}")
            ))
            .await,
            401
        );

        // 2. Operator ?token= + spoofed header and query param -> valid distinct bridge ticket.
        let mut req = ws_upgrade_req(
            proxy_addr,
            &format!("/api/ws?token={op_token}&{DESKTOP_BRIDGE_HEADER}=spoof"),
        );
        req.headers_mut().insert(
            DESKTOP_BRIDGE_HEADER,
            axum::http::HeaderValue::from_static("spoofed-header"),
        );
        let (mut client, _) = tokio_tungstenite::connect_async(req)
            .await
            .expect("operator token upgrade");
        let captured = tokio::time::timeout(Duration::from_secs(5), hdr_rx.recv())
            .await
            .expect("upstream headers timeout")
            .expect("upstream headers present");
        let bridge_hdr = captured
            .get(DESKTOP_BRIDGE_HEADER)
            .and_then(|v| v.to_str().ok())
            .expect("bridge header sent for operator token");
        assert_ne!(bridge_hdr, "spoofed-header");
        assert_ne!(bridge_hdr, "spoof");
        let claims = verifier
            .verify_with_replay(bridge_hdr)
            .expect("fresh single-use bridge HMAC ticket");
        assert_eq!(claims.subject, DESKTOP_OPERATOR_SUBJECT);
        assert!(claims.has_scope(DESKTOP_ATTACH_SCOPE));
        let _ = client.send(tungstenite::Message::Close(None)).await;

        // 3. Regular dashboard ticket + spoofed header -> NO bridge header upstream.
        let mut req = ws_upgrade_req(proxy_addr, &format!("/api/ws?ticket={dash_ticket}"));
        req.headers_mut().insert(
            DESKTOP_BRIDGE_HEADER,
            axum::http::HeaderValue::from_static("spoofed-dash"),
        );
        let (mut client, _) = tokio_tungstenite::connect_async(req)
            .await
            .expect("dashboard ticket upgrade");
        let captured = tokio::time::timeout(Duration::from_secs(5), hdr_rx.recv())
            .await
            .expect("upstream headers timeout")
            .expect("upstream headers present");
        assert!(
            captured.get(DESKTOP_BRIDGE_HEADER).is_none(),
            "dashboard ticket must not forward bridge header"
        );
        let _ = client.send(tungstenite::Message::Close(None)).await;

        // 4. Regular dashboard ?token= + spoofed header -> NO bridge header upstream.
        let mut req = ws_upgrade_req(proxy_addr, &format!("/api/ws?token={dash_token}"));
        req.headers_mut().insert(
            DESKTOP_BRIDGE_HEADER,
            axum::http::HeaderValue::from_static("spoofed-dash-token"),
        );
        let (mut client, _) = tokio_tungstenite::connect_async(req)
            .await
            .expect("dashboard token upgrade");
        let captured = tokio::time::timeout(Duration::from_secs(5), hdr_rx.recv())
            .await
            .expect("upstream headers timeout")
            .expect("upstream headers present");
        assert!(
            captured.get(DESKTOP_BRIDGE_HEADER).is_none(),
            "dashboard token must not forward bridge header"
        );
        let _ = client.send(tungstenite::Message::Close(None)).await;

        // 5. Cross-origin Origin refuses operator upgrade with 403.
        let mut req = ws_upgrade_req(proxy_addr, &format!("/api/ws?token={op_token}"));
        req.headers_mut().insert(
            axum::http::header::ORIGIN,
            axum::http::HeaderValue::from_static("http://evil.example"),
        );
        assert_eq!(ws_refusal_status(req).await, 403);

        // 6. Malformed token/spoof refused with 401.
        assert_eq!(
            ws_refusal_status(ws_upgrade_req(
                proxy_addr,
                &format!("/api/ws?token=malformed&{DESKTOP_BRIDGE_HEADER}=spoof")
            ))
            .await,
            401
        );

        // No extra upstream upgrade should have occurred from any refused case.
        assert!(
            tokio::time::timeout(Duration::from_millis(100), hdr_rx.recv())
                .await
                .is_err(),
            "refused upgrades must not dial upstream"
        );

        // 7. Missing bridge key returns 503 for operator upgrade.
        let no_key_creds =
            crate::state::DesktopCredentials::parse(Some(&op_token), None).expect("no-key creds");
        let no_key_state: DashboardState = Arc::new(
            RuntimeState::new(4242, dir.path().to_path_buf())
                .with_desktop_credentials(no_key_creds),
        );
        let no_key_proxy_addr = serve_on_ephemeral(
            Router::new()
                .route("/api/ws", get(proxy_test_handler))
                .layer(axum::extract::Extension(format!("ws://{upstream_addr}/ws")))
                .with_state(no_key_state),
        )
        .await;
        assert_eq!(
            ws_refusal_status(ws_upgrade_req(
                no_key_proxy_addr,
                &format!("/api/ws?token={op_token}")
            ))
            .await,
            503
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(100), hdr_rx.recv())
                .await
                .is_err(),
            "missing bridge key must not dial upstream"
        );

        // 8. Missing upstream gateway returns 503 for operator upgrade.
        let no_upstream_addr = serve_on_ephemeral(
            Router::new()
                .route("/api/ws", get(no_upstream_proxy_test_handler))
                .with_state(state),
        )
        .await;
        assert_eq!(
            ws_refusal_status(ws_upgrade_req(
                no_upstream_addr,
                &format!("/api/ws?token={op_token}")
            ))
            .await,
            503
        );
    }

    #[tokio::test]
    async fn desktop_proxy_refuses_nonloopback_upstream() {
        use base64::Engine as _;

        assert!(upstream_is_loopback("ws://127.0.0.1:9000/ws"));
        assert!(upstream_is_loopback("ws://127.0.0.2:9000/ws"));
        assert!(upstream_is_loopback("ws://[::1]:9000/ws"));
        for rejected in [
            "ws://192.0.2.1:9000/ws",
            "ws://0.0.0.0:9000/ws",
            "ws://[::]:9000/ws",
            "ws://example.invalid:9000/ws",
            "ws://localhost:9000/ws",
            "wss://127.0.0.1:9000/ws",
            "ws://user@127.0.0.1:9000/ws",
        ] {
            assert!(
                !upstream_is_loopback(rejected),
                "must reject non-loopback upstream: {rejected}"
            );
        }

        let op_token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x66u8; 32]);
        let bridge_key_hex = "33".repeat(32);
        let dir = tempfile::tempdir().expect("tempdir");
        let creds = crate::state::DesktopCredentials::parse(Some(&op_token), Some(&bridge_key_hex))
            .expect("valid creds");
        let state: DashboardState = Arc::new(
            RuntimeState::new(4242, dir.path().to_path_buf()).with_desktop_credentials(creds),
        );

        for upstream in [
            "ws://192.0.2.1:9000/ws",
            "ws://0.0.0.0:9000/ws",
            "ws://[::]:9000/ws",
            "ws://example.invalid:9000/ws",
        ] {
            let proxy_addr = serve_on_ephemeral(
                Router::new()
                    .route("/api/ws", get(proxy_test_handler))
                    .layer(axum::extract::Extension(upstream.to_owned()))
                    .with_state(state.clone()),
            )
            .await;

            // Both ?token= and ?ticket= refuse with 503 and fixed diagnostic.
            for path in [
                format!("/api/ws?token={op_token}"),
                format!(
                    "/api/ws?ticket={}",
                    issue_desktop_operator_ticket_with(ticket_issuer(), &random_jti())
                        .expect("mint operator ticket")
                ),
            ] {
                let req = ws_upgrade_req(proxy_addr, &path);
                match tokio_tungstenite::connect_async(req).await {
                    Ok(_) => panic!("non-loopback upstream must be refused: {upstream}"),
                    Err(tungstenite::Error::Http(resp)) => {
                        assert_eq!(resp.status().as_u16(), 503, "upstream={upstream}");
                        let body = resp.body().as_deref().unwrap_or_default();
                        let json = serde_json::from_slice::<Value>(body).expect("json refusal");
                        assert_eq!(
                            json["detail"],
                            "desktop bridge requires a loopback tui gateway upstream"
                        );
                    }
                    Err(other) => {
                        panic!("expected HTTP 503 refusal for {upstream}, got {other}");
                    }
                }
            }
        }
    }

    /// Accumulate PTY output frames until `needle` appears in the
    /// collected bytes (or the deadline passes / the socket ends).
    /// Returns the full collected text for assertion.
    async fn pty_collect_until(
        client: &mut TestWsClient,
        collected: &mut Vec<u8>,
        needle: &str,
    ) -> String {
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(15);
        while !String::from_utf8_lossy(collected).contains(needle) {
            if tokio::time::Instant::now() >= deadline {
                break;
            }
            match tokio::time::timeout(std::time::Duration::from_secs(5), client.next()).await {
                Ok(Some(Ok(tungstenite::Message::Binary(b)))) => {
                    collected.extend_from_slice(&b);
                }
                Ok(Some(Ok(tungstenite::Message::Text(t)))) => {
                    collected.extend_from_slice(t.as_bytes());
                }
                Ok(Some(Ok(tungstenite::Message::Close(_)))) | Ok(None) => break,
                Ok(_) => {}
                Err(_) => {
                    if tokio::time::Instant::now() >= deadline {
                        break;
                    }
                }
            }
        }
        String::from_utf8_lossy(collected).into_owned()
    }

    #[tokio::test]
    async fn pty_interactive_echo_resize_echo_via_ticket() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Test command seam: an interactive /bin/sh behind the PTY.
        let program = ("/bin/sh".to_string(), Vec::<String>::new());
        let addr = serve_on_ephemeral(pty_test_router(test_state(dir.path()), program)).await;

        // PTY connects carry the same single-use ticket credential
        // (scope `pty`) the SPA mints via buildWsUrl in gated mode.
        let ticket = issue_ticket_with(ticket_issuer(), &random_jti()).expect("mint ticket");
        let url = format!("ws://{addr}/api/pty?ticket={ticket}");
        let (mut client, _resp) = tokio_tungstenite::connect_async(&url)
            .await
            .expect("connect pty with ticket");

        let mut collected: Vec<u8> = Vec::new();

        // Literal task input: typed line executes and its output
        // (plus the tty's own echo of the input line) is streamed
        // back as binary frames.
        client
            .send(tungstenite::Message::Text("echo hello-pty\n".into()))
            .await
            .expect("send echo line");
        let out = pty_collect_until(&mut client, &mut collected, "hello-pty").await;
        assert!(out.contains("hello-pty"), "first echo output: {out:?}");

        // Arithmetic marker proves real execution, not just tty echo
        // of the input line (the input echo contains the literal
        // `$((40+2))` text, never `computed-42`).
        client
            .send(tungstenite::Message::Text(
                "echo computed-$((40+2))\n".into(),
            ))
            .await
            .expect("send computed echo");
        let out = pty_collect_until(&mut client, &mut collected, "computed-42").await;
        assert!(out.contains("computed-42"), "computed echo output: {out:?}");

        // Resize escape (cols;rows, as ChatPage sends) is consumed
        // locally: no crash, and the shell still answers afterwards.
        client
            .send(tungstenite::Message::Text("\x1b[RESIZE:24;80]".into()))
            .await
            .expect("send resize escape");
        client
            .send(tungstenite::Message::Text(
                "echo after-resize-$((60+6))\n".into(),
            ))
            .await
            .expect("send after-resize echo");
        let out = pty_collect_until(&mut client, &mut collected, "after-resize-66").await;
        assert!(
            out.contains("after-resize-66"),
            "echo after resize escape: {out:?}"
        );

        // JSON resize control frame likewise, then one more echo.
        client
            .send(tungstenite::Message::Text(
                "{\"type\":\"resize\",\"cols\":80,\"rows\":24}".into(),
            ))
            .await
            .expect("send json resize");
        client
            .send(tungstenite::Message::Text(
                "echo json-resize-ok-$((1+1))\n".into(),
            ))
            .await
            .expect("send after json resize echo");
        let out = pty_collect_until(&mut client, &mut collected, "json-resize-ok-2").await;
        assert!(
            out.contains("json-resize-ok-2"),
            "echo after json resize: {out:?}"
        );

        let _ = client.send(tungstenite::Message::Close(None)).await;
    }

    // ---- pub/events bus + attach registry + PTY resume validation -------
    //
    // Isolation: every test below uses a unique channel / attach id /
    // upstream URL, because the bus singleton is process-global and
    // tests run in parallel.

    #[test]
    fn channel_and_attach_validation_rules() {
        assert!(valid_channel("chat-tab-1"));
        assert!(valid_channel("a.b_c-D9"));
        assert!(!valid_channel(""));
        assert!(!valid_channel("bad channel!"));
        assert!(!valid_channel(&"x".repeat(129)));
        assert!(valid_attach_token("attach-123"));
        assert!(!valid_attach_token(""));
        assert!(!valid_attach_token("bad\u{1}token"));
        assert!(!valid_attach_token(&"y".repeat(257)));
    }

    #[test]
    fn bus_publish_is_keyed_by_subject() {
        let (_token, mut rx, _history) = bus_subscribe("subject-alice", "chan-iso-1");
        // A different subject on the same channel never cross-delivers.
        bus_publish("subject-bob", "chan-iso-1", "bob-only".to_string());
        assert!(matches!(
            rx.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
        bus_publish("subject-alice", "chan-iso-1", "alice-event".to_string());
        let got = rx.try_recv().expect("alice event delivered");
        assert_eq!(got.payload, "alice-event");
    }

    #[test]
    fn attach_entries_expire_after_ttl() {
        let subject = "subject-ttl";
        let upstream = "ws://127.0.0.1:9/ws";
        let t0 = Instant::now();
        let (attach_id, replay, _fence) =
            attach_resolve(subject, upstream, Some("ttl-attach-1"), t0, None);
        assert_eq!(attach_id, "ttl-attach-1");
        assert!(replay.is_empty());
        attach_observe_outbound(
            subject,
            upstream,
            &attach_id,
            &json!({"id":"x","result":{"session_id":"sess-ttl"}}).to_string(),
        );
        assert_eq!(
            attach_gateway_session(subject, upstream, &attach_id).as_deref(),
            Some("sess-ttl")
        );
        // After the Python keep-alive TTL the entry is pruned: a
        // reattach mints a fresh, empty entry.
        let later = t0 + ATTACH_TTL + Duration::from_secs(1);
        let (_id2, replay2, _fence) =
            attach_resolve(subject, upstream, Some("ttl-attach-1"), later, None);
        assert!(replay2.is_empty(), "expired entry must not replay");
        assert_eq!(
            attach_gateway_session(subject, upstream, "ttl-attach-1"),
            None
        );
    }

    async fn read_sse_until<S, B, E>(stream: &mut S, needle: &str) -> String
    where
        S: futures::Stream<Item = Result<B, E>> + Unpin,
        B: AsRef<[u8]>,
    {
        let mut collected = String::new();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while !collected.contains(needle) && tokio::time::Instant::now() < deadline {
            match tokio::time::timeout(Duration::from_secs(5), stream.next()).await {
                Ok(Some(Ok(bytes))) => collected.push_str(&String::from_utf8_lossy(bytes.as_ref())),
                Ok(_) => {}
                Err(_) => break,
            }
        }
        collected
    }

    #[tokio::test]
    async fn pub_post_to_sse_events_roundtrip_with_last_event_id_resume() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let token = state.dashboard_session_token().to_owned();
        let addr = serve_on_ephemeral(routes().with_state(state)).await;
        let channel = "sse-chan-01";
        let client = reqwest::Client::new();

        // Publish before subscribing; Last-Event-ID resume replays it.
        let resp = client
            .post(format!(
                "http://{addr}/api/pub?channel={channel}&token={token}"
            ))
            .body("first-event-payload")
            .send()
            .await
            .expect("post pub");
        assert_eq!(resp.status(), reqwest::StatusCode::ACCEPTED);
        let posted: Value = resp.json().await.expect("pub accepted json");
        let first_id = posted["id"].as_u64().expect("event id");

        let sse = client
            .get(format!(
                "http://{addr}/api/events?channel={channel}&token={token}"
            ))
            .header("Last-Event-ID", "0")
            .send()
            .await
            .expect("sse connect");
        assert_eq!(sse.status(), reqwest::StatusCode::OK);
        let mut stream = sse.bytes_stream();
        let chunk = read_sse_until(&mut stream, "first-event-payload").await;
        assert!(
            chunk.contains("data: first-event-payload"),
            "replayed event data: {chunk:?}"
        );
        assert!(
            chunk.contains(&format!("id: {first_id}")),
            "replayed event id: {chunk:?}"
        );

        // Live publish while subscribed arrives on the same stream.
        let resp = client
            .post(format!(
                "http://{addr}/api/pub?channel={channel}&token={token}"
            ))
            .body("second-event-payload")
            .send()
            .await
            .expect("post live pub");
        assert_eq!(resp.status(), reqwest::StatusCode::ACCEPTED);
        let chunk = read_sse_until(&mut stream, "second-event-payload").await;
        assert!(
            chunk.contains("data: second-event-payload"),
            "live event data: {chunk:?}"
        );

        // Bad channel / missing credential are rejected, never panicked.
        let bad_channel = client
            .post(format!(
                "http://{addr}/api/pub?channel=bad!chan&token={token}"
            ))
            .body("x")
            .send()
            .await
            .expect("bad channel request");
        assert_eq!(bad_channel.status(), reqwest::StatusCode::BAD_REQUEST);
        let no_cred = client
            .post(format!("http://{addr}/api/pub?channel={channel}"))
            .body("x")
            .send()
            .await
            .expect("no credential request");
        assert_eq!(no_cred.status(), reqwest::StatusCode::UNAUTHORIZED);
        // A wrong token value is not a credential either.
        let wrong_token = client
            .post(format!(
                "http://{addr}/api/pub?channel={channel}&token=wrong-token-value"
            ))
            .body("x")
            .send()
            .await
            .expect("wrong token request");
        assert_eq!(wrong_token.status(), reqwest::StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn ws_pub_fans_out_to_ws_events_subscriber() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let token = state.dashboard_session_token().to_owned();
        let addr = serve_on_ephemeral(routes().with_state(state)).await;
        let channel = "ws-chan-01";
        let (mut publisher, _resp) = tokio_tungstenite::connect_async(&format!(
            "ws://{addr}/api/pub?channel={channel}&token={token}"
        ))
        .await
        .expect("connect ws pub");
        let (mut subscriber, _resp) = tokio_tungstenite::connect_async(&format!(
            "ws://{addr}/api/events?channel={channel}&token={token}"
        ))
        .await
        .expect("connect ws events");

        publisher
            .send(tungstenite::Message::Text(
                "{\"type\":\"tool-call\",\"marker\":\"ws-fanout-7\"}".into(),
            ))
            .await
            .expect("publish frame");
        let frame = tokio::time::timeout(Duration::from_secs(10), subscriber.next())
            .await
            .expect("fanout frame in time")
            .expect("fanout frame present")
            .expect("fanout frame ok");
        match frame {
            tungstenite::Message::Text(text) => {
                assert!(text.contains("ws-fanout-7"), "fanned payload: {text:?}");
            }
            other => panic!("expected text fanout frame, got {other:?}"),
        }

        // Invalid channel is refused before upgrade.
        assert!(
            tokio_tungstenite::connect_async(&format!(
                "ws://{addr}/api/events?channel=bad!chan&token={token}"
            ))
            .await
            .is_err(),
            "invalid channel must be rejected"
        );
        let _ = publisher.send(tungstenite::Message::Close(None)).await;
        let _ = subscriber.send(tungstenite::Message::Close(None)).await;
    }

    async fn attach_test_handler(
        State(state): State<DashboardState>,
        headers: HeaderMap,
        axum::extract::Extension(upstream): axum::extract::Extension<String>,
        uri: Uri,
        ws: WebSocketUpgrade,
    ) -> Response {
        ws_with_upstream(&state, &headers, uri, ws, Some(upstream)).await
    }

    async fn recv_until_session_id(client: &mut TestWsClient, session_id: &str, what: &str) {
        for _ in 0..64 {
            let frame = recv_ws_json(client).await;
            if frame["result"]["session_id"].as_str() == Some(session_id) {
                return;
            }
        }
        panic!("{what}: no frame carried session_id {session_id}");
    }

    #[tokio::test]
    async fn ws_attach_reconnect_replays_frames_and_reuses_gateway_session() {
        let (gw_addr, gw_handle) = hermes_tui_gateway::serve(
            hermes_tui_gateway::AppState::with_echo(),
            "127.0.0.1:0".parse().expect("loopback addr"),
        )
        .await
        .expect("serve tui gateway");
        let upstream = format!("ws://{gw_addr}/ws");
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let token = state.dashboard_session_token().to_owned();
        let addr = serve_on_ephemeral(
            Router::new()
                .route("/api/ws", get(attach_test_handler))
                .layer(axum::extract::Extension(upstream.clone()))
                .with_state(state),
        )
        .await;
        let attach = "attach-resume-1";

        let session_id = {
            let (mut client, _resp) = tokio_tungstenite::connect_async(&format!(
                "ws://{addr}/api/ws?token={token}&attach={attach}"
            ))
            .await
            .expect("first attach connect");
            let ready = recv_ws_json(&mut client).await;
            assert_eq!(ready["params"]["type"], "gateway.ready");
            let created = rpc_call(
                &mut client,
                "a1",
                "session.create",
                json!({"title": "attach-test"}),
            )
            .await;
            let session_id = created["result"]["session_id"]
                .as_str()
                .expect("session id")
                .to_owned();
            let submit = rpc_call(
                &mut client,
                "a2",
                "prompt.submit",
                json!({"session_id": session_id, "text": "attach ping"}),
            )
            .await;
            assert_eq!(submit["result"]["status"], "streaming");
            // Passive observation recorded the mapping before the
            // client ever saw the replies.
            assert_eq!(
                attach_gateway_session("loopback", &upstream, attach).as_deref(),
                Some(session_id.as_str())
            );
            let _ = client.send(tungstenite::Message::Close(None)).await;
            session_id
        };

        // Reattach with the same token: buffered outbound frames
        // replay first, then the same gateway session answers.
        let (mut client, _resp) = tokio_tungstenite::connect_async(&format!(
            "ws://{addr}/api/ws?token={token}&attach={attach}"
        ))
        .await
        .expect("reattach connect");
        recv_until_session_id(&mut client, &session_id, "reattach replay").await;
        let listed = rpc_call(&mut client, "b1", "session.list", json!({})).await;
        let sessions = listed["result"]["sessions"].as_array().expect("sessions");
        assert!(
            sessions
                .iter()
                .any(|s| s["session_id"].as_str() == Some(&session_id)),
            "reattach must reuse the same gateway session: {listed}"
        );
        let submit = rpc_call(
            &mut client,
            "b2",
            "prompt.submit",
            json!({"session_id": session_id, "text": "after reattach"}),
        )
        .await;
        assert!(
            submit.get("error").is_none(),
            "prompt after reattach: {submit}"
        );
        assert_eq!(submit["result"]["assistant_text"], "echo: after reattach");
        let _ = client.send(tungstenite::Message::Close(None)).await;

        // Implicit resume: a plain connect (no attach) for the same
        // subject/upstream also replays the active entry's frames.
        let (mut plain, _resp) =
            tokio_tungstenite::connect_async(&format!("ws://{addr}/api/ws?token={token}"))
                .await
                .expect("plain reconnect");
        recv_until_session_id(&mut plain, &session_id, "implicit resume replay").await;
        let _ = plain.send(tungstenite::Message::Close(None)).await;

        gw_handle.abort();
    }

    #[test]
    fn pty_resume_validated_against_own_state_db() {
        use hermes_store::SessionRepo;
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let state = test_state(home);
        let plan_with = |resume: &str, command: PtyCommand| {
            let query = HashMap::from([
                ("resume".to_owned(), resume.to_owned()),
                ("cwd".to_owned(), home.display().to_string()),
            ]);
            pty_plan(&state, &query, command)
        };
        let builtin = || PtyCommand::BuiltIn("hermes-agent".to_owned());
        let external = || PtyCommand::External("custom-hermes".to_owned(), vec!["chat".to_owned()]);

        // No state.db at all: nothing can validate -> typed failure.
        assert!(matches!(plan_with("sess-any", builtin()), PtyPlan::Fail(_)));

        // Seed the profile's own state.db through hermes-store.
        {
            let holder = hermes_store::StoreHolder::open_own_db(&home.join("state.db"))
                .expect("open own db");
            holder
                .ensure_session(&hermes_contracts::EnsureSessionRequest {
                    session_id: hermes_contracts::SessionId::new("sess-known"),
                    source: "cli".to_string(),
                    parent_session_id: None,
                    model: None,
                    user_id: None,
                    session_key: None,
                })
                .expect("seed session");
        }

        // Known session passes and is handed to the child verbatim.
        match plan_with("sess-known", builtin()) {
            PtyPlan::Spawn {
                args, cwd, envs, ..
            } => {
                let workspace = home.display().to_string();
                assert_eq!(
                    args,
                    ["chat", "--resume", "sess-known", "--in", workspace.as_str()]
                );
                assert_eq!(cwd.as_deref(), Some(home));
                assert!(
                    envs.iter()
                        .any(|(k, v)| k == "HERMES_TUI_DISABLE_MOUSE" && v == "1")
                );
                assert!(!envs.iter().any(|(k, _)| k == "HERMES_TUI_RESUME"));
            }
            PtyPlan::Fail(detail) => panic!("known session must pass, got fail: {detail}"),
        }
        match plan_with("sess-known", external()) {
            PtyPlan::Spawn { args, envs, .. } => {
                assert_eq!(args, ["chat"]);
                assert!(
                    envs.iter()
                        .any(|(k, v)| k == "HERMES_TUI_RESUME" && v == "sess-known"),
                    "resume env present: {envs:?}"
                );
            }
            PtyPlan::Fail(detail) => panic!("known session must pass, got fail: {detail}"),
        }

        // Unknown session is a typed failure, never passed through.
        match plan_with("sess-missing", builtin()) {
            PtyPlan::Fail(detail) => {
                assert!(detail.contains("not found"), "typed detail: {detail}");
            }
            PtyPlan::Spawn { .. } => panic!("unknown session must be rejected"),
        }
    }

    // ---- D9b live revocation -------------------------------------------------

    use crate::dashboard_socket_auth::SocketLease;

    /// Mint one socket ticket behind a verified session family.
    async fn mint_socket_ticket(state: &DashboardState, grant: &SessionGrant) -> String {
        let resp = post_ws_ticket(
            State(state.clone()),
            ws_ticket_request(Some(session_verified(grant))),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        body_json(resp).await["ticket"]
            .as_str()
            .expect("ticket string")
            .to_owned()
    }

    /// Expect a revocation close: 4401 `Unauthorized`, the final
    /// frame on a socket whose family died.
    async fn expect_revoked_close(client: &mut TestWsClient, what: &str) {
        let close = tokio::time::timeout(Duration::from_secs(10), client.next())
            .await
            .unwrap_or_else(|_| panic!("{what}: close in time"))
            .expect("close frame present")
            .expect("close frame ok");
        match close {
            tungstenite::Message::Close(Some(frame)) => {
                assert_eq!(u16::from(frame.code), 4401, "{what}: close code");
                assert_eq!(
                    frame.reason.to_string(),
                    "Unauthorized",
                    "{what}: close reason"
                );
            }
            other => panic!("{what}: expected close 4401, got {other:?}"),
        }
    }

    /// Raw HTTP/1.1 exchange with content-length framing (no EOF
    /// wait, so upgrade requests work): returns status + body.
    async fn raw_http_exchange(addr: &SocketAddr, request: &str) -> (u16, String) {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let mut stream = tokio::net::TcpStream::connect(*addr)
            .await
            .expect("raw connect");
        stream
            .write_all(request.as_bytes())
            .await
            .expect("raw write");
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 4096];
        let head_end = loop {
            let n = tokio::time::timeout(Duration::from_secs(10), stream.read(&mut chunk))
                .await
                .expect("raw head in time")
                .expect("raw read");
            assert!(n > 0, "eof before response head");
            buf.extend_from_slice(&chunk[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
            assert!(buf.len() < 64 * 1024, "response head too large");
        };
        let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
        let status: u16 = head
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse().ok())
            .expect("status code");
        let content_length: usize = head
            .split("\r\n")
            .skip(1)
            .filter_map(|line| line.split_once(':'))
            .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
            .and_then(|(_, value)| value.trim().parse().ok())
            .unwrap_or(0);
        while buf.len() < head_end + content_length {
            let n = tokio::time::timeout(Duration::from_secs(10), stream.read(&mut chunk))
                .await
                .expect("raw body in time")
                .expect("raw read");
            assert!(n > 0, "eof before response body");
            buf.extend_from_slice(&chunk[..n]);
        }
        (
            status,
            String::from_utf8_lossy(&buf[head_end..head_end + content_length]).into_owned(),
        )
    }

    /// D9b: live sockets die with the session family. Lease-level:
    /// redeem → live lease, logout → lease fires, outstanding and
    /// fresh tickets fail. Handler-level: the events WS and proxy
    /// and publisher sockets close 4401, the SSE stream ends, and
    /// the PTY child is torn down (a refused PTY dial never spawns).
    #[tokio::test]
    async fn gated_live_ws_and_events_close_on_logout() {
        let _lock = SOCKET_TICKETS_TEST_LOCK.lock().await;
        let now = Arc::new(AtomicU64::new(1_700_000_000));
        socket_tickets().test_reset(socket_test_clock(&now));
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("profiles").join("default");
        std::fs::create_dir_all(&home).expect("home");
        let state = gated_test_state(&home, &now);
        let addr = serve_on_ephemeral(routes().with_state(state.clone())).await;

        // Lease-level subscription plus a live events WS loop.
        let grant = state
            .dashboard_auth()
            .mint(socket_test_identity(), Channel::Browser, None)
            .expect("mint");
        let family = grant.family.clone();
        let subject = format!("d9a-op:{family}");
        let lease_ticket = mint_socket_ticket(&state, &grant).await;
        let ws_ticket = mint_socket_ticket(&state, &grant).await;
        let spare_ticket = mint_socket_ticket(&state, &grant).await;
        let mut query = HashMap::new();
        query.insert("ticket".to_string(), lease_ticket);
        let socket_grant = authenticate_subject(&state, &query).expect("lease ticket redeems");
        assert_eq!(socket_grant.family, Some(family.clone()));
        let mut lease = SocketLease::for_grant(state.dashboard_auth(), &socket_grant);
        assert!(lease.is_live(), "lease live before logout");
        let channel = "d9b-live-ws";
        let (mut subscriber, _resp) = tokio_tungstenite::connect_async(format!(
            "ws://{addr}/api/events?channel={channel}&ticket={ws_ticket}"
        ))
        .await
        .expect("events ws connects");
        bus_publish(&subject, channel, "live-before-logout".to_string());
        let frame = tokio::time::timeout(Duration::from_secs(10), subscriber.next())
            .await
            .expect("live frame in time")
            .expect("live frame present")
            .expect("live frame ok");
        assert!(
            matches!(frame, tungstenite::Message::Text(ref t) if t.contains("live-before-logout")),
            "live payload: {frame:?}"
        );

        state.dashboard_auth().revoke_family(&family);

        assert!(!lease.is_live(), "lease dead after logout");
        tokio::time::timeout(Duration::from_secs(5), lease.wait())
            .await
            .expect("lease fires on logout");
        expect_revoked_close(&mut subscriber, "events ws").await;
        let mut query = HashMap::new();
        query.insert("ticket".to_string(), spare_ticket);
        assert!(
            authenticate_subject(&state, &query).is_none(),
            "outstanding ticket dies with the family"
        );
        let resp = post_ws_ticket(
            State(state.clone()),
            ws_ticket_request(Some(session_verified(&grant))),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // SSE: live event arrives, logout ends the stream.
        let grant = state
            .dashboard_auth()
            .mint(socket_test_identity(), Channel::Browser, None)
            .expect("mint");
        let family = grant.family.clone();
        let subject = format!("d9a-op:{family}");
        let sse_ticket = mint_socket_ticket(&state, &grant).await;
        let channel = "d9b-live-sse";
        let client = reqwest::Client::new();
        let sse = client
            .get(format!(
                "http://{addr}/api/events?channel={channel}&ticket={sse_ticket}"
            ))
            .send()
            .await
            .expect("sse connect");
        assert_eq!(sse.status(), reqwest::StatusCode::OK);
        let mut stream = sse.bytes_stream();
        bus_publish(&subject, channel, "sse-live-payload".to_string());
        let chunk = read_sse_until(&mut stream, "sse-live-payload").await;
        assert!(
            chunk.contains("data: sse-live-payload"),
            "live sse data: {chunk:?}"
        );
        state.dashboard_auth().revoke_family(&family);
        let end = tokio::time::timeout(Duration::from_secs(10), stream.next())
            .await
            .expect("sse ends in time");
        assert!(end.is_none(), "sse stream ends on logout, got {end:?}");

        // PTY: output proves the child runs, logout closes 4401 and
        // the teardown tail kills the child (ticks stop).
        let grant = state
            .dashboard_auth()
            .mint(socket_test_identity(), Channel::Browser, None)
            .expect("mint");
        let family = grant.family.clone();
        let ticks = dir.path().join("d9b-pty-ticks.log");
        let program = (
            "/bin/sh".to_string(),
            vec![
                "-c".to_string(),
                format!(
                    "while true; do echo tick >> '{}'; sleep 0.1; done",
                    ticks.display()
                ),
            ],
        );
        let pty_addr = serve_on_ephemeral(pty_test_router(state.clone(), program)).await;
        let pty_ticket = mint_socket_ticket(&state, &grant).await;
        let (mut pty_client, _resp) = tokio_tungstenite::connect_async(format!(
            "ws://{pty_addr}/api/pty?ticket={pty_ticket}"
        ))
        .await
        .expect("pty connects");
        let started = tokio::time::Instant::now();
        loop {
            let len = std::fs::metadata(&ticks).map(|m| m.len()).unwrap_or(0);
            if len > 0 {
                break;
            }
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "pty child never wrote ticks"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        state.dashboard_auth().revoke_family(&family);
        expect_revoked_close(&mut pty_client, "pty").await;
        tokio::time::sleep(Duration::from_millis(500)).await;
        let len_before = std::fs::metadata(&ticks).map(|m| m.len()).unwrap_or(0);
        assert!(len_before > 0, "child ran before logout");
        tokio::time::sleep(Duration::from_millis(800)).await;
        let len_after = std::fs::metadata(&ticks).map(|m| m.len()).unwrap_or(0);
        assert_eq!(
            len_before, len_after,
            "pty child keeps writing after the logout close"
        );

        // A refused PTY dial never spawns a child.
        let grant = state
            .dashboard_auth()
            .mint(socket_test_identity(), Channel::Browser, None)
            .expect("mint");
        let family = grant.family.clone();
        let marker = dir.path().join("d9b-pty-never-spawned");
        let program = (
            "/bin/sh".to_string(),
            vec![
                "-c".to_string(),
                format!("echo spawned > '{}'; sleep 30", marker.display()),
            ],
        );
        let pty_addr = serve_on_ephemeral(pty_test_router(state.clone(), program)).await;
        let dead_ticket = mint_socket_ticket(&state, &grant).await;
        state.dashboard_auth().revoke_family(&family);
        assert!(
            tokio_tungstenite::connect_async(format!(
                "ws://{pty_addr}/api/pty?ticket={dead_ticket}"
            ))
            .await
            .is_err(),
            "dead family refuses before upgrade"
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(
            !marker.exists(),
            "refused pty dial must never spawn a child"
        );

        // Proxy: echo proves the pump runs, logout closes 4401.
        let upstream_addr =
            serve_on_ephemeral(Router::new().route("/ws", get(echo_ws_handler))).await;
        let upstream_url = format!("ws://{upstream_addr}/ws");
        let proxy_addr = serve_on_ephemeral(
            Router::new()
                .route("/api/ws", get(proxy_test_handler))
                .layer(axum::extract::Extension(upstream_url))
                .with_state(state.clone()),
        )
        .await;
        let grant = state
            .dashboard_auth()
            .mint(socket_test_identity(), Channel::Browser, None)
            .expect("mint");
        let family = grant.family.clone();
        let proxy_ticket = mint_socket_ticket(&state, &grant).await;
        let (mut client, _resp) = tokio_tungstenite::connect_async(format!(
            "ws://{proxy_addr}/api/ws?ticket={proxy_ticket}"
        ))
        .await
        .expect("proxy connects");
        client
            .send(tungstenite::Message::Text("pre-logout-ping".into()))
            .await
            .expect("send ping");
        let echo = tokio::time::timeout(Duration::from_secs(10), client.next())
            .await
            .expect("echo in time")
            .expect("echo present")
            .expect("echo ok");
        assert_eq!(echo, tungstenite::Message::Text("pre-logout-ping".into()));
        state.dashboard_auth().revoke_family(&family);
        expect_revoked_close(&mut client, "proxy").await;

        // Publisher: logout closes 4401.
        let grant = state
            .dashboard_auth()
            .mint(socket_test_identity(), Channel::Browser, None)
            .expect("mint");
        let family = grant.family.clone();
        let pub_ticket = mint_socket_ticket(&state, &grant).await;
        let (mut publisher, _resp) = tokio_tungstenite::connect_async(format!(
            "ws://{addr}/api/pub?channel=d9b-pub&ticket={pub_ticket}"
        ))
        .await
        .expect("publisher connects");
        state.dashboard_auth().revoke_family(&family);
        expect_revoked_close(&mut publisher, "publisher").await;
    }

    /// D9b: socket admission through the REAL dashboard router
    /// (guard included). A mismatched Origin and a wrong Host are
    /// refused before the upgrade; an invalid query passes the
    /// guard and is refused by handler ticket auth; a valid ticket
    /// with the exact Host/Origin upgrades.
    #[tokio::test]
    async fn gated_socket_origin_refuses_before_upgrade() {
        let _lock = SOCKET_TICKETS_TEST_LOCK.lock().await;
        let now = Arc::new(AtomicU64::new(1_700_000_100));
        socket_tickets().test_reset(socket_test_clock(&now));
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "dashboard:\n  public_url: https://dash.example.com\n  basic_auth:\n    username: op\n    password: s3cret!\n",
        )
        .expect("config");
        let auth =
            crate::dashboard_auth::load_with_env(dir.path(), &std::collections::HashMap::new())
                .expect("auth loads");
        assert!(auth.required(), "gated fixture must require auth");
        assert!(auth.origin().is_some(), "gated fixture pins an origin");
        let state: DashboardState =
            Arc::new(RuntimeState::new(4242, dir.path().to_path_buf()).with_dashboard_auth(auth));
        let addr = serve_on_ephemeral(crate::http::dashboard_router(state.clone())).await;
        let host = "dash.example.com";
        let origin = "https://dash.example.com";
        let grant = state
            .dashboard_auth()
            .mint(socket_test_identity(), Channel::Browser, None)
            .expect("mint");

        const WS_KEY: &str = "dGhlIHNhbXBsZSBub25jZQ==";
        let handshake = |path: &str, host: &str, extra: &str| {
            format!(
                "GET {path} HTTP/1.1\r\nHost: {host}\r\n{extra}Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {WS_KEY}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            )
        };
        let upgrade_request = |uri: String| {
            axum::http::Request::builder()
                .uri(uri)
                .header("host", host)
                .header("upgrade", "websocket")
                .header("connection", "Upgrade")
                .header("sec-websocket-key", WS_KEY)
                .header("sec-websocket-version", "13")
        };

        // Mismatched Origin: guard 403 before the upgrade, even
        // with a valid ticket.
        let ticket = mint_socket_ticket(&state, &grant).await;
        let (status, body) = raw_http_exchange(
            &addr,
            &handshake(
                &format!("/api/ws?ticket={ticket}"),
                host,
                "Origin: https://evil.example\r\n",
            ),
        )
        .await;
        assert_eq!(status, 403, "mismatched origin refuses: {body}");
        assert!(body.contains("forbidden"), "guard refusal shape: {body}");
        let bad_origin = upgrade_request(format!("ws://{addr}/api/ws?ticket={ticket}"))
            .header("origin", "https://evil.example")
            .body(())
            .expect("request");
        assert!(
            tokio_tungstenite::connect_async(bad_origin).await.is_err(),
            "mismatched origin never upgrades"
        );

        // Wrong Host: guard 403 before the upgrade.
        let ticket = mint_socket_ticket(&state, &grant).await;
        let (status, body) = raw_http_exchange(
            &addr,
            &handshake(
                &format!("/api/ws?ticket={ticket}"),
                "evil.example",
                &format!("Origin: {origin}\r\n"),
            ),
        )
        .await;
        assert_eq!(status, 403, "wrong host refuses: {body}");
        assert!(body.contains("forbidden"), "guard refusal shape: {body}");

        // Invalid query: passes the guard, refused by handler
        // ticket auth (the chat 401 shape, not the guard's).
        let (status, body) = raw_http_exchange(
            &addr,
            &handshake("/api/ws?ticket=not-a-socket-ticket", host, ""),
        )
        .await;
        assert_eq!(status, 401, "invalid ticket refuses: {body}");
        assert_eq!(
            serde_json::from_str::<Value>(&body).expect("json body"),
            serde_json::json!({"detail": "invalid or missing websocket ticket", "error": "api_error"}),
            "handler refusal shape: {body}"
        );
        let (status, _) = raw_http_exchange(
            &addr,
            &format!(
                "GET /api/events?channel=d9b-x&ticket=garbage HTTP/1.1\r\nHost: {host}\r\n\r\n"
            ),
        )
        .await;
        assert_eq!(status, 401, "invalid events query refuses");

        // The kanban stream stays refused in gated mode: no plan-06
        // task wires its family binding.
        let (status, _) = raw_http_exchange(
            &addr,
            &format!("GET /api/plugins/kanban/events HTTP/1.1\r\nHost: {host}\r\n\r\n"),
        )
        .await;
        assert_eq!(status, 403, "kanban stream stays refused");

        // Positive control: valid ticket plus exact Host/Origin
        // upgrades through the guard.
        let ticket = mint_socket_ticket(&state, &grant).await;
        let good = upgrade_request(format!(
            "ws://{addr}/api/events?channel=d9b-ok&ticket={ticket}"
        ))
        .header("origin", origin)
        .body(())
        .expect("request");
        let (mut client, _resp) = tokio_tungstenite::connect_async(good)
            .await
            .expect("valid socket upgrades through the guard");
        let _ = client.send(tungstenite::Message::Close(None)).await;
        let ticket = mint_socket_ticket(&state, &grant).await;
        let (status, _) = raw_http_exchange(
            &addr,
            &format!("GET /api/events?channel=d9b-ok&ticket={ticket} HTTP/1.1\r\nHost: {host}\r\nOrigin: {origin}\r\n\r\n"),
        )
        .await;
        assert_eq!(status, 200, "valid sse passes the guard");
    }
}
