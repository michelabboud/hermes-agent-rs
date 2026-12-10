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
//! - `GET /api/ws` verifies the `?ticket=` credential (or the loopback
//!   `?token=` the SPA injects ungated), then proxies frames verbatim
//!   to the tui-gateway at `PORT_TUI_WS` (tui-ws component; bare port
//!   or `host:port`). Unset/invalid env is a structured 503 before the
//!   upgrade; an unreachable upstream after upgrade is a JSON error
//!   frame plus close 1011.
//! - `GET /api/pty` spawns the configured TUI command
//!   (`HERMES_TUI_BIN`, else a `hermes` sibling of the current exe,
//!   else `hermes`) with arg `chat` behind a portable-pty. Client
//!   binary/text frames are terminal input; the resize escape
//!   `\x1b[RESIZE:cols;rows]` (and a JSON `{"type":"resize",...}`
//!   frame) is consumed locally. Child output is binary frames.
//!   Spawn/validation failure sends the red ANSI failure line Python
//!   writes (`Chat could not start: ...`) and closes 1011.
//!
//! The legacy 1:1 pump is implemented (socket death kills the child).
//! Python's keep-alive `?attach=` registry, implicit active-session
//! resume replay, `/api/pub`+`/api/events` sidecars, and gated-mode
//! user identity are NOT implemented here; see the package report.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::extract::ws::{
    CloseFrame as AxCloseFrame, Message as AxMessage, WebSocket, WebSocketUpgrade,
};
use axum::http::{StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use futures::{SinkExt, StreamExt};
use hermes_desktop_bridge::ticket::{TicketClaims, TicketError, TicketIssuer, TicketVerifier};
use hermes_desktop_bridge::{Clock, SystemClock};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite;

use crate::dashboard_api::DashboardState;

/// Ticket lifetime, matching Python `ws_tickets.TTL_SECONDS` and the
/// SPA's `getWsTicket` contract.
pub const TICKET_TTL_SECONDS: i64 = 30;

const TICKET_SCOPES: [&str; 2] = ["chat-ws", "pty"];
const LOOPBACK_SUBJECT: &str = "loopback";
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

fn verify_ticket_with<C: Clock>(
    verifier: &TicketVerifier<C>,
    token: &str,
) -> Result<TicketClaims, TicketError> {
    let claims = verifier.verify_with_replay(token)?;
    if !TICKET_SCOPES.iter().any(|s| claims.has_scope(s)) {
        return Err(TicketError::MissingScope {
            scope: TICKET_SCOPES[0].to_string(),
        });
    }
    Ok(claims)
}

/// Production ticket check (single-use via the shared replay guard).
fn verify_ticket(token: &str) -> bool {
    verify_ticket_with(ticket_verifier(), token).is_ok()
}

/// `POST /api/auth/ws-ticket` — SPA shape `{ticket, ttl_seconds}`.
pub async fn post_ws_ticket(State(_state): State<DashboardState>) -> Response {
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

fn parse_query_map(query: &str) -> HashMap<String, String> {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Credential {
    Ticket,
    LoopbackToken,
    Rejected,
}

/// Loopback-ungated daemon (status reports `auth_required: false`):
/// a presented ticket must verify (single-use); when no ticket is
/// presented the SPA's injected `?token=` (possibly empty on this
/// host) is accepted as the loopback credential, mirroring Python's
/// loopback mode. No credential at all is rejected. `?internal=` is
/// rejected: this daemon mints no internal credential (the PTY child
/// attaches to the tui-gateway directly via `HERMES_TUI_GATEWAY_URL`).
fn ws_credential(query: &HashMap<String, String>) -> Credential {
    if let Some(ticket) = query.get("ticket") {
        if verify_ticket(ticket) {
            Credential::Ticket
        } else {
            Credential::Rejected
        }
    } else if query.contains_key("token") {
        Credential::LoopbackToken
    } else {
        Credential::Rejected
    }
}

// ---- /api/ws proxy ---------------------------------------------------------

/// Upstream tui-gateway URL from a `PORT_TUI_WS` value: bare port or
/// `host:port`, endpoint `/ws` (the hermes-tui-gateway router path).
/// `None` when unset/empty/unparseable.
fn upstream_url_from_value(raw: Option<&str>) -> Option<String> {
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
    upstream_url_from_value(std::env::var("PORT_TUI_WS").ok().as_deref())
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
async fn proxy_socket(socket: WebSocket, upstream: String) {
    let (ws_stream, _resp) = match tokio_tungstenite::connect_async(&upstream).await {
        Ok(pair) => pair,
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
    let upstream_to_client = async {
        while let Some(Ok(msg)) = upstream_rx.next().await {
            let is_close = matches!(msg, tungstenite::Message::Close(_));
            let Some(out) = tungstenite_to_ax(msg) else {
                continue;
            };
            if client_tx.send(out).await.is_err() || is_close {
                break;
            }
        }
    };
    tokio::select! {
        _ = client_to_upstream => {}
        _ = upstream_to_client => {}
    }
    let _ = client_tx.send(AxMessage::Close(None)).await;
    let _ = upstream_tx.send(tungstenite::Message::Close(None)).await;
}

async fn ws_with_upstream(uri: Uri, ws: WebSocketUpgrade, upstream: Option<String>) -> Response {
    let query = parse_query_map(uri.query().unwrap_or(""));
    if ws_credential(&query) == Credential::Rejected {
        return err_response(
            StatusCode::UNAUTHORIZED,
            "invalid or missing websocket ticket",
        );
    }
    let Some(upstream) = upstream else {
        return err_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "tui gateway unavailable: PORT_TUI_WS is unset or invalid",
        );
    };
    ws.on_upgrade(move |socket| proxy_socket(socket, upstream))
        .into_response()
}

/// `GET /api/ws` — proxy to the Rust tui-gateway (`PORT_TUI_WS`).
pub async fn get_ws(
    State(_state): State<DashboardState>,
    uri: Uri,
    ws: WebSocketUpgrade,
) -> Response {
    ws_with_upstream(uri, ws, upstream_url()).await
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

/// Configured TUI command: `HERMES_TUI_BIN` (arg `chat`), else a
/// `hermes` sibling of the current exe when it exists, else `hermes`.
fn resolve_tui_command() -> (String, Vec<String>) {
    if let Ok(bin) = std::env::var("HERMES_TUI_BIN") {
        let bin = bin.trim().to_string();
        if !bin.is_empty() {
            return (bin, vec!["chat".to_string()]);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("hermes");
        if sibling.exists() {
            return (sibling.display().to_string(), vec!["chat".to_string()]);
        }
    }
    ("hermes".to_string(), vec!["chat".to_string()])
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
async fn handle_pty_socket(socket: WebSocket, plan: PtyPlan) {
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
        }
    }
    let _ = ws_tx.send(AxMessage::Close(None)).await;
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

/// Resolve query params (`resume`, `profile`, `cwd`) to a spawn plan.
/// `profile` is validated by the owning dashboard helper and scopes
/// the child via `HERMES_HOME` (that profile's own home only).
/// `resume` passes through as `HERMES_TUI_RESUME` verbatim (Python
/// resolves the newest descendant against the profile session DB;
/// this daemon does not open that DB — see package report).
fn pty_plan(
    state: &DashboardState,
    query: &HashMap<String, String>,
    program: (String, Vec<String>),
) -> PtyPlan {
    if bad_value(query, "resume") || bad_value(query, "profile") || bad_value(query, "cwd") {
        return PtyPlan::Fail("invalid chat parameters".to_string());
    }
    let (program, args) = program;
    let mut envs: Vec<(String, String)> = vec![
        ("HERMES_TUI_DASHBOARD".to_string(), "1".to_string()),
        ("HERMES_TUI_DISABLE_MOUSE".to_string(), "1".to_string()),
        ("HERMES_TUI_INLINE".to_string(), "1".to_string()),
        ("COLORTERM".to_string(), "truecolor".to_string()),
    ];
    if let Some(resume) = query.get("resume").filter(|v| !v.is_empty()) {
        envs.push(("HERMES_TUI_RESUME".to_string(), resume.clone()));
    }
    if let Some(profile) = query.get("profile").filter(|v| !v.is_empty()) {
        match crate::dashboard_api::profile_home(state, Some(profile)) {
            Ok(home) => envs.push(("HERMES_HOME".to_string(), home.display().to_string())),
            Err(_resp) => {
                return PtyPlan::Fail(format!("invalid profile `{profile}`"));
            }
        }
    }
    let mut cwd: Option<PathBuf> = None;
    if let Some(raw) = query.get("cwd").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(raw);
        if !path.is_absolute() || !path.is_dir() {
            return PtyPlan::Fail(format!("workspace `{raw}` is not an existing directory"));
        }
        envs.push(("HERMES_TUI_CWD".to_string(), raw.clone()));
        envs.push(("HERMES_CWD".to_string(), raw.clone()));
        cwd = Some(path);
    }
    if let Some(url) = upstream_url() {
        envs.push(("HERMES_TUI_GATEWAY_URL".to_string(), url));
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
    uri: Uri,
    ws: WebSocketUpgrade,
    program: (String, Vec<String>),
) -> Response {
    let query = parse_query_map(uri.query().unwrap_or(""));
    if ws_credential(&query) == Credential::Rejected {
        return err_response(
            StatusCode::UNAUTHORIZED,
            "invalid or missing websocket ticket",
        );
    }
    let plan = pty_plan(&state, &query, program);
    ws.on_upgrade(move |socket| handle_pty_socket(socket, plan))
        .into_response()
}

/// `GET /api/pty` — terminal websocket over the configured TUI command.
pub async fn get_pty(
    State(state): State<DashboardState>,
    uri: Uri,
    ws: WebSocketUpgrade,
) -> Response {
    get_pty_with_program(state, uri, ws, resolve_tui_command()).await
}

/// Chat transport routes (`/api/auth/ws-ticket`, `/api/ws`, `/api/pty`).
pub fn routes() -> Router<DashboardState> {
    Router::new()
        .route("/api/auth/ws-ticket", post(post_ws_ticket))
        .route("/api/ws", get(get_ws))
        .route("/api/pty", get(get_pty))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_desktop_bridge::FakeClock;
    use std::sync::Arc;

    use crate::state::RuntimeState;

    fn test_state(home: &Path) -> DashboardState {
        Arc::new(RuntimeState::new(4242, home.to_path_buf()))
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
        let body = body_json(post_ws_ticket(State(state)).await).await;
        assert_eq!(body["ttl_seconds"], TICKET_TTL_SECONDS);
        let ticket = body["ticket"].as_str().expect("ticket string").to_string();
        assert!(!ticket.is_empty());
        // Production verifier accepts once, then replay-rejects.
        let mut q = HashMap::new();
        q.insert("ticket".to_string(), ticket.clone());
        assert_eq!(ws_credential(&q), Credential::Ticket);
        let mut q2 = HashMap::new();
        q2.insert("ticket".to_string(), ticket);
        assert_eq!(ws_credential(&q2), Credential::Rejected);
    }

    #[test]
    fn credential_rules_never_panic() {
        let mut q: HashMap<String, String> = HashMap::new();
        assert_eq!(ws_credential(&q), Credential::Rejected);
        q.insert("token".to_string(), String::new());
        assert_eq!(ws_credential(&q), Credential::LoopbackToken);
        q.clear();
        q.insert("ticket".to_string(), "garbage.ticket".to_string());
        assert_eq!(ws_credential(&q), Credential::Rejected);
        q.clear();
        q.insert("internal".to_string(), "whatever".to_string());
        assert_eq!(ws_credential(&q), Credential::Rejected);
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
        axum::extract::Extension(upstream): axum::extract::Extension<String>,
        uri: Uri,
        ws: WebSocketUpgrade,
    ) -> Response {
        ws_with_upstream(uri, ws, Some(upstream)).await
    }

    #[tokio::test]
    async fn ws_proxy_echoes_text_and_binary_and_rejects_bad_ticket() {
        let upstream_addr =
            serve_on_ephemeral(Router::new().route("/ws", get(echo_ws_handler))).await;
        let upstream_url = format!("ws://{upstream_addr}/ws");
        let proxy_addr = serve_on_ephemeral(
            Router::new()
                .route("/api/ws", get(proxy_test_handler))
                .layer(axum::extract::Extension(upstream_url)),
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

        // Bad ticket / no credential: handshake refused before upgrade.
        for bad_url in [
            format!("ws://{proxy_addr}/api/ws?ticket=bogus.ticket"),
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
        axum::extract::Extension(program): axum::extract::Extension<(String, Vec<String>)>,
        uri: Uri,
        ws: WebSocketUpgrade,
    ) -> Response {
        get_pty_with_program(state, uri, ws, program).await
    }

    fn pty_test_router(home: &Path, program: (String, Vec<String>)) -> Router {
        Router::new()
            .route("/api/pty", get(pty_test_handler))
            .layer(axum::extract::Extension(program))
            .with_state(test_state(home))
    }

    #[tokio::test]
    async fn pty_handler_streams_child_output_as_binary() {
        let dir = tempfile::tempdir().expect("tempdir");
        let program = (
            "/bin/sh".to_string(),
            vec!["-c".to_string(), "echo pty-ws-marker".to_string()],
        );
        let addr = serve_on_ephemeral(pty_test_router(dir.path(), program)).await;
        let url = format!("ws://{addr}/api/pty?token=test");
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
        let addr = serve_on_ephemeral(pty_test_router(dir.path(), program)).await;
        let url = format!("ws://{addr}/api/pty?token=test");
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

    #[test]
    fn routes_exposes_three_chat_endpoints() {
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
        let addr = serve_on_ephemeral(pty_test_router(dir.path(), program)).await;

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
}
