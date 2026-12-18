//! Kanban live event stream (K27): websocket
//! `GET /api/plugins/kanban/events?board=&since=&ticket=` (or
//! `token=`), the upstream plugin's `stream_events`.
//!
//! Admission runs before the upgrade, in this order:
//!
//! 1. Browser checks: the dashboard guard applies the same
//!    `Origin`/`Sec-Fetch-Site` refusal to this path
//!    (`crate::http::dashboard_guard`), and the handler applies it
//!    again through the chat helper, so a direct handler call and a
//!    routed one agree — 403.
//! 2. Credential, exactly as the chat sockets verify it: a presented
//!    `ticket` must verify (single use) and takes precedence; without
//!    one, `token` must equal the dashboard session token. Anything
//!    else is 401 `invalid or missing websocket ticket`.
//! 3. A malformed `board` slug is 400 with the slug message.
//!
//! After the upgrade the stream **pins** its board: the board is
//! selected once (an explicit slug, else the daemon's active board),
//! opened through the same admitted read as the board GET (which
//! initializes an absent default board), and then held through one
//! read-only connection for the life of the socket. A missing or
//! archived explicit board is accepted and closed 1008 with no data,
//! as upstream does.
//!
//! `since` is the cursor: an integer (negative is 0, so `0` replays
//! all history); absent, blank or not an integer means "from now", the
//! current tail captured before the first wait. Every poll tick
//! (300 ms, one blocking read in flight per socket) re-selects the
//! pinned slug under shared lifecycle access and requires the same
//! board location and the same database file: a board archived,
//! removed or replaced under the same slug is a different cursor
//! domain, so the socket closes 1008 and the client re-snapshots. A
//! page is at most 200 events (`KanbanDb::events_after`) and is sent
//! only when non-empty as `{"events":[Event],"cursor":<last id>}`.
//! A storage failure closes 1011 with a generic reason.
//!
//! Bounds: client data frames are capped small and ignored (control
//! frames are answered by the websocket layer); every outbound frame
//! is at most [`MAX_FRAME_BYTES`] — a page that would exceed it is
//! split into several frames, each carrying its own cursor, and a
//! single event too large on its own is sent with `payload: null` and
//! `payload_truncated: true` (the task drawer still serves the full
//! event). Each send has a timeout; a stalled or vanished client ends
//! the stream and drops the pinned connection. Nothing here logs the
//! query string (it carries the credential), event payloads or card
//! data.

use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use axum::Router;
use axum::extract::State;
use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::Response;
use axum::routing::get;
use hermes_kanban::{KanbanDb, KanbanError, TaskEvent};
use serde_json::{Value, json};
use tokio::time::MissedTickBehavior;

use super::detail;
use super::wire::event_json;
use crate::dashboard_api::{DashboardState, profile_home};
use crate::dashboard_api_chat::{authenticate_subject, parse_query_map, ws_browser_refusal};
use crate::kanban_boards::{
    BoardError, BoardRef, board_lifecycle_lock, normalize_slug, open_board, open_board_snapshot,
    select_board,
};

/// Full path of the event stream.
const EVENTS_PATH: &str = "/api/plugins/kanban/events";
/// Poll cadence (upstream `stream_events` sleeps 300 ms between reads).
const POLL_INTERVAL: Duration = Duration::from_millis(300);
/// Longest one outbound frame may take to send before the client is
/// treated as stalled and the stream ends.
const SEND_TIMEOUT: Duration = Duration::from_secs(10);
/// Largest outbound text frame, in bytes.
const MAX_FRAME_BYTES: usize = 1024 * 1024;
/// Room reserved in a frame for `{"events":[],"cursor":<i64>}`.
const FRAME_OVERHEAD_BYTES: usize = 64;
/// Largest client message or frame accepted. The client sends no data
/// this stream reads, so anything bigger than a close is abuse.
const MAX_CLIENT_MESSAGE_BYTES: usize = 4 * 1024;
/// 401 detail for a missing or invalid ticket/token (chat's wording).
const UNAUTHORIZED_DETAIL: &str = "invalid or missing websocket ticket";
/// Close code: the pinned board is gone, archived or replaced.
const CLOSE_POLICY_VIOLATION: u16 = 1008;
/// Close code: storage failure.
const CLOSE_INTERNAL_ERROR: u16 = 1011;
/// Close reason sent with [`CLOSE_POLICY_VIOLATION`].
const BOARD_UNAVAILABLE_REASON: &str = "board unavailable";
/// Close reason sent with [`CLOSE_INTERNAL_ERROR`].
const STREAM_FAILED_REASON: &str = "kanban stream failed";

/// Streams currently pumping (test seam: disconnect stops the reader).
#[cfg(test)]
static LIVE_PUMPS: AtomicUsize = AtomicUsize::new(0);
/// Poll reads dispatched (test seam: no reads after disconnect).
#[cfg(test)]
static POLLS: AtomicU64 = AtomicU64::new(0);

/// Why a stream ended from the server side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamEnd {
    /// The pinned board is missing, archived or replaced (1008).
    Gone,
    /// Storage failure, a stuck lifecycle holder, or a failed blocking
    /// task (1011).
    Failed,
}

impl StreamEnd {
    fn from_board(error: BoardError) -> Self {
        match error {
            BoardError::Invalid(_) | BoardError::Missing(_) | BoardError::Archived(_) => Self::Gone,
            BoardError::Storage | BoardError::Busy => Self::Failed,
        }
    }

    fn from_storage(error: KanbanError) -> Self {
        eprintln!("hermes-agent dashboard: kanban event stream storage error: {error}");
        Self::Failed
    }

    fn close_frame(self) -> CloseFrame {
        let (code, reason) = match self {
            Self::Gone => (CLOSE_POLICY_VIOLATION, BOARD_UNAVAILABLE_REASON),
            Self::Failed => (CLOSE_INTERNAL_ERROR, STREAM_FAILED_REASON),
        };
        CloseFrame {
            code,
            reason: reason.into(),
        }
    }
}

/// Identity of the database file a stream holds open: device and
/// inode. The pinned connection keeps that inode alive, so a new file
/// at the same path can never carry the same key.
#[cfg(unix)]
type FileKey = (u64, u64);
#[cfg(not(unix))]
type FileKey = ();

/// The board a socket is pinned to, with its read-only connection.
struct Pinned {
    home: PathBuf,
    board: BoardRef,
    file: Option<FileKey>,
    /// Board identity UUID, the replacement check where the platform
    /// has no stable file key.
    #[cfg(not(unix))]
    identity: String,
    db: KanbanDb,
}

/// Parse `since`: negative is 0; blank or not an integer is `None`
/// ("from now").
fn parse_since(raw: &str) -> Option<i64> {
    raw.trim().parse::<i64>().ok().map(|since| since.max(0))
}

/// `GET /api/plugins/kanban/events` (websocket).
async fn stream_events(
    State(state): State<DashboardState>,
    headers: HeaderMap,
    uri: Uri,
    ws: WebSocketUpgrade,
) -> Response {
    if let Some(refusal) = ws_browser_refusal(&headers) {
        return refusal;
    }
    let query = parse_query_map(uri.query().unwrap_or(""));
    if authenticate_subject(&state, &query).is_none() {
        return detail(StatusCode::UNAUTHORIZED, UNAUTHORIZED_DETAIL);
    }
    let board = match query.get("board").map(|raw| normalize_slug(raw)) {
        None | Some(Ok(None)) => None,
        Some(Ok(Some(slug))) => Some(slug),
        Some(Err(message)) => return detail(StatusCode::BAD_REQUEST, message),
    };
    let since = query.get("since").and_then(|raw| parse_since(raw));
    let home = match profile_home(&state, None) {
        Ok(home) => home,
        Err(response) => return response,
    };
    ws.max_message_size(MAX_CLIENT_MESSAGE_BYTES)
        .max_frame_size(MAX_CLIENT_MESSAGE_BYTES)
        .on_upgrade(move |socket| pump(socket, home, board, since))
}

/// Database file key at `path`: `None` when nothing regular is there.
#[cfg(unix)]
fn file_key(path: &Path) -> Result<Option<FileKey>, StreamEnd> {
    use std::os::unix::fs::MetadataExt;
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => Ok(Some((meta.dev(), meta.ino()))),
        Ok(_) => Ok(None),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(StreamEnd::from_board(crate::kanban_boards::storage_io(
            "stat", path, &error,
        ))),
    }
}

/// Without stable inode numbers in std, the key is only "a regular
/// file is present"; [`same_database`] compares identities instead.
#[cfg(not(unix))]
fn file_key(path: &Path) -> Result<Option<FileKey>, StreamEnd> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => Ok(Some(())),
        Ok(_) => Ok(None),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(StreamEnd::from_board(crate::kanban_boards::storage_io(
            "stat", path, &error,
        ))),
    }
}

/// Select, initialize and pin the board, and fix the starting cursor
/// (blocking). Runs under shared lifecycle access, like `board_call`.
fn pin(
    home: PathBuf,
    board: Option<String>,
    since: Option<i64>,
) -> Result<(Pinned, i64), StreamEnd> {
    let mut lifecycle = board_lifecycle_lock(&home).map_err(StreamEnd::from_board)?;
    lifecycle
        .with_shared(|| {
            let selected = select_board(&home, board.as_deref()).map_err(StreamEnd::from_board)?;
            // The board GET's admitted read: creates an absent default
            // board and brings the schema current, which a read-only
            // connection cannot do.
            drop(open_board(&selected).map_err(StreamEnd::from_board)?);
            let before = file_key(&selected.db)?;
            let Some(db) = open_board_snapshot(&selected).map_err(StreamEnd::from_board)? else {
                // Just opened above: its database vanished in between.
                return Err(StreamEnd::Gone);
            };
            let file = file_key(&selected.db)?;
            if file.is_none() || file != before {
                return Err(StreamEnd::Gone);
            }
            #[cfg(not(unix))]
            let identity = db.board_identity().map_err(StreamEnd::from_storage)?;
            let cursor = match since {
                Some(since) => since,
                None => db.latest_event_id().map_err(StreamEnd::from_storage)?,
            };
            Ok((
                Pinned {
                    home: home.clone(),
                    board: selected,
                    file,
                    #[cfg(not(unix))]
                    identity,
                    db,
                },
                cursor,
            ))
        })
        .map_err(StreamEnd::from_board)?
}

/// Whether the pinned database is still the file at the board's path.
#[cfg(unix)]
fn same_database(pinned: &Pinned) -> Result<bool, StreamEnd> {
    Ok(file_key(&pinned.board.db)? == pinned.file)
}

/// Whether the board's database still carries the pinned identity.
#[cfg(not(unix))]
fn same_database(pinned: &Pinned) -> Result<bool, StreamEnd> {
    match open_board_snapshot(&pinned.board).map_err(StreamEnd::from_board)? {
        None => Ok(false),
        Some(db) => Ok(db.board_identity().map_err(StreamEnd::from_storage)? == pinned.identity),
    }
}

/// One poll (blocking): confirm the pinned board is still live and
/// read the next page after `cursor` through the pinned connection.
fn poll(pinned: &Pinned, cursor: i64) -> Result<Vec<TaskEvent>, StreamEnd> {
    let mut lifecycle = board_lifecycle_lock(&pinned.home).map_err(StreamEnd::from_board)?;
    lifecycle
        .with_shared(|| {
            let current = select_board(&pinned.home, Some(&pinned.board.slug))
                .map_err(StreamEnd::from_board)?;
            if current != pinned.board || !same_database(pinned)? {
                return Err(StreamEnd::Gone);
            }
            pinned
                .db
                .events_after(cursor)
                .map_err(StreamEnd::from_storage)
        })
        .map_err(StreamEnd::from_board)?
}

/// Text frames for one page, each at most [`MAX_FRAME_BYTES`] and
/// carrying the last id it holds as its cursor.
fn frames(events: &[TaskEvent]) -> Vec<String> {
    let budget = MAX_FRAME_BYTES - FRAME_OVERHEAD_BYTES;
    let mut out = Vec::new();
    let mut batch: Vec<Value> = Vec::new();
    let mut batch_bytes = 0usize;
    let mut last_id = 0i64;
    for event in events {
        let mut value = event_json(event);
        let mut size = value.to_string().len();
        if size > budget {
            value["payload"] = Value::Null;
            value["payload_truncated"] = Value::Bool(true);
            size = value.to_string().len();
        }
        // One separator byte per element.
        if !batch.is_empty() && batch_bytes + size + 1 > budget {
            out.push(json!({ "events": batch, "cursor": last_id }).to_string());
            batch = Vec::new();
            batch_bytes = 0;
        }
        batch_bytes += size + 1;
        batch.push(value);
        last_id = event.id;
    }
    if !batch.is_empty() {
        out.push(json!({ "events": batch, "cursor": last_id }).to_string());
    }
    out
}

/// Whether a client receive result means the client is gone. Data
/// frames are ignored; pings are answered by the websocket layer.
fn client_gone(incoming: Option<Result<Message, axum::Error>>) -> bool {
    matches!(incoming, None | Some(Err(_)) | Some(Ok(Message::Close(_))))
}

/// Send one message, bounded by [`SEND_TIMEOUT`]. `false` means the
/// client is gone or stalled and the stream must end.
async fn send(socket: &mut WebSocket, message: Message) -> bool {
    matches!(
        tokio::time::timeout(SEND_TIMEOUT, socket.send(message)).await,
        Ok(Ok(()))
    )
}

/// Close the socket for a server-side end. A client that cannot take
/// the close frame is already gone, which is the same outcome.
async fn close(socket: &mut WebSocket, end: StreamEnd) {
    if !send(socket, Message::Close(Some(end.close_frame()))).await {
        eprintln!("hermes-agent dashboard: kanban event stream: close frame not delivered");
    }
}

/// Counts a live pump for the test seam; released on every exit.
#[cfg(test)]
struct LiveGuard;

#[cfg(test)]
impl LiveGuard {
    fn enter() -> Self {
        LIVE_PUMPS.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

#[cfg(test)]
impl Drop for LiveGuard {
    fn drop(&mut self) {
        LIVE_PUMPS.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Drive one upgraded socket: pin, then poll every [`POLL_INTERVAL`]
/// (the first poll runs at once) while racing the client's receive
/// side, so a disconnect ends the stream even mid-read. No lock is
/// held across an await: each poll takes and releases shared
/// lifecycle access inside its blocking task.
async fn pump(mut socket: WebSocket, home: PathBuf, board: Option<String>, since: Option<i64>) {
    #[cfg(test)]
    let _live = LiveGuard::enter();
    let (pinned, mut cursor) =
        match tokio::task::spawn_blocking(move || pin(home, board, since)).await {
            Ok(Ok((pinned, cursor))) => (Arc::new(pinned), cursor),
            Ok(Err(end)) => return close(&mut socket, end).await,
            Err(join_error) => {
                eprintln!("hermes-agent dashboard: kanban event stream pin failed: {join_error}");
                return close(&mut socket, StreamEnd::Failed).await;
            }
        };
    let mut ticker = tokio::time::interval(POLL_INTERVAL);
    ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            incoming = socket.recv() => {
                if client_gone(incoming) {
                    return;
                }
                continue;
            }
            _ = ticker.tick() => {}
        }
        #[cfg(test)]
        POLLS.fetch_add(1, Ordering::SeqCst);
        let read = {
            let pinned = Arc::clone(&pinned);
            tokio::task::spawn_blocking(move || poll(&pinned, cursor))
        };
        tokio::pin!(read);
        // One read in flight: the next tick waits for this one. A
        // client that leaves meanwhile ends the stream at once; the
        // detached read finishes and drops its connection handle.
        let result = loop {
            tokio::select! {
                result = &mut read => break result,
                incoming = socket.recv() => {
                    if client_gone(incoming) {
                        return;
                    }
                }
            }
        };
        let events = match result {
            Ok(Ok(events)) => events,
            Ok(Err(end)) => return close(&mut socket, end).await,
            Err(join_error) => {
                eprintln!("hermes-agent dashboard: kanban event stream poll failed: {join_error}");
                return close(&mut socket, StreamEnd::Failed).await;
            }
        };
        for frame in frames(&events) {
            if !send(&mut socket, Message::Text(frame.into())).await {
                return;
            }
        }
        if let Some(last) = events.last() {
            cursor = last.id;
        }
    }
}

/// The event stream route.
pub fn routes() -> Router<DashboardState> {
    Router::new().route(EVENTS_PATH, get(stream_events))
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use futures::{SinkExt, StreamExt};
    use hermes_kanban::{CreateTask, KanbanDb};
    use serde_json::{Value, json};
    use tokio::net::TcpStream;
    use tokio_tungstenite::tungstenite::{self, Message};
    use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

    use super::{LIVE_PUMPS, POLLS};
    use crate::http::DASHBOARD_TOKEN_COOKIE;
    use crate::state::RuntimeState;

    type Client = WebSocketStream<MaybeTlsStream<TcpStream>>;

    const T0: i64 = 1_700_000_000;
    /// Longest a test waits for a frame that must arrive.
    const ARRIVE: Duration = Duration::from_secs(10);
    /// How long a test watches for a frame that must not arrive
    /// (several 300 ms poll ticks).
    const QUIET: Duration = Duration::from_millis(1200);

    /// Publish named board `slug` under `home` and return its database.
    fn publish(home: &Path, slug: &str) -> PathBuf {
        let dir = home.join("kanban").join("boards").join(slug);
        std::fs::create_dir_all(&dir).expect("board dir");
        std::fs::write(
            dir.join("board.json"),
            json!({ "name": slug, "archived": false }).to_string(),
        )
        .expect("board.json");
        let db = dir.join("kanban.db");
        drop(KanbanDb::open(&db).expect("init board db"));
        db
    }

    fn archive(home: &Path, slug: &str) {
        let path = home
            .join("kanban")
            .join("boards")
            .join(slug)
            .join("board.json");
        std::fs::write(path, json!({ "name": slug, "archived": true }).to_string())
            .expect("archive board.json");
    }

    /// Create one task on `db` and return its id.
    fn seed(db: &Path, title: &str) -> String {
        KanbanDb::open(db)
            .expect("open board")
            .create_task(
                &CreateTask {
                    title: title.to_owned(),
                    ..Default::default()
                },
                T0,
            )
            .expect("create task")
            .id
    }

    fn latest(db: &Path) -> i64 {
        KanbanDb::open(db)
            .expect("open board")
            .latest_event_id()
            .expect("latest event id")
    }

    /// Refused handshake: (HTTP status, body text).
    async fn refused(
        request: impl tungstenite::client::IntoClientRequest + Unpin,
    ) -> (u16, String) {
        match tokio_tungstenite::connect_async(request).await {
            Ok(_) => panic!("handshake must be refused"),
            Err(tungstenite::Error::Http(response)) => (
                response.status().as_u16(),
                String::from_utf8_lossy(response.body().as_deref().unwrap_or_default())
                    .into_owned(),
            ),
            Err(other) => panic!("expected an HTTP refusal, got {other}"),
        }
    }

    async fn connect(url: String) -> Client {
        tokio_tungstenite::connect_async(url)
            .await
            .expect("websocket handshake")
            .0
    }

    /// Next data or close message within `wait`; `None` on silence.
    async fn next_message(client: &mut Client, wait: Duration) -> Option<Message> {
        let deadline = tokio::time::Instant::now() + wait;
        loop {
            let left = deadline.saturating_duration_since(tokio::time::Instant::now());
            match tokio::time::timeout(left, client.next()).await {
                Err(_) => return None,
                Ok(None) => return None,
                Ok(Some(Err(error))) => panic!("websocket error: {error}"),
                Ok(Some(Ok(Message::Ping(_) | Message::Pong(_)))) => continue,
                Ok(Some(Ok(message))) => return Some(message),
            }
        }
    }

    /// Next `{"events","cursor"}` frame within [`ARRIVE`].
    async fn next_page(client: &mut Client) -> Value {
        match next_message(client, ARRIVE).await {
            Some(Message::Text(text)) => serde_json::from_str(text.as_str()).expect("frame json"),
            other => panic!("expected an event frame, got {other:?}"),
        }
    }

    async fn expect_quiet(client: &mut Client) {
        if let Some(message) = next_message(client, QUIET).await {
            panic!("expected no frame, got {message:?}");
        }
    }

    async fn expect_close(client: &mut Client, code: u16) {
        match next_message(client, ARRIVE).await {
            Some(Message::Close(Some(frame))) => assert_eq!(u16::from(frame.code), code),
            other => panic!("expected close {code}, got {other:?}"),
        }
    }

    fn page_ids(page: &Value) -> Vec<i64> {
        let ids: Vec<i64> = page["events"]
            .as_array()
            .expect("events array")
            .iter()
            .map(|event| event["id"].as_i64().expect("event id"))
            .collect();
        assert!(!ids.is_empty(), "a frame is only sent when events exist");
        assert_eq!(
            page["cursor"].as_i64(),
            ids.last().copied(),
            "cursor is the last id of the page"
        );
        ids
    }

    async fn wait_for_live_pumps(target: usize) {
        let deadline = tokio::time::Instant::now() + ARRIVE;
        while LIVE_PUMPS.load(Ordering::SeqCst) != target {
            assert!(
                tokio::time::Instant::now() < deadline,
                "live pumps stayed at {} (want {target})",
                LIVE_PUMPS.load(Ordering::SeqCst)
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    fn event(id: i64, payload_bytes: usize) -> hermes_kanban::TaskEvent {
        hermes_kanban::TaskEvent {
            id,
            task_id: format!("t{id}"),
            run_id: None,
            kind: "commented".to_owned(),
            payload: Some(json!({ "body": "x".repeat(payload_bytes) }).to_string()),
            created_at: T0,
        }
    }

    /// A page bigger than one frame splits into frames that each stay
    /// under the cap and carry their own last id as cursor, losing no
    /// event; a single event over the cap alone keeps its identity but
    /// drops its payload, flagged.
    #[test]
    fn frames_stay_bounded_and_cursor_each_split() {
        let quarter = super::MAX_FRAME_BYTES / 4;
        let events: Vec<_> = (1..=6).map(|id| event(id, quarter)).collect();
        let frames = super::frames(&events);
        assert!(frames.len() >= 2, "split into {} frames", frames.len());
        let mut ids = Vec::new();
        for frame in &frames {
            assert!(
                frame.len() <= super::MAX_FRAME_BYTES,
                "frame {} bytes",
                frame.len()
            );
            let page: Value = serde_json::from_str(frame).expect("frame json");
            ids.extend(page_ids(&page));
        }
        assert_eq!(ids, (1..=6).collect::<Vec<_>>());

        let huge = super::frames(&[event(7, super::MAX_FRAME_BYTES * 2)]);
        assert_eq!(huge.len(), 1);
        let page: Value = serde_json::from_str(&huge[0]).expect("frame json");
        assert_eq!(page["cursor"], 7);
        assert_eq!(page["events"][0]["payload"], Value::Null);
        assert_eq!(page["events"][0]["payload_truncated"], true);
        assert!(super::frames(&[]).is_empty(), "no frame for an empty page");
    }

    #[test]
    fn since_parses_integers_and_floors_negatives() {
        assert_eq!(super::parse_since("0"), Some(0));
        assert_eq!(super::parse_since(" 42 "), Some(42));
        assert_eq!(super::parse_since("-9"), Some(0));
        assert_eq!(super::parse_since(""), None);
        assert_eq!(super::parse_since("  "), None);
        assert_eq!(super::parse_since("abc"), None);
        assert_eq!(super::parse_since("1.5"), None);
    }

    /// K27: the live event stream authenticates before the upgrade,
    /// pages replay at 200 with an advancing cursor, tails from the
    /// head without `since`, pins its board (no cross-board frames,
    /// archive and replacement close 1008) and stops reading once
    /// the client is gone.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn kanban_ws_auth_replay_pin_and_disconnect() {
        let dir = tempfile::tempdir().expect("tempdir home");
        let home = dir.path().to_path_buf();
        let state = Arc::new(RuntimeState::new(31337, home.clone()));
        let token = state.dashboard_session_token().to_owned();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let app = crate::http::dashboard_router(state.clone());
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let ws = |query: &str| format!("ws://{addr}/api/plugins/kanban/events?{query}");
        let upgrade = |uri: String| {
            axum::http::Request::builder()
                .uri(uri)
                .header("host", addr.to_string())
                .header("upgrade", "websocket")
                .header("connection", "Upgrade")
                .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==")
                .header("sec-websocket-version", "13")
        };

        let alpha = publish(&home, "alpha");
        let beta = publish(&home, "beta");
        let gamma = publish(&home, "gamma");
        for n in 0..205 {
            seed(&alpha, &format!("alpha {n}"));
        }
        let alpha_total = latest(&alpha);
        assert!(alpha_total > 200, "seeded {alpha_total} events");

        // (1) Admission. Tokenless, a wrong token and a forged ticket
        // are 401 before any upgrade; a malformed board is 400.
        for query in ["board=alpha", "token=wrong", "ticket=forged.ticket"] {
            let (status, body) = refused(ws(query)).await;
            assert_eq!(status, 401, "{query}");
            assert!(
                body.contains("invalid or missing websocket ticket"),
                "{query}: {body}"
            );
        }
        let (status, _) = refused(ws(&format!("token={token}&board=Bad%20Slug!"))).await;
        assert_eq!(status, 400, "malformed board");
        // Browser checks refuse even a valid credential.
        let cross_origin = upgrade(ws(&format!("token={token}&board=alpha")))
            .header("origin", "http://evil.example")
            .body(())
            .expect("request");
        assert_eq!(refused(cross_origin).await.0, 403, "cross-origin");
        let same_site = upgrade(ws(&format!("token={token}&board=alpha")))
            .header("sec-fetch-site", "same-site")
            .body(())
            .expect("request");
        assert_eq!(refused(same_site).await.0, 403, "same-site");
        // An unknown explicit board is accepted, then closed 1008
        // without any data frame.
        let mut client = connect(ws(&format!("token={token}&board=nosuch&since=0"))).await;
        expect_close(&mut client, 1008).await;

        // (2)+(3) A cookie-minted ticket replays from since=0: the
        // first page holds exactly 200 events.
        let minted: Value = reqwest::Client::new()
            .post(format!("http://{addr}/api/auth/ws-ticket"))
            .header("cookie", format!("{DASHBOARD_TOKEN_COOKIE}={token}"))
            .send()
            .await
            .expect("mint transport")
            .json()
            .await
            .expect("mint json");
        let ticket = minted["ticket"].as_str().expect("ticket").to_owned();
        let mut ticketed = connect(ws(&format!("ticket={ticket}&board=alpha&since=0"))).await;
        let first = next_page(&mut ticketed).await;
        let first_ids = page_ids(&first);
        assert_eq!(first_ids.len(), 200, "replay page size");
        drop(ticketed);
        // A ticket is single-use.
        assert_eq!(
            refused(ws(&format!("ticket={ticket}&board=alpha"))).await.0,
            401,
            "replayed ticket"
        );

        // The query token replays everything, ascending, without a
        // duplicate; a negative since is 0.
        let mut tokened = connect(ws(&format!("token={token}&board=alpha&since=-5"))).await;
        let mut seen: Vec<i64> = Vec::new();
        while seen.last().copied().unwrap_or(0) < alpha_total {
            let ids = page_ids(&next_page(&mut tokened).await);
            assert!(ids.len() <= 200, "bounded page");
            seen.extend(ids);
        }
        assert_eq!(
            seen,
            (1..=alpha_total).collect::<Vec<_>>(),
            "full ordered replay"
        );
        expect_quiet(&mut tokened).await;
        drop(tokened);

        // (4) No since: no history, but a later event arrives. The
        // stream is pinned to alpha: beta's events never cross.
        let mut tail = connect(ws(&format!("token={token}&board=alpha"))).await;
        let mut tail_ws = connect(ws(&format!("token={token}&board=alpha&since="))).await;
        expect_quiet(&mut tail).await;
        expect_quiet(&mut tail_ws).await;
        let beta_task = seed(&beta, "beta only");
        expect_quiet(&mut tail).await;
        let alpha_task = seed(&alpha, "alpha later");
        for client in [&mut tail, &mut tail_ws] {
            let page = next_page(client).await;
            assert!(page_ids(&page).iter().all(|id| *id > alpha_total));
            for event in page["events"].as_array().expect("events") {
                assert_eq!(event["task_id"], alpha_task.as_str());
                assert_ne!(event["task_id"], beta_task.as_str());
            }
        }

        // Absent default board, no selector: initialized, then a
        // later event on it arrives.
        assert!(!home.join("kanban.db").exists());
        let mut default = connect(ws(&format!("token={token}&since=0"))).await;
        expect_quiet(&mut default).await;
        assert!(home.join("kanban.db").exists(), "default board initialized");
        let default_task = seed(&home.join("kanban.db"), "default later");
        let page = next_page(&mut default).await;
        page_ids(&page);
        assert_eq!(page["events"][0]["task_id"], default_task.as_str());

        // (5) Archive closes the pinned stream 1008...
        archive(&home, "alpha");
        expect_close(&mut tail, 1008).await;
        expect_close(&mut tail_ws, 1008).await;
        // ...and so does replacing the board database under the same slug.
        let mut pinned = connect(ws(&format!("token={token}&board=gamma"))).await;
        expect_quiet(&mut pinned).await;
        let fresh_dir = home.join("fresh");
        std::fs::create_dir_all(&fresh_dir).expect("fresh dir");
        let fresh = fresh_dir.join("kanban.db");
        seed(&fresh, "replacement");
        std::fs::rename(&fresh, &gamma).expect("replace gamma database");
        expect_close(&mut pinned, 1008).await;

        // Client disconnect stops the reader: only the default stream
        // is left; once it closes no further polls run.
        wait_for_live_pumps(1).await;
        let _ = default.send(Message::Close(None)).await;
        drop(default);
        wait_for_live_pumps(0).await;
        let polls = POLLS.load(Ordering::SeqCst);
        assert!(polls > 0, "polls were counted");
        tokio::time::sleep(QUIET).await;
        assert_eq!(
            POLLS.load(Ordering::SeqCst),
            polls,
            "no polls after disconnect"
        );
    }
}
