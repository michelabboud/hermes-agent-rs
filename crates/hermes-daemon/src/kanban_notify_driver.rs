//! Kanban home-channel delivery through the gateway (K19b).
//!
//! The dashboard's home subscriptions (K19) create `notify` rows in
//! `kanban_notify_subs`, each stamped with the serving notifier profile
//! and a cursor (`last_event_id`). [`deliver_kanban_home_events`] is one
//! delivery pass over every live board of the serving profile: it reads
//! the undelivered events of that profile's rows, renders the event
//! kinds operators care about, sends each one through the gateway
//! adapter that serves the row's platform, and moves the row's cursor
//! by compare-and-swap. The supervisor (`Supervisor::run`) calls it on a
//! paced cadence with its own adapter instances.
//!
//! # Delivery contract
//!
//! - **At least once.** A cursor moves past a rendered event only after
//!   the adapter returned a receipt, and past an ignored kind without a
//!   send. A crash between the receipt and the cursor update re-sends
//!   that one event on the next pass; nothing is ever skipped.
//! - **Per-target order and stop.** Events of one target (one row) go
//!   oldest first. A failed, timed-out or refused send stops that
//!   target for this pass — later events wait behind it — and other
//!   targets carry on. The next pass retries.
//! - **Never misrouted.** The destination is exactly the row's
//!   `(platform, chat_id, thread_id)`, and it is sent only when (a) the
//!   serving profile's own open adapter for that platform is present,
//!   (b) the destination is still the profile's configured home for that
//!   platform (`configured_home_channels`, re-read before every send),
//!   and (c) the row still exists, still belongs to this profile and
//!   still sits at the expected cursor. A threaded row goes through
//!   [`PlatformAdapter::send_to`] with the thread in the route; an
//!   adapter without a thread-aware `send_to` refuses it by name and the
//!   row stays pending — it is never sent to the parent chat, and the
//!   row is never rewritten or dropped. A platform with no open adapter
//!   stays pending the same way.
//! - **Bounded.** Every send has a timeout, a pass sends at most
//!   [`KANBAN_NOTIFY_MAX_SENDS_PER_PASS`] messages, and reads are paged
//!   ([`KANBAN_NOTIFY_PAGE_SIZE`] rows, at most
//!   [`KANBAN_NOTIFY_MAX_PAGES_PER_BOARD`] pages per board). Paging is
//!   grouped by target, and a stopped target is skipped with one keyset
//!   jump, so a long-offline platform's backlog cannot starve the
//!   others.
//!
//! # Boards and locks
//!
//! One board is pinned at a time: under the profile's shared lifecycle
//! lock the board is re-selected (it must still be published,
//! unarchived and at the same location; a default board whose database
//! does not exist is skipped and never created), the database is opened
//! without creating it, and the board's notifier lock file
//! `<db>.notify.lock` is opened without following symlinks. The
//! lifecycle lock is released before any await; the notifier lock — a
//! non-blocking exclusive `flock`, independent of the dispatch lock — is
//! then held across the board's read, send and settle, so two notifiers
//! on this host never deliver the same board at once. A held lock skips
//! the board for this pass.
//!
//! # Rendering
//!
//! The formatters are authored here to the K19b contract — the upstream
//! Python `_EVENT_FORMATTERS` are not in this tree to copy — for the
//! kinds `completed`, `blocked`, `gave_up`, `crashed`, `timed_out`,
//! `status`, `review_requested`, `changes_requested` and
//! `block_loop_detected`; every other kind is ignored (the cursor moves
//! past it without a send). Strings are read by translation key from
//! [`template`]; the Rust daemon has no translation catalog yet, so the
//! keyed English source strings live in this module. Free text from
//! the event (summary, reason, error), the task title and the status
//! are sanitized: credential-shaped assignments are redacted by the
//! in-tree output redactor, only the first line is kept, control and
//! bidirectional-override characters are removed, whitespace is
//! collapsed and each field is truncated with an ellipsis. The whole
//! message is then fitted to the adapter's text limit.

use std::collections::HashMap;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use hermes_gateway::{AdapterError, Kind, Limits, OutboundMessage, PlatformAdapter, Route};
use hermes_kanban::notify::HOME_DELIVERY_MODE;
use hermes_kanban::{KanbanDb, NotifySub, TaskEvent};
use serde_json::Value;

use crate::dashboard_api::serving_profile_name;
use crate::dashboard_api_kanban::home::configured_home_channels;
use crate::kanban_boards::{
    BoardError, BoardRef, DEFAULT_BOARD, Entry, board_for_slug, board_lifecycle_lock,
    check_sidecars, discover_boards, entry, open_lock_file, storage,
};

/// Cadence of the supervisor's delivery passes, in seconds.
pub const KANBAN_NOTIFY_INTERVAL_SECS: u64 = 15;
/// Bound on one adapter send, in seconds. An expired send is a failed
/// send: the cursor stays and the event is retried next pass (the
/// provider may still have delivered it — at-least-once).
pub const KANBAN_NOTIFY_SEND_TIMEOUT_SECS: u64 = 15;
/// Rows per read page (the K19b batch size).
pub const KANBAN_NOTIFY_PAGE_SIZE: usize = 100;
/// Pages read per board per pass. With grouped paging a stopped target
/// costs at most one page, so this bounds the read work per board
/// without starving targets behind a backlog.
pub const KANBAN_NOTIFY_MAX_PAGES_PER_BOARD: usize = 64;
/// Messages sent per pass, across every board.
pub const KANBAN_NOTIFY_MAX_SENDS_PER_PASS: usize = 100;
/// Notifier lock file suffix beside a board database (the dispatch
/// lock's sibling: `<db>.notify.lock`).
pub const KANBAN_NOTIFY_LOCK_SUFFIX: &str = ".notify.lock";

/// Longest rendered task title, in characters.
const TITLE_LIMIT: usize = 120;
/// Longest rendered summary, reason or error, in characters.
const DETAIL_LIMIT: usize = 200;
/// Longest rendered status word, in characters.
const STATUS_LIMIT: usize = 32;
/// Longest whole message, in characters, before the adapter's own
/// limit applies.
const MESSAGE_LIMIT: usize = 1_000;
/// The truncation marker.
const ELLIPSIS: char = '\u{2026}';
/// Log line prefix.
const LOG_PREFIX: &str = "hermes-agent gateway: kanban notify";

/// Counters of one delivery pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HomeDeliveryReport {
    /// Boards pinned and read.
    pub boards: usize,
    /// Boards skipped: notifier lock held elsewhere, board changed, or
    /// a storage failure (logged).
    pub boards_skipped: usize,
    /// Notifications delivered (receipt returned, cursor advanced).
    pub sent: usize,
    /// Events of kinds without a formatter, passed over without a send.
    pub ignored: usize,
    /// Sends that failed or timed out (retried next pass).
    pub failed: usize,
    /// Targets left pending this pass because they cannot be served:
    /// no open adapter, not the configured home, or a route (thread) the
    /// adapter refuses.
    pub deferred: usize,
    /// Targets whose row changed under the pass (removed, re-owned or
    /// advanced by another notifier); re-read next pass.
    pub lost: usize,
}

/// The notifier lock path for one board database.
pub fn notify_lock_path(db_path: &Path) -> PathBuf {
    let file_name = db_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "kanban.db".to_owned());
    db_path.with_file_name(format!("{file_name}{KANBAN_NOTIFY_LOCK_SUFFIX}"))
}

/// One delivery pass over every live board of the serving profile at
/// `home`, through `adapters` — the serving process's own open adapter
/// instances. Module docs give the contract. Failures are logged and
/// counted, never raised: a pass that cannot read a board leaves every
/// cursor where it was.
pub async fn deliver_kanban_home_events(
    home: &Path,
    adapters: &[&dyn PlatformAdapter],
) -> HomeDeliveryReport {
    deliver_with_timeout(
        home,
        adapters,
        Duration::from_secs(KANBAN_NOTIFY_SEND_TIMEOUT_SECS),
    )
    .await
}

/// [`deliver_kanban_home_events`] with an explicit per-send bound.
pub(crate) async fn deliver_with_timeout(
    home: &Path,
    adapters: &[&dyn PlatformAdapter],
    send_timeout: Duration,
) -> HomeDeliveryReport {
    let mut report = HomeDeliveryReport::default();
    let profile = serving_profile_name(None);
    let listing_home = home.to_path_buf();
    let boards = match blocking(move || live_boards(&listing_home)).await {
        Ok(Ok(boards)) => boards,
        Ok(Err(error)) => {
            eprintln!("{LOG_PREFIX}: cannot list boards: {error}");
            return report;
        }
        Err(error) => {
            eprintln!("{LOG_PREFIX}: board listing task failed: {error}");
            return report;
        }
    };
    let mut pass = Pass {
        home: home.to_path_buf(),
        profile,
        adapters,
        send_timeout,
        sends_left: KANBAN_NOTIFY_MAX_SENDS_PER_PASS,
    };
    for board in boards {
        if pass.sends_left == 0 {
            break;
        }
        pass.deliver_board(&board, &mut report).await;
    }
    report
}

/// Run blocking file and database work off the async runtime.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, tokio::task::JoinError> {
    tokio::task::spawn_blocking(work).await
}

/// The live boards of one profile home: the default board when its
/// database exists (never created here), then every published,
/// unarchived named board.
fn live_boards(home: &Path) -> Result<Vec<BoardRef>, BoardError> {
    let mut live = Vec::new();
    for board in discover_boards(home, false)? {
        if board.slug == DEFAULT_BOARD && entry(&board.db)? == Entry::Absent {
            continue;
        }
        live.push(board);
    }
    Ok(live)
}

/// Pin `board` under the profile's shared lifecycle lock: re-select it,
/// require an existing regular database, open the notifier lock file
/// and the database. `Ok(None)` when the board went away or moved.
fn pin_board(board: &BoardRef) -> Result<Option<(std::fs::File, KanbanDb)>, BoardError> {
    let mut lifecycle = board_lifecycle_lock(&board.home)?;
    lifecycle.with_shared(|| {
        let current = match board_for_slug(&board.home, &board.slug) {
            Ok(current) => current,
            Err(BoardError::Missing(_) | BoardError::Archived(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        if current != *board {
            return Ok(None);
        }
        match entry(&board.db)? {
            Entry::File => {}
            Entry::Absent => return Ok(None),
            Entry::Dir | Entry::Other => {
                return Err(storage("board database is not a regular file", &board.db));
            }
        }
        check_sidecars(&board.db)?;
        let lock = open_lock_file(&notify_lock_path(&board.db))?;
        let db = KanbanDb::open_existing(&board.db).map_err(|error| {
            eprintln!("{LOG_PREFIX}: cannot open board '{}': {error}", board.slug);
            BoardError::Storage
        })?;
        match entry(&board.db)? {
            Entry::File => Ok(Some((lock, db))),
            _ => Err(storage("board database changed during open", &board.db)),
        }
    })?
}

/// The primary key of one subscription row.
type TargetKey = (String, String, String, String);

fn target_key(sub: &NotifySub) -> TargetKey {
    (
        sub.task_id.clone(),
        sub.platform.clone(),
        sub.chat_id.clone(),
        sub.thread_id.clone(),
    )
}

/// Progress of one target within a pass.
struct TargetState {
    /// The row as first read this pass (key and owner for the CAS).
    sub: NotifySub,
    /// The row's stored cursor, as this pass last wrote or read it.
    cursor: i64,
    /// Highest event id the cursor may move to without a send (ignored
    /// kinds); flushed together with the next settle.
    ready: i64,
    /// No more events of this target are handled this pass.
    stopped: bool,
    /// The task title, loaded once per target.
    title: Option<String>,
}

impl TargetState {
    fn new(sub: &NotifySub) -> Self {
        Self {
            sub: sub.clone(),
            cursor: sub.last_event_id,
            ready: sub.last_event_id,
            stopped: false,
            title: None,
        }
    }
}

/// Why one send did not happen or did not succeed.
enum SendOutcome {
    /// The adapter returned a receipt.
    Delivered,
    /// The target cannot be served now; it stays pending.
    Deferred,
    /// The send failed or timed out; retried next pass.
    Failed,
    /// The row changed under the pass.
    Lost,
}

/// Per-pass context.
struct Pass<'a> {
    home: PathBuf,
    profile: String,
    adapters: &'a [&'a dyn PlatformAdapter],
    send_timeout: Duration,
    sends_left: usize,
}

impl Pass<'_> {
    async fn deliver_board(&mut self, board: &BoardRef, report: &mut HomeDeliveryReport) {
        let pin_ref = board.clone();
        let pinned = match blocking(move || pin_board(&pin_ref)).await {
            Ok(Ok(Some(pinned))) => pinned,
            Ok(Ok(None)) => {
                report.boards_skipped += 1;
                return;
            }
            Ok(Err(error)) => {
                eprintln!(
                    "{LOG_PREFIX}: board '{}' not delivered: {error}",
                    board.slug
                );
                report.boards_skipped += 1;
                return;
            }
            Err(error) => {
                eprintln!(
                    "{LOG_PREFIX}: board '{}' pin task failed: {error}",
                    board.slug
                );
                report.boards_skipped += 1;
                return;
            }
        };
        let (lock_file, db) = pinned;
        let db = Arc::new(db);
        let mut lock = fd_lock::RwLock::new(lock_file);
        let _guard = match lock.try_write() {
            Ok(guard) => guard,
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                report.boards_skipped += 1;
                return;
            }
            Err(error) => {
                eprintln!(
                    "{LOG_PREFIX}: board '{}' notifier lock failed: {error}",
                    board.slug
                );
                report.boards_skipped += 1;
                return;
            }
        };
        report.boards += 1;

        let mut targets: HashMap<TargetKey, TargetState> = HashMap::new();
        let mut after: Option<(NotifySub, i64)> = None;
        'pages: for _ in 0..KANBAN_NOTIFY_MAX_PAGES_PER_BOARD {
            let read_db = Arc::clone(&db);
            let profile = self.profile.clone();
            let cursor = after.clone();
            let page = match blocking(move || {
                read_db.pending_home_events_page(
                    &profile,
                    cursor.as_ref().map(|(sub, id)| (sub, *id)),
                    KANBAN_NOTIFY_PAGE_SIZE,
                )
            })
            .await
            {
                Ok(Ok(page)) => page,
                Ok(Err(error)) => {
                    eprintln!("{LOG_PREFIX}: board '{}' read failed: {error}", board.slug);
                    break;
                }
                Err(error) => {
                    eprintln!(
                        "{LOG_PREFIX}: board '{}' read task failed: {error}",
                        board.slug
                    );
                    break;
                }
            };
            let full = page.len() == KANBAN_NOTIFY_PAGE_SIZE;
            for (sub, event) in page {
                let key = target_key(&sub);
                after = Some((sub.clone(), event.id));
                let state = targets.entry(key).or_insert_with(|| TargetState::new(&sub));
                if state.stopped {
                    continue;
                }
                if !is_rendered_kind(&event.kind) {
                    state.ready = event.id;
                    report.ignored += 1;
                    continue;
                }
                if self.sends_left == 0 {
                    break 'pages;
                }
                match self.send_event(board, &db, &sub, &event, state).await {
                    SendOutcome::Delivered => {
                        self.sends_left -= 1;
                        match settle(&db, &sub, state.cursor, event.id).await {
                            Ok(true) => {
                                state.cursor = event.id;
                                state.ready = event.id;
                                report.sent += 1;
                            }
                            Ok(false) => {
                                eprintln!(
                                    "{LOG_PREFIX}: board '{}' task {} on {}: delivered event {} \
                                     but the subscription changed meanwhile; not advanced",
                                    board.slug, sub.task_id, sub.platform, event.id
                                );
                                report.sent += 1;
                                report.lost += 1;
                                state.stopped = true;
                            }
                            Err(error) => {
                                eprintln!(
                                    "{LOG_PREFIX}: board '{}' task {} on {}: delivered event {} \
                                     but the cursor update failed ({error}); it may be sent again",
                                    board.slug, sub.task_id, sub.platform, event.id
                                );
                                report.sent += 1;
                                state.stopped = true;
                            }
                        }
                    }
                    SendOutcome::Deferred => {
                        report.deferred += 1;
                        self.stop_target(board, &db, &sub, state, report).await;
                    }
                    SendOutcome::Failed => {
                        self.sends_left -= 1;
                        report.failed += 1;
                        self.stop_target(board, &db, &sub, state, report).await;
                    }
                    SendOutcome::Lost => {
                        report.lost += 1;
                        state.stopped = true;
                    }
                }
            }
            if !full {
                break;
            }
            // A stopped target at the page edge: jump past its backlog.
            if let Some((sub, _)) = &after
                && targets.get(&target_key(sub)).is_some_and(|s| s.stopped)
            {
                after = Some((sub.clone(), i64::MAX));
            }
        }

        // Settle the ignored-only progress of every target still open.
        for state in targets.values_mut() {
            if state.stopped || state.ready <= state.cursor {
                continue;
            }
            let sub = &state.sub;
            match settle(&db, sub, state.cursor, state.ready).await {
                Ok(true) => state.cursor = state.ready,
                Ok(false) => report.lost += 1,
                Err(error) => eprintln!(
                    "{LOG_PREFIX}: board '{}' task {} on {}: cursor update failed: {error}",
                    board.slug, sub.task_id, sub.platform
                ),
            }
        }
    }

    /// Stop a target for this pass, first settling the ignored events it
    /// already passed so they never hold its cursor back.
    async fn stop_target(
        &self,
        board: &BoardRef,
        db: &Arc<KanbanDb>,
        sub: &NotifySub,
        state: &mut TargetState,
        report: &mut HomeDeliveryReport,
    ) {
        state.stopped = true;
        if state.ready <= state.cursor {
            return;
        }
        match settle(db, sub, state.cursor, state.ready).await {
            Ok(true) => state.cursor = state.ready,
            Ok(false) => report.lost += 1,
            Err(error) => eprintln!(
                "{LOG_PREFIX}: board '{}' task {} on {}: cursor update failed: {error}",
                board.slug, sub.task_id, sub.platform
            ),
        }
    }

    /// Recheck routing, render, and send one event to its target.
    async fn send_event(
        &self,
        board: &BoardRef,
        db: &Arc<KanbanDb>,
        sub: &NotifySub,
        event: &TaskEvent,
        state: &mut TargetState,
    ) -> SendOutcome {
        let Some(adapter) = self
            .adapters
            .iter()
            .copied()
            .find(|adapter| adapter.platform() == sub.platform)
        else {
            return SendOutcome::Deferred;
        };

        let home = self.home.clone();
        let check_db = Arc::clone(db);
        let key = target_key(sub);
        let profile = self.profile.clone();
        let expected = state.cursor;
        let want_title = state.title.is_none();
        let checked = blocking(move || -> Result<Routing, String> {
            let configured = configured_home_channels(&home)
                .into_iter()
                .any(|h| h.platform == key.1 && h.chat_id == key.2 && h.thread_id == key.3);
            if !configured {
                return Ok(Routing::NotConfigured);
            }
            let rows = check_db
                .list_notify_subs(Some(&key.0))
                .map_err(|e| e.to_string())?;
            let current = rows.into_iter().find(|row| {
                row.platform == key.1 && row.chat_id == key.2 && row.thread_id == key.3
            });
            let Some(row) = current else {
                return Ok(Routing::Changed);
            };
            if row.notifier_profile.as_deref() != Some(profile.as_str())
                || row.delivery_mode != HOME_DELIVERY_MODE
                || row.last_event_id != expected
            {
                return Ok(Routing::Changed);
            }
            let title = if want_title {
                check_db
                    .get_task(&key.0)
                    .map_err(|e| e.to_string())?
                    .map(|task| task.title)
            } else {
                None
            };
            Ok(Routing::Ready { title })
        })
        .await;
        match checked {
            Ok(Ok(Routing::Ready { title })) => {
                if want_title {
                    state.title = Some(title.unwrap_or_default());
                }
            }
            Ok(Ok(Routing::NotConfigured)) => return SendOutcome::Deferred,
            Ok(Ok(Routing::Changed)) => return SendOutcome::Lost,
            Ok(Err(error)) => {
                eprintln!(
                    "{LOG_PREFIX}: board '{}' task {} on {}: routing check failed: {error}",
                    board.slug, sub.task_id, sub.platform
                );
                return SendOutcome::Failed;
            }
            Err(error) => {
                eprintln!(
                    "{LOG_PREFIX}: board '{}' task {} on {}: routing check task failed: {error}",
                    board.slug, sub.task_id, sub.platform
                );
                return SendOutcome::Failed;
            }
        }

        let title = state.title.as_deref().unwrap_or_default();
        let Some(text) = render_event(event, title) else {
            // Unreachable for a rendered kind; treat as ignored-safe
            // deferral rather than sending an empty message.
            return SendOutcome::Deferred;
        };
        let text = fit_to_limits(&text, &adapter.limits());
        let route = Route {
            chat: sub.chat_id.clone(),
            kind: route_kind(sub),
            thread: (!sub.thread_id.is_empty()).then(|| sub.thread_id.clone()),
            scope: None,
        };
        let msg = OutboundMessage {
            chat_id: sub.chat_id.clone(),
            text,
            reply_to: None,
        };
        match tokio::time::timeout(self.send_timeout, adapter.send_to(&route, &msg)).await {
            Ok(Ok(_receipt)) => SendOutcome::Delivered,
            Ok(Err(AdapterError::Unsupported { .. })) => SendOutcome::Deferred,
            Ok(Err(error)) => {
                eprintln!(
                    "{LOG_PREFIX}: board '{}' task {} event {} on {}: send failed: {error}",
                    board.slug, sub.task_id, event.id, sub.platform
                );
                SendOutcome::Failed
            }
            Err(_elapsed) => {
                eprintln!(
                    "{LOG_PREFIX}: board '{}' task {} event {} on {}: send timed out after {}s",
                    board.slug,
                    sub.task_id,
                    event.id,
                    sub.platform,
                    self.send_timeout.as_secs()
                );
                SendOutcome::Failed
            }
        }
    }
}

/// The result of the pre-send routing recheck.
enum Routing {
    /// Send; carries the task title when it was requested.
    Ready { title: Option<String> },
    /// The row's destination is not (or no longer) the configured home.
    NotConfigured,
    /// The row was removed, re-owned or moved by someone else.
    Changed,
}

/// Compare-and-swap one row's cursor from `prior` to `delivered`.
async fn settle(
    db: &Arc<KanbanDb>,
    sub: &NotifySub,
    prior: i64,
    delivered: i64,
) -> Result<bool, String> {
    let db = Arc::clone(db);
    let sub = sub.clone();
    blocking(move || {
        db.advance_home_cursor(&sub, prior, delivered)
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// The route shape for a row: a thread when it names one, otherwise its
/// stored chat type (`dm` when unstamped).
fn route_kind(sub: &NotifySub) -> Kind {
    if !sub.thread_id.is_empty() {
        return Kind::Thread;
    }
    match sub.chat_type.as_deref() {
        Some("group") => Kind::Group,
        Some("channel") => Kind::Channel,
        Some("thread") => Kind::Thread,
        _ => Kind::Dm,
    }
}

/// The event kinds with a formatter; every other kind is ignored.
const RENDERED_KINDS: [&str; 9] = [
    "completed",
    "blocked",
    "gave_up",
    "crashed",
    "timed_out",
    "status",
    "review_requested",
    "changes_requested",
    "block_loop_detected",
];

fn is_rendered_kind(kind: &str) -> bool {
    RENDERED_KINDS.contains(&kind)
}

/// Message strings by translation key (English source strings; the
/// daemon has no translation catalog — module docs). Placeholders are
/// `{name}` and are filled in one pass, so a value can never inject
/// another placeholder.
const TEMPLATES: [(&str, &str); 15] = [
    (
        "kanban.notify.completed",
        "\u{2705} Task {task} completed: {title}",
    ),
    (
        "kanban.notify.blocked",
        "\u{26d4} Task {task} is blocked: {title}",
    ),
    (
        "kanban.notify.gave_up",
        "\u{1f6d1} Task {task} gave up: {title}",
    ),
    (
        "kanban.notify.gave_up_after",
        "\u{1f6d1} Task {task} gave up after {count} failures: {title}",
    ),
    (
        "kanban.notify.crashed",
        "\u{1f4a5} Task {task} crashed: {title}",
    ),
    (
        "kanban.notify.timed_out",
        "\u{23f1}\u{fe0f} Task {task} timed out: {title}",
    ),
    (
        "kanban.notify.status",
        "\u{1f504} Task {task} is now {status}: {title}",
    ),
    (
        "kanban.notify.status_changed",
        "\u{1f504} Task {task} changed status: {title}",
    ),
    (
        "kanban.notify.review_requested",
        "\u{1f440} Task {task} is ready for review: {title}",
    ),
    (
        "kanban.notify.changes_requested",
        "\u{270f}\u{fe0f} Changes requested on task {task}: {title}",
    ),
    (
        "kanban.notify.block_loop_detected",
        "\u{1f501} Task {task} was blocked {count} times in a row and moved to triage: {title}",
    ),
    ("kanban.notify.label.summary", "Summary"),
    ("kanban.notify.label.reason", "Reason"),
    ("kanban.notify.label.error", "Error"),
    ("kanban.notify.label.untitled", "(untitled)"),
];

/// The string for translation key `key`; the key itself when absent, so
/// a missing string is visible rather than silent.
fn template(key: &str) -> &str {
    TEMPLATES
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, text)| *text)
        .unwrap_or(key)
}

/// Fill `{name}` placeholders in one left-to-right pass; unknown names
/// are kept literally.
fn fill(template: &str, values: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(template.len() + 64);
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let tail = &rest[open + 1..];
        match tail.find('}') {
            Some(close) => {
                let name = &tail[..close];
                match values.iter().find(|(k, _)| *k == name) {
                    Some((_, value)) => out.push_str(value),
                    None => {
                        out.push('{');
                        out.push_str(name);
                        out.push('}');
                    }
                }
                rest = &tail[close + 1..];
            }
            None => {
                out.push_str(&rest[open..]);
                rest = "";
            }
        }
    }
    out.push_str(rest);
    out
}

/// Render one event, or `None` for a kind without a formatter.
fn render_event(event: &TaskEvent, title: &str) -> Option<String> {
    if !is_rendered_kind(&event.kind) {
        return None;
    }
    let payload: Value = event
        .payload
        .as_deref()
        .and_then(|raw| serde_json::from_str(raw).ok())
        .unwrap_or(Value::Null);
    let text_field = |name: &str, limit: usize| -> String {
        payload
            .get(name)
            .and_then(Value::as_str)
            .map(|raw| sanitize(raw, limit))
            .unwrap_or_default()
    };
    let count_field = |name: &str| -> Option<String> {
        payload
            .get(name)
            .and_then(Value::as_i64)
            .filter(|n| *n > 0)
            .map(|n| n.to_string())
    };
    let task = sanitize(&event.task_id, TITLE_LIMIT);
    let mut title = sanitize(title, TITLE_LIMIT);
    if title.is_empty() {
        title = template("kanban.notify.label.untitled").to_owned();
    }
    let (key, count, status, detail) = match event.kind.as_str() {
        "completed" => (
            "kanban.notify.completed",
            None,
            String::new(),
            Some((
                "kanban.notify.label.summary",
                text_field("summary", DETAIL_LIMIT),
            )),
        ),
        "review_requested" => (
            "kanban.notify.review_requested",
            None,
            String::new(),
            Some((
                "kanban.notify.label.summary",
                text_field("summary", DETAIL_LIMIT),
            )),
        ),
        "blocked" => (
            "kanban.notify.blocked",
            None,
            String::new(),
            Some((
                "kanban.notify.label.reason",
                text_field("reason", DETAIL_LIMIT),
            )),
        ),
        "changes_requested" => (
            "kanban.notify.changes_requested",
            None,
            String::new(),
            Some((
                "kanban.notify.label.reason",
                text_field("reason", DETAIL_LIMIT),
            )),
        ),
        "block_loop_detected" => match count_field("recurrences") {
            Some(count) => (
                "kanban.notify.block_loop_detected",
                Some(count),
                String::new(),
                Some((
                    "kanban.notify.label.reason",
                    text_field("reason", DETAIL_LIMIT),
                )),
            ),
            None => (
                "kanban.notify.blocked",
                None,
                String::new(),
                Some((
                    "kanban.notify.label.reason",
                    text_field("reason", DETAIL_LIMIT),
                )),
            ),
        },
        "gave_up" => {
            let count = count_field("failures");
            (
                if count.is_some() {
                    "kanban.notify.gave_up_after"
                } else {
                    "kanban.notify.gave_up"
                },
                count,
                String::new(),
                Some((
                    "kanban.notify.label.error",
                    text_field("error", DETAIL_LIMIT),
                )),
            )
        }
        "crashed" => (
            "kanban.notify.crashed",
            None,
            String::new(),
            Some((
                "kanban.notify.label.error",
                text_field("error", DETAIL_LIMIT),
            )),
        ),
        "timed_out" => (
            "kanban.notify.timed_out",
            None,
            String::new(),
            Some((
                "kanban.notify.label.error",
                text_field("error", DETAIL_LIMIT),
            )),
        ),
        "status" => {
            let status = text_field("status", STATUS_LIMIT);
            (
                if status.is_empty() {
                    "kanban.notify.status_changed"
                } else {
                    "kanban.notify.status"
                },
                None,
                status,
                None,
            )
        }
        _ => return None,
    };
    let count = count.unwrap_or_default();
    let mut text = fill(
        template(key),
        &[
            ("task", task.as_str()),
            ("title", title.as_str()),
            ("count", count.as_str()),
            ("status", status.as_str()),
        ],
    );
    if let Some((label_key, value)) = detail
        && !value.is_empty()
    {
        text.push('\n');
        text.push_str(template(label_key));
        text.push_str(": ");
        text.push_str(&value);
    }
    Some(text)
}

/// Unicode format characters that reorder or hide text (bidirectional
/// embeddings, overrides and isolates; zero-width and BOM marks).
fn is_hidden_format_char(c: char) -> bool {
    matches!(
        c,
        '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' | '\u{FEFF}'
    )
}

/// Event free text made safe to forward: redact credential-shaped
/// assignments, keep the first non-empty line, drop control and hidden
/// format characters, collapse whitespace, and cap at `limit`
/// characters with an ellipsis.
fn sanitize(raw: &str, limit: usize) -> String {
    let redacted = hermes_cron::redact_script_output(raw);
    let line = redacted
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or_default();
    let mut cleaned = String::with_capacity(line.len());
    let mut last_space = false;
    for c in line.chars() {
        if c.is_control() || is_hidden_format_char(c) {
            continue;
        }
        if c.is_whitespace() {
            if !last_space && !cleaned.is_empty() {
                cleaned.push(' ');
            }
            last_space = true;
        } else {
            cleaned.push(c);
            last_space = false;
        }
    }
    let cleaned = cleaned.trim_end().to_owned();
    truncate_chars(&cleaned, limit)
}

/// `text` capped at `limit` characters, the last one an ellipsis when
/// anything was cut.
fn truncate_chars(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_owned();
    }
    if limit == 0 {
        return String::new();
    }
    let mut out: String = text.chars().take(limit - 1).collect();
    out.push(ELLIPSIS);
    out
}

/// Fit the whole message to [`MESSAGE_LIMIT`] and the adapter's text
/// limit (UTF-16 units where the platform counts them).
fn fit_to_limits(text: &str, limits: &Limits) -> String {
    let cap = if limits.text == 0 {
        MESSAGE_LIMIT
    } else {
        limits.text.min(MESSAGE_LIMIT)
    };
    let units = |s: &str| {
        if limits.utf16 {
            s.encode_utf16().count()
        } else {
            s.chars().count()
        }
    };
    if units(text) <= cap {
        return text.to_owned();
    }
    let mut out = String::new();
    let marker = ELLIPSIS.len_utf16();
    let mut used = 0;
    for c in text.chars() {
        let width = if limits.utf16 { c.len_utf16() } else { 1 };
        if used + width + marker > cap {
            break;
        }
        out.push(c);
        used += width;
    }
    out.push(ELLIPSIS);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use hermes_gateway::{
        AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId, Route,
    };
    use hermes_kanban::{CreateTask, KanbanDb, NotifySub};
    use std::path::Path;
    use std::sync::Mutex;

    const T0: i64 = 1_700_000_000;
    const PROFILE: &str = "default";
    const FAKE_KEY: &str = "sk-FAKEFAKEFAKEFAKEFAKE0123456789";

    /// Text-only adapter: no `send_to` override, so the trait default
    /// forwards unthreaded routes to `send` and refuses threaded ones.
    struct PlainAdapter {
        platform: String,
        fail_first: Mutex<usize>,
        attempts: Mutex<usize>,
        sent: Mutex<Vec<OutboundMessage>>,
    }

    impl PlainAdapter {
        fn new(platform: &str, fail_first: usize) -> Self {
            Self {
                platform: platform.to_owned(),
                fail_first: Mutex::new(fail_first),
                attempts: Mutex::new(0),
                sent: Mutex::new(Vec::new()),
            }
        }
        fn attempts(&self) -> usize {
            *self.attempts.lock().expect("attempts")
        }
        fn sent(&self) -> Vec<OutboundMessage> {
            self.sent.lock().expect("sent").clone()
        }
    }

    #[async_trait]
    impl PlatformAdapter for PlainAdapter {
        fn platform(&self) -> &str {
            &self.platform
        }
        async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            *self.attempts.lock().expect("attempts") += 1;
            {
                let mut fail = self.fail_first.lock().expect("fail");
                if *fail > 0 {
                    *fail -= 1;
                    return Err(AdapterError::Platform {
                        platform: self.platform.clone(),
                        message: "provider rejected".to_owned(),
                    });
                }
            }
            self.sent.lock().expect("sent").push(msg.clone());
            Ok(format!("receipt-{}", self.sent().len()))
        }
        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }
    }

    /// A verified thread-aware adapter: `send_to` honours the route's
    /// thread and records it.
    struct ThreadAdapter {
        platform: String,
        sent: Mutex<Vec<(Route, OutboundMessage)>>,
    }

    #[async_trait]
    impl PlatformAdapter for ThreadAdapter {
        fn platform(&self) -> &str {
            &self.platform
        }
        async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            Err(AdapterError::Platform {
                platform: self.platform.clone(),
                message: format!("unthreaded send not expected for {}", msg.chat_id),
            })
        }
        async fn send_to(
            &self,
            route: &Route,
            msg: &OutboundMessage,
        ) -> Result<ReceiptId, AdapterError> {
            self.sent
                .lock()
                .expect("sent")
                .push((route.clone(), msg.clone()));
            Ok("thread-receipt".to_owned())
        }
        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }
    }

    fn write_config(home: &Path) {
        std::fs::write(
            home.join("config.yaml"),
            "platforms:\n  telegram:\n    home_channel:\n      chat_id: \"111\"\n  \
             discord:\n    home_channel:\n      chat_id: \"D1\"\n      thread_id: \"5\"\n  \
             matrix:\n    home_channel:\n      chat_id: \"!room\"\n      thread_id: \"t1\"\n  \
             slack:\n    home_channel:\n      chat_id: \"C9\"\n",
        )
        .expect("write config");
    }

    fn task(db: &KanbanDb, title: &str) -> String {
        db.create_task(
            &CreateTask {
                title: title.to_owned(),
                ..CreateTask::default()
            },
            T0,
        )
        .expect("create task")
        .id
    }

    fn push_event(db: &KanbanDb, task: &str, kind: &str, payload: serde_json::Value) -> i64 {
        db.with_connection(|conn| {
            conn.execute(
                "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) \
                 VALUES (?1, NULL, ?2, ?3, ?4)",
                (task, kind, payload.to_string(), T0),
            )?;
            Ok(conn.last_insert_rowid())
        })
        .expect("push event")
    }

    fn sub(db: &KanbanDb, task: &str, platform: &str, chat: &str, thread: &str) -> NotifySub {
        db.list_notify_subs(Some(task))
            .expect("subs")
            .into_iter()
            .find(|s| s.platform == platform && s.chat_id == chat && s.thread_id == thread)
            .expect("subscription row")
    }

    fn cursor(db: &KanbanDb, task: &str, platform: &str, chat: &str, thread: &str) -> i64 {
        sub(db, task, platform, chat, thread).last_event_id
    }

    #[tokio::test]
    async fn kanban_home_delivery_advances_only_after_receipt() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        write_config(home);
        let db = KanbanDb::open(&home.join("kanban.db")).expect("open default board");

        // Task A: an event older than every subscription never replays.
        let a = task(&db, "Ship it");
        let old = push_event(&db, &a, "completed", serde_json::json!({"summary": "old"}));
        for (platform, chat, thread) in [
            ("telegram", "111", ""),   // plain adapter, fails once
            ("discord", "D1", "5"),    // threaded home, text-only adapter
            ("matrix", "!room", "t1"), // threaded home, thread-aware adapter
            ("slack", "C9", ""),       // configured, no active adapter
            ("telegram", "111", "77"), // a thread the home does not name
        ] {
            assert!(
                db.subscribe_home(&a, platform, chat, thread, PROFILE, T0)
                    .expect("subscribe")
            );
        }
        let start = cursor(&db, &a, "telegram", "111", "");
        assert!(start >= old, "subscriptions start caught up");

        // Task B belongs to another notifier profile; task C's row is a
        // session wake-up row. Neither is ever delivered here.
        let b = task(&db, "Other profile");
        assert!(
            db.subscribe_home(&b, "telegram", "111", "", "other", T0)
                .expect("subscribe b")
        );
        let c = task(&db, "Wake row");
        assert!(
            db.subscribe_home(&c, "telegram", "111", "", PROFILE, T0)
                .expect("subscribe c")
        );
        db.with_connection(|conn| {
            conn.execute(
                "UPDATE kanban_notify_subs SET delivery_mode = 'notify+wake' WHERE task_id = ?1",
                [c.as_str()],
            )?;
            Ok(())
        })
        .expect("wake mode");
        let b_start = cursor(&db, &b, "telegram", "111", "");
        let c_start = cursor(&db, &c, "telegram", "111", "");

        // New events: an ignored kind, then two rendered ones.
        let commented = push_event(&db, &a, "commented", serde_json::json!({"author": "op"}));
        let completed = push_event(
            &db,
            &a,
            "completed",
            serde_json::json!({"summary": "All \u{1b}[31mdone\nsecond line"}),
        );
        let blocked = push_event(
            &db,
            &a,
            "blocked",
            serde_json::json!({"reason": format!("API_KEY={FAKE_KEY}"), "kind": "needs_input"}),
        );
        push_event(&db, &b, "completed", serde_json::json!({"summary": "b"}));
        push_event(&db, &c, "completed", serde_json::json!({"summary": "c"}));

        let telegram = PlainAdapter::new("telegram", 1);
        let discord = PlainAdapter::new("discord", 0);
        let matrix = ThreadAdapter {
            platform: "matrix".to_owned(),
            sent: Mutex::new(Vec::new()),
        };
        let adapters: [&dyn PlatformAdapter; 3] = [&telegram, &discord, &matrix];

        // Pass 1: telegram's first send fails — its cursor moves only
        // past the ignored event, never past the failed one.
        let report = deliver_kanban_home_events(home, &adapters).await;
        assert_eq!(telegram.attempts(), 1);
        assert!(telegram.sent().is_empty());
        assert_eq!(cursor(&db, &a, "telegram", "111", ""), commented);
        assert!(report.failed >= 1, "{report:?}");
        let pending: Vec<i64> = db
            .pending_home_events(PROFILE, 100)
            .expect("pending")
            .into_iter()
            .filter(|(s, _)| s.platform == "telegram" && s.thread_id.is_empty())
            .map(|(_, e)| e.id)
            .collect();
        assert_eq!(
            pending,
            vec![completed, blocked],
            "failed event still pending"
        );

        // The thread-aware adapter received both, on the exact thread.
        let threaded = matrix.sent.lock().expect("sent").clone();
        assert_eq!(threaded.len(), 2, "{threaded:?}");
        for (route, msg) in &threaded {
            assert_eq!(route.chat, "!room");
            assert_eq!(route.thread.as_deref(), Some("t1"));
            assert_eq!(msg.chat_id, "!room");
        }
        assert_eq!(cursor(&db, &a, "matrix", "!room", "t1"), blocked);

        // Pass 2: the retry succeeds; each event is sent exactly once.
        deliver_kanban_home_events(home, &adapters).await;
        let sent = telegram.sent();
        assert_eq!(sent.len(), 2, "{sent:?}");
        assert!(sent.iter().all(|m| m.chat_id == "111"));
        assert_eq!(cursor(&db, &a, "telegram", "111", ""), blocked);

        // Rendering: title + first summary line, control bytes gone,
        // credential material redacted.
        assert!(sent[0].text.contains("Ship it"), "{}", sent[0].text);
        assert!(sent[0].text.contains("All"), "{}", sent[0].text);
        assert!(sent[0].text.contains("done"), "{}", sent[0].text);
        assert!(!sent[0].text.contains("second line"), "{}", sent[0].text);
        assert!(!sent[0].text.contains('\u{1b}'), "{}", sent[0].text);
        assert!(sent[1].text.contains("Ship it"), "{}", sent[1].text);
        for msg in sent.iter().chain(threaded.iter().map(|(_, m)| m)) {
            assert!(
                !msg.text.contains(FAKE_KEY),
                "credential leaked: {}",
                msg.text
            );
        }

        // Pass 3, a restart: a fresh pass over the same database resends
        // nothing already delivered.
        deliver_kanban_home_events(home, &adapters).await;
        assert_eq!(telegram.sent().len(), 2);
        assert_eq!(matrix.sent.lock().expect("sent").len(), 2);

        // Never misrouted: the text-only adapter never saw the threaded
        // home (no parent-chat fallback). The unconfigured thread and
        // the adapter-less platform moved only past the ignored event
        // and wait at their first rendered one; the other profile and
        // the wake row kept their cursors untouched.
        assert_eq!(discord.attempts(), 0);
        assert_eq!(cursor(&db, &a, "discord", "D1", "5"), commented);
        assert_eq!(cursor(&db, &a, "slack", "C9", ""), commented);
        assert_eq!(cursor(&db, &a, "telegram", "111", "77"), commented);
        assert_eq!(cursor(&db, &b, "telegram", "111", ""), b_start);
        assert_eq!(cursor(&db, &c, "telegram", "111", ""), c_start);
        let left: Vec<(String, String, i64)> = db
            .pending_home_events(PROFILE, 100)
            .expect("pending")
            .into_iter()
            .map(|(s, e)| (s.platform, s.thread_id, e.id))
            .collect();
        assert!(left.iter().all(|(_, _, id)| *id >= completed), "{left:?}");
        assert!(
            !left
                .iter()
                .any(|(p, t, _)| p == "matrix" || (p == "telegram" && t.is_empty())),
            "delivered targets drained: {left:?}"
        );
        assert!(left.iter().any(|(p, _, _)| p == "slack"), "{left:?}");
        assert!(left.iter().any(|(p, _, _)| p == "discord"), "{left:?}");
    }
}
