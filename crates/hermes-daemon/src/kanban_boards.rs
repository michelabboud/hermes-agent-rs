//! Kanban board selection for the dashboard (K02).
//!
//! Mirrors upstream `_resolve_board` / `_normalize_board_slug` /
//! `board_dir` / `get_current_board` / `_dir_holds_board`, confined to
//! the admitted profile directory:
//!
//! - The **default** board lives in `<home>/kanban` with its database
//!   at `<home>/kanban.db` (the same file the kanban driver ticks). It
//!   may be initialized by the first request that opens it.
//! - A **named** board lives in `<home>/kanban/boards/<slug>` with its
//!   database at `<dir>/kanban.db` and its metadata in a regular
//!   `<dir>/board.json` (`archived`: boolean, default false). A named
//!   board is only *published* when both files exist; a directory
//!   holding only one of them may be a failed publication, so it is
//!   reported missing and never initialized.
//! - With no selector, the board is the daemon's own
//!   `HERMES_KANBAN_BOARD` (only as a slug, and only when it names a
//!   live board), then the `<home>/kanban/current` pointer (a regular
//!   text file; UTF-8 BOM stripped, trimmed), then `default`. A stale,
//!   archived or malformed pointer is ignored.
//!
//! Confinement: every component the dashboard opens under the profile
//! directory — `kanban`, `boards`, the slug directory, the database,
//! its SQLite sidecars (`-wal`, `-shm`, `-journal`) and `board.json` —
//! is checked with `symlink_metadata` (never followed) before anything
//! is opened or created, and a symlink anywhere among them refuses
//! the request as a storage failure. `HERMES_KANBAN_DB`,
//! `HERMES_KANBAN_HOME` and client-supplied paths are never consulted:
//! the worker's database pin belongs to the worker grant
//! (`kanban_driver::kanban_worker_env`), not to the dashboard.
//!
//! Residual race: SQLite opens the database by path, so a swap between
//! the check and the open is caught only afterwards — by a second
//! `symlink_metadata` check after the open and, for pinned operations,
//! by the board identity UUID (`KanbanDb::board_identity`).
//!
//! Board switcher (K14): [`discover_boards`] lists the default board
//! and every valid slug directory under `boards` with the same
//! confinement — a symlinked entry is skipped, never followed — and
//! [`read_meta`] projects a board's `board.json` (upstream
//! `read_board_metadata`). Discovery never opens a database:
//! [`open_board_snapshot`] opens an existing live one read-only, for
//! counts, and never creates or migrates it.
//!
//! Lifecycle lock (K15a): [`board_lifecycle_lock`] opens the stable
//! `<home>/kanban/boards.lock` (`fd_lock`, one `flock` per open file
//! description). Ordinary board requests hold **shared** access while
//! they select, open and operate on a board; creating a board,
//! changing its metadata or the `current` pointer, removing it and
//! publishing an import hold **exclusive** access
//! (`crate::kanban_board_lifecycle`). Lock ordering, everywhere: the
//! profile lifecycle lock first, then — only when needed — the
//! per-board dispatch lock (`kanban_driver::dispatch_lock_path`), which
//! removal only ever *tries*. Nothing waits on the dispatch lock while
//! holding the lifecycle lock, and no acquisition waits without bound,
//! so the two locks cannot deadlock. No lock is held across an Axum
//! body read, a provider call or an await: acquire, do the file and
//! database work, release; an operation that must wait in between
//! finishes through `pinned_board_call` with the captured identity.

use std::fmt;
use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use hermes_kanban::KanbanDb;
use serde::Serialize;
use serde_json::{Map, Value};

/// Slug of the board that lives directly in the profile's kanban home.
pub(crate) const DEFAULT_BOARD: &str = "default";

/// Daemon environment variable naming the active board (slug only).
const BOARD_ENV: &str = "HERMES_KANBAN_BOARD";

/// `<home>/kanban`: the default board's directory and the parent of
/// every named board.
pub(crate) const KANBAN_DIR: &str = "kanban";
/// `<home>/kanban/boards`: one directory per named board.
pub(crate) const BOARDS_DIR: &str = "boards";
/// Board database file name, in `<home>` (default) or the board dir.
pub(crate) const DB_FILE: &str = "kanban.db";
/// Named board metadata file.
pub(crate) const METADATA_FILE: &str = "board.json";
/// `<home>/kanban/current`: the active-board pointer file.
pub(crate) const CURRENT_FILE: &str = "current";
/// `<home>/kanban/boards.lock`: the profile's board lifecycle lock.
const LIFECYCLE_LOCK_FILE: &str = "boards.lock";
/// Longest a lifecycle acquisition waits for a conflicting holder
/// before reporting the board busy. Holders do only file and database
/// work (never a body read or a provider call), so a wait this long
/// means a stuck holder, not a slow one.
const LIFECYCLE_LOCK_WAIT: Duration = Duration::from_secs(10);
/// Poll interval while waiting for the lifecycle lock.
const LIFECYCLE_LOCK_POLL: Duration = Duration::from_millis(10);
/// Mode of directories this module creates (owner only).
pub(crate) const PRIVATE_DIR_MODE: u32 = 0o700;
/// Mode of lock and metadata files this module creates (owner only).
pub(crate) const PRIVATE_FILE_MODE: u32 = 0o600;
/// SQLite files that live beside a database and are opened with it.
const SQLITE_SIDECAR_SUFFIXES: [&str; 3] = ["-wal", "-shm", "-journal"];

/// Longest valid slug, in characters (upstream `[a-z0-9][a-z0-9_-]{0,63}`).
const MAX_SLUG_LEN: usize = 64;
/// Largest `current` pointer read; a slug is at most 64 bytes, so the
/// rest is room for a BOM, whitespace and line endings.
const MAX_POINTER_BYTES: u64 = 1024;
/// Largest `board.json` read.
const MAX_METADATA_BYTES: u64 = 64 * 1024;
/// UTF-8 byte-order mark some editors prepend to the pointer file.
const UTF8_BOM: char = '\u{FEFF}';
/// The same mark as raw bytes, stripped from `board.json` before parsing.
const UTF8_BOM_BYTES: &[u8] = b"\xEF\xBB\xBF";

/// A selected board: where it lives under the admitted profile home.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BoardRef {
    /// The admitted profile directory the board was selected under.
    pub home: PathBuf,
    /// Normalized slug (`default` for the profile's own board).
    pub slug: String,
    /// Board directory.
    pub dir: PathBuf,
    /// Board database.
    pub db: PathBuf,
}

/// Why a board could not be selected or opened. The `Display` text is
/// the client-facing detail; `Storage` carries nothing because the
/// cause (paths, I/O and SQLite errors) is logged, never returned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BoardError {
    /// Malformed explicit slug; holds the full slug message (400).
    Invalid(String),
    /// Explicit slug names no published board; holds the slug (404).
    Missing(String),
    /// Explicit slug names an archived board; holds the slug (404).
    Archived(String),
    /// Filesystem or database failure, or a refused symlink (500).
    Storage,
    /// The board lifecycle lock, a board's dispatch lock or an active
    /// claim is held by someone else (409).
    Busy,
}

impl fmt::Display for BoardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::Missing(slug) => write!(f, "board '{slug}' does not exist"),
            Self::Archived(slug) => write!(f, "board '{slug}' is archived"),
            Self::Storage => f.write_str("kanban operation failed"),
            Self::Busy => f.write_str("board is in use"),
        }
    }
}

/// Normalize a board slug: trim, ASCII-lowercase, then require
/// `[a-z0-9][a-z0-9_-]{0,63}`. Blank input is `Ok(None)` (no selector).
pub(crate) fn normalize_slug(raw: &str) -> Result<Option<String>, String> {
    let slug = raw.trim().to_ascii_lowercase();
    if slug.is_empty() {
        return Ok(None);
    }
    let mut chars = slug.chars();
    let first_ok = chars
        .next()
        .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit());
    let rest_ok =
        chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_');
    if first_ok && rest_ok && slug.len() <= MAX_SLUG_LEN {
        Ok(Some(slug))
    } else {
        Err(invalid_slug_message(raw))
    }
}

/// The client-facing message for a malformed board slug.
pub(crate) fn invalid_slug_message(raw: &str) -> String {
    format!(
        "invalid board slug '{raw}': must be 1-64 chars, lowercase alphanumerics \
         / hyphens / underscores, not starting with '-' or '_'"
    )
}

/// Select the board for a dashboard request under the admitted
/// profile `home`. `raw` is the client's selector; omitted or blank
/// falls back to the daemon's own `HERMES_KANBAN_BOARD`, then the
/// `current` pointer, then `default` (module docs).
pub(crate) fn select_board(home: &Path, raw: Option<&str>) -> Result<BoardRef, BoardError> {
    let env_board = std::env::var(BOARD_ENV).ok();
    select_board_with_env(home, raw, env_board.as_deref())
}

/// [`select_board`] with the daemon environment's board passed in, so
/// selection is a pure function of the filesystem and its inputs.
fn select_board_with_env(
    home: &Path,
    raw: Option<&str>,
    env_board: Option<&str>,
) -> Result<BoardRef, BoardError> {
    check_home(home)?;
    if let Some(raw) = raw
        && let Some(slug) = normalize_slug(raw).map_err(BoardError::Invalid)?
    {
        return board_for_slug(home, &slug);
    }
    if let Some(board) = live_pointer(home, env_board.and_then(valid_slug))? {
        return Ok(board);
    }
    if let Some(board) = live_pointer(home, read_current_pointer(home)?)? {
        return Ok(board);
    }
    default_board(home)
}

/// The admitted profile home must be a directory (followed: the home
/// itself is admitted by the dashboard, not chosen by the client).
pub(crate) fn check_home(home: &Path) -> Result<(), BoardError> {
    match fs::metadata(home) {
        Ok(meta) if meta.is_dir() => Ok(()),
        Ok(_) => Err(storage("profile home is not a directory", home)),
        Err(error) => Err(storage_io("profile home", home, &error)),
    }
}

/// Open the selected board's database. The default board is created
/// on first use; a named board must already be published, and its
/// database is never created here. The database path is re-checked
/// after the open, so a symlink swapped in meanwhile is refused.
pub(crate) fn open_board(board: &BoardRef) -> Result<KanbanDb, BoardError> {
    let opened = if board.slug == DEFAULT_BOARD {
        KanbanDb::open(&board.db)
    } else {
        KanbanDb::open_existing(&board.db)
    };
    let db = opened.map_err(|error| {
        eprintln!(
            "hermes-agent dashboard: kanban board '{}': open failed: {error}",
            board.slug
        );
        BoardError::Storage
    })?;
    match entry(&board.db)? {
        Entry::File => Ok(db),
        _ => Err(storage("board database changed during open", &board.db)),
    }
}

/// What `symlink_metadata` found at a path (a symlink is never a kind:
/// [`entry`] refuses it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Entry {
    Absent,
    Dir,
    File,
    Other,
}

/// Classify `path` without following it. A symlink is refused.
pub(crate) fn entry(path: &Path) -> Result<Entry, BoardError> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            let kind = meta.file_type();
            if kind.is_symlink() {
                Err(storage("refusing symlink", path))
            } else if kind.is_dir() {
                Ok(Entry::Dir)
            } else if kind.is_file() {
                Ok(Entry::File)
            } else {
                Ok(Entry::Other)
            }
        }
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(Entry::Absent),
        Err(error) => Err(storage_io("inspect", path, &error)),
    }
}

/// Log a refused or failed path and return [`BoardError::Storage`].
/// The path goes to the daemon log only.
pub(crate) fn storage(reason: &str, path: &Path) -> BoardError {
    eprintln!(
        "hermes-agent dashboard: kanban board: {reason}: {}",
        path.display()
    );
    BoardError::Storage
}

pub(crate) fn storage_io(action: &str, path: &Path, error: &std::io::Error) -> BoardError {
    eprintln!(
        "hermes-agent dashboard: kanban board: {action} {} failed: {error}",
        path.display()
    );
    BoardError::Storage
}

/// Refuse a symlinked or non-regular SQLite sidecar beside `db`.
pub(crate) fn check_sidecars(db: &Path) -> Result<(), BoardError> {
    for suffix in SQLITE_SIDECAR_SUFFIXES {
        let mut name = db.as_os_str().to_owned();
        name.push(suffix);
        let sidecar = PathBuf::from(name);
        match entry(&sidecar)? {
            Entry::Absent | Entry::File => {}
            Entry::Dir | Entry::Other => {
                return Err(storage("sidecar is not a regular file", &sidecar));
            }
        }
    }
    Ok(())
}

/// The default board. Nothing is created here: an absent database is
/// admitted (the first open initializes it), but the kanban directory,
/// the database and its sidecars must not be symlinks or the wrong
/// kind of file.
fn default_board(home: &Path) -> Result<BoardRef, BoardError> {
    let dir = home.join(KANBAN_DIR);
    if !matches!(entry(&dir)?, Entry::Absent | Entry::Dir) {
        return Err(storage("kanban home is not a directory", &dir));
    }
    let db = home.join(DB_FILE);
    if !matches!(entry(&db)?, Entry::Absent | Entry::File) {
        return Err(storage("board database is not a regular file", &db));
    }
    check_sidecars(&db)?;
    Ok(BoardRef {
        home: home.to_path_buf(),
        slug: DEFAULT_BOARD.to_owned(),
        dir,
        db,
    })
}

/// Board for a normalized slug: `default`, or a published, unarchived
/// named board.
pub(crate) fn board_for_slug(home: &Path, slug: &str) -> Result<BoardRef, BoardError> {
    if slug == DEFAULT_BOARD {
        return default_board(home);
    }
    let missing = || BoardError::Missing(slug.to_owned());
    let kanban = home.join(KANBAN_DIR);
    let boards = kanban.join(BOARDS_DIR);
    let dir = boards.join(slug);
    for component in [&kanban, &boards, &dir] {
        if entry(component)? != Entry::Dir {
            return Err(missing());
        }
    }
    let metadata = dir.join(METADATA_FILE);
    let db = dir.join(DB_FILE);
    // Inspect both (refusing symlinks) before deciding publication.
    let metadata_kind = entry(&metadata)?;
    let db_kind = entry(&db)?;
    check_sidecars(&db)?;
    // An archived board is archived whether or not it still holds a
    // database: a removal leaves a database-less tombstone
    // (`kanban_board_lifecycle`), which `discover_boards` lists as
    // archived too.
    if metadata_kind == Entry::File && read_archived(&metadata)? {
        return Err(BoardError::Archived(slug.to_owned()));
    }
    if metadata_kind != Entry::File || db_kind != Entry::File {
        return Err(missing());
    }
    Ok(BoardRef {
        home: home.to_path_buf(),
        slug: slug.to_owned(),
        dir,
        db,
    })
}

/// Resolve a pointer slug (environment or `current`) to a live board.
/// Unknown and archived targets are stale and ignored; a storage
/// failure or refused symlink is not, because silently serving a
/// different board would hide it.
fn live_pointer(home: &Path, slug: Option<String>) -> Result<Option<BoardRef>, BoardError> {
    let Some(slug) = slug else {
        return Ok(None);
    };
    match board_for_slug(home, &slug) {
        Ok(board) => Ok(Some(board)),
        Err(BoardError::Missing(_) | BoardError::Archived(_) | BoardError::Invalid(_)) => Ok(None),
        Err(error @ (BoardError::Storage | BoardError::Busy)) => Err(error),
    }
}

/// A pointer value that normalizes to a slug; anything else is ignored.
fn valid_slug(raw: &str) -> Option<String> {
    normalize_slug(raw).ok().flatten()
}

/// Slug named by `<home>/kanban/current`, when it is a readable regular
/// file holding a valid slug. An absent, symlinked, oversized,
/// non-UTF-8 or malformed pointer is ignored (a symlink is never
/// followed); a symlinked `kanban` directory is refused.
pub(crate) fn read_current_pointer(home: &Path) -> Result<Option<String>, BoardError> {
    let kanban = home.join(KANBAN_DIR);
    if entry(&kanban)? != Entry::Dir {
        return Ok(None);
    }
    let pointer = kanban.join(CURRENT_FILE);
    match fs::symlink_metadata(&pointer) {
        Ok(meta) if meta.file_type().is_file() => {}
        Ok(_) => {
            eprintln!(
                "hermes-agent dashboard: kanban board: ignoring non-regular pointer: {}",
                pointer.display()
            );
            return Ok(None);
        }
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(storage_io("inspect", &pointer, &error)),
    }
    let Some(bytes) = read_regular(&pointer, MAX_POINTER_BYTES)? else {
        eprintln!(
            "hermes-agent dashboard: kanban board: ignoring oversized pointer: {}",
            pointer.display()
        );
        return Ok(None);
    };
    let Ok(text) = String::from_utf8(bytes) else {
        eprintln!(
            "hermes-agent dashboard: kanban board: ignoring non-UTF-8 pointer: {}",
            pointer.display()
        );
        return Ok(None);
    };
    let text = text.strip_prefix(UTF8_BOM).unwrap_or(&text);
    Ok(valid_slug(text))
}

/// `archived` from a named board's `board.json`. A missing or
/// non-boolean value is `false`; an unreadable or unparseable file, or
/// one that is not a JSON object, is a storage failure.
fn read_archived(path: &Path) -> Result<bool, BoardError> {
    Ok(archived_flag(&read_metadata_object(path)?))
}

/// The `archived` flag of a parsed `board.json`: a boolean, else false.
pub(crate) fn archived_flag(object: &Map<String, Value>) -> bool {
    object
        .get("archived")
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// Parse a regular `board.json` (an optional UTF-8 BOM is stripped)
/// into its JSON object. Oversized, unreadable, unparseable and
/// non-object files are storage failures, logged here.
pub(crate) fn read_metadata_object(path: &Path) -> Result<Map<String, Value>, BoardError> {
    let bytes = read_regular(path, MAX_METADATA_BYTES)?
        .ok_or_else(|| storage("board metadata is oversized", path))?;
    let text = bytes.strip_prefix(UTF8_BOM_BYTES).unwrap_or(&bytes);
    let value: Value = serde_json::from_slice(text).map_err(|error| {
        eprintln!(
            "hermes-agent dashboard: kanban board: unparseable metadata {}: {error}",
            path.display()
        );
        BoardError::Storage
    })?;
    match value {
        Value::Object(object) => Ok(object),
        _ => Err(storage("board metadata is not a JSON object", path)),
    }
}

/// A board's display metadata (upstream `read_board_metadata`), as the
/// board switcher serializes it. `slug` is always the selected board's
/// own slug and the database path is never read from `board.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct BoardMeta {
    pub slug: String,
    pub name: String,
    pub description: String,
    pub icon: String,
    pub color: String,
    pub default_workdir: Option<String>,
    pub project_id: Option<String>,
    pub created_at: Option<i64>,
    pub archived: bool,
}

impl BoardMeta {
    /// Metadata of a board with no (readable) `board.json`.
    fn defaults(slug: &str) -> Self {
        Self {
            slug: slug.to_owned(),
            name: title_from_slug(slug),
            description: String::new(),
            icon: String::new(),
            color: String::new(),
            default_workdir: None,
            project_id: None,
            created_at: None,
            archived: false,
        }
    }

    /// Overlay the typed fields of a parsed `board.json`. A field of
    /// the wrong type keeps its default; `slug` and paths are ignored.
    fn overlay(&mut self, object: &Map<String, Value>) {
        let text = |key: &str| object.get(key).and_then(Value::as_str);
        let non_blank = |key: &str| {
            text(key)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
        };
        if let Some(name) = non_blank("name") {
            self.name = name;
        }
        for (key, field) in [
            ("description", &mut self.description),
            ("icon", &mut self.icon),
            ("color", &mut self.color),
        ] {
            if let Some(value) = text(key) {
                value.clone_into(field);
            }
        }
        self.default_workdir = non_blank("default_workdir");
        self.project_id = non_blank("project_id");
        self.created_at = object.get("created_at").and_then(epoch_seconds);
        self.archived = archived_flag(object);
    }
}

/// A board's metadata projected from a parsed `board.json` object the
/// same way [`read_meta`] projects the file (the default board is
/// never archived).
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "the board lifecycle routes (K15) are its exclusive-access callers"
    )
)]
pub(crate) fn meta_from_object(slug: &str, object: &Map<String, Value>) -> BoardMeta {
    let mut meta = BoardMeta::defaults(slug);
    meta.overlay(object);
    if slug == DEFAULT_BOARD {
        meta.archived = false;
    }
    meta
}

/// Epoch seconds from a JSON number: an integer, or a finite float in
/// range (truncated, as Python's `int()` would).
pub(crate) fn epoch_seconds(value: &Value) -> Option<i64> {
    if let Some(seconds) = value.as_i64() {
        return Some(seconds);
    }
    let seconds = value.as_f64()?;
    // `i64::MAX as f64` rounds up to 2^63, so the upper bound is exclusive.
    (seconds.is_finite() && seconds >= i64::MIN as f64 && seconds < i64::MAX as f64)
        .then_some(seconds.trunc() as i64)
}

/// Default display name: the slug's words (split on `-` and `_`)
/// title-cased the way Python's `str.title()` does — a letter is
/// upper-cased after a non-letter and lower-cased after a letter.
pub(crate) fn title_from_slug(slug: &str) -> String {
    let mut name = String::with_capacity(slug.len());
    let mut after_letter = false;
    for c in slug.chars() {
        let c = if c == '-' || c == '_' { ' ' } else { c };
        if c.is_alphabetic() {
            if after_letter {
                name.extend(c.to_lowercase());
            } else {
                name.extend(c.to_uppercase());
            }
            after_letter = true;
        } else {
            name.push(c);
            after_letter = false;
        }
    }
    name
}

/// A board's metadata from `<dir>/board.json` (the default board's is
/// `<home>/kanban/board.json`). An absent file is the defaults; a
/// symlinked, non-regular, oversized or unparseable one is logged and
/// also served as the defaults, like upstream's tolerant read. The
/// default board is never archived.
pub(crate) fn read_meta(board: &BoardRef) -> BoardMeta {
    let mut meta = BoardMeta::defaults(&board.slug);
    let path = board.dir.join(METADATA_FILE);
    match entry(&path) {
        Ok(Entry::File) => {
            if let Ok(object) = read_metadata_object(&path) {
                meta.overlay(&object);
            }
        }
        Ok(Entry::Absent) => {}
        Ok(Entry::Dir | Entry::Other) => {
            eprintln!(
                "hermes-agent dashboard: kanban board: ignoring non-regular metadata: {}",
                path.display()
            );
        }
        // `entry` logged the refused symlink or failed inspection.
        Err(_) => {}
    }
    if board.slug == DEFAULT_BOARD {
        meta.archived = false;
    }
    meta
}

/// Every board under the profile `home`: the default board first, then
/// the valid slug directories under `<home>/kanban/boards`, sorted. A
/// live named board needs both `board.json` and its database; an
/// archived tombstone needs only `board.json` and is listed only with
/// `include_archived`. A directory named `default` or with an invalid
/// slug is ignored, and a board whose entries fail confinement (a
/// symlink anywhere among them) is logged and skipped. A symlinked
/// `kanban` or `boards` directory refuses the whole listing. No
/// database is opened or created here.
pub(crate) fn discover_boards(
    home: &Path,
    include_archived: bool,
) -> Result<Vec<BoardRef>, BoardError> {
    check_home(home)?;
    let mut boards = vec![default_board(home)?];
    let kanban = home.join(KANBAN_DIR);
    if entry(&kanban)? != Entry::Dir {
        return Ok(boards);
    }
    let boards_dir = kanban.join(BOARDS_DIR);
    if entry(&boards_dir)? != Entry::Dir {
        return Ok(boards);
    }
    let listing = fs::read_dir(&boards_dir).map_err(|e| storage_io("list", &boards_dir, &e))?;
    let mut slugs = Vec::new();
    for item in listing {
        let item = item.map_err(|e| storage_io("list", &boards_dir, &e))?;
        let Ok(name) = item.file_name().into_string() else {
            continue;
        };
        if name != DEFAULT_BOARD && valid_slug(&name).as_deref() == Some(name.as_str()) {
            slugs.push(name);
        }
    }
    slugs.sort();
    for slug in slugs {
        match discovered_board(home, &boards_dir, &slug, include_archived) {
            Ok(Some(board)) => boards.push(board),
            Ok(None) => {}
            // The refused or failed path was logged by the check.
            Err(_) => eprintln!(
                "hermes-agent dashboard: kanban board: skipping board '{slug}' in the board list"
            ),
        }
    }
    Ok(boards)
}

/// The board in `<boards_dir>/<slug>` when it is listable (module docs
/// and [`discover_boards`]).
fn discovered_board(
    home: &Path,
    boards_dir: &Path,
    slug: &str,
    include_archived: bool,
) -> Result<Option<BoardRef>, BoardError> {
    let dir = boards_dir.join(slug);
    if entry(&dir)? != Entry::Dir {
        return Ok(None);
    }
    let metadata = dir.join(METADATA_FILE);
    let db = dir.join(DB_FILE);
    let metadata_kind = entry(&metadata)?;
    let db_kind = entry(&db)?;
    check_sidecars(&db)?;
    if metadata_kind != Entry::File {
        // A database-only stub is a failed publication.
        return Ok(None);
    }
    let archived = read_archived(&metadata)?;
    let listable = if archived {
        include_archived
    } else {
        db_kind == Entry::File
    };
    Ok(listable.then(|| BoardRef {
        home: home.to_path_buf(),
        slug: slug.to_owned(),
        dir,
        db,
    }))
}

/// Open a listed board's existing database read-only, for counts:
/// `Ok(None)` when it has none. Nothing is created or migrated; the
/// database and its sidecars must be regular files (never symlinks),
/// re-checked after the open.
pub(crate) fn open_board_snapshot(board: &BoardRef) -> Result<Option<KanbanDb>, BoardError> {
    match entry(&board.db)? {
        Entry::Absent => return Ok(None),
        Entry::File => {}
        Entry::Dir | Entry::Other => {
            return Err(storage("board database is not a regular file", &board.db));
        }
    }
    check_sidecars(&board.db)?;
    let db = KanbanDb::open_existing_read_only(&board.db).map_err(|error| {
        eprintln!(
            "hermes-agent dashboard: kanban board '{}': read-only open failed: {error}",
            board.slug
        );
        BoardError::Storage
    })?;
    match entry(&board.db)? {
        Entry::File => Ok(Some(db)),
        _ => Err(storage("board database changed during open", &board.db)),
    }
}

/// The profile's board lifecycle lock on `<home>/kanban/boards.lock`
/// (module docs, "Lifecycle lock"). Open one per operation with
/// [`board_lifecycle_lock`]; every acquisition is a separate open
/// file description, so holders in the same process and in other
/// processes exclude each other alike.
pub(crate) struct BoardLifecycleLock {
    lock: fd_lock::RwLock<File>,
    path: PathBuf,
}

/// How an acquisition behaves when a conflicting holder is present.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LockWait {
    /// Poll until [`LIFECYCLE_LOCK_WAIT`] has elapsed, then report busy.
    Bounded,
    /// Report busy at once.
    Never,
}

/// What an acquisition asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "the board lifecycle routes (K15) are its exclusive-access callers"
    )
)]
enum LockMode {
    Shared,
    Exclusive,
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "the board lifecycle routes (K15) are its exclusive-access callers"
    )
)]
impl BoardLifecycleLock {
    /// Run `f` holding **shared** lifecycle access: what every ordinary
    /// board request (`board_call`, `pinned_board_call`) holds while it
    /// selects, opens and operates on a board. Waits a bounded time for
    /// an exclusive holder, then reports [`BoardError::Busy`].
    pub(crate) fn with_shared<T>(&mut self, f: impl FnOnce() -> T) -> Result<T, BoardError> {
        self.run(LockMode::Shared, LockWait::Bounded, f)
    }

    /// Run `f` holding **exclusive** lifecycle access: board creation,
    /// metadata changes, the current pointer and import publication.
    /// Waits a bounded time for current holders, then reports
    /// [`BoardError::Busy`] — never indefinitely, so a caller that
    /// wrongly nests this inside shared access fails instead of
    /// deadlocking.
    pub(crate) fn with_exclusive<T>(&mut self, f: impl FnOnce() -> T) -> Result<T, BoardError> {
        self.run(LockMode::Exclusive, LockWait::Bounded, f)
    }

    /// Run `f` holding exclusive lifecycle access only if it is free
    /// right now; any holder is [`BoardError::Busy`]. Board removal
    /// uses this: a board with a request in flight is in use.
    pub(crate) fn try_with_exclusive<T>(&mut self, f: impl FnOnce() -> T) -> Result<T, BoardError> {
        self.run(LockMode::Exclusive, LockWait::Never, f)
    }

    /// Acquire in `mode` (polling, because `flock` has no timed wait),
    /// run `f` once, release: the guard drops when `f` returns, so the
    /// lock is never held past the closure (and never across an await,
    /// since every caller runs inside a blocking task).
    fn run<T>(
        &mut self,
        mode: LockMode,
        wait: LockWait,
        f: impl FnOnce() -> T,
    ) -> Result<T, BoardError> {
        let deadline = Instant::now() + LIFECYCLE_LOCK_WAIT;
        loop {
            let contended = match mode {
                LockMode::Shared => match self.lock.try_read() {
                    Ok(_guard) => return Ok(f()),
                    Err(error) => error,
                },
                LockMode::Exclusive => match self.lock.try_write() {
                    Ok(_guard) => return Ok(f()),
                    Err(error) => error,
                },
            };
            if contended.kind() != ErrorKind::WouldBlock {
                return Err(storage_io("lock", &self.path, &contended));
            }
            if wait == LockWait::Never || Instant::now() >= deadline {
                eprintln!(
                    "hermes-agent dashboard: kanban board lifecycle lock busy ({mode:?}): {}",
                    self.path.display()
                );
                return Err(BoardError::Busy);
            }
            std::thread::sleep(LIFECYCLE_LOCK_POLL);
        }
    }
}

/// Open the profile's board lifecycle lock, `<home>/kanban/boards.lock`.
/// The profile home must be a directory; `<home>/kanban` is created
/// (mode 0700) when absent and must not be a symlink; the lock file is
/// created (mode 0600) when absent, and an existing symlink or
/// non-regular file there is refused, never followed.
pub(crate) fn board_lifecycle_lock(home: &Path) -> Result<BoardLifecycleLock, BoardError> {
    check_home(home)?;
    let kanban = home.join(KANBAN_DIR);
    ensure_private_dir(&kanban)?;
    let path = kanban.join(LIFECYCLE_LOCK_FILE);
    let file = open_lock_file(&path)?;
    Ok(BoardLifecycleLock {
        lock: fd_lock::RwLock::new(file),
        path,
    })
}

/// Make sure `path` is a real directory: an existing directory is
/// kept, an absent one is created with mode 0700 (losing a creation
/// race to another creator is fine), and a symlink or any other kind
/// of entry is refused. The parent must already be confined.
pub(crate) fn ensure_private_dir(path: &Path) -> Result<(), BoardError> {
    match entry(path)? {
        Entry::Dir => return Ok(()),
        Entry::Absent => {}
        Entry::File | Entry::Other => return Err(storage("not a directory", path)),
    }
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(PRIVATE_DIR_MODE);
    }
    match builder.create(path) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
        Err(error) => return Err(storage_io("create", path, &error)),
    }
    match entry(path)? {
        Entry::Dir => Ok(()),
        _ => Err(storage("not a directory after create", path)),
    }
}

/// Open (creating, mode 0600) a lock file without following a
/// symlink: an existing symlink or non-regular entry is refused, the
/// open itself uses `O_NOFOLLOW` on Unix, and the opened handle must be
/// a regular file.
pub(crate) fn open_lock_file(path: &Path) -> Result<File, BoardError> {
    match entry(path)? {
        Entry::Absent | Entry::File => {}
        Entry::Dir | Entry::Other => return Err(storage("lock is not a regular file", path)),
    }
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(PRIVATE_FILE_MODE)
            .custom_flags(libc::O_NOFOLLOW);
    }
    let file = options
        .open(path)
        .map_err(|e| storage_io("open", path, &e))?;
    let opened = file
        .metadata()
        .map_err(|e| storage_io("inspect", path, &e))?;
    if !opened.is_file() {
        return Err(storage("lock is not a regular file", path));
    }
    Ok(file)
}

/// Read a regular file of at most `cap` bytes without following a
/// symlink: the opened file must be the same file `symlink_metadata`
/// saw. `Ok(None)` when it is larger than `cap`.
fn read_regular(path: &Path, cap: u64) -> Result<Option<Vec<u8>>, BoardError> {
    let before = fs::symlink_metadata(path).map_err(|e| storage_io("inspect", path, &e))?;
    if !before.file_type().is_file() {
        return Err(storage("not a regular file", path));
    }
    let file = File::open(path).map_err(|e| storage_io("open", path, &e))?;
    let after = file
        .metadata()
        .map_err(|e| storage_io("inspect", path, &e))?;
    if !same_file(&before, &after) {
        return Err(storage("file changed while opening", path));
    }
    let mut bytes = Vec::new();
    file.take(cap.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| storage_io("read", path, &e))?;
    if bytes.len() as u64 > cap {
        return Ok(None);
    }
    Ok(Some(bytes))
}

/// Whether two metadata snapshots describe the same regular file.
#[cfg(unix)]
fn same_file(before: &Metadata, after: &Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    after.is_file() && before.dev() == after.dev() && before.ino() == after.ino()
}

/// Whether two metadata snapshots describe the same regular file.
/// Without stable inode numbers in std, this checks the opened handle
/// is a regular file; the `symlink_metadata` check before the open is
/// the confinement on this platform.
#[cfg(not(unix))]
fn same_file(_before: &Metadata, after: &Metadata) -> bool {
    after.is_file()
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_kanban::KanbanDb;
    use std::fs;

    /// Publish a named board fixture: directory, `board.json` and an
    /// initialized `kanban.db`.
    fn publish(home: &Path, slug: &str, archived: bool) -> PathBuf {
        let dir = home.join("kanban").join("boards").join(slug);
        fs::create_dir_all(&dir).expect("board dir");
        fs::write(
            dir.join("board.json"),
            format!("{{\"slug\":\"{slug}\",\"archived\":{archived}}}"),
        )
        .expect("board.json");
        drop(KanbanDb::open(&dir.join("kanban.db")).expect("init board db"));
        dir
    }

    fn set_current(home: &Path, contents: &[u8]) {
        fs::create_dir_all(home.join("kanban")).expect("kanban dir");
        fs::write(home.join("kanban").join("current"), contents).expect("current pointer");
    }

    #[test]
    fn board_selection_confines_and_pins() {
        let root = tempfile::tempdir().expect("tempdir");
        let home = root.path().join("home");
        fs::create_dir_all(&home).expect("home");

        // Slug normalization.
        assert_eq!(normalize_slug("  Alpha_1 "), Ok(Some("alpha_1".to_owned())));
        assert_eq!(normalize_slug("   "), Ok(None));
        for bad in ["../x", "-a", "_a", "a/b", "a.b", &"a".repeat(65)] {
            let message = normalize_slug(bad).expect_err("malformed slug");
            assert_eq!(
                message,
                format!(
                    "invalid board slug '{bad}': must be 1-64 chars, lowercase alphanumerics \
                     / hyphens / underscores, not starting with '-' or '_'"
                )
            );
        }
        assert!(normalize_slug(&"a".repeat(64)).is_ok());

        // Default board: dir <home>/kanban, DB <home>/kanban.db; may
        // be selected before it is initialized.
        let default = select_board_with_env(&home, None, None).expect("default board");
        assert_eq!(default.slug, "default");
        assert_eq!(default.dir, home.join("kanban"));
        assert_eq!(default.db, home.join("kanban.db"));

        // Two fixtures with distinct DB paths.
        let alpha_dir = publish(&home, "alpha", false);
        let beta_dir = publish(&home, "beta", false);
        let alpha = select_board_with_env(&home, Some("Alpha"), None).expect("alpha");
        let beta = select_board_with_env(&home, Some("beta"), None).expect("beta");
        assert_eq!(alpha.dir, alpha_dir);
        assert_eq!(alpha.db, alpha_dir.join("kanban.db"));
        assert_eq!(beta.db, beta_dir.join("kanban.db"));
        assert_ne!(alpha.db, beta.db);

        // Each owned DB carries its own stable identity.
        let alpha_id = open_board(&alpha)
            .expect("open alpha")
            .board_identity()
            .expect("alpha id");
        let beta_id = open_board(&beta)
            .expect("open beta")
            .board_identity()
            .expect("beta id");
        assert_ne!(alpha_id, beta_id);
        assert_eq!(
            open_board(&alpha)
                .expect("reopen alpha")
                .board_identity()
                .expect("alpha id again"),
            alpha_id
        );

        // Pointer switch after selection leaves the first BoardRef intact.
        set_current(&home, b"\xEF\xBB\xBFalpha\n");
        let first = select_board_with_env(&home, Some("  "), None).expect("pointer alpha");
        assert_eq!(first.slug, "alpha");
        set_current(&home, b"beta");
        let second = select_board_with_env(&home, None, None).expect("pointer beta");
        assert_eq!(second.slug, "beta");
        assert_eq!(first.slug, "alpha");
        assert_eq!(first.db, alpha_dir.join("kanban.db"));

        // A valid live environment board wins over the pointer; an
        // invalid, unknown or archived one is ignored.
        let env = select_board_with_env(&home, None, Some("alpha")).expect("env alpha");
        assert_eq!(env.slug, "alpha");
        for ignored in ["../alpha", "ghost", ""] {
            let fallback = select_board_with_env(&home, None, Some(ignored)).expect("fallback");
            assert_eq!(fallback.slug, "beta", "env {ignored:?} must be ignored");
        }

        // Traversal is invalid.
        match select_board_with_env(&home, Some("../alpha"), None) {
            Err(BoardError::Invalid(message)) => {
                assert!(
                    message.starts_with("invalid board slug '../alpha'"),
                    "{message}"
                );
            }
            other => panic!("traversal must be Invalid, got {other:?}"),
        }

        // Unknown and archived raise the named variants.
        assert_eq!(
            select_board_with_env(&home, Some("ghost"), None).map(|b| b.slug),
            Err(BoardError::Missing("ghost".to_owned()))
        );
        publish(&home, "old", true);
        assert_eq!(
            select_board_with_env(&home, Some("old"), None).map(|b| b.slug),
            Err(BoardError::Archived("old".to_owned()))
        );
        // Stale and archived pointers are ignored.
        set_current(&home, b"old");
        assert_eq!(
            select_board_with_env(&home, None, Some("old"))
                .expect("archived pointers")
                .slug,
            "default"
        );
        set_current(&home, b"ghost");
        assert_eq!(
            select_board_with_env(&home, None, None)
                .expect("stale pointer")
                .slug,
            "default"
        );

        // A failed publication (metadata-only or DB-only) is missing
        // and is never initialized.
        let meta_only = home.join("kanban").join("boards").join("meta-only");
        fs::create_dir_all(&meta_only).expect("meta-only dir");
        fs::write(meta_only.join("board.json"), "{}").expect("meta-only board.json");
        assert_eq!(
            select_board_with_env(&home, Some("meta-only"), None).map(|b| b.slug),
            Err(BoardError::Missing("meta-only".to_owned()))
        );
        assert!(!meta_only.join("kanban.db").exists(), "never initialized");
        let db_only = home.join("kanban").join("boards").join("db-only");
        fs::create_dir_all(&db_only).expect("db-only dir");
        drop(KanbanDb::open(&db_only.join("kanban.db")).expect("db-only db"));
        assert_eq!(
            select_board_with_env(&home, Some("db-only"), None).map(|b| b.slug),
            Err(BoardError::Missing("db-only".to_owned()))
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            // A board directory symlinked to a temp sibling is refused.
            let sibling = root.path().join("sibling");
            publish(&sibling, "evil", false);
            symlink(
                sibling.join("kanban").join("boards").join("evil"),
                home.join("kanban").join("boards").join("evil"),
            )
            .expect("symlink board dir");
            assert_eq!(
                select_board_with_env(&home, Some("evil"), None).map(|b| b.slug),
                Err(BoardError::Storage)
            );
            // ... and so is a pointer naming it: refused, not silently
            // swapped for another board.
            set_current(&home, b"evil");
            assert_eq!(
                select_board_with_env(&home, None, None).map(|b| b.slug),
                Err(BoardError::Storage)
            );
            set_current(&home, b"beta");

            // A symlinked DB, metadata file or SQLite sidecar is refused.
            let gamma = publish(&home, "gamma", false);
            fs::rename(gamma.join("kanban.db"), gamma.join("real.db")).expect("move db");
            symlink(gamma.join("real.db"), gamma.join("kanban.db")).expect("symlink db");
            assert_eq!(
                select_board_with_env(&home, Some("gamma"), None).map(|b| b.slug),
                Err(BoardError::Storage)
            );
            let delta = publish(&home, "delta", false);
            fs::rename(delta.join("board.json"), delta.join("real.json")).expect("move meta");
            symlink(delta.join("real.json"), delta.join("board.json")).expect("symlink meta");
            assert_eq!(
                select_board_with_env(&home, Some("delta"), None).map(|b| b.slug),
                Err(BoardError::Storage)
            );
            let wal_target = root.path().join("outside-wal");
            fs::write(&wal_target, b"").expect("outside wal");
            symlink(&wal_target, home.join("kanban.db-wal")).expect("symlink sidecar");
            assert_eq!(
                select_board_with_env(&home, Some("default"), None).map(|b| b.slug),
                Err(BoardError::Storage)
            );
            assert!(!home.join("kanban.db").exists(), "nothing created");

            // A symlinked `boards` directory refuses every named board.
            let home2 = root.path().join("home2");
            fs::create_dir_all(home2.join("kanban")).expect("home2 kanban");
            symlink(
                sibling.join("kanban").join("boards"),
                home2.join("kanban").join("boards"),
            )
            .expect("symlink boards");
            assert_eq!(
                select_board_with_env(&home2, Some("evil"), None).map(|b| b.slug),
                Err(BoardError::Storage)
            );
        }
    }
}
