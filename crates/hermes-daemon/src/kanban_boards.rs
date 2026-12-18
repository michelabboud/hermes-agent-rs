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

use std::fmt;
use std::fs::{self, File, Metadata};
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};

use hermes_kanban::KanbanDb;
use serde_json::Value;

/// Slug of the board that lives directly in the profile's kanban home.
pub(crate) const DEFAULT_BOARD: &str = "default";

/// Daemon environment variable naming the active board (slug only).
const BOARD_ENV: &str = "HERMES_KANBAN_BOARD";

/// `<home>/kanban`: the default board's directory and the parent of
/// every named board.
const KANBAN_DIR: &str = "kanban";
/// `<home>/kanban/boards`: one directory per named board.
const BOARDS_DIR: &str = "boards";
/// Board database file name, in `<home>` (default) or the board dir.
const DB_FILE: &str = "kanban.db";
/// Named board metadata file.
const METADATA_FILE: &str = "board.json";
/// `<home>/kanban/current`: the active-board pointer file.
const CURRENT_FILE: &str = "current";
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
}

impl fmt::Display for BoardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::Missing(slug) => write!(f, "board '{slug}' does not exist"),
            Self::Archived(slug) => write!(f, "board '{slug}' is archived"),
            Self::Storage => f.write_str("kanban operation failed"),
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
        Err(format!(
            "invalid board slug '{raw}': must be 1-64 chars, lowercase alphanumerics \
             / hyphens / underscores, not starting with '-' or '_'"
        ))
    }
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
    match fs::metadata(home) {
        Ok(meta) if meta.is_dir() => {}
        Ok(_) => return Err(storage("profile home is not a directory", home)),
        Err(error) => return Err(storage_io("profile home", home, &error)),
    }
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
enum Entry {
    Absent,
    Dir,
    File,
    Other,
}

/// Classify `path` without following it. A symlink is refused.
fn entry(path: &Path) -> Result<Entry, BoardError> {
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
fn storage(reason: &str, path: &Path) -> BoardError {
    eprintln!(
        "hermes-agent dashboard: kanban board: {reason}: {}",
        path.display()
    );
    BoardError::Storage
}

fn storage_io(action: &str, path: &Path, error: &std::io::Error) -> BoardError {
    eprintln!(
        "hermes-agent dashboard: kanban board: {action} {} failed: {error}",
        path.display()
    );
    BoardError::Storage
}

/// Refuse a symlinked or non-regular SQLite sidecar beside `db`.
fn check_sidecars(db: &Path) -> Result<(), BoardError> {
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
fn board_for_slug(home: &Path, slug: &str) -> Result<BoardRef, BoardError> {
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
    if metadata_kind != Entry::File || db_kind != Entry::File {
        return Err(missing());
    }
    if read_archived(&metadata)? {
        return Err(BoardError::Archived(slug.to_owned()));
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
        Err(BoardError::Storage) => Err(BoardError::Storage),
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
fn read_current_pointer(home: &Path) -> Result<Option<String>, BoardError> {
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
    let bytes = read_regular(path, MAX_METADATA_BYTES)?
        .ok_or_else(|| storage("board metadata is oversized", path))?;
    let value: Value = serde_json::from_slice(&bytes).map_err(|error| {
        eprintln!(
            "hermes-agent dashboard: kanban board: unparseable metadata {}: {error}",
            path.display()
        );
        BoardError::Storage
    })?;
    let object = value
        .as_object()
        .ok_or_else(|| storage("board metadata is not a JSON object", path))?;
    Ok(object
        .get("archived")
        .and_then(Value::as_bool)
        .unwrap_or(false))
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
