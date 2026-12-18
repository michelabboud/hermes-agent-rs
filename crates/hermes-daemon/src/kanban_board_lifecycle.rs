//! Kanban board publication and removal (K15a).
//!
//! Mirrors upstream `kanban_db_boards.create_board`,
//! `write_board_metadata`, `remove_board` and `set_current_board`,
//! confined to the admitted profile directory with the same rules as
//! board selection (`crate::kanban_boards`): every component is
//! checked with `symlink_metadata` and a symlink is refused, never
//! followed.
//!
//! - [`put_board`] creates or edits a board. Creation initializes the
//!   database first and publishes `board.json` **last**, so a crash in
//!   between leaves a database-only stub that selection reports
//!   missing and the next create completes. Metadata is written
//!   atomically with mode 0600.
//! - [`set_current_board`] points `<home>/kanban/current` at a live
//!   board (atomic write of the slug and a line feed).
//! - [`remove_board`] archives a named board — its directory is renamed
//!   to `<home>/kanban/boards/_archived/<slug>-<epoch>[-N]` and an
//!   archived tombstone `board.json` (the board's display metadata,
//!   `archived: true`, no database) takes its place — or hard-deletes
//!   it after detaching the tree into private staging. `_archived` is
//!   not a valid slug, so discovery and selection never see it.
//!
//! Every operation holds **exclusive** board lifecycle access
//! (`kanban_boards::BoardLifecycleLock`); removal only *tries* it and
//! the per-board dispatch lock, in that order (lock ordering: profile
//! lifecycle lock, then dispatch lock), and reports 409
//! `board is in use` instead of waiting. These functions are blocking
//! file and database work: call them from a blocking task, never from
//! inside a `board_call` closure (which already holds shared access).
#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "the board routes (K15) are the callers of this lifecycle API"
    )
)]

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::http::StatusCode;
use hermes_kanban::{KanbanDb, TaskStatus};
use serde_json::{Map, Value, json};

use crate::dashboard_api_kanban::{KResult, board_error, detail, storage_error};
use crate::kanban_boards::{
    BOARDS_DIR, BoardError, BoardMeta, BoardRef, CURRENT_FILE, DB_FILE, DEFAULT_BOARD, Entry,
    KANBAN_DIR, METADATA_FILE, PRIVATE_DIR_MODE, PRIVATE_FILE_MODE, archived_flag, board_for_slug,
    board_lifecycle_lock, check_sidecars, ensure_private_dir, entry, epoch_seconds,
    invalid_slug_message, meta_from_object, normalize_slug, open_board_snapshot, open_lock_file,
    read_current_pointer, read_metadata_object, storage, storage_io, title_from_slug,
};
use crate::kanban_driver::dispatch_lock_path;

/// 400 detail when asked to remove the default board.
const DEFAULT_REMOVE_DETAIL: &str = "the 'default' board cannot be removed";
/// `<home>/kanban/boards/_archived`: where archived board trees go.
const ARCHIVE_DIR: &str = "_archived";
/// Name prefix of a hard delete's private staging directory, created
/// in `<home>/kanban` (a dot name: never a slug, never listed).
const DELETE_STAGING_PREFIX: &str = ".board-delete-";
/// Highest `-N` suffix tried for an archive (or staging) name before
/// giving up: thousands of removals of one slug in one second means
/// something is wrong, not that more names are needed.
const MAX_NAME_SUFFIX: u32 = 1000;

/// A board metadata change. Every field is optional: `None` keeps the
/// stored value. `name` is trimmed and a blank one falls back to the
/// slug's display name; an empty `default_workdir` or `project_id`
/// clears it; `description`, `icon` and `color` are stored as given.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct BoardPatch {
    pub name: Option<String>,
    pub description: Option<String>,
    pub icon: Option<String>,
    pub color: Option<String>,
    pub default_workdir: Option<String>,
    pub project_id: Option<String>,
}

/// Create (`create`) or edit a board and return its metadata.
///
/// Editing requires a live board (`default`, or a published unarchived
/// named board): unknown and archived boards are 404. Creating an
/// existing live board keeps its database and applies the patch; over
/// an archived tombstone it makes a fresh, empty database (moving any
/// leftover tombstone contents to `_archived` first, so no earlier
/// archive is touched); otherwise it initializes the database, then
/// publishes `board.json`. `created_at` is set once and never changed.
pub(crate) fn put_board(
    home: &Path,
    slug: &str,
    patch: BoardPatch,
    create: bool,
) -> KResult<BoardMeta> {
    let slug = require_slug(slug)?;
    let mut lifecycle = board_lifecycle_lock(home).map_err(board_error)?;
    lifecycle
        .with_exclusive(|| {
            let now = unix_now()?;
            if slug == DEFAULT_BOARD {
                put_default_board(home, patch, create, now)
            } else if create {
                create_named_board(home, &slug, patch, now)
            } else {
                edit_named_board(home, &slug, patch, now)
            }
        })
        .map_err(board_error)?
}

/// Point `<home>/kanban/current` at the live board `slug`: unknown and
/// archived boards are 404, and a stale slug can never be written.
pub(crate) fn set_current_board(home: &Path, slug: &str) -> KResult<()> {
    let slug = require_slug(slug)?;
    let mut lifecycle = board_lifecycle_lock(home).map_err(board_error)?;
    lifecycle
        .with_exclusive(|| {
            board_for_slug(home, &slug).map_err(board_error)?;
            write_pointer(home, &slug)
        })
        .map_err(board_error)?
}

/// Archive (`delete == false`) or hard-delete a named board.
///
/// `default` is 400 `the 'default' board cannot be removed`; an
/// unknown or already archived slug is 400 `board '<slug>' does not
/// exist`. A held lifecycle lock (any request in flight on the
/// profile's boards), a held dispatch lock or a running task is 409
/// `board is in use`, and nothing changes. A `current` pointer naming
/// the board is reset to `default`. Returns
/// `{"slug","action":"archived","new_path":<archive dir>}` or
/// `{"slug","action":"deleted","new_path":""}`.
pub(crate) fn remove_board(home: &Path, slug: &str, delete: bool, now: i64) -> KResult<Value> {
    let slug = require_slug(slug)?;
    if slug == DEFAULT_BOARD {
        return Err(detail(StatusCode::BAD_REQUEST, DEFAULT_REMOVE_DETAIL));
    }
    let mut lifecycle = board_lifecycle_lock(home).map_err(board_error)?;
    lifecycle
        .try_with_exclusive(|| remove_locked(home, &slug, delete, now))
        .map_err(board_error)?
}

/// A normalized slug, or 400 with the slug message (blank included).
fn require_slug(raw: &str) -> KResult<String> {
    match normalize_slug(raw) {
        Ok(Some(slug)) => Ok(slug),
        Ok(None) => Err(detail(StatusCode::BAD_REQUEST, invalid_slug_message(raw))),
        Err(message) => Err(detail(StatusCode::BAD_REQUEST, message)),
    }
}

/// Current time in epoch seconds.
fn unix_now() -> KResult<i64> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|elapsed| i64::try_from(elapsed.as_secs()).ok())
        .ok_or_else(|| {
            eprintln!("hermes-agent dashboard: kanban board: system clock before the epoch");
            board_error(BoardError::Storage)
        })
}

/// The default board: metadata lives in `<home>/kanban/board.json`,
/// the database in `<home>/kanban.db` (initialized by `create`).
fn put_default_board(home: &Path, patch: BoardPatch, create: bool, now: i64) -> KResult<BoardMeta> {
    let board = board_for_slug(home, DEFAULT_BOARD).map_err(board_error)?;
    ensure_private_dir(&board.dir).map_err(board_error)?;
    if create {
        initialize_db(&board)?;
    }
    let path = board.dir.join(METADATA_FILE);
    let base = match entry(&path).map_err(board_error)? {
        Entry::Absent => Map::new(),
        Entry::File => read_metadata_object(&path).map_err(board_error)?,
        Entry::Dir | Entry::Other => {
            return Err(board_error(storage(
                "metadata is not a regular file",
                &path,
            )));
        }
    };
    let object = apply_patch(base, DEFAULT_BOARD, patch, now);
    write_metadata(&path, &object)?;
    Ok(meta_from_object(DEFAULT_BOARD, &object))
}

/// Edit a live named board's metadata; the database is untouched.
fn edit_named_board(home: &Path, slug: &str, patch: BoardPatch, now: i64) -> KResult<BoardMeta> {
    let board = board_for_slug(home, slug).map_err(board_error)?;
    let path = board.dir.join(METADATA_FILE);
    let base = read_metadata_object(&path).map_err(board_error)?;
    let object = apply_patch(base, slug, patch, now);
    write_metadata(&path, &object)?;
    Ok(meta_from_object(slug, &object))
}

/// Create a named board, or re-put an existing one (module docs).
fn create_named_board(home: &Path, slug: &str, patch: BoardPatch, now: i64) -> KResult<BoardMeta> {
    let boards = confined_boards_dir(home)?;
    let dir = boards.join(slug);
    let metadata = dir.join(METADATA_FILE);
    let base = match entry(&dir).map_err(board_error)? {
        Entry::Absent => {
            ensure_private_dir(&dir).map_err(board_error)?;
            Map::new()
        }
        Entry::Dir => match entry(&metadata).map_err(board_error)? {
            Entry::Absent => Map::new(),
            Entry::File => {
                let existing = read_metadata_object(&metadata).map_err(board_error)?;
                if archived_flag(&existing) {
                    clear_tombstone(&boards, &dir, slug, now)?;
                    Map::new()
                } else {
                    existing
                }
            }
            Entry::Dir | Entry::Other => {
                return Err(board_error(storage(
                    "metadata is not a regular file",
                    &metadata,
                )));
            }
        },
        Entry::File | Entry::Other => {
            return Err(board_error(storage("board path is not a directory", &dir)));
        }
    };
    let board = BoardRef {
        home: home.to_path_buf(),
        slug: slug.to_owned(),
        db: dir.join(DB_FILE),
        dir,
    };
    initialize_db(&board)?;
    let object = apply_patch(base, slug, patch, now);
    write_metadata(&metadata, &object)?;
    Ok(meta_from_object(slug, &object))
}

/// Ready an archived tombstone directory for a fresh board. A tombstone
/// holding only `board.json` is reused in place (the metadata is
/// rewritten last). Anything more — a database from an interrupted
/// recreate, or an upstream in-place archive — is preserved: the whole
/// directory moves to `_archived` and a new empty one replaces it.
fn clear_tombstone(boards: &Path, dir: &Path, slug: &str, now: i64) -> KResult<()> {
    let listing = fs::read_dir(dir).map_err(|e| board_error(storage_io("list", dir, &e)))?;
    let mut only_metadata = true;
    for item in listing {
        let item = item.map_err(|e| board_error(storage_io("list", dir, &e)))?;
        if item.file_name() != METADATA_FILE {
            only_metadata = false;
        }
    }
    if only_metadata {
        return Ok(());
    }
    let archive_root = boards.join(ARCHIVE_DIR);
    ensure_private_dir(&archive_root).map_err(board_error)?;
    let target = free_archive_path(&archive_root, slug, now)?;
    fs::rename(dir, &target).map_err(|e| board_error(storage_io("archive", dir, &e)))?;
    eprintln!(
        "hermes-agent dashboard: kanban board '{slug}': kept a non-empty tombstone at {}",
        target.display()
    );
    ensure_private_dir(dir).map_err(board_error)
}

/// `<home>/kanban/boards`, created (0700) and confined.
fn confined_boards_dir(home: &Path) -> KResult<PathBuf> {
    let kanban = home.join(KANBAN_DIR);
    ensure_private_dir(&kanban).map_err(board_error)?;
    let boards = kanban.join(BOARDS_DIR);
    ensure_private_dir(&boards).map_err(board_error)?;
    Ok(boards)
}

/// Open (creating when absent) and migrate a board's database, with
/// its path and sidecars confined before and after the open.
fn initialize_db(board: &BoardRef) -> KResult<()> {
    match entry(&board.db).map_err(board_error)? {
        Entry::Absent | Entry::File => {}
        Entry::Dir | Entry::Other => {
            return Err(board_error(storage(
                "board database is not a regular file",
                &board.db,
            )));
        }
    }
    check_sidecars(&board.db).map_err(board_error)?;
    let db = KanbanDb::open(&board.db).map_err(storage_error)?;
    db.board_identity().map_err(storage_error)?;
    drop(db);
    match entry(&board.db).map_err(board_error)? {
        Entry::File => Ok(()),
        _ => Err(board_error(storage(
            "board database changed during open",
            &board.db,
        ))),
    }
}

/// Apply `patch` to a stored metadata object (unknown keys are kept)
/// and return the object to publish: `slug` is the board's own, every
/// display field is present, `created_at` is set once, `archived` is
/// false.
fn apply_patch(
    mut object: Map<String, Value>,
    slug: &str,
    patch: BoardPatch,
    now: i64,
) -> Map<String, Value> {
    object.insert("slug".to_owned(), Value::from(slug));
    let name = match patch.name.as_deref().map(str::trim) {
        Some("") => title_from_slug(slug),
        Some(name) => name.to_owned(),
        None => object
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .map_or_else(|| title_from_slug(slug), str::to_owned),
    };
    object.insert("name".to_owned(), Value::from(name));
    for (key, value) in [
        ("description", patch.description),
        ("icon", patch.icon),
        ("color", patch.color),
    ] {
        match value {
            Some(value) => {
                object.insert(key.to_owned(), Value::from(value));
            }
            None => {
                if !object.get(key).is_some_and(Value::is_string) {
                    object.insert(key.to_owned(), Value::from(""));
                }
            }
        }
    }
    for (key, value) in [
        ("default_workdir", patch.default_workdir),
        ("project_id", patch.project_id),
    ] {
        match value.as_deref().map(str::trim) {
            Some("") => {
                object.insert(key.to_owned(), Value::Null);
            }
            Some(value) => {
                object.insert(key.to_owned(), Value::from(value));
            }
            None => {
                object.entry(key.to_owned()).or_insert(Value::Null);
            }
        }
    }
    if object.get("created_at").and_then(epoch_seconds).is_none() {
        object.insert("created_at".to_owned(), Value::from(now));
    }
    object.remove("archived_at");
    object.insert("archived".to_owned(), Value::Bool(false));
    object
}

/// Atomically write a metadata object (mode 0600) at `path`, which
/// must be absent or a regular file (never a symlink).
fn write_metadata(path: &Path, object: &Map<String, Value>) -> KResult<()> {
    let bytes = serde_json::to_vec_pretty(object).map_err(|error| {
        eprintln!("hermes-agent dashboard: kanban board: serialize metadata failed: {error}");
        board_error(BoardError::Storage)
    })?;
    atomic_write(path, &bytes)
}

/// Atomically replace the regular file (or absent entry) at `path`
/// with `bytes`, mode 0600; its parent must already be confined.
fn atomic_write(path: &Path, bytes: &[u8]) -> KResult<()> {
    match entry(path).map_err(board_error)? {
        Entry::Absent | Entry::File => {}
        Entry::Dir | Entry::Other => {
            return Err(board_error(storage("not a regular file", path)));
        }
    }
    hermes_config::atomic_write_with_mode(path, bytes, PRIVATE_FILE_MODE).map_err(|error| {
        eprintln!("hermes-agent dashboard: kanban board: write failed: {error}");
        board_error(BoardError::Storage)
    })
}

/// Atomically write `slug` and a line feed to `<home>/kanban/current`.
fn write_pointer(home: &Path, slug: &str) -> KResult<()> {
    let kanban = home.join(KANBAN_DIR);
    ensure_private_dir(&kanban).map_err(board_error)?;
    atomic_write(&kanban.join(CURRENT_FILE), format!("{slug}\n").as_bytes())
}

/// Removal under exclusive lifecycle access (see [`remove_board`]).
fn remove_locked(home: &Path, slug: &str, delete: bool, now: i64) -> KResult<Value> {
    let board = match board_for_slug(home, slug) {
        Ok(board) => board,
        Err(BoardError::Missing(_) | BoardError::Archived(_)) => {
            return Err(detail(
                StatusCode::BAD_REQUEST,
                BoardError::Missing(slug.to_owned()).to_string(),
            ));
        }
        Err(error) => return Err(board_error(error)),
    };
    // Lock ordering: the lifecycle lock is held; the dispatch lock is
    // only tried, so a dispatcher holding it is "in use", never a wait.
    let lock_path = dispatch_lock_path(&board.db);
    let mut dispatch = fd_lock::RwLock::new(open_lock_file(&lock_path).map_err(board_error)?);
    let _dispatch_guard = match dispatch.try_write() {
        Ok(guard) => guard,
        Err(error) if error.kind() == ErrorKind::WouldBlock => {
            eprintln!("hermes-agent dashboard: kanban board '{slug}' is dispatching; not removed");
            return Err(board_error(BoardError::Busy));
        }
        Err(error) => return Err(board_error(storage_io("lock", &lock_path, &error))),
    };
    require_no_active_claims(&board)?;
    let metadata = read_metadata_object(&board.dir.join(METADATA_FILE)).map_err(board_error)?;
    let result = if delete {
        hard_delete(home, &board, now)?;
        json!({ "slug": slug, "action": "deleted", "new_path": "" })
    } else {
        let target = archive(home, &board, metadata, now)?;
        json!({ "slug": slug, "action": "archived", "new_path": target.to_string_lossy() })
    };
    // The board is already gone from the live set; a pointer that still
    // names it is stale and ignored by selection, but report the
    // failure rather than leave it silently.
    if read_current_pointer(home).map_err(board_error)?.as_deref() == Some(slug) {
        write_pointer(home, DEFAULT_BOARD)?;
    }
    Ok(result)
}

/// 409 when any task on the board is running (a claimed task is always
/// `running`; an expired claim still counts until it is reclaimed).
fn require_no_active_claims(board: &BoardRef) -> KResult<()> {
    let Some(db) = open_board_snapshot(board).map_err(board_error)? else {
        return Err(board_error(storage("board database vanished", &board.db)));
    };
    let running = db
        .count_status(TaskStatus::Running)
        .map_err(storage_error)?;
    drop(db);
    if running > 0 {
        eprintln!(
            "hermes-agent dashboard: kanban board '{}' has {running} running task(s); not removed",
            board.slug
        );
        return Err(board_error(BoardError::Busy));
    }
    Ok(())
}

/// Move the board tree to `_archived/<slug>-<epoch>[-N]` and publish an
/// archived tombstone in its place. If the tombstone cannot be written
/// the rename is rolled back, so the board stays live.
fn archive(
    home: &Path,
    board: &BoardRef,
    metadata: Map<String, Value>,
    now: i64,
) -> KResult<PathBuf> {
    let boards = confined_boards_dir(home)?;
    let archive_root = boards.join(ARCHIVE_DIR);
    ensure_private_dir(&archive_root).map_err(board_error)?;
    let target = free_archive_path(&archive_root, &board.slug, now)?;
    fs::rename(&board.dir, &target)
        .map_err(|e| board_error(storage_io("archive", &board.dir, &e)))?;
    let mut tombstone = metadata;
    tombstone.insert("slug".to_owned(), Value::from(board.slug.as_str()));
    tombstone.insert("archived".to_owned(), Value::Bool(true));
    tombstone.insert("archived_at".to_owned(), Value::from(now));
    let published = ensure_private_dir(&board.dir)
        .map_err(board_error)
        .and_then(|()| write_metadata(&board.dir.join(METADATA_FILE), &tombstone));
    if let Err(response) = published {
        rollback_archive(&board.dir, &target);
        return Err(response);
    }
    Ok(target)
}

/// Undo [`archive`]'s rename after a failed tombstone write: remove only
/// what this operation created (the tombstone file and its now empty
/// directory), then move the tree back. A failed step is logged with
/// both paths; nothing is deleted that this operation did not create.
fn rollback_archive(dir: &Path, target: &Path) {
    let metadata = dir.join(METADATA_FILE);
    match fs::remove_file(&metadata) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => {
            storage_io("rollback: remove tombstone", &metadata, &error);
        }
    }
    match fs::remove_dir(dir) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => {
            storage_io("rollback: remove tombstone directory", dir, &error);
            eprintln!(
                "hermes-agent dashboard: kanban board: archive rollback incomplete; the board \
                 tree is preserved at {}",
                target.display()
            );
            return;
        }
    }
    if let Err(error) = fs::rename(target, dir) {
        storage_io("rollback: restore board", target, &error);
        eprintln!(
            "hermes-agent dashboard: kanban board: archive rollback incomplete; the board \
             tree is preserved at {}",
            target.display()
        );
    }
}

/// The first free `<slug>-<now>` or `<slug>-<now>-<N>` under `root`.
fn free_archive_path(root: &Path, slug: &str, now: i64) -> KResult<PathBuf> {
    let base = format!("{slug}-{now}");
    let candidates =
        std::iter::once(base.clone()).chain((1..=MAX_NAME_SUFFIX).map(|n| format!("{base}-{n}")));
    for name in candidates {
        let path = root.join(name);
        if entry(&path).map_err(board_error)? == Entry::Absent {
            return Ok(path);
        }
    }
    Err(board_error(storage("no free archive name", root)))
}

/// Hard-delete exactly the named board tree. The tree is scanned first
/// and any symlink in it refuses the delete with nothing changed; the
/// tree is then detached into a fresh private staging directory in
/// `<home>/kanban` and removed from there (`remove_dir_all` never
/// follows a symlink). Archive siblings are never touched.
fn hard_delete(home: &Path, board: &BoardRef, now: i64) -> KResult<()> {
    refuse_symlinks_in_tree(&board.dir)?;
    let kanban = home.join(KANBAN_DIR);
    let staging = create_staging_dir(&kanban, &board.slug, now)?;
    let detached = staging.join(&board.slug);
    if let Err(error) = fs::rename(&board.dir, &detached) {
        storage_io("detach", &board.dir, &error);
        if let Err(cleanup) = fs::remove_dir(&staging) {
            storage_io("remove empty staging", &staging, &cleanup);
        }
        return Err(board_error(BoardError::Storage));
    }
    fs::remove_dir_all(&staging).map_err(|error| {
        storage_io("delete detached board", &staging, &error);
        eprintln!(
            "hermes-agent dashboard: kanban board '{}': detached but not fully deleted; \
             leftovers are at {}",
            board.slug,
            staging.display()
        );
        board_error(BoardError::Storage)
    })
}

/// Walk `dir` without following anything; a symlink anywhere refuses.
fn refuse_symlinks_in_tree(dir: &Path) -> KResult<()> {
    let mut pending = vec![dir.to_path_buf()];
    while let Some(current) = pending.pop() {
        let listing =
            fs::read_dir(&current).map_err(|e| board_error(storage_io("list", &current, &e)))?;
        for item in listing {
            let item = item.map_err(|e| board_error(storage_io("list", &current, &e)))?;
            let path = item.path();
            // `entry` refuses (and logs) a symlink.
            if entry(&path).map_err(board_error)? == Entry::Dir {
                pending.push(path);
            }
        }
    }
    Ok(())
}

/// Create a new, empty, owner-only staging directory in `kanban`.
fn create_staging_dir(kanban: &Path, slug: &str, now: i64) -> KResult<PathBuf> {
    let base = format!("{DELETE_STAGING_PREFIX}{slug}-{now}-{}", std::process::id());
    let candidates =
        std::iter::once(base.clone()).chain((1..=MAX_NAME_SUFFIX).map(|n| format!("{base}-{n}")));
    for name in candidates {
        let path = kanban.join(name);
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(PRIVATE_DIR_MODE);
        }
        match builder.create(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => return Err(board_error(storage_io("create staging", &path, &error))),
        }
    }
    Err(board_error(storage("no free staging name", kanban)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kanban_boards::{BoardError, board_lifecycle_lock, select_board};
    use crate::kanban_driver::dispatch_lock_path;
    use axum::body::to_bytes;
    use hermes_kanban::{CreateTask, KanbanDb};
    use serde_json::{Value, json};
    use std::fs;

    const BODY_LIMIT: usize = 64 * 1024;
    const EPOCH: i64 = 1_700_000_000;

    async fn failure(result: KResult<impl std::fmt::Debug>) -> (u16, Value) {
        let response = result.expect_err("operation must fail");
        let status = response.status().as_u16();
        let bytes = to_bytes(response.into_body(), BODY_LIMIT)
            .await
            .expect("read body");
        (status, serde_json::from_slice(&bytes).expect("json body"))
    }

    fn identity(db: &Path) -> String {
        KanbanDb::open_existing(db)
            .expect("open board db")
            .board_identity()
            .expect("board identity")
    }

    fn set_status(db: &Path, task_id: &str, status: &str) {
        let db = KanbanDb::open_existing(db).expect("open board db");
        db.with_connection(|conn| {
            conn.execute(
                "UPDATE tasks SET status = ?1 WHERE id = ?2",
                [status, task_id],
            )?;
            Ok(())
        })
        .expect("set status");
    }

    #[tokio::test]
    async fn board_archive_tombstone_and_busy_guard() {
        let root = tempfile::tempdir().expect("tempdir");
        let home = root.path().join("home");
        fs::create_dir_all(&home).expect("home");
        let boards = home.join("kanban").join("boards");
        let alpha_dir = boards.join("alpha");
        let alpha_db = alpha_dir.join("kanban.db");

        // Create: DB first, board.json last; name trimmed; created_at set.
        let created = put_board(
            &home,
            "Alpha",
            BoardPatch {
                name: Some("  Alpha Team  ".to_owned()),
                default_workdir: Some("/work/alpha".to_owned()),
                ..BoardPatch::default()
            },
            true,
        )
        .expect("create alpha");
        assert_eq!(created.slug, "alpha");
        assert_eq!(created.name, "Alpha Team");
        assert_eq!(created.default_workdir.as_deref(), Some("/work/alpha"));
        assert!(!created.archived);
        let created_at = created.created_at.expect("created_at set on create");
        assert!(alpha_db.is_file() && alpha_dir.join("board.json").is_file());
        let original_id = identity(&alpha_db);

        // Edit: None preserves, empty clears, blank name falls back,
        // created_at never changes, the DB is preserved.
        let edited = put_board(
            &home,
            "alpha",
            BoardPatch {
                name: Some("   ".to_owned()),
                description: Some("work".to_owned()),
                default_workdir: Some(String::new()),
                ..BoardPatch::default()
            },
            false,
        )
        .expect("edit alpha");
        assert_eq!(edited.name, "Alpha");
        assert_eq!(edited.description, "work");
        assert_eq!(edited.default_workdir, None);
        assert_eq!(edited.created_at, Some(created_at));
        let renamed = put_board(
            &home,
            "alpha",
            BoardPatch {
                name: Some("Alpha Team".to_owned()),
                ..BoardPatch::default()
            },
            true,
        )
        .expect("same slug re-put");
        assert_eq!(renamed.description, "work", "null preserves");
        assert_eq!(renamed.created_at, Some(created_at));
        assert_eq!(identity(&alpha_db), original_id, "same slug keeps the DB");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(alpha_dir.join("board.json"))
                .expect("meta")
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600, "metadata written 0600");
        }
        let (status, body) = failure(put_board(&home, "ghost", BoardPatch::default(), false)).await;
        assert_eq!(status, 404);
        assert_eq!(body, json!({"detail": "board 'ghost' does not exist"}));

        set_current_board(&home, "alpha").expect("switch to alpha");
        assert_eq!(
            fs::read(home.join("kanban").join("current")).expect("pointer"),
            b"alpha\n"
        );
        assert_eq!(select_board(&home, None).expect("current").slug, "alpha");

        // Default and unknown boards are refused with exact 400 text.
        for delete in [false, true] {
            let (status, body) = failure(remove_board(&home, "default", delete, EPOCH)).await;
            assert_eq!(status, 400);
            assert_eq!(
                body,
                json!({"detail": "the 'default' board cannot be removed"})
            );
        }
        let (status, body) = failure(remove_board(&home, "ghost", false, EPOCH)).await;
        assert_eq!(status, 400);
        assert_eq!(body, json!({"detail": "board 'ghost' does not exist"}));

        // A held lifecycle lock (an in-flight board_call) blocks removal.
        {
            let mut lifecycle = board_lifecycle_lock(&home).expect("lifecycle lock");
            let outcome = lifecycle
                .with_shared(|| remove_board(&home, "alpha", false, EPOCH))
                .expect("shared access");
            let (status, body) = failure(outcome).await;
            assert_eq!(status, 409);
            assert_eq!(body, json!({"detail": "board is in use"}));
        }
        // A held dispatch lock blocks removal.
        {
            let file = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dispatch_lock_path(&alpha_db))
                .expect("dispatch lock file");
            let mut dispatch = fd_lock::RwLock::new(file);
            let _held = dispatch.try_write().expect("take dispatch lock");
            let (status, body) = failure(remove_board(&home, "alpha", true, EPOCH)).await;
            assert_eq!(status, 409);
            assert_eq!(body, json!({"detail": "board is in use"}));
        }
        // A running (claimed) task blocks removal.
        let task_id = KanbanDb::open_existing(&alpha_db)
            .expect("open alpha")
            .create_task(
                &CreateTask {
                    title: "keep me".into(),
                    ..Default::default()
                },
                EPOCH,
            )
            .expect("create task")
            .id;
        set_status(&alpha_db, &task_id, "running");
        let (status, body) = failure(remove_board(&home, "alpha", false, EPOCH)).await;
        assert_eq!(status, 409);
        assert_eq!(body, json!({"detail": "board is in use"}));
        assert!(alpha_db.is_file(), "a refused removal changes nothing");
        set_status(&alpha_db, &task_id, "done");

        // Archive: the DB moves intact under _archived/, a tombstone
        // keeps the display metadata, the pointer falls back.
        let archived = remove_board(&home, "alpha", false, EPOCH).expect("archive alpha");
        let first_archive = boards.join("_archived").join(format!("alpha-{EPOCH}"));
        assert_eq!(
            archived,
            json!({
                "slug": "alpha",
                "action": "archived",
                "new_path": first_archive.to_string_lossy(),
            })
        );
        assert_eq!(identity(&first_archive.join("kanban.db")), original_id);
        let archived_db =
            KanbanDb::open_existing(&first_archive.join("kanban.db")).expect("open archive");
        assert_eq!(
            archived_db.get_task(&task_id).expect("read").map(|t| t.id),
            Some(task_id.clone()),
            "archive preserves the tasks"
        );
        drop(archived_db);
        assert!(!alpha_db.exists(), "tombstone holds no DB");
        let tombstone: Value =
            serde_json::from_slice(&fs::read(alpha_dir.join("board.json")).expect("tombstone"))
                .expect("tombstone json");
        assert_eq!(tombstone["archived"], json!(true));
        assert_eq!(tombstone["name"], json!("Alpha Team"));
        assert_eq!(tombstone["description"], json!("work"));
        assert_eq!(
            fs::read(home.join("kanban").join("current")).expect("pointer"),
            b"default\n"
        );
        assert_eq!(select_board(&home, None).expect("fallback").slug, "default");

        // The stale slug cannot be reopened by pointer, switch or selector.
        let (status, body) = failure(set_current_board(&home, "alpha")).await;
        assert_eq!(status, 404);
        assert_eq!(body, json!({"detail": "board 'alpha' is archived"}));
        fs::write(home.join("kanban").join("current"), b"alpha\n").expect("stale pointer");
        assert_eq!(select_board(&home, None).expect("stale").slug, "default");
        assert_eq!(
            select_board(&home, Some("alpha")).map(|b| b.slug),
            Err(BoardError::Archived("alpha".to_owned()))
        );
        let (status, _) = failure(put_board(&home, "alpha", BoardPatch::default(), false)).await;
        assert_eq!(status, 404, "an edit never revives a tombstone");
        let (status, _) = failure(remove_board(&home, "alpha", false, EPOCH)).await;
        assert_eq!(status, 400, "a tombstone is not removable again");

        // Recreate: a fresh, empty DB; the archive is untouched.
        let recreated = put_board(&home, "alpha", BoardPatch::default(), true).expect("recreate");
        assert!(!recreated.archived);
        assert_eq!(recreated.name, "Alpha");
        let fresh_id = identity(&alpha_db);
        assert_ne!(fresh_id, original_id);
        let fresh = KanbanDb::open_existing(&alpha_db).expect("open fresh");
        assert!(fresh.get_task(&task_id).expect("read fresh").is_none());
        drop(fresh);
        assert_eq!(identity(&first_archive.join("kanban.db")), original_id);

        // Same epoch again: a numbered sibling, never an overwrite.
        let again = remove_board(&home, "alpha", false, EPOCH).expect("archive again");
        let second_archive = boards.join("_archived").join(format!("alpha-{EPOCH}-1"));
        assert_eq!(again["new_path"], json!(second_archive.to_string_lossy()));
        assert_eq!(identity(&second_archive.join("kanban.db")), fresh_id);
        assert_eq!(identity(&first_archive.join("kanban.db")), original_id);

        // Hard delete: only the named tree goes; archive siblings stay.
        put_board(&home, "alpha", BoardPatch::default(), true).expect("recreate again");
        set_current_board(&home, "alpha").expect("switch");
        let deleted = remove_board(&home, "alpha", true, EPOCH).expect("hard delete");
        assert_eq!(
            deleted,
            json!({"slug": "alpha", "action": "deleted", "new_path": ""})
        );
        assert!(!alpha_dir.exists());
        assert!(first_archive.join("kanban.db").is_file());
        assert!(second_archive.join("kanban.db").is_file());
        assert_eq!(select_board(&home, None).expect("fallback").slug, "default");
        let leftovers: Vec<_> = fs::read_dir(home.join("kanban"))
            .expect("list kanban")
            .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with('.'))
            .collect();
        assert!(leftovers.is_empty(), "no staging left: {leftovers:?}");

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            // A hard delete refuses a board holding a symlink and
            // never touches what it points at.
            put_board(&home, "beta", BoardPatch::default(), true).expect("beta");
            let outside = root.path().join("outside.txt");
            fs::write(&outside, b"precious").expect("outside");
            let beta_dir = boards.join("beta");
            fs::create_dir(beta_dir.join("attachments")).expect("attachments");
            symlink(&outside, beta_dir.join("attachments").join("link")).expect("symlink");
            let (status, body) = failure(remove_board(&home, "beta", true, EPOCH)).await;
            assert_eq!(status, 500);
            assert_eq!(body, json!({"detail": "kanban operation failed"}));
            assert!(beta_dir.join("kanban.db").is_file(), "beta intact");
            assert_eq!(fs::read(&outside).expect("outside"), b"precious");

            // A symlinked lifecycle lock is refused, never followed.
            let home2 = root.path().join("home2");
            fs::create_dir_all(home2.join("kanban")).expect("home2");
            let target = root.path().join("lock-target");
            fs::write(&target, b"").expect("lock target");
            symlink(&target, home2.join("kanban").join("boards.lock")).expect("symlink lock");
            assert!(matches!(
                board_lifecycle_lock(&home2),
                Err(BoardError::Storage)
            ));
            let (status, _) = failure(put_board(&home2, "x", BoardPatch::default(), true)).await;
            assert_eq!(status, 500);
            assert!(!home2.join("kanban").join("boards").exists());
        }
    }
}
