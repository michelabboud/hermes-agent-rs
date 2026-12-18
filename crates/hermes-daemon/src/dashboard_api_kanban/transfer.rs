//! Kanban board export and import over the filesystem (K17):
//! `POST /boards/{slug}/export` and `POST /boards/import`, the upstream
//! Python plugin's `export_board` / `import_board` (`ExportBoardBody`,
//! `ImportBoardBody`, `_run_transfer`, `_available_slug`).
//!
//! # Confinement (a Rust difference)
//!
//! Upstream reads and writes arbitrary native paths. Here every archive
//! path — the export `output` and the import `archive` — resolves only
//! beneath `<home>/kanban/board-exports`: a relative path is taken under
//! that folder, an absolute one must already lie inside it, and no
//! component may be empty, `.` or `..`. The folder itself (and
//! `<home>/kanban`) is created 0700 and refused when it is a symlink;
//! reads go through the pinned, `O_NOFOLLOW` confined reader
//! ([`read_confined_file`]). Import the `archive` path an export
//! returned.
//!
//! # Export
//!
//! Under shared board lifecycle access the board is snapshotted with
//! `VACUUM INTO` and scrubbed (K16b [`snapshot_board`]) into a private
//! staging directory beside the output, its attachments (and, on
//! request, worker logs) are read — regular files only: no dot files
//! (partial uploads, `.staging`), no symlinks, no SQLite sidecars, and
//! nothing outside `attachments/<task>/` and `logs/`, so workspaces and
//! credentials never travel — and the K16 codec encodes the archive.
//! The board metadata shipped is its display fields only: `db_path`,
//! `default_workdir` and `project_id` are cleared. The archive is
//! written 0600 into staging and published with a no-replace rename
//! (`renameat2(RENAME_NOREPLACE)`, else an exclusive hard link): an
//! existing output — including one published by a concurrent export —
//! is 409 and is never overwritten.
//!
//! # Import
//!
//! The archive is decoded all-or-nothing (K16). The slug is the
//! override, else the manifest's board, else the archive root
//! (sanitized); `default` is always taken, and a taken slug is
//! suffixed `-2`, `-3`, … on a stem of at most 58 characters. The
//! chosen slug is **reserved** under exclusive lifecycle access by
//! creating its empty directory (selection and discovery treat a
//! directory without `board.json` as unpublished). Every file is then
//! staged under a private sibling `boards/.import-*` directory: the
//! artifacts, the incoming database (opened read-only by K16b, never
//! migrated, triggers never fired), a fresh board database the rows
//! are committed into ([`import_board_rows`]), and a `board.json` made
//! from the archive's display fields only (`name`, `description`,
//! `icon`, `color`, `created_at`) — archive metadata is data, never
//! configuration. Under exclusive lifecycle access the staged board is
//! renamed onto its (still empty) reservation, then the board is
//! optionally made current ([`set_current_board`]). On any error only
//! this operation's files are removed: the staged entries it created
//! and its reservation while still empty.
//!
//! Both routes run their file and database work in [`blocking`].
//! Errors: unknown or archived export slug 400, absent database 404,
//! existing output 409, invalid path / manifest / archive 400, oversize
//! 413 (codec caps), I/O or SQL failure a scrubbed 500.
//!
//! Routing: the import is registered as `POST` on the board path
//! `/boards/{slug}` (axum merges it with that path's `PATCH`/`DELETE`)
//! and served only for the literal segment `import`; any other `POST`
//! there is 405. A fixed `/boards/import` route would shadow `PATCH`
//! and `DELETE` of a board slugged `import` (axum answers 405 for a
//! matched path without the method, where upstream FastAPI falls
//! through to `/boards/{slug}`).

use std::collections::BTreeMap;
use std::fs;
use std::io::{ErrorKind, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::Router;
use axum::extract::rejection::{JsonRejection, PathRejection};
use axum::extract::{Path as AxPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use hermes_kanban::board_transfer::{import_board_rows, snapshot_board};
use hermes_kanban::{KanbanDb, KanbanError};
use hermes_skills::tar::TarMember;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::{KResult, blocking, board_error, detail, json_body, path_params, storage_error};
use crate::dashboard_api::{DashboardState, profile_home};
use crate::dashboard_api_files::{ConfinedFileError, read_confined_file};
use crate::kanban_archive::{
    ARCHIVE_FORMAT, ARCHIVE_FORMAT_VERSION, BoardArchive, MAX_ATTACHMENT_BYTES,
    MAX_COMPRESSED_BYTES, MAX_EXPANDED_BYTES, decode_board_archive, encode_board_archive,
};
use crate::kanban_board_lifecycle::set_current_board;
use crate::kanban_boards::{
    BOARDS_DIR, BoardError, BoardRef, DB_FILE, DEFAULT_BOARD, Entry, KANBAN_DIR, METADATA_FILE,
    PRIVATE_DIR_MODE, PRIVATE_FILE_MODE, board_for_slug, board_lifecycle_lock, ensure_private_dir,
    entry, epoch_seconds, invalid_slug_message, normalize_slug, open_board, read_meta,
    select_board, storage, storage_io, title_from_slug,
};

/// Full path of a board export.
const EXPORT_PATH: &str = "/api/plugins/kanban/boards/{slug}/export";
/// Full path of one board; `POST` with the segment [`IMPORT_SEGMENT`]
/// is the import (module docs, "Routing"). Must equal the board path
/// `boards.rs` registers so axum merges the method routers.
const BOARD_PATH: &str = "/api/plugins/kanban/boards/{slug}";
/// The `{slug}` segment that names the import route.
const IMPORT_SEGMENT: &str = "import";
/// `Allow` for a `POST` on a board path other than the import.
const BOARD_PATH_ALLOW: &str = "DELETE, PATCH";

/// `<home>/kanban/board-exports`: the only folder archives are read
/// from and written to.
const EXPORTS_DIR: &str = "board-exports";
/// Canonical archive suffix, appended to every output name.
const ARCHIVE_SUFFIX: &str = ".tar.gz";
/// Output suffixes stripped before [`ARCHIVE_SUFFIX`] is appended.
const STRIPPED_SUFFIXES: [&str; 2] = [".tar.gz", ".tgz"];
/// Default output stamp: `<slug>-YYYYMMDD-HHMMSS` in UTC.
const STAMP_FORMAT: &str = "%Y%m%d-%H%M%S";
/// Board subdirectory holding `<task id>/<filename>` attachments.
const ATTACHMENTS_DIR: &str = "attachments";
/// Board subdirectory holding `<task id>.log` worker logs.
const LOGS_DIR: &str = "logs";
/// SQLite sidecar suffixes never exported or staged as artifacts.
const SIDECAR_SUFFIXES: [&str; 3] = ["-wal", "-shm", "-journal"];
/// Longest artifact name component (Linux `NAME_MAX`), matching the
/// codec, so a name it would refuse is skipped instead.
const MAX_COMPONENT_BYTES: usize = 255;
/// First 16 bytes of every SQLite 3 database file.
const SQLITE_HEADER: &[u8; 16] = b"SQLite format 3\0";

/// Name prefix of an export's private staging directory (beside the
/// output: same directory, so the publish rename never crosses a mount).
const EXPORT_STAGING_PREFIX: &str = ".export-";
/// Name prefix of an import's private staging directory, a sibling of
/// the board directories (a dot name is never a slug, never listed).
const IMPORT_STAGING_PREFIX: &str = ".import-";
/// The staged archive inside an export's staging directory.
const STAGED_ARCHIVE: &str = "archive.tar.gz";
/// The incoming (archive) database inside an import's staging directory.
const INCOMING_DB: &str = "incoming.db";
/// The staged board tree inside an import's staging directory.
const STAGED_BOARD: &str = "board";
/// Fresh staging names tried before giving up.
const MAX_STAGING_ATTEMPTS: u32 = 64;

/// Longest slug stem before a `-N` collision suffix (64 − `-1000`).
const MAX_SLUG_STEM: usize = 58;
/// Highest collision suffix tried.
const MAX_SLUG_SUFFIX: u32 = 1000;
/// Slug for an archive whose root sanitizes to nothing.
const FALLBACK_IMPORT_SLUG: &str = "imported";
/// Cap on each display string taken from archive metadata, so the
/// written `board.json` stays far below the metadata read cap.
const MAX_DISPLAY_CHARS: usize = 1024;

/// 400 detail for a blank import archive path.
const ARCHIVE_REQUIRED_DETAIL: &str = "archive path is required";

/// Per-process counter that keeps staging names unique.
static STAGING_COUNTER: AtomicU64 = AtomicU64::new(0);

/// `POST /boards/{slug}/export` body.
#[derive(Debug, Deserialize)]
struct ExportBody {
    /// Output path under the exports folder; blank means the default.
    #[serde(default)]
    output: Option<String>,
    /// Ship attachment files (default true).
    #[serde(default = "default_true")]
    attachments: bool,
    /// Ship worker logs (default false).
    #[serde(default)]
    logs: bool,
}

/// `POST /boards/import` body.
#[derive(Debug, Deserialize)]
struct ImportBody {
    /// Archive path under the exports folder.
    archive: String,
    /// Slug override; blank means none.
    #[serde(default)]
    slug: Option<String>,
    /// Make the imported board current.
    #[serde(default)]
    switch: bool,
}

fn default_true() -> bool {
    true
}

fn respond(result: KResult<Value>) -> Response {
    match result {
        Ok(body) => Json(body).into_response(),
        Err(response) => response,
    }
}

/// Current time in epoch seconds.
fn unix_now() -> KResult<i64> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|elapsed| i64::try_from(elapsed.as_secs()).ok())
        .ok_or_else(|| {
            eprintln!("hermes-agent dashboard: kanban transfer: system clock before the epoch");
            board_error(BoardError::Storage)
        })
}

/// A logged I/O failure as the scrubbed 500.
fn io_failure(action: &str, path: &Path, error: &std::io::Error) -> Response {
    board_error(storage_io(action, path, error))
}

/// A normalized slug, or 400 with the slug message (blank included).
fn require_slug(raw: &str) -> KResult<String> {
    match normalize_slug(raw) {
        Ok(Some(slug)) => Ok(slug),
        Ok(None) => Err(detail(StatusCode::BAD_REQUEST, invalid_slug_message(raw))),
        Err(message) => Err(detail(StatusCode::BAD_REQUEST, message)),
    }
}

/// `<home>/kanban/board-exports`, created 0700 and never a symlink.
fn exports_dir(home: &Path) -> KResult<PathBuf> {
    let kanban = home.join(KANBAN_DIR);
    ensure_private_dir(&kanban).map_err(board_error)?;
    let exports = kanban.join(EXPORTS_DIR);
    ensure_private_dir(&exports).map_err(board_error)?;
    Ok(exports)
}

/// `<home>/kanban/boards`, created 0700 and never a symlink.
fn boards_dir(home: &Path) -> KResult<PathBuf> {
    let kanban = home.join(KANBAN_DIR);
    ensure_private_dir(&kanban).map_err(board_error)?;
    let boards = kanban.join(BOARDS_DIR);
    ensure_private_dir(&boards).map_err(board_error)?;
    Ok(boards)
}

/// The exports folder with every symlink in its ancestry resolved, for
/// the pinned confined walk (which refuses any symlinked component).
fn canonical_dir(dir: &Path) -> KResult<PathBuf> {
    fs::canonicalize(dir).map_err(|e| io_failure("resolve", dir, &e))
}

/// Resolve a client path to its components beneath `exports`. A
/// relative path is taken under the folder; an absolute one must lie
/// inside it (as given, or after resolving the folder's own symlinked
/// ancestry). Empty, `.` and `..` components and NUL are refused.
fn components_under(exports: &Path, raw: &str, what: &str) -> KResult<Vec<String>> {
    let outside = || {
        detail(
            StatusCode::BAD_REQUEST,
            format!("{what} must be a path inside {}", exports.display()),
        )
    };
    if raw.contains('\0') {
        return Err(outside());
    }
    let absolute = raw.starts_with('/');
    let text = raw.strip_prefix('/').unwrap_or(raw);
    let segments: Vec<&str> = text.split('/').collect();
    if segments
        .iter()
        .any(|s| s.is_empty() || *s == "." || *s == "..")
    {
        return Err(outside());
    }
    if !absolute {
        return Ok(segments.into_iter().map(str::to_owned).collect());
    }
    let path = Path::new(raw);
    let rest = match path.strip_prefix(exports) {
        Ok(rest) => rest.to_path_buf(),
        Err(_) => {
            let canonical = canonical_dir(exports)?;
            path.strip_prefix(&canonical)
                .map_err(|_| outside())?
                .to_path_buf()
        }
    };
    let parts: Vec<String> = rest
        .components()
        .map(|c| c.as_os_str().to_str().map(str::to_owned))
        .collect::<Option<_>>()
        .ok_or_else(outside)?;
    if parts.is_empty() {
        return Err(outside());
    }
    Ok(parts)
}

/// `name` without a trailing [`STRIPPED_SUFFIXES`] entry (ASCII case
/// ignored).
fn strip_archive_suffix(name: &str) -> &str {
    for suffix in STRIPPED_SUFFIXES {
        if name.len() >= suffix.len() {
            let split = name.len() - suffix.len();
            if name.is_char_boundary(split) && name[split..].eq_ignore_ascii_case(suffix) {
                return &name[..split];
            }
        }
    }
    name
}

/// Where an export is published.
#[derive(Debug, Clone)]
struct ExportTarget {
    /// Final archive path (as returned to the client).
    path: PathBuf,
    /// Its directory, inside the exports folder.
    dir: PathBuf,
    /// The archive root directory name: the output name without suffix.
    root: String,
}

/// The export target for `output` (blank: `<slug>-<stamp>.tar.gz`).
/// A named output's directories must already exist inside the exports
/// folder as real directories.
fn export_target(exports: &Path, output: &str, slug: &str, now: i64) -> KResult<ExportTarget> {
    let output = output.trim();
    let (dir, stem) = if output.is_empty() {
        let stamp = jiff::Timestamp::from_second(now)
            .map_err(|e| {
                eprintln!("hermes-agent dashboard: kanban transfer: bad clock {now}: {e}");
                board_error(BoardError::Storage)
            })?
            .strftime(STAMP_FORMAT)
            .to_string();
        (exports.to_path_buf(), format!("{slug}-{stamp}"))
    } else {
        let mut parts = components_under(exports, output, "output")?;
        let name = parts.pop().unwrap_or_default();
        let stem = strip_archive_suffix(&name).to_owned();
        if stem.is_empty() {
            return Err(detail(
                StatusCode::BAD_REQUEST,
                "output file name is required",
            ));
        }
        let mut dir = exports.to_path_buf();
        for part in parts {
            dir.push(part);
            match fs::symlink_metadata(&dir) {
                Ok(meta) if meta.file_type().is_dir() => {}
                Ok(_) => {
                    return Err(detail(
                        StatusCode::BAD_REQUEST,
                        format!("output directory is not a directory: {}", dir.display()),
                    ));
                }
                Err(error) if error.kind() == ErrorKind::NotFound => {
                    return Err(detail(
                        StatusCode::BAD_REQUEST,
                        format!("output directory does not exist: {}", dir.display()),
                    ));
                }
                Err(error) => return Err(io_failure("inspect", &dir, &error)),
            }
        }
        (dir, stem)
    };
    let path = dir.join(format!("{stem}{ARCHIVE_SUFFIX}"));
    Ok(ExportTarget {
        path,
        dir,
        root: stem,
    })
}

/// 409 when anything (a symlink included) already sits at `path`.
fn refuse_existing_output(path: &Path) -> KResult<()> {
    match fs::symlink_metadata(path) {
        Ok(_) => Err(existing_output(path)),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(io_failure("inspect", path, &error)),
    }
}

fn existing_output(path: &Path) -> Response {
    detail(
        StatusCode::CONFLICT,
        format!("export already exists: {}", path.display()),
    )
}

/// A private, uniquely named staging directory owned by one operation.
/// Dropping it removes exactly what the operation recorded creating —
/// files first, then directories (only when empty) — and logs anything
/// it could not remove; nothing else is ever touched.
struct Staging {
    root: PathBuf,
    files: Vec<PathBuf>,
    dirs: Vec<PathBuf>,
}

impl Staging {
    /// Create `<parent>/<prefix><pid>-<nanos>-<n>` (0700). A name that
    /// already exists is skipped; a pre-existing **symlink** there is
    /// refused outright, never followed.
    fn create(parent: &Path, prefix: &str) -> KResult<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.subsec_nanos());
        for _ in 0..MAX_STAGING_ATTEMPTS {
            let n = STAGING_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!("{prefix}{}-{nanos}-{n}", std::process::id()));
            match private_dir_builder().create(&path) {
                Ok(()) => {
                    return Ok(Self {
                        root: path.clone(),
                        files: Vec::new(),
                        dirs: vec![path],
                    });
                }
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                    if fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink()) {
                        return Err(board_error(storage(
                            "refusing pre-existing staging symlink",
                            &path,
                        )));
                    }
                }
                Err(error) => return Err(io_failure("create staging", &path, &error)),
            }
        }
        Err(board_error(storage("no free staging name", parent)))
    }

    /// Record a file this operation is about to create (or SQLite will
    /// create on its behalf).
    fn track_file(&mut self, path: PathBuf) {
        self.files.push(path);
    }

    /// Create (0700) and record a directory below the root.
    fn make_dir(&mut self, path: &Path) -> KResult<()> {
        private_dir_builder()
            .create(path)
            .map_err(|e| io_failure("create staging directory", path, &e))?;
        self.dirs.push(path.to_path_buf());
        Ok(())
    }

    /// Write a new private file (never following or replacing anything).
    fn write_file(&mut self, path: &Path, bytes: &[u8]) -> KResult<()> {
        self.track_file(path.to_path_buf());
        write_new_private_file(path, bytes).map_err(|e| io_failure("write staged file", path, &e))
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        for file in self.files.iter().rev() {
            match fs::remove_file(file) {
                Ok(()) => {}
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Err(error) => {
                    storage_io("clean staged file", file, &error);
                }
            }
        }
        for dir in self.dirs.iter().rev() {
            match fs::remove_dir(dir) {
                Ok(()) => {}
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Err(error) => {
                    storage_io("clean staging directory", dir, &error);
                }
            }
        }
    }
}

/// A `DirBuilder` making owner-only directories.
fn private_dir_builder() -> fs::DirBuilder {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        builder.mode(PRIVATE_DIR_MODE);
    }
    builder
}

/// Create `path` exclusively (`O_EXCL`: an existing entry, a symlink
/// included, is an error), mode 0600, write `bytes` and sync.
fn write_new_private_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options
            .mode(PRIVATE_FILE_MODE)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let mut file = options.open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

/// Publish `from` at `to` without ever replacing an existing entry:
/// `renameat2(RENAME_NOREPLACE)` where the kernel and filesystem
/// support it, otherwise an atomic hard link (which fails with
/// `AlreadyExists` rather than overwrite). Both paths share a
/// directory's filesystem. After a link the staged name remains for
/// the staging cleanup to remove.
fn publish_no_replace(from: &Path, to: &Path) -> std::io::Result<()> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        match rename_no_replace(from, to) {
            Ok(()) => return Ok(()),
            Err(error)
                if matches!(
                    error.raw_os_error(),
                    Some(libc::EINVAL | libc::ENOSYS | libc::EOPNOTSUPP)
                ) => {}
            Err(error) => return Err(error),
        }
    }
    fs::hard_link(from, to)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn rename_no_replace(from: &Path, to: &Path) -> std::io::Result<()> {
    use std::os::unix::ffi::OsStrExt as _;
    let invalid = || std::io::Error::new(ErrorKind::InvalidInput, "path holds a NUL byte");
    let from = std::ffi::CString::new(from.as_os_str().as_bytes()).map_err(|_| invalid())?;
    let to = std::ffi::CString::new(to.as_os_str().as_bytes()).map_err(|_| invalid())?;
    // SAFETY: both pointers come from live, NUL-terminated `CString`s
    // that outlive the call; `renameat2` only reads them.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_renameat2,
            libc::AT_FDCWD,
            from.as_ptr(),
            libc::AT_FDCWD,
            to.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

// --- Export ---

/// What a finished, staged export holds.
struct StagedExport {
    staging: Staging,
    archive: PathBuf,
    size: u64,
    counts: BTreeMap<String, i64>,
}

/// The board to export: a live board with a database. Unknown and
/// archived slugs are 400; a published board without a database 404.
fn export_board_ref(home: &Path, slug: &str) -> KResult<BoardRef> {
    let no_database = || {
        detail(
            StatusCode::NOT_FOUND,
            format!("board '{slug}' has no database"),
        )
    };
    match board_for_slug(home, slug) {
        Ok(board) => match entry(&board.db).map_err(board_error)? {
            Entry::File => Ok(board),
            Entry::Absent => Err(no_database()),
            Entry::Dir | Entry::Other => Err(board_error(storage(
                "board database is not a regular file",
                &board.db,
            ))),
        },
        Err(BoardError::Missing(_)) => {
            let metadata = home
                .join(KANBAN_DIR)
                .join(BOARDS_DIR)
                .join(slug)
                .join(METADATA_FILE);
            if entry(&metadata).map_err(board_error)? == Entry::File {
                Err(no_database())
            } else {
                Err(detail(
                    StatusCode::BAD_REQUEST,
                    BoardError::Missing(slug.to_owned()).to_string(),
                ))
            }
        }
        Err(error @ BoardError::Archived(_)) => {
            Err(detail(StatusCode::BAD_REQUEST, error.to_string()))
        }
        Err(error) => Err(board_error(error)),
    }
}

/// Is `name` safe to ship as an artifact name component? Dot files
/// (partial uploads, `.staging`), SQLite sidecars, and names the codec
/// would refuse are not.
fn shippable_name(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('.')
        && name.len() <= MAX_COMPONENT_BYTES
        && !name.contains(['/', '\\'])
        && !name.chars().any(char::is_control)
        && !SIDECAR_SUFFIXES.iter().any(|suffix| name.ends_with(suffix))
}

/// Epoch seconds of a file's modification time (`fallback` when the
/// platform cannot say).
fn mtime_of(meta: &fs::Metadata, fallback: i64) -> i64 {
    meta.modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .and_then(|elapsed| i64::try_from(elapsed.as_secs()).ok())
        .unwrap_or(fallback)
}

/// Reads artifacts under a canonical board directory, regular files
/// only, within a running byte budget (the codec's expanded cap).
struct ArtifactReader {
    root: PathBuf,
    budget: usize,
    now: i64,
    files: Vec<TarMember>,
}

impl ArtifactReader {
    /// Entries of `dir` (below the root), sorted; a missing directory is
    /// empty, a symlinked or non-directory one refuses the export.
    fn listing(&self, dir: &Path) -> KResult<Vec<(String, fs::FileType)>> {
        match entry(dir).map_err(board_error)? {
            Entry::Absent => return Ok(Vec::new()),
            Entry::Dir => {}
            Entry::File | Entry::Other => {
                return Err(board_error(storage(
                    "artifact path is not a directory",
                    dir,
                )));
            }
        }
        let mut names = Vec::new();
        for item in fs::read_dir(dir).map_err(|e| io_failure("list", dir, &e))? {
            let item = item.map_err(|e| io_failure("list", dir, &e))?;
            let kind = item
                .file_type()
                .map_err(|e| io_failure("inspect", dir, &e))?;
            match item.file_name().into_string() {
                Ok(name) if shippable_name(&name) => names.push((name, kind)),
                Ok(name) => eprintln!(
                    "hermes-agent dashboard: kanban export: skipping {name:?} in {}",
                    dir.display()
                ),
                Err(name) => eprintln!(
                    "hermes-agent dashboard: kanban export: skipping non-UTF-8 {name:?} in {}",
                    dir.display()
                ),
            }
        }
        names.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(names)
    }

    /// Read one regular file through the pinned confined reader and add
    /// it as `rel`. A file that vanished or turned into a symlink since
    /// listing is skipped (logged); one over `cap` is 413.
    fn add(&mut self, path: &Path, rel: String, cap: usize, cap_label: &str) -> KResult<()> {
        let data = match read_confined_file(&self.root, path, cap as u64) {
            Ok(data) => data,
            Err(ConfinedFileError::Missing | ConfinedFileError::Unavailable) => {
                eprintln!(
                    "hermes-agent dashboard: kanban export: skipping {} (gone or not a regular file)",
                    path.display()
                );
                return Ok(());
            }
            Err(ConfinedFileError::TooLarge) => {
                return Err(detail(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    format!("{rel:?} exceeds the {cap_label} size limit"),
                ));
            }
            Err(ConfinedFileError::Io(error)) => return Err(io_failure("read", path, &error)),
        };
        self.budget = self.budget.checked_sub(data.len()).ok_or_else(|| {
            detail(
                StatusCode::PAYLOAD_TOO_LARGE,
                "board archive exceeds the 128 MiB expanded size limit",
            )
        })?;
        let mtime = fs::symlink_metadata(path)
            .map(|meta| mtime_of(&meta, self.now))
            .unwrap_or(self.now);
        self.files.push(TarMember {
            name: rel,
            is_dir: false,
            mode: PRIVATE_FILE_MODE,
            mtime,
            data,
        });
        Ok(())
    }

    /// `attachments/<task>/<file>`: regular files in real task
    /// directories. Returns the number of files added.
    fn attachments(&mut self) -> KResult<i64> {
        let before = self.files.len();
        let root = self.root.join(ATTACHMENTS_DIR);
        for (task, kind) in self.listing(&root)? {
            if !kind.is_dir() {
                eprintln!(
                    "hermes-agent dashboard: kanban export: skipping non-directory attachments/{task}"
                );
                continue;
            }
            let task_dir = root.join(&task);
            for (name, kind) in self.listing(&task_dir)? {
                if !kind.is_file() {
                    eprintln!(
                        "hermes-agent dashboard: kanban export: skipping non-regular attachments/{task}/{name}"
                    );
                    continue;
                }
                self.add(
                    &task_dir.join(&name),
                    format!("{ATTACHMENTS_DIR}/{task}/{name}"),
                    MAX_ATTACHMENT_BYTES,
                    "25 MiB attachment",
                )?;
            }
        }
        Ok((self.files.len() - before) as i64)
    }

    /// `logs/<leaf>`: regular files only. Returns the number added.
    fn logs(&mut self) -> KResult<i64> {
        let before = self.files.len();
        let root = self.root.join(LOGS_DIR);
        for (name, kind) in self.listing(&root)? {
            if !kind.is_file() {
                eprintln!(
                    "hermes-agent dashboard: kanban export: skipping non-regular logs/{name}"
                );
                continue;
            }
            let budget = self.budget;
            self.add(
                &root.join(&name),
                format!("{LOGS_DIR}/{name}"),
                budget,
                "128 MiB expanded",
            )?;
        }
        Ok((self.files.len() - before) as i64)
    }
}

/// The board metadata an export ships: display fields only.
fn export_meta(board: &BoardRef) -> (String, Value) {
    let meta = read_meta(board);
    let value = json!({
        "slug": meta.slug,
        "name": meta.name,
        "description": meta.description,
        "icon": meta.icon,
        "color": meta.color,
        "created_at": meta.created_at,
        "archived": false,
        "default_workdir": Value::Null,
        "project_id": Value::Null,
    });
    (meta.name, value)
}

/// Snapshot, collect, encode and stage the export of `slug` (under
/// shared lifecycle access, held by the caller).
fn stage_export(
    home: &Path,
    slug: &str,
    target: &ExportTarget,
    body: &ExportBody,
    now: i64,
) -> KResult<StagedExport> {
    let board = export_board_ref(home, slug)?;
    let db = open_board(&board).map_err(board_error)?;
    let mut staging = Staging::create(&target.dir, EXPORT_STAGING_PREFIX)?;

    let snapshot = staging.root.join(DB_FILE);
    for suffix in SIDECAR_SUFFIXES {
        staging.track_file(staging.root.join(format!("{DB_FILE}{suffix}")));
    }
    staging.track_file(snapshot.clone());
    let mut counts = snapshot_board(&db, &snapshot, now).map_err(storage_error)?;
    drop(db);
    let size = fs::metadata(&snapshot)
        .map_err(|e| io_failure("inspect snapshot", &snapshot, &e))?
        .len();
    if size > MAX_EXPANDED_BYTES as u64 {
        return Err(detail(
            StatusCode::PAYLOAD_TOO_LARGE,
            "board archive exceeds the 128 MiB expanded size limit",
        ));
    }
    let db_bytes = fs::read(&snapshot).map_err(|e| io_failure("read snapshot", &snapshot, &e))?;

    let canonical = canonical_dir(&board.dir)?;
    let mut reader = ArtifactReader {
        root: canonical,
        budget: MAX_EXPANDED_BYTES.saturating_sub(db_bytes.len()),
        now,
        files: Vec::new(),
    };
    let attachment_files = if body.attachments {
        reader.attachments()?
    } else {
        0
    };
    let log_files = if body.logs { reader.logs()? } else { 0 };
    counts.insert("attachment_files".to_owned(), attachment_files);
    counts.insert("log_files".to_owned(), log_files);

    let (board_name, meta) = export_meta(&board);
    let manifest = json!({
        "format": ARCHIVE_FORMAT,
        "format_version": ARCHIVE_FORMAT_VERSION,
        "board": slug,
        "board_name": board_name,
        "exported_at": now,
        "hermes_version": env!("CARGO_PKG_VERSION"),
        "includes": { "attachments": body.attachments, "logs": body.logs },
        "counts": counts,
    });
    let mut files = reader.files;
    files.sort_by(|a, b| a.name.cmp(&b.name));
    let encoded = encode_board_archive(&BoardArchive {
        root: target.root.clone(),
        manifest,
        meta,
        db: db_bytes,
        files,
    })?;
    let archive = staging.root.join(STAGED_ARCHIVE);
    staging.write_file(&archive, &encoded)?;
    Ok(StagedExport {
        staging,
        archive,
        size: encoded.len() as u64,
        counts,
    })
}

/// `POST /boards/{slug}/export`.
async fn export_board(
    State(state): State<DashboardState>,
    slug: Result<AxPath<String>, PathRejection>,
    body: Result<Json<ExportBody>, JsonRejection>,
) -> Response {
    respond(export_response(state, slug, body).await)
}

async fn export_response(
    state: DashboardState,
    slug: Result<AxPath<String>, PathRejection>,
    body: Result<Json<ExportBody>, JsonRejection>,
) -> KResult<Value> {
    let slug = require_slug(&path_params(slug)?)?;
    let body = json_body(body)?;
    blocking(move || {
        let home = profile_home(&state, None)?;
        let now = unix_now()?;
        let exports = exports_dir(&home)?;
        let target = export_target(&exports, body.output.as_deref().unwrap_or(""), &slug, now)?;
        refuse_existing_output(&target.path)?;
        let staged = {
            let mut lifecycle = board_lifecycle_lock(&home).map_err(board_error)?;
            lifecycle
                .with_shared(|| stage_export(&home, &slug, &target, &body, now))
                .map_err(board_error)??
        };
        match publish_no_replace(&staged.archive, &target.path) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                return Err(existing_output(&target.path));
            }
            Err(error) => return Err(io_failure("publish export", &target.path, &error)),
        }
        let StagedExport {
            staging,
            size,
            counts,
            ..
        } = staged;
        drop(staging);
        Ok(json!({
            "board": slug,
            "archive": target.path.display().to_string(),
            "size": size,
            "counts": counts,
        }))
    })
    .await
}

// --- Import ---

/// A slug made from free text (an archive root): ASCII-lowercased,
/// every other character `-`, leading `-`/`_` dropped, at most 64.
fn sanitize_slug(raw: &str) -> String {
    let mapped: String = raw
        .chars()
        .map(|c| {
            let c = c.to_ascii_lowercase();
            if c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed: String = mapped
        .trim_start_matches(['-', '_'])
        .chars()
        .take(64)
        .collect();
    match normalize_slug(&trimmed) {
        Ok(Some(slug)) => slug,
        _ => FALLBACK_IMPORT_SLUG.to_owned(),
    }
}

/// The slug the import asks for: the override, else the manifest's
/// board, else the (sanitized) archive root.
fn requested_slug(override_slug: Option<String>, archive: &BoardArchive) -> String {
    if let Some(slug) = override_slug {
        return slug;
    }
    archive
        .manifest
        .get("board")
        .and_then(Value::as_str)
        .and_then(|raw| normalize_slug(raw).ok().flatten())
        .unwrap_or_else(|| sanitize_slug(&archive.root))
}

/// Reserve the first free slug for `requested` by creating its empty
/// directory (0700) under `boards` — under exclusive lifecycle access,
/// held by the caller. `default` is always taken; so is any existing
/// entry (a live board, a tombstone, a stub, a symlink).
fn reserve_slug(boards: &Path, requested: &str) -> KResult<String> {
    let stem: String = requested.chars().take(MAX_SLUG_STEM).collect();
    let candidates = std::iter::once(requested.to_owned())
        .chain((2..=MAX_SLUG_SUFFIX).map(|n| format!("{stem}-{n}")));
    for candidate in candidates {
        if candidate == DEFAULT_BOARD {
            continue;
        }
        let dir = boards.join(&candidate);
        match private_dir_builder().create(&dir) {
            Ok(()) => return Ok(candidate),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => return Err(io_failure("reserve board", &dir, &error)),
        }
    }
    Err(detail(
        StatusCode::CONFLICT,
        format!("no free board slug for '{requested}'"),
    ))
}

/// A reserved, still unpublished board directory: removed on drop
/// while it is empty (never anything inside it).
struct Reservation {
    dir: PathBuf,
    published: bool,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if self.published {
            return;
        }
        match fs::remove_dir(&self.dir) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => {
                storage_io("release board reservation", &self.dir, &error);
            }
        }
    }
}

/// A display string from archive metadata, capped.
fn display_text(object: Option<&Map<String, Value>>, key: &str) -> Option<String> {
    object
        .and_then(|o| o.get(key))
        .and_then(Value::as_str)
        .map(|text| text.chars().take(MAX_DISPLAY_CHARS).collect())
}

/// The `board.json` an import writes: the archive's display fields
/// only, under the new slug, unarchived, with no workdir or project.
fn imported_meta(archive: &BoardArchive, slug: &str, now: i64) -> Map<String, Value> {
    let source = archive.meta.as_object();
    let name = display_text(source, "name")
        .map(|name| name.trim().to_owned())
        .filter(|name| !name.is_empty())
        .or_else(|| {
            archive
                .manifest
                .get("board_name")
                .and_then(Value::as_str)
                .map(|name| name.trim().chars().take(MAX_DISPLAY_CHARS).collect())
                .filter(|name: &String| !name.is_empty())
        })
        .unwrap_or_else(|| title_from_slug(slug));
    let created_at = source
        .and_then(|o| o.get("created_at"))
        .and_then(epoch_seconds)
        .unwrap_or(now);
    let mut object = Map::new();
    object.insert("slug".to_owned(), Value::from(slug));
    object.insert("name".to_owned(), Value::from(name));
    for key in ["description", "icon", "color"] {
        object.insert(
            key.to_owned(),
            Value::from(display_text(source, key).unwrap_or_default()),
        );
    }
    object.insert("default_workdir".to_owned(), Value::Null);
    object.insert("project_id".to_owned(), Value::Null);
    object.insert("created_at".to_owned(), Value::from(created_at));
    object.insert("archived".to_owned(), Value::Bool(false));
    object
}

/// A kanban failure while committing archive rows: the archive's own
/// shape problems are 400, everything else the scrubbed 500.
fn import_error(error: KanbanError) -> Response {
    match error {
        KanbanError::InvalidInput(message) => detail(
            StatusCode::BAD_REQUEST,
            format!("invalid board archive: {message}"),
        ),
        error @ KanbanError::UnsupportedSchemaVersion { .. } => detail(
            StatusCode::BAD_REQUEST,
            format!("invalid board archive: {error}"),
        ),
        other => storage_error(other),
    }
}

/// What the staged import produced.
struct StagedImport {
    board_dir: PathBuf,
    name: String,
    counts: BTreeMap<String, i64>,
    restored: i64,
    parked: i64,
    warnings: Vec<String>,
}

/// Stage every file of `archive` under `staging`, commit its rows into
/// a fresh board database there, and write the display metadata.
fn stage_import(
    staging: &mut Staging,
    archive: &BoardArchive,
    final_dir: &Path,
    slug: &str,
    now: i64,
) -> KResult<StagedImport> {
    if !archive.db.starts_with(SQLITE_HEADER) {
        return Err(detail(
            StatusCode::BAD_REQUEST,
            "invalid board archive: kanban.db is not a SQLite database",
        ));
    }
    let incoming = staging.root.join(INCOMING_DB);
    staging.write_file(&incoming, &archive.db)?;

    let board_dir = staging.root.join(STAGED_BOARD);
    staging.make_dir(&board_dir)?;
    for file in &archive.files {
        // The codec validated every name: `attachments/<task>/<file>`
        // or `logs/<leaf>`, plain components only.
        let mut parts: Vec<&str> = file.name.split('/').collect();
        let leaf = parts.pop().unwrap_or_default();
        let mut dir = board_dir.clone();
        for part in parts {
            dir.push(part);
            if entry(&dir).map_err(board_error)? == Entry::Absent {
                staging.make_dir(&dir)?;
            }
        }
        staging.write_file(&dir.join(leaf), &file.data)?;
    }

    let db_path = board_dir.join(DB_FILE);
    for suffix in SIDECAR_SUFFIXES {
        staging.track_file(board_dir.join(format!("{DB_FILE}{suffix}")));
    }
    staging.track_file(db_path.clone());
    let db = KanbanDb::open(&db_path).map_err(storage_error)?;
    let rows = import_board_rows(&incoming, &db, final_dir, &board_dir, slug, now)
        .map_err(import_error)?;
    drop(db);

    let meta = imported_meta(archive, slug, now);
    let name = meta
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let bytes = serde_json::to_vec_pretty(&meta).map_err(|error| {
        eprintln!("hermes-agent dashboard: kanban import: serialize metadata failed: {error}");
        board_error(BoardError::Storage)
    })?;
    staging.write_file(&board_dir.join(METADATA_FILE), &bytes)?;
    Ok(StagedImport {
        board_dir,
        name,
        counts: rows.counts,
        restored: rows.restored,
        parked: rows.parked,
        warnings: rows.warnings,
    })
}

/// Move the staged board onto its empty reservation — under exclusive
/// lifecycle access, held by the caller. On unix `rename(2)` replaces
/// an empty directory atomically and refuses a non-empty one, so a
/// board created there meanwhile is never overwritten.
fn publish_board(staged: &Path, reserved: &Path, slug: &str) -> KResult<()> {
    #[cfg(not(unix))]
    if let Err(error) = fs::remove_dir(reserved)
        && error.kind() != ErrorKind::NotFound
    {
        return Err(taken_meanwhile(slug, reserved, &error));
    }
    fs::rename(staged, reserved).map_err(|error| taken_meanwhile(slug, reserved, &error))
}

fn taken_meanwhile(slug: &str, reserved: &Path, error: &std::io::Error) -> Response {
    let not_empty = matches!(
        error.kind(),
        ErrorKind::DirectoryNotEmpty | ErrorKind::AlreadyExists
    );
    if not_empty {
        eprintln!(
            "hermes-agent dashboard: kanban import: board directory {} was filled during import",
            reserved.display()
        );
        detail(
            StatusCode::CONFLICT,
            format!("board '{slug}' was created during the import"),
        )
    } else {
        io_failure("publish imported board", reserved, error)
    }
}

/// `POST /boards/import` (registered on `POST /boards/{slug}`; every
/// other segment is 405, as no other board `POST` exists).
async fn import_board(
    State(state): State<DashboardState>,
    slug: Result<AxPath<String>, PathRejection>,
    body: Result<Json<ImportBody>, JsonRejection>,
) -> Response {
    match slug {
        Ok(AxPath(segment)) if segment == IMPORT_SEGMENT => {}
        _ => {
            let mut response = detail(StatusCode::METHOD_NOT_ALLOWED, "Method Not Allowed");
            response.headers_mut().insert(
                axum::http::header::ALLOW,
                axum::http::HeaderValue::from_static(BOARD_PATH_ALLOW),
            );
            return response;
        }
    }
    respond(import_response(state, body).await)
}

async fn import_response(
    state: DashboardState,
    body: Result<Json<ImportBody>, JsonRejection>,
) -> KResult<Value> {
    let body = json_body(body)?;
    let raw = body.archive.trim().to_owned();
    if raw.is_empty() {
        return Err(detail(StatusCode::BAD_REQUEST, ARCHIVE_REQUIRED_DETAIL));
    }
    let override_slug = match body.slug.as_deref().map(str::trim) {
        None | Some("") => None,
        Some(raw) => Some(require_slug(raw)?),
    };
    let switch = body.switch;
    blocking(move || {
        let home = profile_home(&state, None)?;
        let now = unix_now()?;
        let exports = exports_dir(&home)?;
        let parts = components_under(&exports, &raw, "archive")?;
        let shown = parts.iter().fold(exports.clone(), |p, part| p.join(part));
        let canonical = canonical_dir(&exports)?;
        let target = parts.iter().fold(canonical.clone(), |p, part| p.join(part));
        let bytes = match read_confined_file(&canonical, &target, MAX_COMPRESSED_BYTES as u64) {
            Ok(bytes) => bytes,
            Err(ConfinedFileError::Missing) => {
                return Err(detail(
                    StatusCode::NOT_FOUND,
                    format!("archive not found: {}", shown.display()),
                ));
            }
            Err(ConfinedFileError::Unavailable) => {
                return Err(detail(
                    StatusCode::BAD_REQUEST,
                    format!("archive is not a regular file: {}", shown.display()),
                ));
            }
            Err(ConfinedFileError::TooLarge) => {
                return Err(detail(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "board archive exceeds the 128 MiB compressed size limit",
                ));
            }
            Err(ConfinedFileError::Io(error)) => return Err(io_failure("read", &shown, &error)),
        };
        let archive = decode_board_archive(&bytes)?;
        drop(bytes);
        let requested = requested_slug(override_slug, &archive);

        let boards = boards_dir(&home)?;
        let slug = board_lifecycle_lock(&home)
            .map_err(board_error)?
            .with_exclusive(|| reserve_slug(&boards, &requested))
            .map_err(board_error)??;
        let final_dir = boards.join(&slug);
        let mut reservation = Reservation {
            dir: final_dir.clone(),
            published: false,
        };
        let mut staging = Staging::create(&boards, &format!("{IMPORT_STAGING_PREFIX}{slug}-"))?;
        let staged = stage_import(&mut staging, &archive, &final_dir, &slug, now)?;
        board_lifecycle_lock(&home)
            .map_err(board_error)?
            .with_exclusive(|| publish_board(&staged.board_dir, &final_dir, &slug))
            .map_err(board_error)??;
        reservation.published = true;
        drop(staging);

        let activated = if switch {
            set_current_board(&home, &slug)?;
            true
        } else {
            false
        };
        let current = select_board(&home, None).map_err(board_error)?.slug;
        let manifest = &archive.manifest;
        Ok(json!({
            "board": slug,
            "requested_board": requested,
            "renamed": slug != requested,
            "name": staged.name,
            "path": final_dir.display().to_string(),
            "db_path": final_dir.join(DB_FILE).display().to_string(),
            "source": {
                "board": manifest.get("board").and_then(Value::as_str),
                "exported_at": manifest.get("exported_at").and_then(epoch_seconds),
                "hermes_version": manifest.get("hermes_version").and_then(Value::as_str),
            },
            "counts": staged.counts,
            "attachments_restored": staged.restored,
            "tasks_parked": staged.parked,
            "warnings": staged.warnings,
            "activated": activated,
            "current": current,
        }))
    })
    .await
}

/// The transfer routes, by exact full path.
pub fn routes() -> Router<DashboardState> {
    Router::new()
        .route(EXPORT_PATH, post(export_board))
        .route(BOARD_PATH, post(import_board))
}

#[cfg(test)]
mod tests {
    use crate::dashboard_api::DashboardState;
    use crate::kanban_archive::decode_board_archive;
    use crate::state::RuntimeState;
    use hermes_kanban::{CreateTask, KanbanDb, StoreAttachment};
    use serde_json::{Value, json};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    async fn serve(home: &Path) -> String {
        let state: DashboardState = Arc::new(RuntimeState::new(31337, home.to_path_buf()));
        let app = crate::dashboard_api_kanban::routes().with_state(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}/api/plugins/kanban")
    }

    async fn send(request: reqwest::RequestBuilder) -> (u16, Value) {
        let response = request.send().await.expect("transport");
        let status = response.status().as_u16();
        let body = response.json::<Value>().await.unwrap_or(Value::Null);
        (status, body)
    }

    async fn post(url: &str, body: Value) -> (u16, Value) {
        send(reqwest::Client::new().post(url).json(&body)).await
    }

    async fn get(url: &str) -> (u16, Value) {
        send(reqwest::Client::new().get(url)).await
    }

    /// Names in `dir` that start with `prefix` (staging leftovers).
    fn leftovers(dir: &Path, prefix: &str) -> Vec<String> {
        match fs::read_dir(dir) {
            Ok(listing) => listing
                .filter_map(Result::ok)
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|name| name.starts_with(prefix))
                .collect(),
            Err(_) => Vec::new(),
        }
    }

    #[tokio::test]
    async fn board_transfer_http_roundtrip() {
        let root = tempfile::tempdir().expect("tempdir");
        let home = root.path().join("home");
        fs::create_dir_all(&home).expect("home");
        let exports: PathBuf = home.join("kanban").join("board-exports");
        let boards_dir = home.join("kanban").join("boards");
        let base = serve(&home).await;

        // The default board has no database yet: 404, and nothing created.
        let (status, body) = post(&format!("{base}/boards/default/export"), json!({})).await;
        assert_eq!(status, 404, "{body}");
        assert!(
            !home.join("kanban.db").exists(),
            "export never creates a db"
        );

        // Unknown and malformed export slugs are 400.
        let (status, body) = post(&format!("{base}/boards/ghost/export"), json!({})).await;
        assert_eq!(status, 400, "{body}");
        assert_eq!(body, json!({ "detail": "board 'ghost' does not exist" }));
        let (status, body) = post(&format!("{base}/boards/Bad%20Slug!/export"), json!({})).await;
        assert_eq!(status, 400, "{body}");

        // A board with one card, an attachment and a worker log.
        let (status, body) = post(
            &format!("{base}/boards"),
            json!({ "slug": "ops", "name": "Ops Board", "description": "the ops board",
                    "icon": "rocket", "color": "#336699" }),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        let ops_dir = boards_dir.join("ops");
        let task_id = {
            let db = KanbanDb::open_existing(&ops_dir.join("kanban.db")).expect("ops db");
            let id = db
                .create_task(
                    &CreateTask {
                        title: "Ship the release".to_owned(),
                        ..CreateTask::default()
                    },
                    1_700_000_000,
                )
                .expect("create task")
                .id;
            let task_dir = ops_dir.join("attachments").join(&id);
            fs::create_dir_all(&task_dir).expect("attachment dir");
            fs::write(task_dir.join("notes.txt"), b"release notes").expect("attachment");
            // A partial upload and a symlink are never exported.
            fs::write(task_dir.join(".upload.tmp-1-ab"), b"partial").expect("partial");
            #[cfg(unix)]
            std::os::unix::fs::symlink("/etc/hostname", task_dir.join("link.txt"))
                .expect("symlink");
            let stored = task_dir.join("notes.txt").display().to_string();
            db.store_attachment(
                &id,
                &StoreAttachment {
                    filename: "notes.txt",
                    stored_path: &stored,
                    content_type: Some("text/plain"),
                    size: 13,
                    uploaded_by: Some("tester"),
                },
                1_700_000_001,
            )
            .expect("store attachment");
            fs::create_dir_all(ops_dir.join("logs")).expect("logs");
            fs::write(
                ops_dir.join("logs").join(format!("{id}.log")),
                b"log line\n",
            )
            .expect("log");
            id
        };
        // Board metadata carries machine-local fields export must clear.
        let mut meta: serde_json::Map<String, Value> =
            serde_json::from_slice(&fs::read(ops_dir.join("board.json")).expect("read meta"))
                .expect("meta json");
        meta.insert("default_workdir".to_owned(), json!("/work/ops"));
        meta.insert("project_id".to_owned(), json!("p_secret"));
        meta.insert("db_path".to_owned(), json!("/elsewhere/kanban.db"));
        fs::write(
            ops_dir.join("board.json"),
            serde_json::to_vec(&meta).expect("meta bytes"),
        )
        .expect("write meta");

        // --- Export with the defaults: attachments yes, logs no.
        let (status, exported) = post(&format!("{base}/boards/ops/export"), json!({})).await;
        assert_eq!(status, 200, "{exported}");
        assert_eq!(exported["board"], "ops");
        let archive = PathBuf::from(exported["archive"].as_str().expect("archive path"));
        assert_eq!(archive.parent(), Some(exports.as_path()), "{exported}");
        let name = archive.file_name().and_then(|n| n.to_str()).expect("name");
        assert!(
            name.starts_with("ops-") && name.ends_with(".tar.gz"),
            "{name}"
        );
        // `ops-YYYYMMDD-HHMMSS.tar.gz`
        assert_eq!(name.len(), "ops-".len() + 15 + ".tar.gz".len(), "{name}");
        let bytes = fs::read(&archive).expect("read archive");
        assert_eq!(exported["size"], bytes.len() as u64);
        assert_eq!(exported["counts"]["tasks"], 1);
        assert_eq!(exported["counts"]["task_attachments"], 1);
        assert_eq!(exported["counts"]["attachment_files"], 1);
        assert_eq!(exported["counts"]["log_files"], 0);
        let decoded = decode_board_archive(&bytes).expect("decode export");
        assert_eq!(decoded.manifest["board"], "ops");
        assert_eq!(decoded.manifest["board_name"], "Ops Board");
        assert_eq!(
            decoded.manifest["includes"],
            json!({ "attachments": true, "logs": false })
        );
        assert_eq!(decoded.meta["default_workdir"], Value::Null);
        assert_eq!(decoded.meta["project_id"], Value::Null);
        assert!(decoded.meta.get("db_path").is_none(), "{}", decoded.meta);
        let names: Vec<&str> = decoded.files.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, vec![format!("attachments/{task_id}/notes.txt")]);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = fs::metadata(&archive).expect("meta").permissions().mode();
            assert_eq!(mode & 0o777, 0o600, "archive is private");
        }

        // Named output: suffix canonicalized, logs included, and an
        // existing output is never overwritten (409).
        let (status, named) = post(
            &format!("{base}/boards/ops/export"),
            json!({ "output": "weekly.tgz", "logs": true }),
        )
        .await;
        assert_eq!(status, 200, "{named}");
        assert_eq!(
            named["archive"],
            exports.join("weekly.tar.gz").display().to_string()
        );
        assert_eq!(named["counts"]["log_files"], 1);
        let before = fs::read(exports.join("weekly.tar.gz")).expect("weekly");
        let (status, body) = post(
            &format!("{base}/boards/ops/export"),
            json!({ "output": exports.join("weekly.tar.gz").display().to_string() }),
        )
        .await;
        assert_eq!(status, 409, "{body}");
        assert_eq!(
            fs::read(exports.join("weekly.tar.gz")).expect("weekly"),
            before
        );

        // Outputs outside the exports folder are refused.
        for output in ["../escape", "/tmp/escape.tar.gz", "sub/../../x", "./x"] {
            let (status, body) = post(
                &format!("{base}/boards/ops/export"),
                json!({ "output": output }),
            )
            .await;
            assert_eq!(status, 400, "{output}: {body}");
        }
        assert!(!home.join("kanban").join("escape.tar.gz").exists());

        // Concurrent identical outputs: one wins, the loser is 409 and
        // the winner's archive is intact.
        let url = format!("{base}/boards/ops/export");
        let (first, second) = tokio::join!(
            post(&url, json!({ "output": "race" })),
            post(&url, json!({ "output": "race" }))
        );
        let mut statuses = [first.0, second.0];
        statuses.sort_unstable();
        assert_eq!(statuses, [200, 409], "{first:?} {second:?}");
        let winner = if first.0 == 200 { &first.1 } else { &second.1 };
        let raced = fs::read(exports.join("race.tar.gz")).expect("race archive");
        assert_eq!(winner["size"], raced.len() as u64);
        decode_board_archive(&raced).expect("winner archive decodes");

        // --- Import: blank, missing and escaping archive paths.
        let import = format!("{base}/boards/import");
        assert_eq!(
            post(&import, json!({ "archive": "   " })).await,
            (400, json!({ "detail": "archive path is required" }))
        );
        let (status, body) = post(&import, json!({ "archive": "absent.tar.gz" })).await;
        assert_eq!(status, 404, "{body}");
        assert_eq!(
            body,
            json!({ "detail": format!(
                "archive not found: {}",
                exports.join("absent.tar.gz").display()
            ) })
        );
        for outside in ["/etc/passwd", "../boards/ops/board.json", "a/./b"] {
            let (status, body) = post(&import, json!({ "archive": outside })).await;
            assert_eq!(status, 400, "{outside}: {body}");
        }
        // A file that is not a board archive is 400 and leaves no board.
        fs::write(exports.join("junk.tar.gz"), b"not gzip at all").expect("junk");
        let (status, body) = post(&import, json!({ "archive": "junk.tar.gz" })).await;
        assert_eq!(status, 400, "{body}");

        // --- Import the export back: 'ops' is taken, so 'ops-2'.
        let (status, imported) =
            post(&import, json!({ "archive": archive.display().to_string() })).await;
        assert_eq!(status, 200, "{imported}");
        assert_eq!(imported["board"], "ops-2");
        assert_eq!(imported["requested_board"], "ops");
        assert_eq!(imported["renamed"], true);
        assert_eq!(imported["name"], "Ops Board");
        let ops2 = boards_dir.join("ops-2");
        assert_eq!(imported["path"], ops2.display().to_string());
        assert_eq!(
            imported["db_path"],
            ops2.join("kanban.db").display().to_string()
        );
        assert_eq!(imported["source"]["board"], "ops");
        assert!(imported["source"]["exported_at"].is_i64(), "{imported}");
        assert_eq!(
            imported["source"]["hermes_version"],
            env!("CARGO_PKG_VERSION")
        );
        assert_eq!(imported["counts"]["tasks"], 1);
        assert_eq!(imported["attachments_restored"], 1);
        assert_eq!(imported["tasks_parked"], 0);
        assert_eq!(imported["warnings"], json!([]));
        assert_eq!(imported["activated"], false);
        assert_eq!(imported["current"], "default");
        let restored = ops2.join("attachments").join(&task_id).join("notes.txt");
        assert_eq!(fs::read(&restored).expect("restored"), b"release notes");
        let ops2_meta: Value =
            serde_json::from_slice(&fs::read(ops2.join("board.json")).expect("meta"))
                .expect("meta json");
        assert_eq!(ops2_meta["name"], "Ops Board");
        assert_eq!(ops2_meta["icon"], "rocket");
        assert_eq!(ops2_meta["default_workdir"], Value::Null);
        assert_eq!(ops2_meta["project_id"], Value::Null);
        assert!(ops2_meta.get("db_path").is_none(), "{ops2_meta}");

        // 'default' is always taken; switch activates the new board and
        // its card is what the dashboard now serves with no selector.
        let (status, again) = post(
            &import,
            json!({ "archive": name, "slug": "Default", "switch": true }),
        )
        .await;
        assert_eq!(status, 200, "{again}");
        assert_eq!(again["board"], "default-2");
        assert_eq!(again["requested_board"], "default");
        assert_eq!(again["renamed"], true);
        assert_eq!(again["activated"], true);
        assert_eq!(again["current"], "default-2");
        let (status, drawer) = get(&format!("{base}/tasks/{task_id}")).await;
        assert_eq!(status, 200, "{drawer}");
        assert_eq!(drawer["task"]["title"], "Ship the release");
        let attachments = drawer["attachments"].as_array().expect("attachments");
        assert_eq!(attachments.len(), 1, "{drawer}");
        assert_eq!(
            attachments[0]["stored_path"],
            boards_dir
                .join("default-2")
                .join("attachments")
                .join(&task_id)
                .join("notes.txt")
                .display()
                .to_string()
        );
        // The imported board is listed with its card count.
        let (status, listed) = get(&format!("{base}/boards")).await;
        assert_eq!(status, 200, "{listed}");
        assert_eq!(listed["current"], "default-2");
        let slugs: Vec<&str> = listed["boards"]
            .as_array()
            .expect("boards")
            .iter()
            .filter_map(|b| b["slug"].as_str())
            .collect();
        assert!(
            slugs.contains(&"ops-2") && slugs.contains(&"default-2"),
            "{listed}"
        );

        // An invalid override slug is 400 and creates nothing.
        let (status, body) = post(&import, json!({ "archive": name, "slug": "../x" })).await;
        assert_eq!(status, 400, "{body}");

        // The import route does not shadow a board slugged `import`:
        // its switch and export ...
        let (status, body) = post(&format!("{base}/boards"), json!({ "slug": "import" })).await;
        assert_eq!(status, 200, "{body}");
        let (status, body) = post(&format!("{base}/boards/import/switch"), json!({})).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["current"], "import");
        let (status, body) = post(
            &format!("{base}/boards/import/export"),
            json!({ "output": "import-board" }),
        )
        .await;
        assert_eq!(status, 200, "{body}");

        // ... nor its edit and removal: only POST is the import route.
        let (status, body) = send(
            reqwest::Client::new()
                .patch(format!("{base}/boards/import"))
                .json(&json!({ "name": "Import Board" })),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["board"]["name"], "Import Board");
        // POST on any other board path is not a route.
        let (status, body) = post(&format!("{base}/boards/ops"), json!({ "archive": "x" })).await;
        assert_eq!(status, 405, "{body}");
        // No staging is left behind by any success or failure above.
        assert_eq!(leftovers(&boards_dir, "."), Vec::<String>::new());
        assert_eq!(leftovers(&exports, "."), Vec::<String>::new());
        assert!(!boards_dir.join("ops-3").exists());

        // A symlinked exports folder is refused, never followed.
        #[cfg(unix)]
        {
            let other = root.path().join("other-home");
            let outside = root.path().join("outside");
            fs::create_dir_all(other.join("kanban")).expect("other kanban");
            fs::create_dir_all(&outside).expect("outside");
            std::os::unix::fs::symlink(&outside, other.join("kanban").join("board-exports"))
                .expect("exports symlink");
            drop(KanbanDb::open(&other.join("kanban.db")).expect("other default db"));
            let other_base = serve(&other).await;
            let (status, body) =
                post(&format!("{other_base}/boards/default/export"), json!({})).await;
            assert_eq!(status, 500, "{body}");
            let (status, body) = post(
                &format!("{other_base}/boards/import"),
                json!({ "archive": "x.tar.gz" }),
            )
            .await;
            assert_eq!(status, 500, "{body}");
            assert_eq!(
                fs::read_dir(&outside).expect("outside").count(),
                0,
                "nothing written through the symlink"
            );
        }
    }
}
