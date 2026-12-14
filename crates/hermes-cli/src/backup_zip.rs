//! Whole-home zip backup (`hermes backup`) and quick state
//! snapshots (`hermes backup --quick`), ported from the Python
//! `hermes_cli/backup.py` walk/exclusion policy and
//! `hermes_cli/backup_sqlite.py` WAL-safe copy semantics.
//!
//! Binding owner decisions that differ from Python:
//! - Any database or zip failure discards the partial archive and
//!   fails the run (Python keeps an incomplete archive); a
//!   pre-existing destination file is never touched and no
//!   `*.partial*` sibling survives a failed run.
//! - External memory-provider paths (`backup_paths()` outside the
//!   profile home) are omitted entirely; the caller prints a
//!   not-included note instead of archiving faked `_external/`
//!   members.
//! - `--routines-paused` is refused in `main.rs` before any scan
//!   (phase A); this module never writes paused routine stores.
//!
//! The archive root is always the selected Rust profile home
//! passed in by the caller (`EffectivePaths::profile_home`) —
//! never the Python live home and never sibling profiles.
//! Secrets inside the profile (`.env`, `auth.json`, vault files)
//! are included, as in Python; reporting here prints only file
//! names, counts, and sizes, never secret values.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime};

use hermes_store::portability::{PortabilityResult, open_backup_source};

/// Directory names pruned at any depth (Python `_EXCLUDED_DIRS`),
/// except `hermes-agent`, which is pruned only at the archive root.
const EXCLUDED_DIRS: &[&str] = &[
    "hermes-agent",
    "__pycache__",
    ".git",
    "node_modules",
    "backups",
    "state-snapshots",
    "checkpoints",
    // Claims on running conversations: empty files that come and go.
    "state.db.turns",
    "browser-profiles",
    "browser-profile",
    ".venv",
    "venv",
    "site-packages",
    ".cache",
    ".tox",
    ".nox",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
];

/// Regenerable trees pruned only at a profile-home root
/// (Python `_EXCLUDED_ROOT_DIRS` = `LOCAL_RUNTIME_ROOT_DIRS`
/// `{models, runtimes, node}` plus `PM_RUNTIME_ROOT_DIRS`
/// `{installs, tools, cache}` minus `cache`).
const EXCLUDED_ROOT_DIRS: &[&str] = &["models", "runtimes", "node", "installs", "tools"];

/// Root-scoped backup-only exclusions (Python
/// `_EXCLUDED_BACKUP_ROOT_DIRS`): the Browser Use profile dir
/// plus the secret-value cache files at a home root
/// (`SECRET_CACHE_FILES` in `home_data_layout.py`).
const EXCLUDED_BACKUP_ROOT_DIRS: &[&str] = &[
    "browser_profiles",
    "bws_cache.json",
    "bws_cache.enc.json",
    "op_cache.json",
    "photon-sidecar.json",
];

/// Host-managed trees pruned only at the archive root itself
/// (Python `HOST_MANAGED_ROOT_DIRS`; unlike the root dirs above
/// this check is not rebased under `profiles/<name>/`).
const HOST_MANAGED_ROOT_DIRS: &[&str] = &["portal-recovery", "lost+found"];

/// `cache/` subdirs kept at a profile root (Python
/// `_KEPT_CACHE_SUBDIRS`, with `GENERATED_SUBDIR = "generated"`).
const KEPT_CACHE_SUBDIRS: &[&str] = &[
    "images",
    "audio",
    "videos",
    "documents",
    "screenshots",
    "citations",
    "generated",
];

/// Exact root-relative paths of the WhatsApp bridge log
/// (Python `BRIDGE_LOG_PARTS`), matched after `profiles/<name>/`
/// rebasing.
const BRIDGE_LOG_PATHS: &[&[&str]] = &[
    &["platforms", "whatsapp", "bridge.log"],
    &["platforms", "whatsapp", "bridge.log.1"],
    &["whatsapp", "bridge.log"],
    &["whatsapp", "bridge.log.1"],
];

/// File names skipped at any depth (Python `_EXCLUDED_NAMES`), plus the
/// lock files that guard live profile files while they are rewritten. A
/// restore holds its own copies of these; an archived one would only race it.
const EXCLUDED_NAMES: &[&str] = &[
    ".backup.lock",
    "gateway.pid",
    "cron.pid",
    "config.yaml.lock",
    ".env.lock",
    "auth.json.lock",
];

/// File-name suffixes skipped at any depth (Python
/// `_EXCLUDED_SUFFIXES`): bytecode caches and SQLite sidecars
/// (every `*.db` member is snapshotted WAL-safely instead), and each
/// store's lifetime lock and admission gate, which live processes hold.
const EXCLUDED_SUFFIXES: &[&str] = &[
    ".pyc",
    ".pyo",
    ".db-wal",
    ".db-shm",
    ".db-journal",
    ".writer.lock",
    ".lock.admission",
];

/// File-name prefixes skipped at any depth (Python
/// `_EXCLUDED_PREFIXES`; the retired-WAL suffix is
/// `state.db.retired-wal-`).
const EXCLUDED_PREFIXES: &[&str] = &[
    "state.db.pre-update-emergency-",
    "state.db.replaced-",
    "state.db.retired-wal-",
];

/// Prefix of staged-backup sibling directories pruned during the
/// walk (Python `prune_backup_staging`; this port stages files,
/// not directories, beside the destination, but stale stage dirs
/// from other builds must still never be archived).
const BACKUP_STAGE_DIR_PREFIX: &str = ".hermes-backup-stage-";

/// Basename prefix of staged-database siblings
/// (`.backup-db-stage-<pid>-<n>.db`, see [`staged_db_path`]):
/// stale stage files and any stage directory carrying the prefix
/// are excluded from both walks, never archived.
const DB_STAGE_PREFIX: &str = ".backup-db-stage-";
const PARTIAL_PREFIX: &str = ".hermes-partial-";

/// Reserved staging names, including temporary directories.
pub(super) fn is_backup_temp_dir_name(name: &str) -> bool {
    [PARTIAL_PREFIX, DB_STAGE_PREFIX, BACKUP_STAGE_DIR_PREFIX]
        .iter()
        .any(|prefix| name.starts_with(prefix))
}

/// The old partial-sibling pattern applies only to file leaves.
pub(super) fn is_backup_temp_file_name(name: &str) -> bool {
    if is_backup_temp_dir_name(name) {
        return true;
    }
    let legacy_name = ["-wal", "-shm", "-journal"]
        .iter()
        .find_map(|suffix| name.strip_suffix(suffix))
        .unwrap_or(name);
    legacy_name
        .rsplit_once(".partial-")
        .and_then(|(_, suffix)| suffix.split_once('-'))
        .is_some_and(|(pid, counter)| {
            [pid, counter]
                .iter()
                .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
        })
}

/// Default archive name prefix (Python `_RUN_BACKUP_PREFIX`).
pub const RUN_BACKUP_PREFIX: &str = "hermes-backup-";

/// Quick-snapshot directory name under the profile home
/// (Python `_QUICK_SNAPSHOTS_DIR`).
pub const QUICK_SNAPSHOTS_DIR: &str = "state-snapshots";

/// Quick snapshots kept after a complete snapshot (Python
/// `_QUICK_DEFAULT_KEEP`).
pub const QUICK_DEFAULT_KEEP: usize = 20;

/// Critical state files copied by `--quick` (Python
/// `_QUICK_STATE_FILES`, in order).
pub const QUICK_STATE_FILES: &[&str] = &[
    "state.db",
    "config.yaml",
    ".env",
    "auth.json",
    "cron/jobs.json",
    "cron/executions.db",
    "cron.db",
    "gateway_state.json",
    "channel_directory.json",
    "channel_aliases.json",
    "processes.json",
    "gateway/discord_message_recovery.db",
    "projects.db",
    "response_store.db",
    "memory_store.db",
    "verification_evidence.db",
    "kanban.db",
    "kanban/boards",
    "pairing",
    "platforms/pairing",
    "feishu_comment_pairing.json",
];

/// Monotonic counter making sibling staging names unique within
/// the process (paired with the pid for cross-process uniqueness).
static STAGING_COUNTER: AtomicU64 = AtomicU64::new(0);

fn next_staging_id() -> u64 {
    STAGING_COUNTER.fetch_add(1, Ordering::Relaxed)
}

/// `profile_root_entry` from Python `home_data_layout.py`: the
/// home-root entry for a relative path, rebasing
/// `profiles/<name>/…` onto `<name>`'s home.
fn profile_root_entry(parts: &[String]) -> Option<&str> {
    if parts.len() >= 3 && parts[0] == "profiles" {
        Some(parts[2].as_str())
    } else {
        parts.first().map(String::as_str)
    }
}

/// Python `is_profile_staging`: `profiles/.<name>.staging-…`.
fn is_profile_staging(parts: &[String]) -> bool {
    parts.len() >= 2
        && parts[0] == "profiles"
        && parts[1].starts_with('.')
        && parts[1].contains(".staging-")
}

/// Rebased view of `parts` under `profiles/<name>/`, if present.
fn rebased_under_profile(parts: &[String]) -> &[String] {
    if parts.len() >= 3 && parts[0] == "profiles" {
        &parts[2..]
    } else {
        parts
    }
}

/// Python `_in_excluded_root_dir` over relative path components.
fn in_excluded_root_dir(parts: &[String]) -> bool {
    if parts.is_empty() {
        return false;
    }
    let root_entry = profile_root_entry(parts).unwrap_or("");
    if EXCLUDED_ROOT_DIRS.contains(&root_entry)
        || EXCLUDED_BACKUP_ROOT_DIRS.contains(&root_entry)
        || HOST_MANAGED_ROOT_DIRS.contains(&parts[0].as_str())
        || is_profile_staging(parts)
    {
        return true;
    }
    let rebased = rebased_under_profile(parts);
    if BRIDGE_LOG_PATHS.iter().any(|path| {
        rebased.len() == path.len() && rebased.iter().zip(path.iter()).all(|(a, b)| a == b)
    }) {
        return true;
    }
    if rebased.len() >= 2 && rebased[0] == "runtime" && rebased[1] == "provider-plugins" {
        return true;
    }
    rebased.len() >= 2
        && rebased[0] == "cache"
        && !KEPT_CACHE_SUBDIRS.contains(&rebased[1].as_str())
}

/// Python `_should_exclude` for one file's relative components.
fn should_exclude_file(parts: &[String]) -> bool {
    if in_excluded_root_dir(parts) {
        return true;
    }
    for (index, part) in parts.iter().enumerate() {
        if EXCLUDED_DIRS.contains(&part.as_str()) && (part != "hermes-agent" || index == 0) {
            return true;
        }
    }
    let Some(name) = parts.last() else {
        return true;
    };
    EXCLUDED_NAMES.contains(&name.as_str())
        || is_backup_temp_file_name(name)
        || hermes_store::auth_store::is_corrupt_auth_staging_name(name)
        || EXCLUDED_PREFIXES.iter().any(|p| name.starts_with(p))
        || EXCLUDED_SUFFIXES.iter().any(|s| name.ends_with(s))
}

/// True when a directory at relative `parts` is pruned before
/// descent (the walk half of Python `_iter_backup_files` plus
/// `_in_excluded_root_dir`).
fn is_pruned_dir(parts: &[String]) -> bool {
    if parts
        .last()
        .is_some_and(|leaf| is_backup_temp_dir_name(leaf))
    {
        return true;
    }
    if in_excluded_root_dir(parts) {
        return true;
    }
    for (index, part) in parts.iter().enumerate() {
        if EXCLUDED_DIRS.contains(&part.as_str()) && (part != "hermes-agent" || index == 0) {
            return true;
        }
    }
    false
}

/// File identity captured at walk time (device + inode on Unix,
/// always size and modification time). The copy step opens each
/// source once and refuses when the opened handle's `fstat` no
/// longer matches this pin (a swapped or replaced source).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourcePin {
    /// Device id (Unix; `0` elsewhere).
    pub dev: u64,
    /// Inode number (Unix; `0` elsewhere).
    pub ino: u64,
    /// File size in bytes at capture.
    pub size: u64,
    /// Modification time at capture (`None` when unavailable).
    pub modified: Option<SystemTime>,
}

impl SourcePin {
    fn capture(meta: &fs::Metadata) -> Self {
        #[cfg(unix)]
        let (dev, ino) = {
            use std::os::unix::fs::MetadataExt as _;
            (meta.dev(), meta.ino())
        };
        #[cfg(not(unix))]
        let (dev, ino) = (0u64, 0u64);
        Self {
            dev,
            ino,
            size: meta.len(),
            modified: meta.modified().ok(),
        }
    }

    fn matches(&self, meta: &fs::Metadata) -> bool {
        Self::capture(meta) == *self
    }

    /// Inode-only pin for live SQLite databases: on Unix, verifies the
    /// path is still a regular file on the same `(dev, ino)` so WAL
    /// writes or checkpoints between walk and `snapshot_db_readonly`
    /// do not abort an online backup, while symlink/file swaps still
    /// fail closed.
    fn matches_inode(&self, meta: &fs::Metadata) -> bool {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            meta.is_file() && meta.dev() == self.dev && meta.ino() == self.ino
        }
        #[cfg(not(unix))]
        {
            self.matches(meta)
        }
    }
}

/// One file selected for the archive: absolute source path and
/// its archive member name (relative POSIX path from the root).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackupEntry {
    /// Source path under the profile home.
    pub abs: PathBuf,
    /// Archive member name (POSIX separators, sorted by caller).
    pub rel: String,
    /// Identity pinned at walk time; verified against the opened
    /// handle at copy time.
    pub pin: SourcePin,
}

/// Result of the single backup walk: selected entries (sorted by
/// member name) and pruned directory paths (relative POSIX,
/// sorted, deduplicated) for the excluded-directories report.
#[derive(Debug, Default)]
pub struct CollectResult {
    /// Selected files, sorted by `rel`.
    pub entries: Vec<BackupEntry>,
    /// Pruned directories (relative POSIX paths, no trailing `/`).
    pub skipped_dirs: Vec<String>,
}

/// Absolute lexical form of `path` (current-dir joined when
/// relative, no symlink resolution).
fn absolute_lexical(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    }
}

/// True when `path` is the would-be output archive, by canonical path when both sides
/// exist and by absolute lexical path otherwise (Python compares
/// resolved paths in `_iter_backup_files`).
fn is_output_path(path: &Path, out_abs: &Path, out_canon: Option<&Path>) -> bool {
    if let (Ok(file_canon), Some(out_canon)) = (fs::canonicalize(path), out_canon)
        && file_canon == out_canon
    {
        return true;
    }
    absolute_lexical(path) == out_abs
}

/// The one owner of the backup walk (Python `_iter_backup_files`):
/// prune excluded dirs before descent, never follow symlinks,
/// skip non-regular files, apply the root-scoped and per-file
/// exclusion rules, and exclude the output archive itself.
/// `out_canonical` is the resolved destination path (canonical
/// when it already exists). Entries come back sorted by member
/// name. Any listing/stat failure is an error: the caller
/// discards the run instead of archiving an incomplete home.
pub fn collect_backup_entries(
    profile_home: &Path,
    out_canonical: &Path,
) -> Result<CollectResult, String> {
    let out_abs = absolute_lexical(out_canonical);
    let out_canon = fs::canonicalize(out_canonical).ok();
    let mut result = CollectResult::default();
    collect_walk(
        profile_home,
        profile_home,
        &mut Vec::new(),
        &out_abs,
        out_canon.as_deref(),
        &mut result,
    )?;
    result.entries.sort_by(|a, b| a.rel.cmp(&b.rel));
    result.skipped_dirs.sort();
    result.skipped_dirs.dedup();
    Ok(result)
}

fn collect_walk(
    root: &Path,
    dir: &Path,
    rel_parts: &mut Vec<String>,
    out_abs: &Path,
    out_canon: Option<&Path>,
    result: &mut CollectResult,
) -> Result<(), String> {
    let read = fs::read_dir(dir).map_err(|e| format!("cannot list {}: {e}", dir.display()))?;
    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in read {
        let entry = entry.map_err(|e| format!("cannot list {}: {e}", dir.display()))?;
        paths.push(entry.path());
    }
    paths.sort();
    for path in paths {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let meta = fs::symlink_metadata(&path)
            .map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
        // followlinks=false: symlinks (files and dirs) are never
        // followed, archived, or descended into.
        if meta.file_type().is_symlink() {
            continue;
        }
        rel_parts.push(name.clone());
        if meta.is_dir() {
            if is_pruned_dir(rel_parts) {
                result.skipped_dirs.push(rel_parts.join("/"));
            } else {
                collect_walk(root, &path, rel_parts, out_abs, out_canon, result)?;
            }
        } else if meta.is_file()
            && !should_exclude_file(rel_parts)
            && !is_output_path(&path, out_abs, out_canon)
        {
            let _ = root;
            result.entries.push(BackupEntry {
                abs: path.clone(),
                rel: rel_parts.join("/"),
                pin: SourcePin::capture(&meta),
            });
        }
        // Non-regular entries (devices, sockets, fifos) are skipped.
        rel_parts.pop();
    }
    Ok(())
}

/// UTC `(year, month, day, hour, minute, second)` from epoch
/// seconds (the crate's civil-date conversion, no chrono).
fn utc_parts(epoch_secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let secs = epoch_secs.max(0);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (year, month, day) = crate::civil_from_days(days);
    (
        year,
        month,
        day,
        (rem / 3600) as u32,
        ((rem % 3600) / 60) as u32,
        (rem % 60) as u32,
    )
}

/// Default archive file name for `now_epoch` (Python
/// `hermes-backup-YYYY-MM-DD-HHMMSS.zip`, here in UTC).
pub fn default_backup_name(now_epoch: i64) -> String {
    let (year, month, day, hour, minute, second) = utc_parts(now_epoch);
    format!("{RUN_BACKUP_PREFIX}{year:04}-{month:02}-{day:02}-{hour:02}{minute:02}{second:02}.zip")
}

/// Quick snapshot id stamp for `now_epoch`
/// (Python `%Y%m%d-%H%M%S` in UTC).
pub fn quick_stamp(now_epoch: i64) -> String {
    let (year, month, day, hour, minute, second) = utc_parts(now_epoch);
    format!("{year:04}{month:02}{day:02}-{hour:02}{minute:02}{second:02}")
}

/// Expand a leading `~/` (or bare `~`) against the user home dir.
fn expand_user(path: &str) -> PathBuf {
    let home = std::env::home_dir;
    if path == "~" {
        return home().unwrap_or_else(|| PathBuf::from("~"));
    }
    if let Some(rest) = path.strip_prefix("~/")
        && let Some(home_dir) = home()
    {
        return home_dir.join(rest);
    }
    PathBuf::from(path)
}

/// Resolve `-o`/`--output` to the final archive path (Python
/// `_resolve_backup_output_path`): no output or a directory gets
/// the default `hermes-backup-<timestamp>.zip` name; a file path
/// without a `.zip` suffix gets `.zip` appended; the parent
/// directory is created. The default directory is the user home
/// (`std::env::home_dir`, the same helper the TUI uses; Python's
/// `Path.home()`), falling back to the profile home's parent
/// when no user home resolves. Errors come back as one-line
/// messages for the caller to print with exit 1.
pub fn resolve_backup_output_path(
    output: Option<&str>,
    now_epoch: i64,
    profile_home: &Path,
) -> Result<PathBuf, String> {
    let default_name = default_backup_name(now_epoch);
    let mut out_path = match output {
        Some(text) if !text.trim().is_empty() => {
            let expanded = expand_user(text.trim());
            let absolute = absolute_lexical(&expanded);
            if absolute.is_dir() {
                absolute.join(&default_name)
            } else {
                absolute
            }
        }
        _ => {
            let home = std::env::home_dir().unwrap_or_else(|| {
                profile_home
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("."))
            });
            home.join(&default_name)
        }
    };
    let needs_zip_suffix = out_path
        .file_name()
        .map(|n| !n.to_string_lossy().to_lowercase().ends_with(".zip"))
        .unwrap_or(true);
    if needs_zip_suffix {
        let appended = format!("{}.zip", out_path.display());
        out_path = PathBuf::from(appended);
    }
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            format!(
                "Error: cannot write backup to {}: {e}",
                output.unwrap_or(out_path.to_string_lossy().as_ref())
            )
        })?;
    }
    Ok(out_path)
}

/// Human-readable byte size (Python `sizefmt.format_bytes`):
/// integer bytes below 1 KiB, else one decimal KB/MB/GB/TB.
pub fn format_bytes(value: u64) -> String {
    if value < 1024 {
        return format!("{value} B");
    }
    let units = ["KB", "MB", "GB", "TB"];
    let mut size = value as f64;
    for unit in units {
        size /= 1024.0;
        if size < 1024.0 || unit == "TB" {
            return format!("{size:.1} {unit}");
        }
    }
    format!("{size:.1} TB")
}

/// Cross-process backup slot (Python `_backup_operation_lock`):
/// an exclusive non-blocking flock on `<profile>/.backup.lock`
/// via `std::fs::File::try_lock`, retried briefly (250 ms) like
/// Python; contention is reported so the caller exits 2 naming
/// the holder lock path. The lock file itself is excluded from
/// archives by name. Holding the guard keeps the flock; dropping
/// it releases the lock.
// The guard owns the lock `File` for its lifetime; neither field
// is read after acquisition (dropping the guard releases the flock).
#[allow(dead_code)]
pub struct BackupLockGuard {
    file: fs::File,
    path: PathBuf,
}

impl BackupLockGuard {
    /// Lock file path for `profile_home`.
    pub fn lock_path(profile_home: &Path) -> PathBuf {
        profile_home.join(".backup.lock")
    }
}

/// Why acquiring the backup slot failed.
#[derive(Debug)]
pub enum BackupLockError {
    /// Another backup holds the slot; names the lock file.
    Contended(PathBuf),
    /// The lock file could not be opened/locked for I/O reasons.
    Io(String),
}

/// Acquire the cross-process backup slot for `profile_home`.
pub fn acquire_backup_lock(profile_home: &Path) -> Result<BackupLockGuard, BackupLockError> {
    let path = BackupLockGuard::lock_path(profile_home);
    let file = fs::OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(&path)
        .map_err(|e| BackupLockError::Io(format!("cannot open {}: {e}", path.display())))?;
    let deadline = Instant::now() + std::time::Duration::from_millis(250);
    loop {
        match file.try_lock() {
            Ok(()) => {
                return Ok(BackupLockGuard { file, path });
            }
            Err(std::fs::TryLockError::WouldBlock) => {
                if Instant::now() >= deadline {
                    return Err(BackupLockError::Contended(path));
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            Err(other) => {
                return Err(BackupLockError::Io(format!(
                    "cannot lock {}: {other:?}",
                    path.display()
                )));
            }
        }
    }
}

/// Create `path` exclusively with mode `0600` on Unix.
pub(super) fn create_exclusive_0600(path: &Path) -> Result<fs::File, String> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    options
        .open(path)
        .map_err(|e| format!("cannot create {}: {e}", path.display()))
}

/// Short staging name in the destination directory. Callers create it
/// exclusively before writing any data.
pub(super) fn partial_sibling_path(dest: &Path) -> PathBuf {
    dest.with_file_name(format!(
        "{PARTIAL_PREFIX}{}",
        hermes_contracts::Uuid::new_v4().simple()
    ))
}

/// The snapshot helper checks the source's confinement and opens its
/// resolved path. Resolve the destination directory too, leaving its
/// new leaf to the helper's exclusive creation and NOFOLLOW checks.
pub(super) fn snapshot_db_readonly_checked(
    home: &Path,
    src: &Path,
    dst: &Path,
    matches_capture: impl FnOnce(&fs::Metadata) -> bool,
) -> PortabilityResult<u64> {
    let parent = dst
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let leaf = dst.file_name().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "missing snapshot filename",
        )
    })?;
    let dst = parent.canonicalize()?.join(leaf);
    hermes_store::portability::snapshot_db_readonly_checked(home, src, &dst, matches_capture)
}

/// Publish an in-memory export through an exclusive owner-only sibling.
pub(super) fn write_private_export(dest: &Path, bytes: &[u8]) -> Result<(), String> {
    let tmp = partial_sibling_path(dest);
    let file = create_exclusive_0600(&tmp)?;
    let publish = |mut file: fs::File| -> Result<(), String> {
        file.write_all(bytes)
            .map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
        file.sync_all()
            .map_err(|e| format!("cannot sync {}: {e}", tmp.display()))?;
        drop(file);
        fs::rename(&tmp, dest).map_err(|e| format!("cannot publish {}: {e}", dest.display()))
    };
    if let Err(error) = publish(file) {
        return Err(match fs::remove_file(&tmp) {
            Ok(()) => error,
            Err(cleanup) => format!("{error}. Cannot remove {}: {cleanup}", tmp.display()),
        });
    }
    Ok(())
}

/// Sibling staging path for one snapshotted database beside the
/// destination archive (never in a small shared temp dir).
fn staged_db_path(dest: &Path) -> PathBuf {
    let staged_name = format!(
        "{DB_STAGE_PREFIX}{}-{}{}",
        std::process::id(),
        next_staging_id(),
        ".db"
    );
    match dest.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(staged_name),
        _ => PathBuf::from(staged_name),
    }
}

/// Remove the owned staging file and its sidecars, attempting all paths.
fn remove_db_sidecars(path: &Path) -> Result<(), String> {
    let mut failures = Vec::new();
    for suffix in ["", "-wal", "-shm", "-journal"] {
        let mut sidecar = path.as_os_str().to_os_string();
        sidecar.push(suffix);
        let path = PathBuf::from(sidecar);
        if let Err(err) = fs::remove_file(&path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            failures.push(format!("cannot remove {}: {err}", path.display()));
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

/// Best-effort directory sync (Unix) making a rename durable.
fn sync_parent_dir(dir: &Path) {
    #[cfg(unix)]
    {
        if let Ok(handle) = fs::File::open(dir) {
            let _ = handle.sync_all();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
}

/// Set `0600` on a file (Unix; no-op elsewhere).
fn set_owner_only_file(path: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))
            .map_err(|e| format!("cannot secure {}: {e}", path.display()))?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

/// Set `0700` on a directory (Unix; no-op elsewhere).
fn set_owner_only_dir(path: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))
            .map_err(|e| format!("cannot secure {}: {e}", path.display()))?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

pub(super) const LARGE_BACKUP_IMPORT: &str = "HERMES_BACKUP_IMPORT_LARGE";

/// Resource bounds shared by both ZIP exporters and both import commands.
#[derive(Clone, Copy)]
pub(super) struct BackupImportCaps {
    pub(super) max_archive_bytes: u64,
    pub(super) max_members: usize,
    pub(super) max_member_bytes: u64,
    pub(super) max_total_bytes: u64,
}

impl BackupImportCaps {
    pub(super) const DEFAULT: Self = Self {
        max_archive_bytes: 2 * 1024 * 1024 * 1024,
        max_members: 100_000,
        max_member_bytes: 2 * 1024 * 1024 * 1024,
        max_total_bytes: 8 * 1024 * 1024 * 1024,
    };
    const LARGE: Self = Self {
        max_archive_bytes: 128 * 1024 * 1024 * 1024,
        max_members: 1_000_000,
        max_member_bytes: 128 * 1024 * 1024 * 1024,
        max_total_bytes: 512 * 1024 * 1024 * 1024,
    };

    pub(super) fn for_operator_setting(setting: Option<&std::ffi::OsStr>) -> Result<Self, String> {
        match setting {
            None => Ok(Self::DEFAULT),
            Some(value) if value == "1" => Ok(Self::LARGE),
            Some(_) => Err(format!(
                "{LARGE_BACKUP_IMPORT} must be unset or set to 1; nothing was restored"
            )),
        }
    }
}

pub(super) fn restore_size_warning(
    archive_bytes: u64,
    members: usize,
    largest_member_bytes: u64,
    total_bytes: u64,
) -> Result<Option<String>, String> {
    let exceeds = |caps: BackupImportCaps| {
        archive_bytes > caps.max_archive_bytes
            || members > caps.max_members
            || largest_member_bytes > caps.max_member_bytes
            || total_bytes > caps.max_total_bytes
    };
    if exceeds(BackupImportCaps::LARGE) {
        return Err(format!(
            "backup exceeds the maximum restorable size or entry count with {LARGE_BACKUP_IMPORT}=1"
        ));
    }
    Ok(exceeds(BackupImportCaps::DEFAULT).then(|| {
        format!(
            "Warning: this archive exceeds the default restore limits. Set {LARGE_BACKUP_IMPORT}=1 when importing it."
        )
    }))
}

/// Report for a completed full backup.
#[derive(Debug)]
pub struct FullBackupReport {
    /// Final archive path (after the atomic rename).
    pub dest: PathBuf,
    /// Files archived.
    pub files: usize,
    /// Sum of source bytes archived (snapshotted size for `*.db`).
    pub original_bytes: u64,
    /// Published archive size in bytes.
    pub compressed_bytes: u64,
    /// Warning when import needs the operator's large-archive override.
    pub restore_warning: Option<String>,
    /// Archive-write seconds (scan excluded, as in Python).
    pub elapsed_secs: f64,
    /// Pruned directories from the walk (relative POSIX paths).
    pub skipped_dirs: Vec<String>,
    /// Older `hermes-backup-*.zip` files pruned after success.
    pub pruned: usize,
}

/// Outcome of a full backup run.
#[derive(Debug)]
#[allow(dead_code)] // Empty.skipped_dirs: reported for callers/tests.
pub enum FullOutcome {
    /// Nothing to archive: no destination file was created.
    Empty {
        /// Pruned directories from the (empty) walk.
        skipped_dirs: Vec<String>,
    },
    /// Archive published successfully.
    Created(FullBackupReport),
}

/// Prune `hermes-backup-*.zip` files in `dir` beyond the newest
/// `keep` by name (Python `_prune_prefixed_zips`): prefix-matched
/// regular files only, `*.incomplete.zip` salvages excluded.
/// Returns how many files were deleted.
pub fn prune_prefixed_zips(dir: &Path, keep: usize) -> usize {
    let Ok(read) = fs::read_dir(dir) else {
        return 0;
    };
    let mut names: Vec<String> = Vec::new();
    for entry in read.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let lower = name.to_lowercase();
        if name.starts_with(RUN_BACKUP_PREFIX)
            && lower.ends_with(".zip")
            && !lower.ends_with(".incomplete.zip")
            && entry.path().is_file()
        {
            names.push(name);
        }
    }
    names.sort_by(|a, b| b.cmp(a));
    let mut deleted = 0;
    for name in names.iter().skip(keep) {
        if fs::remove_file(dir.join(name)).is_ok() {
            deleted += 1;
        }
    }
    deleted
}

/// Write one archive member from `source`, streaming (no
/// whole-file buffering). The source is opened once and the
/// handle's `fstat` must still match the identity pinned at walk
/// time — a source swapped (or replaced by a symlink) since the
/// walk aborts the run instead of archiving the wrong bytes.
/// Failures name the member. Returns bytes copied.
fn write_member(
    writer: &mut zip::ZipWriter<fs::File>,
    rel: &str,
    source: &Path,
    pin: &SourcePin,
) -> Result<u64, String> {
    let mut reader = open_backup_source(source).map_err(|e| format!("cannot read {rel}: {e}"))?;
    let opened = reader
        .metadata()
        .map_err(|e| format!("cannot stat {rel} while opening it: {e}"))?;
    if !pin.matches(&opened) {
        return Err(format!(
            "source changed during backup for {rel}: identity pinned at scan no longer matches the opened file; discarding the partial archive"
        ));
    }
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated)
        .compression_level(Some(6))
        .unix_permissions(0o600)
        .large_file(true);
    writer
        .start_file(rel, options)
        .map_err(|e| format!("cannot archive {rel}: {e}"))?;
    let copied =
        std::io::copy(&mut reader, writer).map_err(|e| format!("cannot archive {rel}: {e}"))?;
    Ok(copied)
}

fn write_staged_db(
    writer: &mut zip::ZipWriter<fs::File>,
    rel: &str,
    staged: &Path,
) -> Result<(), String> {
    let result = (|| {
        let meta = fs::symlink_metadata(staged).map_err(|e| format!("cannot stat {rel}: {e}"))?;
        write_member(writer, rel, staged, &SourcePin::capture(&meta))?;
        Ok(())
    })();
    match (result, remove_db_sidecars(staged)) {
        (Err(write), Err(cleanup)) => Err(format!("{write}. {cleanup}")),
        (Err(error), Ok(())) | (Ok(()), Err(error)) => Err(error),
        (Ok(()), Ok(())) => Ok(()),
    }
}

/// Run a full whole-home backup of `profile_home` to `out_path`.
///
/// Owner-strict failure semantics (stricter than Python): the
/// archive streams to an exclusive `0600` sibling partial and is
/// published by rename only after every member landed, the file
/// was synced, and the parent was synced. Any scan, database
/// snapshot, read, zip, or sync failure discards the partial,
/// leaves a pre-existing destination untouched, leaves no
/// `*.partial*` sibling, and returns `Err`. Every `*.db` member
/// is snapshotted WAL-safely to a `0600` staged file beside the
/// partial (deleted after streaming); live `.db`/`-wal`/`-shm`
/// bytes are never copied raw. Retention pruning runs only
/// after a successful publish.
pub fn run_full_backup(
    profile_home: &Path,
    out_path: &Path,
    keep: usize,
) -> Result<FullOutcome, String> {
    let collected = collect_backup_entries(profile_home, out_path)?;
    if collected.entries.is_empty() {
        return Ok(FullOutcome::Empty {
            skipped_dirs: collected.skipped_dirs,
        });
    }
    let parent = out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let partial = partial_sibling_path(out_path);
    let file = create_exclusive_0600(&partial)?;
    let write_started = Instant::now();
    let write_result = (|| -> Result<_, String> {
        let mut writer = zip::ZipWriter::new(file);
        let mut original_bytes: u64 = 0;
        let mut largest_member_bytes = 0;
        for entry in &collected.entries {
            let is_db = entry
                .abs
                .file_name()
                .map(|n| n.to_string_lossy().ends_with(".db"))
                .unwrap_or(false);
            let bytes = if is_db {
                let staged = staged_db_path(out_path);
                let staged_size =
                    snapshot_db_readonly_checked(profile_home, &entry.abs, &staged, |meta| {
                        entry.pin.matches_inode(meta)
                    })
                    .map_err(|e| format!("SQLite safe copy failed for {}: {e}", entry.rel))?;
                write_staged_db(&mut writer, &entry.rel, &staged)?;
                staged_size
            } else {
                write_member(&mut writer, &entry.rel, &entry.abs, &entry.pin)?
            };
            original_bytes = original_bytes.saturating_add(bytes);
            largest_member_bytes = largest_member_bytes.max(bytes);
        }
        let finished = writer
            .finish()
            .map_err(|e| format!("cannot finish backup archive: {e}"))?;
        let compressed_bytes = finished
            .metadata()
            .map_err(|e| format!("cannot stat backup archive: {e}"))?
            .len();
        let warning = restore_size_warning(
            compressed_bytes,
            collected.entries.len(),
            largest_member_bytes,
            original_bytes,
        )?;
        finished
            .sync_all()
            .map_err(|e| format!("cannot sync backup archive: {e}"))?;
        Ok((original_bytes, compressed_bytes, warning))
    })();
    let (original_bytes, compressed_bytes, restore_warning) = match write_result {
        Ok(report) => report,
        Err(err) => {
            let _ = fs::remove_file(&partial);
            return Err(err);
        }
    };
    let elapsed_secs = write_started.elapsed().as_secs_f64();
    if let Err(err) = fs::rename(&partial, out_path) {
        let _ = fs::remove_file(&partial);
        return Err(format!(
            "cannot publish backup to {}: {err}",
            out_path.display()
        ));
    }
    sync_parent_dir(&parent);
    // Python parity (backup.py:587): pruning runs only when the
    // destination basename itself carries the backup prefix — a
    // custom-named archive never rotates prefixed siblings out.
    let dest_prefixed = out_path
        .file_name()
        .map(|n| n.to_string_lossy().starts_with(RUN_BACKUP_PREFIX))
        .unwrap_or(false);
    let pruned = if keep > 0 && dest_prefixed {
        prune_prefixed_zips(&parent, keep)
    } else {
        0
    };
    Ok(FullOutcome::Created(FullBackupReport {
        dest: out_path.to_path_buf(),
        files: collected.entries.len(),
        original_bytes,
        compressed_bytes,
        restore_warning,
        elapsed_secs,
        skipped_dirs: collected.skipped_dirs,
        pruned,
    }))
}

/// Outcome of a quick state snapshot. `failed_captures` and
/// `complete` drive the CLI report line in `main.rs` and the
/// manifest; pruning happens only when `complete`.
#[derive(Debug)]
pub struct QuickOutcome {
    /// Snapshot id when at least one file was captured.
    pub snap_id: Option<String>,
    /// Present `*.db` files that could not be snapshotted
    /// (relative POSIX paths; publishing still happened, pruning
    /// was suppressed, as in Python).
    pub failed_dbs: Vec<String>,
    /// Present non-db files that could not be captured (copy,
    /// stat, or directory-listing failures, symlink refusals,
    /// and identity mismatches; relative POSIX paths). Every
    /// such failure is recorded here and in the manifest's
    /// failed lists.
    pub failed_captures: Vec<String>,
    /// True only when nothing failed: no failed DB and no failed
    /// capture. Incomplete snapshots still publish (Python
    /// parity) but never prune older snapshots.
    pub complete: bool,
    /// Older snapshots pruned (complete snapshots only).
    pub pruned: usize,
    /// Snapshot directories stored under `state-snapshots/`.
    pub snapshot_count: usize,
}

/// Count published snapshot dirs under `root` (newest-first
/// candidates: dirs not starting with `.`, not `*.partial`).
fn count_quick_snapshots(root: &Path) -> usize {
    quick_snapshot_dirs(root).len()
}

/// Published snapshot dirs under `root`, newest (by name) first.
fn quick_snapshot_dirs(root: &Path) -> Vec<PathBuf> {
    let Ok(read) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = read
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .map(|n| {
                        let name = n.to_string_lossy();
                        !name.starts_with('.') && !name.ends_with(".partial")
                    })
                    .unwrap_or(false)
        })
        .collect();
    dirs.sort_by(|a, b| b.cmp(a));
    dirs
}

/// Prune snapshot dirs under `root` beyond the newest `keep`
/// (Python `_prune_quick_snapshots`). Returns deletions.
pub fn prune_quick_snapshots(root: &Path, keep: usize) -> usize {
    let dirs = quick_snapshot_dirs(root);
    let mut deleted = 0;
    for dir in dirs.iter().skip(keep) {
        if fs::remove_dir_all(dir).is_ok() {
            deleted += 1;
        }
    }
    deleted
}

/// POSIX relative path of `path` under `home` (lossy; only used
/// for manifest/report naming).
fn rel_posix(home: &Path, path: &Path) -> String {
    match path.strip_prefix(home) {
        Ok(rel) => rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/"),
        Err(_) => path.to_string_lossy().into_owned(),
    }
}

/// Recursively collect regular files under `dir` (sorted) as
/// `(abs, rel-to-home, pin)` triples. Every failure to list,
/// stat, or safely classify an entry is recorded in `failed`
/// (relative POSIX path) instead of being silently skipped;
/// symlinked entries are refused and recorded the same way.
/// Regenerable `workspaces`/`attachments` subtrees and stale
/// `.backup-db-stage-` basenames are excluded silently, matching
/// the caller's copy filter.
fn collect_quick_dir_files(
    home: &Path,
    dir: &Path,
    out: &mut Vec<(PathBuf, String, SourcePin)>,
    failed: &mut Vec<String>,
) {
    let read = match fs::read_dir(dir) {
        Ok(read) => read,
        Err(_) => {
            failed.push(rel_posix(home, dir));
            return;
        }
    };
    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in read {
        match entry {
            Ok(entry) => paths.push(entry.path()),
            Err(_) => failed.push(rel_posix(home, dir)),
        }
    }
    paths.sort();
    for path in paths {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if is_backup_temp_dir_name(&name) {
            continue;
        }
        let meta = match fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(_) => {
                failed.push(rel_posix(home, &path));
                continue;
            }
        };
        if meta.file_type().is_symlink() {
            failed.push(rel_posix(home, &path));
            continue;
        }
        if meta.is_dir() {
            if name == "workspaces" || name == "attachments" {
                continue;
            }
            collect_quick_dir_files(home, &path, out, failed);
        } else if meta.is_file() && !is_backup_temp_file_name(&name) {
            out.push((
                path.clone(),
                rel_posix(home, &path),
                SourcePin::capture(&meta),
            ));
        } else {
            failed.push(rel_posix(home, &path));
        }
    }
}

/// True when every intermediate component of the fixed quick
/// path `rel` under `home` exists as a plain directory (no
/// symlinks) and the canonical parent stays under the canonical
/// home. Missing components pass (the caller's stat then treats
/// the absent entry as simply not present).
fn quick_parent_confinement_ok(home: &Path, rel: &str) -> bool {
    let parts: Vec<&str> = rel.split('/').collect();
    if parts.len() < 2 {
        return true;
    }
    let mut walked = home.to_path_buf();
    for part in &parts[..parts.len() - 1] {
        walked.push(part);
        match fs::symlink_metadata(&walked) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return false;
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return true,
            Err(_) => return false,
        }
    }
    match (fs::canonicalize(&walked), fs::canonicalize(home)) {
        (Ok(canon_parent), Ok(canon_home)) => canon_parent.starts_with(&canon_home),
        _ => false,
    }
}

/// Copy one quick-snapshot file into staging: `*.db` members go
/// through the WAL-safe snapshot helper (failures recorded in
/// `failed_dbs`), everything else is streamed from the one
/// opened handle (whose `fstat` must match the walk pin) into an
/// exclusively created `0600` file. Every failure is recorded —
/// DB failures in `failed_dbs`, all other failures in
/// `failed_captures` — and any partial destination this call
/// created is removed. Returns the captured size, or `None` when
/// skipped/failed.
fn copy_quick_file(
    profile_home: &Path,
    src: &Path,
    rel: &str,
    pin: &SourcePin,
    staging_dir: &Path,
    failed_dbs: &mut Vec<String>,
    failed_captures: &mut Vec<String>,
) -> Option<u64> {
    let dst = staging_dir.join(rel);
    if let Some(parent) = dst.parent()
        && fs::create_dir_all(parent).is_err()
    {
        failed_captures.push(rel.to_owned());
        return None;
    }
    if src.extension().map(|e| e == "db").unwrap_or(false) {
        return match snapshot_db_readonly_checked(profile_home, src, &dst, |meta| {
            pin.matches_inode(meta)
        }) {
            Ok(size) => Some(size),
            Err(_) => {
                // The snapshot helper cleans up only files it created.
                failed_dbs.push(rel.to_owned());
                None
            }
        };
    }
    let mut reader = match open_backup_source(src) {
        Ok(reader) => reader,
        Err(_) => {
            failed_captures.push(rel.to_owned());
            return None;
        }
    };
    let opened = match reader.metadata() {
        Ok(opened) => opened,
        Err(_) => {
            failed_captures.push(rel.to_owned());
            return None;
        }
    };
    if !pin.matches(&opened) {
        failed_captures.push(rel.to_owned());
        return None;
    }
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let mut out = match options.open(&dst) {
        Ok(out) => out,
        Err(_) => {
            failed_captures.push(rel.to_owned());
            return None;
        }
    };
    if std::io::copy(&mut reader, &mut out).is_err() {
        drop(out);
        let _ = fs::remove_file(&dst);
        failed_captures.push(rel.to_owned());
        return None;
    }
    drop(out);
    if set_owner_only_file(&dst).is_err() {
        let _ = fs::remove_file(&dst);
        failed_captures.push(rel.to_owned());
        return None;
    }
    match fs::metadata(&dst) {
        Ok(meta) => Some(meta.len()),
        Err(_) => {
            let _ = fs::remove_file(&dst);
            failed_captures.push(rel.to_owned());
            None
        }
    }
}

/// Create a quick state snapshot of the profile home's critical
/// files under `<profile_home>/state-snapshots/<UTC ts>[-label]`
/// (Python `create_quick_snapshot`): present `_QUICK_STATE_FILES`
/// entries are copied (`*.db` WAL-safely, `kanban/boards`
/// recursively minus `workspaces/` and `attachments/`
/// subtrees), a `manifest.json` records id/timestamp/label/file
/// sizes and every failed capture (DB and non-DB alike, plus an
/// explicit complete/incomplete mark), and the staged `0700`
/// tree is published by rename with synced files and parent.
/// An incomplete snapshot still publishes (Python parity), but
/// older snapshots are pruned to [`QUICK_DEFAULT_KEEP`] only
/// when the capture is complete across every failure class.
/// The caller holds the backup lock.
pub fn run_quick_snapshot(
    profile_home: &Path,
    label: Option<&str>,
    now_epoch: i64,
) -> Result<QuickOutcome, String> {
    if let Some(label) = label
        && (label.contains('/') || label.contains('\\') || label.contains('\0'))
    {
        return Err(format!(
            "invalid snapshot label {label:?}: must not contain a path separator"
        ));
    }
    let root = profile_home.join(QUICK_SNAPSHOTS_DIR);
    fs::create_dir_all(&root).map_err(|e| format!("cannot create {}: {e}", root.display()))?;
    set_owner_only_dir(&root)?;
    let ts = quick_stamp(now_epoch);
    let label = label.filter(|l| !l.is_empty());
    let base_id = match label {
        Some(label) => format!("{ts}-{label}"),
        None => ts.clone(),
    };
    let mut snap_id = base_id.clone();
    let mut suffix = 2usize;
    while root.join(&snap_id).exists() {
        snap_id = format!("{base_id}-{suffix}");
        suffix += 1;
    }
    let staging_dir = root.join(format!(".{snap_id}.{}.partial", std::process::id()));
    if staging_dir.exists() {
        let _ = fs::remove_dir_all(&staging_dir);
    }
    fs::create_dir(&staging_dir)
        .map_err(|e| format!("cannot create {}: {e}", staging_dir.display()))?;
    set_owner_only_dir(&staging_dir)?;

    let mut manifest: BTreeMap<String, u64> = BTreeMap::new();
    let mut failed_dbs: Vec<String> = Vec::new();
    let mut failed_captures: Vec<String> = Vec::new();
    let recovery_names: Vec<_> = hermes_store::auth_store::corrupt_auth_store_names().collect();
    for rel in QUICK_STATE_FILES
        .iter()
        .copied()
        .chain(recovery_names.iter().map(String::as_str))
    {
        let src = profile_home.join(rel);
        if !quick_parent_confinement_ok(profile_home, rel) {
            failed_captures.push(rel.to_owned());
            continue;
        }
        let meta = match fs::symlink_metadata(&src) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => {
                failed_captures.push(rel.to_owned());
                continue;
            }
        };
        if meta.file_type().is_symlink() {
            failed_captures.push(rel.to_owned());
            continue;
        }
        if meta.is_dir() {
            let confined = match (fs::canonicalize(&src), fs::canonicalize(profile_home)) {
                (Ok(canon_src), Ok(canon_home)) => canon_src.starts_with(&canon_home),
                _ => false,
            };
            if !confined {
                failed_captures.push(rel.to_owned());
                continue;
            }
            let mut files = Vec::new();
            collect_quick_dir_files(profile_home, &src, &mut files, &mut failed_captures);
            for (abs, sub_rel, pin) in files {
                let parts: Vec<&str> = sub_rel.split('/').collect();
                if parts.contains(&"workspaces") || parts.contains(&"attachments") {
                    continue;
                }
                if let Some(size) = copy_quick_file(
                    profile_home,
                    &abs,
                    &sub_rel,
                    &pin,
                    &staging_dir,
                    &mut failed_dbs,
                    &mut failed_captures,
                ) {
                    manifest.insert(sub_rel, size);
                }
            }
        } else if meta.is_file() {
            let pin = SourcePin::capture(&meta);
            if let Some(size) = copy_quick_file(
                profile_home,
                &src,
                rel,
                &pin,
                &staging_dir,
                &mut failed_dbs,
                &mut failed_captures,
            ) {
                manifest.insert(rel.to_owned(), size);
            }
        } else {
            failed_captures.push(rel.to_owned());
        }
    }

    let complete = failed_dbs.is_empty() && failed_captures.is_empty();
    if manifest.is_empty() {
        let _ = fs::remove_dir_all(&staging_dir);
        return Ok(QuickOutcome {
            snap_id: None,
            failed_dbs,
            failed_captures,
            complete,
            pruned: 0,
            snapshot_count: count_quick_snapshots(&root),
        });
    }

    let total_size: u64 = manifest.values().sum();
    let mut failed_all: Vec<String> = failed_dbs.clone();
    failed_all.extend(failed_captures.iter().cloned());
    let meta = serde_json::json!({
        "id": snap_id,
        "timestamp": ts,
        "label": label,
        "file_count": manifest.len(),
        "total_size": total_size,
        "files": manifest,
        "complete": complete,
        "incomplete": !complete,
        "failed": failed_all,
        "failed_captures": failed_captures,
        "failed_dbs": failed_dbs,
        "oversized_skipped": Vec::<String>::new(),
    });
    let manifest_text = serde_json::to_string_pretty(&meta)
        .map_err(|e| format!("cannot encode snapshot manifest: {e}"))?;
    let manifest_path = staging_dir.join("manifest.json");
    fs::write(&manifest_path, format!("{manifest_text}\n"))
        .map_err(|e| format!("cannot write {}: {e}", manifest_path.display()))?;
    set_owner_only_file(&manifest_path)?;

    // Secure and sync the staged tree, then publish by rename.
    secure_and_sync_tree(&staging_dir)?;
    let snap_dir = root.join(&snap_id);
    if let Err(err) = fs::rename(&staging_dir, &snap_dir) {
        let _ = fs::remove_dir_all(&staging_dir);
        return Err(format!(
            "cannot publish snapshot {}: {err}",
            snap_dir.display()
        ));
    }
    sync_parent_dir(&root);

    let pruned = if complete {
        prune_quick_snapshots(&root, QUICK_DEFAULT_KEEP)
    } else {
        0
    };
    Ok(QuickOutcome {
        snap_id: Some(snap_id),
        failed_dbs,
        failed_captures,
        complete,
        pruned,
        snapshot_count: count_quick_snapshots(&root),
    })
}

/// Normalize staged-tree modes to owner-only and sync every
/// regular file (Python `publish_private_tree` core): dirs
/// `0700`, files `0600`, files fsynced before publication.
fn secure_and_sync_tree(staging_dir: &Path) -> Result<(), String> {
    fn walk(dir: &Path) -> Result<(), String> {
        set_owner_only_dir(dir)?;
        let read = fs::read_dir(dir).map_err(|e| format!("cannot list {}: {e}", dir.display()))?;
        let mut paths: Vec<PathBuf> = read.flatten().map(|e| e.path()).collect();
        paths.sort();
        for path in paths {
            let meta = fs::symlink_metadata(&path)
                .map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
            if meta.is_dir() {
                walk(&path)?;
            } else if meta.is_file() {
                set_owner_only_file(&path)?;
                let file = fs::OpenOptions::new()
                    .write(true)
                    .open(&path)
                    .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
                file.sync_all()
                    .map_err(|e| format!("cannot sync {}: {e}", path.display()))?;
            }
        }
        Ok(())
    }
    walk(staging_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::io::Read as _;

    fn write_file(home: &Path, rel: &str, bytes: &[u8]) -> PathBuf {
        let path = home.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("parent");
        }
        fs::write(&path, bytes).expect("write fixture");
        path
    }

    fn rel_set(result: &CollectResult) -> BTreeSet<String> {
        result.entries.iter().map(|e| e.rel.clone()).collect()
    }

    fn partial_siblings(dir: &Path) -> Vec<String> {
        fs::read_dir(dir)
            .expect("list dir")
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| is_backup_temp_file_name(name))
            .collect()
    }

    #[test]
    fn backup_handles_long_output_names_and_omits_private_siblings() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        write_file(home, "config.yaml", b"model: fixture");
        let out = home.join(format!("{}.zip", "a".repeat(240)));
        let stale = partial_sibling_path(&home.join("kanban/boards/private-note"));
        fs::create_dir_all(stale.parent().unwrap()).unwrap();
        create_exclusive_0600(&stale).unwrap();
        assert!(
            create_exclusive_0600(&stale).is_err(),
            "existing sibling cannot be reopened"
        );
        write_file(
            home,
            "kanban/boards/config.yaml.partial-1234-5",
            b"old partial",
        );
        write_file(
            home,
            "kanban/boards/cron.db.partial-1234-5-wal",
            b"old partial sidecar",
        );

        let ordinary = "kanban/boards/notes.partial-2026-7/note.txt";
        write_file(home, ordinary, b"keep");
        write_file(
            home,
            ".hermes-backup-stage-1234/folder/note.txt",
            b"exclude",
        );
        let entries = collect_backup_entries(home, &out).unwrap();
        assert_eq!(
            rel_set(&entries),
            BTreeSet::from(["config.yaml".to_owned(), ordinary.to_owned()])
        );
        run_full_backup(home, &out, 0).unwrap();
        assert!(out.is_file());
        let snapshot = run_quick_snapshot(home, None, 0).unwrap().snap_id.unwrap();
        let snapshot = home.join(QUICK_SNAPSHOTS_DIR).join(snapshot);
        assert!(!snapshot.join(stale.strip_prefix(home).unwrap()).exists());
        assert!(
            !snapshot
                .join("kanban/boards/config.yaml.partial-1234-5")
                .exists()
        );
        assert!(
            !snapshot
                .join("kanban/boards/cron.db.partial-1234-5-wal")
                .exists()
        );
        assert!(snapshot.join(ordinary).is_file());
        assert!(stale.exists());
    }

    #[test]
    fn collect_exclusions_matrix() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        write_file(home, "config.yaml", b"model: x\n");
        write_file(home, "skills/demo/SKILL.md", b"# demo\n");
        // Root-only `hermes-agent` pruned; nested kept.
        write_file(home, "hermes-agent/code.py", b"repo\n");
        write_file(home, "skills/hermes-agent/keep.txt", b"nested\n");
        // Root-scoped runtime trees pruned; nested same-name kept.
        write_file(home, "models/big.bin", b"weights");
        write_file(home, "skills/models/keep.txt", b"nested models\n");
        write_file(home, "installs/tool/bin", b"tool");
        write_file(home, "browser_profiles/profile/Cookies", b"secret-ish");
        write_file(home, "bws_cache.json", b"{}");
        write_file(home, "portal-recovery/state", b"host");
        write_file(home, "runtime/provider-plugins/p1/mod.py", b"plugin");
        write_file(home, "platforms/whatsapp/bridge.log", b"log");
        // cache/: junk subdirs and loose files out, kept subdirs in.
        write_file(home, "cache/junkdir/blob", b"junk");
        write_file(home, "cache/loose.txt", b"loose");
        write_file(home, "cache/images/pic.txt", b"image");
        write_file(home, "cache/generated/out.txt", b"generated");
        // Any-depth excluded dirs.
        write_file(home, "backups/old.zip", b"old");
        write_file(home, "state-snapshots/snap/state.db", b"snap");
        write_file(home, ".git/config", b"git");
        write_file(home, "skills/demo/__pycache__/x.pyc", b"bytecode");
        // Per-file rules.
        write_file(home, "mod.pyc", b"bytecode");
        write_file(home, "state.db-wal", b"stale wal");
        write_file(home, "gateway.pid", b"123");
        write_file(home, "cron.pid", b"456");
        write_file(home, "state.db.pre-update-emergency-1.bak", b"emergency");
        write_file(home, ".backup.lock", b" ");
        // Live coordination files of the stores and profile files.
        write_file(home, "state.db.writer.lock", b"");
        write_file(home, "state.db.writer.lock.admission", b"");
        write_file(home, "cron.db.writer.lock", b"");
        write_file(home, "profiles/foo/state.db.writer.lock.admission", b"");
        write_file(home, "state.db.turns/abc123.lock", b"");
        write_file(home, "config.yaml.lock", b"");
        write_file(home, ".env.lock", b"");
        write_file(home, "auth.json.lock", b"");
        // A project's own lockfile is data, not a live lock.
        write_file(home, "skills/demo/uv.lock", b"version = 1\n");
        // Profiles rebasing: root-scoped rules apply per profile.
        write_file(home, "profiles/foo/config.yaml", b"foo config\n");
        write_file(home, "profiles/foo/models/big.bin", b"weights");
        write_file(home, "profiles/foo/cache/images/ok.txt", b"ok");
        write_file(home, "profiles/foo/cache/junkdir/blob", b"junk");
        // Symlinks never followed or archived.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(home.join("config.yaml"), home.join("link.txt"))
                .expect("file symlink");
            std::os::unix::fs::symlink(home.join("skills"), home.join("linkdir"))
                .expect("dir symlink");
        }
        // Destination inside the home is excluded by path.
        let out = write_file(home, "out/hermes-backup-test.zip", b"previous");

        let result = collect_backup_entries(home, &out).expect("collect");
        let rels = rel_set(&result);
        for kept in [
            "config.yaml",
            "skills/demo/SKILL.md",
            "skills/demo/uv.lock",
            "skills/hermes-agent/keep.txt",
            "skills/models/keep.txt",
            "cache/images/pic.txt",
            "cache/generated/out.txt",
            "profiles/foo/config.yaml",
            "profiles/foo/cache/images/ok.txt",
        ] {
            assert!(rels.contains(kept), "kept missing: {kept} in {rels:?}");
        }
        for excluded in [
            "hermes-agent/code.py",
            "models/big.bin",
            "installs/tool/bin",
            "browser_profiles/profile/Cookies",
            "bws_cache.json",
            "portal-recovery/state",
            "runtime/provider-plugins/p1/mod.py",
            "platforms/whatsapp/bridge.log",
            "cache/junkdir/blob",
            "cache/loose.txt",
            "backups/old.zip",
            "state-snapshots/snap/state.db",
            ".git/config",
            "skills/demo/__pycache__/x.pyc",
            "mod.pyc",
            "state.db-wal",
            "gateway.pid",
            "cron.pid",
            "state.db.pre-update-emergency-1.bak",
            ".backup.lock",
            "state.db.writer.lock",
            "state.db.writer.lock.admission",
            "cron.db.writer.lock",
            "profiles/foo/state.db.writer.lock.admission",
            "state.db.turns/abc123.lock",
            "config.yaml.lock",
            ".env.lock",
            "auth.json.lock",
            "profiles/foo/models/big.bin",
            "profiles/foo/cache/junkdir/blob",
            "out/hermes-backup-test.zip",
            "link.txt",
            "linkdir/demo/SKILL.md",
        ] {
            assert!(!rels.contains(excluded), "excluded present: {excluded}");
        }
        // Sorted member names (walk contract).
        let names: Vec<&str> = result.entries.iter().map(|e| e.rel.as_str()).collect();
        let mut sorted = names.clone();
        sorted.sort();
        assert_eq!(names, sorted);
        // Pruned dirs reported for the excluded-directories note.
        assert!(result.skipped_dirs.contains(&"hermes-agent".to_owned()));
        assert!(result.skipped_dirs.contains(&"models".to_owned()));
        assert!(result.skipped_dirs.contains(&"cache/junkdir".to_owned()));
        assert!(
            !result
                .skipped_dirs
                .contains(&"skills/hermes-agent".to_owned()),
            "nested hermes-agent not pruned: {:?}",
            result.skipped_dirs
        );
    }

    #[test]
    fn resolve_output_path_cases() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let now = 0;
        // Directory output gets the default timestamped name.
        let dest_dir = home.join("out");
        fs::create_dir_all(&dest_dir).expect("dest dir");
        let resolved =
            resolve_backup_output_path(Some(dest_dir.display().to_string().as_str()), now, home)
                .expect("resolve dir");
        assert_eq!(
            resolved,
            dest_dir.join("hermes-backup-1970-01-01-000000.zip")
        );
        // File output without .zip gains the suffix; nested
        // parents are created.
        let nested = home.join("deep/nested/backup");
        let resolved =
            resolve_backup_output_path(Some(nested.display().to_string().as_str()), now, home)
                .expect("resolve file");
        assert_eq!(resolved, home.join("deep/nested/backup.zip"));
        assert!(home.join("deep/nested").is_dir());
        // Existing .zip (any case) is kept; other suffixes gain .zip.
        let upper = home.join("UPPER.ZIP");
        let resolved =
            resolve_backup_output_path(Some(upper.display().to_string().as_str()), now, home)
                .expect("resolve upper");
        assert_eq!(resolved, upper);
        let tar = home.join("archive.tar");
        let resolved =
            resolve_backup_output_path(Some(tar.display().to_string().as_str()), now, home)
                .expect("resolve tar");
        assert_eq!(resolved, home.join("archive.tar.zip"));
        // No output: default name in the user-home default dir
        // (name shape only; the dir is the real user home).
        let resolved = resolve_backup_output_path(None, now, home).expect("resolve default");
        assert_eq!(
            resolved
                .file_name()
                .map(|n| n.to_string_lossy().into_owned()),
            Some("hermes-backup-1970-01-01-000000.zip".to_owned())
        );
    }

    #[test]
    fn oversized_backup_warns_and_has_a_bounded_restore_profile() {
        let default = BackupImportCaps::for_operator_setting(None).unwrap();
        let large =
            BackupImportCaps::for_operator_setting(Some(std::ffi::OsStr::new("1"))).unwrap();
        for (archive, members, member, total) in [
            (default.max_archive_bytes + 1, 1, 1, 1),
            (1, default.max_members + 1, 1, 1),
            (
                1,
                1,
                default.max_member_bytes + 1,
                default.max_member_bytes + 1,
            ),
            (1, 10, 1, default.max_total_bytes + 1),
        ] {
            assert!(archive <= large.max_archive_bytes);
            assert!(members <= large.max_members);
            assert!(member <= large.max_member_bytes);
            assert!(total <= large.max_total_bytes);
            assert!(
                restore_size_warning(archive, members, member, total)
                    .unwrap()
                    .unwrap()
                    .contains("HERMES_BACKUP_IMPORT_LARGE=1")
            );
        }
        assert!(restore_size_warning(1, 1, 1, 1).unwrap().is_none());
        assert!(restore_size_warning(1, large.max_members + 1, 1, 1).is_err());
        assert!(
            BackupImportCaps::for_operator_setting(Some(std::ffi::OsStr::new("unlimited")))
                .is_err()
        );
    }

    #[test]
    fn full_backup_zips_files_privately_and_omits_auth_staging() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        write_file(home, "config.yaml", b"model: x\n");
        write_file(home, "skills/demo/SKILL.md", b"# demo\n");
        write_file(home, "auth.json.corrupt", b"preserved bytes");
        write_file(home, "auth.json.corrupt.1", b"second preserved copy");
        write_file(home, "auth.json.corrupt.1.import-tmp", b"staged import");
        write_file(
            home,
            "auth.json.corrupt.tmp-11-0",
            b"interrupted staging bytes",
        );
        let dest = home.join("out.zip");
        let outcome = run_full_backup(home, &dest, 3).expect("backup");
        let report = match outcome {
            FullOutcome::Created(report) => report,
            FullOutcome::Empty { .. } => panic!("expected a created archive"),
        };
        assert_eq!(report.files, 4);
        assert!(report.compressed_bytes > 0);
        assert!(partial_siblings(home).is_empty(), "no partial left");

        let file = fs::File::open(&dest).expect("open zip");
        let mut archive = zip::ZipArchive::new(file).expect("zip archive");
        let mut names: Vec<String> = Vec::new();
        let mut contents: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for index in 0..archive.len() {
            let mut entry = archive.by_index(index).expect("entry");
            assert_eq!(
                entry.compression(),
                zip::CompressionMethod::Deflated,
                "member {} must be deflated",
                entry.name().expect("name")
            );
            #[cfg(unix)]
            assert_eq!(
                entry.unix_mode().map(|m| m & 0o777),
                Some(0o600),
                "member {} must be owner-only",
                entry.name().expect("name")
            );
            let name = entry.name().expect("name").into_owned();
            let mut data = Vec::new();
            entry.read_to_end(&mut data).expect("member bytes");
            names.push(name.clone());
            contents.insert(name, data);
        }
        assert_eq!(
            names,
            [
                "auth.json.corrupt",
                "auth.json.corrupt.1",
                "config.yaml",
                "skills/demo/SKILL.md"
            ]
        );
        assert_eq!(contents["auth.json.corrupt"], b"preserved bytes");
        assert_eq!(contents["auth.json.corrupt.1"], b"second preserved copy");
        assert_eq!(contents["config.yaml"], b"model: x\n");
        assert_eq!(contents["skills/demo/SKILL.md"], b"# demo\n");
        assert!(
            !contents.contains_key("out.zip"),
            "archive must not contain itself"
        );
    }

    /// Create a holder-owned db at `home/<rel>` holding one
    /// `state_meta` row; the holder is returned so callers can
    /// keep the WAL uncheckpointed across a backup.
    fn seed_holder_db(home: &Path, rel: &str) -> hermes_store::StoreHolder {
        let db_path = write_file(home, rel, b"");
        let _ = fs::remove_file(&db_path);
        let holder = hermes_store::StoreHolder::open_own_db(&db_path).expect("open own db");
        holder
            .with_connection(|conn| {
                conn.execute(
                    "INSERT INTO state_meta(key, value) VALUES ('backup_probe', 'wal-row')",
                    [],
                )
                .expect("insert probe row");
                Ok(())
            })
            .expect("with_connection");
        holder
    }

    fn read_state_meta_value(db_path: &Path, key: &str) -> Option<String> {
        let holder = hermes_store::StoreHolder::open_own_db(db_path).ok()?;
        holder
            .with_connection(|conn| {
                let value: Option<String> = conn
                    .query_row(
                        "SELECT value FROM state_meta WHERE key = ?1",
                        [key],
                        |row| row.get(0),
                    )
                    .ok();
                Ok(value)
            })
            .ok()
            .flatten()
    }

    #[test]
    fn wal_row_is_readable_from_zip_db_member() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let holder = seed_holder_db(home, "state.db");
        // Keep the holder (and its WAL) alive across the backup:
        // the row must arrive via the WAL-safe snapshot, never a
        // raw copy that would miss the uncheckpointed WAL.
        write_file(home, "config.yaml", b"model: x\n");
        let dest = home.join("out.zip");
        let outcome = run_full_backup(home, &dest, 3).expect("backup with live wal db");
        assert!(matches!(outcome, FullOutcome::Created(_)));

        let file = fs::File::open(&dest).expect("open zip");
        let mut archive = zip::ZipArchive::new(file).expect("zip archive");
        let mut names = Vec::new();
        let mut db_bytes: Option<Vec<u8>> = None;
        for index in 0..archive.len() {
            let mut entry = archive.by_index(index).expect("entry");
            let name = entry.name().expect("name").into_owned();
            let mut data = Vec::new();
            entry.read_to_end(&mut data).expect("member bytes");
            if name == "state.db" {
                db_bytes = Some(data);
            }
            names.push(name);
        }
        assert!(
            !names
                .iter()
                .any(|n| n.ends_with("-wal") || n.ends_with("-shm")),
            "no wal sidecar members: {names:?}"
        );
        let staged = dir.path().join("extracted/state.db");
        fs::create_dir_all(staged.parent().expect("parent")).expect("extract dir");
        fs::write(&staged, db_bytes.expect("state.db member")).expect("write extracted");
        assert_eq!(
            read_state_meta_value(&staged, "backup_probe").as_deref(),
            Some("wal-row"),
            "WAL row must be readable from the archived snapshot"
        );
        drop(holder);
    }

    #[test]
    fn invalid_db_fails_and_preserves_destination() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        write_file(home, "config.yaml", b"model: x\n");
        write_file(home, "bad.db", b"this is not a sqlite database at all");
        let dest = write_file(home, "out.zip", b"previous-good-backup");
        let before = fs::read(&dest).expect("dest before");
        let err = run_full_backup(home, &dest, 3).expect_err("invalid db must fail");
        assert!(err.contains("bad.db"), "error names member: {err}");
        assert_eq!(
            fs::read(&dest).expect("dest after"),
            before,
            "dest untouched"
        );
        assert!(
            partial_siblings(home).is_empty(),
            "no partial may survive failure: {:?}",
            partial_siblings(home)
        );
    }

    #[test]
    fn keep_pruning_rules() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        write_file(home, "config.yaml", b"model: x\n");
        let dest_dir = home.join("dest");
        fs::create_dir_all(&dest_dir).expect("dest dir");
        for name in [
            "hermes-backup-2020-01-01-000000.zip",
            "hermes-backup-2020-01-02-000000.zip",
            "hermes-backup-2020-01-03-000000.zip.incomplete.zip",
            "other.zip",
        ] {
            write_file(&dest_dir, name, b"seed");
        }
        // keep=2: newest two prefix zips survive (the new one and
        // 01-02); the incomplete salvage and non-prefix file are
        // never counted or pruned.
        let dest = dest_dir.join("hermes-backup-2099-01-01-000000.zip");
        let outcome = run_full_backup(home, &dest, 2).expect("backup keep=2");
        assert!(matches!(outcome, FullOutcome::Created(_)));
        assert!(dest.is_file());
        assert!(
            dest_dir
                .join("hermes-backup-2020-01-02-000000.zip")
                .is_file()
        );
        assert!(
            !dest_dir
                .join("hermes-backup-2020-01-01-000000.zip")
                .exists(),
            "oldest pruned"
        );
        assert!(
            dest_dir
                .join("hermes-backup-2020-01-03-000000.zip.incomplete.zip")
                .is_file(),
            "incomplete salvage survives"
        );
        assert!(dest_dir.join("other.zip").is_file(), "non-prefix survives");

        // keep=0 prunes nothing.
        write_file(&dest_dir, "hermes-backup-2019-01-01-000000.zip", b"seed");
        let dest2 = dest_dir.join("hermes-backup-2099-01-02-000000.zip");
        let outcome = run_full_backup(home, &dest2, 0).expect("backup keep=0");
        assert!(matches!(outcome, FullOutcome::Created(_)));
        assert!(
            dest_dir
                .join("hermes-backup-2019-01-01-000000.zip")
                .is_file()
        );
        assert!(
            dest_dir
                .join("hermes-backup-2020-01-02-000000.zip")
                .is_file()
        );

        // Python parity (backup.py:587): a dest basename without
        // the prefix never triggers pruning, even with keep>0 and
        // prefixed siblings present in the same dir.
        let dest3 = dest_dir.join("custom-name.zip");
        let outcome = run_full_backup(home, &dest3, 1).expect("backup custom dest");
        match outcome {
            FullOutcome::Created(report) => assert_eq!(report.pruned, 0),
            other => panic!("expected Created, got {other:?}"),
        }
        assert!(
            dest_dir
                .join("hermes-backup-2020-01-02-000000.zip")
                .is_file(),
            "non-prefixed dest must not prune prefixed siblings"
        );
        assert!(
            dest_dir
                .join("hermes-backup-2019-01-01-000000.zip")
                .is_file()
        );
    }

    #[test]
    fn backup_lock_contends_while_held() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let guard = acquire_backup_lock(home).expect("first lock");
        match acquire_backup_lock(home) {
            Err(BackupLockError::Contended(path)) => {
                assert_eq!(path, home.join(".backup.lock"));
            }
            Err(other) => panic!("expected contention, got {other:?}"),
            Ok(_) => panic!("second acquire must contend while the first holds"),
        }
        drop(guard);
        let _again = acquire_backup_lock(home).expect("relock after drop");
    }

    #[test]
    fn empty_home_is_empty_outcome_without_dest() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let dest = home.join("out.zip");
        let outcome = run_full_backup(home, &dest, 3).expect("empty backup");
        assert!(matches!(outcome, FullOutcome::Empty { .. }));
        assert!(!dest.exists(), "no dest file for an empty home");
    }

    fn seed_quick_home(home: &Path) {
        let _holder = seed_holder_db(home, "state.db");
        write_file(home, "config.yaml", b"model: x\n");
        write_file(home, "cron/jobs.json", b"{}\n");
        write_file(home, "kanban/boards/b1/board.db", b"");
        // Regenerable board subtrees are excluded from quick copies.
        write_file(home, "kanban/boards/b1/workspaces/scratch.txt", b"scratch");
        write_file(home, "kanban/boards/b1/attachments/big.bin", b"big");
    }

    fn seed_old_snapshots(home: &Path, count: usize) {
        let root = home.join(QUICK_SNAPSHOTS_DIR);
        for index in 0..count {
            let dir = root.join(format!("19600101-0000{index:02}"));
            fs::create_dir_all(&dir).expect("old snapshot");
            fs::write(dir.join("manifest.json"), b"{}\n").expect("old manifest");
        }
    }

    #[test]
    fn quick_snapshot_manifest_and_prune() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_quick_home(home);
        write_file(home, "auth.json", b"{}");
        write_file(home, "auth.json.corrupt", b"invalid auth fixture");
        write_file(home, "auth.json.corrupt.1", b"later invalid auth fixture");
        write_file(home, "auth.json.corrupt.1.import-tmp", b"staged import");
        seed_old_snapshots(home, 25);
        let outcome = run_quick_snapshot(home, Some("test1"), 0).expect("quick snapshot");
        let snap_id = outcome.snap_id.expect("snapshot created");
        assert_eq!(snap_id, "19700101-000000-test1");
        assert!(outcome.failed_dbs.is_empty(), "{:?}", outcome.failed_dbs);
        // Complete snapshot: pruned to the newest 20 (25 seeded
        // plus the new one = 26, so 6 oldest went).
        assert_eq!(outcome.pruned, 6, "pruned count");
        assert_eq!(outcome.snapshot_count, 20);

        let snap_dir = home.join(QUICK_SNAPSHOTS_DIR).join(&snap_id);
        let manifest_text = fs::read_to_string(snap_dir.join("manifest.json")).expect("manifest");
        let manifest: serde_json::Value =
            serde_json::from_str(&manifest_text).expect("manifest json");
        assert_eq!(manifest["id"], snap_id);
        assert_eq!(manifest["timestamp"], "19700101-000000");
        assert_eq!(manifest["label"], "test1");
        let files = manifest["files"].as_object().expect("files object");
        for expected in [
            "state.db",
            "config.yaml",
            "auth.json",
            "auth.json.corrupt",
            "auth.json.corrupt.1",
            "cron/jobs.json",
            "kanban/boards/b1/board.db",
        ] {
            assert!(files.contains_key(expected), "manifest has {expected}");
        }
        assert!(
            !files
                .keys()
                .any(|k| k.contains("workspaces") || k.contains("attachments")),
            "regenerable board subtrees excluded: {files:?}"
        );
        assert_eq!(
            manifest["failed_dbs"],
            serde_json::json!([]),
            "no failed dbs"
        );
        assert_eq!(
            fs::read(snap_dir.join("config.yaml")).expect("snap config"),
            b"model: x\n"
        );
        assert!(!files.contains_key("auth.json.corrupt.1.import-tmp"));
        let numbered = snap_dir.join("auth.json.corrupt.1");
        assert_eq!(fs::read(&numbered).unwrap(), b"later invalid auth fixture");
        let preserved = snap_dir.join("auth.json.corrupt");
        assert_eq!(
            fs::read(&preserved).expect("saved auth bytes"),
            b"invalid auth fixture"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            for path in [preserved, numbered] {
                assert_eq!(
                    fs::metadata(path).unwrap().permissions().mode() & 0o777,
                    0o600
                );
            }
        }
        assert_eq!(
            read_state_meta_value(&snap_dir.join("state.db"), "backup_probe").as_deref(),
            Some("wal-row"),
            "quick state.db is a WAL-safe snapshot"
        );
    }

    #[test]
    fn quick_failed_db_publishes_without_pruning() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        write_file(home, "config.yaml", b"model: x\n");
        write_file(home, "state.db", b"not a database, definitely garbage");
        seed_old_snapshots(home, 25);
        let outcome = run_quick_snapshot(home, None, 0).expect("quick with failed db");
        assert!(outcome.snap_id.is_some(), "other files still captured");
        assert_eq!(outcome.failed_dbs, vec!["state.db".to_owned()]);
        assert_eq!(outcome.pruned, 0, "incomplete snapshot must not prune");
        assert_eq!(outcome.snapshot_count, 26, "all seeded snapshots preserved");
        let snap_dir = home
            .join(QUICK_SNAPSHOTS_DIR)
            .join(outcome.snap_id.expect("id"));
        let manifest: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(snap_dir.join("manifest.json")).expect("manifest"),
        )
        .expect("manifest json");
        assert_eq!(manifest["failed_dbs"], serde_json::json!(["state.db"]));
        assert_eq!(manifest["complete"], serde_json::json!(false));
        assert_eq!(manifest["incomplete"], serde_json::json!(true));
        assert!(
            !snap_dir.join("state.db").exists(),
            "failed db not captured"
        );
    }

    #[test]
    fn collect_excludes_stale_db_stage_names() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        write_file(home, "config.yaml", b"model: x\n");
        write_file(home, ".backup-db-stage-1-2.db", b"stale stage");
        write_file(home, ".backup-db-stage-9/inner.txt", b"stale stage dir");
        let out = home.join("out.zip");
        let result = collect_backup_entries(home, &out).expect("collect");
        let rels = rel_set(&result);
        assert!(rels.contains("config.yaml"), "kept: {rels:?}");
        assert!(
            !rels.iter().any(|r| r
                .rsplit('/')
                .next()
                .is_some_and(|leaf| leaf.starts_with(DB_STAGE_PREFIX))),
            "stale db-stage names excluded at any depth: {rels:?}"
        );
    }

    #[test]
    #[cfg(unix)]
    fn write_member_refuses_replaced_source_without_archiving_it() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        write_file(home, "config.yaml", b"model: x\n");
        let out = home.join("out.zip");
        let collected = collect_backup_entries(home, &out).expect("collect");
        let entry = collected
            .entries
            .iter()
            .find(|e| e.rel == "config.yaml")
            .expect("config entry")
            .clone();
        fs::rename(&entry.abs, home.join("original.yaml")).expect("retain original inode");
        write_file(home, "config.yaml", b"model: x\n");
        let zip_file = fs::File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(out)
            .expect("probe zip");
        let mut writer = zip::ZipWriter::new(zip_file);
        assert!(write_member(&mut writer, &entry.rel, &entry.abs, &entry.pin).is_err());
        let archive = zip::ZipArchive::new(writer.finish().expect("finish zip")).expect("read zip");
        assert!(archive.is_empty());
    }

    #[test]
    fn quick_includes_rust_cron_db_content() {
        assert!(
            QUICK_STATE_FILES.contains(&"cron.db"),
            "Rust ticker store is a quick state file"
        );
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let cron_holder = seed_holder_db(home, "cron.db");
        write_file(home, "config.yaml", b"model: x\n");
        let outcome = run_quick_snapshot(home, None, 0).expect("quick");
        assert!(outcome.complete, "clean capture: {outcome:?}");
        let snap_dir = home
            .join(QUICK_SNAPSHOTS_DIR)
            .join(outcome.snap_id.expect("id"));
        let manifest: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(snap_dir.join("manifest.json")).expect("manifest"),
        )
        .expect("manifest json");
        assert!(
            manifest["files"]
                .as_object()
                .expect("files")
                .contains_key("cron.db"),
            "manifest lists cron.db: {manifest}"
        );
        assert_eq!(
            read_state_meta_value(&snap_dir.join("cron.db"), "backup_probe").as_deref(),
            Some("wal-row"),
            "cron.db content captured WAL-safely"
        );
        drop(cron_holder);
    }

    #[test]
    #[cfg(unix)]
    fn quick_failed_non_db_capture_marks_incomplete_without_pruning() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        write_file(home, "config.yaml", b"model: x\n");
        let fifo_ok = std::process::Command::new("mkfifo")
            .arg(home.join(".env"))
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        assert!(fifo_ok, "mkfifo fixture");
        seed_old_snapshots(home, 25);
        let outcome = run_quick_snapshot(home, None, 0).expect("quick with failed capture");
        assert!(outcome.snap_id.is_some(), "other files still captured");
        assert!(!outcome.complete, "capture must be incomplete: {outcome:?}");
        assert!(
            outcome.failed_captures.iter().any(|f| f == ".env"),
            "failed capture named: {:?}",
            outcome.failed_captures
        );
        assert_eq!(outcome.pruned, 0, "incomplete snapshot must not prune");
        assert_eq!(outcome.snapshot_count, 26, "all seeded snapshots preserved");
        let snap_dir = home
            .join(QUICK_SNAPSHOTS_DIR)
            .join(outcome.snap_id.expect("id"));
        let manifest: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(snap_dir.join("manifest.json")).expect("manifest"),
        )
        .expect("manifest json");
        assert_eq!(manifest["complete"], serde_json::json!(false));
        assert_eq!(manifest["incomplete"], serde_json::json!(true));
        assert!(
            manifest["failed"]
                .as_array()
                .expect("failed list")
                .iter()
                .any(|f| f == ".env"),
            "manifest failed list names .env: {manifest}"
        );
        assert!(
            manifest["failed_captures"]
                .as_array()
                .expect("failed_captures list")
                .iter()
                .any(|f| f == ".env"),
            "manifest failed_captures names .env: {manifest}"
        );
        assert!(!snap_dir.join(".env").exists(), "failed capture absent");
    }

    #[test]
    #[cfg(unix)]
    fn quick_symlink_sources_refused_and_named() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        write_file(home, "config.yaml", b"model: x\n");
        let outside_file = write_file(dir.path(), "outside.env", b"outside-bytes\n");
        std::os::unix::fs::symlink(&outside_file, home.join(".env")).expect("link .env");
        let outside_cron = dir.path().join("outside-cron");
        fs::create_dir_all(&outside_cron).expect("outside cron dir");
        fs::write(outside_cron.join("jobs.json"), b"{}\n").expect("outside jobs");
        std::os::unix::fs::symlink(&outside_cron, home.join("cron")).expect("link cron dir");
        seed_old_snapshots(home, 25);
        let outcome = run_quick_snapshot(home, None, 0).expect("quick with symlink sources");
        assert!(!outcome.complete, "must be incomplete: {outcome:?}");
        for named in [".env", "cron/jobs.json"] {
            assert!(
                outcome.failed_captures.iter().any(|f| f == named),
                "failed capture names {named}: {:?}",
                outcome.failed_captures
            );
        }
        assert_eq!(outcome.pruned, 0, "incomplete snapshot must not prune");
        let snap_dir = home
            .join(QUICK_SNAPSHOTS_DIR)
            .join(outcome.snap_id.expect("snapshot still published"));
        assert!(!snap_dir.join(".env").exists(), "linked .env not captured");
        assert!(
            !snap_dir.join("cron").exists(),
            "linked cron tree not captured"
        );
    }

    #[test]
    #[cfg(unix)]
    fn snapshot_helper_confinement_and_dst_preservation() {
        use hermes_store::portability::snapshot_db_readonly;
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let holder = seed_holder_db(home, "state.db");
        let dst = home.join("staged.db");
        let outside_dir = tempfile::tempdir().expect("outside tempdir");
        let outside_holder = seed_holder_db(outside_dir.path(), "state.db");
        let err = snapshot_db_readonly(home, &outside_dir.path().join("state.db"), &dst)
            .expect_err("outside source refused");
        assert!(
            err.to_string().contains("outside the profile home"),
            "names the refusal: {err}"
        );
        assert!(!dst.exists(), "refusal creates no dst");
        let link = home.join("link.db");
        std::os::unix::fs::symlink(home.join("state.db"), &link).expect("link db");
        let err = snapshot_db_readonly(home, &link, &dst).expect_err("symlink source refused");
        assert!(
            err.to_string().contains("symlink"),
            "names the refusal: {err}"
        );
        assert!(!dst.exists(), "refusal creates no dst");
        write_file(home, "bad.db", b"definitely not a sqlite database");
        fs::write(&dst, b"pre-existing").expect("seed dst");
        let _err = snapshot_db_readonly(home, &home.join("bad.db"), &dst)
            .expect_err("bad header or existing dst refused");
        assert_eq!(
            fs::read(&dst).expect("dst after"),
            b"pre-existing",
            "pre-existing dst untouched"
        );
        drop(holder);
        drop(outside_holder);
    }

    #[test]
    fn staged_db_archive_stat_failure_cleans_sidecars() {
        let dir = tempfile::tempdir().expect("tempdir");
        let staged = dir.path().join("staged.db");
        let sidecar = write_file(dir.path(), "staged.db-wal", b"staging fixture");
        let file = fs::File::create(dir.path().join("out.zip")).expect("archive");
        let mut writer = zip::ZipWriter::new(file);
        assert!(write_staged_db(&mut writer, "state.db", &staged).is_err());
        assert!(!sidecar.exists());
    }

    #[test]
    fn quick_db_copy_preserves_a_preexisting_destination() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let _holder = seed_holder_db(home, "state.db");
        let db = home.join("state.db");
        let pin = SourcePin::capture(&fs::symlink_metadata(&db).expect("lstat"));
        let stage = home.join("stage");
        let output = write_file(&stage, "state.db", b"pre-existing");
        let mut failed_dbs = Vec::new();
        let mut failed_captures = Vec::new();
        assert_eq!(
            copy_quick_file(
                home,
                &db,
                "state.db",
                &pin,
                &stage,
                &mut failed_dbs,
                &mut failed_captures
            ),
            None
        );
        assert_eq!(failed_dbs, ["state.db"]);
        assert!(failed_captures.is_empty());
        assert_eq!(fs::read(output).expect("existing output"), b"pre-existing");
    }

    #[test]
    #[cfg(unix)]
    fn live_wal_db_checkpoint_between_walk_and_quick_copy_is_captured() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let holder = seed_holder_db(home, "state.db");
        let db_path = home.join("state.db");
        let pin = SourcePin::capture(&fs::symlink_metadata(&db_path).expect("lstat"));
        holder
            .with_connection(|conn| {
                conn.execute(
                    "INSERT INTO state_meta(key, value) VALUES ('checkpoint_probe', hex(zeroblob(65536)))",
                    [],
                )?;
                conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")?;
                Ok(())
            })
            .expect("grow and checkpoint the existing DB");
        assert!(fs::metadata(&db_path).expect("database").len() > pin.size);
        let stage = home.join("stage");
        let mut failed_dbs = Vec::new();
        let mut failed_captures = Vec::new();
        assert!(
            copy_quick_file(
                home,
                &db_path,
                "state.db",
                &pin,
                &stage,
                &mut failed_dbs,
                &mut failed_captures
            )
            .is_some()
        );
        assert!(failed_dbs.is_empty() && failed_captures.is_empty());
        assert_eq!(
            read_state_meta_value(&stage.join("state.db"), "checkpoint_probe"),
            Some("0".repeat(131072))
        );
    }
}
