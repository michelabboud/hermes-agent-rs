//! Dashboard Files, Logs and Git APIs (fan-out package P2).
//!
//! Mirrors the Python `web_routers/files.py` managed-files and `/api/fs`
//! surface, the `status.py` logs router, and `web_routers/git.py` review
//! rail, backed only by the daemon profile's own home directory (hard
//! constraint 1: no other component's files or databases are opened).
//!
//! Confinement (stricter than the Python host-wide defaults, per the
//! package contract): every file and git path resolves under the
//! canonical profile home. `..` components are rejected before
//! resolution, symlink escapes are rejected by canonical-prefix checks,
//! and credential-store names (`.env*`, `config.yaml`, `auth.json`,
//! `.ssh/` trees, ...) are hidden from listings and refused for
//! read/write/delete, mirroring Python's sensitive-path denylist.
//! `state.db` / `cron.db` under the home are write/delete refused so the
//! file browser can never corrupt the daemon's own stores.
//!
//! Git runs fixed-argv via `git -C <confined cwd>` (never a shell),
//! stdin nulled, terminal prompts disabled, with a hard timeout.
//! A missing `git` binary is a structured 503, never a panic.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::io::{Read, Seek};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, UNIX_EPOCH};

use axum::Json;
use axum::body::Body;
use axum::extract::{Multipart, State};
use axum::http::{HeaderMap, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde_json::{Value, json};

use crate::dashboard_api::{DashboardState, iso_from_unix, profile_home};

type ApiResult<T> = Result<T, Response>;

fn err(status: StatusCode, detail: impl Into<String>) -> Response {
    (
        status,
        Json(json!({ "detail": detail.into(), "error": "api_error" })),
    )
        .into_response()
}

fn bad(detail: impl Into<String>) -> Response {
    err(StatusCode::BAD_REQUEST, detail)
}

fn not_found(detail: impl Into<String>) -> Response {
    err(StatusCode::NOT_FOUND, detail)
}

fn forbidden(detail: impl Into<String>) -> Response {
    err(StatusCode::FORBIDDEN, detail)
}

fn server_err(detail: impl Into<String>) -> Response {
    err(StatusCode::INTERNAL_SERVER_ERROR, detail)
}

fn not_implemented(detail: impl Into<String>) -> Response {
    (
        StatusCode::NOT_IMPLEMENTED,
        Json(json!({ "detail": detail.into(), "error": "not_implemented" })),
    )
        .into_response()
}

// ---- caps (mirror Python constants) ----------------------------------------

/// Python `_MANAGED_FILE_MAX_BYTES` (web_server.py).
const MANAGED_FILE_MAX_BYTES: u64 = 100 * 1024 * 1024;
/// Python `_FS_TEXT_SOURCE_MAX_BYTES`.
const FS_TEXT_SOURCE_MAX_BYTES: u64 = 64 * 1024 * 1024;
/// Python `_FS_TEXT_PREVIEW_MAX_BYTES`.
const FS_TEXT_PREVIEW_MAX_BYTES: usize = 512 * 1024;
/// Python `_FS_TEXT_WRITE_MAX_BYTES`.
const FS_TEXT_WRITE_MAX_BYTES: usize = 8 * 1024 * 1024;
/// Python `_FS_DATA_URL_MAX_BYTES` (= WEBAPP_ATTACHMENT_MAX_BYTES).
const FS_DATA_URL_MAX_BYTES: u64 = 16 * 1024 * 1024;
/// Python `_GIT_TIMEOUT` seconds.
const GIT_TIMEOUT_SECS: u64 = 30;

/// Directory basenames hidden from `/api/fs/list` (Python `_FS_READDIR_HIDDEN`).
const FS_READDIR_HIDDEN: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    ".cache",
    ".next",
    ".turbo",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "target",
    "venv",
];

/// Credential-store basenames never listed/read/written (subset of Python's
/// `_SENSITIVE_MANAGED_FILE_BASENAMES` covering Hermes' own stores).
const SENSITIVE_BASENAMES: &[&str] = &[
    "auth.json",
    hermes_store::auth_store::CORRUPT_AUTH_STORE_NAME,
    "auth.lock",
    "credentials",
    "credentials.db",
    "config.yaml",
    "config.yaml.lock",
    hermes_config::AUX_MANIFEST_NAME,
    ".anthropic_oauth.json",
    "google_token.json",
    "google_client_secret.json",
    "google_oauth_pending.json",
    "google_oauth.json",
    "webhook_subscriptions.json",
    "vault.key",
    "vault.json.enc",
    // The dashboard HTTP layer's own bearer token (0600 under the
    // profile home): credential material, never listed/read/written
    // through the file browser.
    crate::state::DASHBOARD_TOKEN_FILENAME,
    ".netrc",
    ".npmrc",
    ".git-credentials",
];

/// Path components (lowercase) whose subtree is credential material.
const SENSITIVE_DIR_PARTS: &[&str] = &[".ssh", ".aws", ".gnupg", "mcp-tokens"];

/// The daemon's own database files: reads allowed (own profile), writes
/// and deletes refused through the file browser.
const OWN_DB_BASENAMES: &[&str] = &["state.db", "cron.db"];
const RESTORE_PARTIAL_PREFIX: &str = ".hermes-partial-";

fn is_sensitive_filename(name: &str) -> bool {
    let lowered = name.to_lowercase();
    if lowered == ".env"
        || lowered.starts_with(".env.")
        || lowered == ".envrc"
        || lowered.starts_with("config.yaml.hermes-")
        || lowered.starts_with("config.yaml.tmp-")
        || lowered.starts_with("auth.json.tmp-")
        || lowered.starts_with(hermes_store::auth_store::CORRUPT_AUTH_STORE_PREFIX)
        || lowered.starts_with(".anthropic_oauth.json.tmp-")
        || lowered.starts_with(".anthropic_oauth.json.tmp.")
        || lowered.starts_with(".upload.tmp-")
        || lowered.starts_with(hermes_config::AUX_MANIFEST_TEMP)
    {
        return true;
    }
    SENSITIVE_BASENAMES.contains(&lowered.as_str())
}

fn is_sensitive_path(path: &Path) -> bool {
    if let Some(name) = path.file_name().and_then(|n| n.to_str())
        && is_sensitive_filename(name)
    {
        return true;
    }
    path.components().any(|c| match c {
        Component::Normal(part) => {
            let name = part.to_string_lossy().to_lowercase();
            name.starts_with(RESTORE_PARTIAL_PREFIX) || SENSITIVE_DIR_PARTS.contains(&name.as_str())
        }
        _ => false,
    })
}

fn is_own_db_name(name: &str) -> bool {
    OWN_DB_BASENAMES.contains(&name.to_lowercase().as_str())
}

// ---- query parsing ----------------------------------------------------------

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

/// Query parameters as a map (last value wins), mirroring the tiny
/// hand parser in `dashboard_api.rs` but covering every key this
/// module consumes. Malformed pairs are skipped, never panics.
fn query_map(uri: &Uri) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let Some(query) = uri.query() else {
        return out;
    };
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        match pair.split_once('=') {
            Some((key, value)) => {
                out.insert(url_decode(key), url_decode(value));
            }
            None => {
                out.insert(url_decode(pair), String::new());
            }
        }
    }
    out
}

fn query_profile(params: &BTreeMap<String, String>) -> Option<String> {
    params.get("profile").cloned()
}

// ---- MIME -------------------------------------------------------------------

fn mime_type_of(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    match ext.as_str() {
        "avi" => "video/x-msvideo",
        "bmp" => "image/bmp",
        "flac" => "audio/flac",
        "gif" => "image/gif",
        "jpeg" | "jpg" => "image/jpeg",
        "m4a" => "audio/mp4",
        "mkv" => "video/x-matroska",
        "mov" => "video/quicktime",
        "mp3" => "audio/mpeg",
        "mp4" => "video/mp4",
        "ogg" | "opus" => "audio/ogg",
        "png" => "image/png",
        "svg" => "image/svg+xml",
        "wav" => "audio/wav",
        "webm" => "video/webm",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "css" => "text/css",
        "csv" => "text/csv",
        "htm" | "html" => "text/html",
        "js" | "mjs" => "text/javascript",
        "json" => "application/json",
        "md" => "text/markdown",
        "py" => "text/x-python",
        "rs" => "text/rustscript",
        "sh" => "text/x-shellscript",
        "toml" | "ini" | "conf" => "text/plain",
        "txt" => "text/plain",
        "xml" => "application/xml",
        "yaml" | "yml" => "application/yaml",
        _ => "application/octet-stream",
    }
}

fn preview_language_of(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    match ext.as_str() {
        "c" | "h" => "c",
        "conf" => "ini",
        "cpp" | "hpp" => "cpp",
        "css" => "css",
        "csv" => "csv",
        "go" => "go",
        "graphql" => "graphql",
        "html" | "htm" => "html",
        "java" => "java",
        "js" | "mjs" => "javascript",
        "json" => "json",
        "jsx" => "jsx",
        "kt" => "kotlin",
        "lua" => "lua",
        "md" => "markdown",
        "py" => "python",
        "rb" => "ruby",
        "rs" => "rust",
        "sh" | "zsh" => "shell",
        "sql" => "sql",
        "svg" => "xml",
        "toml" => "toml",
        "ts" => "typescript",
        "tsx" => "tsx",
        "txt" => "text",
        "xml" => "xml",
        "yaml" | "yml" => "yaml",
        _ => "text",
    }
}

fn looks_binary(data: &[u8]) -> bool {
    if data.is_empty() {
        return false;
    }
    if data.contains(&0) {
        return true;
    }
    let suspicious = data
        .iter()
        .filter(|b| **b < 32 && !matches!(**b, 9 | 10 | 13))
        .count();
    (suspicious as f64 / data.len() as f64) > 0.12
}

// ---- confinement ------------------------------------------------------------

/// Canonical profile-home root (created when missing, as Python's
/// managed-files policy creates its default root).
fn canonical_root(state: &DashboardState, profile: Option<&str>) -> ApiResult<PathBuf> {
    let home = profile_home(state, profile)?;
    if !home.exists()
        && let Err(e) = std::fs::create_dir_all(&home)
    {
        return Err(server_err(format!("create {}: {e}", home.display())));
    }
    home.canonicalize()
        .map_err(|e| server_err(format!("resolve {}: {e}", home.display())))
}

fn has_dotdot(raw: &str) -> bool {
    raw.split('/').any(|part| part == "..") || raw.split('\\').any(|part| part == "..")
}

/// Lexical candidate under `root` (no `..`, absolute paths admitted only
/// when already under the root). The returned path is not yet canonical.
fn lexical_candidate(root: &Path, raw: Option<&str>) -> ApiResult<PathBuf> {
    let text = raw.map(str::trim).unwrap_or("");
    if text.is_empty() || text == "." || text == "/" {
        return Ok(root.to_path_buf());
    }
    if has_dotdot(text) {
        return Err(bad("Path cannot contain '..'"));
    }
    if text.starts_with("file:") {
        return Err(bad("Path must not be a file: URL"));
    }
    let candidate = PathBuf::from(text);
    if candidate.is_absolute() {
        // Normalize `.` components away lexically for the prefix check;
        // canonicalization below settles symlinks.
        Ok(candidate)
    } else {
        Ok(root.join(candidate))
    }
}

#[derive(Clone, Copy)]
enum ManagedAccess {
    Read,
    WriteExisting,
    WriteAllowMissing,
}

/// Resolve `raw` under canonical `root`. Existing paths are fully
/// canonicalized (symlink escapes become 403). For writes of not-yet
/// existing paths the nearest existing ancestor is canonicalized and
/// the remaining tail appended, then the prefix is re-checked.
fn resolve_under(root: &Path, raw: Option<&str>, access: ManagedAccess) -> ApiResult<PathBuf> {
    let candidate = lexical_candidate(root, raw)?;
    let check = |target: &Path| match access {
        ManagedAccess::Read => refuse_sensitive(target),
        ManagedAccess::WriteExisting | ManagedAccess::WriteAllowMissing => {
            refuse_sensitive_write(root, target)
        }
    };
    check(&candidate)?;
    if !matches!(access, ManagedAccess::WriteAllowMissing) || candidate.exists() {
        let resolved = candidate.canonicalize().map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                not_found("Path not found")
            } else {
                bad(format!("Invalid path: {e}"))
            }
        })?;
        if !resolved.starts_with(root) {
            return Err(forbidden("Path outside managed files root"));
        }
        check(&resolved)?;
        return Ok(resolved);
    }
    // Write path that does not exist yet: canonicalize the nearest
    // existing ancestor, append the (dotdot-free) tail, re-check.
    let mut existing = candidate.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if existing.exists() {
            break;
        }
        match (existing.file_name(), existing.parent()) {
            (Some(name), Some(parent)) => {
                tail.push(name.to_os_string());
                existing = parent;
            }
            _ => break,
        }
    }
    let mut resolved = existing
        .canonicalize()
        .map_err(|e| bad(format!("Invalid path: {e}")))?;
    if !resolved.starts_with(root) {
        return Err(forbidden("Path outside managed files root"));
    }
    for part in tail.iter().rev() {
        resolved.push(part);
    }
    if !resolved.starts_with(root) {
        return Err(forbidden("Path outside managed files root"));
    }
    check(&resolved)?;
    Ok(resolved)
}

/// Refuse reads/writes/deletes on credential names (403, Python parity).
fn refuse_sensitive(target: &Path) -> ApiResult<()> {
    if is_sensitive_path(target) {
        return Err(forbidden("Access to sensitive files is not allowed"));
    }
    Ok(())
}

/// Refuse writes/deletes on credentials, daemon databases and chat staging.
fn refuse_sensitive_write(root: &Path, target: &Path) -> ApiResult<()> {
    if target.strip_prefix(root).is_ok_and(|relative| {
        relative.iter().any(|part| {
            part.to_str()
                .is_some_and(|name| name.eq_ignore_ascii_case(CHAT_UPLOAD_DIR))
        })
    }) {
        return Err(forbidden(
            "Writing to the chat upload directory is not allowed",
        ));
    }
    if is_sensitive_path(target) {
        return Err(forbidden("Writing sensitive files is not allowed"));
    }
    if let Some(name) = target.file_name().and_then(|n| n.to_str())
        && is_own_db_name(name)
    {
        return Err(forbidden("Writing sensitive files is not allowed"));
    }
    Ok(())
}

fn managed_meta(root: &Path) -> Value {
    let root_text = root.display().to_string();
    json!({
        "root": root_text,
        "locked_root": root_text,
        "can_change_path": false,
    })
}

fn merge_managed_meta(obj: &mut Value, root: &Path) {
    if let (Some(map), Value::Object(meta)) = (obj.as_object_mut(), managed_meta(root)) {
        map.extend(meta);
    }
}

fn mtime_parts(meta: &std::fs::Metadata) -> (f64, String) {
    let (secs, nanos) = match meta.modified() {
        Ok(t) => match t.duration_since(UNIX_EPOCH) {
            Ok(d) => (d.as_secs(), d.subsec_nanos()),
            Err(e) => {
                let d = e.duration();
                (0u64.wrapping_sub(d.as_secs()), d.subsec_nanos())
            }
        },
        Err(_) => (0, 0),
    };
    let seconds = secs as f64 + nanos as f64 / 1_000_000_000.0;
    (seconds, iso_from_unix(secs))
}

/// One directory-entry row. Carries both the SPA's `ManagedFileEntry`
/// keys (`is_directory`, `mtime`, `mime_type`) and the package keys
/// (`is_dir`, `modified_at`) so either consumer reads correctly.
fn entry_json(root: &Path, path: &Path) -> Option<Value> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_owned();
    if is_sensitive_filename(&name) {
        return None;
    }
    // Symlink escapes are hidden from listings entirely.
    let resolved = match path.canonicalize() {
        Ok(p) => p,
        Err(_) => {
            // Broken link: keep a placeholder only when the link itself
            // sits inside the root (Python parity).
            let lexical_parent = path.parent().unwrap_or(root);
            if lexical_parent
                .canonicalize()
                .ok()
                .is_some_and(|p| p == *root)
                || path.parent().is_some_and(|parent| parent.starts_with(root))
            {
                return Some(json!({
                    "name": name,
                    "path": path.display().to_string(),
                    "is_directory": false,
                    "is_dir": false,
                    "broken_link": true,
                    "size": Value::Null,
                    "mtime": Value::Null,
                    "modified_at": Value::Null,
                    "mime_type": Value::Null,
                }));
            }
            return None;
        }
    };
    if !resolved.starts_with(root) || is_sensitive_path(&resolved) {
        return None;
    }
    let meta = std::fs::metadata(&resolved).ok()?;
    let is_dir = meta.is_dir();
    let (mtime, modified_at) = mtime_parts(&meta);
    Some(json!({
        "name": name,
        "path": resolved.display().to_string(),
        "is_directory": is_dir,
        "is_dir": is_dir,
        "size": if is_dir { Value::Null } else { json!(meta.len()) },
        "mtime": mtime,
        "modified_at": modified_at,
        "mime_type": if is_dir { Value::Null } else { json!(mime_type_of(&resolved)) },
    }))
}

fn write_result(root: &Path, target: &Path) -> Response {
    let entry = entry_json(root, target).unwrap_or_else(|| {
        json!({
            "name": target.file_name().and_then(|n| n.to_str()).unwrap_or(""),
            "path": target.display().to_string(),
            "is_directory": target.is_dir(),
            "is_dir": target.is_dir(),
            "size": std::fs::metadata(target).map(|m| m.len()).ok(),
            "mtime": Value::Null,
            "modified_at": Value::Null,
            "mime_type": mime_type_of(target),
        })
    });
    let mut obj = json!({
        "ok": true,
        "path": target.display().to_string(),
        "entry": entry,
    });
    merge_managed_meta(&mut obj, root);
    Json(obj).into_response()
}

/// Read a regular file fully, enforcing the managed size cap.
fn read_regular_file(target: &Path, cap: u64) -> ApiResult<Vec<u8>> {
    let meta = std::fs::metadata(target).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            not_found("File not found")
        } else {
            server_err(format!("Could not stat file: {e}"))
        }
    })?;
    if meta.is_dir() {
        return Err(bad("Path is not a file"));
    }
    if !meta.is_file() {
        return Err(bad("Only regular files can be read"));
    }
    if meta.len() > cap {
        return Err(err(StatusCode::PAYLOAD_TOO_LARGE, "File is too large"));
    }
    std::fs::read(target).map_err(|e| {
        if e.kind() == std::io::ErrorKind::PermissionDenied {
            forbidden("File is not readable")
        } else {
            server_err(format!("Could not read file: {e}"))
        }
    })
}

/// `Content-Disposition: attachment` value with the filename in the
/// RFC 5987 `filename*=UTF-8''` form (every byte outside
/// `[A-Za-z0-9._-]` percent-encoded). Shared with the kanban
/// attachment download.
pub(crate) fn content_disposition(filename: &str) -> String {
    let mut quoted = String::with_capacity(filename.len());
    for byte in filename.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' => {
                quoted.push(byte as char);
            }
            _ => quoted.push_str(&format!("%{byte:02X}")),
        }
    }
    format!("attachment; filename*=UTF-8''{quoted}")
}

// ---- Confined blob access (shared with kanban attachments) -------------------

/// Why a confined blob could not be read or removed.
#[derive(Debug)]
pub(crate) enum ConfinedFileError {
    /// The path is relative, lies outside the root, holds a `.`/`..`
    /// or NUL, crosses a symlink or non-directory ancestor, or names
    /// something other than a regular file (a symlink included).
    Unavailable,
    /// The path is confined but nothing exists at it (or at one of its
    /// directories).
    Missing,
    /// The regular file is larger than the caller's cap.
    TooLarge,
    /// Any other filesystem failure.
    Io(std::io::Error),
}

/// Split `target` into its parent directory and leaf name when it is
/// an absolute path strictly below the absolute `root` and every
/// component below the root is a plain name. Purely lexical: the
/// filesystem walk that follows refuses symlinks on its own.
fn confined_split(root: &Path, target: &Path) -> Option<(PathBuf, std::ffi::OsString)> {
    if !root.is_absolute()
        || !target.is_absolute()
        || target.as_os_str().as_encoded_bytes().contains(&0)
        || root
            .components()
            .any(|c| matches!(c, Component::CurDir | Component::ParentDir))
    {
        return None;
    }
    let below = target.strip_prefix(root).ok()?;
    if below.as_os_str().is_empty()
        || !below
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
    {
        return None;
    }
    let leaf = target.file_name()?.to_os_string();
    Some((target.parent()?.to_path_buf(), leaf))
}

#[cfg(unix)]
fn confined_walk_error(e: std::io::Error) -> ConfinedFileError {
    match e.raw_os_error() {
        Some(libc::ELOOP | libc::ENOTDIR) => ConfinedFileError::Unavailable,
        Some(libc::ENOENT) => ConfinedFileError::Missing,
        _ => ConfinedFileError::Io(e),
    }
}

/// Pin `parent` by descriptor from `/`, one `O_NOFOLLOW` directory
/// open per component relative to the one before (the upload
/// service's walk, read-only: nothing is created). A symlinked or
/// replaced ancestor can never redirect a later step.
#[cfg(unix)]
fn open_confined_parent(
    _root: &Path,
    parent: &Path,
) -> Result<UploadsDirHandle, ConfinedFileError> {
    use std::os::unix::{ffi::OsStrExt as _, io::AsRawFd as _};
    let mut current = open_uploads_dir_handle(Path::new("/")).map_err(ConfinedFileError::Io)?;
    for component in parent.components().skip(1) {
        let Component::Normal(part) = component else {
            return Err(ConfinedFileError::Unavailable);
        };
        let part =
            std::ffi::CString::new(part.as_bytes()).map_err(|_| ConfinedFileError::Unavailable)?;
        current = open_upload_dir_at(current.as_raw_fd(), &part).map_err(confined_walk_error)?;
    }
    Ok(current)
}

/// Non-Unix: the upload service's pinned-parent opener, read-only.
#[cfg(not(unix))]
fn open_confined_parent(root: &Path, parent: &Path) -> Result<UploadsDirHandle, ConfinedFileError> {
    match std::fs::symlink_metadata(parent) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(ConfinedFileError::Missing);
        }
        Err(e) => return Err(ConfinedFileError::Io(e)),
        Ok(meta) if !meta.is_dir() => return Err(ConfinedFileError::Unavailable),
        Ok(_) => {}
    }
    open_pinned_upload_parent(root, parent, None, |_| {}).map_err(|response| {
        match response.status() {
            StatusCode::FORBIDDEN => ConfinedFileError::Unavailable,
            StatusCode::BAD_REQUEST | StatusCode::NOT_FOUND => ConfinedFileError::Missing,
            status => ConfinedFileError::Io(std::io::Error::other(format!(
                "could not pin the blob directory (status {status})"
            ))),
        }
    })
}

/// Leaf kind relative to the pinned parent, never following a symlink:
/// `Ok(())` for a regular file.
#[cfg(unix)]
fn confined_leaf_is_regular(
    dir: &UploadsDirHandle,
    leaf: &std::ffi::CStr,
) -> Result<(), ConfinedFileError> {
    use std::os::unix::io::AsRawFd as _;
    let mut stat: libc::stat = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        libc::fstatat(
            dir.as_raw_fd(),
            leaf.as_ptr(),
            &mut stat,
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if rc != 0 {
        return Err(confined_walk_error(std::io::Error::last_os_error()));
    }
    if stat.st_mode & libc::S_IFMT != libc::S_IFREG {
        return Err(ConfinedFileError::Unavailable);
    }
    Ok(())
}

#[cfg(unix)]
fn open_confined_leaf(root: &Path, target: &Path) -> Result<std::fs::File, ConfinedFileError> {
    use std::os::unix::{ffi::OsStrExt as _, io::AsRawFd as _, io::FromRawFd as _};
    let (parent, leaf) = confined_split(root, target).ok_or(ConfinedFileError::Unavailable)?;
    let dir = open_confined_parent(root, &parent)?;
    let leaf =
        std::ffi::CString::new(leaf.as_bytes()).map_err(|_| ConfinedFileError::Unavailable)?;
    // Refuse a FIFO, device or socket before opening it at all.
    confined_leaf_is_regular(&dir, &leaf)?;
    let fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            leaf.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK | libc::O_NOCTTY,
        )
    };
    if fd < 0 {
        return Err(confined_walk_error(std::io::Error::last_os_error()));
    }
    Ok(unsafe { std::fs::File::from_raw_fd(fd) })
}

/// Non-Unix: pathname checks after pinning the parent; the leaf must
/// not be a symlink or reparse point (`symlink_metadata`).
#[cfg(not(unix))]
fn open_confined_leaf(root: &Path, target: &Path) -> Result<std::fs::File, ConfinedFileError> {
    let (parent, leaf) = confined_split(root, target).ok_or(ConfinedFileError::Unavailable)?;
    let _dir = open_confined_parent(root, &parent)?;
    let path = parent.join(leaf);
    match std::fs::symlink_metadata(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(ConfinedFileError::Missing),
        Err(e) => Err(ConfinedFileError::Io(e)),
        Ok(meta) if !meta.is_file() => Err(ConfinedFileError::Unavailable),
        Ok(_) => std::fs::File::open(&path).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => ConfinedFileError::Missing,
            _ => ConfinedFileError::Io(e),
        }),
    }
}

/// Read the regular file at `target`, which must lie strictly below
/// the absolute `root`, from the handle opened through pinned
/// ancestors (never following a symlink). The size check runs on the
/// opened handle and again on the bytes read, so a file that grows
/// past `cap` meanwhile is still refused.
pub(crate) fn read_confined_file(
    root: &Path,
    target: &Path,
    cap: u64,
) -> Result<Vec<u8>, ConfinedFileError> {
    let file = open_confined_leaf(root, target)?;
    let meta = file.metadata().map_err(ConfinedFileError::Io)?;
    if !meta.is_file() {
        return Err(ConfinedFileError::Unavailable);
    }
    if meta.len() > cap {
        return Err(ConfinedFileError::TooLarge);
    }
    let mut bytes = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    file.take(cap.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(ConfinedFileError::Io)?;
    if bytes.len() as u64 > cap {
        return Err(ConfinedFileError::TooLarge);
    }
    Ok(bytes)
}

/// Unlink the regular file at `target` (strictly below the absolute
/// `root`) through its pinned parent. `Ok(false)` when it is already
/// gone; a symlink or any other non-regular entry is refused, never
/// removed.
pub(crate) fn remove_confined_file(root: &Path, target: &Path) -> Result<bool, ConfinedFileError> {
    let (parent, leaf) = confined_split(root, target).ok_or(ConfinedFileError::Unavailable)?;
    let dir = match open_confined_parent(root, &parent) {
        Err(ConfinedFileError::Missing) => return Ok(false),
        other => other?,
    };
    #[cfg(unix)]
    {
        use std::os::unix::{ffi::OsStrExt as _, io::AsRawFd as _};
        let leaf =
            std::ffi::CString::new(leaf.as_bytes()).map_err(|_| ConfinedFileError::Unavailable)?;
        match confined_leaf_is_regular(&dir, &leaf) {
            Err(ConfinedFileError::Missing) => return Ok(false),
            other => other?,
        }
        // `unlinkat` never follows the leaf: should it be swapped for a
        // symlink after the check, the link itself (inside the pinned
        // directory) is what goes.
        if unsafe { libc::unlinkat(dir.as_raw_fd(), leaf.as_ptr(), 0) } != 0 {
            let e = std::io::Error::last_os_error();
            if e.kind() == std::io::ErrorKind::NotFound {
                return Ok(false);
            }
            return Err(ConfinedFileError::Io(e));
        }
        Ok(true)
    }
    #[cfg(not(unix))]
    {
        let _pinned = dir;
        let path = parent.join(leaf);
        match std::fs::symlink_metadata(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(ConfinedFileError::Io(e)),
            Ok(meta) if !meta.is_file() => return Err(ConfinedFileError::Unavailable),
            Ok(_) => {}
        }
        match std::fs::remove_file(&path) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(ConfinedFileError::Io(e)),
        }
    }
}

fn download_response(target: &Path, bytes: Vec<u8>) -> Response {
    let name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("download")
        .to_owned();
    let mut resp = (
        StatusCode::OK,
        [(header::CONTENT_TYPE, mime_type_of(target).to_owned())],
        Body::from(bytes),
    )
        .into_response();
    if let Ok(value) = content_disposition(&name).parse() {
        resp.headers_mut()
            .insert(header::CONTENT_DISPOSITION, value);
    }
    resp.headers_mut().insert(
        header::HeaderName::from_static("x-content-type-options"),
        header::HeaderValue::from_static("nosniff"),
    );
    resp
}

// ---- /api/files (managed files) ----------------------------------------------

/// `GET /api/files?path=&profile=` — Python `list_managed_files`.
pub async fn list_files(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let root = match canonical_root(&state, query_profile(&params).as_deref()) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let target = match resolve_under(
        &root,
        params.get("path").map(String::as_str),
        ManagedAccess::Read,
    ) {
        Ok(t) => t,
        Err(e) => return e,
    };
    if !target.exists() {
        return not_found("Path not found");
    }
    if !target.is_dir() {
        return bad("Path is not a directory");
    }
    let read_dir = match std::fs::read_dir(&target) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            return forbidden("Directory is not readable");
        }
        Err(e) => return server_err(format!("Could not read directory: {e}")),
    };
    let mut entries: Vec<Value> = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        // Credential trees are hidden as whole subtrees, not just names.
        if is_sensitive_path(&path) {
            continue;
        }
        if let Some(row) = entry_json(&root, &path) {
            entries.push(row);
        }
    }
    entries.sort_by(|a, b| {
        let a_dir = a["is_directory"].as_bool().unwrap_or(false);
        let b_dir = b["is_directory"].as_bool().unwrap_or(false);
        b_dir.cmp(&a_dir).then_with(|| {
            let an = a["name"].as_str().unwrap_or("").to_lowercase();
            let bn = b["name"].as_str().unwrap_or("").to_lowercase();
            an.cmp(&bn)
        })
    });
    let parent = if target != root {
        json!(target.parent().map(|p| p.display().to_string()))
    } else {
        Value::Null
    };
    let mut obj = json!({
        "path": target.display().to_string(),
        "parent": parent,
        "entries": entries,
    });
    merge_managed_meta(&mut obj, &root);
    Json(obj).into_response()
}

fn resolve_readable_file(
    state: &DashboardState,
    params: &BTreeMap<String, String>,
) -> ApiResult<(PathBuf, PathBuf)> {
    let root = canonical_root(state, query_profile(params).as_deref())?;
    let target = resolve_under(
        &root,
        params.get("path").map(String::as_str),
        ManagedAccess::Read,
    )?;
    Ok((root, target))
}

/// `GET /api/files/read?path=&profile=` — Python `read_managed_file`
/// (base64 data URL, capped at the managed-file limit).
pub async fn read_file(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let (root, target) = match resolve_readable_file(&state, &params) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if !target.exists() {
        return not_found("File not found");
    }
    let bytes = match read_regular_file(&target, MANAGED_FILE_MAX_BYTES) {
        Ok(b) => b,
        Err(e) => return e,
    };
    let size = bytes.len() as u64;
    let mime = mime_type_of(&target);
    let mut obj = json!({
        "name": target.file_name().and_then(|n| n.to_str()).unwrap_or(""),
        "path": target.display().to_string(),
        "size": size,
        "mime_type": mime,
        "data_url": format!("data:{mime};base64,{}", BASE64.encode(&bytes)),
    });
    merge_managed_meta(&mut obj, &root);
    Json(obj).into_response()
}

/// `GET /api/files/download?path=&profile=` — attachment bytes.
pub async fn download_file(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let (_root, target) = match resolve_readable_file(&state, &params) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if !target.exists() {
        return not_found("File not found");
    }
    match read_regular_file(&target, MANAGED_FILE_MAX_BYTES) {
        Ok(bytes) => download_response(&target, bytes),
        Err(e) => e,
    }
}

/// Resolve a write target, refusing sensitive names and directories.
fn resolve_write_target(
    state: &DashboardState,
    profile: Option<&str>,
    raw_path: &str,
    overwrite: bool,
) -> ApiResult<(PathBuf, PathBuf)> {
    let root = canonical_root(state, profile)?;
    let target = resolve_under(&root, Some(raw_path), ManagedAccess::WriteAllowMissing)?;
    if target.exists() && target.is_dir() {
        return Err(err(
            StatusCode::CONFLICT,
            "A directory already exists at that path",
        ));
    }
    if target.exists() && !overwrite {
        return Err(err(StatusCode::CONFLICT, "File already exists"));
    }
    Ok((root, target))
}

fn decode_data_url(text: &str) -> ApiResult<Vec<u8>> {
    let text = text.trim();
    let Some((header, encoded)) = text.split_once(',') else {
        return Err(bad("Upload payload must be a data URL"));
    };
    if !header.starts_with("data:") {
        return Err(bad("Upload payload must be a data URL"));
    }
    if !header.contains(";base64") {
        return Err(bad("Upload payload must be base64 encoded"));
    }
    let data = BASE64
        .decode(encoded.trim())
        .map_err(|_| bad("Upload payload is not valid base64"))?;
    if data.len() as u64 > MANAGED_FILE_MAX_BYTES {
        return Err(err(StatusCode::PAYLOAD_TOO_LARGE, "File is too large"));
    }
    Ok(data)
}

/// `POST /api/files/upload` — JSON `{path, data_url, overwrite}`.
pub async fn upload_file(
    State(state): State<DashboardState>,
    uri: Uri,
    Json(body): Json<Value>,
) -> Response {
    let params = query_map(&uri);
    let (Some(raw_path), Some(data_url)) = (
        body.get("path").and_then(Value::as_str),
        body.get("data_url").and_then(Value::as_str),
    ) else {
        return bad("missing path or data_url");
    };
    let overwrite = body["overwrite"].as_bool().unwrap_or(true);
    let profile = body
        .get("profile")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .or_else(|| query_profile(&params));
    let (root, target) = match resolve_write_target(&state, profile.as_deref(), raw_path, overwrite)
    {
        Ok(v) => v,
        Err(e) => return e,
    };
    let data = match decode_data_url(data_url) {
        Ok(d) => d,
        Err(e) => return e,
    };
    match pinned_atomic_write(&root, &target, &data, overwrite, true) {
        Ok(()) => write_result(&root, &target),
        Err(e) => e,
    }
}

/// `POST /api/files/upload-stream` — multipart `{path, overwrite, file}`
/// (what the SPA Files page sends). Bytes are collected under the same
/// size cap, then staged atomically like the JSON upload.
pub async fn upload_stream(
    State(state): State<DashboardState>,
    mut multipart: Multipart,
) -> Response {
    let mut raw_path: Option<String> = None;
    let mut overwrite = true;
    let mut data: Vec<u8> = Vec::new();
    let mut saw_file = false;
    loop {
        let field = match multipart.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => return bad(format!("malformed multipart upload: {e}")),
        };
        let name = field.name().unwrap_or("").to_owned();
        match name.as_str() {
            "path" => match field.text().await {
                Ok(t) => raw_path = Some(t),
                Err(e) => return bad(format!("malformed multipart field: {e}")),
            },
            "overwrite" => match field.text().await {
                Ok(t) => overwrite = !matches!(t.trim().to_lowercase().as_str(), "false" | "0"),
                Err(e) => return bad(format!("malformed multipart field: {e}")),
            },
            "file" => {
                saw_file = true;
                let mut field = field;
                loop {
                    match field.chunk().await {
                        Ok(Some(chunk)) => {
                            if (data.len() as u64) + (chunk.len() as u64) > MANAGED_FILE_MAX_BYTES {
                                return err(StatusCode::PAYLOAD_TOO_LARGE, "File is too large");
                            }
                            data.extend_from_slice(&chunk);
                        }
                        Ok(None) => break,
                        Err(e) => return bad(format!("malformed multipart upload: {e}")),
                    }
                }
            }
            _ => {
                // Unknown fields are drained and ignored.
                let mut field = field;
                while let Ok(Some(_)) = field.chunk().await {}
            }
        }
    }
    let (Some(raw_path), true) = (raw_path, saw_file) else {
        return bad("missing path or file");
    };
    let (root, target) = match resolve_write_target(&state, None, &raw_path, overwrite) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match pinned_atomic_write(&root, &target, &data, overwrite, true) {
        Ok(()) => write_result(&root, &target),
        Err(e) => e,
    }
}

/// `POST /api/chat/file-upload` — upstream `web_routers/uploads.py`:
/// stage one browser-picked file under the active profile's
/// reserved `.chat-uploads/` dir as `web-<random>-<safe-name>` (0600 file, 0700
/// dir), never at a client-chosen path. Cap is upstream
/// `WEBAPP_ATTACHMENT_MAX_BYTES` (16 MiB); over-cap bytes abort
/// the stage and remove the partial file. The staging directory is
/// pinned beneath the canonical profile home. Only one `file` part is
/// accepted. A second part removes the first file. The reported `size`
/// is the staged file's actual size. No `staged_upload`
/// descriptor is returned: this build has no install identity,
/// which upstream also treats as the legacy path-only flow.
/// A named profile whose home is missing is a 404 (an upload
/// never recreates a deleted home).
const CHAT_UPLOAD_MAX_BYTES: u64 = 16 * 1024 * 1024;
const CHAT_UPLOAD_RETENTION_SECS: u64 = 7 * 24 * 60 * 60;
const CHAT_UPLOAD_DIR: &str = ".chat-uploads";
const UPLOAD_NONCE_BYTES: usize = 8;

struct ChatUploadName;

impl ChatUploadName {
    const PREFIX: &'static str = "web-";
    const MAX_LEAF_LEN: usize = 120;

    fn generate(filename: &str) -> String {
        format!(
            "{}{}-{}",
            Self::PREFIX,
            chat_upload_random_hex(),
            chat_upload_safe_filename(filename)
        )
    }

    fn recognizes(name: &str) -> bool {
        let Some((nonce, leaf)) = name
            .strip_prefix(Self::PREFIX)
            .and_then(|s| s.split_once('-'))
        else {
            return false;
        };
        let safe_edge = |byte: &u8| byte.is_ascii_alphanumeric() || *byte == b'_';
        let leaf = leaf.as_bytes();
        nonce.len() == UPLOAD_NONCE_BYTES * 2
            && nonce.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            && leaf.len() <= Self::MAX_LEAF_LEN
            && leaf.first().is_some_and(safe_edge)
            // A leaf truncated at the length cap may end in punctuation.
            && (leaf.len() == Self::MAX_LEAF_LEN || leaf.last().is_some_and(safe_edge))
            && leaf.iter().all(|b| safe_edge(b) || matches!(b, b'.' | b'-'))
    }
}

fn chat_upload_safe_filename(filename: &str) -> String {
    fn sanitize(part: &str) -> String {
        let mut out = String::with_capacity(part.len());
        let mut in_run = false;
        for ch in part.chars() {
            if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
                out.push(ch);
                in_run = false;
            } else if !in_run {
                out.push('-');
                in_run = true;
            }
        }
        out
    }
    let basename = filename.rsplit(['/', '\\']).next().unwrap_or("attachment");
    let (stem, suffix) = match basename.rfind('.') {
        Some(pos) if pos > 0 => (&basename[..pos], &basename[pos..]),
        _ => (basename, ""),
    };
    let stem_sanitized = sanitize(stem);
    let stem_trimmed = stem_sanitized.trim_matches(['.', '-']);
    let suffix_sanitized = sanitize(suffix);
    let suffix_trimmed = suffix_sanitized.trim_end_matches(['.', '-']);
    let suffix_capped: String = suffix_trimmed
        .chars()
        .take(ChatUploadName::MAX_LEAF_LEN - 1)
        .collect();
    let stem_base = if stem_trimmed.is_empty() {
        "attachment".to_owned()
    } else {
        stem_trimmed.to_owned()
    };
    let stem_cap = ChatUploadName::MAX_LEAF_LEN - suffix_capped.len();
    let stem_capped: String = stem_base.chars().take(stem_cap).collect();
    format!("{stem_capped}{suffix_capped}")
}

fn chat_upload_random_hex() -> String {
    let mut buf = [0u8; UPLOAD_NONCE_BYTES];
    let filled = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut buf))
        .is_ok();
    if !filled {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mixed = nanos ^ ((std::process::id() as u128) << 64);
        buf.copy_from_slice(&mixed.to_le_bytes()[..UPLOAD_NONCE_BYTES]);
    }
    buf.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(unix)]
type UploadsDirHandle = std::fs::File;

#[cfg(windows)]
struct UploadsDirHandle {
    // These handles deny delete sharing, pinning every parent name until
    // the pathname-based operations finish.
    _directories: Vec<std::fs::File>,
}

#[cfg(not(any(unix, windows)))]
struct UploadsDirHandle;

/// Prune stale staged uploads relative to the pinned uploads dir
/// handle, never by pathname: the handler opens the handle first
/// and prunes through it, so a swapped staging pathname cannot
/// redirect the prune into an outside directory.
#[cfg(unix)]
fn prune_stale_chat_uploads(dir_handle: &UploadsDirHandle, _canonical_uploads: &Path) {
    use std::os::unix::io::AsRawFd as _;
    let dir_fd = dir_handle.as_raw_fd();
    let cutoff_secs = std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| i128::from(d.as_secs()) - i128::from(CHAT_UPLOAD_RETENTION_SECS))
        .unwrap_or(0);
    // Reopen "." for a private directory cursor, keeping confinement and
    // close-on-exec. fdopendir takes ownership of this descriptor.
    let scan_fd = unsafe { libc::openat(dir_fd, c".".as_ptr(), UPLOAD_DIR_FLAGS | libc::O_RDONLY) };
    if scan_fd < 0 {
        eprintln!(
            "could not open staged upload directory for pruning: {}",
            std::io::Error::last_os_error()
        );
        return;
    }
    let dir = unsafe { libc::fdopendir(scan_fd) };
    if dir.is_null() {
        let e = std::io::Error::last_os_error();
        unsafe { libc::close(scan_fd) };
        eprintln!("could not start staged upload pruning: {e}");
        return;
    }
    loop {
        let entry = unsafe { libc::readdir(dir) };
        if entry.is_null() {
            break;
        }
        let name = unsafe { std::ffi::CStr::from_ptr((*entry).d_name.as_ptr().cast()) };
        if !name.to_str().is_ok_and(ChatUploadName::recognizes) {
            continue;
        }
        let mut stat: libc::stat = unsafe { std::mem::zeroed() };
        let rc =
            unsafe { libc::fstatat(dir_fd, name.as_ptr(), &mut stat, libc::AT_SYMLINK_NOFOLLOW) };
        if rc != 0 || (stat.st_mode & libc::S_IFMT) != libc::S_IFREG {
            continue;
        }
        if i128::from(stat.st_mtime) < cutoff_secs {
            unlink_staged_upload(dir_handle, name);
        }
    }
    unsafe { libc::closedir(dir) };
}

/// Prune by pathname off Unix. Windows holds open the directory
/// and its ancestors without delete sharing. On other platforms
/// the canonicalization check reduces pathname races.
#[cfg(not(unix))]
fn prune_stale_chat_uploads(_dir_handle: &UploadsDirHandle, canonical_uploads: &Path) {
    let cutoff = std::time::SystemTime::now() - Duration::from_secs(CHAT_UPLOAD_RETENTION_SECS);
    let Ok(canon) = std::fs::canonicalize(canonical_uploads) else {
        return;
    };
    if canon != canonical_uploads {
        return;
    }
    let Ok(entries) = std::fs::read_dir(&canon) else {
        return;
    };
    for entry in entries.flatten() {
        if !entry
            .file_name()
            .to_str()
            .is_some_and(ChatUploadName::recognizes)
        {
            continue;
        }
        let path = entry.path();
        let Ok(metadata) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if !metadata.file_type().is_file() {
            continue;
        }
        let stale = metadata
            .modified()
            .map(|modified| modified < cutoff)
            .unwrap_or(false);
        if !stale {
            continue;
        }
        // Re-verify immediately before the remove: the parent must
        // still canonicalize to the pinned uploads directory.
        let parent_matches = path
            .parent()
            .and_then(|p| std::fs::canonicalize(p).ok())
            .map(|c| c == canonical_uploads)
            .unwrap_or(false);
        if parent_matches {
            let _ = std::fs::remove_file(&path);
        }
    }
}

#[cfg(unix)]
const UPLOAD_DIR_FLAGS: libc::c_int = libc::O_DIRECTORY | libc::O_CLOEXEC | libc::O_NOFOLLOW;

#[cfg(any(target_os = "linux", target_os = "android"))]
const UPLOAD_DIR_LOOKUP: libc::c_int = libc::O_PATH;
#[cfg(target_vendor = "apple")]
const UPLOAD_DIR_LOOKUP: libc::c_int = libc::O_SEARCH;
#[cfg(all(
    unix,
    not(any(target_os = "linux", target_os = "android", target_vendor = "apple"))
))]
const UPLOAD_DIR_LOOKUP: libc::c_int = libc::O_RDONLY;

#[cfg(unix)]
fn open_upload_dir_at(fd: libc::c_int, path: &std::ffi::CStr) -> std::io::Result<UploadsDirHandle> {
    use std::os::unix::io::FromRawFd as _;
    let fd = unsafe { libc::openat(fd, path.as_ptr(), UPLOAD_DIR_FLAGS | UPLOAD_DIR_LOOKUP) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(unsafe { std::fs::File::from_raw_fd(fd) })
}

#[cfg(unix)]
fn open_uploads_dir_handle(uploads: &Path) -> std::io::Result<UploadsDirHandle> {
    use std::os::unix::ffi::OsStrExt as _;
    let path = std::ffi::CString::new(uploads.as_os_str().as_bytes())?;
    open_upload_dir_at(libc::AT_FDCWD, &path)
}

#[cfg(not(any(unix, windows)))]
fn open_uploads_dir_handle(uploads: &Path) -> std::io::Result<UploadsDirHandle> {
    if uploads.is_dir() {
        Ok(UploadsDirHandle)
    } else {
        Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "upload directory does not exist",
        ))
    }
}

/// Walk a canonical parent by descriptor. Every lookup and mkdir is
/// relative to the directory just opened, so replacing an ancestor can
/// never make a later operation follow a symlink.
#[cfg(unix)]
fn open_pinned_upload_parent(
    root: &Path,
    parent: &Path,
    create_mode: Option<libc::mode_t>,
    mut opened_component: impl FnMut(&Path),
) -> ApiResult<UploadsDirHandle> {
    use std::os::unix::{ffi::OsStrExt as _, io::AsRawFd as _};
    let mut walked = PathBuf::from("/");
    let mut current = open_uploads_dir_handle(&walked)
        .map_err(|e| server_err(format!("Could not open filesystem root: {e}")))?;
    for component in parent.components().skip(1) {
        let std::path::Component::Normal(part) = component else {
            return Err(forbidden("Invalid upload directory component"));
        };
        walked.push(part);
        let part = std::ffi::CString::new(part.as_bytes())
            .map_err(|_| bad("Upload directory contains NUL"))?;
        let opened = open_upload_dir_at(current.as_raw_fd(), &part);
        let opened = match (opened, create_mode) {
            (Err(e), Some(mode))
                if e.kind() == std::io::ErrorKind::NotFound
                    && walked.starts_with(root)
                    && walked != root =>
            {
                let rc = unsafe { libc::mkdirat(current.as_raw_fd(), part.as_ptr(), mode) };
                if rc != 0 {
                    let e = std::io::Error::last_os_error();
                    if e.kind() != std::io::ErrorKind::AlreadyExists {
                        return Err(server_err(format!(
                            "Could not create upload directory: {e}"
                        )));
                    }
                }
                open_upload_dir_at(current.as_raw_fd(), &part)
            }
            (opened, _) => opened,
        };
        current = opened.map_err(|e| match e.raw_os_error() {
            Some(libc::ELOOP | libc::ENOTDIR) => {
                forbidden("Upload directory contains a symlink or non-directory component")
            }
            Some(libc::ENOENT) => bad("Parent directory does not exist"),
            _ => server_err(format!("Could not open upload directory: {e}")),
        })?;
        opened_component(&walked);
    }
    Ok(current)
}

#[cfg(windows)]
fn open_pinned_upload_parent(
    root: &Path,
    parent: &Path,
    create_mode: Option<u32>,
    _opened_component: impl FnMut(&Path),
) -> ApiResult<UploadsDirHandle> {
    use std::os::windows::fs::{MetadataExt as _, OpenOptionsExt as _};
    const FILE_TRAVERSE: u32 = 0x20;
    const FILE_READ_ATTRIBUTES: u32 = 0x80;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const FILE_SHARE_READ: u32 = 1;
    const FILE_SHARE_WRITE: u32 = 2;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
    let options = {
        let mut options = std::fs::OpenOptions::new();
        options
            .access_mode(FILE_TRAVERSE | FILE_READ_ATTRIBUTES | SYNCHRONIZE)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT);
        options
    };
    let ancestors: Vec<&Path> = parent
        .ancestors()
        .take_while(|path| path.is_absolute())
        .collect();
    let mut directories = Vec::with_capacity(ancestors.len());
    for path in ancestors.into_iter().rev() {
        let opened = match options.open(path) {
            Err(e)
                if e.kind() == std::io::ErrorKind::NotFound
                    && create_mode.is_some()
                    && path.starts_with(root)
                    && path != root =>
            {
                if let Err(e) = std::fs::create_dir(path)
                    && e.kind() != std::io::ErrorKind::AlreadyExists
                {
                    return Err(server_err(format!(
                        "Could not create upload directory: {e}"
                    )));
                }
                options.open(path)
            }
            opened => opened,
        };
        let directory =
            opened.map_err(|e| server_err(format!("Could not open upload directory: {e}")))?;
        let meta = directory
            .metadata()
            .map_err(|e| server_err(format!("Could not inspect upload directory: {e}")))?;
        if !meta.is_dir() || meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(forbidden(
                "Upload directory contains a reparse point or non-directory component",
            ));
        }
        directories.push(directory);
    }
    Ok(UploadsDirHandle {
        _directories: directories,
    })
}

#[cfg(windows)]
#[allow(dead_code)] // Windows production paths use the pinned-parent opener; tests call this directly.
fn open_uploads_dir_handle(uploads: &Path) -> std::io::Result<UploadsDirHandle> {
    if !uploads.is_absolute() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "upload directory path must be absolute",
        ));
    }
    open_pinned_upload_parent(uploads, uploads, None, |_| {}).map_err(|response| {
        let kind = match response.status() {
            StatusCode::FORBIDDEN => std::io::ErrorKind::PermissionDenied,
            StatusCode::NOT_FOUND => std::io::ErrorKind::NotFound,
            _ => std::io::ErrorKind::Other,
        };
        std::io::Error::new(kind, "could not open upload directory")
    })
}

#[cfg(not(any(unix, windows)))]
fn open_pinned_upload_parent(
    root: &Path,
    parent: &Path,
    create_mode: Option<u32>,
    _opened_component: impl FnMut(&Path),
) -> ApiResult<UploadsDirHandle> {
    let rel_parent = parent
        .strip_prefix(root)
        .map_err(|_| forbidden("Upload target escapes profile root"))?;
    let mut walked = root.to_path_buf();
    for component in rel_parent.components() {
        if std::fs::canonicalize(&walked).ok().as_deref() != Some(walked.as_path()) {
            return Err(forbidden("Upload directory changed during upload"));
        }
        walked.push(component);
        if create_mode.is_some()
            && !walked.is_dir()
            && let Err(e) = std::fs::create_dir(&walked)
            && e.kind() != std::io::ErrorKind::AlreadyExists
        {
            return Err(server_err(format!(
                "Could not create upload directory: {e}"
            )));
        }
    }
    if std::fs::canonicalize(parent).ok().as_deref() != Some(parent) {
        return Err(forbidden("Upload directory changed during upload"));
    }
    open_uploads_dir_handle(parent)
        .map_err(|e| server_err(format!("Could not open upload directory: {e}")))
}

/// Create one staged upload file by bare name, relative to the
/// pinned uploads dir handle (Unix `openat` with `O_EXCL`, the
/// caller's creation mode, and no symlink following). The name is minted by the caller
/// (`web-<hex>-<safe-name>`, no separators). Non-Unix fallback
/// re-canonicalizes the directory immediately before the create
/// and verifies the staged file's canonical parent right after.
#[cfg(unix)]
fn create_staged_upload_file(
    dir_handle: &UploadsDirHandle,
    _canonical_uploads: &Path,
    name: &str,
    mode: u32,
) -> std::io::Result<std::fs::File> {
    use std::os::unix::io::{AsRawFd as _, FromRawFd as _};
    let c_name = std::ffi::CString::new(name).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "staged upload name contains NUL",
        )
    })?;
    let fd = unsafe {
        libc::openat(
            dir_handle.as_raw_fd(),
            c_name.as_ptr(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_CLOEXEC | libc::O_NOFOLLOW,
            // Variadic mode argument must be c_uint (macOS
            // mode_t is u16 and cannot pass through `...`).
            mode as libc::c_uint,
        )
    };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(unsafe { std::fs::File::from_raw_fd(fd) })
}

#[cfg(not(unix))]
fn create_staged_upload_file(
    _dir_handle: &UploadsDirHandle,
    canonical_uploads: &Path,
    name: &str,
    _mode: u32,
) -> std::io::Result<std::fs::File> {
    let canon_dir = std::fs::canonicalize(canonical_uploads)?;
    if canon_dir != canonical_uploads {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "upload directory changed before staging",
        ));
    }
    let path = canon_dir.join(name);
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    let file = options.open(&path)?;
    let canon_file = path.canonicalize()?;
    if canon_file.parent() != Some(canonical_uploads) {
        // Remove the escaped creation only while the pathname
        // still resolves to the pinned directory; removing by
        // pathname after a further swap could delete an outside
        // file. Residual (documented): between verifying the
        // parent and removing, the pathname could still swap on
        // non-Unix, where no dirfd-relative unlink exists.
        if std::fs::canonicalize(canonical_uploads).ok().as_deref() == Some(canonical_uploads) {
            let _ = std::fs::remove_file(canonical_uploads.join(name));
        }
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "staged file escaped the upload directory",
        ));
    }
    Ok(file)
}

/// Remove a staged upload by bare name relative to the pinned dir
/// handle (Unix `unlinkat`), so cleanup cannot be redirected by a
/// swapped `uploads` pathname either.
#[cfg(unix)]
fn unlink_staged_upload(dir_handle: &UploadsDirHandle, name: &std::ffi::CStr) {
    use std::os::unix::io::AsRawFd as _;
    if unsafe { libc::unlinkat(dir_handle.as_raw_fd(), name.as_ptr(), 0) } != 0 {
        let e = std::io::Error::last_os_error();
        if e.kind() != std::io::ErrorKind::NotFound {
            eprintln!("could not remove staged upload: {e}");
        }
    }
}

#[cfg(unix)]
fn remove_staged_upload_file(dir_handle: &UploadsDirHandle, _canonical_uploads: &Path, name: &str) {
    match std::ffi::CString::new(name) {
        Ok(name) => unlink_staged_upload(dir_handle, &name),
        Err(e) => eprintln!("invalid staged upload name: {e}"),
    }
}

#[cfg(not(unix))]
fn remove_staged_upload_file(_dir_handle: &UploadsDirHandle, canonical_uploads: &Path, name: &str) {
    // Check again before cleanup. The pathname can still change on platforms
    // where these operations are pathname-based.
    if std::fs::canonicalize(canonical_uploads).ok().as_deref() == Some(canonical_uploads)
        && let Err(e) = std::fs::remove_file(canonical_uploads.join(name))
        && e.kind() != std::io::ErrorKind::NotFound
    {
        eprintln!("could not remove staged upload: {e}");
    }
}

/// Remove a staged upload through the pinned handle when the bare
/// name is known; fall back to the pathname only when it is not.
fn cleanup_staged_upload(
    dir_handle: &UploadsDirHandle,
    canonical_uploads: &Path,
    name: Option<&str>,
    path: &Path,
) {
    match name {
        Some(name) => remove_staged_upload_file(dir_handle, canonical_uploads, name),
        None => {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Whether `candidate` still resolves (canonically) to a file
/// directly inside `canonical_uploads`. Used before reporting a
/// staged upload: creation was pinned to the dir handle, but the
/// reported pathname is only honest while it still resolves to
/// that same directory.
fn staged_upload_path_confined(canonical_uploads: &Path, candidate: &Path) -> bool {
    match candidate.canonicalize() {
        Ok(canonical) => canonical == candidate && canonical.parent() == Some(canonical_uploads),
        Err(_) => false,
    }
}

fn pinned_parent_matches(dir_handle: &UploadsDirHandle, parent: &Path) -> bool {
    if parent.canonicalize().ok().as_deref() != Some(parent) {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        matches!(
            (dir_handle.metadata(), std::fs::symlink_metadata(parent)),
            (Ok(pinned), Ok(current))
                if current.is_dir() && pinned.ino() == current.ino() && pinned.dev() == current.dev()
        )
    }
    #[cfg(not(unix))]
    {
        let _ = dir_handle;
        true
    }
}

/// Publish a staged temp file onto its final bare name relative
/// to the pinned dir handle (Unix `renameat`, or `linkat` +
/// `unlinkat` when overwriting is refused so an existing file
/// discovered at publish time is never replaced). A swapped
/// parent pathname cannot redirect the publish: both names are
/// resolved against the open handle, not the pathname.
#[cfg(unix)]
fn publish_staged_upload_file(
    dir_handle: &UploadsDirHandle,
    _canonical_parent: &Path,
    temp_name: &str,
    final_name: &OsStr,
    overwrite: bool,
) -> std::io::Result<()> {
    use std::os::unix::ffi::OsStrExt as _;
    use std::os::unix::io::AsRawFd as _;
    let dir_fd = dir_handle.as_raw_fd();
    let c_temp = std::ffi::CString::new(temp_name).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "staged name contains NUL")
    })?;
    let c_final = std::ffi::CString::new(final_name.as_bytes()).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "final name contains NUL")
    })?;
    if overwrite {
        let rc = unsafe { libc::renameat(dir_fd, c_temp.as_ptr(), dir_fd, c_final.as_ptr()) };
        return if rc == 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error())
        };
    }
    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    match rename_upload_no_replace(dir_fd, &c_temp, &c_final) {
        Ok(()) => return Ok(()),
        // Older kernels or filesystems can lack the exclusive rename.
        Err(e)
            if matches!(
                e.raw_os_error(),
                Some(libc::ENOSYS | libc::EINVAL | libc::EOPNOTSUPP)
            ) => {}
        Err(e) => return Err(e),
    }
    // On filesystems without exclusive rename, linking is still atomic
    // and fails with EEXIST rather than overwriting a racing publisher.
    let rc = unsafe { libc::linkat(dir_fd, c_temp.as_ptr(), dir_fd, c_final.as_ptr(), 0) };
    if rc != 0 {
        let error = std::io::Error::last_os_error();
        return Err(match error.raw_os_error() {
            // Some filesystems report EPERM for a hard-link attempt even
            // when the caller owns the staged file.
            Some(libc::EPERM | libc::ENOSYS | libc::EOPNOTSUPP) => {
                std::io::Error::new(std::io::ErrorKind::Unsupported, error)
            }
            _ => error,
        });
    }
    unlink_staged_upload(dir_handle, &c_temp);
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn rename_upload_no_replace(
    fd: libc::c_int,
    from: &std::ffi::CStr,
    to: &std::ffi::CStr,
) -> std::io::Result<()> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    let rc = unsafe {
        libc::syscall(
            libc::SYS_renameat2,
            fd,
            from.as_ptr(),
            fd,
            to.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    #[cfg(target_vendor = "apple")]
    let rc = unsafe { libc::renameatx_np(fd, from.as_ptr(), fd, to.as_ptr(), libc::RENAME_EXCL) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

/// Publish by pathname off Unix. On Windows the caller holds the
/// directory names in place via the open handles.
#[cfg(not(unix))]
fn publish_staged_upload_file(
    _dir_handle: &UploadsDirHandle,
    canonical_parent: &Path,
    temp_name: &str,
    final_name: &OsStr,
    overwrite: bool,
) -> std::io::Result<()> {
    if std::fs::canonicalize(canonical_parent).ok().as_deref() != Some(canonical_parent) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "upload directory changed before staging",
        ));
    }
    let from = canonical_parent.join(temp_name);
    let to = canonical_parent.join(final_name);
    if overwrite {
        std::fs::rename(&from, &to)
    } else {
        publish_without_replace(&from, &to)
    }
}

#[cfg(windows)]
fn publish_without_replace(from: &Path, to: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt as _;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        #[link_name = "MoveFileExW"]
        fn move_file_ex_w(from: *const u16, to: *const u16, flags: u32) -> i32;
    }
    let from: Vec<u16> = from.as_os_str().encode_wide().chain([0]).collect();
    let to: Vec<u16> = to.as_os_str().encode_wide().chain([0]).collect();
    // Same-directory move, without MOVEFILE_REPLACE_EXISTING or a copy fallback.
    if unsafe { move_file_ex_w(from.as_ptr(), to.as_ptr(), 0) } != 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(any(unix, windows)))]
fn publish_without_replace(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::hard_link(from, to)?;
    if let Err(e) = std::fs::remove_file(from) {
        eprintln!("could not remove published upload staging file: {e}");
    }
    Ok(())
}

/// Stage and publish within the directory that was actually opened.
fn pinned_atomic_write(
    root: &Path,
    target: &Path,
    bytes: &[u8],
    overwrite: bool,
    create_parents: bool,
) -> ApiResult<()> {
    pinned_atomic_write_inner(root, target, bytes, overwrite, create_parents, || {}, || {})
}

fn pinned_atomic_write_inner(
    root: &Path,
    target: &Path,
    bytes: &[u8],
    overwrite: bool,
    create_parents: bool,
    before_publish: impl FnOnce(),
    after_publish: impl FnOnce(),
) -> ApiResult<()> {
    use std::io::Write as _;
    let Some(file_name) = target.file_name() else {
        return Err(bad("Path points to a directory"));
    };
    if file_name.as_encoded_bytes().contains(&0) {
        return Err(bad("Upload filename contains NUL"));
    }
    let Some(parent) = target.parent().filter(|parent| parent.starts_with(root)) else {
        return Err(forbidden("Upload target escapes profile root"));
    };
    let dir_handle =
        open_pinned_upload_parent(root, parent, create_parents.then_some(0o777), |_| {})?;
    if !pinned_parent_matches(&dir_handle, parent) {
        return Err(forbidden("Upload directory changed during upload"));
    }
    let mode = if create_parents {
        0o644
    } else {
        #[cfg(unix)]
        let mode = existing_upload_mode(&dir_handle, file_name)
            .map_err(|e| server_err(format!("Could not inspect write target: {e}")))?
            .unwrap_or(0o644);
        #[cfg(not(unix))]
        let mode = 0o644;
        mode
    };
    let mut staged: Option<(String, std::fs::File)> = None;
    for _attempt in 0..16 {
        let temp_name = format!(
            ".upload.tmp-{}-{}",
            std::process::id(),
            chat_upload_random_hex()
        );
        match create_staged_upload_file(&dir_handle, parent, &temp_name, mode) {
            Ok(file) => {
                staged = Some((temp_name, file));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(server_err(format!("Could not stage file: {e}"))),
        }
    }
    let Some((temp_name, mut file)) = staged else {
        return Err(server_err("Could not stage file: name collision"));
    };
    let write_result = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    if let Err(e) = write_result {
        remove_staged_upload_file(&dir_handle, parent, &temp_name);
        return Err(server_err(format!("Could not stage file: {e}")));
    }
    before_publish();
    if !pinned_parent_matches(&dir_handle, parent) {
        remove_staged_upload_file(&dir_handle, parent, &temp_name);
        return Err(forbidden("Upload directory changed during upload"));
    }
    let publish_result =
        publish_staged_upload_file(&dir_handle, parent, &temp_name, file_name, overwrite);
    if let Err(e) = publish_result {
        remove_staged_upload_file(&dir_handle, parent, &temp_name);
        if !overwrite {
            match e.kind() {
                std::io::ErrorKind::AlreadyExists => {
                    return Err(err(StatusCode::CONFLICT, "File already exists"));
                }
                std::io::ErrorKind::Unsupported => {
                    return Err(err(
                        StatusCode::NOT_IMPLEMENTED,
                        "This filesystem does not support publishing without overwrite",
                    ));
                }
                _ => {}
            }
        }
        return Err(server_err(format!("Could not publish uploaded file: {e}")));
    }
    after_publish();
    if !pinned_parent_matches(&dir_handle, parent) || !staged_upload_path_confined(parent, target) {
        // Publication already committed in the pinned directory. Unlinking
        // now could destroy the replacement or another writer's newer file.
        return Err(forbidden("Upload directory changed during upload"));
    }
    Ok(())
}

#[cfg(unix)]
// st_mode is u32 on Linux and u16 on macOS, so the widening
// cast in the body is load-bearing there and identity here.
#[allow(clippy::unnecessary_cast)]
fn existing_upload_mode(dir: &UploadsDirHandle, name: &OsStr) -> std::io::Result<Option<u32>> {
    use std::os::unix::ffi::OsStrExt as _;
    use std::os::unix::io::AsRawFd as _;
    let name = std::ffi::CString::new(name.as_bytes())?;
    let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
    if unsafe {
        libc::fstatat(
            dir.as_raw_fd(),
            name.as_ptr(),
            stat.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    } == 0
    {
        let stat = unsafe { stat.assume_init() };
        if (stat.st_mode & libc::S_IFMT) != libc::S_IFREG {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "write target is no longer a regular file",
            ));
        }
        return Ok(Some((stat.st_mode as u32) & 0o777));
    }
    let e = std::io::Error::last_os_error();
    if e.kind() == std::io::ErrorKind::NotFound {
        Ok(None)
    } else {
        Err(e)
    }
}

pub async fn chat_file_upload(
    State(state): State<DashboardState>,
    uri: Uri,
    mut multipart: Multipart,
) -> Response {
    use std::io::Write as _;
    let params = query_map(&uri);
    let profile = query_profile(&params);
    let named = profile
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "default" && *s != "current")
        .map(ToOwned::to_owned);
    let home = match profile_home(&state, profile.as_deref()) {
        Ok(home) => home,
        Err(e) => return e,
    };
    if named.is_some() && !home.is_dir() {
        return not_found("Profile home is unavailable");
    }
    // Keep staging at a fixed path the Files page cannot populate or rename.
    // Open it without following symlinks, including aliases within the profile,
    // so pruning cannot reach legacy uploads or user-managed directories.
    let canonical_home = match canonical_root(&state, profile.as_deref()) {
        Ok(h) => h,
        Err(e) => return e,
    };
    let uploads = canonical_home.join(CHAT_UPLOAD_DIR);
    let uploads_handle =
        match open_pinned_upload_parent(&canonical_home, &uploads, Some(0o700), |_| {}) {
            Ok(handle) => handle,
            Err(e) => return e,
        };
    if !pinned_parent_matches(&uploads_handle, &uploads) {
        return forbidden("Upload directory changed during upload");
    }
    prune_stale_chat_uploads(&uploads_handle, &uploads);

    // Stream the single `file` field into a fresh staged file;
    // the byte cap aborts mid-stream and removes the partial.
    let mut total: u64 = 0;
    let mut target: Option<PathBuf> = None;
    let mut target_name: Option<String> = None;
    let mut handle: Option<std::fs::File> = None;
    loop {
        let field = match multipart.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => {
                drop(handle.take());
                if let Some(path) = target.take() {
                    cleanup_staged_upload(
                        &uploads_handle,
                        &uploads,
                        target_name.take().as_deref(),
                        &path,
                    );
                }
                return bad(format!("malformed multipart upload: {e}"));
            }
        };
        let field_name = field.name().unwrap_or("").to_owned();
        if field_name != "file" {
            let mut field = field;
            while let Ok(Some(_)) = field.chunk().await {}
            continue;
        }
        // Exactly one `file` part is accepted (M8): a second one
        // removes the already-staged first file (no orphan) and
        // refuses the whole upload.
        if target.is_some() {
            drop(handle.take());
            if let Some(path) = target.take() {
                cleanup_staged_upload(
                    &uploads_handle,
                    &uploads,
                    target_name.take().as_deref(),
                    &path,
                );
            }
            return bad("expected exactly one file");
        }
        let filename = field
            .file_name()
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| "attachment".to_owned());
        // Mint the staged name; retry on the (astronomical) clash.
        for _attempt in 0..16 {
            let candidate_name = ChatUploadName::generate(&filename);
            // Create relative to the pinned dir handle (openat on
            // Unix), never by pathname: a swapped staging directory
            // cannot redirect the staged file (G).
            match create_staged_upload_file(&uploads_handle, &uploads, &candidate_name, 0o600) {
                Ok(file) => {
                    target = Some(uploads.join(&candidate_name));
                    target_name = Some(candidate_name);
                    handle = Some(file);
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return server_err(format!("Could not stage file: {e}")),
            }
        }
        let Some(mut file) = handle.take() else {
            return server_err("Could not stage file: name collision");
        };
        let mut field = field;
        loop {
            match field.chunk().await {
                Ok(Some(chunk)) => {
                    if total + chunk.len() as u64 > CHAT_UPLOAD_MAX_BYTES {
                        drop(file);
                        if let Some(path) = target.take() {
                            cleanup_staged_upload(
                                &uploads_handle,
                                &uploads,
                                target_name.take().as_deref(),
                                &path,
                            );
                        }
                        return err(
                            StatusCode::PAYLOAD_TOO_LARGE,
                            "File is too large; cap is 16 MiB",
                        );
                    }
                    total += chunk.len() as u64;
                    if let Err(e) = file.write_all(&chunk) {
                        if let Some(path) = target.take() {
                            cleanup_staged_upload(
                                &uploads_handle,
                                &uploads,
                                target_name.take().as_deref(),
                                &path,
                            );
                        }
                        return server_err(format!("Could not stage file: {e}"));
                    }
                }
                Ok(None) => break,
                Err(e) => {
                    drop(file);
                    if let Some(path) = target.take() {
                        cleanup_staged_upload(
                            &uploads_handle,
                            &uploads,
                            target_name.take().as_deref(),
                            &path,
                        );
                    }
                    return bad(format!("malformed multipart upload: {e}"));
                }
            }
        }
        handle = Some(file);
    }
    let (Some(path), Some(mut file)) = (target, handle) else {
        return bad("missing file");
    };
    if let Err(e) = file.flush().and_then(|()| file.sync_all()) {
        cleanup_staged_upload(&uploads_handle, &uploads, target_name.as_deref(), &path);
        return server_err(format!("Could not stage file: {e}"));
    }
    // Report the staged file's actual size from the open handle
    // (fstat) only (M8/G), never a pathname stat after drop: a
    // swapped path cannot inflate or redirect the reported size.
    let size = match file.metadata() {
        Ok(metadata) => metadata.len(),
        Err(e) => {
            cleanup_staged_upload(&uploads_handle, &uploads, target_name.as_deref(), &path);
            return server_err(format!("Could not stage file: {e}"));
        }
    };
    drop(file);
    if named.is_some() && !home.is_dir() {
        cleanup_staged_upload(&uploads_handle, &uploads, target_name.as_deref(), &path);
        return not_found("Profile was deleted during upload");
    }
    // Final pathname verification (G): the create was pinned to
    // the dir handle, but the reported path is only honest while
    // the canonical uploads pathname still resolves to that dir.
    if !pinned_parent_matches(&uploads_handle, &uploads)
        || !staged_upload_path_confined(&uploads, &path)
    {
        cleanup_staged_upload(&uploads_handle, &uploads, target_name.as_deref(), &path);
        return forbidden("Upload directory changed during upload");
    }
    Json(json!({ "ok": true, "path": path.display().to_string(), "size": size })).into_response()
}

/// `POST /api/files/mkdir` — JSON `{path}`.
pub async fn create_directory(
    State(state): State<DashboardState>,
    uri: Uri,
    Json(body): Json<Value>,
) -> Response {
    let params = query_map(&uri);
    let Some(raw_path) = body.get("path").and_then(Value::as_str) else {
        return bad("missing path");
    };
    let profile = body
        .get("profile")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .or_else(|| query_profile(&params));
    let root = match canonical_root(&state, profile.as_deref()) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let target = match resolve_under(&root, Some(raw_path), ManagedAccess::WriteAllowMissing) {
        Ok(t) => t,
        Err(e) => return e,
    };
    if target.exists() && !target.is_dir() {
        return err(StatusCode::CONFLICT, "A file already exists at that path");
    }
    if let Err(e) = std::fs::create_dir_all(&target) {
        return server_err(format!("Could not create directory: {e}"));
    }
    write_result(&root, &target)
}

/// `DELETE /api/files` — JSON `{path, recursive}`.
pub async fn delete_file(State(state): State<DashboardState>, Json(body): Json<Value>) -> Response {
    let Some(raw_path) = body.get("path").and_then(Value::as_str) else {
        return bad("missing path");
    };
    let recursive = body["recursive"].as_bool().unwrap_or(false);
    let profile = body
        .get("profile")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let root = match canonical_root(&state, profile.as_deref()) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let target = match resolve_under(&root, Some(raw_path), ManagedAccess::WriteExisting) {
        Ok(t) => t,
        Err(e) => return e,
    };
    if target == root {
        return bad("Cannot delete the managed files root");
    }
    if !target.exists() {
        return not_found("Path not found");
    }
    let result = if target.is_dir() {
        if recursive {
            std::fs::remove_dir_all(&target)
        } else {
            std::fs::remove_dir(&target)
        }
    } else {
        std::fs::remove_file(&target)
    };
    if let Err(e) = result {
        let status = if target.is_dir() && !recursive {
            StatusCode::CONFLICT
        } else {
            StatusCode::INTERNAL_SERVER_ERROR
        };
        return err(status, format!("Could not delete path: {e}"));
    }
    let mut obj = json!({ "ok": true, "path": target.display().to_string() });
    merge_managed_meta(&mut obj, &root);
    Json(obj).into_response()
}

// ---- /api/fs (workspace browser, confined to the profile home) ----------------

/// `GET /api/fs/list?path=&profile=` — Python `fs_list` local shape:
/// `{entries: [{name, path, isDirectory}]}`; directory-read failures
/// degrade to `{entries: [], error: <errno-ish code>}` with 200.
pub async fn fs_list(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let root = match canonical_root(&state, query_profile(&params).as_deref()) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let target = match resolve_under(
        &root,
        params.get("path").map(String::as_str),
        ManagedAccess::Read,
    ) {
        Ok(t) => t,
        Err(e) => {
            if e.status() == StatusCode::NOT_FOUND {
                return Json(json!({ "entries": [], "error": "ENOENT" })).into_response();
            }
            return e;
        }
    };
    if !target.is_dir() {
        return Json(json!({ "entries": [], "error": "ENOTDIR" })).into_response();
    }
    let read_dir = match std::fs::read_dir(&target) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            return Json(json!({ "entries": [], "error": "EACCES" })).into_response();
        }
        Err(_) => {
            return Json(json!({ "entries": [], "error": "read-error" })).into_response();
        }
    };
    let mut entries: Vec<Value> = Vec::new();
    for entry in read_dir.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if FS_READDIR_HIDDEN.contains(&name.as_str()) {
            continue;
        }
        let path = entry.path();
        if is_sensitive_path(&path) {
            continue;
        }
        // Symlink escapes are hidden, as in the managed listing.
        let resolved = match path.canonicalize() {
            Ok(p) if p.starts_with(&root) && !is_sensitive_path(&p) => p,
            Ok(_) => continue,
            Err(_) => path.clone(),
        };
        let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
        entries.push(json!({
            "name": name,
            "path": resolved.display().to_string(),
            "isDirectory": is_dir,
        }));
    }
    entries.sort_by(|a, b| {
        let a_dir = a["isDirectory"].as_bool().unwrap_or(false);
        let b_dir = b["isDirectory"].as_bool().unwrap_or(false);
        b_dir.cmp(&a_dir).then_with(|| {
            let an = a["name"].as_str().unwrap_or("").to_lowercase();
            let bn = b["name"].as_str().unwrap_or("").to_lowercase();
            an.cmp(&bn).then_with(|| {
                a["name"]
                    .as_str()
                    .unwrap_or("")
                    .cmp(b["name"].as_str().unwrap_or(""))
            })
        })
    });
    Json(json!({ "entries": entries })).into_response()
}

/// Read a bounded prefix (or whole file) of a regular file.
fn read_prefix(target: &Path, limit: usize) -> ApiResult<Vec<u8>> {
    let mut file =
        std::fs::File::open(target).map_err(|e| server_err(format!("Could not read file: {e}")))?;
    let mut buf = vec![0u8; limit];
    let mut filled = 0usize;
    while filled < limit {
        match file.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(server_err(format!("Could not read file: {e}"))),
        }
    }
    buf.truncate(filled);
    Ok(buf)
}

/// `GET /api/fs/read-text?path=&profile=` — Python `fs_read_text`.
pub async fn fs_read_text(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let (_root, target) = match resolve_readable_file(&state, &params) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let meta = match std::fs::metadata(&target) {
        Ok(m) => m,
        Err(_) => return not_found("File not found"),
    };
    if meta.is_dir() {
        return bad("Path points to a directory");
    }
    if meta.len() > FS_TEXT_SOURCE_MAX_BYTES {
        return err(StatusCode::PAYLOAD_TOO_LARGE, "File too large");
    }
    let data = match read_prefix(&target, FS_TEXT_PREVIEW_MAX_BYTES.min(meta.len() as usize)) {
        Ok(d) => d,
        Err(e) => return e,
    };
    Json(json!({
        "binary": looks_binary(&data[..data.len().min(4096)]),
        "byteSize": meta.len(),
        "language": preview_language_of(&target),
        "mimeType": mime_type_of(&target),
        "path": target.display().to_string(),
        "text": String::from_utf8_lossy(&data).into_owned(),
        "truncated": meta.len() as usize > FS_TEXT_PREVIEW_MAX_BYTES,
    }))
    .into_response()
}

/// `POST /api/fs/write-text?profile=` — JSON `{path, content}`.
/// Parent must already exist (Python parity); atomic replace.
pub async fn fs_write_text(
    State(state): State<DashboardState>,
    uri: Uri,
    Json(body): Json<Value>,
) -> Response {
    let params = query_map(&uri);
    let Some(raw_path) = body.get("path").and_then(Value::as_str) else {
        return bad("missing path");
    };
    let content = body.get("content").and_then(Value::as_str).unwrap_or("");
    let profile = body
        .get("profile")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .or_else(|| query_profile(&params));
    let root = match canonical_root(&state, profile.as_deref()) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let target = match resolve_under(&root, Some(raw_path), ManagedAccess::WriteAllowMissing) {
        Ok(t) => t,
        Err(e) => return e,
    };
    if content.len() > FS_TEXT_WRITE_MAX_BYTES {
        return err(StatusCode::PAYLOAD_TOO_LARGE, "Content too large");
    }
    if target.exists() && target.is_dir() {
        return bad("Path points to a directory");
    }
    let parent_ok = target.parent().is_some_and(|p| p.is_dir());
    if !parent_ok {
        return bad("Parent directory does not exist");
    }
    match pinned_atomic_write(&root, &target, content.as_bytes(), true, false) {
        Ok(()) => Json(json!({
            "ok": true,
            "path": target.display().to_string(),
            "byteSize": content.len(),
        }))
        .into_response(),
        Err(e) => e,
    }
}

/// `POST /api/fs/rename?profile=` — JSON `{path, name}` (in-place rename).
pub async fn fs_rename(
    State(state): State<DashboardState>,
    uri: Uri,
    Json(body): Json<Value>,
) -> Response {
    let params = query_map(&uri);
    let (Some(raw_path), Some(name)) = (
        body.get("path").and_then(Value::as_str),
        body.get("name").and_then(Value::as_str),
    ) else {
        return bad("missing path or name");
    };
    if name.is_empty() || name == "." || name == ".." || name.contains('/') || name.contains('\\') {
        return bad("Invalid name");
    }
    let profile = body
        .get("profile")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .or_else(|| query_profile(&params));
    let root = match canonical_root(&state, profile.as_deref()) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let target = match resolve_under(&root, Some(raw_path), ManagedAccess::WriteExisting) {
        Ok(t) => t,
        Err(e) => return e,
    };
    if target == root {
        return bad("Cannot rename the managed files root");
    }
    let parent = target.parent().expect("file inside root has a parent");
    let dest = parent.join(name);
    if let Err(e) = refuse_sensitive_write(&root, &dest) {
        return e;
    }
    if dest.exists() {
        return err(StatusCode::CONFLICT, "Destination already exists");
    }
    match std::fs::rename(&target, &dest) {
        Ok(()) => Json(json!({ "ok": true, "path": dest.display().to_string() })).into_response(),
        Err(e) => server_err(format!("Could not rename path: {e}")),
    }
}

// ---- fs stat / data-url / download / git-root / default-cwd -------------------

/// Opaque change stamp (FNV-1a mix over path/dev-ish identity + size +
/// mtime). Python uses a truncated SHA-256; the stamp is only an
/// ETag-style validator the client echoes back, so the digest choice
/// is internal to this server.
fn stamp_of(target: &Path, meta: &std::fs::Metadata) -> String {
    let (secs, nanos) = match meta.modified() {
        Ok(t) => match t.duration_since(UNIX_EPOCH) {
            Ok(d) => (d.as_secs(), d.subsec_nanos()),
            Err(e) => (0, e.duration().subsec_nanos()),
        },
        Err(_) => (0, 0),
    };
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for b in bytes {
            hash ^= u64::from(*b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    mix(target.to_string_lossy().as_bytes());
    mix(&meta.len().to_le_bytes());
    mix(&secs.to_le_bytes());
    mix(&nanos.to_le_bytes());
    format!(
        "{hash:016x}{:016x}",
        hash ^ (meta.len().wrapping_mul(0x9e37_79b9_7f4a_7c15))
    )
}

/// `GET /api/fs/read-data-url?path=&profile=` — Python `fs_read_data_url`
/// (16 MiB cap, ETag + If-None-Match 304 support).
pub async fn fs_read_data_url(
    State(state): State<DashboardState>,
    headers: HeaderMap,
    uri: Uri,
) -> Response {
    let params = query_map(&uri);
    let (_root, target) = match resolve_readable_file(&state, &params) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let meta = match std::fs::metadata(&target) {
        Ok(m) => m,
        Err(_) => return not_found("File not found"),
    };
    if meta.is_dir() {
        return bad("Path points to a directory");
    }
    if meta.len() > FS_DATA_URL_MAX_BYTES {
        return err(StatusCode::PAYLOAD_TOO_LARGE, "File too large");
    }
    let stamp = stamp_of(&target, &meta);
    let etag = format!("\"{stamp}\"");
    let if_none_match = headers
        .get(header::IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let validators: Vec<&str> = if_none_match
        .split(',')
        .map(|t| t.trim().trim_start_matches("W/"))
        .collect();
    let mut resp_headers = HeaderMap::new();
    resp_headers.insert(
        header::CACHE_CONTROL,
        header::HeaderValue::from_static("private, no-cache"),
    );
    if let Ok(value) = etag.parse() {
        resp_headers.insert(header::ETAG, value);
    }
    if validators.contains(&etag.as_str()) || validators.contains(&"*") {
        let mut resp = Response::new(Body::empty());
        *resp.status_mut() = StatusCode::NOT_MODIFIED;
        resp.headers_mut().extend(resp_headers);
        return resp;
    }
    let bytes = match read_regular_file(&target, FS_DATA_URL_MAX_BYTES) {
        Ok(b) => b,
        Err(e) => return e,
    };
    let mut resp = Json(json!({
        "dataUrl": format!("data:{};base64,{}", mime_type_of(&target), BASE64.encode(&bytes)),
    }))
    .into_response();
    resp.headers_mut().extend(resp_headers);
    resp
}

/// `GET /api/fs/stat?path=&profile=` — Python `fs_stat`.
pub async fn fs_stat(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let (_root, target) = match resolve_readable_file(&state, &params) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let meta = match std::fs::metadata(&target) {
        Ok(m) => m,
        Err(_) => return not_found("File not found"),
    };
    if meta.is_dir() {
        return bad("Path points to a directory");
    }
    let (mtime_s, _iso) = mtime_parts(&meta);
    let mut resp = Json(json!({
        "mtimeMs": mtime_s * 1000.0,
        "path": target.display().to_string(),
        "size": meta.len(),
        "stamp": stamp_of(&target, &meta),
    }))
    .into_response();
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        header::HeaderValue::from_static("no-store"),
    );
    resp
}

/// `GET|HEAD /api/fs/download?path=&profile=` — attachment bytes.
pub async fn fs_download(State(state): State<DashboardState>, uri: Uri) -> Response {
    download_file(State(state), uri).await
}

/// Walk up from `start` (file → parent dir) for a `.git` entry, stopping
/// at (and including) the confined root. Python walks to the filesystem
/// root; confinement stops at the profile home. The kanban board
/// list passes a filesystem root to probe a board's default workdir.
pub(crate) fn find_git_root(start: &Path, root: &Path) -> Option<PathBuf> {
    let mut dir = if start.is_dir() {
        start.to_path_buf()
    } else {
        start
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| root.to_path_buf())
    };
    loop {
        if dir.join(".git").exists() {
            return Some(dir);
        }
        if dir == *root {
            return None;
        }
        match dir.parent() {
            Some(parent) if parent.starts_with(root) || parent == root => {
                dir = parent.to_path_buf()
            }
            _ => return None,
        }
    }
}

/// `GET /api/fs/git-root?path=&profile=` — Python `fs_git_root`.
pub async fn fs_git_root(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let root = match canonical_root(&state, query_profile(&params).as_deref()) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let target = match resolve_under(
        &root,
        params.get("path").map(String::as_str),
        ManagedAccess::Read,
    ) {
        Ok(t) => t,
        Err(e) => return e,
    };
    let found = find_git_root(&target, &root);
    Json(json!({
        "root": found.map(|p| p.display().to_string()),
    }))
    .into_response()
}

/// `GET /api/fs/default-cwd?profile=` — Python `fs_default_cwd`, confined:
/// the profile home plus its current git branch ("" when not a repo or
/// git is unavailable).
pub async fn fs_default_cwd(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let root = match canonical_root(&state, query_profile(&params).as_deref()) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let branch = if find_git_root(&root, &root).is_some() {
        match git_run(&root, &root, &["branch", "--show-current"]) {
            Ok(out) if out.code == 0 => out.stdout.trim().to_owned(),
            _ => String::new(),
        }
    } else {
        String::new()
    };
    Json(json!({ "cwd": root.display().to_string(), "branch": branch })).into_response()
}

// ---- /api/logs -----------------------------------------------------------------

/// Python `LOG_FILES` (hermes_cli/logs.py): route name → filename.
const LOG_FILES: &[(&str, &str)] = &[
    ("agent", "agent.log"),
    ("errors", "errors.log"),
    ("gateway", "gateway.log"),
    ("gui", "gui.log"),
    ("desktop", "desktop.log"),
    ("update", "update.log"),
    ("handoff", "desktop-update-handoff.log"),
    ("mcp", "mcp-stderr.log"),
];

/// Python `COMPONENT_PREFIXES` (hermes_logging.py), minus the canonical
/// logger-name remapping Python applies before prefix matching.
const COMPONENT_PREFIXES: &[(&str, &[&str])] = &[
    (
        "gateway",
        &[
            "gateway",
            "hermes_plugins",
            "plugins.platforms",
            "agent.memory_caller_scope",
        ],
    ),
    (
        "agent",
        &["agent", "run_agent", "model_tools", "batch_runner"],
    ),
    (
        "tools",
        &[
            "tools",
            "browser",
            "speech",
            "utils.url_safety",
            "approval",
            "bots",
            "terminal_backends",
        ],
    ),
    ("cli", &["hermes_cli", "cli"]),
    ("cron", &["cron"]),
    (
        "gui",
        &[
            "hermes_cli.web_server",
            "hermes_cli.pty_bridge",
            "hermes_cli.desktop",
            "tui_gateway",
            "uvicorn",
        ],
    ),
];

const LEVEL_ORDER: &[(&str, u8)] = &[
    ("DEBUG", 0),
    ("INFO", 1),
    ("WARNING", 2),
    ("ERROR", 3),
    ("CRITICAL", 4),
];

fn level_rank(level: &str) -> Option<u8> {
    LEVEL_ORDER
        .iter()
        .find(|(n, _)| *n == level)
        .map(|(_, r)| *r)
}

/// Extract ` DEBUG|INFO|... ` level token from a log line (Python `_LEVEL_RE`).
fn extract_level(line: &str) -> Option<&'static str> {
    for (name, _) in LEVEL_ORDER {
        let needle = format!(" {name} ");
        if line.contains(&needle) {
            return Some(match *name {
                "DEBUG" => "DEBUG",
                "INFO" => "INFO",
                "WARNING" => "WARNING",
                "ERROR" => "ERROR",
                _ => "CRITICAL",
            });
        }
    }
    // Level at end-of-prefix positions like "INFO gateway.run:" is covered
    // above; also accept a trailing " LEVEL\n" shape.
    None
}

/// Whether the line carries a `YYYY-MM-DD[ T]HH:MM:SS` stamp (Python `_TS_RE`
/// anchored anywhere; we scan for the digit pattern).
fn has_timestamp(line: &str) -> bool {
    let bytes = line.as_bytes();
    let digit = |i: usize| bytes.get(i).is_some_and(u8::is_ascii_digit);
    (0..bytes.len().saturating_sub(18)).any(|i| {
        digit(i)
            && digit(i + 1)
            && digit(i + 2)
            && digit(i + 3)
            && bytes.get(i + 4) == Some(&b'-')
            && digit(i + 5)
            && digit(i + 6)
            && bytes.get(i + 7) == Some(&b'-')
            && digit(i + 8)
            && digit(i + 9)
            && matches!(bytes.get(i + 10), Some(b' ') | Some(b'T'))
            && digit(i + 11)
            && digit(i + 12)
            && bytes.get(i + 13) == Some(&b':')
            && digit(i + 14)
            && digit(i + 15)
            && bytes.get(i + 16) == Some(&b':')
            && digit(i + 17)
            && digit(i + 18)
    })
}

/// Logger name after the level (and optional `[session]` tag), up to `:`
/// (Python `_LOGGER_NAME_RE`), without canonical remapping.
fn extract_logger_name(line: &str) -> Option<String> {
    for (level, _) in LEVEL_ORDER {
        let needle = format!(" {level} ");
        if let Some(pos) = line.find(&needle) {
            let mut rest = &line[pos + needle.len()..];
            if let Some(close) = rest.strip_prefix('[').and_then(|r| r.find(']')) {
                rest = rest[close + 2..].trim_start();
            }
            let name = rest.split(':').next().unwrap_or("").trim();
            if !name.is_empty() && !name.contains(' ') {
                return Some(name.to_owned());
            }
            return None;
        }
    }
    None
}

fn line_matches(line: &str, min_level: Option<&str>, component_prefixes: Option<&[&str]>) -> bool {
    if let Some(min) = min_level
        && let Some(level) = extract_level(line)
        && level_rank(level).unwrap_or(0) < level_rank(min).unwrap_or(0)
    {
        return false;
    }
    if let Some(prefixes) = component_prefixes {
        let Some(name) = extract_logger_name(line) else {
            return false;
        };
        if !prefixes.iter().any(|p| name.starts_with(p)) {
            return false;
        }
    }
    true
}

/// Read the last `n` lines of a log file. Files over 8 MiB are read from
/// a bounded tail window; lines keep Python's shape (trailing newline
/// retained where the file had one).
fn read_last_n_lines(path: &Path, n: usize) -> Vec<String> {
    if n == 0 {
        return Vec::new();
    }
    let Ok(mut file) = std::fs::File::open(path) else {
        return Vec::new();
    };
    let Ok(meta) = file.metadata() else {
        return Vec::new();
    };
    let size = meta.len();
    const TAIL_WINDOW: u64 = 8 * 1024 * 1024;
    let start = size.saturating_sub(TAIL_WINDOW);
    if start > 0 {
        use std::io::{Read as _, Seek, SeekFrom};
        if file.seek(SeekFrom::Start(start)).is_err() {
            return Vec::new();
        }
        let mut buf = Vec::new();
        if file.read_to_end(&mut buf).is_err() {
            return Vec::new();
        }
        let text = String::from_utf8_lossy(&buf).into_owned();
        let mut lines: Vec<String> = text.lines().map(|l| format!("{l}\n")).collect();
        // The first line in the window is partial; drop it unless the
        // window began exactly at a line boundary (rare; dropping one
        // partial line matches Python's join behavior closely enough).
        if !lines.is_empty() {
            lines.remove(0);
        }
        if lines.len() > n {
            lines.split_off(lines.len() - n)
        } else {
            lines
        }
    } else {
        let mut text = String::new();
        if file.read_to_string(&mut text).is_err() {
            // Lossy fallback for non-UTF-8 bytes.
            let mut buf = Vec::new();
            if file.seek(std::io::SeekFrom::Start(0)).is_ok() {
                let _ = file.read_to_end(&mut buf);
            }
            text = String::from_utf8_lossy(&buf).into_owned();
        }
        let mut lines: Vec<String> = Vec::new();
        let mut rest = text.as_str();
        while let Some(idx) = rest.find('\n') {
            lines.push(rest[..=idx].to_owned());
            rest = &rest[idx + 1..];
        }
        if !rest.is_empty() {
            lines.push(rest.to_owned());
        }
        if lines.len() > n {
            lines.split_off(lines.len() - n)
        } else {
            lines
        }
    }
}

/// `GET /api/logs?file=&lines=&level=&component=&search=&profile=` —
/// Python `get_logs` in status.py: `{file, lines}` over the profile's
/// own `logs/<mapped>.log`, capped at 500 returned lines.
pub async fn get_logs(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let file = params
        .get("file")
        .cloned()
        .unwrap_or_else(|| "agent".to_owned());
    let Some((_, filename)) = LOG_FILES.iter().find(|(name, _)| *name == file) else {
        return bad(format!("Unknown log file: {file}"));
    };
    let lines_wanted: i64 = params
        .get("lines")
        .and_then(|v| v.parse().ok())
        .unwrap_or(100);
    let keep = lines_wanted.clamp(0, 500) as usize;
    let level_param = params.get("level").cloned();
    let min_level: Option<String> = level_param
        .filter(|l| !l.trim().is_empty() && l.trim().to_uppercase() != "ALL")
        .map(|l| l.trim().to_uppercase());
    if let Some(level) = &min_level
        && level_rank(level).is_none()
    {
        return bad(format!("Unknown level: {level}"));
    }
    let component_param = params.get("component").cloned();
    let mut component_prefixes: Option<Vec<&'static str>> = None;
    if let Some(component) = component_param
        .as_deref()
        .filter(|c| !c.is_empty() && c.to_lowercase() != "all")
    {
        match COMPONENT_PREFIXES
            .iter()
            .find(|(n, _)| *n == component.to_lowercase())
        {
            Some((_, prefixes)) => component_prefixes = Some(prefixes.to_vec()),
            None => {
                let available: Vec<&str> = COMPONENT_PREFIXES.iter().map(|(n, _)| *n).collect();
                return bad(format!(
                    "Unknown component: {component}. Available: {}",
                    available.join(", ")
                ));
            }
        }
    }
    let search = params.get("search").cloned().filter(|s| !s.is_empty());
    let home = match profile_home(&state, query_profile(&params).as_deref()) {
        Ok(h) => h,
        Err(e) => return e,
    };
    let log_path = home.join("logs").join(filename);
    if !log_path.exists() {
        return Json(json!({ "file": file, "lines": [] })).into_response();
    }
    let has_filters = min_level.is_some() || component_prefixes.is_some() || search.is_some();
    let read_n = if search.is_some() { 2000usize } else { keep };
    let raw = if has_filters {
        read_last_n_lines(&log_path, read_n.max(keep * 20).max(2000))
    } else {
        read_last_n_lines(&log_path, keep)
    };
    let prefixes_ref: Option<&[&str]> = component_prefixes.as_deref();
    let mut filtered: Vec<String> = Vec::new();
    let mut carry: Option<bool> = None;
    for line in &raw {
        let verdict = if has_timestamp(line) {
            let v = line_matches(line, min_level.as_deref(), prefixes_ref);
            carry = Some(v);
            v
        } else if let Some(c) = carry {
            c
        } else {
            // Before the first stamp: a level filter marks the record
            // timed (Python `_LineFilter`); unstamped lines then drop
            // out unless they match on their own terms.
            min_level.is_none() && line_matches(line, min_level.as_deref(), prefixes_ref)
        };
        if verdict {
            filtered.push(line.clone());
        }
    }
    let result: Vec<String> = if let Some(needle) = &search {
        let needle = needle.to_lowercase();
        let mut hits: Vec<String> = filtered
            .into_iter()
            .filter(|l| l.to_lowercase().contains(&needle))
            .collect();
        if hits.len() > keep {
            hits = hits.split_off(hits.len() - keep);
        }
        hits
    } else if filtered.len() > keep {
        filtered.split_off(filtered.len() - keep)
    } else {
        filtered
    };
    Json(json!({ "file": file, "lines": result })).into_response()
}

// ---- /api/git -------------------------------------------------------------------

struct GitOut {
    code: i32,
    stdout: String,
    stderr: String,
}

/// Confined git working directory paired with the profile root bounding
/// repository discovery via `GIT_CEILING_DIRECTORIES`.
struct GitCwd {
    root: PathBuf,
    cwd: PathBuf,
}

/// Bound git/gh upward repository discovery so `<root>/.git` remains
/// discoverable while `<root>/..` is never entered.
fn apply_git_ceiling(cmd: &mut Command, root: &Path) {
    match root.parent() {
        Some(parent) => {
            cmd.env("GIT_CEILING_DIRECTORIES", parent);
        }
        None => {
            cmd.env_remove("GIT_CEILING_DIRECTORIES");
        }
    }
}

/// Run `git -C <cwd> <args...>` with stdin nulled, prompts disabled,
/// `GIT_CEILING_DIRECTORIES` bounded to `root.parent()`, and a hard timeout
/// (killed on expiry). `Err` only when git cannot be spawned at all
/// (missing binary) — callers map that to a structured 503. Environment
/// `GIT_DIR`/`GIT_WORK_TREE`/`GIT_INDEX_FILE` are removed so a polluted
/// daemon environment cannot redirect the repo.
fn git_run(root: &Path, cwd: &Path, args: &[&str]) -> Result<GitOut, std::io::Error> {
    git_run_timeout(root, cwd, args, GIT_TIMEOUT_SECS)
}

fn git_run_timeout(
    root: &Path,
    cwd: &Path,
    args: &[&str],
    timeout_secs: u64,
) -> Result<GitOut, std::io::Error> {
    git_run_capped(root, cwd, args, &[], timeout_secs, None).map(|run| run.out)
}

/// A finished [`git_run_capped`].
struct CappedGit {
    out: GitOut,
    /// Git had more output than the cap allowed; it was not waited for.
    truncated: bool,
    timed_out: bool,
}

/// [`git_run_timeout`] with additional environment variables `envs` and
/// at most `cap` bytes of output. Past the cap the pipe is closed, which
/// ends git, so a huge output is neither stored nor waited for.
fn git_run_capped(
    root: &Path,
    cwd: &Path,
    args: &[&str],
    envs: &[(&str, &str)],
    timeout_secs: u64,
    cap: Option<usize>,
) -> Result<CappedGit, std::io::Error> {
    let mut cmd = Command::new("git");
    cmd.arg("-C")
        .arg(cwd)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("GIT_TERMINAL_PROMPT", "0")
        .envs(envs.iter().copied())
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE");
    apply_git_ceiling(&mut cmd, root);
    let mut child = cmd.spawn()?;
    let mut out_pipe = child.stdout.take();
    let mut err_pipe = child.stderr.take();
    let out_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(pipe) = out_pipe.as_mut() {
            // One byte past the cap tells a full output from a cut one.
            let limit = cap.map_or(u64::MAX, |cap| cap as u64 + 1);
            let _ = pipe.take(limit).read_to_end(&mut buf);
        }
        buf
    });
    let err_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(pipe) = err_pipe.as_mut() {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(timeout_secs);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => break None,
        }
    };
    let mut stdout = out_thread.join().unwrap_or_default();
    let stderr = err_thread.join().unwrap_or_default();
    let truncated = cap.is_some_and(|cap| stdout.len() > cap);
    if let Some(cap) = cap {
        stdout.truncate(cap);
    }
    let timed_out = status.is_none();
    let out = match status {
        Some(s) => GitOut {
            code: s.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&stdout).into_owned(),
            stderr: String::from_utf8_lossy(&stderr).into_owned(),
        },
        None => GitOut {
            code: -1,
            stdout: String::from_utf8_lossy(&stdout).into_owned(),
            stderr: format!(
                "{}\ngit timed out after {timeout_secs}s",
                String::from_utf8_lossy(&stderr)
            ),
        },
    };
    Ok(CappedGit {
        out,
        truncated,
        timed_out,
    })
}

fn git_unavailable() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json!({ "detail": "git is not available", "error": "git_unavailable" })),
    )
        .into_response()
}

/// Mutation failure mapping (Python `_git_op`): git's stderr as a 400.
fn git_failed(out: &GitOut) -> Response {
    let detail = out.stderr.trim();
    bad(if detail.is_empty() {
        "git operation failed"
    } else {
        detail
    })
}

fn git_out(gcwd: &GitCwd, args: &[&str]) -> Result<String, Response> {
    match git_run(&gcwd.root, &gcwd.cwd, args) {
        Ok(out) => Ok(if out.code == 0 {
            out.stdout
        } else {
            String::new()
        }),
        Err(_) => Err(git_unavailable()),
    }
}

fn git_line(gcwd: &GitCwd, args: &[&str]) -> Result<String, Response> {
    Ok(git_out(gcwd, args)?.trim().to_owned())
}

/// Resolve the `?path=` git cwd, confined to the profile home. Missing
/// or non-directory paths resolve to the home itself so read endpoints
/// degrade the Python way (empty/null) instead of erroring; escapes
/// are 403.
fn resolve_git_cwd(state: &DashboardState, params: &BTreeMap<String, String>) -> ApiResult<GitCwd> {
    let root = canonical_root(state, query_profile(params).as_deref())?;
    let cwd = match params.get("path").map(String::as_str) {
        None => root.clone(),
        Some(raw) => {
            let candidate = lexical_candidate(&root, Some(raw))?;
            match candidate.canonicalize() {
                Ok(p) if p.starts_with(&root) => p,
                Ok(_) => return Err(forbidden("Path outside managed files root")),
                Err(_) => root.clone(),
            }
        }
    };
    Ok(GitCwd { root, cwd })
}

fn ref_is_safe(reference: &str) -> bool {
    !reference.is_empty()
        && !reference.starts_with('-')
        && !reference
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
        && !reference.contains("..")
        && !reference.contains("//")
}

/// Porcelain-v2 `-z` walk (Python `_walk_entries`): yields
/// `(tag, xy, path)` records, skipping branch headers and consuming
/// rename/copy origin records.
fn walk_status_entries(raw: &str) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    let mut records = raw.split('\0');
    while let Some(rec) = records.next() {
        if rec.is_empty() {
            continue;
        }
        let tag = &rec[..1];
        match tag {
            "?" => out.push(("?".into(), "??".into(), rec[2..].to_owned())),
            "u" => {
                let xy = rec.split(' ').nth(1).unwrap_or("").to_owned();
                let path = rec.splitn(11, ' ').last().unwrap_or("").to_owned();
                out.push(("u".into(), xy, path));
            }
            "1" | "2" => {
                let xy = rec.split(' ').nth(1).unwrap_or("").to_owned();
                let path = if tag == "2" {
                    rec.splitn(10, ' ').last().unwrap_or("").to_owned()
                } else {
                    rec.splitn(9, ' ').last().unwrap_or("").to_owned()
                };
                if tag == "2" {
                    let _ = records.next();
                }
                out.push((tag.to_owned(), xy, path));
            }
            _ => {}
        }
    }
    out
}

fn entry_staged(tag: &str, xy: &str) -> bool {
    (tag == "1" || tag == "2") && !xy.starts_with('.') && !xy.starts_with('?')
}

fn classify_entry(tag: &str, xy: &str, path: &str) -> Value {
    let y = xy.chars().nth(1).unwrap_or('.');
    json!({
        "path": path,
        "staged": entry_staged(tag, xy),
        "unstaged": tag == "?" || ((tag == "1" || tag == "2") && y != '.' && y != '?'),
        "untracked": tag == "?",
        "conflicted": tag == "u",
    })
}

fn status_letter(tag: &str, xy: &str) -> String {
    if tag == "?" || tag == "u" {
        return tag.to_uppercase();
    }
    let x = xy.chars().next().unwrap_or('.');
    let y = xy.chars().nth(1).unwrap_or('.');
    let code = if x != '.' { x } else { y };
    (if code == '.' { 'M' } else { code })
        .to_uppercase()
        .to_string()
}

/// `git diff --numstat` → path → (added, removed); binary counts as 0.
fn numstat(gcwd: &GitCwd, args: &[&str]) -> BTreeMap<String, (i64, i64)> {
    let mut argv: Vec<&str> = vec!["diff", "--numstat"];
    argv.extend_from_slice(args);
    let mut counts = BTreeMap::new();
    if let Ok(text) = git_out(gcwd, &argv) {
        for line in text.lines() {
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() >= 3 {
                let added: i64 = if parts[0] == "-" {
                    0
                } else {
                    parts[0].parse().unwrap_or(0)
                };
                let removed: i64 = if parts[1] == "-" {
                    0
                } else {
                    parts[1].parse().unwrap_or(0)
                };
                let path = parts[2..].join("\t");
                let path = path.split(" => ").last().unwrap_or(&path).to_owned();
                counts.insert(path, (added, removed));
            }
        }
    }
    counts
}

fn untracked_insertions(cwd: &Path, rel: &str) -> i64 {
    let target = cwd.join(rel);
    let Ok(meta) = std::fs::metadata(&target) else {
        return 0;
    };
    if !meta.is_file() || meta.len() > 1024 * 1024 {
        return 0;
    }
    let Ok(data) = std::fs::read(&target) else {
        return 0;
    };
    if data.contains(&0) {
        return 0;
    }
    let lines = data.iter().filter(|b| **b == b'\n').count() as i64;
    if !data.is_empty() && !data.ends_with(b"\n") {
        lines + 1
    } else {
        lines
    }
}

fn origin_head_abbrev(gcwd: &GitCwd) -> String {
    git_line(gcwd, &["rev-parse", "--abbrev-ref", "origin/HEAD"]).unwrap_or_default()
}

fn ref_exists(gcwd: &GitCwd, reference: &str) -> bool {
    git_run(
        &gcwd.root,
        &gcwd.cwd,
        &["rev-parse", "--verify", "--quiet", reference],
    )
    .map(|o| o.code == 0)
    .unwrap_or(false)
}

fn default_branch_name(gcwd: &GitCwd) -> Option<String> {
    let head = origin_head_abbrev(gcwd);
    if !head.is_empty() && head != "origin/HEAD" {
        return Some(head.split('/').next_back().unwrap_or(&head).to_owned());
    }
    for reference in [
        "refs/heads/main",
        "refs/heads/master",
        "refs/remotes/origin/main",
        "refs/remotes/origin/master",
    ] {
        if ref_exists(gcwd, reference) {
            return Some(reference.rsplit('/').next().unwrap_or("").to_owned());
        }
    }
    None
}

/// `GET /api/git/status?path=&profile=` — Python `repo_status` shape,
/// JSON `null` off a repo, structured 503 when git is missing.
pub async fn git_status(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let gcwd = match resolve_git_cwd(&state, &params) {
        Ok(c) => c,
        Err(e) => return e,
    };
    if !gcwd.cwd.is_dir() {
        return Json(Value::Null).into_response();
    }
    let out = match git_run(
        &gcwd.root,
        &gcwd.cwd,
        &["status", "--porcelain=v2", "--branch", "-z"],
    ) {
        Ok(o) => o,
        Err(_) => return git_unavailable(),
    };
    if out.code != 0 {
        return Json(Value::Null).into_response();
    }
    let mut branch: Option<String> = None;
    let mut detached = false;
    let (mut ahead, mut behind) = (0i64, 0i64);
    for rec in out.stdout.split('\0') {
        if let Some(head) = rec.strip_prefix("# branch.head ") {
            detached = head == "(detached)";
            branch = if detached {
                None
            } else {
                Some(head.to_owned())
            };
        } else if let Some(ab) = rec.strip_prefix("# branch.ab ") {
            for tok in ab.split_whitespace() {
                if let Some(n) = tok.strip_prefix('+') {
                    ahead = n.parse().unwrap_or(0);
                } else if let Some(n) = tok.strip_prefix('-') {
                    behind = n.parse().unwrap_or(0);
                }
            }
        }
    }
    let entries = walk_status_entries(&out.stdout);
    let files: Vec<Value> = entries
        .iter()
        .map(|(tag, xy, path)| classify_entry(tag, xy, path))
        .collect();
    let counts = numstat(&gcwd, &["HEAD"]);
    // `git diff HEAD --numstat` on a repo with no commits errors out and
    // yields no counts; untracked insertions still fold in (Python parity).
    let mut added: i64 = counts.values().map(|(a, _)| *a).sum();
    let removed: i64 = counts.values().map(|(_, r)| *r).sum();
    for (tag, _, path) in entries.iter().take(500) {
        if tag == "?" {
            added += untracked_insertions(&gcwd.cwd, path);
        }
    }
    let count_flag = |key: &str| -> i64 {
        files
            .iter()
            .filter(|f| f[key].as_bool().unwrap_or(false))
            .count() as i64
    };
    Json(json!({
        "branch": branch,
        "defaultBranch": default_branch_name(&gcwd),
        "detached": detached,
        "ahead": ahead,
        "behind": behind,
        "staged": count_flag("staged"),
        "unstaged": count_flag("unstaged"),
        "untracked": count_flag("untracked"),
        "conflicted": count_flag("conflicted"),
        "changed": files.len(),
        "added": added,
        "removed": removed,
        "files": files.iter().take(200).cloned().collect::<Vec<_>>(),
    }))
    .into_response()
}

fn ref_names(gcwd: &GitCwd, patterns: &[&str]) -> Result<Vec<String>, Response> {
    let mut argv: Vec<&str> = vec![
        "for-each-ref",
        "--format=%(refname:short)",
        "--sort=-committerdate",
    ];
    argv.extend_from_slice(patterns);
    Ok(git_out(gcwd, &argv)?
        .split('\n')
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(ToOwned::to_owned)
        .collect())
}

fn worktree_list(gcwd: &GitCwd) -> Result<Vec<Value>, Response> {
    let text = git_out(gcwd, &["worktree", "list", "--porcelain"])?;
    let mut trees: Vec<Value> = Vec::new();
    for line in text.split('\n') {
        if let Some(path) = line.strip_prefix("worktree ") {
            trees.push(json!({
                "path": path.trim(),
                "branch": Value::Null,
                "isMain": trees.is_empty(),
                "detached": false,
                "locked": false,
            }));
        } else if !trees.is_empty() {
            let last = trees.last_mut().expect("non-empty checked");
            if let Some(branch) = line.strip_prefix("branch ") {
                last["branch"] = json!(branch.trim().trim_start_matches("refs/heads/"));
            } else if line == "detached" {
                last["detached"] = json!(true);
            } else if line.starts_with("locked") {
                last["locked"] = json!(true);
            }
        }
    }
    Ok(trees)
}

fn default_branch(gcwd: &GitCwd) -> String {
    let origin = git_line(
        gcwd,
        &[
            "symbolic-ref",
            "--quiet",
            "--short",
            "refs/remotes/origin/HEAD",
        ],
    )
    .unwrap_or_default();
    if !origin.is_empty() {
        return origin.strip_prefix("origin/").unwrap_or(&origin).to_owned();
    }
    let configured = git_line(gcwd, &["config", "--get", "init.defaultBranch"]).unwrap_or_default();
    if !configured.is_empty() {
        return configured;
    }
    for trunk in ["main", "master"] {
        if ref_exists(gcwd, &format!("refs/heads/{trunk}")) {
            return trunk.to_owned();
        }
    }
    String::new()
}

/// `GET /api/git/branches?path=&profile=` — Python `branch_list`.
pub async fn git_branches(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let gcwd = match resolve_git_cwd(&state, &params) {
        Ok(c) => c,
        Err(e) => return e,
    };
    if !gcwd.cwd.is_dir() {
        return Json(json!({ "branches": [] })).into_response();
    }
    let locals = match ref_names(&gcwd, &["refs/heads"]) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if locals.is_empty() {
        return Json(json!({ "branches": [] })).into_response();
    }
    let trees = match worktree_list(&gcwd) {
        Ok(t) => t,
        Err(e) => return e,
    };
    let mut path_by_branch: BTreeMap<String, Value> = BTreeMap::new();
    for tree in &trees {
        if let Some(branch) = tree["branch"].as_str() {
            path_by_branch.insert(branch.to_owned(), tree["path"].clone());
        }
    }
    let trunk = default_branch(&gcwd);
    let mut rows: Vec<Value> = locals
        .iter()
        .map(|name| {
            json!({
                "name": name,
                "checkedOut": path_by_branch.contains_key(name),
                "isDefault": !trunk.is_empty() && *name == trunk,
                "isRemote": false,
                "worktreePath": path_by_branch.get(name).cloned().unwrap_or(Value::Null),
            })
        })
        .collect();
    let remotes = match ref_names(&gcwd, &["refs/remotes"]) {
        Ok(v) => v,
        Err(e) => return e,
    };
    for name in remotes {
        if name.ends_with("/HEAD") {
            continue;
        }
        let tail = name.split('/').nth(1).unwrap_or(&name);
        if locals.iter().any(|l| l == tail) {
            continue;
        }
        rows.push(json!({
            "name": name,
            "checkedOut": false,
            "isDefault": false,
            "isRemote": true,
            "worktreePath": Value::Null,
        }));
    }
    Json(json!({ "branches": rows })).into_response()
}

/// `GET /api/git/base-branches?path=&profile=` — Python `base_branch_list`.
pub async fn git_base_branches(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let gcwd = match resolve_git_cwd(&state, &params) {
        Ok(c) => c,
        Err(e) => return e,
    };
    if !gcwd.cwd.is_dir() {
        return Json(json!({ "branches": [] })).into_response();
    }
    let names = match ref_names(&gcwd, &["refs/heads", "refs/remotes"]) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if names.is_empty() {
        return Json(json!({ "branches": [] })).into_response();
    }
    let origin = git_line(
        &gcwd,
        &[
            "symbolic-ref",
            "--quiet",
            "--short",
            "refs/remotes/origin/HEAD",
        ],
    )
    .unwrap_or_default();
    let default = if !origin.is_empty() {
        origin
    } else {
        default_branch(&gcwd)
    };
    let rows: Vec<Value> = names
        .iter()
        .map(|name| {
            json!({
                "name": name,
                "isRemote": name.starts_with("origin/"),
                "isDefault": !default.is_empty() && *name == default,
            })
        })
        .collect();
    Json(json!({ "branches": rows })).into_response()
}

/// `GET /api/git/worktrees?path=&profile=` — Python `worktree_list`.
pub async fn git_worktrees(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let gcwd = match resolve_git_cwd(&state, &params) {
        Ok(c) => c,
        Err(e) => return e,
    };
    if !gcwd.cwd.is_dir() {
        return Json(json!({ "worktrees": [] })).into_response();
    }
    match worktree_list(&gcwd) {
        Ok(trees) => Json(json!({ "worktrees": trees })).into_response(),
        Err(e) => e,
    }
}

/// `GET /api/git/log?path=&limit=&profile=` — recent commits. Python
/// exposes no git-log endpoint; this package adds one with fixed argv
/// (`git log -n <clamped> --pretty=format:...`), degrading to an empty
/// list off a repo and a structured 503 when git is missing.
pub async fn git_log(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let gcwd = match resolve_git_cwd(&state, &params) {
        Ok(c) => c,
        Err(e) => return e,
    };
    if !gcwd.cwd.is_dir() {
        return Json(json!({ "commits": [] })).into_response();
    }
    let limit: i64 = params
        .get("limit")
        .and_then(|v| v.parse().ok())
        .unwrap_or(20)
        .clamp(1, 100);
    let format = "--pretty=format:%H%x1f%s%x1f%an%x1f%aI";
    let out = match git_run(
        &gcwd.root,
        &gcwd.cwd,
        &["log", &format!("-n{limit}"), format],
    ) {
        Ok(o) => o,
        Err(_) => return git_unavailable(),
    };
    if out.code != 0 {
        return Json(json!({ "commits": [] })).into_response();
    }
    let commits: Vec<Value> = out
        .stdout
        .lines()
        .filter(|l| !l.is_empty())
        .map(|line| {
            let mut parts = line.split('\u{1f}');
            json!({
                "sha": parts.next().unwrap_or(""),
                "message": parts.next().unwrap_or(""),
                "author": parts.next().unwrap_or(""),
                "date": parts.next().unwrap_or(""),
            })
        })
        .collect();
    Json(json!({ "commits": commits })).into_response()
}

fn branch_base(gcwd: &GitCwd) -> Option<String> {
    let mut candidates: Vec<String> = Vec::new();
    let head = origin_head_abbrev(gcwd);
    if !head.is_empty() {
        candidates.push(head);
    }
    for c in ["origin/main", "origin/master", "main", "master"] {
        candidates.push(c.to_owned());
    }
    for candidate in candidates {
        let base = git_line(gcwd, &["merge-base", "HEAD", &candidate]).unwrap_or_default();
        if !base.is_empty() {
            return Some(base);
        }
    }
    None
}

fn review_result(cwd: &Path, mut files: Vec<Value>, base: Option<String>) -> Value {
    files.sort_by(|a, b| {
        a["path"]
            .as_str()
            .unwrap_or("")
            .cmp(b["path"].as_str().unwrap_or(""))
    });
    for file in &mut files {
        if file["status"] == "?"
            && file["added"].as_i64().unwrap_or(0) == 0
            && file["removed"].as_i64().unwrap_or(0) == 0
        {
            let path = file["path"].as_str().unwrap_or("").to_owned();
            file["added"] = json!(untracked_insertions(cwd, &path));
        }
    }
    json!({ "files": files, "base": base })
}

/// `GET /api/git/review/list?path=&scope=&base=&profile=` — Python
/// `review_list` (scopes: uncommitted default, branch, lastTurn).
pub async fn git_review_list(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let gcwd = match resolve_git_cwd(&state, &params) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let scope = params
        .get("scope")
        .cloned()
        .unwrap_or_else(|| "uncommitted".to_owned());
    let base_ref = params.get("base").cloned().filter(|b| !b.is_empty());
    if !gcwd.cwd.is_dir() {
        return Json(json!({ "files": [], "base": Value::Null })).into_response();
    }
    if scope == "branch" || scope == "lastTurn" {
        let (base, range) = if scope == "branch" {
            match branch_base(&gcwd) {
                Some(b) => {
                    let r = format!("{b}...HEAD");
                    (Some(b), r)
                }
                None => {
                    return Json(json!({ "files": [], "base": Value::Null })).into_response();
                }
            }
        } else {
            match base_ref {
                Some(b) if ref_is_safe(&b) => {
                    let r = b.clone();
                    (Some(b), r)
                }
                _ => {
                    return Json(json!({ "files": [], "base": Value::Null })).into_response();
                }
            }
        };
        let counts = numstat(&gcwd, &[&range]);
        let mut files: Vec<Value> = counts
            .iter()
            .map(|(path, (a, r))| {
                json!({ "path": path, "added": a, "removed": r, "status": "M", "staged": false })
            })
            .collect();
        if scope == "lastTurn" {
            let seen: std::collections::HashSet<String> = counts.keys().cloned().collect();
            if let Ok(out) = git_run(&gcwd.root, &gcwd.cwd, &["status", "--porcelain=v2", "-z"]) {
                for (tag, _, path) in walk_status_entries(&out.stdout) {
                    if tag == "?" && !seen.contains(&path) {
                        files.push(json!({
                            "path": path, "added": 0, "removed": 0,
                            "status": "?", "staged": false,
                        }));
                    }
                }
            }
        }
        return Json(review_result(&gcwd.cwd, files, base)).into_response();
    }
    let out = match git_run(&gcwd.root, &gcwd.cwd, &["status", "--porcelain=v2", "-z"]) {
        Ok(o) => o,
        Err(_) => return git_unavailable(),
    };
    if out.code != 0 {
        return Json(json!({ "files": [], "base": Value::Null })).into_response();
    }
    let staged_counts = numstat(&gcwd, &["--cached"]);
    let unstaged_counts = numstat(&gcwd, &[]);
    let files: Vec<Value> = walk_status_entries(&out.stdout)
        .iter()
        .map(|(tag, xy, path)| {
            let (sa, sr) = staged_counts.get(path).copied().unwrap_or((0, 0));
            let (ua, ur) = unstaged_counts.get(path).copied().unwrap_or((0, 0));
            json!({
                "path": path,
                "added": sa + ua,
                "removed": sr + ur,
                "status": status_letter(tag, xy),
                "staged": entry_staged(tag, xy),
            })
        })
        .collect();
    Json(review_result(&gcwd.cwd, files, None)).into_response()
}

/// Resolve a diff's `file=` param to a repo-relative literal pathspec.
/// Refuses sensitive names and anything landing outside the repo root
/// (Python `_diff_target`, confined). Returns (repo_root, relative).
fn diff_target(gcwd: &GitCwd, file: &str) -> ApiResult<(PathBuf, String)> {
    let root_text = git_line(gcwd, &["rev-parse", "--show-toplevel"]).unwrap_or_default();
    let repo_root = if root_text.is_empty() {
        gcwd.cwd.clone()
    } else {
        PathBuf::from(&root_text)
    };
    let repo_root = repo_root
        .canonicalize()
        .unwrap_or_else(|_| repo_root.clone());
    let rel = repo_relative(&repo_root, &gcwd.cwd, file)
        .map_err(|(status, detail)| err(status, detail))?;
    Ok((repo_root, rel))
}

/// `file`, as typed in `cwd`, relative to the canonical `repo_root`; or
/// the status and detail of its refusal ([`diff_target`]).
fn repo_relative(
    repo_root: &Path,
    cwd: &Path,
    file: &str,
) -> Result<String, (StatusCode, &'static str)> {
    const SENSITIVE: (StatusCode, &str) = (
        StatusCode::FORBIDDEN,
        "Access to sensitive files is not allowed",
    );
    const OUTSIDE: (StatusCode, &str) = (StatusCode::FORBIDDEN, "Path is outside the repository");
    if has_dotdot(file) {
        return Err((StatusCode::BAD_REQUEST, "Path cannot contain '..'"));
    }
    if is_sensitive_path(Path::new(file)) {
        return Err(SENSITIVE);
    }
    let raw = PathBuf::from(file);
    let candidate = if raw.is_absolute() {
        raw
    } else {
        cwd.join(raw)
    };
    // Existing paths canonicalize (symlink escapes refused); missing
    // paths (deletions) combine the canonical parent with the basename.
    let resolved = match candidate.canonicalize() {
        Ok(p) => p,
        Err(_) => match (candidate.parent(), candidate.file_name()) {
            (Some(parent), Some(name)) => match parent.canonicalize() {
                Ok(p) => p.join(name),
                Err(_) => candidate.clone(),
            },
            _ => candidate.clone(),
        },
    };
    if !resolved.starts_with(repo_root) {
        return Err(OUTSIDE);
    }
    if is_sensitive_path(&resolved) {
        return Err(SENSITIVE);
    }
    let rel = resolved.strip_prefix(repo_root).map_err(|_| OUTSIDE)?;
    Ok(rel.to_string_lossy().into_owned())
}

fn single_file_diff(gcwd: &GitCwd, range_args: &[&str], rel_path: &str) -> String {
    let literal = format!(":(literal){rel_path}");
    let mut argv: Vec<&str> = vec!["diff"];
    argv.extend_from_slice(range_args);
    argv.extend(["--no-renames", "--", &literal]);
    git_out(gcwd, &argv).unwrap_or_default()
}

fn all_add_diff(ceiling: &Path, root: &Path, rel_path: &str) -> String {
    if !root.join(rel_path).is_file() {
        return String::new();
    }
    git_run(
        ceiling,
        root,
        &["diff", "--no-index", "--", "/dev/null", rel_path],
    )
    .map(|o| o.stdout)
    .unwrap_or_default()
}

/// `GET /api/git/review/diff?path=&file=&scope=&base=&staged=` — Python
/// `review_diff`.
pub async fn git_review_diff(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let gcwd = match resolve_git_cwd(&state, &params) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let Some(file) = params.get("file").cloned() else {
        return bad("missing file");
    };
    let scope = params
        .get("scope")
        .cloned()
        .unwrap_or_else(|| "uncommitted".to_owned());
    let base_ref = params.get("base").cloned().filter(|b| !b.is_empty());
    let staged = params
        .get("staged")
        .map(|v| matches!(v.to_lowercase().as_str(), "true" | "1"))
        .unwrap_or(false);
    if !gcwd.cwd.is_dir() {
        return Json(json!({ "diff": "" })).into_response();
    }
    let (repo_root, rel) = match diff_target(&gcwd, &file) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let diff = if scope == "branch" {
        match branch_base(&gcwd) {
            Some(base) => {
                let range = format!("{base}...HEAD");
                single_file_diff(&gcwd, &[&range], &rel)
            }
            None => String::new(),
        }
    } else if scope == "lastTurn" {
        match base_ref.filter(|b| ref_is_safe(b)) {
            Some(base) => single_file_diff(&gcwd, &[&base], &rel),
            None => String::new(),
        }
    } else if staged {
        single_file_diff(&gcwd, &["--cached"], &rel)
    } else {
        let worktree = single_file_diff(&gcwd, &[], &rel);
        if worktree.trim().is_empty() {
            all_add_diff(&gcwd.root, &repo_root, &rel)
        } else {
            worktree
        }
    };
    Json(json!({ "diff": diff })).into_response()
}

/// `GET /api/git/file-diff?path=&file=` — Python `file_diff_vs_head`.
pub async fn git_file_diff(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let gcwd = match resolve_git_cwd(&state, &params) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let Some(file) = params.get("file").cloned() else {
        return bad("missing file");
    };
    if !gcwd.cwd.is_dir() {
        return Json(json!({ "diff": "" })).into_response();
    }
    let (repo_root, rel) = match diff_target(&gcwd, &file) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let head = single_file_diff(&gcwd, &["HEAD"], &rel);
    if !head.trim().is_empty() {
        return Json(json!({ "diff": head })).into_response();
    }
    let literal = format!(":(literal){rel}");
    let status = git_out(&gcwd, &["status", "--porcelain", "--", &literal]).unwrap_or_default();
    let diff = if status.trim().starts_with("??") {
        all_add_diff(&gcwd.root, &repo_root, &rel)
    } else {
        String::new()
    };
    Json(json!({ "diff": diff })).into_response()
}

// ---- bounded workspace diff (the chat's `/diff`) --------------------------------

/// Most bytes of a workspace diff, all its parts together.
pub(crate) const WORKSPACE_DIFF_MAX_BYTES: usize = 16 * 1024;
/// Most of them the summary may take.
const WORKSPACE_DIFF_STAT_BYTES: usize = 4 * 1024;
/// Most bytes of a list of file names that are read. No part of a reply.
const WORKSPACE_DIFF_LIST_BYTES: usize = 1024 * 1024;
/// Most changed files one diff covers.
const WORKSPACE_DIFF_MAX_FILES: usize = 200;
/// Most new files whose content is shown (Python `_MAX_UNTRACKED_FILES`).
const WORKSPACE_DIFF_MAX_UNTRACKED: usize = 50;
/// Most filter settings a repository may have (Python `_MAX_FILTER_KEYS`).
const WORKSPACE_DIFF_MAX_FILTERS: usize = 256;
/// Options of every diff: no program of the repository renders it, no
/// submodule is entered, and a rename does not name its other side.
const WORKSPACE_DIFF_OPTIONS: [&str; 6] = [
    "diff",
    "--no-ext-diff",
    "--no-textconv",
    "--no-color",
    "--no-renames",
    "--ignore-submodules=dirty",
];

/// Which changes a workspace diff shows (Python `_MODE_ARGS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DiffScope {
    /// Not staged, and new files.
    Working,
    /// Staged.
    Staged,
    /// Everything since the last commit, and new files.
    All,
}

/// The changes of a project, at most [`WORKSPACE_DIFF_MAX_BYTES`] of
/// `stat` and `patch`. No path in it is absolute.
#[derive(Debug, Default, Clone)]
pub(crate) struct WorkspaceDiff {
    /// Git's summary.
    pub stat: String,
    /// The changes themselves; empty when only the summary was asked for.
    pub patch: String,
    /// New files git does not track yet.
    pub untracked: Vec<String>,
    /// Files left out because [`is_sensitive_path`] protects them, or
    /// because their names are not text. Only their number is told.
    pub withheld: usize,
    /// Files left out because there are too many.
    pub omitted: usize,
    /// Whether `stat` or `patch` is cut.
    pub truncated: bool,
}

/// Why there is no workspace diff. The cause of the last three is logged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WorkspaceDiffError {
    /// The working directory does not exist.
    Gone,
    /// It is not in a git repository.
    NotARepository,
    /// A path may not be shown, for this reason.
    Path(&'static str),
    /// Git is not installed.
    Unavailable,
    TimedOut,
    /// More files changed than can be listed.
    TooMany,
    /// The repository is set up to run programs or to lead elsewhere, and
    /// that cannot be switched off.
    Unsafe,
    Failed,
}

/// Git in one repository whose settings are not trusted: none of them can
/// run a program, reach the network or write. All calls share one
/// [`GIT_TIMEOUT_SECS`].
struct GuardedGit<'a> {
    root: &'a Path,
    /// `key=value` settings that win over the repository's.
    settings: Vec<String>,
    deadline: std::time::Instant,
}

impl<'a> GuardedGit<'a> {
    fn open(root: &'a Path) -> Result<Self, WorkspaceDiffError> {
        let mut git = Self {
            root,
            settings: [
                "core.fsmonitor=false",
                "core.hooksPath=/dev/null",
                "core.quotePath=false",
                "diff.autoRefreshIndex=false",
                "diff.relative=false",
                "diff.submodule=short",
            ]
            .map(str::to_owned)
            .to_vec(),
            deadline: std::time::Instant::now() + Duration::from_secs(GIT_TIMEOUT_SECS),
        };
        // `core.worktree` can make another directory the project.
        let top = git.run(&["rev-parse", "--show-toplevel"], WORKSPACE_DIFF_LIST_BYTES)?;
        if top.out.code != 0 {
            git.log("rev-parse", &top);
            return Err(WorkspaceDiffError::NotARepository);
        }
        let text = top.out.stdout.trim_end_matches(['\r', '\n']);
        if Path::new(text).canonicalize().ok().as_deref() != Some(root) {
            eprintln!(
                "hermes-daemon workspace diff: {} is not the top level git reports",
                root.display()
            );
            return Err(WorkspaceDiffError::Unsafe);
        }
        git.disarm_filters()?;
        Ok(git)
    }

    /// Empty the content filters, programs git would run on a changed file
    /// to compare it (Python `noninteractive_repo_git_env`).
    fn disarm_filters(&mut self) -> Result<(), WorkspaceDiffError> {
        let found = self.run(
            &[
                "config",
                "--null",
                "--name-only",
                "--get-regexp",
                r"^filter\..*\.(clean|smudge|process)$",
            ],
            WORKSPACE_DIFF_LIST_BYTES,
        )?;
        // 1 means that there are none.
        if !matches!(found.out.code, 0 | 1) || found.truncated {
            self.log("config", &found);
            return Err(WorkspaceDiffError::Unsafe);
        }
        let names = name_list(&found.out.stdout);
        // `-c` ends a name at its first `=`.
        if names.len() > WORKSPACE_DIFF_MAX_FILTERS || names.iter().any(|name| name.contains('=')) {
            return Err(WorkspaceDiffError::Unsafe);
        }
        for name in names {
            if let Some((driver, _)) = name.rsplit_once('.') {
                self.settings.push(format!("{driver}.required=false"));
            }
            self.settings.push(format!("{name}="));
        }
        Ok(())
    }

    /// Run git with `args`, reading at most `cap` bytes of its output.
    fn run(&self, args: &[&str], cap: usize) -> Result<CappedGit, WorkspaceDiffError> {
        let left = self
            .deadline
            .saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            return Err(WorkspaceDiffError::TimedOut);
        }
        let mut argv = vec!["--no-optional-locks"];
        for setting in &self.settings {
            argv.extend(["-c", setting]);
        }
        argv.extend(args);
        // A partial clone would fetch what is missing, by any transport.
        let envs = [("GIT_NO_LAZY_FETCH", "1"), ("GIT_ALLOW_PROTOCOL", "none")];
        let run = git_run_capped(
            self.root,
            self.root,
            &argv,
            &envs,
            left.as_secs().max(1),
            Some(cap),
        )
        .map_err(|error| {
            eprintln!("hermes-daemon workspace diff: git could not be run: {error}");
            if error.kind() == std::io::ErrorKind::NotFound {
                WorkspaceDiffError::Unavailable
            } else {
                WorkspaceDiffError::Failed
            }
        })?;
        if run.timed_out {
            return Err(WorkspaceDiffError::TimedOut);
        }
        Ok(run)
    }

    /// [`Self::run`], where anything but success or a full cap is a failure.
    fn read(&self, args: &[&str], cap: usize) -> Result<CappedGit, WorkspaceDiffError> {
        let run = self.run(args, cap)?;
        if run.out.code != 0 && !run.truncated {
            self.log(args[0], &run);
            return Err(WorkspaceDiffError::Failed);
        }
        Ok(run)
    }

    fn log(&self, what: &str, run: &CappedGit) {
        eprintln!(
            "hermes-daemon workspace diff: git {what} ended with {}: {}",
            run.out.code,
            run.out.stderr.trim()
        );
    }

    /// Split `names` into those that may be shown and the number of others.
    fn admit(&self, names: BTreeSet<String>) -> (Vec<String>, usize) {
        let all = names.len();
        // A name that is not UTF-8 would not match the file it belongs to.
        let shown: Vec<String> = names
            .into_iter()
            .filter(|name| !name.contains('\u{fffd}') && !is_sensitive_path(&self.root.join(name)))
            .collect();
        let withheld = all - shown.len();
        (shown, withheld)
    }
}

/// The names in a NUL-separated list, each once.
fn name_list(raw: &str) -> BTreeSet<String> {
    raw.split('\0')
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .collect()
}

/// The text of a capped run without the line the cap cut through.
fn whole_lines(run: CappedGit) -> String {
    let mut text = run.out.stdout;
    if run.truncated {
        text.truncate(text.rfind('\n').map_or(0, |end| end + 1));
    }
    text
}

/// What changed in the git repository `cwd` is in, or in `paths` of it as
/// typed in `cwd`, for a chat (Python `collect_working_diff`). With
/// `patch` the changes themselves, otherwise their summary.
///
/// The caller vouches for `cwd`; everything else is confined here. A path
/// is a literal name inside the repository, never an option or a pattern.
/// Each file is admitted by name before git is asked for its content.
pub(crate) fn workspace_diff(
    cwd: &Path,
    scope: DiffScope,
    paths: &[String],
    patch: bool,
) -> Result<WorkspaceDiff, WorkspaceDiffError> {
    let cwd = match cwd.canonicalize() {
        Ok(cwd) if cwd.is_dir() => cwd,
        _ => return Err(WorkspaceDiffError::Gone),
    };
    let top = cwd.ancestors().last().unwrap_or(&cwd);
    let root = find_git_root(&cwd, top).ok_or(WorkspaceDiffError::NotARepository)?;
    let mut asked = Vec::new();
    for path in paths {
        if path.starts_with('-') {
            return Err(WorkspaceDiffError::Path("Path cannot start with '-'"));
        }
        let rel = repo_relative(&root, &cwd, path)
            .map_err(|(_, detail)| WorkspaceDiffError::Path(detail))?;
        // The project itself is everything in it.
        asked.push(if rel.is_empty() {
            ".".to_owned()
        } else {
            format!(":(literal){rel}")
        });
    }
    let git = GuardedGit::open(&root)?;
    let mut found = WorkspaceDiff::default();

    let base = match scope {
        DiffScope::Working => None,
        DiffScope::Staged => Some("--cached".to_owned()),
        DiffScope::All => Some(last_commit(&git)?),
    };
    let diff = |options: &[&str], specs: &[String], cap: usize| {
        let mut argv = WORKSPACE_DIFF_OPTIONS.to_vec();
        argv.extend(options);
        argv.extend(base.as_deref());
        argv.push("--");
        argv.extend(specs.iter().map(String::as_str));
        git.read(&argv, cap)
    };
    let listed = diff(&["--name-only", "-z"], &asked, WORKSPACE_DIFF_LIST_BYTES)?;
    if listed.truncated {
        return Err(WorkspaceDiffError::TooMany);
    }
    let names = name_list(&listed.out.stdout);
    let (mut shown, withheld) = git.admit(names.clone());
    found.withheld = withheld;
    found.omitted = shown.len().saturating_sub(WORKSPACE_DIFF_MAX_FILES);
    shown.truncate(WORKSPACE_DIFF_MAX_FILES);
    if !shown.is_empty() {
        let mut specs: Vec<String> = shown.iter().map(|n| format!(":(literal){n}")).collect();
        // A name also matches what is below it, where a file became a
        // directory.
        specs.extend(
            names
                .iter()
                .filter(|name| {
                    shown.binary_search(name).is_err()
                        && Path::new(name)
                            .ancestors()
                            .skip(1)
                            .filter_map(Path::to_str)
                            .any(|above| shown.binary_search_by(|n| n.as_str().cmp(above)).is_ok())
                })
                .map(|name| format!(":(exclude,literal){name}")),
        );
        let stat = diff(&["--stat"], &specs, WORKSPACE_DIFF_STAT_BYTES)?;
        found.truncated |= stat.truncated;
        found.stat = whole_lines(stat);
        if patch {
            let left = WORKSPACE_DIFF_MAX_BYTES - found.stat.len();
            let text = diff(&["--patch"], &specs, left)?;
            found.truncated |= text.truncated;
            found.patch = whole_lines(text);
        }
    }
    if scope != DiffScope::Staged {
        let mut argv = vec!["ls-files", "--others", "--exclude-standard", "-z", "--"];
        argv.extend(asked.iter().map(String::as_str));
        let listed = git.read(&argv, WORKSPACE_DIFF_LIST_BYTES)?;
        if listed.truncated {
            return Err(WorkspaceDiffError::TooMany);
        }
        let (untracked, withheld) = git.admit(name_list(&listed.out.stdout));
        found.withheld += withheld;
        if patch {
            untracked_patch(&git, &untracked, &mut found)?;
        }
        found.untracked = untracked;
    }
    Ok(found)
}

/// What [`DiffScope::All`] compares with: the last commit, or nothing at
/// all before the first one.
fn last_commit(git: &GuardedGit<'_>) -> Result<String, WorkspaceDiffError> {
    let head = git.run(
        &["rev-parse", "--verify", "--quiet", "HEAD^{commit}"],
        WORKSPACE_DIFF_STAT_BYTES,
    )?;
    let id = if head.out.code == 0 {
        head
    } else {
        git.read(
            &["hash-object", "-t", "tree", "/dev/null"],
            WORKSPACE_DIFF_STAT_BYTES,
        )?
    };
    Ok(id.out.stdout.trim().to_owned())
}

/// Add the content of the new files `names` to the patch, as far as there
/// is room (Python `_untracked_diff`). A link or a directory has none.
fn untracked_patch(
    git: &GuardedGit<'_>,
    names: &[String],
    found: &mut WorkspaceDiff,
) -> Result<(), WorkspaceDiffError> {
    let files: Vec<&String> = names
        .iter()
        .filter(|name| {
            std::fs::symlink_metadata(git.root.join(name)).is_ok_and(|meta| meta.is_file())
        })
        .collect();
    if files.len() > WORKSPACE_DIFF_MAX_UNTRACKED {
        found.truncated = true;
    }
    for name in files.into_iter().take(WORKSPACE_DIFF_MAX_UNTRACKED) {
        let left = WORKSPACE_DIFF_MAX_BYTES - found.stat.len() - found.patch.len();
        if left == 0 {
            found.truncated = true;
            break;
        }
        let mut argv = WORKSPACE_DIFF_OPTIONS.to_vec();
        argv.extend(["--no-index", "--", "/dev/null", name]);
        let text = git.run(&argv, left)?;
        // 1 means that the file differs from nothing.
        if !matches!(text.out.code, 0 | 1) && !text.truncated {
            git.log("diff --no-index", &text);
            found.omitted += 1;
            continue;
        }
        let cut = text.truncated;
        found.patch.push_str(&whole_lines(text));
        if cut {
            found.truncated = true;
            break;
        }
    }
    Ok(())
}

/// `GET /api/git/review/rev-parse?path=&ref=` — Python `review_rev_parse`.
pub async fn git_rev_parse(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let gcwd = match resolve_git_cwd(&state, &params) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let reference = params
        .get("ref")
        .cloned()
        .filter(|r| !r.is_empty())
        .unwrap_or_else(|| "HEAD".to_owned());
    if !ref_is_safe(&reference) {
        return bad("invalid ref");
    }
    if !gcwd.cwd.is_dir() {
        return Json(json!({ "sha": Value::Null })).into_response();
    }
    match git_line(&gcwd, &["rev-parse", &reference]) {
        Ok(sha) => Json(json!({
            "sha": if sha.is_empty() { Value::Null } else { json!(sha) },
        }))
        .into_response(),
        Err(e) => e,
    }
}

/// `GET /api/git/review/commit-context?path=` — Python
/// `review_commit_context` without the locked-root path filter (this
/// server's paths are already confined to the profile home).
pub async fn git_commit_context(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let gcwd = match resolve_git_cwd(&state, &params) {
        Ok(c) => c,
        Err(e) => return e,
    };
    if !gcwd.cwd.is_dir() {
        return Json(json!({ "diff": "", "recent": "" })).into_response();
    }
    let out = match git_run(&gcwd.root, &gcwd.cwd, &["status", "--porcelain=v2", "-z"]) {
        Ok(o) => o,
        Err(_) => return git_unavailable(),
    };
    if out.code != 0 {
        return Json(json!({ "diff": "", "recent": "" })).into_response();
    }
    let entries = walk_status_entries(&out.stdout);
    let has_staged = entries.iter().any(|(tag, xy, _)| entry_staged(tag, xy));
    let diff_args: &[&str] = if has_staged { &["--cached"] } else { &["HEAD"] };
    let mut argv: Vec<&str> = vec!["diff"];
    argv.extend_from_slice(diff_args);
    let mut diff = git_out(&gcwd, &argv).unwrap_or_default();
    const MAX_CHARS: usize = 120_000;
    if diff.len() > MAX_CHARS {
        let omitted = diff.len() - MAX_CHARS;
        let mut cut = MAX_CHARS;
        while cut > 0 && !diff.is_char_boundary(cut) {
            cut -= 1;
        }
        diff = format!(
            "{}\n# diff truncated: {omitted} chars omitted\n",
            &diff[..cut]
        );
    }
    let untracked: Vec<&str> = entries
        .iter()
        .filter(|(tag, _, _)| tag == "?")
        .map(|(_, _, p)| p.as_str())
        .collect();
    if !untracked.is_empty() {
        let visible = &untracked[..untracked.len().min(80)];
        diff.push_str("\n# New (untracked) files:\n");
        for p in visible {
            diff.push_str(&format!("#   {p}\n"));
        }
        if untracked.len() > visible.len() {
            diff.push_str(&format!(
                "#   ... {} more omitted\n",
                untracked.len() - visible.len()
            ));
        }
    }
    let recent = git_line(&gcwd, &["log", "-n", "10", "--pretty=format:%s"]).unwrap_or_default();
    Json(json!({ "diff": diff, "recent": recent })).into_response()
}

// ---- git mutations, ship-info, gh-auth ------------------------------------------

fn git_ok(gcwd: &GitCwd, args: &[&str]) -> Result<(), Response> {
    match git_run(&gcwd.root, &gcwd.cwd, args) {
        Ok(out) if out.code == 0 => Ok(()),
        Ok(out) => Err(git_failed(&out)),
        Err(_) => Err(git_unavailable()),
    }
}

fn body_git_cwd(state: &DashboardState, body: &Value, uri: &Uri) -> ApiResult<GitCwd> {
    let params = query_map(uri);
    let mut merged = params;
    if let Some(p) = body.get("path").and_then(Value::as_str) {
        merged.insert("path".to_owned(), p.to_owned());
    }
    if let Some(p) = body.get("profile").and_then(Value::as_str) {
        merged.insert("profile".to_owned(), p.to_owned());
    }
    resolve_git_cwd(state, &merged)
}

fn body_file(body: &Value) -> Option<String> {
    body.get("file")
        .and_then(Value::as_str)
        .filter(|f| !f.is_empty())
        .map(ToOwned::to_owned)
}

/// `POST /api/git/review/stage` — JSON `{path, file?}`.
pub async fn git_stage(
    State(state): State<DashboardState>,
    uri: Uri,
    Json(body): Json<Value>,
) -> Response {
    let gcwd = match body_git_cwd(&state, &body, &uri) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let result = match body_file(&body) {
        Some(file) => git_ok(&gcwd, &["add", "--", &file]),
        None => git_ok(&gcwd, &["add", "-A"]),
    };
    match result {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => e,
    }
}

/// `POST /api/git/review/unstage` — JSON `{path, file?}`.
pub async fn git_unstage(
    State(state): State<DashboardState>,
    uri: Uri,
    Json(body): Json<Value>,
) -> Response {
    let gcwd = match body_git_cwd(&state, &body, &uri) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let result = match body_file(&body) {
        Some(file) => git_ok(&gcwd, &["reset", "-q", "HEAD", "--", &file]),
        None => git_ok(&gcwd, &["reset", "-q", "HEAD"]),
    };
    match result {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => e,
    }
}

/// `POST /api/git/review/revert` — JSON `{path, file?}`: restore tracked
/// changes and remove untracked at the path (Python `review_revert`).
pub async fn git_revert(
    State(state): State<DashboardState>,
    uri: Uri,
    Json(body): Json<Value>,
) -> Response {
    let gcwd = match body_git_cwd(&state, &body, &uri) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let file = body_file(&body).unwrap_or_else(|| ".".to_owned());
    if let Err(e) = git_ok(&gcwd, &["checkout", "HEAD", "--", &file]) {
        return e;
    }
    if let Err(e) = git_ok(&gcwd, &["clean", "-fd", "--", &file]) {
        return e;
    }
    Json(json!({ "ok": true })).into_response()
}

fn review_push_inner(gcwd: &GitCwd) -> Result<(), Response> {
    let upstream = git_line(
        gcwd,
        &["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"],
    )
    .unwrap_or_default();
    if !upstream.is_empty() {
        return git_ok(gcwd, &["push"]);
    }
    let branch = git_line(gcwd, &["rev-parse", "--abbrev-ref", "HEAD"]).unwrap_or_default();
    if !branch.is_empty() && branch != "HEAD" {
        return git_ok(gcwd, &["push", "-u", "origin", &branch]);
    }
    Ok(())
}

/// `POST /api/git/review/commit` — JSON `{path, message, push}`. Stages
/// everything first when nothing is staged (Python `review_commit`),
/// minus Python's isolated identity-env plumbing: the daemon's own git
/// identity applies, and a missing identity surfaces as git's 400.
pub async fn git_commit(
    State(state): State<DashboardState>,
    uri: Uri,
    Json(body): Json<Value>,
) -> Response {
    let gcwd = match body_git_cwd(&state, &body, &uri) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let Some(message) = body.get("message").and_then(Value::as_str) else {
        return bad("missing message");
    };
    let push = body["push"].as_bool().unwrap_or(false);
    let staged_any = match git_run(&gcwd.root, &gcwd.cwd, &["status", "--porcelain=v2", "-z"]) {
        Ok(out) => walk_status_entries(&out.stdout)
            .iter()
            .any(|(tag, xy, _)| entry_staged(tag, xy)),
        Err(_) => return git_unavailable(),
    };
    if !staged_any && let Err(e) = git_ok(&gcwd, &["add", "-A"]) {
        return e;
    }
    if let Err(e) = git_ok(&gcwd, &["commit", "-m", message]) {
        return e;
    }
    if push && let Err(e) = review_push_inner(&gcwd) {
        return e;
    }
    Json(json!({ "ok": true })).into_response()
}

/// `POST /api/git/review/push` — JSON `{path}`.
pub async fn git_push(
    State(state): State<DashboardState>,
    uri: Uri,
    Json(body): Json<Value>,
) -> Response {
    let gcwd = match body_git_cwd(&state, &body, &uri) {
        Ok(c) => c,
        Err(e) => return e,
    };
    match review_push_inner(&gcwd) {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => e,
    }
}

/// Python `_sanitize_branch` character rules.
fn sanitize_branch(name: &str) -> String {
    let mut value = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_whitespace() {
            value.push('-');
        } else if ch.is_alphanumeric() || matches!(ch, '_' | '.' | '/' | '-') {
            value.push(ch);
        }
    }
    while value.contains("--") {
        value = value.replace("--", "-");
    }
    while value.contains("//") {
        value = value.replace("//", "/");
    }
    while value.contains("..") {
        value = value.replace("..", ".");
    }
    value
        .trim_matches(|c| matches!(c, '-' | '.' | '/'))
        .to_owned()
}

/// `POST /api/git/branch/switch` — JSON `{path, branch}`.
pub async fn git_branch_switch(
    State(state): State<DashboardState>,
    uri: Uri,
    Json(body): Json<Value>,
) -> Response {
    let gcwd = match body_git_cwd(&state, &body, &uri) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let raw = body.get("branch").and_then(Value::as_str).unwrap_or("");
    let branch = sanitize_branch(raw);
    if branch.is_empty() {
        return bad("Branch name is required.");
    }
    match git_ok(&gcwd, &["switch", &branch]) {
        Ok(()) => Json(json!({ "branch": branch })).into_response(),
        Err(e) => e,
    }
}

/// Run `gh` with the same hard-timeout discipline as `git_run`
/// (Python bounds its gh probes at 10s; 15s here covers slow auth
/// lookups while still failing closed). `None` when gh is missing,
/// spawn fails, or the deadline kills the child.
fn gh_run(root: &Path, cwd: &Path, args: &[&str]) -> Option<GitOut> {
    let mut cmd = Command::new("gh");
    cmd.args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("GH_PROMPT_DISABLED", "1");
    apply_git_ceiling(&mut cmd, root);
    let mut child = cmd.spawn().ok()?;
    let mut out_pipe = child.stdout.take();
    let mut err_pipe = child.stderr.take();
    let out_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(pipe) = out_pipe.as_mut() {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    });
    let err_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(pipe) = err_pipe.as_mut() {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => break None,
        }
    }?;
    let stdout = out_thread.join().unwrap_or_default();
    let stderr = err_thread.join().unwrap_or_default();
    Some(GitOut {
        code: status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&stdout).into_owned(),
        stderr: String::from_utf8_lossy(&stderr).into_owned(),
    })
}

/// `GET /api/git/ship-info?path=` — Python `review_ship_info`: gh
/// availability/auth plus this branch's PR, via fixed-argv `gh`.
/// No caching (Python caches PR previews; ship-info itself is direct).
pub async fn git_ship_info(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let gcwd = match resolve_git_cwd(&state, &params) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let not_ready = || Json(json!({ "ghReady": false, "pr": Value::Null })).into_response();
    if !gcwd.cwd.is_dir() {
        return not_ready();
    }
    if git_run(&gcwd.root, &gcwd.cwd, &["--version"]).is_err() {
        return not_ready();
    }
    let Some(auth) = gh_run(&gcwd.root, &gcwd.cwd, &["auth", "status"]) else {
        return not_ready();
    };
    if auth.code != 0 {
        return not_ready();
    }
    let pr = gh_run(
        &gcwd.root,
        &gcwd.cwd,
        &["pr", "view", "--json", "url,state,number"],
    )
    .and_then(|o| {
        if o.code == 0 {
            serde_json::from_str::<Value>(&o.stdout).ok()
        } else {
            None
        }
    })
    .filter(|v| {
        v.get("url")
            .and_then(Value::as_str)
            .is_some_and(|u| !u.is_empty())
    });
    let pr_json = pr.map(|v| {
        json!({
            "url": v.get("url").cloned().unwrap_or(Value::Null),
            "state": v.get("state").cloned().unwrap_or(Value::Null),
            "number": v.get("number").cloned().unwrap_or(Value::Null),
        })
    });
    Json(json!({
        "ghReady": true,
        "pr": pr_json.unwrap_or(Value::Null),
    }))
    .into_response()
}

/// `GET /api/git/gh-auth` — Python `gh_auth_status_route` without the
/// 5-minute cache (direct probe; `?refresh=` accepted and ignored).
pub async fn git_gh_auth(State(state): State<DashboardState>, uri: Uri) -> Response {
    let params = query_map(&uri);
    let cwd = match canonical_root(&state, query_profile(&params).as_deref()) {
        Ok(r) => r,
        Err(e) => return e,
    };
    match gh_run(&cwd, &cwd, &["auth", "status"]) {
        None => Json(json!({ "available": false, "authenticated": false })).into_response(),
        Some(out) => Json(json!({
            "available": true,
            "authenticated": out.code == 0,
        }))
        .into_response(),
    }
}

// ---- structured-error stubs for surfaces this package does not serve -------------

/// POST /api/files/ticket — Python mints path-bound download tickets
/// tied to the session/token authority, which this daemon does not
/// have. Explicit 501, never a silent fallback.
pub async fn files_ticket_not_implemented() -> Response {
    not_implemented("file ticket authority is not available in this daemon")
}

/// GET /api/media — Python's image allowlist server. Not served here:
/// Files-page and fs previews cover the profile home; see package
/// unresolved list.
pub async fn media_not_implemented() -> Response {
    not_implemented("media endpoint is not served by this daemon")
}

/// GET /api/media/proxy — remote-URL proxy, deliberately not served.
pub async fn media_proxy_not_implemented() -> Response {
    not_implemented("remote media proxying is not served by this daemon")
}

/// POST /api/chat/image-upload — chat paste staging owned by the chat
/// transport package, not the files surface.
pub async fn chat_image_upload_not_implemented() -> Response {
    not_implemented("chat image upload is owned by the chat transport surface")
}

/// GET|HEAD /api/files/stream — ticketed inline Range streaming for
/// audio/video players; only attachment download is served here.
pub async fn files_stream_not_implemented() -> Response {
    not_implemented("ticketed media streaming is not served by this daemon")
}

/// GET /api/git/github-pr — Python GraphQL PR hover-card preview.
pub async fn git_github_pr_not_implemented() -> Response {
    not_implemented("GitHub PR preview is not served by this daemon")
}

/// POST /api/git/review/pr-list — Python GraphQL PR list.
pub async fn git_pr_list_not_implemented() -> Response {
    not_implemented("GitHub PR listing is not served by this daemon")
}

/// POST /api/git/review/create-pr — Python `gh pr create` mutation.
pub async fn git_create_pr_not_implemented() -> Response {
    not_implemented("PR creation is not served by this daemon")
}

/// POST /api/git/worktree/add — worktree creation surface.
pub async fn git_worktree_add_not_implemented() -> Response {
    not_implemented("worktree creation is not served by this daemon")
}

/// POST /api/git/worktree/remove — worktree removal surface.
pub async fn git_worktree_remove_not_implemented() -> Response {
    not_implemented("worktree removal is not served by this daemon")
}

/// All Files/Logs/Git dashboard routes (merged into the dashboard
/// router by the integrator alongside `dashboard_api_routes()`).
pub fn routes() -> axum::Router<DashboardState> {
    use axum::routing::{get, post};
    axum::Router::new()
        .route("/api/files", get(list_files).delete(delete_file))
        .route("/api/files/read", get(read_file))
        .route("/api/files/download", get(download_file))
        .route("/api/files/upload", post(upload_file))
        .route("/api/files/upload-stream", post(upload_stream))
        .route("/api/chat/file-upload", post(chat_file_upload))
        .route("/api/files/mkdir", post(create_directory))
        .route("/api/files/ticket", post(files_ticket_not_implemented))
        .route("/api/files/stream", get(files_stream_not_implemented))
        .route("/api/media", get(media_not_implemented))
        .route("/api/media/proxy", get(media_proxy_not_implemented))
        .route(
            "/api/chat/image-upload",
            post(chat_image_upload_not_implemented),
        )
        .route("/api/fs/list", get(fs_list))
        .route("/api/fs/read-text", get(fs_read_text))
        .route("/api/fs/write-text", post(fs_write_text))
        .route("/api/fs/rename", post(fs_rename))
        .route("/api/fs/read-data-url", get(fs_read_data_url))
        .route("/api/fs/stat", get(fs_stat))
        .route("/api/fs/download", get(fs_download))
        .route("/api/fs/git-root", get(fs_git_root))
        .route("/api/fs/default-cwd", get(fs_default_cwd))
        .route("/api/logs", get(get_logs))
        .route("/api/git/status", get(git_status))
        .route("/api/git/log", get(git_log))
        .route("/api/git/branches", get(git_branches))
        .route("/api/git/base-branches", get(git_base_branches))
        .route("/api/git/worktrees", get(git_worktrees))
        .route("/api/git/gh-auth", get(git_gh_auth))
        .route("/api/git/github-pr", get(git_github_pr_not_implemented))
        .route("/api/git/review/list", get(git_review_list))
        .route("/api/git/review/diff", get(git_review_diff))
        .route("/api/git/file-diff", get(git_file_diff))
        .route("/api/git/review/commit-context", get(git_commit_context))
        .route("/api/git/review/rev-parse", get(git_rev_parse))
        .route("/api/git/review/ship-info", get(git_ship_info))
        .route("/api/git/review/pr-list", post(git_pr_list_not_implemented))
        .route("/api/git/review/stage", post(git_stage))
        .route("/api/git/review/unstage", post(git_unstage))
        .route("/api/git/review/revert", post(git_revert))
        .route("/api/git/review/commit", post(git_commit))
        .route("/api/git/review/push", post(git_push))
        .route(
            "/api/git/review/create-pr",
            post(git_create_pr_not_implemented),
        )
        .route(
            "/api/git/worktree/add",
            post(git_worktree_add_not_implemented),
        )
        .route(
            "/api/git/worktree/remove",
            post(git_worktree_remove_not_implemented),
        )
        .route("/api/git/branch/switch", post(git_branch_switch))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path as StdPath;

    fn test_state(home: &StdPath) -> DashboardState {
        std::sync::Arc::new(crate::state::RuntimeState::new(4242, home.to_path_buf()))
    }

    async fn body_json(resp: Response) -> Value {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body bytes");
        serde_json::from_slice(&bytes).unwrap_or(Value::Null)
    }

    async fn body_bytes(resp: Response) -> (StatusCode, HeaderMap, Vec<u8>) {
        let status = resp.status();
        let headers = resp.headers().clone();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body bytes")
            .to_vec();
        (status, headers, bytes)
    }

    fn uri(path: &str) -> Uri {
        path.parse().expect("uri")
    }

    fn enc(p: &StdPath) -> String {
        p.display().to_string()
    }

    #[tokio::test]
    async fn list_read_write_delete_roundtrip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let root = dir.path().canonicalize().expect("canonical root");
        // mkdir via the managed endpoint
        let made = create_directory(
            State(state.clone()),
            uri("/api/files/mkdir"),
            Json(json!({ "path": root.join("sub").display().to_string() })),
        )
        .await;
        let made = body_json(made).await;
        assert_eq!(made["ok"], true, "mkdir: {made}");
        assert_eq!(made["entry"]["is_directory"], true);
        assert_eq!(made["entry"]["is_dir"], true);
        // upload via JSON data_url
        let target = root.join("sub").join("hello.txt");
        let encoded = BASE64.encode(b"hello files");
        let up = upload_file(
            State(state.clone()),
            uri("/api/files/upload"),
            Json(json!({
                "path": target.display().to_string(),
                "data_url": format!("data:text/plain;base64,{encoded}"),
                "overwrite": true,
            })),
        )
        .await;
        let up = body_json(up).await;
        assert_eq!(up["ok"], true, "upload: {up}");
        assert_eq!(up["entry"]["size"], 11);
        assert!(up["entry"]["modified_at"].is_string(), "modified_at: {up}");
        // list the subdir
        let listed = body_json(
            list_files(
                State(state.clone()),
                uri(&format!(
                    "/api/files?path={}",
                    enc(target.parent().expect("parent"))
                )),
            )
            .await,
        )
        .await;
        let names: Vec<&str> = listed["entries"]
            .as_array()
            .expect("entries")
            .iter()
            .filter_map(|e| e["name"].as_str())
            .collect();
        assert_eq!(names, vec!["hello.txt"], "listing: {listed}");
        assert_eq!(listed["entries"][0]["is_dir"], false);
        assert_eq!(listed["parent"], json!(root.display().to_string()));
        // read back as data URL
        let read = body_json(
            read_file(
                State(state.clone()),
                uri(&format!("/api/files/read?path={}", enc(&target))),
            )
            .await,
        )
        .await;
        assert_eq!(read["size"], 11);
        let data_url = read["data_url"].as_str().expect("data_url");
        let payload = data_url.split(',').nth(1).expect("payload");
        assert_eq!(BASE64.decode(payload).expect("decode"), b"hello files");
        // overwrite=false conflicts
        let conflict = upload_file(
            State(state.clone()),
            uri("/api/files/upload"),
            Json(json!({
                "path": target.display().to_string(),
                "data_url": format!("data:text/plain;base64,{encoded}"),
                "overwrite": false,
            })),
        )
        .await;
        assert_eq!(conflict.status(), StatusCode::CONFLICT);
        // delete non-recursive dir with content conflicts, then recursive works
        let blocked = delete_file(
            State(state.clone()),
            Json(json!({ "path": target.parent().expect("parent").display().to_string(), "recursive": false })),
        )
        .await;
        assert_eq!(blocked.status(), StatusCode::CONFLICT);
        let gone = delete_file(
            State(state.clone()),
            Json(json!({ "path": target.display().to_string(), "recursive": false })),
        )
        .await;
        assert_eq!(body_json(gone).await["ok"], true);
        assert!(!target.exists());
    }

    #[tokio::test]
    async fn preserved_auth_and_write_temps_are_hidden_and_unreadable() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        for name in [
            "auth.json.corrupt",
            "auth.json.corrupt.1",
            "AUTH.JSON.CORRUPT.2",
            "auth.json.corrupt.1.import-tmp",
            "auth.json.corrupt.tmp-1-0",
            "auth.json.tmp-1-0",
            ".anthropic_oauth.json.tmp-1-1",
        ] {
            std::fs::write(dir.path().join(name), b"fixture").expect("auth staging fixture");
            let response = read_file(
                State(state.clone()),
                uri(&format!(
                    "/api/files/read?path={}",
                    enc(&dir.path().join(name))
                )),
            )
            .await;
            assert_eq!(response.status(), StatusCode::FORBIDDEN);
        }
        let listing = body_json(list_files(State(state), uri("/api/files")).await).await;
        assert_eq!(listing["entries"], json!([]));
    }

    #[tokio::test]
    async fn traversal_and_sensitive_paths_rejected() {
        let dir = tempfile::tempdir().expect("tempdir");
        let outside = tempfile::tempdir().expect("outside tempdir");
        std::fs::write(outside.path().join("secret.txt"), b"secret").expect("write outside");
        std::fs::write(dir.path().join(".env"), b"KEY=val\n").expect("write .env");
        std::fs::write(dir.path().join("vis.txt"), b"v").expect("write vis");
        let state = test_state(dir.path());
        // ../ escape in a relative path
        let resp = list_files(State(state.clone()), uri("/api/files?path=..%2F")).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "dotdot list");
        // absolute path outside the root
        let resp = read_file(
            State(state.clone()),
            uri(&format!(
                "/api/files/read?path={}",
                enc(&outside.path().join("secret.txt"))
            )),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN, "outside read");
        // .env is invisible and unreadable
        let listed = body_json(list_files(State(state.clone()), uri("/api/files")).await).await;
        let names: Vec<String> = listed["entries"]
            .as_array()
            .expect("entries")
            .iter()
            .filter_map(|e| e["name"].as_str().map(ToOwned::to_owned))
            .collect();
        assert_eq!(
            names,
            vec!["vis.txt".to_owned()],
            "listing hides .env: {listed}"
        );
        let resp = read_file(
            State(state.clone()),
            uri(&format!(
                "/api/files/read?path={}",
                enc(&dir.path().join(".env"))
            )),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN, ".env read refused");
        // symlink escape: link inside pointing outside
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(
                outside.path().join("secret.txt"),
                dir.path().join("link.txt"),
            )
            .expect("symlink");
            let resp = read_file(
                State(state.clone()),
                uri(&format!(
                    "/api/files/read?path={}",
                    enc(&dir.path().join("link.txt"))
                )),
            )
            .await;
            assert_eq!(
                resp.status(),
                StatusCode::FORBIDDEN,
                "symlink escape refused"
            );
            let listed = body_json(list_files(State(state.clone()), uri("/api/files")).await).await;
            let names: Vec<String> = listed["entries"]
                .as_array()
                .expect("entries")
                .iter()
                .filter_map(|e| e["name"].as_str().map(ToOwned::to_owned))
                .collect();
            assert!(
                !names.iter().any(|n| n == "link.txt"),
                "symlink hidden: {listed}"
            );
        }
        // writes: .. rejected, state.db refused, bad base64 refused
        let resp = fs_write_text(
            State(state.clone()),
            uri("/api/fs/write-text"),
            Json(json!({ "path": "../evil.txt", "content": "x" })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "dotdot write");
        let resp = fs_write_text(
            State(state.clone()),
            uri("/api/fs/write-text"),
            Json(json!({
                "path": dir.path().join("state.db").display().to_string(),
                "content": "x",
            })),
        )
        .await;
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "state.db write refused"
        );
        let resp = upload_file(
            State(state.clone()),
            uri("/api/files/upload"),
            Json(json!({
                "path": dir.path().join("bad.txt").display().to_string(),
                "data_url": "data:text/plain;base64,!!!not-base64!!!",
            })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "bad base64 refused");
        assert!(!dir.path().join("bad.txt").exists());
    }

    #[tokio::test]
    async fn fs_text_write_read_rename_stat_and_download() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let file = dir.path().join("notes.rs");
        let written = fs_write_text(
            State(state.clone()),
            uri("/api/fs/write-text"),
            Json(json!({
                "path": file.display().to_string(),
                "content": "fn main() {}\n",
            })),
        )
        .await;
        let written = body_json(written).await;
        assert_eq!(written["ok"], true, "write-text: {written}");
        assert_eq!(written["byteSize"], 13);
        let read = body_json(
            fs_read_text(
                State(state.clone()),
                uri(&format!("/api/fs/read-text?path={}", enc(&file))),
            )
            .await,
        )
        .await;
        assert_eq!(read["text"], "fn main() {}\n");
        assert_eq!(read["language"], "rust");
        assert_eq!(read["binary"], false);
        assert_eq!(read["truncated"], false);
        // stat stamp is stable for an unchanged file
        let stat1 = body_json(
            fs_stat(
                State(state.clone()),
                uri(&format!("/api/fs/stat?path={}", enc(&file))),
            )
            .await,
        )
        .await;
        let stat2 = body_json(
            fs_stat(
                State(state.clone()),
                uri(&format!("/api/fs/stat?path={}", enc(&file))),
            )
            .await,
        )
        .await;
        assert_eq!(stat1["stamp"], stat2["stamp"]);
        assert_eq!(stat1["size"], 13);
        // rename in place; bad names refused without panic
        let renamed = fs_rename(
            State(state.clone()),
            uri("/api/fs/rename"),
            Json(json!({ "path": file.display().to_string(), "name": "main.rs" })),
        )
        .await;
        assert_eq!(body_json(renamed).await["ok"], true);
        assert!(dir.path().join("main.rs").exists());
        let resp = fs_rename(
            State(state.clone()),
            uri("/api/fs/rename"),
            Json(json!({
                "path": dir.path().join("main.rs").display().to_string(),
                "name": "../escape.rs",
            })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        // binary download roundtrip with disposition header
        let bin = dir.path().join("blob.bin");
        std::fs::write(&bin, [0u8, 1, 2, 0, 255]).expect("write bin");
        let (status, headers, bytes) = body_bytes(
            download_file(
                State(state.clone()),
                uri(&format!("/api/files/download?path={}", enc(&bin))),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(bytes, vec![0u8, 1, 2, 0, 255]);
        let disposition = headers
            .get(header::CONTENT_DISPOSITION)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(
            disposition.contains("blob.bin"),
            "disposition: {disposition}"
        );
        // fs list hides .git-style dirs
        std::fs::create_dir_all(dir.path().join("node_modules")).expect("mkdir");
        let listed =
            body_json(fs_list(State(state.clone()), uri("/api/fs/list?path=.")).await).await;
        let names: Vec<String> = listed["entries"]
            .as_array()
            .expect("entries")
            .iter()
            .filter_map(|e| e["name"].as_str().map(ToOwned::to_owned))
            .collect();
        assert!(
            !names.iter().any(|n| n == "node_modules"),
            "hidden dir: {listed}"
        );
        assert!(
            names.iter().any(|n| n == "main.rs"),
            "visible file: {listed}"
        );
        // missing dir degrades to ENOENT shape with 200 (Python parity)
        let missing =
            body_json(fs_list(State(state.clone()), uri("/api/fs/list?path=nope")).await).await;
        assert_eq!(missing["error"], "ENOENT");
        assert_eq!(missing["entries"].as_array().expect("entries").len(), 0);
    }

    #[tokio::test]
    async fn logs_tail_cap_level_component_and_search() {
        let dir = tempfile::tempdir().expect("tempdir");
        let logs = dir.path().join("logs");
        std::fs::create_dir_all(&logs).expect("mkdir logs");
        let mut content = String::new();
        for i in 0..100 {
            content.push_str(&format!(
                "2026-01-01 00:00:{i:02} INFO gateway.run: info line {i}\n"
            ));
        }
        content.push_str("2026-01-01 01:00:00 ERROR tools.terminal: boom happened\n");
        content.push_str("2026-01-01 01:00:01 WARNING agent.loop: careful now\n");
        content.push_str("continuation traceback line\n");
        std::fs::write(logs.join("agent.log"), content).expect("write log");
        let state = test_state(dir.path());
        // cap respected
        let resp =
            body_json(get_logs(State(state.clone()), uri("/api/logs?file=agent&lines=5")).await)
                .await;
        assert_eq!(resp["file"], "agent");
        let lines = resp["lines"].as_array().expect("lines");
        assert_eq!(lines.len(), 5, "tail cap: {resp}");
        assert!(lines[4].as_str().expect("line").contains("continuation"));
        // level filter keeps ERROR and its continuation semantics:
        // WARNING+ keeps ERROR, WARNING and the continuation of WARNING.
        let resp = body_json(
            get_logs(
                State(state.clone()),
                uri("/api/logs?file=agent&lines=100&level=WARNING"),
            )
            .await,
        )
        .await;
        let text: Vec<String> = resp["lines"]
            .as_array()
            .expect("lines")
            .iter()
            .filter_map(|l| l.as_str().map(ToOwned::to_owned))
            .collect();
        assert_eq!(text.len(), 3, "level filter: {text:?}");
        assert!(text[0].contains("ERROR"));
        // component filter: tools only
        let resp = body_json(
            get_logs(
                State(state.clone()),
                uri("/api/logs?file=agent&lines=100&component=tools"),
            )
            .await,
        )
        .await;
        let text: Vec<String> = resp["lines"]
            .as_array()
            .expect("lines")
            .iter()
            .filter_map(|l| l.as_str().map(ToOwned::to_owned))
            .collect();
        assert_eq!(text.len(), 1, "component filter: {text:?}");
        assert!(text[0].contains("tools.terminal"));
        // search
        let resp = body_json(
            get_logs(
                State(state.clone()),
                uri("/api/logs?file=agent&lines=10&search=BOOM"),
            )
            .await,
        )
        .await;
        let lines = resp["lines"].as_array().expect("lines");
        assert_eq!(lines.len(), 1, "search: {resp}");
        // unknown file / component are 400s; missing log file is empty-ok
        let resp = get_logs(State(state.clone()), uri("/api/logs?file=nope")).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let resp = get_logs(State(state.clone()), uri("/api/logs?component=nope")).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let resp = body_json(get_logs(State(state.clone()), uri("/api/logs?file=mcp")).await).await;
        assert_eq!(resp["lines"].as_array().expect("lines").len(), 0);
        // malformed lines param falls back to the default without panic
        let resp = get_logs(State(state.clone()), uri("/api/logs?lines=abc")).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn multipart_upload_stream_via_router() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback ephemeral");
        let addr = listener.local_addr().expect("addr");
        let app = routes().with_state(state);
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let target = dir.path().join("streamed.txt");
        let boundary = "----hermes-test-boundary";
        let body = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"path\"\r\n\r\n{path}\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"streamed.txt\"\r\n\
             Content-Type: text/plain\r\n\r\nstreamed-bytes\r\n--{boundary}--\r\n",
            path = target.display()
        );
        let client = reqwest::Client::new();
        let resp = client
            .post(format!("http://{addr}/api/files/upload-stream"))
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(body)
            .send()
            .await
            .expect("multipart post");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let payload: Value = resp.json().await.expect("json");
        assert_eq!(payload["ok"], true, "upload-stream: {payload}");
        assert_eq!(
            std::fs::read_to_string(&target).expect("read uploaded"),
            "streamed-bytes"
        );
        // structured 501 stub through the same router
        let resp = client
            .post(format!("http://{addr}/api/files/ticket"))
            .send()
            .await
            .expect("ticket post");
        assert_eq!(resp.status(), reqwest::StatusCode::NOT_IMPLEMENTED);
        let payload: Value = resp.json().await.expect("json");
        assert_eq!(payload["error"], "not_implemented");
    }

    #[tokio::test]
    async fn chat_file_upload_stages_confined() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback ephemeral");
        let addr = listener.local_addr().expect("addr");
        let app = routes().with_state(state);
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let client = reqwest::Client::new();
        let boundary = "----hermes-upload-boundary";
        let body = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"../../evil.txt\"\r\n\
             Content-Type: text/plain\r\n\r\nstaged-bytes\r\n--{boundary}--\r\n"
        );
        let resp = client
            .post(format!("http://{addr}/api/chat/file-upload"))
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(body)
            .send()
            .await
            .expect("upload post");
        let status = resp.status();
        let payload: Value = resp.json().await.expect("json");
        assert_eq!(status, reqwest::StatusCode::OK, "{payload}");
        assert_eq!(payload["ok"], true, "{payload}");
        assert_eq!(payload["size"], 12);
        let staged = StdPath::new(payload["path"].as_str().expect("path")).to_path_buf();
        let uploads = dir.path().canonicalize().unwrap().join(CHAT_UPLOAD_DIR);
        assert_eq!(staged.parent(), Some(uploads.as_path()), "{staged:?}");
        let staged_name = staged
            .file_name()
            .expect("name")
            .to_string_lossy()
            .into_owned();
        assert!(staged_name.starts_with("web-"), "{staged_name}");
        assert!(staged_name.ends_with("-evil.txt"), "{staged_name}");
        assert_eq!(
            std::fs::read_to_string(&staged).expect("read staged"),
            "staged-bytes"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&staged)
                .expect("metadata")
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600, "staged file is owner-only");
        }
        // Named profile with no live home refuses and creates nothing.
        let body = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"x.txt\"\r\n\r\nhi\r\n--{boundary}--\r\n"
        );
        let resp = client
            .post(format!("http://{addr}/api/chat/file-upload?profile=ghost"))
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(body)
            .send()
            .await
            .expect("ghost upload post");
        assert_eq!(resp.status(), reqwest::StatusCode::NOT_FOUND);
        assert!(!dir.path().join("profiles").join("ghost").exists());
        // Filename sanitization mirrors upstream `_safe_filename`:
        // traversal segments never survive into the staged name.
        assert_eq!(chat_upload_safe_filename("../../evil.txt"), "evil.txt");
        assert_eq!(chat_upload_safe_filename("a/b/c.TAR.GZ"), "c.TAR.GZ");
        assert_eq!(chat_upload_safe_filename("..."), "attachment");
        assert_eq!(
            chat_upload_safe_filename("my file (1).png"),
            "my-file-1.png"
        );
        // NOTE: the 16 MiB cap path itself is not exercised over
        // HTTP here: multi-MB multipart streams fail in this
        // server stack ("failed to read stream" from multer)
        // identically on the pre-existing upload-stream endpoint,
        // for both reqwest and raw-socket clients. That stack
        // limitation is named for the integration stage; the cap
        // check in the handler mirrors upload_stream's pattern.
    }

    /// Dir-handle pinning (G): after the uploads dir handle is
    /// open, swapping the `uploads` pathname for a symlink to an
    /// outside dir cannot redirect staged creates (`openat` on the
    /// pinned handle lands in the real dir), opening the swapped
    /// pathname as a dir handle is refused (`O_NOFOLLOW`), the
    /// pathname confinement verify refuses the escaped reported
    /// path, and handle-relative cleanup still works.
    #[cfg(unix)]
    #[test]
    fn staged_upload_create_is_pinned_to_open_dir_handle() {
        use std::io::Write as _;
        let dir = tempfile::tempdir().expect("tempdir");
        let outside = tempfile::tempdir().expect("outside tempdir");
        let real_uploads = dir.path().join("uploads");
        std::fs::create_dir_all(&real_uploads).expect("uploads dir");
        let canonical_uploads = real_uploads.canonicalize().expect("canonical uploads");
        let handle = open_uploads_dir_handle(&canonical_uploads).expect("dir handle");
        // Swap the pathname: real dir aside, symlink to outside.
        let hidden = dir.path().join("uploads-hidden");
        std::fs::rename(&real_uploads, &hidden).expect("rename uploads aside");
        std::os::unix::fs::symlink(outside.path(), &real_uploads).expect("symlink swap");
        assert!(
            open_uploads_dir_handle(&real_uploads).is_err(),
            "symlinked uploads pathname refused as a dir handle"
        );
        let name = "web-pinned-test.txt";
        let mut file = create_staged_upload_file(&handle, &canonical_uploads, name, 0o600)
            .expect("pinned create");
        file.write_all(b"pinned-bytes").expect("write staged");
        drop(file);
        assert!(
            !outside.path().join(name).exists(),
            "staged file must not land in the symlink target"
        );
        assert_eq!(
            std::fs::read(hidden.join(name)).expect("staged in real dir"),
            b"pinned-bytes",
            "staged file lands in the pinned real directory"
        );
        assert!(
            !staged_upload_path_confined(&canonical_uploads, &real_uploads.join(name)),
            "pathname verify refuses the escaped reported path"
        );
        remove_staged_upload_file(&handle, &canonical_uploads, name);
        assert!(
            !hidden.join(name).exists(),
            "handle-relative cleanup removes the staged file despite the swap"
        );
    }

    /// Prune pinning (X11): the stale prune runs through the
    /// pinned uploads handle, so swapping the `uploads` pathname
    /// for a symlink after the handle opens cannot redirect the
    /// prune outside — the stale file in the real dir is pruned,
    /// the same-named stale file in the symlink target survives.
    #[cfg(unix)]
    #[test]
    fn prune_cannot_delete_outside_pinned_dir_when_uploads_path_swapped() {
        let dir = tempfile::tempdir().expect("tempdir");
        let outside = tempfile::tempdir().expect("outside tempdir");
        let real_uploads = dir.path().join("uploads");
        std::fs::create_dir_all(&real_uploads).expect("uploads dir");
        let stale_name = "web-0123456789abcdef-stale-old.txt";
        let real_stale = real_uploads.join(stale_name);
        let outside_stale = outside.path().join(stale_name);
        std::fs::write(&real_stale, b"real stale").expect("write real stale");
        std::fs::write(&outside_stale, b"outside stale").expect("write outside stale");
        // Backdate both files past the 7-day retention cutoff.
        let old_secs = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_secs() as i64
            - 8 * 24 * 60 * 60;
        for path in [&real_stale, &outside_stale] {
            let c_path =
                std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).expect("path cstr");
            let times = [
                libc::timespec {
                    tv_sec: old_secs,
                    tv_nsec: 0,
                },
                libc::timespec {
                    tv_sec: old_secs,
                    tv_nsec: 0,
                },
            ];
            let rc = unsafe { libc::utimensat(libc::AT_FDCWD, c_path.as_ptr(), times.as_ptr(), 0) };
            assert_eq!(rc, 0, "backdate {path:?}");
        }
        let canonical_uploads = real_uploads.canonicalize().expect("canonical uploads");
        let handle = open_uploads_dir_handle(&canonical_uploads).expect("dir handle");
        let hidden = dir.path().join("uploads-hidden");
        std::fs::rename(&real_uploads, &hidden).expect("rename uploads aside");
        std::os::unix::fs::symlink(outside.path(), &real_uploads).expect("symlink swap");
        prune_stale_chat_uploads(&handle, &canonical_uploads);
        assert!(
            !hidden.join(stale_name).exists(),
            "stale file in the pinned real dir is pruned"
        );
        assert!(
            outside_stale.exists(),
            "prune must never delete outside the pinned dir"
        );
    }

    /// Pinned publish (X11): staging and publishing a managed
    /// upload through the pinned parent handle cannot be
    /// redirected by swapping the parent pathname, and the
    /// no-overwrite publish refuses instead of replacing.
    #[cfg(unix)]
    #[test]
    fn pinned_publish_cannot_escape_when_parent_path_swapped() {
        use std::io::Write as _;
        let dir = tempfile::tempdir().expect("tempdir");
        let outside = tempfile::tempdir().expect("outside tempdir");
        let parent = dir.path().join("parent");
        std::fs::create_dir_all(&parent).expect("parent dir");
        let canonical_parent = parent.canonicalize().expect("canonical parent");
        let handle = open_uploads_dir_handle(&canonical_parent).expect("dir handle");
        let temp_name = ".final.txt.tmp-pinned-test";
        let mut staged =
            create_staged_upload_file(&handle, &canonical_parent, temp_name, 0o600).expect("stage");
        staged.write_all(b"pinned-bytes").expect("write staged");
        drop(staged);
        let hidden = dir.path().join("parent-hidden");
        std::fs::rename(&parent, &hidden).expect("rename parent aside");
        std::os::unix::fs::symlink(outside.path(), &parent).expect("symlink swap");
        publish_staged_upload_file(
            &handle,
            &canonical_parent,
            temp_name,
            OsStr::new("final.txt"),
            true,
        )
        .expect("pinned publish");
        assert!(
            !outside.path().join("final.txt").exists(),
            "published file must not land in the symlink target"
        );
        assert_eq!(
            std::fs::read(hidden.join("final.txt")).expect("published in real dir"),
            b"pinned-bytes",
            "publish lands in the pinned real directory"
        );
        // No-overwrite publish over the just-published file refuses.
        let temp2 = ".final.txt.tmp-pinned-test-2";
        let mut staged2 = create_staged_upload_file(&handle, &canonical_parent, temp2, 0o600)
            .expect("stage second");
        staged2.write_all(b"second").expect("write second");
        drop(staged2);
        let refused = publish_staged_upload_file(
            &handle,
            &canonical_parent,
            temp2,
            OsStr::new("final.txt"),
            false,
        );
        assert_eq!(
            refused.unwrap_err().kind(),
            std::io::ErrorKind::AlreadyExists,
            "no-overwrite publish refuses to replace"
        );
        remove_staged_upload_file(&handle, &canonical_parent, temp2);
        assert_eq!(
            std::fs::read(hidden.join("final.txt")).expect("final unchanged"),
            b"pinned-bytes"
        );
    }

    /// JSON upload confinement (X11): a symlinked parent
    /// escaping the profile home is refused exactly as the chat
    /// multipart upload refuses it, and nothing is written at
    /// the outside target (nor via an absolute outside path).
    #[cfg(unix)]
    #[tokio::test]
    async fn json_upload_symlink_escape_refused_and_nothing_written_outside() {
        let dir = tempfile::tempdir().expect("tempdir");
        let outside = tempfile::tempdir().expect("outside tempdir");
        std::os::unix::fs::symlink(outside.path(), dir.path().join("link")).expect("symlink link");
        let state = test_state(dir.path());
        let encoded = BASE64.encode(b"evil-bytes");
        let resp = upload_file(
            State(state.clone()),
            uri("/api/files/upload"),
            Json(json!({
                "path": "link/evil.txt",
                "data_url": format!("data:text/plain;base64,{encoded}"),
                "overwrite": true,
            })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN, "symlink escape");
        let _ = body_json(resp).await;
        assert!(
            !outside.path().join("evil.txt").exists(),
            "nothing may be written outside the profile home"
        );
        let resp = upload_file(
            State(state),
            uri("/api/files/upload"),
            Json(json!({
                "path": outside.path().join("evil2.txt").display().to_string(),
                "data_url": format!("data:text/plain;base64,{encoded}"),
                "overwrite": true,
            })),
        )
        .await;
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "absolute outside path"
        );
        assert!(!outside.path().join("evil2.txt").exists());
    }

    /// Streamed upload confinement (X11): the multipart stream
    /// endpoint stages through the same pinned helper, so a
    /// symlinked parent escaping the home is refused and the
    /// outside target stays untouched.
    #[cfg(unix)]
    #[tokio::test]
    async fn streamed_upload_symlink_escape_refused_and_nothing_written_outside() {
        let dir = tempfile::tempdir().expect("tempdir");
        let outside = tempfile::tempdir().expect("outside tempdir");
        std::os::unix::fs::symlink(outside.path(), dir.path().join("link")).expect("symlink link");
        let state = test_state(dir.path());
        let addr = spawn_upload_server(state).await;
        let boundary = "----hermes-test-boundary";
        let body = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"path\"\r\n\r\nlink/evil.txt\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"evil.txt\"\r\n\
             Content-Type: text/plain\r\n\r\nevil-bytes\r\n--{boundary}--\r\n"
        );
        let client = reqwest::Client::new();
        let resp = client
            .post(format!("http://{addr}/api/files/upload-stream"))
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(body)
            .send()
            .await
            .expect("multipart post");
        assert_eq!(resp.status(), reqwest::StatusCode::FORBIDDEN);
        assert!(
            !outside.path().join("evil.txt").exists(),
            "streamed upload must never escape the profile home"
        );
    }

    async fn spawn_upload_server(state: DashboardState) -> std::net::SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback ephemeral");
        let addr = listener.local_addr().expect("addr");
        let app = routes().with_state(state);
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        addr
    }

    /// Regression (M8): a second `file` part is a named 400 and the
    /// staged first file is removed — no orphan remains in uploads.
    #[tokio::test]
    async fn chat_file_upload_second_file_refused_and_first_removed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let addr = spawn_upload_server(state).await;
        let client = reqwest::Client::new();
        let boundary = "----hermes-upload-boundary";
        let body = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"one.txt\"\r\n\
             Content-Type: text/plain\r\n\r\nfirst\r\n--{boundary}\r\n\
             Content-Disposition: form-data; name=\"file\"; filename=\"two.txt\"\r\n\
             Content-Type: text/plain\r\n\r\nsecond\r\n--{boundary}--\r\n"
        );
        let resp = client
            .post(format!("http://{addr}/api/chat/file-upload"))
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(body)
            .send()
            .await
            .expect("upload post");
        let status = resp.status();
        let payload: Value = resp.json().await.expect("json");
        assert_eq!(status, reqwest::StatusCode::BAD_REQUEST, "{payload}");
        let detail = payload["detail"].as_str().expect("named detail");
        assert!(detail.contains("exactly one file"), "{detail}");
        let uploads = dir.path().join(CHAT_UPLOAD_DIR);
        let leftovers: Vec<_> = std::fs::read_dir(&uploads).expect("uploads dir").collect();
        assert!(
            leftovers.is_empty(),
            "no staged orphan may remain after the refusal"
        );
    }

    /// Regression (M8): a symlinked staging dir resolving outside
    /// the profile home is refused (403) and nothing is staged at
    /// the outside target.
    #[cfg(unix)]
    #[tokio::test]
    async fn chat_file_upload_symlinked_uploads_escaping_home_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let outside = tempfile::tempdir().expect("outside tempdir");
        std::os::unix::fs::symlink(outside.path(), dir.path().join(CHAT_UPLOAD_DIR))
            .expect("symlink uploads");
        let state = test_state(dir.path());
        let addr = spawn_upload_server(state).await;
        let client = reqwest::Client::new();
        let boundary = "----hermes-upload-boundary";
        let body = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"x.txt\"\r\n\
             Content-Type: text/plain\r\n\r\nstaged-bytes\r\n--{boundary}--\r\n"
        );
        let resp = client
            .post(format!("http://{addr}/api/chat/file-upload"))
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(body)
            .send()
            .await
            .expect("upload post");
        let status = resp.status();
        let payload: Value = resp.json().await.expect("json");
        assert_eq!(status, reqwest::StatusCode::FORBIDDEN, "{payload}");
        let staged_outside: Vec<_> = std::fs::read_dir(outside.path())
            .expect("outside dir")
            .collect();
        assert!(
            staged_outside.is_empty(),
            "nothing may be staged outside the profile home"
        );
    }

    fn git_cli_available() -> bool {
        Command::new("git")
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    fn run_git(cwd: &StdPath, args: &[&str]) {
        let status = Command::new("git")
            .args(args)
            .current_dir(cwd)
            .stdin(Stdio::null())
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .status()
            .expect("spawn git");
        assert!(status.success(), "git {args:?} failed in {}", cwd.display());
    }

    #[tokio::test]
    async fn git_status_branches_stage_commit_and_log() {
        if !git_cli_available() {
            // Skipped with reason: no git binary on this host; the
            // missing-git path is covered by the 503 shape test below
            // only when git is absent, so nothing else to assert here.
            eprintln!("skip: git CLI not available");
            return;
        }
        // The commit handler runs git with this process's environment;
        // give it a deterministic identity for the roundtrip.
        // SAFETY: edition 2024 makes set_var unsafe; no other test in
        // this module reads these keys, and values are identical on
        // every call, so concurrent sets cannot race with reads here.
        unsafe {
            std::env::set_var("GIT_AUTHOR_NAME", "Test");
            std::env::set_var("GIT_AUTHOR_EMAIL", "test@example.com");
            std::env::set_var("GIT_COMMITTER_NAME", "Test");
            std::env::set_var("GIT_COMMITTER_EMAIL", "test@example.com");
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let repo = dir.path().join("repo");
        std::fs::create_dir_all(&repo).expect("mkdir repo");
        run_git(&repo, &["init", "-b", "main"]);
        std::fs::write(repo.join("a.txt"), b"one\n").expect("write a");
        run_git(&repo, &["add", "a.txt"]);
        run_git(&repo, &["commit", "-m", "initial"]);
        std::fs::write(repo.join("a.txt"), b"one\ntwo\n").expect("modify a");
        std::fs::write(repo.join("new.txt"), b"fresh\nline2\n").expect("write new");
        let state = test_state(dir.path());
        let path_q = enc(&repo);
        // status: one unstaged modification + one untracked file
        let status = body_json(
            git_status(
                State(state.clone()),
                uri(&format!("/api/git/status?path={path_q}")),
            )
            .await,
        )
        .await;
        assert_eq!(status["branch"], "main", "status: {status}");
        assert_eq!(status["detached"], false);
        assert_eq!(status["changed"], 2, "status: {status}");
        assert_eq!(status["untracked"], 1, "status: {status}");
        // Python `_classify` counts untracked files as unstaged too.
        assert_eq!(status["unstaged"], 2, "status: {status}");
        // branches: main checked out and default
        let branches = body_json(
            git_branches(
                State(state.clone()),
                uri(&format!("/api/git/branches?path={path_q}")),
            )
            .await,
        )
        .await;
        let rows = branches["branches"].as_array().expect("branches");
        assert_eq!(rows.len(), 1, "branches: {branches}");
        assert_eq!(rows[0]["name"], "main");
        assert_eq!(rows[0]["checkedOut"], true);
        assert_eq!(rows[0]["isDefault"], true);
        // review/list uncommitted shows both files, new.txt with added=2
        let review = body_json(
            git_review_list(
                State(state.clone()),
                uri(&format!("/api/git/review/list?path={path_q}")),
            )
            .await,
        )
        .await;
        let rows = review["files"].as_array().expect("files");
        assert_eq!(rows.len(), 2, "review: {review}");
        // file-diff on the untracked file is an all-add diff
        let diff = body_json(
            git_file_diff(
                State(state.clone()),
                uri(&format!("/api/git/file-diff?path={path_q}&file=new.txt")),
            )
            .await,
        )
        .await;
        assert!(
            diff["diff"].as_str().expect("diff").contains("+fresh"),
            "file-diff: {diff}"
        );
        // diff traversal outside the repo is refused
        let resp = git_file_diff(
            State(state.clone()),
            uri(&format!(
                "/api/git/file-diff?path={path_q}&file=..%2Fsecret"
            )),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        // rev-parse: HEAD resolves; option-like refs refused without panic
        let sha = body_json(
            git_rev_parse(
                State(state.clone()),
                uri(&format!("/api/git/review/rev-parse?path={path_q}")),
            )
            .await,
        )
        .await;
        let sha_text = sha["sha"].as_str().expect("sha");
        assert_eq!(sha_text.len(), 40, "sha: {sha}");
        let resp = git_rev_parse(
            State(state.clone()),
            uri(&format!(
                "/api/git/review/rev-parse?path={path_q}&ref=--upload-pack%3Dx"
            )),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        // stage only new.txt, then commit everything via the endpoint
        let staged = git_stage(
            State(state.clone()),
            uri("/api/git/review/stage"),
            Json(json!({ "path": path_q, "file": "new.txt" })),
        )
        .await;
        assert_eq!(body_json(staged).await["ok"], true);
        let status = body_json(
            git_status(
                State(state.clone()),
                uri(&format!("/api/git/status?path={path_q}")),
            )
            .await,
        )
        .await;
        assert_eq!(status["staged"], 1, "after stage: {status}");
        let committed = git_commit(
            State(state.clone()),
            uri("/api/git/review/commit"),
            Json(json!({ "path": path_q, "message": "second", "push": false })),
        )
        .await;
        assert_eq!(body_json(committed).await["ok"], true);
        // Python `review_commit` stages everything only when nothing is
        // staged; the unstaged a.txt edit survives this commit.
        let status = body_json(
            git_status(
                State(state.clone()),
                uri(&format!("/api/git/status?path={path_q}")),
            )
            .await,
        )
        .await;
        assert_eq!(status["changed"], 1, "after first commit: {status}");
        let committed = git_commit(
            State(state.clone()),
            uri("/api/git/review/commit"),
            Json(json!({ "path": path_q, "message": "third", "push": false })),
        )
        .await;
        assert_eq!(body_json(committed).await["ok"], true);
        let status = body_json(
            git_status(
                State(state.clone()),
                uri(&format!("/api/git/status?path={path_q}")),
            )
            .await,
        )
        .await;
        assert_eq!(status["changed"], 0, "after second commit: {status}");
        // log endpoint lists both commits, newest first
        let log = body_json(
            git_log(
                State(state.clone()),
                uri(&format!("/api/git/log?path={path_q}&limit=5")),
            )
            .await,
        )
        .await;
        let commits = log["commits"].as_array().expect("commits");
        assert_eq!(commits.len(), 3, "log: {log}");
        assert_eq!(commits[0]["message"], "third");
        assert_eq!(commits[1]["message"], "second");
        // non-repo dir degrades to JSON null status
        let plain =
            body_json(git_status(State(state.clone()), uri("/api/git/status?path=.")).await).await;
        assert_eq!(plain, Value::Null);
    }

    #[tokio::test]
    async fn git_discovery_stops_at_profile_root() {
        if !git_cli_available() {
            eprintln!("skip: git CLI not available");
            return;
        }
        let parent = tempfile::tempdir().expect("parent tempdir");
        run_git(parent.path(), &["init", "-b", "parent-main"]);
        std::fs::write(parent.path().join("parent.txt"), b"parent\n").expect("write parent");
        run_git(parent.path(), &["add", "parent.txt"]);
        run_git(parent.path(), &["commit", "-m", "parent initial"]);

        let profile_root = parent.path().join("profile");
        let plain = profile_root.join("plain");
        std::fs::create_dir_all(&plain).expect("mkdir plain");
        std::fs::write(plain.join("note.txt"), b"note\n").expect("write note");

        let state = test_state(&profile_root);

        // fs_default_cwd must not pick up parent's branch.
        let default_cwd =
            body_json(fs_default_cwd(State(state.clone()), uri("/api/fs/default-cwd")).await).await;
        assert_eq!(
            default_cwd["branch"], "",
            "fs_default_cwd leaked parent repo branch: {default_cwd}"
        );

        // Read routes must treat profile_root and its non-repo child as non-repos.
        for path in [enc(&profile_root), enc(&plain)] {
            let status = body_json(
                git_status(
                    State(state.clone()),
                    uri(&format!("/api/git/status?path={path}")),
                )
                .await,
            )
            .await;
            assert_eq!(status, Value::Null, "status leaked parent repo: {status}");

            let branches = body_json(
                git_branches(
                    State(state.clone()),
                    uri(&format!("/api/git/branches?path={path}")),
                )
                .await,
            )
            .await;
            assert_eq!(
                branches["branches"].as_array().expect("branches").len(),
                0,
                "branches leaked parent repo: {branches}"
            );

            let log = body_json(
                git_log(
                    State(state.clone()),
                    uri(&format!("/api/git/log?path={path}&limit=5")),
                )
                .await,
            )
            .await;
            assert_eq!(
                log["commits"].as_array().expect("commits").len(),
                0,
                "log leaked parent repo: {log}"
            );
        }

        // Write/branch routes must not operate on the parent repo.
        let stage_resp = git_stage(
            State(state.clone()),
            uri("/api/git/review/stage"),
            Json(json!({ "path": enc(&plain), "file": "note.txt" })),
        )
        .await;
        assert_eq!(
            stage_resp.status(),
            StatusCode::BAD_REQUEST,
            "stage must not touch parent repo"
        );
        let switch_resp = git_branch_switch(
            State(state.clone()),
            uri("/api/git/branch/switch"),
            Json(json!({ "path": enc(&profile_root), "branch": "parent-main" })),
        )
        .await;
        assert_eq!(
            switch_resp.status(),
            StatusCode::BAD_REQUEST,
            "branch switch must not touch parent repo"
        );

        // A git repo *inside* profile_root must still work normally.
        let inner = profile_root.join("inner");
        std::fs::create_dir_all(&inner).expect("mkdir inner");
        run_git(&inner, &["init", "-b", "inner-main"]);
        std::fs::write(inner.join("inner.txt"), b"inner\n").expect("write inner");
        run_git(&inner, &["add", "inner.txt"]);
        run_git(&inner, &["commit", "-m", "inner initial"]);

        let inner_status = body_json(
            git_status(
                State(state.clone()),
                uri(&format!("/api/git/status?path={}", enc(&inner))),
            )
            .await,
        )
        .await;
        assert_eq!(
            inner_status["branch"], "inner-main",
            "inner repo status failed: {inner_status}"
        );

        // A git repo *at* profile_root itself (even beneath a parent repo) must still work.
        let nested_root = parent.path().join("nested_profile");
        std::fs::create_dir_all(&nested_root).expect("mkdir nested_root");
        run_git(&nested_root, &["init", "-b", "root-main"]);
        std::fs::write(nested_root.join("r.txt"), b"r\n").expect("write r");
        run_git(&nested_root, &["add", "r.txt"]);
        run_git(&nested_root, &["commit", "-m", "root initial"]);
        let nested_state = test_state(&nested_root);
        let nested_default = body_json(
            fs_default_cwd(State(nested_state.clone()), uri("/api/fs/default-cwd")).await,
        )
        .await;
        assert_eq!(
            nested_default["branch"], "root-main",
            "profile root repo should still work: {nested_default}"
        );
        let nested_status =
            body_json(git_status(State(nested_state), uri("/api/git/status?path=.")).await).await;
        assert_eq!(
            nested_status["branch"], "root-main",
            "profile root status should still work: {nested_status}"
        );
    }

    #[test]
    fn apply_git_ceiling_sets_parent_and_clears_at_fs_root() {
        use std::ffi::OsStr;

        let mut cmd = Command::new("true");
        apply_git_ceiling(&mut cmd, StdPath::new("/tmp/parent/profile"));
        let env_val = cmd
            .get_envs()
            .find(|(k, _)| *k == OsStr::new("GIT_CEILING_DIRECTORIES"))
            .and_then(|(_, v)| v);
        assert_eq!(env_val, Some(OsStr::new("/tmp/parent")));

        let mut root_cmd = Command::new("true");
        root_cmd.env("GIT_CEILING_DIRECTORIES", "/should/be/removed");
        apply_git_ceiling(&mut root_cmd, StdPath::new("/"));
        let removed_val = root_cmd
            .get_envs()
            .find(|(k, _)| *k == OsStr::new("GIT_CEILING_DIRECTORIES"))
            .map(|(_, v)| v);
        assert_eq!(removed_val, Some(None));
    }

    #[tokio::test]
    async fn malformed_inputs_never_panic() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        // missing params everywhere
        for resp in [
            read_file(State(state.clone()), uri("/api/files/read")).await,
            download_file(State(state.clone()), uri("/api/files/download")).await,
            fs_read_text(State(state.clone()), uri("/api/fs/read-text")).await,
            fs_stat(State(state.clone()), uri("/api/fs/stat")).await,
            git_review_diff(State(state.clone()), uri("/api/git/review/diff")).await,
            get_logs(State(state.clone()), uri("/api/logs?lines=-5")).await,
        ] {
            let _ = resp.status(); // any structured response, no panic
        }
        // garbage bodies via direct handlers
        let resp = upload_file(
            State(state.clone()),
            uri("/api/files/upload"),
            Json(json!({ "path": 42, "data_url": true })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let resp = fs_rename(
            State(state.clone()),
            uri("/api/fs/rename"),
            Json(json!({ "path": "x" })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let resp = git_branch_switch(
            State(state.clone()),
            uri("/api/git/branch/switch"),
            Json(json!({ "path": ".", "branch": "!!!" })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        // 501 stubs are structured
        let resp = media_proxy_not_implemented().await;
        assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
        let body = body_json(resp).await;
        assert_eq!(body["error"], "not_implemented");
    }

    #[tokio::test]
    async fn json_and_multipart_upload_publish_new_files_and_conflict_without_overwrite() {
        use axum::extract::FromRequest as _;
        let dir = tempfile::tempdir().unwrap();
        let state = test_state(dir.path());
        let upload = |path: &str, payload: &str| {
            json!({
                "path": path,
                "data_url": format!("data:text/plain;base64,{}", BASE64.encode(payload)),
                "overwrite": false,
            })
        };
        let json_upload = upload_file(
            State(state.clone()),
            uri("/api/files/upload"),
            Json(upload("nested/json.txt", "json")),
        )
        .await;
        assert_eq!(json_upload.status(), StatusCode::OK);
        let json_retry = upload_file(
            State(state.clone()),
            uri("/api/files/upload"),
            Json(upload("nested/json.txt", "new")),
        )
        .await;
        assert_eq!(json_retry.status(), StatusCode::CONFLICT);
        assert_eq!(
            std::fs::read(dir.path().join("nested/json.txt")).unwrap(),
            b"json"
        );

        for (bytes, expected_status) in [
            ("multipart", StatusCode::OK),
            ("replacement", StatusCode::CONFLICT),
        ] {
            let data = format!(
                "--upload-boundary\r\nContent-Disposition: form-data; name=\"path\"\r\n\r\nnested/multipart.txt\r\n\
                 --upload-boundary\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\nfalse\r\n\
                 --upload-boundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\"payload.txt\"\r\n\r\n{bytes}\r\n--upload-boundary--\r\n"
            );
            let request = axum::http::Request::builder()
                .header(
                    "content-type",
                    "multipart/form-data; boundary=upload-boundary",
                )
                .body(axum::body::Body::from(data))
                .unwrap();
            let multipart = Multipart::from_request(request, &state)
                .await
                .expect("multipart");
            assert_eq!(
                upload_stream(State(state.clone()), multipart)
                    .await
                    .status(),
                expected_status
            );
        }
        assert_eq!(
            std::fs::read(dir.path().join("nested/multipart.txt")).unwrap(),
            b"multipart"
        );
    }

    #[test]
    #[cfg(windows)]
    fn windows_upload_pins_parent_names_until_publication() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let ancestor = root.join("ancestor");
        let parent = ancestor.join("parent");
        std::fs::create_dir_all(&parent).unwrap();
        let moved = root.join("moved");
        let handle = open_pinned_upload_parent(&root, &parent, None, |_| {}).unwrap();

        assert!(std::fs::rename(&ancestor, &moved).is_err());
        assert!(parent.exists());
        drop(handle);
        std::fs::rename(&ancestor, &moved).unwrap();
        assert!(moved.join("parent").is_dir());
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn upload_can_walk_an_ancestor_with_search_only_permissions() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let ancestor = root.join("search-only");
        let parent = ancestor.join("child");
        std::fs::create_dir_all(&parent).unwrap();
        std::fs::set_permissions(&ancestor, std::fs::Permissions::from_mode(0o100)).unwrap();
        let target = parent.join("upload.txt");

        let result = pinned_atomic_write(&root, &target, b"payload", true, true);
        std::fs::set_permissions(&ancestor, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(result.is_ok());
        assert_eq!(std::fs::read(&target).unwrap(), b"payload");
    }

    #[test]
    #[cfg(unix)]
    fn upload_parent_walk_pins_ancestor_before_creating_descendants() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let ancestor = root.join("ancestor");
        let moved = root.join("moved");
        let parent = ancestor.join("new/nested");
        std::fs::create_dir(&ancestor).unwrap();
        let handle = open_pinned_upload_parent(&root, &parent, Some(0o700), |opened| {
            if opened == ancestor {
                std::fs::rename(&ancestor, &moved).unwrap();
                std::os::unix::fs::symlink(outside.path(), &ancestor).unwrap();
            }
        })
        .expect("walk original anchored directory");
        assert!(!pinned_parent_matches(&handle, &parent));
        assert!(!outside.path().join("new").exists());
        assert!(moved.join("new/nested").is_dir());
    }

    #[test]
    #[cfg(unix)]
    fn publish_conflict_after_staging_preserves_racing_writer() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let target = root.join("race.txt");
        let refusal = pinned_atomic_write_inner(
            &root,
            &target,
            b"staged",
            false,
            true,
            || std::fs::write(&target, b"racing writer").unwrap(),
            || panic!("conflict must not publish"),
        )
        .expect_err("no-overwrite at publish time");
        assert_eq!(refusal.status(), StatusCode::CONFLICT);
        assert_eq!(std::fs::read(&target).unwrap(), b"racing writer");
        assert_eq!(std::fs::read_dir(&root).unwrap().count(), 1);
    }

    #[test]
    #[cfg(unix)]
    fn upload_parent_replacement_after_staging_or_publish_is_refused_without_data_loss() {
        for swap_after_publish in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path().canonicalize().unwrap();
            let parent = root.join("parent");
            let hidden = root.join("original_parent");
            let target = parent.join("file.txt");
            std::fs::create_dir(&parent).unwrap();
            std::fs::write(&target, b"original").unwrap();
            let swap = || {
                std::fs::rename(&parent, &hidden).unwrap();
                std::fs::create_dir(&parent).unwrap();
                std::fs::write(&target, b"unrelated").unwrap();
            };
            let refusal = pinned_atomic_write_inner(
                &root,
                &target,
                b"replaced",
                true,
                true,
                || {
                    if !swap_after_publish {
                        swap()
                    }
                },
                || {
                    if swap_after_publish {
                        swap()
                    }
                },
            )
            .expect_err("replacement directory must not be reported");
            assert_eq!(refusal.status(), StatusCode::FORBIDDEN);
            assert_eq!(std::fs::read(&target).unwrap(), b"unrelated");
            let expected = if swap_after_publish {
                &b"replaced"[..]
            } else {
                &b"original"[..]
            };
            assert_eq!(std::fs::read(hidden.join("file.txt")).unwrap(), expected);
            assert_eq!(std::fs::read_dir(&hidden).unwrap().count(), 1);
        }
    }

    async fn upload_fixture_multipart(state: &DashboardState, path: Option<&str>) -> Multipart {
        use axum::extract::FromRequest as _;

        let boundary = "upload-boundary";
        let fields = path.map_or_else(String::new, |path| {
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"path\"\r\n\r\n{path}\r\n"
            )
        });
        let body = format!(
            "{fields}--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"report.txt\"\r\n\r\nfixture\r\n--{boundary}--\r\n"
        );
        let request = axum::http::Request::builder()
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(axum::body::Body::from(body))
            .unwrap();
        Multipart::from_request(request, state).await.unwrap()
    }

    #[tokio::test]
    async fn chat_upload_prunes_only_its_reserved_staging_directory() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().canonicalize().unwrap();
        let state = test_state(&home);
        let user_file = "uploads/web-0123456789abcdef-report.txt";
        let old_chat_file = home.join("uploads/web-fedcba9876543210-old.txt");
        let upload = upload_fixture_multipart(&state, Some(user_file)).await;
        assert_eq!(
            upload_stream(State(state.clone()), upload).await.status(),
            StatusCode::OK
        );
        std::fs::write(&old_chat_file, b"base upload").unwrap();

        let stale =
            std::time::SystemTime::now() - Duration::from_secs(CHAT_UPLOAD_RETENTION_SECS + 60);
        let age_file = |path: &Path| {
            std::fs::OpenOptions::new()
                .write(true)
                .open(path)
                .unwrap()
                .set_modified(stale)
                .unwrap();
        };
        age_file(&home.join(user_file));
        age_file(&old_chat_file);

        let chat_uri = "/api/chat/file-upload";
        let upload = upload_fixture_multipart(&state, None).await;
        let response = chat_file_upload(State(state.clone()), uri(chat_uri), upload).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = body_json(response).await;
        assert_eq!(std::fs::read(home.join(user_file)).unwrap(), b"fixture");
        assert_eq!(std::fs::read(&old_chat_file).unwrap(), b"base upload");
        let staged = Path::new(body["path"].as_str().unwrap());
        let reserved = home.join(CHAT_UPLOAD_DIR);
        assert_eq!(staged.parent(), Some(reserved.as_path()));

        let download = download_file(
            State(state.clone()),
            uri(&format!("/api/files/download?path={}", enc(staged))),
        )
        .await;
        assert_eq!(download.status(), StatusCode::OK);
        assert_eq!(
            axum::body::to_bytes(download.into_body(), 32)
                .await
                .unwrap(),
            &b"fixture"[..]
        );

        let protected = format!("{CHAT_UPLOAD_DIR}/web-0123456789abcdef-other.txt");
        let upload = upload_fixture_multipart(&state, Some(&protected)).await;
        assert_eq!(
            upload_stream(State(state.clone()), upload).await.status(),
            StatusCode::FORBIDDEN
        );
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&reserved, home.join("staging-alias")).unwrap();
            let upload = upload_fixture_multipart(
                &state,
                Some("staging-alias/web-0123456789abcdef-other.txt"),
            )
            .await;
            assert_eq!(
                upload_stream(State(state.clone()), upload).await.status(),
                StatusCode::FORBIDDEN
            );
        }

        age_file(staged);
        let upload = upload_fixture_multipart(&state, None).await;
        assert_eq!(
            chat_file_upload(State(state), uri(chat_uri), upload)
                .await
                .status(),
            StatusCode::OK
        );
        assert!(!staged.exists());
        assert_eq!(std::fs::read(home.join(user_file)).unwrap(), b"fixture");
        assert_eq!(std::fs::read(old_chat_file).unwrap(), b"base upload");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn chat_upload_refuses_staging_symlink_into_managed_files() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let uploads = home.join("uploads");
        std::fs::create_dir(&uploads).unwrap();
        std::os::unix::fs::symlink(&uploads, home.join(CHAT_UPLOAD_DIR)).unwrap();
        let state = test_state(home);
        let upload = upload_fixture_multipart(&state, None).await;

        let response = chat_file_upload(State(state), uri("/api/chat/file-upload"), upload).await;
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        assert_eq!(std::fs::read_dir(uploads).unwrap().count(), 0);
    }

    #[test]
    fn stale_chat_upload_prune_requires_a_generated_filename() {
        let dir = tempfile::tempdir().unwrap();
        let uploads = dir.path().canonicalize().unwrap();
        let dir_handle = open_uploads_dir_handle(&uploads).unwrap();
        let stale =
            std::time::SystemTime::now() - Duration::from_secs(CHAT_UPLOAD_RETENTION_SECS + 60);
        // A sanitized leaf can have trailing punctuation at the cap.
        let capped_leaf = format!("{}-", "a".repeat(119));
        let staged = [
            "web-0123456789abcdef-report.txt".to_owned(),
            format!("web-0123456789abcdef-{capped_leaf}"),
            ChatUploadName::generate("new chat upload.txt"),
        ];
        let saved = [
            "web-report.txt",
            "web-0123456789abcde-short-nonce.txt",
            "web-0123456789abcdeF-uppercase-nonce.txt",
            "web-0123456789abcdeg-invalid-nonce.txt",
            "web-0123456789abcdef-report with spaces.txt",
            "web-0123456789abcdef-",
        ];
        for name in staged.iter().map(String::as_str).chain(saved) {
            let path = uploads.join(name);
            std::fs::write(&path, b"fixture").unwrap();
            std::fs::OpenOptions::new()
                .write(true)
                .open(path)
                .unwrap()
                .set_modified(stale)
                .unwrap();
        }
        prune_stale_chat_uploads(&dir_handle, &uploads);
        for name in staged {
            assert!(!uploads.join(&name).exists(), "stale chat upload: {name}");
        }
        for name in saved {
            assert_eq!(std::fs::read(uploads.join(name)).unwrap(), b"fixture");
        }
    }

    #[test]
    #[cfg(unix)]
    fn repeated_pruning_on_the_same_handle_can_find_new_stale_files() {
        let dir = tempfile::tempdir().unwrap();
        let dir_handle = open_uploads_dir_handle(dir.path()).unwrap();
        let stale =
            std::time::SystemTime::now() - Duration::from_secs(CHAT_UPLOAD_RETENTION_SECS + 60);
        for name in [
            "web-0123456789abcdef-before.txt",
            "web-0123456789abcdef-after.txt",
        ] {
            let path = dir.path().join(name);
            std::fs::File::create(&path)
                .unwrap()
                .set_modified(stale)
                .unwrap();
            prune_stale_chat_uploads(&dir_handle, dir.path());
            assert!(!path.exists());
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn fs_write_text_through_symlink_preserves_non_utf8_target_name() {
        use std::os::unix::ffi::OsStrExt as _;
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join(OsStr::from_bytes(b"report-\xff.txt"));
        let link = dir.path().join("report.txt");
        std::fs::write(&target, b"before").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let response = fs_write_text(
            State(test_state(dir.path())),
            uri("/api/fs/write-text"),
            Json(json!({"path": "report.txt", "content": "updated"})),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(std::fs::read(&target).unwrap(), b"updated");
        assert_eq!(std::fs::read_link(&link).unwrap(), target);
    }

    #[tokio::test]
    #[cfg(unix)]
    async fn fs_write_text_preserves_existing_private_mode() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("private.txt");
        std::fs::write(&path, b"before").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        let response = fs_write_text(
            State(test_state(dir.path())),
            uri("/api/fs/write-text"),
            Json(json!({"path": "private.txt", "content": "after"})),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(std::fs::read(&path).unwrap(), b"after");
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    #[tokio::test]
    async fn file_browser_hides_restore_partials_at_every_depth() {
        let dir = tempfile::tempdir().unwrap();
        let state = test_state(dir.path());
        let profile = dir.path().join("profiles/work");
        std::fs::create_dir_all(profile.join(".hermes-partial-dir")).unwrap();
        std::fs::write(profile.join(".hermes-partial-file"), b"fixture").unwrap();
        std::fs::write(profile.join(".hermes-partial-dir/member"), b"fixture").unwrap();
        std::fs::write(profile.join("notes.partial-1-2.md"), b"ordinary file").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(".hermes-partial-file", profile.join("alias")).unwrap();

        let listed =
            body_json(list_files(State(state.clone()), uri("/api/files?path=profiles/work")).await)
                .await;
        let entries = listed["entries"].as_array().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0]["name"], "notes.partial-1-2.md");
        let listed = list_files(
            State(state.clone()),
            uri("/api/files?path=profiles/work/.hermes-partial-dir"),
        )
        .await;
        assert_eq!(listed.status(), StatusCode::FORBIDDEN);

        for path in [
            "profiles/work/.hermes-partial-file",
            "profiles/work/.hermes-partial-dir/member",
            #[cfg(unix)]
            "profiles/work/alias",
        ] {
            let read = read_file(
                State(state.clone()),
                uri(&format!("/api/files/read?path={path}")),
            )
            .await;
            let download = download_file(
                State(state.clone()),
                uri(&format!("/api/files/download?path={path}")),
            )
            .await;
            let write = fs_write_text(
                State(state.clone()),
                uri("/api/fs/write-text"),
                Json(json!({"path": path, "content": "replacement"})),
            )
            .await;
            assert_eq!(read.status(), StatusCode::FORBIDDEN, "{path}");
            assert_eq!(download.status(), StatusCode::FORBIDDEN, "{path}");
            assert_eq!(write.status(), StatusCode::FORBIDDEN, "{path}");
        }
    }

    #[tokio::test]
    async fn file_browser_refuses_nested_profile_chat_upload_writes() {
        let dir = tempfile::tempdir().unwrap();
        let state = test_state(dir.path());
        let profile = dir.path().join("profiles/work");
        std::fs::create_dir_all(profile.join(CHAT_UPLOAD_DIR)).unwrap();
        let reserved = format!("profiles/work/{CHAT_UPLOAD_DIR}/pending.txt");
        let ordinary = "profiles/work/pending.txt";
        for (path, expected) in [
            (reserved.as_str(), StatusCode::FORBIDDEN),
            (ordinary, StatusCode::OK),
        ] {
            let response = fs_write_text(
                State(state.clone()),
                uri("/api/fs/write-text"),
                Json(json!({"path": path, "content": "fixture"})),
            )
            .await;
            assert_eq!(response.status(), expected, "{path}");
        }
        assert!(!dir.path().join(reserved).exists());
        assert!(dir.path().join(ordinary).is_file());
    }

    #[tokio::test]
    async fn file_browser_refuses_aux_recovery_artifacts_and_lock_file() {
        let dir = tempfile::tempdir().unwrap();
        let state = test_state(dir.path());
        for name in [
            "config.yaml.hermes-bak",
            "config.yaml.hermes-staged",
            "config.yaml.hermes-rollback",
            "config.yaml.lock",
            "aux-pair-generation.json",
        ] {
            std::fs::write(dir.path().join(name), b"fixture").unwrap();
            let response = read_file(
                State(state.clone()),
                uri(&format!("/api/files/read?path={name}")),
            )
            .await;
            assert_eq!(response.status(), StatusCode::FORBIDDEN, "{name}");
            let response = upload_file(
                State(state.clone()),
                uri("/api/files/upload"),
                Json(json!({"path": name, "data_url": "data:text/plain;base64,eA==", "overwrite": true})),
            ).await;
            assert_eq!(response.status(), StatusCode::FORBIDDEN, "{name}");
            assert_eq!(std::fs::read(dir.path().join(name)).unwrap(), b"fixture");
        }
    }

    #[test]
    #[cfg(unix)]
    fn pinned_atomic_write_refuses_no_overwrite_and_intermediate_symlink_before_mkdir() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = std::fs::canonicalize(dir.path()).expect("canon root");
        let outside = tempfile::tempdir().expect("outside");
        let target_existing = root.join("existing.txt");
        pinned_atomic_write(&root, &target_existing, b"first", false, true).expect("first write");
        let err = pinned_atomic_write(&root, &target_existing, b"second", false, true)
            .expect_err("no-overwrite must refuse 409");
        assert_eq!(err.into_response().status(), StatusCode::CONFLICT);
        assert_eq!(
            std::fs::read(&target_existing).expect("original preserved"),
            b"first"
        );

        std::os::unix::fs::symlink(outside.path(), root.join("escape")).expect("symlink parent");
        let escaped_target = root.join("escape/nested/pwn.txt");
        let err = pinned_atomic_write(&root, &escaped_target, b"evil", true, true)
            .expect_err("intermediate symlink refused before mkdir");
        assert_eq!(err.into_response().status(), StatusCode::FORBIDDEN);
        assert!(
            !outside.path().join("nested").exists(),
            "must not create directory through intermediate symlink"
        );
    }
}
