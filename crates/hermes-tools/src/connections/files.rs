//! Hosted connector file inputs and outputs (plan 08 C4b).
//!
//! Ports upstream `tools/connectors/gateway/files.py`: the model
//! passes a local path wherever a tool schema marks a
//! `file_uploadable` input; before execute the path is read under
//! the turn workspace through the image-input confinement, staged
//! through the gateway (`POST /v1/connectors/files/upload`) and
//! PUT to the presigned storage URL with no connector bearer; the
//! gateway descriptor replaces the path. Files a tool returns
//! (`{name, mimetype, url}`) are downloaded at once, bounded, into
//! the connector downloads folder and presented as
//! `{name, mimetype, path}`. Presigned URLs, upload headers and
//! storage keys never reach result text or errors.

use std::collections::HashMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;

use serde_json::{Value, json};
use tokio::io::AsyncReadExt;

use super::gateway::{ConnectorGateway, FileStagingConfig};
use crate::url_guard::DnsResolver;

/// Gateway cap on a staged file's declared size (upstream
/// `CONNECTOR_FILE_MAX_BYTES`).
pub(crate) const FILE_MAX_BYTES: usize = 20 * 1024 * 1024;
/// Cap on one downloaded output file (upstream
/// `DOWNLOAD_MAX_BYTES`).
pub(crate) const DOWNLOAD_MAX_BYTES: usize = 50 * 1024 * 1024;

/// Failure families for the file-input codes (upstream
/// `FILE_ERROR_FAMILIES` in `gateway/wire.py`).
fn file_error_family(code: &str) -> &'static str {
    match code {
        "FILE_NOT_ALLOWED" | "FILE_NOT_FOUND" | "FILE_TOO_LARGE" | "TOOL_NOT_ALLOWED" => "product",
        _ => "backend",
    }
}

/// A file input refused before the call reached execute; nothing
/// ran (upstream `FileInputError`). Renders as the call's error
/// entry: `{code, message, family}` plus an optional hint.
#[derive(Debug)]
pub(crate) struct FileInputError {
    pub(crate) code: String,
    pub(crate) message: String,
    pub(crate) hint: Option<String>,
}

impl FileInputError {
    pub(crate) fn new(code: &str, message: String) -> Self {
        Self {
            code: code.to_string(),
            message,
            hint: None,
        }
    }

    pub(crate) fn with_hint(code: &str, message: String, hint: &str) -> Self {
        Self {
            code: code.to_string(),
            message,
            hint: Some(hint.to_string()),
        }
    }

    /// The execute error payload this refusal renders as.
    pub(crate) fn payload(&self) -> Value {
        let mut payload = serde_json::json!({
            "code": self.code,
            "message": self.message,
            "family": file_error_family(&self.code),
        });
        if let Some(hint) = &self.hint {
            payload["hint"] = serde_json::json!(hint);
        }
        payload
    }
}

impl std::fmt::Display for FileInputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for FileInputError {}

/// Whether `value` holds any string a file input could stage
/// (upstream `_has_text`): no text, nothing to stage.
pub(crate) fn has_text(value: &Value) -> bool {
    match value {
        Value::String(_) => true,
        Value::Object(map) => map.values().any(has_text),
        Value::Array(items) => items.iter().any(has_text),
        _ => false,
    }
}

/// Argument paths of every `file_uploadable` subschema, in schema
/// order (upstream `_file_paths`): properties extend the path,
/// `items` appends the `"*"` array segment, combinator branches
/// keep the path, and local `$ref`s resolve against the root
/// schema. Depth-bounded like upstream.
pub(crate) fn file_input_paths(schema: &Value) -> Vec<Vec<String>> {
    let mut out: Vec<Vec<String>> = Vec::new();
    collect_file_paths(schema, schema, &[], 0, &mut out);
    // Upstream dedupes while preserving order (`dict.fromkeys`).
    let mut seen: Vec<Vec<String>> = Vec::new();
    out.retain(|path| {
        if seen.contains(path) {
            false
        } else {
            seen.push(path.clone());
            true
        }
    });
    out
}

fn collect_file_paths(
    node: &Value,
    root: &Value,
    path: &[String],
    depth: usize,
    out: &mut Vec<Vec<String>>,
) {
    if depth > 32 {
        return;
    }
    if !node.is_object() {
        return;
    }
    let resolved = resolve_local_ref(node, root);
    let Some(map) = resolved.as_object() else {
        return;
    };
    if map.get("file_uploadable") == Some(&Value::Bool(true)) {
        out.push(path.to_vec());
        return;
    }
    for branch in ["anyOf", "oneOf", "allOf"] {
        if let Some(options) = resolved.get(branch).and_then(Value::as_array) {
            for option in options {
                collect_file_paths(option, root, path, depth + 1, out);
            }
        }
    }
    if let Some(properties) = resolved.get("properties").and_then(Value::as_object) {
        for (key, child) in properties {
            let mut child_path = path.to_vec();
            child_path.push(key.clone());
            collect_file_paths(child, root, &child_path, depth + 1, out);
        }
    }
    if let Some(items) = resolved.get("items") {
        let mut child_path = path.to_vec();
        child_path.push("*".to_string());
        collect_file_paths(items, root, &child_path, depth + 1, out);
    }
}

/// Follow local `$ref` pointers (`#/…`) into `root`, at most 16
/// hops; unresolvable refs return the schema unchanged (mirrors
/// `crate::coerce`'s private helper, kept local to this module).
fn resolve_local_ref(schema: &Value, root: &Value) -> Value {
    let mut current = schema.clone();
    for _ in 0..16 {
        let Some(reference) = current.get("$ref").and_then(Value::as_str) else {
            break;
        };
        let Some(pointer) = reference.strip_prefix("#/") else {
            break;
        };
        let mut node = root.clone();
        let mut found = true;
        for part in pointer.split('/') {
            let key = part.replace("~1", "/").replace("~0", "~");
            match node.get(&key) {
                Some(next) => node = next.clone(),
                None => {
                    found = false;
                    break;
                }
            }
        }
        if !found {
            break;
        }
        current = node;
    }
    current
}

/// Replace each file-input path in `arguments` with its staged
/// descriptor (upstream `stage_inputs`, called from
/// `ConnectorGateway::execute` before the execute POST). Paths
/// that are missing or hold no path string stay unchanged; a
/// model-supplied storage descriptor at a file input is refused.
/// The same resolved file staged at a second slot reuses the
/// first descriptor — one stage POST and one PUT per object.
pub(crate) async fn stage_inputs(
    gateway: &ConnectorGateway,
    connector: &str,
    tool: &str,
    arguments: Value,
    config: &FileStagingConfig,
    paths: &[Vec<String>],
) -> Result<Value, FileInputError> {
    // Upstream stages for `plan.tool` — the tool part of the
    // composed name, without the conventional vendor prefix.
    let prefix = format!("{}_", connector.to_uppercase());
    let stage_tool = tool.strip_prefix(&prefix).unwrap_or(tool).to_string();
    let mut ctx = StageCtx {
        gateway,
        toolkit: connector.to_lowercase(),
        tool: stage_tool,
        workspace: &config.workspace,
        resolver: &config.resolver,
        staged: HashMap::new(),
    };
    // Two-phase like upstream's `_substitute` sweep: collect
    // every string leaf at a file-input path first (refusing
    // model-supplied descriptors), stage each object once, then
    // write the descriptors back at their locations.
    let mut targets: Vec<(Vec<Seg>, String)> = Vec::new();
    for path in paths {
        collect_leaves(&arguments, path, &mut Vec::new(), &mut targets)?;
    }
    if targets.is_empty() {
        return Ok(arguments);
    }
    let mut descriptors: Vec<Value> = Vec::with_capacity(targets.len());
    for (_, raw) in &targets {
        descriptors.push(ctx.stage_one(raw).await?);
    }
    let mut staged = arguments;
    for ((location, _), descriptor) in targets.iter().zip(descriptors) {
        set_at(&mut staged, location, descriptor);
    }
    Ok(staged)
}

/// One step from the arguments root to a file-input leaf.
#[derive(Clone)]
enum Seg {
    Key(String),
    Idx(usize),
}

/// Collect `(location, raw path)` for every string leaf at the
/// schema `path` (upstream `_substitute`'s walk): missing or
/// non-string leaves contribute nothing; a storage descriptor
/// object at a file input is refused.
fn collect_leaves(
    value: &Value,
    path: &[String],
    location: &mut Vec<Seg>,
    out: &mut Vec<(Vec<Seg>, String)>,
) -> Result<(), FileInputError> {
    if path.is_empty() {
        return match value {
            Value::String(raw) => {
                out.push((location.clone(), raw.clone()));
                Ok(())
            }
            Value::Object(map) if map.contains_key("s3key") => Err(FileInputError::with_hint(
                "FILE_NOT_ALLOWED",
                "File inputs take a local file path, not a storage descriptor.".to_string(),
                "Pass the path of the local file to send.",
            )),
            _ => Ok(()),
        };
    }
    let (head, rest) = path.split_first().expect("non-empty path");
    if head == "*" {
        if let Value::Array(items) = value {
            for (index, item) in items.iter().enumerate() {
                location.push(Seg::Idx(index));
                collect_leaves(item, rest, location, out)?;
                location.pop();
            }
        }
        return Ok(());
    }
    if let Value::Object(map) = value
        && let Some(child) = map.get(head)
    {
        location.push(Seg::Key(head.clone()));
        collect_leaves(child, rest, location, out)?;
        location.pop();
    }
    Ok(())
}

/// Write `descriptor` at `location` inside `value` (the write
/// half of upstream `_substitute`).
fn set_at(value: &mut Value, location: &[Seg], descriptor: Value) {
    if location.is_empty() {
        *value = descriptor;
        return;
    }
    match (&mut *value, &location[0]) {
        (Value::Object(map), Seg::Key(key)) => {
            if let Some(child) = map.get_mut(key) {
                set_at(child, &location[1..], descriptor);
            }
        }
        (Value::Array(items), Seg::Idx(index)) => {
            if let Some(child) = items.get_mut(*index) {
                set_at(child, &location[1..], descriptor);
            }
        }
        _ => {}
    }
}

/// One staging pass: the gateway, the wire identity of the tool
/// being staged for, the confinement root, and the per-pass
/// descriptor cache (one stage POST and one PUT per object).
struct StageCtx<'a> {
    gateway: &'a ConnectorGateway,
    toolkit: String,
    tool: String,
    workspace: &'a Path,
    resolver: &'a Option<Arc<DnsResolver>>,
    staged: HashMap<PathBuf, Value>,
}

impl StageCtx<'_> {
    /// Read, stage and PUT one model-supplied path, returning
    /// the gateway descriptor that replaces it (upstream
    /// `_stage_one`). A repeat of an already-staged object
    /// returns the cached descriptor without new traffic.
    async fn stage_one(&mut self, raw: &str) -> Result<Value, FileInputError> {
        let (resolved, _declared) = resolve_stage_file(self.workspace, raw).await?;
        if let Some(descriptor) = self.staged.get(&resolved) {
            return Ok(descriptor.clone());
        }
        let data = read_stage_bytes(&resolved, raw).await?;
        let filename = stage_filename(&resolved);
        let mimetype = mimetype_for(&filename);
        let staged = self
            .gateway
            .stage_file(
                &self.toolkit,
                &self.tool,
                &filename,
                mimetype,
                data.len() as u64,
            )
            .await
            .map_err(|error| {
                if error.code == "TOOL_NOT_ALLOWED" {
                    FileInputError::new("TOOL_NOT_ALLOWED", error.message)
                } else {
                    FileInputError::new(
                        "FILE_UPLOAD_FAILED",
                        format!(
                            "The tool gateway could not stage {filename}: {}",
                            error.message
                        ),
                    )
                }
            })?;
        self.gateway
            .put_file(
                &staged.upload_url,
                &staged.headers,
                &data,
                mimetype,
                self.resolver,
            )
            .await
            .map_err(|detail| {
                FileInputError::new(
                    "FILE_UPLOAD_FAILED",
                    format!("Uploading {filename} to storage failed: {detail}"),
                )
            })?;
        self.staged.insert(resolved, staged.descriptor.clone());
        Ok(staged.descriptor)
    }
}

fn not_allowed(raw: &str) -> FileInputError {
    FileInputError::with_hint(
        "FILE_NOT_ALLOWED",
        format!("{raw} may not leave this machine: the file-sending policy refuses it."),
        "Pass a file under the turn workspace.",
    )
}

fn not_found(raw: &str) -> FileInputError {
    FileInputError::with_hint(
        "FILE_NOT_FOUND",
        format!("{raw} is not a regular file on this machine."),
        "Pass the path of an existing file.",
    )
}

fn too_large(raw: &str, size: usize) -> FileInputError {
    FileInputError::new(
        "FILE_TOO_LARGE",
        format!(
            "{raw} is {} MiB; connector file inputs are limited to {} MiB.",
            size / (1024 * 1024),
            FILE_MAX_BYTES / (1024 * 1024)
        ),
    )
}

/// Resolve one model path to the regular file it may stage, or
/// the refusal upstream raises (upstream `_readable_file` plus
/// the size pre-check in `_read_bytes`): canonicalize under the
/// workspace root with the image-input confinement, require a
/// regular file inside it, and apply the 20 MiB cap. Returns the
/// resolved path and its declared size.
async fn resolve_stage_file(workspace: &Path, raw: &str) -> Result<(PathBuf, u64), FileInputError> {
    let root = tokio::fs::canonicalize(workspace)
        .await
        .map_err(|_| not_allowed(raw))?;
    let candidate = Path::new(raw);
    let absolute = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        root.join(candidate)
    };
    let resolved = tokio::fs::canonicalize(&absolute)
        .await
        .map_err(|_| not_found(raw))?;
    if !resolved.starts_with(&root) {
        return Err(not_allowed(raw));
    }
    let meta = tokio::fs::metadata(&resolved)
        .await
        .map_err(|_| not_found(raw))?;
    if !meta.is_file() {
        return Err(not_found(raw));
    }
    if meta.len() > FILE_MAX_BYTES as u64 {
        return Err(too_large(raw, meta.len() as usize));
    }
    if meta.len() == 0 {
        return Err(FileInputError::new(
            "FILE_NOT_FOUND",
            format!("{raw} is empty."),
        ));
    }
    Ok((resolved, meta.len()))
}

/// Read at most `FILE_MAX_BYTES + 1` bytes from the resolved
/// file so a file that grows between the metadata check and the
/// read still fails the cap (upstream `_read_bytes`).
async fn read_stage_bytes(resolved: &Path, raw: &str) -> Result<Vec<u8>, FileInputError> {
    let file = tokio::fs::File::open(resolved)
        .await
        .map_err(|_| not_found(raw))?;
    let mut data = Vec::new();
    file.take(FILE_MAX_BYTES.saturating_add(1) as u64)
        .read_to_end(&mut data)
        .await
        .map_err(|error| {
            FileInputError::new(
                "FILE_NOT_FOUND",
                format!("{raw} could not be read: {error}"),
            )
        })?;
    if data.len() > FILE_MAX_BYTES {
        return Err(too_large(raw, data.len()));
    }
    if data.is_empty() {
        return Err(FileInputError::new(
            "FILE_NOT_FOUND",
            format!("{raw} is empty."),
        ));
    }
    Ok(data)
}

/// The wire filename: the resolved file's base name, last 255
/// characters (upstream `Path.path.name[-255:]`).
fn stage_filename(resolved: &Path) -> String {
    let name = resolved
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let count = name.chars().count();
    if count <= 255 {
        name
    } else {
        name.chars().skip(count - 255).collect()
    }
}

/// MIME type by filename extension (upstream
/// `mimetypes.guess_type`); unknown suffixes stage as
/// `application/octet-stream`.
fn mimetype_for(filename: &str) -> &'static str {
    let ext = filename
        .rsplit('.')
        .next()
        .filter(|ext| !ext.is_empty() && ext.len() < filename.len())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "txt" => "text/plain",
        "md" => "text/markdown",
        "json" => "application/json",
        "csv" => "text/csv",
        "html" | "htm" => "text/html",
        "xml" => "text/xml",
        "pdf" => "application/pdf",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "svg" => "image/svg+xml",
        "zip" => "application/zip",
        "mp3" => "audio/mpeg",
        "mp4" => "video/mp4",
        "wav" => "audio/wav",
        "doc" => "application/msword",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "xls" => "application/vnd.ms-excel",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "ppt" => "application/vnd.ms-powerpoint",
        "pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        _ => "application/octet-stream",
    }
}

/// Replace every `{name, mimetype, url}` output file in `data`
/// with `{name, mimetype, path}` (upstream `save_outputs`): the
/// bytes download through the bounded, guarded storage path into
/// the connector downloads folder; a failed download records an
/// `error` instead. The URL and any `expiresAt` never survive.
pub(crate) async fn save_outputs(
    gateway: &ConnectorGateway,
    data: Value,
    config: &FileStagingConfig,
) -> Value {
    saved(gateway, data, config).await
}

/// A copy of `value` with every returned file object downloaded
/// (upstream `_saved`): arrays and plain objects recurse, file
/// outputs download in place.
fn saved<'a>(
    gateway: &'a ConnectorGateway,
    value: Value,
    config: &'a FileStagingConfig,
) -> Pin<Box<dyn Future<Output = Value> + Send + 'a>> {
    Box::pin(async move {
        match value {
            Value::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(saved(gateway, item, config).await);
                }
                Value::Array(out)
            }
            Value::Object(map) if is_file_output(&map) => {
                download_output(gateway, &map, config).await
            }
            Value::Object(map) => {
                let mut out = serde_json::Map::with_capacity(map.len());
                for (key, item) in map {
                    let value = saved(gateway, item, config).await;
                    out.insert(key, value);
                }
                Value::Object(out)
            }
            other => other,
        }
    })
}

/// Whether `map` is a returned file (`{name, mimetype, url}` with
/// an http(s) URL; upstream `_is_file_output`).
fn is_file_output(map: &serde_json::Map<String, Value>) -> bool {
    let text = |key: &str| map.get(key).and_then(Value::as_str);
    matches!(text("name"), Some(name) if !name.is_empty())
        && matches!(text("mimetype"), Some(mime) if !mime.is_empty())
        && matches!(text("url"), Some(url) if url.starts_with("https://") || url.starts_with("http://"))
}

/// One returned file replaced by `{name, mimetype, path}` — or
/// `{..., error}` when the download failed (upstream
/// `_download`): the presigned URL and any `expiresAt` are
/// dropped either way.
async fn download_output(
    gateway: &ConnectorGateway,
    file: &serde_json::Map<String, Value>,
    config: &FileStagingConfig,
) -> Value {
    let mut kept: serde_json::Map<String, Value> = file
        .iter()
        .filter(|(key, _)| *key != "url" && *key != "expiresAt")
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let url = file.get("url").and_then(Value::as_str).unwrap_or_default();
    let name = file.get("name").and_then(Value::as_str).unwrap_or_default();
    match fetch_to_downloads(gateway, url, name, config).await {
        Ok(path) => {
            kept.insert("path".to_string(), json!(path.to_string_lossy()));
        }
        Err(detail) => {
            kept.insert(
                "error".to_string(),
                json!(format!("download failed: {detail}")),
            );
        }
    }
    Value::Object(kept)
}

/// Stream `url` into a temp `.partial-` file in the downloads
/// folder, then persist it under a fresh reserved name: a cut
/// download never leaves a partial file under the final name,
/// and an existing file is never replaced (upstream
/// `_fetch_to_downloads`). The detail string is status-only —
/// never the URL.
async fn fetch_to_downloads(
    gateway: &ConnectorGateway,
    url: &str,
    name: &str,
    config: &FileStagingConfig,
) -> Result<PathBuf, String> {
    use tokio::io::AsyncWriteExt;

    let folder = &config.downloads_dir;
    tokio::fs::create_dir_all(folder)
        .await
        .map_err(|error| format!("could not create downloads folder: {error}"))?;
    let bytes = gateway
        .get_file(url, DOWNLOAD_MAX_BYTES, &config.resolver)
        .await?;
    let temp = tempfile::Builder::new()
        .prefix(".partial-")
        .tempfile_in(folder)
        .map_err(|error| format!("could not create download temp file: {error}"))?;
    {
        let mut handle = tokio::fs::File::create(temp.path())
            .await
            .map_err(|error| format!("could not write download: {error}"))?;
        handle
            .write_all(&bytes)
            .await
            .map_err(|error| format!("could not write download: {error}"))?;
        handle
            .flush()
            .await
            .map_err(|error| format!("could not write download: {error}"))?;
    }
    let target = reserve_name(folder, &safe_name(name))?;
    temp.persist(&target)
        .map_err(|error| format!("could not save download: {error}"))?;
    Ok(target)
}

/// Create an empty placeholder under a fresh
/// `<UTC stamp>-<name>` (then `<stamp>-<stem>-N<suffix>`),
/// returning its path for the download to replace (upstream
/// `_reserve_name`, unbounded-retry capped at 1000).
fn reserve_name(folder: &Path, name: &str) -> Result<PathBuf, String> {
    let stamp = utc_stamp(now_epoch_seconds());
    let (stem, suffix) = match name.rfind('.') {
        Some(dot) if dot > 0 => name.split_at(dot),
        _ => (name, ""),
    };
    for attempt in 0..1000 {
        let candidate_name = if attempt == 0 {
            format!("{stamp}-{name}")
        } else {
            format!("{stamp}-{stem}-{attempt}{suffix}")
        };
        let candidate = folder.join(candidate_name);
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(_) => return Ok(candidate),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(format!("could not reserve download name: {error}")),
        }
    }
    Err(format!("no free name for {name}"))
}

/// A basename safe on every OS: no separators, control
/// characters, or leading/trailing dots (upstream `_safe_name`).
fn safe_name(name: &str) -> String {
    let base = name.rsplit(['\\', '/']).next().unwrap_or(name);
    let cleaned: String = base
        .chars()
        .map(|c| {
            if (c as u32) < 0x20
                || c as u32 == 0x7f
                || matches!(c, '<' | '>' | ':' | '"' | '|' | '?' | '*' | '\\' | '/')
            {
                '_'
            } else {
                c
            }
        })
        .collect();
    let trimmed = cleaned.trim().trim_matches('.');
    let count = trimmed.chars().count();
    let tail: String = if count <= 150 {
        trimmed.to_string()
    } else {
        trimmed.chars().skip(count - 150).collect()
    };
    if tail.is_empty() {
        "file".to_string()
    } else {
        tail
    }
}

fn now_epoch_seconds() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|age| age.as_secs())
        .unwrap_or(0)
}

/// UTC `YYYYMMDDTHHMMSSZ` for an epoch second count
/// (civil-from-days; no clock dependency).
fn utc_stamp(epoch_seconds: u64) -> String {
    let secs = epoch_seconds as i64;
    let days = secs.div_euclid(86_400);
    let day_seconds = secs.rem_euclid(86_400);
    let (hour, minute, second) = (
        day_seconds / 3600,
        (day_seconds % 3600) / 60,
        day_seconds % 60,
    );
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    if month <= 2 {
        year += 1;
    }
    format!("{year:04}{month:02}{day:02}T{hour:02}{minute:02}{second:02}Z")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::connections::gateway::ConnectorGateway;
    use crate::url_guard::DnsResolver;
    use hermes_media::transport::PinnedResolutions;
    use hermes_media::{HttpBody, HttpRequest, HttpResponse, HttpTransport, MediaError};
    use serde_json::json;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    type MediaResult<T> = std::result::Result<T, MediaError>;

    /// Recording fake transport with queued answers. Pinned
    /// execution delegates to `execute` so storage traffic is
    /// recorded exactly like gateway traffic; like a
    /// policy-`none` transport it never follows redirects.
    struct FakeHttp {
        requests: Mutex<Vec<HttpRequest>>,
        queued: Mutex<VecDeque<MediaResult<HttpResponse>>>,
    }

    impl FakeHttp {
        fn new(queued: Vec<MediaResult<HttpResponse>>) -> Arc<Self> {
            Arc::new(Self {
                requests: Mutex::new(Vec::new()),
                queued: Mutex::new(queued.into()),
            })
        }

        fn requests(&self) -> Vec<HttpRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    #[async_trait::async_trait]
    impl HttpTransport for FakeHttp {
        async fn execute(&self, req: &HttpRequest) -> MediaResult<HttpResponse> {
            self.requests.lock().unwrap().push(req.clone());
            self.queued.lock().unwrap().pop_front().unwrap_or_else(|| {
                Err(MediaError::Transport {
                    provider: "fake-http".into(),
                    detail: "no queued response".into(),
                })
            })
        }

        async fn execute_pinned(
            &self,
            req: &HttpRequest,
            _resolutions: PinnedResolutions,
        ) -> MediaResult<HttpResponse> {
            self.execute(req).await
        }

        async fn execute_pinned_limited(
            &self,
            req: &HttpRequest,
            resolutions: PinnedResolutions,
            max_body_bytes: usize,
        ) -> MediaResult<HttpResponse> {
            let response = self.execute_pinned(req, resolutions).await?;
            if response.body.len() > max_body_bytes {
                return Err(MediaError::Transport {
                    provider: "fake-http".into(),
                    detail: "response body exceeds cap".into(),
                });
            }
            Ok(response)
        }
    }

    fn public_resolver() -> Arc<DnsResolver> {
        Arc::new(|_host: String| {
            Box::pin(async move { Ok(vec!["93.184.216.34".parse().expect("ip")]) })
        })
    }

    fn resp(status: u16, body: Value) -> MediaResult<HttpResponse> {
        Ok(HttpResponse {
            status,
            headers: vec![("content-type".into(), "application/json".into())],
            body: serde_json::to_vec(&body).unwrap(),
        })
    }

    fn gateway_with(fake: Arc<FakeHttp>, workspace: &Path, downloads: &Path) -> ConnectorGateway {
        let gateway = ConnectorGateway::new(
            fake,
            "https://gateway.example.test".to_string(),
            "https://portal.example.test".to_string(),
            "test-bearer".to_string(),
        )
        .expect("test origins parse");
        gateway.set_file_staging(
            workspace.to_path_buf(),
            downloads.to_path_buf(),
            Some(public_resolver()),
        );
        gateway
    }

    fn schemas_response(input_schema: Value) -> MediaResult<HttpResponse> {
        resp(
            200,
            json!({
                "schemas": {
                    "GMAIL_SEND": {
                        "connector": "gmail",
                        "tool": "GMAIL_SEND",
                        "description": "Send mail",
                        "inputSchema": input_schema,
                    }
                },
                "notFound": [],
                "suggestions": {},
            }),
        )
    }

    fn stage_response() -> MediaResult<HttpResponse> {
        resp(
            200,
            json!({
                "uploadUrl": "https://storage.example.test/put/signature",
                "headers": {"x-amz-acl": "private", "content-type": "text/plain"},
                "descriptor": {"name": "note.txt", "mimetype": "text/plain", "s3key": "keys/abc"},
                "expiresAt": "2030-01-01T00:00:00Z",
            }),
        )
    }

    fn execute_response() -> MediaResult<HttpResponse> {
        resp(
            200,
            json!({"result": {"connector": "gmail", "tool": "GMAIL_SEND", "data": {"ok": true}}}),
        )
    }

    fn is_stage(req: &HttpRequest) -> bool {
        req.url.contains("/v1/connectors/files/upload")
    }

    fn is_storage_put(req: &HttpRequest) -> bool {
        req.method == "PUT" && req.url.starts_with("https://storage.example.test/")
    }

    fn header<'a>(req: &'a HttpRequest, name: &str) -> Option<&'a str> {
        req.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    #[tokio::test]
    async fn connector_file_stage_drops_bearer_on_storage_put() {
        let workspace = tempfile::tempdir().expect("workspace");
        let downloads = tempfile::tempdir().expect("downloads");
        let file = workspace.path().join("note.txt");
        std::fs::write(&file, b"hello staging").expect("seed file");
        let fake = FakeHttp::new(vec![
            schemas_response(json!({
                "type": "object",
                "properties": {"file": {"type": "object", "file_uploadable": true}},
            })),
            stage_response(),
            resp(200, json!({})),
            execute_response(),
        ]);
        let gateway = gateway_with(fake.clone(), workspace.path(), downloads.path());
        gateway
            .schemas(&["GMAIL_SEND".to_string()])
            .await
            .expect("schemas register");
        let result = gateway
            .execute(
                "gmail",
                "GMAIL_SEND",
                json!({"file": file.to_string_lossy()}),
            )
            .await
            .expect("execute succeeds");
        let requests = fake.requests();
        let stage = requests
            .iter()
            .find(|req| is_stage(req))
            .expect("stage POST");
        assert_eq!(header(stage, "authorization"), Some("Bearer test-bearer"));
        let put = requests
            .iter()
            .find(|req| is_storage_put(req))
            .expect("storage PUT");
        assert_eq!(
            header(put, "authorization"),
            None,
            "bearer must not ride storage traffic"
        );
        assert_eq!(header(put, "x-amz-acl"), Some("private"));
        match &put.body {
            HttpBody::Bytes { data, .. } => assert_eq!(data, b"hello staging"),
            other => panic!("expected bytes body, got {other:?}"),
        }
        let sent = requests
            .iter()
            .find(|req| req.url.contains("/v1/connectors/execute"))
            .expect("execute POST");
        let HttpBody::Json(body) = &sent.body else {
            panic!("execute body is JSON");
        };
        assert_eq!(
            body["call"]["arguments"]["file"],
            json!({"name": "note.txt", "mimetype": "text/plain", "s3key": "keys/abc"})
        );
        assert_eq!(result["data"], json!({"ok": true}));
    }

    #[tokio::test]
    async fn connector_file_stage_refuses_escape_and_oversize() {
        let root = tempfile::tempdir().expect("root");
        let workspace = root.path().join("ws");
        std::fs::create_dir(&workspace).expect("workspace dir");
        let downloads = tempfile::tempdir().expect("downloads");
        let outside = root.path().join("escape.txt");
        std::fs::write(&outside, b"secret").expect("seed outside file");
        let fake = FakeHttp::new(vec![schemas_response(json!({
            "type": "object",
            "properties": {"file": {"type": "object", "file_uploadable": true}},
        }))]);
        let gateway = gateway_with(fake.clone(), &workspace, downloads.path());
        gateway
            .schemas(&["GMAIL_SEND".to_string()])
            .await
            .expect("schemas register");

        let escaped = gateway
            .execute(
                "gmail",
                "GMAIL_SEND",
                json!({"file": outside.to_string_lossy()}),
            )
            .await
            .expect_err("escape refused");
        assert_eq!(escaped.payload["code"], "FILE_NOT_ALLOWED");

        let big = workspace.join("big.bin");
        let handle = std::fs::File::create(&big).expect("big file");
        handle
            .set_len((FILE_MAX_BYTES + 1) as u64)
            .expect("sparse oversize");
        let oversize = gateway
            .execute(
                "gmail",
                "GMAIL_SEND",
                json!({"file": big.to_string_lossy()}),
            )
            .await
            .expect_err("oversize refused");
        assert_eq!(oversize.payload["code"], "FILE_TOO_LARGE");

        let requests = fake.requests();
        assert_eq!(
            requests.len(),
            1,
            "only the schemas fetch may run: {requests:?}"
        );
    }

    #[tokio::test]
    async fn connector_stage_once_per_object() {
        let workspace = tempfile::tempdir().expect("workspace");
        let downloads = tempfile::tempdir().expect("downloads");
        let file = workspace.path().join("note.txt");
        std::fs::write(&file, b"hello staging").expect("seed file");
        let fake = FakeHttp::new(vec![
            schemas_response(json!({
                "type": "object",
                "properties": {
                    "a": {"type": "object", "file_uploadable": true},
                    "b": {"type": "object", "file_uploadable": true},
                },
            })),
            stage_response(),
            resp(200, json!({})),
            execute_response(),
        ]);
        let gateway = gateway_with(fake.clone(), workspace.path(), downloads.path());
        gateway
            .schemas(&["GMAIL_SEND".to_string()])
            .await
            .expect("schemas register");
        gateway
            .execute(
                "gmail",
                "GMAIL_SEND",
                json!({"a": file.to_string_lossy(), "b": file.to_string_lossy()}),
            )
            .await
            .expect("execute succeeds");
        let requests = fake.requests();
        assert_eq!(requests.iter().filter(|req| is_stage(req)).count(), 1);
        assert_eq!(requests.iter().filter(|req| is_storage_put(req)).count(), 1);
        let sent = requests
            .iter()
            .find(|req| req.url.contains("/v1/connectors/execute"))
            .expect("execute POST");
        let HttpBody::Json(body) = &sent.body else {
            panic!("execute body is JSON");
        };
        let descriptor = json!({"name": "note.txt", "mimetype": "text/plain", "s3key": "keys/abc"});
        assert_eq!(body["call"]["arguments"]["a"], descriptor);
        assert_eq!(body["call"]["arguments"]["b"], descriptor);
    }

    #[test]
    fn utc_stamp_matches_known_epochs() {
        assert_eq!(utc_stamp(0), "19700101T000000Z");
        assert_eq!(utc_stamp(1_700_000_000), "20231114T221320Z");
        assert_eq!(safe_name("../../etc/passwd"), "passwd");
        assert_eq!(safe_name(".."), "file");
    }
}
