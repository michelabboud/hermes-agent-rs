//! Bounded cloud Bot API file download: `getFile` resolves an opaque
//! file id to a `file_path`, which is validated component by component
//! before a single redirect-free, size-capped GET of
//! `<origin>/file/bot<TOKEN>/<file_path>`.
//!
//! Local Bot API servers answer `getFile` with absolute host paths and
//! are deliberately unsupported: a provider-supplied path never becomes
//! a read on the gateway host, and nothing outside the configured
//! origin is ever requested.

use hermes_gateway::{AdapterError, Download, RemoteFile};
use serde_json::{Value, json};

use super::{TelegramAdapter, malformed};
use crate::config::PLATFORM;

/// Largest file the cloud Bot API serves through `getFile` (20 MiB).
/// A protocol limit, not a tunable: requests above it always fail
/// upstream, so the caller's `max` is clamped to it.
const CLOUD_DOWNLOAD_CAP: usize = 20 * 1024 * 1024;

/// MIME reported when the inbound event declared none. Consumers must
/// validate the content type themselves either way.
const FALLBACK_MIME: &str = "application/octet-stream";

fn platform(message: impl Into<String>) -> AdapterError {
    AdapterError::Platform {
        platform: PLATFORM.to_owned(),
        message: message.into(),
    }
}

fn too_large(limit: usize) -> AdapterError {
    platform(format!("file exceeds the download limit of {limit} bytes"))
}

/// Refuse `size` when it is above `limit`.
fn ensure_within(size: u64, limit: usize) -> Result<(), AdapterError> {
    if size > u64::try_from(limit).unwrap_or(u64::MAX) {
        return Err(too_large(limit));
    }
    Ok(())
}

/// Validate a `getFile` `file_path` before it is placed in a URL: a
/// nonempty, slash-separated relative path whose components are
/// nonempty, are not `.` or `..`, and hold only ASCII alphanumerics,
/// `.`, `-` and `_`. That excludes absolute paths, traversal, percent
/// escapes, queries, fragments, backslashes and whitespace, so the
/// path needs no encoding and cannot leave `/file/bot<TOKEN>/`. The
/// rejected path is never echoed.
pub(super) fn checked_path(path: &str) -> Result<&str, AdapterError> {
    if path.is_empty() {
        return Err(malformed("getFile file_path is empty"));
    }
    for component in path.split('/') {
        if component.is_empty() {
            return Err(malformed("getFile file_path has an empty component"));
        }
        if component == "." || component == ".." {
            return Err(malformed("getFile file_path has a dot component"));
        }
        if !component
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
        {
            return Err(malformed(
                "getFile file_path has a character outside [A-Za-z0-9._-]",
            ));
        }
    }
    Ok(path)
}

/// Transport failure kind. The reqwest error itself is never shown:
/// its Display embeds the request URL, whose path holds the token.
fn transport_kind(e: &reqwest::Error) -> &'static str {
    if e.is_timeout() {
        "timeout"
    } else if e.is_connect() {
        "connect failure"
    } else if e.is_request() {
        "request failure"
    } else {
        "transport failure"
    }
}

/// Download `file` through `getFile`, refusing anything above `max`
/// (clamped to [`CLOUD_DOWNLOAD_CAP`]).
///
/// Refused before any request: a zero `max`, an empty file id, a
/// missing or zero declared size, and a declared size over the limit.
/// Refused before the file GET: a `getFile` size over the limit and an
/// unsafe `file_path`. Refused during it: redirects, non-success
/// statuses, a declared `Content-Length` over the limit, a running
/// byte count over the limit, empty data, and data shorter than the
/// declared length.
pub(super) async fn fetch(
    adapter: &TelegramAdapter,
    file: &RemoteFile,
    max: usize,
) -> Result<Download, AdapterError> {
    if max == 0 {
        return Err(malformed("download limit must be positive"));
    }
    let limit = max.min(CLOUD_DOWNLOAD_CAP);
    if file.id.is_empty() {
        return Err(malformed("file id must not be empty"));
    }
    match file.size {
        None => {
            return Err(malformed(
                "file size is unknown; refusing an unbounded download",
            ));
        }
        Some(0) => return Err(malformed("file size is zero")),
        Some(size) => ensure_within(size, limit)?,
    }

    let result = adapter
        .call_with_flood("getFile", json!({ "file_id": file.id }))
        .await?;
    match result.get("file_size") {
        None | Some(Value::Null) => {}
        Some(value) => match value.as_u64() {
            Some(size) => ensure_within(size, limit)?,
            None => {
                return Err(malformed("getFile file_size is not a non-negative integer"));
            }
        },
    }
    let path = result
        .get("file_path")
        .and_then(Value::as_str)
        .ok_or_else(|| malformed("getFile returned no file_path"))?;
    let path = checked_path(path)?;

    let bytes = get_bounded(adapter, path, limit).await?;
    let mime = file
        .mime
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .unwrap_or(FALLBACK_MIME)
        .to_owned();
    Ok(Download { bytes, mime })
}

/// GET a validated `file_path` with the adapter's no-redirect client,
/// reading at most `limit` bytes.
async fn get_bounded(
    adapter: &TelegramAdapter,
    path: &str,
    limit: usize,
) -> Result<Vec<u8>, AdapterError> {
    let shared = &adapter.shared;
    let url = format!(
        "{}/file/bot{}/{}",
        shared.config.base_url, shared.config.token, path
    );
    let mut resp = shared.client.get(&url).send().await.map_err(|e| {
        platform(format!(
            "transport error fetching file: {}",
            transport_kind(&e)
        ))
    })?;
    let status = resp.status();
    if status.is_redirection() {
        return Err(platform(format!(
            "redirect refused fetching file: HTTP {}",
            status.as_u16()
        )));
    }
    if !status.is_success() {
        return Err(platform(format!(
            "file fetch failed: HTTP {}",
            status.as_u16()
        )));
    }
    let declared = resp.content_length();
    if let Some(len) = declared {
        ensure_within(len, limit)?;
    }
    // Bounded by `limit` (and by the declared length when present).
    let initial = declared
        .and_then(|len| usize::try_from(len).ok())
        .unwrap_or(0)
        .min(limit);
    let mut bytes: Vec<u8> = Vec::with_capacity(initial);
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| platform(format!("reading file body failed: {}", transport_kind(&e))))?
    {
        let total = bytes
            .len()
            .checked_add(chunk.len())
            .ok_or_else(|| too_large(limit))?;
        if total > limit {
            return Err(too_large(limit));
        }
        bytes.extend_from_slice(&chunk);
    }
    if bytes.is_empty() {
        return Err(platform("downloaded file is empty"));
    }
    if let Some(len) = declared
        && u64::try_from(bytes.len()).unwrap_or(u64::MAX) != len
    {
        return Err(platform(format!(
            "downloaded file is truncated: {} of {len} bytes",
            bytes.len()
        )));
    }
    Ok(bytes)
}
