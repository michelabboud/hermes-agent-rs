//! Discord inbound attachment references and bounded CDN download.
//!
//! Inbound `attachments` map to [`RemoteFile`] descriptors whose id is a
//! JSON array of the native channel, message and attachment ids only:
//! no CDN URL and no signature query ever persists in the ref. A
//! referenced (replied-to) message contributes its attachments only when
//! its reference carries validated original ids in the same native
//! channel.
//!
//! [`fetch`] downloads through the bot-REST metadata lookup for that
//! exact message and attachment (the CDN URL comes only from that fresh
//! response), then GETs the bytes with no credentials, no redirects,
//! over HTTPS on the default port, from `cdn.discordapp.com` or
//! `media.discordapp.net` under `/attachments/`. Advertised over-cap
//! lengths and `text/html` bodies are refused before streaming, and the
//! stream is capped at the smaller of the caller max and 32 MiB with
//! per-chunk counting. Every failure surfaces the fixed
//! [`ATTACHMENT_UNAVAILABLE`] error without leaking URLs.

use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use hermes_gateway::{AdapterError, Download, FileKind, RemoteFile};
use serde_json::{Map, Value};

use crate::pacing::BucketPacer;
use crate::payload::parse_snowflake;
use crate::transport::{RestTransport, request_paced};

/// Default per-attachment download cap: 32 MiB (mirrors the Python
/// `_discord_max_attachment_bytes` default).
pub const DEFAULT_ATTACHMENT_CAP: usize = 32 * 1024 * 1024;
/// Hard upper bound on one attachment download: the stream never keeps
/// more than this, even when the configured cap is higher.
pub const MAX_ATTACHMENT_BYTES: usize = 32 * 1024 * 1024;
/// Fixed failure for every attachment download error. Carries no URL,
/// status or provider body.
pub const ATTACHMENT_UNAVAILABLE: &str = "Discord attachment unavailable";
/// CDN hosts a fresh metadata URL may point at. Nothing else is fetched.
const CDN_HOSTS: [&str; 2] = ["cdn.discordapp.com", "media.discordapp.net"];
/// Required path prefix of every fetched CDN URL.
const ATTACHMENTS_PREFIX: &str = "/attachments/";
/// CDN fetch timeout (mirrors the Python document fallback).
const CDN_TIMEOUT: Duration = Duration::from_secs(30);
/// MIME reported when neither the CDN response nor the descriptor
/// names one.
const FALLBACK_MIME: &str = "application/octet-stream";

fn unavailable() -> AdapterError {
    AdapterError::Platform {
        platform: "discord".to_owned(),
        message: ATTACHMENT_UNAVAILABLE.to_owned(),
    }
}

/// Build the persisted ref for one attachment: a JSON array of the
/// native channel, message and attachment ids. Never a CDN URL.
pub fn attachment_ref(channel_id: &str, message_id: &str, attachment_id: &str) -> String {
    Value::Array(vec![
        Value::String(channel_id.to_owned()),
        Value::String(message_id.to_owned()),
        Value::String(attachment_id.to_owned()),
    ])
    .to_string()
}

/// Split a persisted ref into its `(channel, message, attachment)` ids.
/// Every id must be a validated snowflake; anything else is refused
/// with the fixed error.
pub(crate) fn parse_attachment_ref(raw: &str) -> Result<(String, String, String), AdapterError> {
    let value: Value = serde_json::from_str(raw).map_err(|_| unavailable())?;
    let ids = value.as_array().ok_or_else(unavailable)?;
    if ids.len() != 3 {
        return Err(unavailable());
    }
    let mut validated = Vec::with_capacity(3);
    for id in ids {
        let raw = id.as_str().ok_or_else(unavailable)?;
        validated.push(
            parse_snowflake(raw, "attachment ref")
                .map_err(|_| unavailable())?
                .to_string(),
        );
    }
    Ok((
        validated[0].clone(),
        validated[1].clone(),
        validated[2].clone(),
    ))
}

/// True when the attachment descriptor marks a native voice note:
/// either an explicit voice flag or the duration/waveform pair the
/// API attaches to voice messages.
fn is_voice_attachment(entry: &Value) -> bool {
    if entry
        .get("is_voice_message")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return true;
    }
    entry
        .get("duration_secs")
        .is_some_and(|value| !value.is_null())
        && entry.get("waveform").is_some_and(|value| !value.is_null())
}

/// [`FileKind`] from the descriptor MIME type and voice metadata.
/// Anything that is not image, video or audio (including an absent or
/// untyped descriptor) defaults to [`FileKind::Document`].
fn attachment_kind(content_type: Option<&str>, entry: &Value) -> FileKind {
    let lower = content_type.unwrap_or("").trim().to_ascii_lowercase();
    if lower.starts_with("image/") {
        FileKind::Image
    } else if lower.starts_with("video/") {
        FileKind::Video
    } else if lower.starts_with("audio/") {
        if is_voice_attachment(entry) {
            FileKind::Voice
        } else {
            FileKind::Audio
        }
    } else {
        FileKind::Document
    }
}

/// Map one raw `attachments` array to [`RemoteFile`] descriptors under
/// `channel_id`/`message_id`. Entries with invalid ids are skipped; a
/// single bad descriptor never drops the message.
fn attachment_files(raw: Option<&Value>, channel_id: &str, message_id: &str) -> Vec<RemoteFile> {
    let Some(list) = raw.and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in list {
        let Some(descriptor) = entry.as_object() else {
            continue;
        };
        let raw_id = descriptor.get("id").and_then(Value::as_str).unwrap_or("");
        let Ok(id) = parse_snowflake(raw_id, "attachment.id") else {
            continue;
        };
        let mime = descriptor
            .get("content_type")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|mime| !mime.is_empty());
        out.push(RemoteFile {
            id: attachment_ref(channel_id, message_id, &id.to_string()),
            kind: attachment_kind(mime, entry),
            name: descriptor
                .get("filename")
                .and_then(Value::as_str)
                .map(str::to_owned),
            mime: mime.map(str::to_owned),
            size: descriptor.get("size").and_then(Value::as_u64),
        });
    }
    out
}

/// Map a message payload's own attachments plus, when the embedded
/// reference carries validated original ids in the same native channel,
/// the referenced message's attachments. `native_channel` is the
/// effective channel the message arrived in (the thread id for thread
/// messages), never the parent.
pub(crate) fn message_files(
    message: &Map<String, Value>,
    native_channel: &str,
    message_id: &str,
) -> Vec<RemoteFile> {
    let mut out = attachment_files(message.get("attachments"), native_channel, message_id);
    let (Some(Value::Object(reference)), Some(Value::Object(target))) = (
        message.get("message_reference"),
        message.get("referenced_message"),
    ) else {
        return out;
    };
    let target_raw = target.get("id").and_then(Value::as_str).unwrap_or("");
    let Ok(target_id) = parse_snowflake(target_raw, "referenced_message.id") else {
        return out;
    };
    let ref_raw = reference
        .get("message_id")
        .and_then(Value::as_str)
        .unwrap_or("");
    let Ok(ref_id) = parse_snowflake(ref_raw, "message_reference.message_id") else {
        return out;
    };
    if ref_id != target_id {
        return out;
    }
    if let Some(channel) = reference.get("channel_id")
        && !channel.is_null()
    {
        let channel_raw = channel.as_str().unwrap_or("");
        let Ok(channel_id) = parse_snowflake(channel_raw, "message_reference.channel_id") else {
            return out;
        };
        if channel_id.to_string() != native_channel {
            return out;
        }
    }
    out.extend(attachment_files(
        target.get("attachments"),
        native_channel,
        &target_id.to_string(),
    ));
    out
}

/// Validate a metadata-supplied CDN URL: HTTPS, no credentials, default
/// port, one of the two CDN hosts, and the `/attachments/` prefix. The
/// signature query is the caller's to keep; it is never persisted or
/// logged here.
pub(crate) fn check_cdn_url(raw: &str) -> Result<reqwest::Url, AdapterError> {
    let url = reqwest::Url::parse(raw).map_err(|_| unavailable())?;
    if url.scheme() != "https" {
        return Err(unavailable());
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(unavailable());
    }
    let host = url.host_str().ok_or_else(unavailable)?;
    if !CDN_HOSTS.contains(&host) {
        return Err(unavailable());
    }
    if url.port().is_some() {
        return Err(unavailable());
    }
    if !url.path().starts_with(ATTACHMENTS_PREFIX) {
        return Err(unavailable());
    }
    Ok(url)
}

/// Shared no-credential, no-redirect CDN client. Built once; a build
/// failure surfaces the fixed error at call time.
fn cdn_client() -> Result<&'static reqwest::Client, AdapterError> {
    static CLIENT: OnceLock<Result<reqwest::Client, ()>> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .timeout(CDN_TIMEOUT)
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .map_err(|_| ())
        })
        .as_ref()
        .map_err(|_| unavailable())
}

/// One CDN attempt: bytes and MIME on success, the HTTP status when the
/// CDN refused, or a blank failure for transport/body errors. Nothing
/// here interpolates the URL.
enum Attempt {
    Bytes(Vec<u8>, String),
    Refused(u16),
    Failed,
}

/// GET `url` with `client`, refusing redirects, non-success statuses,
/// advertised over-cap lengths and `text/html` bodies before streaming,
/// then streaming [`reqwest::Response::chunk`] with per-chunk counting
/// up to `limit` bytes.
async fn attempt_cdn(client: &reqwest::Client, url: &reqwest::Url, limit: usize) -> Attempt {
    let response = match client.get(url.clone()).send().await {
        Ok(response) => response,
        Err(_) => return Attempt::Failed,
    };
    let status = response.status();
    if status.is_redirection() {
        return Attempt::Refused(status.as_u16());
    }
    if !status.is_success() {
        return Attempt::Refused(status.as_u16());
    }
    if response
        .content_length()
        .is_some_and(|announced| announced > limit as u64)
    {
        return Attempt::Failed;
    }
    let mime = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    if mime.as_deref().is_some_and(|mime| {
        mime.split(';')
            .next()
            .unwrap_or("")
            .trim()
            .eq_ignore_ascii_case("text/html")
    }) {
        return Attempt::Failed;
    }
    let declared = response.content_length();
    let initial = declared
        .and_then(|len| usize::try_from(len).ok())
        .unwrap_or(0)
        .min(limit);
    let mut bytes: Vec<u8> = Vec::with_capacity(initial);
    let mut response = response;
    while let Some(chunk) = match response.chunk().await {
        Ok(chunk) => chunk,
        Err(_) => return Attempt::Failed,
    } {
        let total = match bytes.len().checked_add(chunk.len()) {
            Some(total) => total,
            None => return Attempt::Failed,
        };
        if total > limit {
            return Attempt::Failed;
        }
        bytes.extend_from_slice(&chunk);
    }
    if bytes.is_empty() {
        return Attempt::Failed;
    }
    if let Some(len) = declared
        && u64::try_from(bytes.len()).unwrap_or(u64::MAX) != len
    {
        return Attempt::Failed;
    }
    Attempt::Bytes(bytes, mime.unwrap_or_else(|| FALLBACK_MIME.to_owned()))
}

/// Fetch the message over bot REST and take the CDN URL of exactly
/// `attachment_id` from that fresh response. Anything else (wrong
/// status, unparsable body, unknown attachment) is the fixed error.
async fn lookup_attachment_url(
    transport: &dyn RestTransport,
    pacer: &Mutex<BucketPacer>,
    channel_id: &str,
    message_id: &str,
    attachment_id: &str,
) -> Result<String, AdapterError> {
    let path = format!("channels/{channel_id}/messages/{message_id}");
    let outcome = request_paced(transport, pacer, "GET", &path, &Value::Null)
        .await
        .map_err(|_| unavailable())?;
    if !(200..300).contains(&outcome.status) {
        return Err(unavailable());
    }
    let body: Value = serde_json::from_slice(&outcome.body).map_err(|_| unavailable())?;
    let attachments = body
        .get("attachments")
        .and_then(Value::as_array)
        .ok_or_else(unavailable)?;
    for entry in attachments {
        let id = entry.get("id").and_then(Value::as_str).unwrap_or("");
        if id == attachment_id {
            let url = entry.get("url").and_then(Value::as_str).unwrap_or("");
            if url.is_empty() {
                return Err(unavailable());
            }
            return Ok(url.to_owned());
        }
    }
    Err(unavailable())
}

/// Download `file` with the bot-REST metadata lookup plus one bounded
/// CDN GET. `max` of zero is refused (never unlimited); the stream is
/// capped at the smaller of the caller max, the configured `cap` and
/// 32 MiB. A stale CDN signature (401/403/404/410) earns one fresh
/// metadata lookup and one retry; every failure surfaces the fixed
/// error.
pub(crate) async fn fetch(
    transport: &dyn RestTransport,
    pacer: &Mutex<BucketPacer>,
    cap: usize,
    file: &RemoteFile,
    max: usize,
) -> Result<Download, AdapterError> {
    if max == 0 {
        return Err(unavailable());
    }
    let limit = max.min(cap).min(MAX_ATTACHMENT_BYTES);
    if limit == 0 {
        return Err(unavailable());
    }
    let (channel_id, message_id, attachment_id) = parse_attachment_ref(&file.id)?;
    if let Some(size) = file.size
        && size > limit as u64
    {
        return Err(unavailable());
    }
    let client = cdn_client()?;
    let url = check_cdn_url(
        &lookup_attachment_url(transport, pacer, &channel_id, &message_id, &attachment_id).await?,
    )?;
    match attempt_cdn(client, &url, limit).await {
        Attempt::Bytes(bytes, mime) => return Ok(finish(file, bytes, mime)),
        // An expired CDN signature answers 401/403/404/410: one fresh
        // metadata lookup is enough, then one retry, then the fixed
        // error either way.
        Attempt::Refused(status) if matches!(status, 401 | 403 | 404 | 410) => {
            let url = check_cdn_url(
                &lookup_attachment_url(transport, pacer, &channel_id, &message_id, &attachment_id)
                    .await?,
            )?;
            match attempt_cdn(client, &url, limit).await {
                Attempt::Bytes(bytes, mime) => return Ok(finish(file, bytes, mime)),
                _ => return Err(unavailable()),
            }
        }
        _ => return Err(unavailable()),
    }
}

/// Build the [`Download`]: the CDN content type when present, else the
/// descriptor MIME, else the octet-stream fallback.
fn finish(file: &RemoteFile, bytes: Vec<u8>, mime: String) -> Download {
    let mime = if mime.trim().is_empty() {
        file.mime
            .as_deref()
            .map(str::trim)
            .filter(|mime| !mime.is_empty())
            .unwrap_or(FALLBACK_MIME)
            .to_owned()
    } else {
        mime
    };
    Download { bytes, mime }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::{DiscordAdapter, DiscordConfig};
    use hermes_gateway::{AdapterError, PlatformAdapter};
    use serde_json::json;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::Arc;

    /// Transport that fails every call: the download path must surface
    /// the fixed error instead of the transport's.
    struct NullTransport;

    #[async_trait::async_trait]
    impl RestTransport for NullTransport {
        async fn request(
            &self,
            _method: &str,
            _path: &str,
            _body: &Value,
        ) -> Result<crate::transport::RestOutcome, AdapterError> {
            Err(AdapterError::Unavailable("no transport".to_owned()))
        }
    }

    fn attachment(id: &str, filename: &str, content_type: &str, extra: Value) -> Value {
        let mut value = json!({
            "id": id,
            "filename": filename,
            "content_type": content_type,
            "size": 4242,
            "url": format!("https://cdn.discordapp.com/attachments/1/2/{filename}?ex=abc&hm=sig"),
            "proxy_url": format!("https://media.discordapp.net/attachments/1/2/{filename}?ex=abc"),
        });
        if let Some(fields) = extra.as_object() {
            for (key, val) in fields {
                value[key] = val.clone();
            }
        }
        value
    }

    #[tokio::test]
    async fn attachment_ref_has_no_cdn_query() {
        let adapter = DiscordAdapter::new(
            DiscordConfig {
                bot_user_id: Some("99".to_owned()),
                dedup_capacity: 100,
            },
            Arc::new(NullTransport),
        );
        let value = json!({
            "id": "50",
            "channel_id": "20",
            "author": {"id": "30", "bot": false},
            "content": "files",
            "timestamp": "2024-01-01T00:00:00Z",
            "type": 0,
            "attachments": [
                attachment("70", "photo.png", "image/png", Value::Null),
                attachment("71", "note.ogg", "audio/ogg", json!({"duration_secs": 9.5, "waveform": "aGk="})),
                attachment("72", "blob.bin", "application/octet-stream", Value::Null),
            ],
        });
        let event = adapter
            .ingest_message(&value, None, false)
            .await
            .expect("ingest ok")
            .expect("DM admitted");
        assert_eq!(event.files.len(), 3);
        let ids: Vec<Value> = event
            .files
            .iter()
            .map(|file| serde_json::from_str::<Value>(&file.id).expect("ref is JSON"))
            .collect();
        assert_eq!(ids[0], json!(["20", "50", "70"]));
        assert_eq!(ids[1], json!(["20", "50", "71"]));
        assert_eq!(ids[2], json!(["20", "50", "72"]));
        for file in &event.files {
            for needle in ["http", "cdn", "media", "?", "ex=", "proxy"] {
                assert!(!file.id.contains(needle), "ref leaks {needle}: {}", file.id);
            }
        }
        assert_eq!(event.files[0].kind, FileKind::Image);
        assert_eq!(event.files[1].kind, FileKind::Voice);
        assert_eq!(event.files[2].kind, FileKind::Document);
        assert_eq!(event.files[0].mime.as_deref(), Some("image/png"));
        assert_eq!(event.files[1].size, Some(4242));
    }

    /// Loopback HTTP/1.1 fixture: answers one canned raw response per
    /// connection.
    struct Fixture {
        base: String,
    }

    impl Fixture {
        fn serve(responses: Vec<Vec<u8>>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
            let base = format!("http://{}", listener.local_addr().expect("addr"));
            std::thread::spawn(move || {
                for response in responses {
                    let (mut stream, _) = listener.accept().expect("accept");
                    let mut head = Vec::new();
                    let mut byte = [0u8; 1];
                    while !head.ends_with(b"\r\n\r\n") {
                        match stream.read(&mut byte) {
                            Ok(0) => break,
                            Ok(_) => head.push(byte[0]),
                            Err(_) => break,
                        }
                    }
                    let _ = stream.write_all(&response);
                }
            });
            Self { base }
        }

        fn client() -> reqwest::Client {
            reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .expect("fixture client")
        }
    }

    fn http_response(status: &str, headers: &str, body: &[u8]) -> Vec<u8> {
        let mut raw =
            format!("HTTP/1.1 {status}\r\nConnection: close\r\n{headers}\r\n").into_bytes();
        raw.extend_from_slice(body);
        raw
    }

    fn chunked_body(size: usize) -> Vec<u8> {
        let mut body = Vec::new();
        let mut left = size;
        while left > 0 {
            let chunk = left.min(1024);
            body.extend_from_slice(format!("{chunk:x}\r\n").as_bytes());
            body.resize(body.len() + chunk, b'x');
            body.extend_from_slice(b"\r\n");
            left -= chunk;
        }
        body.extend_from_slice(b"0\r\n\r\n");
        body
    }

    fn unavailable_message(error: AdapterError) -> String {
        match error {
            AdapterError::Platform { platform, message } => {
                assert_eq!(platform, "discord");
                message
            }
            other => panic!("expected the fixed platform error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn download_refuses_redirect_and_over_cap() {
        // A 302 is refused, never followed.
        let redirect = Fixture::serve(vec![http_response(
            "302 Found",
            "Location: http://127.0.0.1/none\r\nContent-Length: 0",
            b"",
        )]);
        // A chunked body that overflows the limit mid-stream is refused.
        let mut overflow_response = http_response("200 OK", "Transfer-Encoding: chunked", b"");
        overflow_response.extend_from_slice(&chunked_body(64));
        let streamed = Fixture::serve(vec![overflow_response]);

        let client = Fixture::client();
        let redirect_url = reqwest::Url::parse(&format!("{}/a", redirect.base)).expect("url");
        let refused = match attempt_cdn(&client, &redirect_url, 1024).await {
            Attempt::Refused(status) => status,
            Attempt::Failed => 0,
            Attempt::Bytes(_, _) => panic!("redirect must not download"),
        };
        assert!(
            refused == 302 || refused == 0,
            "redirect must be refused, got bytes"
        );

        let streamed_url = reqwest::Url::parse(&format!("{}/b", streamed.base)).expect("url");
        assert!(matches!(
            attempt_cdn(&client, &streamed_url, 16).await,
            Attempt::Failed
        ));

        // The surfaced error is the fixed message with no URL in it.
        let adapter = DiscordAdapter::new(DiscordConfig::default(), Arc::new(NullTransport));
        let file = RemoteFile {
            id: attachment_ref("20", "50", "70"),
            kind: FileKind::Document,
            name: None,
            mime: None,
            size: None,
        };
        let error = adapter
            .download(&file, 1024)
            .await
            .expect_err("metadata lookup has no transport");
        let message = unavailable_message(error);
        assert_eq!(message, ATTACHMENT_UNAVAILABLE);
        assert!(!format!("{message:?}").contains("127.0.0.1"));
    }
}
