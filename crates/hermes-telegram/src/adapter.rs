//! [`TelegramAdapter`]: `sendMessage` delivery plus generation-fenced
//! `getUpdates` long-polling and webhook ingress feeding an
//! acknowledged inbox (`next_event` + `settled`, or legacy
//! `next_inbound`).

mod download;
mod intake;

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use hermes_gateway::{
    AdapterCapabilities, AdapterError, ChatInfo, Download, Event, InboundMessage, Kind, Limits,
    MediaMessage, MediaSource, OutboundMessage, PlatformAdapter, ReceiptId, RemoteFile, Route,
};
use serde_json::{Value, json};
use tokio::sync::{Mutex, Notify, mpsc, oneshot};
use tokio::task::JoinHandle;

use crate::config::{PLATFORM, TelegramConfig};
use crate::parse::{
    parse_envelope_value, receipt_from_send_result, update_id, update_to_event, update_to_inbound,
};
use crate::webhook::handle_webhook_payload;
use intake::{AckSlot, Identity, IdentitySnapshot, InboxItem, accept_immediately};

/// Bounded channel between the ingress producers (poller, webhooks)
/// and the consumer (`next_event` / `next_inbound`).
const INBOX_CAPACITY: usize = 256;
/// First step of the poll-error and rejection backoff ladders.
const INITIAL_POLL_BACKOFF: Duration = Duration::from_millis(250);
/// Upper bound of the poll-error backoff ladder.
const MAX_POLL_BACKOFF: Duration = Duration::from_secs(30);
/// Longest a webhook submission waits for its event to be settled.
/// Past it the webhook answers "not accepted"; the event may already
/// be durable, and the mailbox discards Telegram's retry.
const WEBHOOK_ACK_TIMEOUT: Duration = Duration::from_secs(10);
/// Bound on remembered update ids; the set is reset past it (the
/// offset still prevents redelivery).
const SEEN_UPDATES_CAP: usize = 65_536;
/// Consecutive `409 Conflict` answers to `getUpdates` after which the
/// poller stops: another consumer owns the bot, and retrying forever
/// would only fight it.
const MAX_POLL_CONFLICTS: u32 = 5;
/// Longest secret token Telegram accepts for `setWebhook`.
const MAX_WEBHOOK_SECRET_LEN: usize = 256;
/// Update kinds requested while only legacy parsing is available.
const LEGACY_ALLOWED_UPDATES: &[&str] = &["message", "channel_post"];
/// Update kinds requested once the rich identity is configured.
const RICH_ALLOWED_UPDATES: &[&str] = &["message", "channel_post", "callback_query"];
/// Telegram `sendMessage`/`editMessageText` text limit, counted in
/// UTF-16 code units as the Bot API counts them.
const MAX_TEXT_UTF16: usize = 4096;
/// Telegram media caption limit, counted in UTF-16 code units.
const MAX_CAPTION_UTF16: usize = 1024;
/// Maximum message parts reported to the gateway chunker.
const MAX_PARTS: usize = 8;
/// Forum General topic id. `sendMessage` rejects
/// `message_thread_id=1`, so sends omit it, while `sendChatAction`
/// needs it to place typing in General (upstream asymmetry).
const GENERAL_TOPIC_ID: i64 = 1;

/// Decide the 429 wait for one retry.
///
/// Honours the provider `retry_after` only while the cumulative wait
/// stays inside the total budget; returns the wait to sleep, or a
/// platform error once the budget (`waited + retry_after > budget`) or
/// the attempt cap is exhausted.
pub(crate) fn flood_wait(
    waited: Duration,
    retry_after: Duration,
    attempts_done: u32,
    budget: Duration,
    max_retries: u32,
) -> Result<Duration, AdapterError> {
    if attempts_done >= max_retries {
        return Err(AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message: format!(
                "flood control: exhausted {max_retries} retries (retry_after={}s)",
                retry_after.as_secs()
            ),
        });
    }
    if waited.saturating_add(retry_after) > budget {
        return Err(AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message: format!(
                "flood control: retry_after={}s exceeds remaining budget ({}s of {}s used)",
                retry_after.as_secs(),
                waited.as_secs(),
                budget.as_secs()
            ),
        });
    }
    Ok(retry_after)
}

/// Lowercased file extension without the dot (empty when none).
fn ext_lower(name: &str) -> String {
    match name.rsplit_once('.') {
        Some((_, ext)) => ext.to_ascii_lowercase(),
        None => String::new(),
    }
}

/// Final path component of `path` (both separators), for display names
/// and upload filenames — host paths are never echoed in full.
fn base_name(path: &str) -> String {
    let tail = path.rsplit(['/', '\\']).next().unwrap_or(path);
    if tail.is_empty() {
        "file.bin".to_owned()
    } else {
        tail.to_owned()
    }
}

fn mime_for(ext: &str) -> &'static str {
    match ext {
        "jpg" | "jpeg" => "image/jpeg",
        "png" => "image/png",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "mp4" => "video/mp4",
        "mov" => "video/quicktime",
        "webm" => "video/webm",
        "ogg" | "opus" => "audio/ogg",
        "mp3" => "audio/mpeg",
        "m4a" => "audio/mp4",
        "pdf" => "application/pdf",
        _ => "application/octet-stream",
    }
}

/// Bot API method + upload parameter for a media extension. Voice
/// routing mirrors upstream: Ogg/Opus → `sendVoice`, MP3/M4A →
/// `sendAudio`, everything else → `sendDocument`.
fn route_media(voice: bool, ext: &str) -> (&'static str, &'static str) {
    if voice {
        return match ext {
            "ogg" | "opus" => ("sendVoice", "voice"),
            "mp3" | "m4a" => ("sendAudio", "audio"),
            _ => ("sendDocument", "document"),
        };
    }
    match ext {
        "gif" => ("sendAnimation", "animation"),
        "jpg" | "jpeg" | "png" | "webp" => ("sendPhoto", "photo"),
        "mp4" | "mov" | "webm" => ("sendVideo", "video"),
        "ogg" | "opus" => ("sendVoice", "voice"),
        "mp3" | "m4a" => ("sendAudio", "audio"),
        _ => ("sendDocument", "document"),
    }
}

/// How a media message is uploaded.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Upload {
    /// Routed by extension: photo, animation, video, voice, audio or
    /// document.
    Media,
    /// Routed by extension with voice preference.
    Voice,
    /// Always `sendDocument`, so a photo keeps its original bytes and
    /// name instead of being recompressed.
    Document,
}

/// Bot API method + upload parameter for `upload` of a file with
/// extension `ext`.
fn route_upload(upload: Upload, ext: &str) -> (&'static str, &'static str) {
    match upload {
        Upload::Document => ("sendDocument", "document"),
        Upload::Voice => route_media(true, ext),
        Upload::Media => route_media(false, ext),
    }
}

/// Clamp a caption to [`MAX_CAPTION_UTF16`] UTF-16 units, stopping
/// before a scalar that would overflow so a surrogate pair is never
/// split.
fn caption_clamped(caption: Option<&str>) -> Option<String> {
    caption.map(|c| {
        let mut out = String::new();
        let mut used: usize = 0;
        for ch in c.chars() {
            let units = ch.len_utf16();
            if used.saturating_add(units) > MAX_CAPTION_UTF16 {
                break;
            }
            out.push(ch);
            used += units;
        }
        out
    })
}

/// Whether `text` exceeds `max` UTF-16 code units, stopping as
/// soon as the limit is passed.
fn exceeds_utf16(text: &str, max: usize) -> bool {
    let mut units: usize = 0;
    for _ in text.encode_utf16() {
        units += 1;
        if units > max {
            return true;
        }
    }
    false
}

/// Parse an opaque route thread into a Bot API topic id. Absent or
/// empty means no topic; anything else must be a positive integer,
/// refused by name instead of falling back to the parent chat.
fn parse_thread_id(thread: Option<&str>) -> Result<Option<i64>, AdapterError> {
    match thread {
        None | Some("") => Ok(None),
        Some(value) => match value.parse::<i64>() {
            Ok(n) if n > 0 => Ok(Some(n)),
            _ => Err(AdapterError::Malformed {
                platform: PLATFORM.to_owned(),
                detail: "message_thread_id is not a positive integer".to_owned(),
            }),
        },
    }
}

/// Topic for `sendMessage`/media sends: General (`1`) is omitted
/// because the Bot API rejects it on sends.
fn thread_for_send(thread: Option<&str>) -> Result<Option<i64>, AdapterError> {
    Ok(parse_thread_id(thread)?.filter(|n| *n != GENERAL_TOPIC_ID))
}

/// Topic for `sendChatAction`: General (`1`) is retained so the
/// typing indicator lands in the General topic.
fn thread_for_typing(thread: Option<&str>) -> Result<Option<i64>, AdapterError> {
    parse_thread_id(thread)
}

/// Longest `callback_data` the Bot API accepts, in bytes.
const MAX_CALLBACK_DATA_BYTES: usize = 64;

/// First field of every approval button's `callback_data`. The
/// daemon's approval decoder owns the same `ea:<choice>:<id>` format.
const APPROVAL_CALLBACK_PREFIX: &str = "ea";

/// The approval buttons in display order: label, then the `choice`
/// field of `callback_data`. Once, for this session, always, or deny.
const APPROVAL_BUTTONS: [(&str, &str); 4] = [
    ("✅ Once", "once"),
    ("✅ Session", "session"),
    ("✅ Always", "always"),
    ("❌ Deny", "deny"),
];

/// Buttons per keyboard row.
const APPROVAL_BUTTONS_PER_ROW: usize = 2;

/// The `reply_markup` of an approval prompt for request `id`: four
/// inline buttons whose `callback_data` is `ea:<choice>:<id>`, two per
/// row.
///
/// The id must be nonempty ASCII letters, digits, `-` or `_`, so that
/// it cannot add a field to the action, and every action must fit the
/// Bot API's 64 bytes; otherwise the prompt is refused before any
/// request is made, never sent with buttons that cannot decode or that
/// Telegram would reject.
fn approval_keyboard(id: &str) -> Result<Value, AdapterError> {
    let plain = !id.is_empty()
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    if !plain {
        return Err(malformed(
            "approval request id must be nonempty ASCII letters, digits, '-' or '_'",
        ));
    }
    let mut buttons = Vec::with_capacity(APPROVAL_BUTTONS.len());
    for (label, choice) in APPROVAL_BUTTONS {
        let data = format!("{APPROVAL_CALLBACK_PREFIX}:{choice}:{id}");
        if data.len() > MAX_CALLBACK_DATA_BYTES {
            return Err(malformed(
                "approval request id is too long for callback_data",
            ));
        }
        buttons.push(json!({ "text": label, "callback_data": data }));
    }
    let rows: Vec<&[Value]> = buttons.chunks(APPROVAL_BUTTONS_PER_ROW).collect();
    Ok(json!({ "inline_keyboard": rows }))
}

/// The `sendMessage` body for `msg` in `thread_id`, with `reply_markup`
/// when given. Every text send builds its body here, so an approval
/// prompt lands in the same chat, reply target and topic as any other.
fn text_payload(
    msg: &OutboundMessage,
    thread_id: Option<i64>,
    reply_markup: Option<Value>,
) -> Result<Value, AdapterError> {
    let chat = chat_id_json(&msg.chat_id)?;
    let reply_to = parse_reply_to(msg.reply_to.as_deref())?;
    let mut payload = json!({
        "chat_id": chat,
        "text": msg.text,
    });
    if let Some(reply_to) = reply_to {
        payload["reply_to_message_id"] = json!(reply_to);
    }
    if let Some(thread_id) = thread_id {
        payload["message_thread_id"] = json!(thread_id);
    }
    if let Some(reply_markup) = reply_markup {
        payload["reply_markup"] = reply_markup;
    }
    Ok(payload)
}

/// Refuse a route whose chat disagrees with the message chat (or is
/// empty or not a valid chat reference) before any request is made.
fn ensure_route_chat(route_chat: &str, chat_id: &str) -> Result<(), AdapterError> {
    if route_chat.is_empty() || route_chat != chat_id {
        return Err(malformed("route chat does not match message chat"));
    }
    chat_id_json(route_chat).map(drop)
}

/// Percent-decode `%HH` escapes lossily, so a bot token hidden
/// behind percent-encoding in provider detail is detectable.
fn percent_decode_lossy(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = |b: u8| -> Option<u8> {
                match b {
                    b'0'..=b'9' => Some(b - b'0'),
                    b'a'..=b'f' => Some(b - b'a' + 10),
                    b'A'..=b'F' => Some(b - b'A' + 10),
                    _ => None,
                }
            };
            if let (Some(hi), Some(lo)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                out.push(hi * 16 + lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn has_percent_escape(text: &str) -> bool {
    text.as_bytes()
        .windows(3)
        .any(|w| w[0] == b'%' && w[1].is_ascii_hexdigit() && w[2].is_ascii_hexdigit())
}

/// Scrub credential-shaped URL tokens inside provider detail:
/// percent-encoded path/query bytes or a `user:pass@` path shape
/// replace the whole token with `scheme://***`; authority userinfo
/// becomes `***@host`; any query/fragment is dropped. Benign URLs
/// (including a plain `@` in a path segment) pass unchanged.
fn scrub_url_tokens(text: &str) -> String {
    let mut out = text.to_owned();
    let mut search_from = 0;
    while search_from < out.len() {
        let Some(rel) = out[search_from..].find("://") else {
            break;
        };
        let at = search_from + rel;
        let mut scheme_start = at;
        while scheme_start > 0 {
            let prev = out[..scheme_start]
                .chars()
                .next_back()
                .expect("non-empty prefix");
            if prev.is_ascii_alphanumeric() || matches!(prev, '+' | '-' | '.') {
                scheme_start -= prev.len_utf8();
            } else {
                break;
            }
        }
        let rest_from = at + 3;
        let token_end = out[rest_from..]
            .find(|c: char| {
                c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '>' | ')' | ']' | '}')
            })
            .map(|i| rest_from + i)
            .unwrap_or(out.len());
        let url = &out[scheme_start..token_end];
        let replacement = scrub_one_url(url);
        if replacement == url {
            search_from = token_end;
            continue;
        }
        out = format!(
            "{}{}{}",
            &out[..scheme_start],
            replacement,
            &out[token_end..]
        );
        search_from = scheme_start + 3;
    }
    out
}

fn scrub_one_url(url: &str) -> String {
    let Some((scheme, rest)) = url.split_once("://") else {
        return url.to_owned();
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let (authority, after) = rest.split_at(authority_end);
    if has_percent_escape(after) {
        return format!("{scheme}://***");
    }
    let path_end = after.find(['?', '#']).unwrap_or(after.len());
    let (path, _query) = after.split_at(path_end);
    if path.split('/').any(|seg| {
        seg.split_once('@')
            .is_some_and(|(before_at, _)| before_at.contains(':'))
    }) {
        return format!("{scheme}://***");
    }
    let host_part = match authority.find('@') {
        Some(at) => format!("***{}", &authority[at..]),
        None => authority.to_owned(),
    };
    format!("{scheme}://{host_part}{path}")
}

/// Build the platform error for a failed Bot API envelope without
/// relaying credential material the provider echoed back. When the
/// (scrubbed) detail would still expose the bot token — raw or
/// percent-encoded — or URL-shaped credential material that the
/// generic scrub cannot prove clean, only the typed HTTP status
/// code is emitted. Benign descriptions pass through unchanged.
fn provider_error(env: &crate::parse::Envelope, token: &str) -> AdapterError {
    let code_only = || match env.error_code {
        Some(code) => AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message: format!("HTTP {code}"),
        },
        None => AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message: "unknown provider error".to_owned(),
        },
    };
    let Some(desc) = &env.description else {
        return code_only();
    };
    if !token.is_empty() && percent_decode_lossy(desc).contains(token) {
        return code_only();
    }
    let scrubbed = scrub_url_tokens(&desc.replace(token, "***"));
    if !token.is_empty() && percent_decode_lossy(&scrubbed).contains(token) {
        return code_only();
    }
    match env.error_code {
        Some(code) => AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message: format!("HTTP {code}: {scrubbed}"),
        },
        None => AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message: scrubbed,
        },
    }
}

/// Shortest and longest public `@username` body: 5 to 32 characters as
/// issued now, and the legacy handles of 4.
const USERNAME_LEN: std::ops::RangeInclusive<usize> = 4..=32;

/// Whether `chat` is a public `@username`: `@` and [`USERNAME_LEN`] ASCII
/// letters, digits or underscores.
fn is_username(chat: &str) -> bool {
    chat.strip_prefix('@').is_some_and(|name| {
        USERNAME_LEN.contains(&name.len())
            && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    })
}

/// Whether `text` is written as a decimal integer: ASCII digits after an
/// optional minus sign. It may still be out of range.
fn is_decimal(text: &str) -> bool {
    let digits = text.strip_prefix('-').unwrap_or(text);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

/// Read a stored delivery target: `<chat id>`, `<chat id>:<topic id>` or
/// `@username`. Ids come out in canonical decimal form. An error never
/// repeats the target.
///
/// A topic may only be given by its number. Telegram has no lookup from a
/// topic's name to its id and this adapter keeps no such binding, so a name
/// is refused; the chat without it would be another conversation.
fn parse_delivery_target(target: &str) -> Result<Route, AdapterError> {
    let target = target.trim();
    let (chat, topic) = match target.split_once(':') {
        Some((chat, topic)) => (chat, Some(topic)),
        None => (target, None),
    };
    let route = |chat: String, kind: Kind, thread: Option<String>| Route {
        chat,
        kind,
        thread,
        scope: None,
    };
    if is_username(chat) {
        return match topic {
            None => Ok(route(chat.to_owned(), Kind::Group, None)),
            Some(_) => Err(malformed("a delivery target @username takes no topic")),
        };
    }
    let id = Some(chat)
        .filter(|chat| is_decimal(chat))
        .and_then(|chat| chat.parse::<i64>().ok())
        .filter(|id| *id != 0)
        .ok_or_else(|| {
            malformed("the delivery target is neither a non-zero integer chat id nor an @username")
        })?;
    // Private chats are the only positive ids. A topic keeps its chat's
    // kind, as in the route of an inbound message.
    let kind = if id > 0 { Kind::Dm } else { Kind::Group };
    let Some(topic) = topic else {
        return Ok(route(id.to_string(), kind, None));
    };
    if topic.trim().is_empty() {
        return Err(malformed("the delivery target names no topic after ':'"));
    }
    if topic.contains(':') {
        return Err(malformed("the delivery target has more than one ':'"));
    }
    if !is_decimal(topic) {
        return Err(malformed(
            "the topic name of the delivery target is not bound to a topic; use the topic's number",
        ));
    }
    let topic = topic
        .parse::<i64>()
        .ok()
        .filter(|topic| *topic > 0)
        .ok_or_else(|| malformed("the delivery target topic is not a positive integer"))?;
    Ok(route(id.to_string(), kind, Some(topic.to_string())))
}

fn malformed(detail: &str) -> AdapterError {
    AdapterError::Malformed {
        platform: PLATFORM.to_owned(),
        detail: detail.to_owned(),
    }
}

/// Validate a chat reference and render it as the Bot API expects:
/// a non-zero integer (supergroup and channel ids are negative), or a
/// public `@username`. Anything else is refused before a request, a
/// lock or any file access, so garbage never reaches the wire.
fn chat_id_json(chat_id: &str) -> Result<Value, AdapterError> {
    if let Ok(n) = chat_id.parse::<i64>() {
        return if n == 0 {
            Err(malformed("chat_id must not be zero"))
        } else {
            Ok(json!(n))
        };
    }
    if is_username(chat_id) {
        Ok(json!(chat_id))
    } else {
        Err(malformed(
            "chat_id is neither a non-zero integer nor an @username",
        ))
    }
}

/// A validated chat as multipart form text (integers normalised).
fn chat_id_form_text(chat_id: &str) -> Result<String, AdapterError> {
    Ok(match chat_id_json(chat_id)? {
        Value::String(name) => name,
        other => other.to_string(),
    })
}

/// A Telegram message id: a positive integer.
fn parse_message_id(message_id: &str) -> Result<i64, AdapterError> {
    match message_id.parse::<i64>() {
        Ok(n) if n > 0 => Ok(n),
        _ => Err(malformed("message_id is not a positive integer")),
    }
}

/// The reply anchor, when present, is a message id: an invalid one is
/// refused instead of being silently dropped.
fn parse_reply_to(reply_to: Option<&str>) -> Result<Option<i64>, AdapterError> {
    reply_to
        .map(|id| {
            parse_message_id(id).map_err(|_| malformed("reply_to is not a positive message id"))
        })
        .transpose()
}

/// Shared state cloned into the polling task.
struct Shared {
    config: TelegramConfig,
    client: reqwest::Client,
    generation: AtomicU64,
    closed: AtomicBool,
    offset: AtomicI64,
    inbox_tx: mpsc::Sender<InboxItem>,
    seen_updates: Mutex<HashSet<i64>>,
    /// `(bot_id, username, require_mention, free)` for rich parsing;
    /// `None` until ingress is started. Read as a snapshot.
    identity: std::sync::Mutex<IdentitySnapshot>,
    /// The single outstanding acknowledgment held by the consumer.
    acks: AckSlot,
    /// Woken on every generation bump (start or shutdown) so fenced
    /// waits re-check [`Shared::is_current`].
    stop: Notify,
    /// Updates that failed to parse; contents are never logged.
    malformed: AtomicU64,
    /// Wakes receivers blocked in `next_event` / `next_inbound` when
    /// ingress closes (quiesce, poll failure) or the adapter shuts down.
    receivers: Notify,
    /// Set by quiesce or a fatal poll failure: no new updates are taken
    /// in, and receivers drain what is queued, then see `None`.
    ingress_closed: AtomicBool,
    /// Why the poller stopped for good (token-free), for supervision.
    poll_failure: std::sync::Mutex<Option<String>>,
}

impl Shared {
    fn method_url(&self, method: &str) -> String {
        format!(
            "{}/bot{}/{}",
            self.config.base_url, self.config.token, method
        )
    }

    /// `generation` is current while the adapter is open, its ingress
    /// is open, and no later start or stop fenced it.
    fn is_current(&self, generation: u64) -> bool {
        !self.closed.load(Ordering::SeqCst)
            && !self.ingress_closed.load(Ordering::SeqCst)
            && self.generation.load(Ordering::SeqCst) == generation
    }

    fn ingress_is_closed(&self) -> bool {
        self.ingress_closed.load(Ordering::SeqCst)
    }

    /// Wake every receiver, including one that has not parked yet:
    /// `notify_one` stores a permit for the latter.
    fn wake_receivers(&self) {
        self.receivers.notify_one();
        self.receivers.notify_waiters();
    }

    fn poll_failure(&self) -> Option<String> {
        self.poll_failure
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn set_poll_failure(&self, reason: Option<String>) {
        *self
            .poll_failure
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = reason;
    }

    /// Record a fatal poll failure of `generation`: stop intake, wake
    /// receivers so the next empty receive returns `None`, and keep the
    /// reason for supervision. A fenced (stale) poller changes nothing.
    fn fail_poll(&self, generation: u64, reason: String) {
        if !self.is_current(generation) {
            return;
        }
        self.set_poll_failure(Some(reason));
        self.ingress_closed.store(true, Ordering::SeqCst);
        self.stop.notify_waiters();
        self.wake_receivers();
    }

    /// Snapshot of the rich-parsing identity.
    fn identity(&self) -> IdentitySnapshot {
        self.identity
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn count_malformed(&self) {
        self.malformed.fetch_add(1, Ordering::Relaxed);
    }

    /// Await `fut` while `generation` stays current. Returns `None`
    /// once the generation is fenced or the adapter shuts down; the
    /// stop notification is armed before each check, so a bump racing
    /// the check is never missed.
    async fn fenced<F: Future>(&self, generation: u64, fut: F) -> Option<F::Output> {
        let mut fut = std::pin::pin!(fut);
        loop {
            let stop = self.stop.notified();
            let mut stop = std::pin::pin!(stop);
            stop.as_mut().enable();
            if !self.is_current(generation) {
                return None;
            }
            tokio::select! {
                out = fut.as_mut() => return Some(out),
                () = stop.as_mut() => {}
            }
        }
    }
}

/// How `start` takes updates in, chosen by [`TelegramConfig::webhook_url`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IntakeMode {
    Polling,
    Webhook,
}

/// Telegram Bot API adapter implementing [`PlatformAdapter`].
pub struct TelegramAdapter {
    shared: Arc<Shared>,
    /// Receiver end of the inbound channel, behind a mutex because
    /// `next_event`/`next_inbound` take `&self`.
    inbox_rx: Mutex<mpsc::Receiver<InboxItem>>,
    /// The poll task, owned so quiesce can cancel and join it.
    poll_task: std::sync::Mutex<Option<JoinHandle<()>>>,
    /// Intake mode of the running `start`, `None` when stopped.
    mode: std::sync::Mutex<Option<IntakeMode>>,
    /// Serialises concurrent `start` calls (idempotence).
    start_gate: Mutex<()>,
    /// Per-chat outbound locks: one in-flight send per chat, parallel
    /// across chats (per-chat FIFO).
    chat_locks: Mutex<HashMap<String, Arc<Mutex<()>>>>,
}

impl TelegramAdapter {
    /// Build an adapter from explicit config. The HTTP client is built
    /// here; no network I/O happens until `send`/`start_polling`.
    ///
    /// # Errors
    /// [`AdapterError::Unavailable`] when the token is empty or the HTTP
    /// client cannot be constructed.
    pub fn new(config: TelegramConfig) -> Result<Self, AdapterError> {
        if config.token.trim().is_empty() {
            return Err(AdapterError::Unavailable(
                "telegram bot token is empty".to_owned(),
            ));
        }
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            // The bot token rides in the URL path; never follow a
            // redirect with it to a different origin.
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| AdapterError::Unavailable(format!("http client build failed: {e}")))?;
        let (tx, rx) = mpsc::channel(INBOX_CAPACITY);
        Ok(Self {
            shared: Arc::new(Shared {
                config,
                client,
                generation: AtomicU64::new(0),
                closed: AtomicBool::new(false),
                offset: AtomicI64::new(0),
                inbox_tx: tx,
                seen_updates: Mutex::new(HashSet::new()),
                identity: std::sync::Mutex::new(None),
                acks: AckSlot::default(),
                stop: Notify::new(),
                malformed: AtomicU64::new(0),
                receivers: Notify::new(),
                ingress_closed: AtomicBool::new(false),
                poll_failure: std::sync::Mutex::new(None),
            }),
            inbox_rx: Mutex::new(rx),
            poll_task: std::sync::Mutex::new(None),
            mode: std::sync::Mutex::new(None),
            start_gate: Mutex::new(()),
            chat_locks: Mutex::new(HashMap::new()),
        })
    }

    /// Convenience constructor: explicit token + injectable base URL.
    ///
    /// # Errors
    /// Same as [`TelegramAdapter::new`].
    pub fn with_token_and_base_url(
        token: impl Into<String>,
        base_url: impl Into<String>,
    ) -> Result<Self, AdapterError> {
        Self::new(TelegramConfig::new(token).with_base_url(base_url))
    }

    /// Config-driven constructor reading `TELEGRAM_BOT_TOKEN` from the
    /// environment.
    ///
    /// # Errors
    /// Same as [`TelegramConfig::from_env`] and [`TelegramAdapter::new`].
    pub fn from_env() -> Result<Self, AdapterError> {
        Self::new(TelegramConfig::from_env()?)
    }

    /// The config this adapter was built with.
    pub fn config(&self) -> &TelegramConfig {
        &self.shared.config
    }

    /// Start (or restart) the `getUpdates` long-polling task.
    ///
    /// Each start bumps the generation, fencing any previous poller:
    /// the stale task observes the mismatch and exits without
    /// delivering, and its handle is aborted. Calling `start_polling`
    /// after `shutdown` or a quiesce reopens the adapter with a fresh
    /// generation. This is the legacy entry point: it performs no
    /// identity check and no webhook handling; prefer
    /// [`PlatformAdapter::start`].
    pub fn start_polling(&self) {
        self.reopen_ingress();
        self.set_mode(Some(IntakeMode::Polling));
        self.spawn_poller();
    }

    /// Why the poller stopped for good: an HTTP 401 or five
    /// consecutive 409 conflicts, or a panic of the poll task. Never
    /// contains the token. Cleared by the next successful start.
    pub fn poll_failure(&self) -> Option<String> {
        self.shared.poll_failure()
    }

    fn set_mode(&self, mode: Option<IntakeMode>) {
        *self
            .mode
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = mode;
    }

    fn current_mode(&self) -> Option<IntakeMode> {
        *self
            .mode
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn take_poll_task(&self) -> Option<JoinHandle<()>> {
        self.poll_task
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }

    /// Open the adapter and its ingress and forget an earlier failure.
    fn reopen_ingress(&self) {
        self.shared.closed.store(false, Ordering::SeqCst);
        self.shared.ingress_closed.store(false, Ordering::SeqCst);
        self.shared.set_poll_failure(None);
    }

    /// Fence the previous generation and spawn a poller for the new
    /// one, owning its handle. The previous task, if any, is aborted.
    fn spawn_poller(&self) {
        let generation = self.shared.generation.fetch_add(1, Ordering::SeqCst) + 1;
        // Wake the previous poller out of any fenced wait.
        self.shared.stop.notify_waiters();
        let shared = Arc::clone(&self.shared);
        let handle = tokio::spawn(async move {
            poll_loop(shared, generation).await;
        });
        let previous = self
            .poll_task
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .replace(handle);
        if let Some(previous) = previous {
            previous.abort();
        }
    }

    /// Whether a `start` for `mode` is already in effect.
    fn is_running(&self, mode: IntakeMode) -> bool {
        if self.shared.closed.load(Ordering::SeqCst) || self.shared.ingress_is_closed() {
            return false;
        }
        if self.current_mode() != Some(mode) {
            return false;
        }
        match mode {
            IntakeMode::Webhook => true,
            IntakeMode::Polling => self
                .poll_task
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_ref()
                .is_some_and(|task| !task.is_finished()),
        }
    }

    /// Ask `getMe` who the token belongs to and require a bot whose id
    /// is the numeric prefix of the configured token.
    async fn fetch_identity(&self) -> Result<Identity, AdapterError> {
        let me = self.call_with_flood("getMe", json!({})).await?;
        let identity_error = |detail: &str| {
            AdapterError::Unavailable(format!("telegram identity check failed: {detail}"))
        };
        if me.get("is_bot").and_then(Value::as_bool) != Some(true) {
            return Err(identity_error("getMe did not describe a bot account"));
        }
        let id = me
            .get("id")
            .and_then(Value::as_i64)
            .filter(|id| *id > 0)
            .ok_or_else(|| identity_error("getMe returned no usable bot id"))?;
        let token_prefix = self.shared.config.token.split(':').next().unwrap_or("");
        if token_prefix != id.to_string() {
            return Err(identity_error(
                "getMe id does not match the configured token",
            ));
        }
        let username = me
            .get("username")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| identity_error("getMe returned no username"))?;
        Ok(Identity {
            bot_id: id.to_string(),
            username: username.to_owned(),
            require_mention: self.shared.config.require_mention,
            free: self.shared.config.free_response_chats.clone(),
        })
    }

    /// Register the webhook: `url` receives updates carrying `secret`.
    /// Telegram must answer `true`.
    async fn register_webhook(&self, url: &str, secret: &str) -> Result<(), AdapterError> {
        let payload = json!({
            "url": url,
            "secret_token": secret,
            "allowed_updates": RICH_ALLOWED_UPDATES,
            "max_connections": 1,
            "drop_pending_updates": false,
        });
        match self.call_with_flood("setWebhook", payload).await? {
            Value::Bool(true) => Ok(()),
            _ => Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: "setWebhook was not acknowledged".to_owned(),
            }),
        }
    }

    /// The step of `start` that needs the network once the identity is
    /// verified and ingress is open.
    async fn begin_intake(
        &self,
        hook: Option<(&str, &str)>,
        epoch: u64,
    ) -> Result<(), AdapterError> {
        let fenced =
            || AdapterError::Unavailable("telegram adapter was stopped while starting".to_owned());
        match hook {
            Some((url, secret)) => {
                self.register_webhook(url, secret).await?;
                if self.shared.generation.load(Ordering::SeqCst) != epoch {
                    return Err(fenced());
                }
            }
            None => {
                // Pending updates are kept: a restart must not drop work.
                self.call_with_flood("deleteWebhook", json!({"drop_pending_updates": false}))
                    .await?;
                if self.shared.generation.load(Ordering::SeqCst) != epoch {
                    return Err(fenced());
                }
                self.spawn_poller();
            }
        }
        Ok(())
    }

    /// Webhook-mode entry point: verify the secret-token header, parse
    /// the update body, and enqueue the inbound message for
    /// `next_inbound`. Intended to be called from the gateway's
    /// `/webhooks/telegram` HTTP handler.
    ///
    /// Returns the parsed message when the update carried one.
    ///
    /// # Errors
    /// [`AdapterError::Platform`] on secret mismatch (including when no
    /// secret is configured — fail closed);
    /// [`AdapterError::Malformed`] on an unparseable body;
    /// [`AdapterError::Unavailable`] when the adapter is shut down.
    pub async fn handle_webhook_update(
        &self,
        presented_secret: Option<&str>,
        body: &[u8],
    ) -> Result<Option<InboundMessage>, AdapterError> {
        self.ensure_ingress_open()?;
        let expected = self.shared.config.webhook_secret.as_deref().unwrap_or("");
        let inbound = handle_webhook_payload(expected, presented_secret, body)?;
        if let Some(msg) = &inbound {
            // Legacy ingress is unacknowledged: nothing waits on it,
            // so a consumer that never settles cannot deadlock it.
            let item = InboxItem {
                event: Event::legacy(msg.clone()),
                ack: None,
            };
            self.shared
                .inbox_tx
                .send(item)
                .await
                .map_err(|_| AdapterError::Unavailable("inbound channel closed".to_owned()))?;
        }
        Ok(inbound)
    }

    /// Rich webhook ingress: parse one Bot API `Update` with the
    /// configured identity and wait until the consumer settles it.
    ///
    /// Returns `Ok(true)` once the event is accepted, and for update
    /// kinds outside the supported subset (nothing to deliver).
    /// Returns `Ok(false)` when the inbox is full or closed, the
    /// settlement is negative or lost, the adapter is fenced or shut
    /// down while waiting, or no settlement arrives within
    /// [`WEBHOOK_ACK_TIMEOUT`]. A timed-out event may already be
    /// durable; the mailbox discards the provider's retry. The secret
    /// header is verified by the caller.
    ///
    /// # Errors
    /// [`AdapterError::Unavailable`] when the adapter is shut down or
    /// its identity is not configured yet (fail closed before start);
    /// [`AdapterError::Malformed`] when the update is malformed.
    pub async fn submit_update(&self, v: Value) -> Result<bool, AdapterError> {
        self.ensure_ingress_open()?;
        let generation = self.shared.generation.load(Ordering::SeqCst);
        let Some(identity) = self.shared.identity() else {
            return Err(AdapterError::Unavailable(
                "telegram ingress is not started".to_owned(),
            ));
        };
        let event = match parse_rich(&identity, &v) {
            Ok(Some(event)) => event,
            Ok(None) => return Ok(true),
            Err(err) => {
                self.shared.count_malformed();
                return Err(err);
            }
        };
        let (tx, rx) = oneshot::channel();
        let item = InboxItem {
            event,
            ack: Some(tx),
        };
        if self.shared.inbox_tx.try_send(item).is_err() {
            return Ok(false);
        }
        let waited = self
            .shared
            .fenced(generation, tokio::time::timeout(WEBHOOK_ACK_TIMEOUT, rx))
            .await;
        Ok(matches!(waited, Some(Ok(Ok(true)))))
    }

    /// Updates that failed to parse since construction. Their
    /// contents are never logged; only this count is kept.
    pub fn malformed_updates(&self) -> u64 {
        self.shared.malformed.load(Ordering::Relaxed)
    }

    /// Take the next queued item. Returns `None` once the adapter is
    /// shut down, and once ingress is closed (quiesce or a fatal poll
    /// failure) with nothing left queued. A receiver blocked on an
    /// empty inbox is woken by either.
    async fn recv_item(&self) -> Option<InboxItem> {
        loop {
            if self.shared.closed.load(Ordering::SeqCst) {
                return None;
            }
            let mut rx = self.inbox_rx.lock().await;
            if self.shared.ingress_is_closed() {
                return rx.try_recv().ok();
            }
            tokio::select! {
                // Re-check the flags at the top of the loop;
                // `wake_receivers` stores a permit so a wake that
                // raced ahead of this call is not lost.
                () = self.shared.receivers.notified() => {}
                item = rx.recv() => return item,
            }
        }
    }

    async fn chat_lock(&self, chat_id: &str) -> Arc<Mutex<()>> {
        let mut map = self.chat_locks.lock().await;
        map.entry(chat_id.to_owned())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }

    /// One `sendMessage` attempt (no flood retry). Returns the decoded
    /// envelope on HTTP success; transport failures are platform errors.
    async fn post_once(
        &self,
        method: &str,
        payload: Value,
    ) -> Result<crate::parse::Envelope, AdapterError> {
        let url = self.shared.method_url(method);
        let resp = self
            .shared
            .client
            .post(&url)
            .json(&payload)
            .send()
            .await
            .map_err(|e| {
                // Never interpolate the reqwest error itself: its
                // Display embeds the full request URL, whose path
                // contains the bot token.
                let kind = if e.is_timeout() {
                    "timeout"
                } else if e.is_connect() {
                    "connect failure"
                } else if e.is_request() {
                    "request failure"
                } else {
                    "transport failure"
                };
                AdapterError::Platform {
                    platform: PLATFORM.to_owned(),
                    message: format!("transport error calling {method}: {kind}"),
                }
            })?;
        if resp.status().is_redirection() {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: format!(
                    "redirect refused calling {method}: HTTP {}",
                    resp.status().as_u16()
                ),
            });
        }
        let body = resp.text().await.map_err(|_| AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message: format!("reading {method} response failed"),
        })?;
        let value: Value = serde_json::from_str(&body).map_err(|e| AdapterError::Malformed {
            platform: PLATFORM.to_owned(),
            detail: format!("{method} response is not valid JSON: {e}"),
        })?;
        parse_envelope_value(&value)
    }

    /// Refuse webhook ingress once the adapter is shut down or its
    /// ingress is closing; the message says to retry, so the provider
    /// redelivers to the restarted adapter.
    fn ensure_ingress_open(&self) -> Result<(), AdapterError> {
        self.ensure_open()?;
        if self.shared.ingress_is_closed() {
            return Err(AdapterError::Unavailable(
                "telegram ingress is closing; retry later".to_owned(),
            ));
        }
        Ok(())
    }

    fn ensure_open(&self) -> Result<(), AdapterError> {
        if self.shared.closed.load(Ordering::SeqCst) {
            return Err(AdapterError::Unavailable(
                "telegram adapter is shut down".to_owned(),
            ));
        }
        Ok(())
    }

    /// JSON Bot API call with the same 429 flood budget as `send`.
    /// Returns the envelope `result` value (`true` for boolean APIs).
    async fn call_with_flood(&self, method: &str, payload: Value) -> Result<Value, AdapterError> {
        let mut waited = Duration::ZERO;
        let mut flood_retries: u32 = 0;
        loop {
            let envelope = self.post_once(method, payload.clone()).await?;
            match envelope.result {
                Some(result) => return Ok(result),
                None => {
                    let retry_after = envelope.retry_after.map(Duration::from_secs);
                    let is_flood = envelope.error_code == Some(429) || retry_after.is_some();
                    if is_flood {
                        let wait = retry_after.unwrap_or(Duration::from_secs(1));
                        let nap = flood_wait(
                            waited,
                            wait,
                            flood_retries,
                            self.shared.config.flood_budget,
                            self.shared.config.max_flood_retries,
                        )?;
                        flood_retries += 1;
                        waited = waited.saturating_add(nap);
                        tokio::time::sleep(nap).await;
                        continue;
                    }
                    return Err(provider_error(&envelope, &self.shared.config.token));
                }
            }
        }
    }

    /// One multipart upload attempt (no flood retry). The request URL
    /// embeds the bot token, so transport errors are reduced to a
    /// kind string like in `post_once`.
    async fn post_multipart_once(
        &self,
        method: &str,
        form: reqwest::multipart::Form,
    ) -> Result<crate::parse::Envelope, AdapterError> {
        let url = self.shared.method_url(method);
        let resp = self
            .shared
            .client
            .post(&url)
            .multipart(form)
            .send()
            .await
            .map_err(|e| {
                let kind = if e.is_timeout() {
                    "timeout"
                } else if e.is_connect() {
                    "connect failure"
                } else if e.is_request() {
                    "request failure"
                } else {
                    "transport failure"
                };
                AdapterError::Platform {
                    platform: PLATFORM.to_owned(),
                    message: format!("transport error calling {method}: {kind}"),
                }
            })?;
        if resp.status().is_redirection() {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: format!(
                    "redirect refused calling {method}: HTTP {}",
                    resp.status().as_u16()
                ),
            });
        }
        let body = resp.text().await.map_err(|_| AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message: format!("reading {method} response failed"),
        })?;
        let value: Value = serde_json::from_str(&body).map_err(|e| AdapterError::Malformed {
            platform: PLATFORM.to_owned(),
            detail: format!("{method} response is not valid JSON: {e}"),
        })?;
        parse_envelope_value(&value)
    }

    /// Multipart media upload with flood retry; the form is rebuilt
    /// from the owned bytes on every attempt.
    #[allow(clippy::too_many_arguments)]
    async fn upload_media(
        &self,
        method: &str,
        param: &str,
        chat_id: &str,
        file_name: &str,
        bytes: &[u8],
        caption: Option<&str>,
        reply_to: Option<i64>,
        thread_id: Option<i64>,
    ) -> Result<Value, AdapterError> {
        let ext = ext_lower(file_name);
        let mut waited = Duration::ZERO;
        let mut flood_retries: u32 = 0;
        loop {
            let file_part = reqwest::multipart::Part::bytes(bytes.to_vec())
                .file_name(file_name.to_owned())
                .mime_str(mime_for(&ext))
                .unwrap_or_else(|_| {
                    reqwest::multipart::Part::bytes(bytes.to_vec()).file_name(file_name.to_owned())
                });
            let mut form = reqwest::multipart::Form::new()
                .text("chat_id", chat_id.to_owned())
                .part(param.to_owned(), file_part);
            if let Some(caption) = caption {
                form = form.text("caption", caption.to_owned());
            }
            if let Some(reply_to) = reply_to {
                form = form.text("reply_to_message_id", reply_to.to_string());
            }
            if let Some(thread_id) = thread_id {
                form = form.text("message_thread_id", thread_id.to_string());
            }
            let envelope = self.post_multipart_once(method, form).await?;
            match envelope.result {
                Some(result) => return Ok(result),
                None => {
                    let retry_after = envelope.retry_after.map(Duration::from_secs);
                    let is_flood = envelope.error_code == Some(429) || retry_after.is_some();
                    if is_flood {
                        let wait = retry_after.unwrap_or(Duration::from_secs(1));
                        let nap = flood_wait(
                            waited,
                            wait,
                            flood_retries,
                            self.shared.config.flood_budget,
                            self.shared.config.max_flood_retries,
                        )?;
                        flood_retries += 1;
                        waited = waited.saturating_add(nap);
                        tokio::time::sleep(nap).await;
                        continue;
                    }
                    return Err(provider_error(&envelope, &self.shared.config.token));
                }
            }
        }
    }

    /// Resolve `FilePath`/`Bytes` sources to owned bytes + file name.
    async fn media_bytes(&self, msg: &MediaMessage) -> Result<(Vec<u8>, String), AdapterError> {
        match &msg.source {
            MediaSource::FilePath(path) => {
                let file_name = msg.file_name.clone().unwrap_or_else(|| base_name(path));
                let bytes = tokio::fs::read(path)
                    .await
                    .map_err(|e| AdapterError::Platform {
                        platform: PLATFORM.to_owned(),
                        message: format!(
                            "cannot read media file {}: {}",
                            base_name(path),
                            e.kind()
                        ),
                    })?;
                Ok((bytes, file_name))
            }
            MediaSource::Bytes(bytes) => Ok((
                bytes.clone(),
                msg.file_name
                    .clone()
                    .unwrap_or_else(|| "file.bin".to_owned()),
            )),
            MediaSource::Url(_) => Err(AdapterError::Malformed {
                platform: PLATFORM.to_owned(),
                detail: "media_bytes called on a Url source".to_owned(),
            }),
        }
    }

    /// Shared body of `send_media`/`send_voice`/`document_to`: URL
    /// sources ride the JSON Bot API (Telegram fetches them);
    /// local/in-memory sources upload as multipart. Extension routing
    /// mirrors upstream; [`Upload::Document`] always uses `sendDocument`.
    async fn send_media_inner(
        &self,
        msg: &MediaMessage,
        upload: Upload,
        thread_id: Option<i64>,
    ) -> Result<ReceiptId, AdapterError> {
        let chat = chat_id_json(&msg.chat_id)?;
        let reply_to = parse_reply_to(msg.reply_to.as_deref())?;
        let caption = caption_clamped(msg.caption.as_deref());
        if let MediaSource::Url(url) = &msg.source {
            if url.trim().is_empty() {
                return Err(AdapterError::Platform {
                    platform: PLATFORM.to_owned(),
                    message: "empty media url".to_owned(),
                });
            }
            let name = msg
                .file_name
                .clone()
                .unwrap_or_else(|| base_name(url.split(['?', '#']).next().unwrap_or(url)));
            let (method, param) = route_upload(upload, &ext_lower(&name));
            let mut payload = json!({
                "chat_id": chat,
                param: url,
            });
            if let Some(caption) = &caption {
                payload["caption"] = json!(caption);
            }
            if let Some(reply_to) = reply_to {
                payload["reply_to_message_id"] = json!(reply_to);
            }
            if let Some(thread_id) = thread_id {
                payload["message_thread_id"] = json!(thread_id);
            }
            let result = self.call_with_flood(method, payload).await?;
            return receipt_from_send_result(&result);
        }
        let (bytes, file_name) = self.media_bytes(msg).await?;
        let (method, param) = route_upload(upload, &ext_lower(&file_name));
        let result = self
            .upload_media(
                method,
                param,
                &chat_id_form_text(&msg.chat_id)?,
                &file_name,
                &bytes,
                caption.as_deref(),
                reply_to,
                thread_id,
            )
            .await?;
        receipt_from_send_result(&result)
    }

    fn message_id_json(message_id: &str) -> Result<Value, AdapterError> {
        parse_message_id(message_id).map(Value::from)
    }

    async fn send_inner(
        &self,
        msg: &OutboundMessage,
        thread_id: Option<i64>,
    ) -> Result<ReceiptId, AdapterError> {
        self.send_text_inner(msg, thread_id, None).await
    }

    /// One `sendMessage`, with an inline keyboard when `reply_markup`
    /// is given. Callers hold the per-chat lock.
    async fn send_text_inner(
        &self,
        msg: &OutboundMessage,
        thread_id: Option<i64>,
        reply_markup: Option<Value>,
    ) -> Result<ReceiptId, AdapterError> {
        if msg.text.is_empty() {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: "cannot send empty text".to_owned(),
            });
        }
        if exceeds_utf16(&msg.text, MAX_TEXT_UTF16) {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: format!(
                    "text exceeds {MAX_TEXT_UTF16} UTF-16 units; chunking is not implemented in this adapter"
                ),
            });
        }
        let payload = text_payload(msg, thread_id, reply_markup)?;
        let result = self.call_with_flood("sendMessage", payload).await?;
        receipt_from_send_result(&result)
    }

    /// One `sendChatAction` typing poke, optionally in a topic.
    /// Callers hold the per-chat lock when the routed verb requires
    /// it; the legacy [`PlatformAdapter::send_typing`] does not lock.
    async fn send_typing_inner(
        &self,
        chat_id: &str,
        thread_id: Option<i64>,
    ) -> Result<(), AdapterError> {
        let mut payload = json!({
            "chat_id": chat_id_json(chat_id)?,
            "action": "typing",
        });
        if let Some(thread_id) = thread_id {
            payload["message_thread_id"] = json!(thread_id);
        }
        self.call_with_flood("sendChatAction", payload).await?;
        Ok(())
    }
}

#[async_trait]
impl PlatformAdapter for TelegramAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.shared.closed.load(Ordering::SeqCst) {
            return Err(AdapterError::Unavailable(
                "telegram adapter is shut down".to_owned(),
            ));
        }
        chat_id_json(&msg.chat_id)?;
        // Per-chat FIFO: the lock is held for the whole send (including
        // flood sleeps), so sends to one chat complete in submission
        // order while different chats proceed in parallel.
        let lock = self.chat_lock(&msg.chat_id).await;
        let _guard = lock.lock().await;
        self.send_inner(msg, None).await
    }

    /// Legacy receive: an acknowledged item is settled as accepted
    /// immediately, so producers never wait on a consumer that has no
    /// settlement step.
    async fn next_inbound(&self) -> Option<InboundMessage> {
        self.recv_item()
            .await
            .map(|item| accept_immediately(item).msg)
    }

    /// Rich receive. The item's acknowledgment is installed as the
    /// single outstanding one synchronously, in the same poll that
    /// takes it off the channel, so cancelling this future can never
    /// strand an acknowledgment. Report the outcome with
    /// [`PlatformAdapter::settled`].
    async fn next_event(&self) -> Option<Event> {
        let item = self.recv_item().await?;
        if self.shared.closed.load(Ordering::SeqCst) {
            // Shut down while queued: reject it so the producer (if
            // still waiting) does not count it as delivered.
            if let Some(ack) = item.ack {
                let _ = ack.send(false);
            }
            return None;
        }
        Some(self.shared.acks.install(item))
    }

    /// Signal the outstanding acknowledgment when `event_id` matches
    /// it; any other id (a legacy event, a stale or repeated
    /// settlement) changes nothing.
    async fn settled(&self, event_id: &str, accepted: bool) {
        self.shared.acks.settle(event_id, accepted);
    }

    fn capabilities(&self) -> AdapterCapabilities {
        AdapterCapabilities {
            text_send: true,
            media_send: true,
            voice_send: true,
            edit_message: true,
            delete_message: true,
            typing: true,
            reactions: true,
            chat_info: true,
        }
    }

    async fn send_media(&self, msg: &MediaMessage) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        chat_id_json(&msg.chat_id)?;
        let lock = self.chat_lock(&msg.chat_id).await;
        let _guard = lock.lock().await;
        self.send_media_inner(msg, Upload::Media, None).await
    }

    async fn send_voice(&self, msg: &MediaMessage) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        chat_id_json(&msg.chat_id)?;
        let lock = self.chat_lock(&msg.chat_id).await;
        let _guard = lock.lock().await;
        self.send_media_inner(msg, Upload::Voice, None).await
    }

    fn limits(&self) -> Limits {
        Limits {
            text: MAX_TEXT_UTF16,
            caption: MAX_CAPTION_UTF16,
            utf16: true,
            max_parts: Some(MAX_PARTS),
        }
    }

    /// Send text to `route`, carrying its topic when present. The
    /// per-chat lock is taken exactly once here and the inner send
    /// runs under it; a mismatched chat or a non-positive topic is
    /// refused before any request, never retried in the parent chat.
    async fn send_to(
        &self,
        route: &Route,
        msg: &OutboundMessage,
    ) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        ensure_route_chat(&route.chat, &msg.chat_id)?;
        let thread_id = thread_for_send(route.thread.as_deref())?;
        let lock = self.chat_lock(&route.chat).await;
        let _guard = lock.lock().await;
        self.send_inner(msg, thread_id).await
    }

    /// Send an approval prompt to `route` with Once, Session, Always and
    /// Deny buttons for request `id`, in the route's topic and under
    /// exactly one per-chat lock. The keyboard is built, and the id
    /// checked, before any request is made.
    async fn approval_to(
        &self,
        route: &Route,
        msg: &OutboundMessage,
        id: &str,
    ) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        ensure_route_chat(&route.chat, &msg.chat_id)?;
        let thread_id = thread_for_send(route.thread.as_deref())?;
        let keyboard = approval_keyboard(id)?;
        let lock = self.chat_lock(&route.chat).await;
        let _guard = lock.lock().await;
        self.send_text_inner(msg, thread_id, Some(keyboard)).await
    }

    /// Send media or voice to `route` with its topic, under exactly
    /// one per-chat lock.
    async fn media_to(
        &self,
        route: &Route,
        msg: &MediaMessage,
        voice: bool,
    ) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        ensure_route_chat(&route.chat, &msg.chat_id)?;
        let thread_id = thread_for_send(route.thread.as_deref())?;
        let upload = if voice { Upload::Voice } else { Upload::Media };
        let lock = self.chat_lock(&route.chat).await;
        let _guard = lock.lock().await;
        self.send_media_inner(msg, upload, thread_id).await
    }

    /// Send `msg` to `route` as a document with `sendDocument`, even
    /// when it is a photo, video or audio file, keeping its file name and
    /// topic, under exactly one per-chat lock. A mismatched chat or a
    /// bad topic is refused before any request.
    async fn document_to(
        &self,
        route: &Route,
        msg: &MediaMessage,
    ) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        ensure_route_chat(&route.chat, &msg.chat_id)?;
        let thread_id = thread_for_send(route.thread.as_deref())?;
        let lock = self.chat_lock(&route.chat).await;
        let _guard = lock.lock().await;
        self.send_media_inner(msg, Upload::Document, thread_id)
            .await
    }

    /// Typing in `route`, retaining General topic `1` (unlike sends).
    async fn typing_in(&self, route: &Route) -> Result<(), AdapterError> {
        self.ensure_open()?;
        chat_id_json(&route.chat)?;
        let thread_id = thread_for_typing(route.thread.as_deref())?;
        let lock = self.chat_lock(&route.chat).await;
        let _guard = lock.lock().await;
        self.send_typing_inner(&route.chat, thread_id).await
    }

    /// Download an inbound file through the cloud Bot API: `getFile`
    /// (flood-safe), a strictly validated `file_path`, then one
    /// redirect-free GET capped at `max` (clamped to 20 MiB) before
    /// and during the read. The MIME is the one the event declared, or
    /// `application/octet-stream`; consumers validate it again. Local
    /// Bot API paths are unsupported and never read from the host.
    async fn download(&self, file: &RemoteFile, max: usize) -> Result<Download, AdapterError> {
        self.ensure_open()?;
        download::fetch(self, file, max).await
    }

    /// Read a stored delivery target (see [`parse_delivery_target`]).
    fn parse_target(&self, target: &str) -> Result<Route, AdapterError> {
        parse_delivery_target(target)
    }

    /// Answer a callback query via `answerCallbackQuery`, honouring
    /// the shared flood budget through `call_with_flood`.
    async fn answer_callback(&self, id: &str, text: &str) -> Result<(), AdapterError> {
        self.ensure_open()?;
        if id.is_empty() {
            return Err(AdapterError::Malformed {
                platform: PLATFORM.to_owned(),
                detail: "callback_query_id must not be empty".to_owned(),
            });
        }
        let payload = json!({
            "callback_query_id": id,
            "text": text,
        });
        self.call_with_flood("answerCallbackQuery", payload).await?;
        Ok(())
    }

    /// Edit via `editMessageText` (plain text, no parse mode — this
    /// adapter's `send` is plain too). Over-limit text is a named
    /// platform error; chunking/splitting continuations is not done
    /// here. A Telegram "message is not modified" rejection counts
    /// as success with the same id, mirroring upstream.
    async fn edit_message(
        &self,
        chat_id: &str,
        message_id: &str,
        content: &str,
    ) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        if exceeds_utf16(content, MAX_TEXT_UTF16) {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: format!(
                    "text exceeds {MAX_TEXT_UTF16} UTF-16 units; chunk it before editing"
                ),
            });
        }
        let message_id_value = Self::message_id_json(message_id)?;
        let chat = chat_id_json(chat_id)?;
        let lock = self.chat_lock(chat_id).await;
        let _guard = lock.lock().await;
        let payload = json!({
            "chat_id": chat,
            "message_id": message_id_value,
            "text": content,
        });
        match self.call_with_flood("editMessageText", payload).await {
            Ok(result) => {
                Ok(receipt_from_send_result(&result).unwrap_or_else(|_| message_id.to_owned()))
            }
            Err(AdapterError::Platform { message, .. }) if message.contains("not modified") => {
                Ok(message_id.to_owned())
            }
            Err(e) => Err(e),
        }
    }

    async fn delete_message(&self, chat_id: &str, message_id: &str) -> Result<(), AdapterError> {
        self.ensure_open()?;
        let payload = json!({
            "chat_id": chat_id_json(chat_id)?,
            "message_id": Self::message_id_json(message_id)?,
        });
        self.call_with_flood("deleteMessage", payload).await?;
        Ok(())
    }

    /// One-shot `sendChatAction` typing poke (the indicator lasts a
    /// few seconds; callers refresh). Unlike upstream's fire-and-
    /// forget version, failures surface as typed errors here.
    async fn send_typing(&self, chat_id: &str) -> Result<(), AdapterError> {
        self.ensure_open()?;
        self.send_typing_inner(chat_id, None).await
    }

    async fn add_reaction(
        &self,
        chat_id: &str,
        message_id: &str,
        emoji: &str,
    ) -> Result<(), AdapterError> {
        self.ensure_open()?;
        if emoji.trim().is_empty() {
            return Err(AdapterError::Malformed {
                platform: PLATFORM.to_owned(),
                detail: "reaction emoji must not be empty".to_owned(),
            });
        }
        let payload = json!({
            "chat_id": chat_id_json(chat_id)?,
            "message_id": Self::message_id_json(message_id)?,
            "reaction": [{"type": "emoji", "emoji": emoji}],
        });
        self.call_with_flood("setMessageReaction", payload).await?;
        Ok(())
    }

    /// Telegram `setMessageReaction` replaces the bot's whole
    /// reaction set, so removal sends an empty reaction list
    /// (clearing the bot's reactions, upstream `_clear_reactions`);
    /// `emoji` is accepted for trait symmetry and not singled out.
    async fn remove_reaction(
        &self,
        chat_id: &str,
        message_id: &str,
        _emoji: &str,
    ) -> Result<(), AdapterError> {
        self.ensure_open()?;
        let payload = json!({
            "chat_id": chat_id_json(chat_id)?,
            "message_id": Self::message_id_json(message_id)?,
            "reaction": [],
        });
        self.call_with_flood("setMessageReaction", payload).await?;
        Ok(())
    }

    async fn get_chat_info(&self, chat_id: &str) -> Result<ChatInfo, AdapterError> {
        self.ensure_open()?;
        let payload = json!({ "chat_id": chat_id_json(chat_id)? });
        let chat = self.call_with_flood("getChat", payload).await?;
        let str_field = |key: &str| {
            chat.get(key)
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
        };
        let name = str_field("title")
            .or_else(|| {
                let first = str_field("first_name").unwrap_or_default();
                let last = str_field("last_name").unwrap_or_default();
                let full = format!("{first} {last}").trim().to_owned();
                (!full.is_empty()).then_some(full)
            })
            .unwrap_or_else(|| chat_id.to_owned());
        let is_forum = chat.get("is_forum").and_then(Value::as_bool) == Some(true);
        let chat_type = match chat.get("type").and_then(Value::as_str) {
            Some("supergroup") if is_forum => "forum",
            Some("supergroup") | Some("group") => "group",
            Some("channel") => "channel",
            _ => "dm",
        };
        Ok(ChatInfo {
            name,
            chat_type: chat_type.to_owned(),
            username: str_field("username"),
        })
    }

    /// Verify the bot's identity, then take updates in: long polling
    /// (after `deleteWebhook` without dropping pending updates) or,
    /// when a webhook URL is configured, `setWebhook`. Idempotent: a
    /// second call while running does nothing. Fails closed: on any
    /// error no ingress is enabled and no identity is kept.
    async fn start(&self) -> Result<(), AdapterError> {
        let _gate = self.start_gate.lock().await;
        let config = &self.shared.config;
        let mode = if config.webhook_url.is_some() {
            IntakeMode::Webhook
        } else {
            IntakeMode::Polling
        };
        if self.is_running(mode) {
            return Ok(());
        }
        let hook = match &config.webhook_url {
            Some(url) => Some(validate_webhook(url, config.webhook_secret.as_deref())?),
            None => None,
        };
        let epoch = self.shared.generation.load(Ordering::SeqCst);
        let identity = self.fetch_identity().await?;
        // A stop that arrived while `getMe` was in flight wins.
        if self.shared.generation.load(Ordering::SeqCst) != epoch {
            return Err(AdapterError::Unavailable(
                "telegram adapter was stopped while starting".to_owned(),
            ));
        }
        let was_closed = self.shared.closed.load(Ordering::SeqCst);
        *self
            .shared
            .identity
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::new(identity));
        self.reopen_ingress();
        match self.begin_intake(hook, epoch).await {
            Ok(()) => {
                self.set_mode(Some(mode));
                Ok(())
            }
            Err(err) => {
                *self
                    .shared
                    .identity
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                self.shared.ingress_closed.store(true, Ordering::SeqCst);
                self.shared.closed.store(was_closed, Ordering::SeqCst);
                self.shared.stop.notify_waiters();
                self.shared.wake_receivers();
                Err(err)
            }
        }
    }

    /// Stop taking updates in and drain: close ingress, fence the
    /// generation, wake pending waiters and blocked receivers, and
    /// cancel and join the poll task. Outbound stays open until
    /// `shutdown`, and a registered webhook is never deleted. Safe to
    /// call repeatedly.
    ///
    /// # Errors
    /// [`AdapterError::Unavailable`] when the poll task had panicked;
    /// the failure is also kept in [`TelegramAdapter::poll_failure`].
    async fn quiesce(&self) -> Result<(), AdapterError> {
        self.shared.ingress_closed.store(true, Ordering::SeqCst);
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
        self.shared.stop.notify_waiters();
        self.shared.acks.cancel();
        self.shared.wake_receivers();
        self.set_mode(None);
        let Some(task) = self.take_poll_task() else {
            return Ok(());
        };
        task.abort();
        match task.await {
            Ok(()) => Ok(()),
            Err(join) if join.is_cancelled() => Ok(()),
            Err(_) => {
                let reason = "telegram poll task panicked".to_owned();
                self.shared.set_poll_failure(Some(reason.clone()));
                Err(AdapterError::Unavailable(reason))
            }
        }
    }

    async fn shutdown(&self) {
        // A poll-task panic is kept in `poll_failure` by quiesce, so
        // supervision still sees it; shutdown itself cannot fail.
        let _ = self.quiesce().await;
        self.shared.closed.store(true, Ordering::SeqCst);
        // Fence anything started since: its generation no longer matches.
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
        self.shared.stop.notify_waiters();
        self.shared.acks.cancel();
        self.shared.wake_receivers();
    }
}

/// Check the webhook target and secret before any request is made.
/// Telegram only delivers to HTTPS and only accepts secret tokens of
/// 1–256 characters from `A-Z a-z 0-9 _ -`. Values are never echoed.
fn validate_webhook<'a>(
    url: &'a str,
    secret: Option<&'a str>,
) -> Result<(&'a str, &'a str), AdapterError> {
    let bad =
        |detail: &str| AdapterError::Unavailable(format!("telegram webhook config: {detail}"));
    let host = url.strip_prefix("https://").unwrap_or("");
    if host.is_empty() || url.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(bad("the webhook URL must be an https:// URL"));
    }
    let secret = secret.unwrap_or("");
    let secret_ok = !secret.is_empty()
        && secret.len() <= MAX_WEBHOOK_SECRET_LEN
        && secret
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if !secret_ok {
        return Err(bad(
            "webhook mode needs a secret token of 1-256 characters from A-Z a-z 0-9 _ -",
        ));
    }
    Ok((url, secret))
}

/// Rich parse of one update with an identity snapshot.
fn parse_rich(identity: &Identity, update: &Value) -> Result<Option<Event>, AdapterError> {
    update_to_event(
        update,
        &identity.bot_id,
        &identity.username,
        identity.require_mention,
        &identity.free,
    )
}

/// Parse one polled update: rich when the identity is configured,
/// otherwise the permissive legacy parser (polling only). Legacy
/// events take the update id as their event id so settlement and
/// retries key on the same value as the offset.
fn parse_polled(
    identity: Option<&Identity>,
    update: &Value,
    uid: i64,
) -> Result<Option<Event>, AdapterError> {
    match identity {
        Some(identity) => parse_rich(identity, update),
        None => Ok(update_to_inbound(update)?.map(|msg| {
            let mut event = Event::legacy(msg);
            event.event_id = uid.to_string();
            event
        })),
    }
}

/// Outcome of offering one polled update to the consumer.
enum Delivery {
    /// Accepted, skipped as unsupported/malformed, or already seen;
    /// the offset is past it.
    Done,
    /// Settled negatively or its reply was lost: retry the batch at
    /// the unadvanced offset.
    Rejected,
    /// The generation was fenced or the inbox closed: stop polling.
    Fenced,
}

/// Record `uid` as handled and move the offset past it.
async fn mark_done(shared: &Shared, uid: i64, next: i64) {
    {
        let mut seen = shared.seen_updates.lock().await;
        if seen.insert(uid) && seen.len() > SEEN_UPDATES_CAP {
            seen.clear();
            seen.insert(uid);
        }
    }
    shared.offset.fetch_max(next, Ordering::SeqCst);
}

/// Offer one update and wait for its settlement before moving the
/// offset, so the offset never passes unsettled work.
async fn deliver_update(
    shared: &Shared,
    generation: u64,
    identity: Option<&Identity>,
    update: &Value,
) -> Delivery {
    let Some((uid, next)) = update_id(update)
        .filter(|uid| *uid >= 0)
        .and_then(|uid| uid.checked_add(1).map(|next| (uid, next)))
    else {
        // No usable id: nothing to advance past, nothing to deliver.
        shared.count_malformed();
        return Delivery::Done;
    };
    if next <= shared.offset.load(Ordering::SeqCst) {
        return Delivery::Done;
    }
    if shared.seen_updates.lock().await.contains(&uid) {
        shared.offset.fetch_max(next, Ordering::SeqCst);
        return Delivery::Done;
    }
    let event = match parse_polled(identity, update, uid) {
        Ok(Some(event)) => event,
        Ok(None) => {
            mark_done(shared, uid, next).await;
            return Delivery::Done;
        }
        Err(_) => {
            // A malformed update with a valid id would be redelivered
            // forever; count it (never log its contents) and skip it.
            shared.count_malformed();
            mark_done(shared, uid, next).await;
            return Delivery::Done;
        }
    };
    let (tx, rx) = oneshot::channel();
    let item = InboxItem {
        event,
        ack: Some(tx),
    };
    match shared.fenced(generation, shared.inbox_tx.send(item)).await {
        Some(Ok(())) => {}
        Some(Err(_)) | None => return Delivery::Fenced,
    }
    let accepted = match shared.fenced(generation, rx).await {
        // A dropped sender is a lost reply: treat it as a rejection.
        Some(reply) => reply.unwrap_or(false),
        None => return Delivery::Fenced,
    };
    if !shared.is_current(generation) {
        return Delivery::Fenced;
    }
    if !accepted {
        return Delivery::Rejected;
    }
    mark_done(shared, uid, next).await;
    Delivery::Done
}

/// Long-polling loop. Exits when the generation is fenced or the
/// adapter is closed; transient provider/network failures back off and
/// retry instead of killing the adapter.
async fn poll_loop(shared: Arc<Shared>, generation: u64) {
    let mut backoff = INITIAL_POLL_BACKOFF;
    // Separate ladder for consumer rejections: a successful fetch
    // resets `backoff`, so rejections would otherwise never grow.
    let mut reject_backoff = INITIAL_POLL_BACKOFF;
    // Consecutive 409 conflicts; a fresh answer of any other kind resets it.
    let mut conflicts: u32 = 0;
    while shared.is_current(generation) {
        // Snapshot before parsing: one batch never mixes identities.
        let identity = shared.identity();
        let allowed = if identity.is_some() {
            RICH_ALLOWED_UPDATES
        } else {
            LEGACY_ALLOWED_UPDATES
        };
        let offset = shared.offset.load(Ordering::SeqCst);
        let payload = json!({
            "offset": offset,
            "timeout": shared.config.poll_timeout_secs,
            "allowed_updates": allowed,
        });
        let url = shared.method_url("getUpdates");
        let send_fut = shared.client.post(&url).json(&payload).send();
        let resp = match send_fut.await {
            Ok(resp) => resp,
            Err(_) => {
                if !shared.is_current(generation) {
                    return;
                }
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(MAX_POLL_BACKOFF);
                continue;
            }
        };
        if !shared.is_current(generation) {
            return;
        }
        let body = match resp.text().await {
            Ok(body) => body,
            Err(_) => {
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(MAX_POLL_BACKOFF);
                continue;
            }
        };
        if !shared.is_current(generation) {
            return;
        }
        let value: Value = match serde_json::from_str(&body) {
            Ok(v) => v,
            Err(_) => {
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(MAX_POLL_BACKOFF);
                continue;
            }
        };
        let envelope = match parse_envelope_value(&value) {
            Ok(env) => env,
            Err(_) => {
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(MAX_POLL_BACKOFF);
                continue;
            }
        };
        backoff = INITIAL_POLL_BACKOFF;
        let Some(result) = envelope.result else {
            // A revoked token never recovers; a persistent conflict
            // means another consumer owns the bot. Both end intake and
            // are surfaced; every other provider error is transient.
            match envelope.error_code {
                Some(401) => {
                    shared.fail_poll(
                        generation,
                        "getUpdates was refused: the bot token was rejected (HTTP 401)".to_owned(),
                    );
                    return;
                }
                Some(409) => {
                    conflicts += 1;
                    if conflicts >= MAX_POLL_CONFLICTS {
                        shared.fail_poll(
                            generation,
                            format!(
                                "getUpdates conflict (HTTP 409) {conflicts} times in a row: \
                                 another consumer is polling this bot or a webhook is set"
                            ),
                        );
                        return;
                    }
                }
                _ => conflicts = 0,
            }
            // Provider error (e.g. 429/409 conflict). Honour
            // retry_after when given, then back off and retry; a
            // competing poller (409) resolves by retrying later.
            let nap = envelope
                .retry_after
                .map(|s| Duration::from_secs(s).min(shared.config.flood_budget))
                .unwrap_or(Duration::from_secs(1));
            tokio::time::sleep(nap).await;
            continue;
        };
        conflicts = 0;
        let Some(updates) = result.as_array() else {
            tokio::time::sleep(Duration::from_millis(250)).await;
            continue;
        };
        // Provider order, one update at a time: each is settled
        // before the offset moves past it. A rejection stops the
        // batch and refetches from the unadvanced offset, so nothing
        // is lost, reordered, or skipped.
        let mut rejected = false;
        for update in updates {
            match deliver_update(&shared, generation, identity.as_deref(), update).await {
                Delivery::Done => reject_backoff = INITIAL_POLL_BACKOFF,
                Delivery::Rejected => {
                    rejected = true;
                    break;
                }
                Delivery::Fenced => return,
            }
        }
        if rejected {
            if shared
                .fenced(generation, tokio::time::sleep(reject_backoff))
                .await
                .is_none()
            {
                return;
            }
            reject_backoff = (reject_backoff * 2).min(MAX_POLL_BACKOFF);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flood_wait_honours_retry_after_within_budget() {
        let wait = flood_wait(
            Duration::ZERO,
            Duration::from_secs(3),
            0,
            Duration::from_secs(60),
            10,
        )
        .expect("within budget");
        assert_eq!(wait, Duration::from_secs(3));
    }

    #[test]
    fn flood_wait_rejects_when_budget_would_overflow() {
        // 4s already waited + 3s retry_after > 5s budget.
        let err = flood_wait(
            Duration::from_secs(4),
            Duration::from_secs(3),
            1,
            Duration::from_secs(5),
            10,
        )
        .expect_err("over budget");
        assert!(matches!(err, AdapterError::Platform { .. }), "{err:?}");
    }

    #[test]
    fn flood_wait_rejects_when_attempt_cap_hit() {
        let err = flood_wait(
            Duration::ZERO,
            Duration::ZERO,
            10,
            Duration::from_secs(60),
            10,
        )
        .expect_err("cap hit");
        assert!(matches!(err, AdapterError::Platform { .. }), "{err:?}");
    }

    #[test]
    fn flood_wait_allows_exact_budget_fit() {
        let wait = flood_wait(
            Duration::from_secs(2),
            Duration::from_secs(3),
            0,
            Duration::from_secs(5),
            10,
        )
        .expect("exact fit allowed");
        assert_eq!(wait, Duration::from_secs(3));
    }

    fn pct_encode(value: &str) -> String {
        value
            .bytes()
            .map(|b| format!("%{b:02X}"))
            .collect::<Vec<_>>()
            .join("")
    }

    fn envelope_with_description(description: &str) -> crate::parse::Envelope {
        crate::parse::Envelope {
            result: None,
            error_code: Some(400),
            description: Some(description.to_owned()),
            retry_after: None,
        }
    }

    #[test]
    fn provider_error_never_relays_encoded_token_or_url_credentials() {
        let token = "123456:dummy-token-for-tests";
        let encoded = pct_encode(token);
        // Percent-encoded token inside a provider-echoed URL.
        let env = envelope_with_description(&format!(
            "Bad Request: https://api.example.com/bot{encoded}/sendMessage failed"
        ));
        let err = provider_error(&env, token);
        let text = err.to_string();
        assert!(!text.contains(token), "{text}");
        assert!(!text.contains(&encoded), "{text}");
        assert!(!text.contains("dummy-token-for-tests"), "{text}");
        assert!(text.contains("400"), "{text}");
        // Bare percent-encoded token as the whole description: code only.
        let env = envelope_with_description(&encoded);
        let text = provider_error(&env, token).to_string();
        assert!(!text.contains(&encoded), "{text}");
        assert!(!text.contains(token), "{text}");
        assert!(text.contains("HTTP 400"), "{text}");
        // Proxy userinfo in the echoed URL.
        let env =
            envelope_with_description("Bad Request: via https://proxyuser:hunter2@up.example/send");
        let text = provider_error(&env, token).to_string();
        assert!(!text.contains("hunter2"), "{text}");
        assert!(!text.contains("proxyuser"), "{text}");
        // Raw token echoed back.
        let env = envelope_with_description(&format!("Bad Request: token {token} rejected"));
        let text = provider_error(&env, token).to_string();
        assert!(!text.contains(token), "{text}");
        assert!(!text.contains("dummy-token-for-tests"), "{text}");
    }

    #[test]
    fn provider_error_keeps_benign_description() {
        let env = envelope_with_description("Bad Request: chat not found");
        let text = provider_error(&env, "123456:dummy-token-for-tests").to_string();
        assert!(text.contains("400"), "{text}");
        assert!(text.contains("chat not found"), "{text}");
        let no_desc = crate::parse::Envelope {
            result: None,
            error_code: Some(403),
            description: None,
            retry_after: None,
        };
        let text = provider_error(&no_desc, "123456:dummy-token-for-tests").to_string();
        assert!(text.contains("HTTP 403"), "{text}");
    }

    /// Adapter whose base URL is never contacted by these tests.
    fn offline_adapter() -> TelegramAdapter {
        TelegramAdapter::with_token_and_base_url(
            "123456:dummy-token-for-tests",
            "http://127.0.0.1:9",
        )
        .expect("adapter builds")
    }

    fn seed_identity(adapter: &TelegramAdapter) {
        *adapter.shared.identity.lock().expect("identity lock") = Some(Arc::new(Identity {
            bot_id: "999".to_owned(),
            username: "MyBot".to_owned(),
            require_mention: true,
            free: Vec::new(),
        }));
    }

    fn group_mention(update_id: i64) -> Value {
        json!({
            "update_id": update_id,
            "message": {
                "message_id": 40, "date": 1_700_000_000,
                "chat": {"id": -100_123, "type": "supergroup"},
                "from": {"id": 77, "first_name": "Ann"},
                "text": "@MyBot hello there",
                "entities": [{"type": "mention", "offset": 0, "length": 6}]
            }
        })
    }

    async fn settle_after_check(
        adapter: &Arc<TelegramAdapter>,
        update: Value,
        accepted: bool,
    ) -> Result<bool, AdapterError> {
        let submitter = {
            let adapter = Arc::clone(adapter);
            tokio::spawn(async move { adapter.submit_update(update).await })
        };
        let event = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
            .await
            .expect("event queued")
            .expect("adapter open");
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            !submitter.is_finished(),
            "submit_update must wait for settlement"
        );
        adapter.settled("not-this-event", true).await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!submitter.is_finished(), "another id must not settle it");
        adapter.settled(&event.event_id, accepted).await;
        tokio::time::timeout(Duration::from_secs(5), submitter)
            .await
            .expect("submitter finishes after settlement")
            .expect("submitter joins")
    }

    #[tokio::test]
    async fn webhook_ack_barrier() {
        let adapter = Arc::new(offline_adapter());
        // Before the identity exists, rich ingress fails closed.
        let err = adapter
            .submit_update(group_mention(5))
            .await
            .expect_err("no identity yet");
        assert!(matches!(err, AdapterError::Unavailable(_)), "{err:?}");

        seed_identity(&adapter);
        // Positive only after a positive settlement of that event.
        assert!(
            settle_after_check(&adapter, group_mention(5), true)
                .await
                .expect("accepted")
        );
        // A negative settlement answers false; a retry of the same id
        // is accepted afterwards, sequentially.
        assert!(
            !settle_after_check(&adapter, group_mention(6), false)
                .await
                .expect("answered")
        );
        assert!(
            settle_after_check(&adapter, group_mention(6), true)
                .await
                .expect("retry accepted")
        );
    }

    #[tokio::test]
    async fn webhook_rich_event_carries_route_and_addressing() {
        let adapter = Arc::new(offline_adapter());
        seed_identity(&adapter);
        let submitter = {
            let adapter = Arc::clone(&adapter);
            tokio::spawn(async move { adapter.submit_update(group_mention(8)).await })
        };
        let event = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
            .await
            .expect("event queued")
            .expect("adapter open");
        assert_eq!(event.event_id, "8");
        assert_eq!(event.route.chat, "-100123");
        assert_eq!(event.route.kind, hermes_gateway::Kind::Group);
        assert!(event.addressed, "mention addresses the bot");
        assert_eq!(event.msg.user_id, "77");
        adapter.settled("8", true).await;
        assert!(submitter.await.expect("joins").expect("accepted"));
    }

    #[tokio::test]
    async fn webhook_unsupported_malformed_and_full_inbox() {
        let adapter = offline_adapter();
        seed_identity(&adapter);
        // Unsupported kind with a valid id: nothing to deliver.
        let edited = json!({"update_id": 9, "edited_message": {"message_id": 1}});
        assert!(adapter.submit_update(edited).await.expect("unsupported ok"));
        // Malformed: typed error and a count, never queued.
        let err = adapter
            .submit_update(json!({"message": {}}))
            .await
            .expect_err("malformed");
        assert!(matches!(err, AdapterError::Malformed { .. }), "{err:?}");
        assert_eq!(adapter.malformed_updates(), 1);
        // Full inbox: try_send fails and the webhook answers false
        // without waiting.
        for i in 0..INBOX_CAPACITY {
            adapter
                .shared
                .inbox_tx
                .try_send(InboxItem {
                    event: parse_rich(
                        adapter.shared.identity().as_deref().expect("seeded"),
                        &group_mention(1_000 + i as i64),
                    )
                    .expect("parses")
                    .expect("event"),
                    ack: None,
                })
                .expect("capacity");
        }
        let started = std::time::Instant::now();
        assert!(
            !adapter
                .submit_update(group_mention(10))
                .await
                .expect("full")
        );
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[tokio::test]
    async fn shutdown_cancels_pending_webhook_ack() {
        let adapter = Arc::new(offline_adapter());
        seed_identity(&adapter);
        let submitter = {
            let adapter = Arc::clone(&adapter);
            tokio::spawn(async move { adapter.submit_update(group_mention(12)).await })
        };
        let event = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
            .await
            .expect("event queued")
            .expect("adapter open");
        adapter.shutdown().await;
        let answer = tokio::time::timeout(Duration::from_secs(2), submitter)
            .await
            .expect("shutdown wakes the waiter")
            .expect("joins")
            .expect("answered");
        assert!(!answer, "cancelled acknowledgment is not accepted");
        // A late settlement after shutdown is inert.
        adapter.settled(&event.event_id, true).await;
        assert!(matches!(
            adapter.submit_update(group_mention(13)).await,
            Err(AdapterError::Unavailable(_))
        ));
    }

    #[tokio::test]
    async fn legacy_next_inbound_settles_immediately() {
        let adapter = Arc::new(offline_adapter());
        seed_identity(&adapter);
        let submitter = {
            let adapter = Arc::clone(&adapter);
            tokio::spawn(async move { adapter.submit_update(group_mention(14)).await })
        };
        let msg = tokio::time::timeout(Duration::from_secs(5), adapter.next_inbound())
            .await
            .expect("queued")
            .expect("open");
        assert_eq!(msg.chat_id, "-100123");
        assert!(submitter.await.expect("joins").expect("accepted"));
    }

    const APPROVAL_ID: &str = "0b9f3d52-7c1e-4a58-9d2e-1f6a8b3c4d5e";

    /// Every button of `markup`, in order.
    fn keyboard_buttons(markup: &Value) -> Vec<&Value> {
        markup["inline_keyboard"]
            .as_array()
            .expect("rows")
            .iter()
            .flat_map(|row| row.as_array().expect("row").iter())
            .collect()
    }

    #[test]
    fn approval_buttons() {
        let markup = approval_keyboard(APPROVAL_ID).expect("a uuid request id fits");
        let buttons = keyboard_buttons(&markup);
        assert_eq!(buttons.len(), 4, "once, session, always and deny");

        let data: Vec<&str> = buttons
            .iter()
            .map(|b| b["callback_data"].as_str().expect("callback_data"))
            .collect();
        assert_eq!(
            data,
            [
                format!("ea:once:{APPROVAL_ID}"),
                format!("ea:session:{APPROVAL_ID}"),
                format!("ea:always:{APPROVAL_ID}"),
                format!("ea:deny:{APPROVAL_ID}"),
            ]
        );
        let unique: std::collections::HashSet<&str> = data.iter().copied().collect();
        assert_eq!(unique.len(), 4, "four unique actions");
        for action in &data {
            assert!(
                action.len() <= MAX_CALLBACK_DATA_BYTES,
                "{action} is over the Bot API's 64 bytes"
            );
        }
        let labels: std::collections::HashSet<&str> = buttons
            .iter()
            .map(|b| b["text"].as_str().expect("label"))
            .collect();
        assert_eq!(labels.len(), 4, "four distinct labels");
        assert!(labels.iter().all(|label| !label.trim().is_empty()));
        for button in &buttons {
            assert_eq!(
                button.as_object().expect("button").len(),
                2,
                "only text and callback_data"
            );
        }

        // The longest id that still fits every action, and one over.
        let longest = "a".repeat(MAX_CALLBACK_DATA_BYTES - "ea:session:".len());
        let fitted = approval_keyboard(&longest).expect("fits exactly");
        assert!(
            keyboard_buttons(&fitted).iter().all(|b| b["callback_data"]
                .as_str()
                .expect("data")
                .len()
                <= 64)
        );
        assert!(approval_keyboard(&format!("{longest}a")).is_err());

        // An id that could not decode back to itself is refused before
        // any request: empty, a separator, whitespace, non-ASCII.
        for bad in ["", "a:b", "a b", "a\nb", "idé"] {
            assert!(approval_keyboard(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn approval_payload_carries_topic_and_keyboard() {
        let msg = OutboundMessage {
            chat_id: "-100123".to_owned(),
            text: "run it?".to_owned(),
            reply_to: None,
        };
        let markup = approval_keyboard(APPROVAL_ID).expect("keyboard");
        let thread = thread_for_send(Some("7")).expect("topic");
        let payload = text_payload(&msg, thread, Some(markup.clone())).expect("payload");
        assert_eq!(payload["message_thread_id"], json!(7));
        assert_eq!(payload["reply_markup"], markup);
        assert_eq!(payload["text"], json!("run it?"));

        // General is omitted exactly as for any other send, and a plain
        // send carries no markup at all.
        let general = thread_for_send(Some("1")).expect("general");
        let payload = text_payload(&msg, general, None).expect("payload");
        assert!(payload.get("message_thread_id").is_none());
        assert!(payload.get("reply_markup").is_none());
    }

    /// Every Bot API call a [`recording_stub`] received, as
    /// `(method, raw body)`.
    type Calls = Arc<Mutex<Vec<(String, Vec<u8>)>>>;

    /// A local Bot API stub that records each call and answers with a
    /// sent message.
    async fn recording_stub() -> (TelegramAdapter, Calls) {
        use axum::body::Bytes;
        use axum::extract::{Path, State};

        async fn record(
            State(calls): State<Calls>,
            Path(method): Path<String>,
            body: Bytes,
        ) -> axum::Json<Value> {
            calls.lock().await.push((method, body.to_vec()));
            axum::Json(json!({"ok": true, "result": {"message_id": 77}}))
        }

        let calls: Calls = Arc::default();
        let token = "123456:dummy-token-for-tests";
        let app = axum::Router::new()
            .route(
                &format!("/bot{token}/{{method}}"),
                axum::routing::post(record),
            )
            .with_state(Arc::clone(&calls));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind stub on port 0");
        let addr = listener.local_addr().expect("stub addr");
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("stub serves");
        });
        let adapter = TelegramAdapter::with_token_and_base_url(token, format!("http://{addr}"))
            .expect("adapter builds");
        (adapter, calls)
    }

    #[tokio::test]
    async fn document_to_uploads_photos_as_documents() {
        let (adapter, calls) = recording_stub().await;
        let route = Route {
            chat: "-100123".to_owned(),
            kind: hermes_gateway::Kind::Thread,
            thread: Some("7".to_owned()),
            scope: None,
        };
        let png = b"\x89PNG\r\n\x1a\n fixture".to_vec();
        let msg = MediaMessage {
            chat_id: "-100123".to_owned(),
            source: MediaSource::Bytes(png.clone()),
            caption: Some("full resolution".to_owned()),
            file_name: Some("chart.png".to_owned()),
            reply_to: Some("40".to_owned()),
        };
        let receipt = adapter.document_to(&route, &msg).await.expect("sent");
        assert_eq!(receipt, "77");
        // The same photo through media_to is still a photo.
        adapter.media_to(&route, &msg, false).await.expect("sent");

        let calls = calls.lock().await;
        let methods: Vec<&str> = calls.iter().map(|(m, _)| m.as_str()).collect();
        assert_eq!(methods, ["sendDocument", "sendPhoto"]);
        let body = String::from_utf8_lossy(&calls[0].1);
        assert!(
            body.contains("name=\"document\"; filename=\"chart.png\""),
            "{body}"
        );
        assert!(!body.contains("name=\"photo\""), "{body}");
        assert!(body.contains("full resolution"), "{body}");
        assert!(body.contains("message_thread_id"), "{body}");

        // A mismatched chat is refused before any request.
        let other = MediaMessage {
            chat_id: "-1".to_owned(),
            ..msg
        };
        assert!(adapter.document_to(&route, &other).await.is_err());
        assert_eq!(calls.len(), 2);
    }

    #[test]
    fn cron_target_matrix() {
        let adapter = offline_adapter();
        for (target, chat, kind, thread) in [
            ("-8", "-8", Kind::Group, None),
            ("42", "42", Kind::Dm, None),
            ("-8:7", "-8", Kind::Group, Some("7")),
            ("42:7", "42", Kind::Dm, Some("7")),
            (
                " -1001234567890:1 ",
                "-1001234567890",
                Kind::Group,
                Some("1"),
            ),
            (
                "-9223372036854775808",
                "-9223372036854775808",
                Kind::Group,
                None,
            ),
            ("-008:07", "-8", Kind::Group, Some("7")),
            ("@testchannel", "@testchannel", Kind::Group, None),
            ("@Test_9", "@Test_9", Kind::Group, None),
            ("@1234", "@1234", Kind::Group, None),
        ] {
            let route = adapter.parse_target(target).expect(target);
            assert_eq!(
                route,
                Route {
                    chat: chat.to_owned(),
                    kind,
                    thread: thread.map(str::to_owned),
                    scope: None,
                },
                "{target:?}"
            );
            // What is accepted here is also accepted by a send.
            ensure_route_chat(&route.chat, chat).expect(target);
            parse_thread_id(route.thread.as_deref()).expect(target);
        }

        let longest = format!("@{}", "a".repeat(32));
        assert_eq!(adapter.parse_target(&longest).expect("32").chat, longest);
        let too_long = format!("@{}", "a".repeat(33));
        for refused in [
            "",
            "  ",
            "telegram",
            "telegram:-8",
            "local",
            "origin",
            "!room:example.org",
            "0",
            "-0",
            "+8",
            "--8",
            "-",
            "1.5",
            "8 9",
            "\u{0663}",
            "9223372036854775808",
            "-9223372036854775809",
            ":7",
            "0:7",
            "-8:",
            "-8: ",
            "-8:0",
            "-8:-7",
            "-8:+7",
            "-8:9223372036854775808",
            "-8:7:9",
            "-8:7:",
            "-8::7",
            "@",
            "@abc",
            "@test-channel",
            "@t\u{e9}stchannel",
            "@testchannel:7",
            "testchannel",
            too_long.as_str(),
        ] {
            let result = adapter.parse_target(refused);
            assert!(
                matches!(result, Err(AdapterError::Malformed { .. })),
                "{refused:?}: {result:?}"
            );
        }
        // A topic label is refused by name, never dropped for its parent.
        for label in ["42:Reports", "-8:Daily news", "42:7th"] {
            let err = adapter.parse_target(label).expect_err(label).to_string();
            assert!(err.contains("topic name"), "{label:?}: {err}");
        }
    }

    #[test]
    fn empty_token_rejected_at_construction() {
        let err = TelegramAdapter::new(TelegramConfig::new("  "))
            .err()
            .expect("empty token must fail");
        assert!(matches!(err, AdapterError::Unavailable(_)));
    }
}
