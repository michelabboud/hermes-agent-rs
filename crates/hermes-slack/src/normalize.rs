//! Socket Mode envelope → [`InboundMessage`] normalization.
//!
//! Pure functions over raw frame text: the receive loop acks first, then
//! normalizes. Malformed frames are `Err(AdapterError::Malformed)` values,
//! never panics. Frames that are valid but not conversational (hello,
//! bot-authored under the default policy, non-allowlisted subtypes,
//! non-message payloads) normalize to `Ok(None)` and are dropped by the
//! loop after acking.

use std::collections::HashSet;

use hermes_gateway::{AdapterError, Event, FileKind, InboundMessage, Kind, RemoteFile, Route};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::adapter::SlackLive;

pub const PLATFORM: &str = "slack";

/// Subtypes the Python adapter accepts as conversational. Anything else
/// (`message_changed` handled separately, `channel_join`, …) is dropped.
const ALLOWED_SUBTYPES: &[&str] = &[
    "",
    "file_share",
    "thread_broadcast",
    "me_message",
    "document_mention",
];

fn malformed(detail: impl Into<String>) -> AdapterError {
    AdapterError::Malformed {
        platform: PLATFORM.to_owned(),
        detail: detail.into(),
    }
}

/// Extract `envelope_id` from a raw frame without full normalization.
/// `None` for undecodable JSON or frames without one (e.g. `hello`).
pub fn extract_envelope_id(raw: &str) -> Option<String> {
    let value: Value = serde_json::from_str(raw).ok()?;
    value
        .get("envelope_id")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
}

/// Ack frame answering one envelope: `{"envelope_id":"…"}`.
pub fn ack_payload(envelope_id: &str) -> String {
    serde_json::json!({"envelope_id": envelope_id}).to_string()
}

/// Raw `type` of one Socket Mode frame (`hello`, `disconnect`,
/// `events_api`, `slash_commands`, `ping`/`pong`, …). `None` for
/// undecodable JSON or frames without a string `type`.
pub fn frame_type_of(raw: &str) -> Option<String> {
    let value: Value = serde_json::from_str(raw).ok()?;
    value
        .get("type")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
}

/// True for Socket Mode `hello` frames (connection established).
pub fn is_hello_frame(raw: &str) -> bool {
    frame_type_of(raw).as_deref() == Some("hello")
}

/// True for Socket Mode `disconnect` frames (the server is dropping
/// this connection; redial on a fresh URL).
pub fn is_disconnect_frame(raw: &str) -> bool {
    frame_type_of(raw).as_deref() == Some("disconnect")
}

/// True for keepalive ping frames (JSON `{"type":"ping"}` or a bare
/// `ping` text frame). Pings are answered, never normalized.
pub fn is_ping_frame(raw: &str) -> bool {
    raw.trim() == "ping" || frame_type_of(raw).as_deref() == Some("ping")
}

/// True for keepalive pong frames. Pongs only refresh activity.
pub fn is_pong_frame(raw: &str) -> bool {
    raw.trim() == "pong" || frame_type_of(raw).as_deref() == Some("pong")
}

fn str_field<'a>(value: &'a Value, field: &str) -> Option<&'a str> {
    value
        .get(field)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
}

fn parse_ts_f64(ts: &str) -> Result<f64, AdapterError> {
    let parsed = ts
        .parse::<f64>()
        .map_err(|_| malformed(format!("unparseable ts: {ts}")))?;
    if parsed.is_finite() {
        Ok(parsed)
    } else {
        Err(malformed(format!("non-finite ts: {ts}")))
    }
}

/// Normalize one raw Socket Mode frame.
///
/// - `hello` / unknown envelope types → `Ok(None)` (activity only).
/// - `events_api` + `event_callback` message events (including
///   `message_changed`, normalized from the inner message) →
///   `Ok(Some(..))`, subject to the bot/subtype drops above.
/// - `slash_commands` payloads → `Ok(Some(..))` with `/cmd args` text.
/// - invalid JSON, missing `payload`, missing channel/user/ts on a message
///   event → `Err(Malformed)`.
pub fn normalize_envelope(raw: &str) -> Result<Option<InboundMessage>, AdapterError> {
    let value: Value =
        serde_json::from_str(raw).map_err(|e| malformed(format!("invalid JSON: {e}")))?;
    let envelope_type = value.get("type").and_then(Value::as_str).unwrap_or("");
    if envelope_type == "hello" {
        return Ok(None);
    }
    // Payload lives under "payload"; tolerate bare event frames too.
    let payload = payload_of(&value).ok_or_else(|| malformed("missing payload"))?;
    match payload.get("type").and_then(Value::as_str) {
        Some("event_callback") => normalize_event_callback(&payload),
        Some("slash_commands") => Ok(Some(normalize_slash_command(&payload)?)),
        _ => Ok(None),
    }
}

fn normalize_event_callback(payload: &Value) -> Result<Option<InboundMessage>, AdapterError> {
    let event = payload
        .get("event")
        .ok_or_else(|| malformed("event_callback without event"))?;
    let event_type = event.get("type").and_then(Value::as_str).unwrap_or("");
    if event_type != "message" && event_type != "app_mention" {
        return Ok(None);
    }
    let subtype = event.get("subtype").and_then(Value::as_str).unwrap_or("");
    // message_changed nests the live message under "message".
    let msg: &Value = if subtype == "message_changed" {
        event
            .get("message")
            .ok_or_else(|| malformed("message_changed without inner message"))?
    } else {
        event
    };
    let msg_subtype = msg
        .get("subtype")
        .and_then(Value::as_str)
        .unwrap_or(subtype);
    if subtype != "message_changed" && !ALLOWED_SUBTYPES.contains(&msg_subtype) {
        return Ok(None);
    }
    // Default bot policy (Python allow_bots=none): drop bot-authored posts
    // so the agent never loops on its own echoes.
    if msg.get("bot_id").is_some() || msg_subtype == "bot_message" {
        return Ok(None);
    }
    let channel = str_field(msg, "channel")
        .or_else(|| str_field(event, "channel"))
        .ok_or_else(|| malformed("message event without channel"))?
        .to_owned();
    let user = str_field(msg, "user")
        .or_else(|| str_field(event, "user"))
        .ok_or_else(|| malformed("message event without user"))?
        .to_owned();
    let ts = str_field(msg, "ts")
        .or_else(|| str_field(msg, "event_ts"))
        .or_else(|| str_field(event, "event_ts"))
        .ok_or_else(|| malformed("message event without ts"))?
        .to_owned();
    let timestamp = parse_ts_f64(&ts)?;
    let text = msg
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    Ok(Some(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id: channel,
        user_id: user,
        text,
        message_id: Some(ts),
        timestamp,
    }))
}

/// Payload object of one raw Socket Mode frame: `payload` when
/// present, the frame itself for bare event frames, else `None`
/// (activity frames such as `hello`).
fn payload_of(value: &Value) -> Option<Value> {
    match value.get("payload") {
        Some(p) => Some(p.clone()),
        None => {
            if value.get("event").is_some() || value.get("command").is_some() {
                Some(value.clone())
            } else {
                None
            }
        }
    }
}

/// Extract the event-callback payload of one raw frame for the rich
/// path. `Ok(None)` for activity frames without a payload.
pub(crate) fn event_callback_payload(raw: &str) -> Result<Option<Value>, AdapterError> {
    let value: Value =
        serde_json::from_str(raw).map_err(|e| malformed(format!("invalid JSON: {e}")))?;
    Ok(payload_of(&value))
}

#[derive(Default)]
struct MentionScan {
    bot: bool,
    other: bool,
}

/// Scan mrkdwn `<@USER>` / `<@USER|label>` tokens for the bot id and
/// any other mentioned user.
fn scan_text_mentions(text: &str, bot: &str, scan: &mut MentionScan) {
    let mut rest = text;
    while let Some(start) = rest.find("<@") {
        let after = &rest[start + 2..];
        let id_len = after
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
            .count();
        if id_len == 0 {
            rest = after;
            continue;
        }
        if &after[..id_len] == bot {
            scan.bot = true;
        } else {
            scan.other = true;
        }
        rest = &after[id_len..];
    }
}

/// Scan native rich-text blocks: `user` elements count as mentions and
/// `text` elements are collected as plain text for payloads whose
/// mrkdwn `text` field is empty.
fn scan_rich_blocks(value: &Value, bot: &str, scan: &mut MentionScan, text_out: &mut String) {
    match value {
        Value::Array(items) => {
            for item in items {
                scan_rich_blocks(item, bot, scan, text_out);
            }
        }
        Value::Object(map) => {
            let kind = map.get("type").and_then(Value::as_str).unwrap_or("");
            if kind == "user" {
                if let Some(user_id) = map.get("user_id").and_then(Value::as_str) {
                    if user_id == bot {
                        scan.bot = true;
                    } else {
                        scan.other = true;
                    }
                    text_out.push_str("<@");
                    text_out.push_str(user_id);
                    text_out.push('>');
                }
                return;
            }
            if kind == "text" {
                if let Some(text) = map.get("text").and_then(Value::as_str) {
                    text_out.push_str(text);
                }
                return;
            }
            for child in map.values() {
                scan_rich_blocks(child, bot, scan, text_out);
            }
        }
        _ => {}
    }
}

/// Remove only the bot's own `<@BOT>` / `<@BOT|label>` tokens.
fn strip_bot_mentions(text: &str, bot: &str) -> String {
    let needle = format!("<@{bot}");
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(&needle) {
        let after = &rest[start + needle.len()..];
        match after.chars().next() {
            Some('>') => {
                out.push_str(&rest[..start]);
                rest = &after[1..];
            }
            Some('|') => match after.find('>') {
                Some(end) => {
                    out.push_str(&rest[..start]);
                    rest = &after[end + 1..];
                }
                None => break,
            },
            _ => {
                // A longer id sharing the bot id as a prefix is a
                // different user; keep it verbatim and move on.
                out.push_str(&rest[..start + needle.len()]);
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Normalize one event-callback payload into a rich [`Event`] under
/// the live configuration. `Ok(None)` is a policy drop (foreign team
/// or author, own user, unsupported subtype, channel gate, or no
/// addressing wake); malformed payloads are `Err(Malformed)` like
/// the legacy parser. `message_changed` carries the original `ts`
/// as its event id, so core dedup keeps it only when the original
/// id was unseen.
pub(crate) fn normalize_rich_message(
    payload: &Value,
    live: &SlackLive,
    bot_user_id: Option<&str>,
    touched: &HashSet<(String, String)>,
) -> Result<Option<Event>, AdapterError> {
    let Some(bot) = bot_user_id.filter(|id| !id.is_empty()) else {
        // Own identity unresolved (auth.test has not run yet): rich
        // messages stay unavailable instead of being misrouted.
        return Ok(None);
    };
    if payload.get("type").and_then(Value::as_str) != Some("event_callback") {
        return Ok(None);
    }
    let payload_team = str_field(payload, "team_id").or_else(|| {
        payload
            .get("event")
            .and_then(|event| str_field(event, "team_id"))
    });
    if payload_team != Some(live.team.as_str()) {
        return Ok(None);
    }
    let event = payload
        .get("event")
        .ok_or_else(|| malformed("event_callback without event"))?;
    let event_type = event.get("type").and_then(Value::as_str).unwrap_or("");
    if event_type != "message" && event_type != "app_mention" {
        return Ok(None);
    }
    let subtype = event.get("subtype").and_then(Value::as_str).unwrap_or("");
    let msg: &Value = if subtype == "message_changed" {
        event
            .get("message")
            .ok_or_else(|| malformed("message_changed without inner message"))?
    } else {
        event
    };
    let msg_subtype = msg
        .get("subtype")
        .and_then(Value::as_str)
        .unwrap_or(subtype);
    if subtype != "message_changed" && !ALLOWED_SUBTYPES.contains(&msg_subtype) {
        return Ok(None);
    }
    let channel = str_field(msg, "channel")
        .or_else(|| str_field(event, "channel"))
        .ok_or_else(|| malformed("message event without channel"))?
        .to_owned();
    let channel_type = str_field(msg, "channel_type")
        .or_else(|| str_field(event, "channel_type"))
        .unwrap_or("");
    let is_dm = channel_type == "im" || channel.starts_with('D');
    // A Slack Connect external-org user can DM the bot even though their
    // home workspace never installed it: their DM carries the sender's
    // org as the inner team while the envelope resolves to our install.
    // Gate DMs only — shared-channel posts keep their own addressing
    // rules — and only on `T…` workspace ids (`user_team` can be an
    // enterprise `E…` id that must not fire the gate).
    if is_dm {
        let author_team = str_field(msg, "user_team")
            .or_else(|| str_field(msg, "team_id"))
            .or_else(|| str_field(msg, "team"))
            .or_else(|| str_field(event, "user_team"));
        if let Some(team) = author_team
            && team != live.team
            && team.starts_with('T')
        {
            return Ok(None);
        }
    }
    let user = str_field(msg, "user")
        .or_else(|| str_field(event, "user"))
        .ok_or_else(|| malformed("message event without user"))?
        .to_owned();
    let ts = str_field(msg, "ts")
        .or_else(|| str_field(msg, "event_ts"))
        .or_else(|| str_field(event, "event_ts"))
        .ok_or_else(|| malformed("message event without ts"))?
        .to_owned();
    let timestamp = parse_ts_f64(&ts)?;
    if user == bot {
        return Ok(None);
    }
    let is_bot = msg.get("bot_id").is_some() || msg_subtype == "bot_message";
    if is_dm && live.disable_dms {
        return Ok(None);
    }
    if live.ignored_channels.iter().any(|c| c == &channel) {
        return Ok(None);
    }
    if !is_dm
        && !live.allowed_channels.is_empty()
        && !live.allowed_channels.iter().any(|c| c == &channel)
    {
        return Ok(None);
    }
    let thread_raw = str_field(msg, "thread_ts")
        .or_else(|| str_field(event, "thread_ts"))
        .map(ToOwned::to_owned);
    let is_reply = thread_raw.as_deref().is_some_and(|thread| thread != ts);
    let root = thread_raw.unwrap_or_else(|| ts.clone());

    let raw_text = msg.get("text").and_then(Value::as_str).unwrap_or("");
    let mut scan = MentionScan::default();
    scan_text_mentions(raw_text, bot, &mut scan);
    let mut rich_text_out = String::new();
    if let Some(blocks) = msg.get("blocks") {
        scan_rich_blocks(blocks, bot, &mut scan, &mut rich_text_out);
    }
    let mentioned = scan.bot || event_type == "app_mention";
    let other_mention = scan.other;
    let mut text = if raw_text.is_empty() && !rich_text_out.is_empty() {
        rich_text_out
    } else {
        raw_text.to_owned()
    };
    if scan.bot {
        let stripped = strip_bot_mentions(&text, bot);
        if stripped != text {
            text = stripped.trim().to_owned();
        }
    }

    let in_list = |list: &[String]| list.iter().any(|c| c == &channel);
    let addressed = if is_dm || mentioned {
        true
    } else if (live.ignore_other_user_mentions && other_mention)
        || (is_reply && (live.thread_require_mention || live.strict_mention))
    {
        false
    } else if is_reply && touched.contains(&(channel.clone(), root.clone())) {
        true
    } else if in_list(&live.require_mention_channels) {
        false
    } else if in_list(&live.free_response_channels) {
        true
    } else if live.strict_mention {
        // Strict mode ignores unmentioned, non-free posts until the bot
        // is @-mentioned again (Python `_channel_gate_allows` strict
        // branch, which also runs before the wake check).
        false
    } else {
        !live.require_mention
    };
    // Unaddressed events are dropped, except channel thread
    // follow-ups, which are emitted unaddressed unless silence is
    // configured (Plan 01 has no per-event reply-expectation flag).
    if !addressed && !(is_reply && !is_dm && !live.thread_followup_silence) {
        return Ok(None);
    }

    let (kind, route_thread) = if is_reply {
        (Kind::Thread, Some(root))
    } else if is_dm {
        let thread = live.dm_top_level_threads_as_sessions.then(|| ts.clone());
        (Kind::Dm, thread)
    } else if channel_type == "mpim" || channel_type == "group" {
        let thread = live.reply_in_thread.then(|| ts.clone());
        (Kind::Group, thread)
    } else {
        let thread = live.reply_in_thread.then(|| ts.clone());
        (Kind::Channel, thread)
    };
    let files = message_files(msg, &live.team);
    Ok(Some(Event {
        msg: InboundMessage {
            platform: PLATFORM.to_owned(),
            chat_id: channel.clone(),
            user_id: user,
            text,
            message_id: Some(ts.clone()),
            timestamp,
        },
        route: Route {
            chat: channel,
            kind,
            thread: route_thread,
            scope: Some(live.team.clone()),
        },
        event_id: ts,
        files,
        addressed,
        callback: None,
        bot: is_bot,
    }))
}

/// Build the persisted ref for one inbound file: a JSON array of the
/// authenticated workspace team and the file id. Never a URL.
pub(crate) fn file_ref(team: &str, file_id: &str) -> String {
    Value::Array(vec![
        Value::String(team.to_owned()),
        Value::String(file_id.to_owned()),
    ])
    .to_string()
}

/// True for audio-only voice clips (`slack_audio` subtype or an
/// `audio_message*` name, mirroring the Python upstream). `slack_video`
/// clips carry a real video track and are deliberately not matched.
fn is_voice_clip(entry: &Value) -> bool {
    let subtype = entry
        .get("subtype")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if subtype == "slack_video" {
        return false;
    }
    if subtype == "slack_audio" {
        return true;
    }
    entry
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
        .starts_with("audio_message")
}

/// [`FileKind`] from the descriptor MIME type and voice-clip heuristics.
/// Anything that is not image, voice, audio or video (including an
/// absent or untyped descriptor) defaults to [`FileKind::Document`].
fn file_kind(mimetype: Option<&str>, entry: &Value) -> FileKind {
    if is_voice_clip(entry) {
        return FileKind::Voice;
    }
    let lower = mimetype.unwrap_or("").trim().to_ascii_lowercase();
    if lower.starts_with("image/") {
        FileKind::Image
    } else if lower.starts_with("audio/") {
        FileKind::Audio
    } else if lower.starts_with("video/") {
        FileKind::Video
    } else {
        FileKind::Document
    }
}

/// Map one file descriptor to a [`RemoteFile`] under `team`.
/// Descriptors without an id are skipped; `url_private[_download]`
/// fields are never read, so no URL can enter the durable event.
fn file_descriptor(entry: &Value, team: &str) -> Option<RemoteFile> {
    let descriptor = entry.as_object()?;
    let file_id = descriptor
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())?;
    let mime = descriptor
        .get("mimetype")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|mime| !mime.is_empty());
    let name = descriptor
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .or_else(|| {
            descriptor
                .get("title")
                .and_then(Value::as_str)
                .filter(|title| !title.is_empty())
        })
        .map(ToOwned::to_owned);
    Some(RemoteFile {
        id: file_ref(team, file_id),
        kind: file_kind(mime, entry),
        name,
        mime: mime.map(ToOwned::to_owned),
        size: descriptor.get("size").and_then(Value::as_u64),
    })
}

/// Map a message's own `files` plus the files of forwarded
/// (`is_share`) attachments to [`RemoteFile`] descriptors under the
/// authenticated `team`, deduped by file id with the first copy kept.
/// Anything else (permalink unfurls, descriptors without ids) is
/// skipped; a single bad descriptor never drops the message.
pub(crate) fn message_files(msg: &Value, team: &str) -> Vec<RemoteFile> {
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut push = |entry: &Value| {
        let id = entry
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty());
        let Some(id) = id else { return };
        if !seen.insert(id.to_owned()) {
            return;
        }
        if let Some(file) = file_descriptor(entry, team) {
            out.push(file);
        }
    };
    if let Some(files) = msg.get("files").and_then(Value::as_array) {
        for entry in files {
            push(entry);
        }
    }
    if let Some(attachments) = msg.get("attachments").and_then(Value::as_array) {
        for attachment in attachments {
            let shared = attachment
                .get("is_share")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if !shared {
                continue;
            }
            if let Some(files) = attachment.get("files").and_then(Value::as_array) {
                for entry in files {
                    push(entry);
                }
            }
        }
    }
    out
}

fn normalize_slash_command(payload: &Value) -> Result<InboundMessage, AdapterError> {
    let channel = str_field(payload, "channel_id")
        .ok_or_else(|| malformed("slash command without channel_id"))?
        .to_owned();
    let user = str_field(payload, "user_id")
        .ok_or_else(|| malformed("slash command without user_id"))?
        .to_owned();
    let command = str_field(payload, "command").unwrap_or("");
    let args = payload
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let text = if args.is_empty() {
        command.to_owned()
    } else {
        format!("{command} {args}")
    };
    let ts = str_field(payload, "ts");
    let timestamp = match ts {
        Some(raw) => parse_ts_f64(raw)?,
        None => 0.0,
    };
    Ok(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id: channel,
        user_id: user,
        text,
        message_id: ts.map(ToOwned::to_owned),
        timestamp,
    })
}

/// Action id every S4 choice button carries. The button `value` is the
/// opaque gateway token, carried back unchanged in the click event's
/// callback; clicks on any other control are rejected.
pub const CHOICE_ACTION_ID: &str = "hermes_choice";

/// Lowercase SHA-256 hex of raw material (trigger ids are hashed into
/// event ids so the capability itself is never stored).
fn sha256_hex(raw: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(raw.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Event id for a slash-command event: `slash:<hex>`. `private_reply`
/// matches this prefix.
pub fn slash_event_id(trigger_id: &str) -> String {
    format!("slash:{}", sha256_hex(trigger_id))
}

/// Event id for a `/hermes` free-form question: `ask:<hex>` instead of
/// `slash:`, so the reply stays public.
pub fn ask_event_id(trigger_id: &str) -> String {
    format!("ask:{}", sha256_hex(trigger_id))
}

/// Event id for a button-click event: `button:<hex>`.
pub fn button_event_id(trigger_id: &str) -> String {
    format!("button:{}", sha256_hex(trigger_id))
}

/// One field that may be a bare id string or an `{id}` object (slash
/// forms use bare `team_id`/`channel_id`/`user_id`; `block_actions`
/// uses `team`/`channel`/`user` objects).
fn id_field<'a>(value: &'a Value, field: &str) -> Option<&'a str> {
    match value.get(field) {
        Some(Value::String(id)) if !id.is_empty() => Some(id.as_str()),
        Some(Value::Object(map)) => map
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty()),
        _ => None,
    }
}

/// Decode one `application/x-www-form-urlencoded` component: `+` is a
/// space, `%XX` must be well-formed hex decoding to valid UTF-8.
fn decode_form_component(raw: &str) -> Result<String, AdapterError> {
    fn hex_val(byte: u8) -> Option<u8> {
        match byte {
            b'0'..=b'9' => Some(byte - b'0'),
            b'a'..=b'f' => Some(byte - b'a' + 10),
            b'A'..=b'F' => Some(byte - b'A' + 10),
            _ => None,
        }
    }
    let bytes = raw.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' => {
                let pair = bytes.get(i + 1..i + 3).ok_or_else(|| {
                    malformed("form field has a truncated percent escape".to_owned())
                })?;
                match (hex_val(pair[0]), hex_val(pair[1])) {
                    (Some(hi), Some(lo)) => {
                        out.push((hi << 4) | lo);
                        i += 3;
                    }
                    _ => {
                        return Err(malformed(
                            "form field has an invalid percent escape".to_owned(),
                        ));
                    }
                }
            }
            byte => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8(out).map_err(|_| malformed("form field is not valid UTF-8".to_owned()))
}

/// Parsed shape of a verified S4 form body: URL-encoded slash params or
/// one encoded JSON `payload` carrying a `block_actions` interaction.
pub enum SlashForm {
    Slash(Value),
    Actions(Value),
}

/// Parse a verified `application/x-www-form-urlencoded` body without
/// touching the network. Duplicate keys are rejected (a second value
/// would smuggle a second meaning), as are mixed shapes (a `command`
/// beside a `payload`) and bodies with neither. Slash params keep the
/// wire fields plus optional thread context; the JSON payload is
/// returned as parsed for the interaction normalizer to validate.
pub fn parse_slash_form(body: &str) -> Result<SlashForm, AdapterError> {
    if body.is_empty() {
        return Err(malformed("empty form body"));
    }
    let mut pairs: Vec<(String, String)> = Vec::new();
    for segment in body.split('&') {
        let (raw_key, raw_value) = segment
            .split_once('=')
            .ok_or_else(|| malformed("form field without '='"))?;
        pairs.push((
            decode_form_component(raw_key)?,
            decode_form_component(raw_value)?,
        ));
    }
    let mut seen: HashSet<&str> = HashSet::new();
    for (key, _) in &pairs {
        if !seen.insert(key.as_str()) {
            return Err(malformed(format!("duplicate form field: {key}")));
        }
    }
    let get = |name: &str| {
        pairs
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.clone())
    };
    if get("payload").is_some() {
        if pairs.len() != 1 {
            return Err(malformed("mixed form shape: payload with slash fields"));
        }
        let raw = get("payload").expect("payload presence checked above");
        let value: Value = serde_json::from_str(&raw)
            .map_err(|e| malformed(format!("payload is not JSON: {e}")))?;
        if !value.is_object() {
            return Err(malformed("payload is not a JSON object"));
        }
        return Ok(SlashForm::Actions(value));
    }
    if get("command").is_none() {
        return Err(malformed("form has neither command nor payload"));
    }
    let required = |name: &str| match get(name) {
        Some(value) if !value.is_empty() => Ok(value),
        _ => Err(malformed(format!("slash form without {name}"))),
    };
    let mut params = serde_json::Map::new();
    for field in ["team_id", "channel_id", "user_id", "command", "trigger_id"] {
        params.insert(field.to_owned(), Value::String(required(field)?));
    }
    params.insert(
        "text".to_owned(),
        Value::String(get("text").unwrap_or_default()),
    );
    for field in ["thread_ts", "message_ts", "channel_type"] {
        if let Some(value) = get(field)
            && !value.is_empty()
        {
            params.insert(field.to_owned(), Value::String(value));
        }
    }
    Ok(SlashForm::Slash(Value::Object(params)))
}

/// Preferred thread anchor for an interaction payload: `thread_ts` over
/// `message_ts`, scanned across the top level, `message` and `container`
/// (mirrors Python `slash_thread_id`).
fn interaction_thread(payload: &Value) -> Option<String> {
    let null = Value::Null;
    let scopes = [
        payload,
        payload.get("message").unwrap_or(&null),
        payload.get("container").unwrap_or(&null),
    ];
    for key in ["thread_ts", "message_ts"] {
        for scope in scopes.iter() {
            if let Some(ts) = scope
                .get(key)
                .and_then(Value::as_str)
                .filter(|ts| !ts.is_empty())
            {
                return Some(ts.to_owned());
            }
        }
    }
    None
}

/// Route kind for an interaction: an anchored reply threads, DMs stay
/// direct, group/MPIM channels group, everything else is a channel —
/// matching the message path so commands land in the same session.
fn interaction_kind(
    is_dm: bool,
    thread: Option<String>,
    channel_type: &str,
) -> (Kind, Option<String>) {
    if let Some(root) = thread {
        return (Kind::Thread, Some(root));
    }
    if is_dm {
        return (Kind::Dm, None);
    }
    if channel_type == "group" || channel_type == "mpim" {
        return (Kind::Group, None);
    }
    (Kind::Channel, None)
}

/// Whether `channel` is gated out for an interaction: DMs disabled,
/// explicitly ignored, or outside a non-empty allowlist. Mention policy
/// never applies — a slash or a click is an explicit invocation.
fn interaction_gated(live: &SlackLive, channel: &str, is_dm: bool) -> bool {
    if is_dm && live.disable_dms {
        return true;
    }
    if live.ignored_channels.iter().any(|c| c == channel) {
        return true;
    }
    if !is_dm
        && !live.allowed_channels.is_empty()
        && !live.allowed_channels.iter().any(|c| c == channel)
    {
        return true;
    }
    false
}

/// Normalize one slash-command payload (Socket Mode shape or
/// form-derived) into a rich [`Event`] under the live configuration.
///
/// - `/hermes` maps its supported subcommand to that slash
///   (`compact` maps to `/compress`, empty maps to `/help`); other
///   text is an ordinary public question (`ask:` event id).
/// - Native slashes keep Slack's raw argument spacing verbatim; names
///   outside the installed manifest (`live.commands`) are rejected
///   with an error naming the missing manifest entry, never answered
///   publicly.
/// - `Ok(None)` is a policy drop (foreign team, gated channel/DM).
pub(crate) fn normalize_slash_event(
    payload: &Value,
    live: &SlackLive,
) -> Result<Option<Event>, AdapterError> {
    let team = id_field(payload, "team")
        .or_else(|| id_field(payload, "team_id"))
        .unwrap_or("");
    if team != live.team {
        return Ok(None);
    }
    let channel = id_field(payload, "channel_id")
        .or_else(|| id_field(payload, "channel"))
        .ok_or_else(|| malformed("slash command without channel"))?
        .to_owned();
    let user = id_field(payload, "user_id")
        .or_else(|| id_field(payload, "user"))
        .ok_or_else(|| malformed("slash command without user"))?
        .to_owned();
    let trigger = str_field(payload, "trigger_id")
        .filter(|trigger| !trigger.is_empty())
        .ok_or_else(|| malformed("slash command without trigger_id"))?;
    let command_raw = payload.get("command").and_then(Value::as_str).unwrap_or("");
    let name = command_raw.strip_prefix('/').unwrap_or(command_raw).trim();
    let raw_text = payload.get("text").and_then(Value::as_str).unwrap_or("");
    let known = |candidate: &str| {
        live.commands
            .iter()
            .any(|entry| entry.strip_prefix('/').unwrap_or(entry) == candidate)
    };
    // `(text, private)`: only `slash:` events answer privately.
    let (text, private) = if name == "hermes" || name.is_empty() {
        let stripped = raw_text.trim();
        if stripped.is_empty() {
            ("/help".to_owned(), true)
        } else {
            let first_end = stripped.find(char::is_whitespace).unwrap_or(stripped.len());
            let (first, rest) = (&stripped[..first_end], stripped[first_end..].trim_start());
            if first == "compact" {
                (
                    if rest.is_empty() {
                        "/compress".to_owned()
                    } else {
                        format!("/compress {rest}")
                    },
                    true,
                )
            } else if known(first) {
                (
                    if rest.is_empty() {
                        format!("/{first}")
                    } else {
                        format!("/{first} {rest}")
                    },
                    true,
                )
            } else {
                (stripped.to_owned(), false)
            }
        }
    } else if known(name) {
        (
            if raw_text.is_empty() {
                format!("/{name}")
            } else {
                format!("/{name} {raw_text}")
            },
            true,
        )
    } else {
        return Err(malformed(format!(
            "unknown slash command /{name}: add it to features.slash_commands in the app manifest"
        )));
    };
    let channel_type = payload
        .get("channel_type")
        .and_then(Value::as_str)
        .unwrap_or("");
    let is_dm = channel_type == "im" || channel.starts_with('D');
    if interaction_gated(live, &channel, is_dm) {
        return Ok(None);
    }
    let thread = interaction_thread(payload);
    let (kind, route_thread) = interaction_kind(is_dm, thread.clone(), channel_type);
    let timestamp = thread
        .as_deref()
        .and_then(|ts| ts.parse::<f64>().ok())
        .filter(|ts| ts.is_finite())
        .unwrap_or(0.0);
    let event_id = if private {
        slash_event_id(trigger)
    } else {
        ask_event_id(trigger)
    };
    Ok(Some(Event {
        msg: InboundMessage {
            platform: PLATFORM.to_owned(),
            chat_id: channel.clone(),
            user_id: user,
            text,
            message_id: None,
            timestamp,
        },
        route: Route {
            chat: channel,
            kind,
            thread: route_thread,
            scope: Some(live.team.clone()),
        },
        event_id,
        files: Vec::new(),
        addressed: true,
        callback: None,
        bot: false,
    }))
}

/// Normalize one `block_actions` payload (Socket Mode shape or
/// form-decoded) into a rich [`Event`]. Extracts `team.id`, `user.id`,
/// `channel.id`, `container.message_ts` and the first action only:
/// multi-actions and foreign controls are rejected. The trigger id and
/// any response URL never enter the event — only the `button:` event
/// id derives from the trigger. `message_id` is the prompt receipt and
/// `callback` carries `(prompt receipt, opaque gateway token)`.
/// `Ok(None)` is a policy drop (foreign team, gated channel/DM).
pub(crate) fn normalize_block_actions(
    payload: &Value,
    live: &SlackLive,
) -> Result<Option<Event>, AdapterError> {
    if payload.get("type").and_then(Value::as_str) != Some("block_actions") {
        return Err(malformed("interaction payload is not block_actions"));
    }
    let team = id_field(payload, "team")
        .or_else(|| id_field(payload, "team_id"))
        .unwrap_or("");
    if team != live.team {
        return Ok(None);
    }
    let user = id_field(payload, "user")
        .or_else(|| id_field(payload, "user_id"))
        .ok_or_else(|| malformed("block_actions without user"))?
        .to_owned();
    let channel = id_field(payload, "channel")
        .or_else(|| id_field(payload, "channel_id"))
        .ok_or_else(|| malformed("block_actions without channel"))?
        .to_owned();
    let trigger = str_field(payload, "trigger_id")
        .filter(|trigger| !trigger.is_empty())
        .ok_or_else(|| malformed("block_actions without trigger_id"))?;
    let prompt_ts = payload
        .get("container")
        .and_then(|container| container.get("message_ts"))
        .and_then(Value::as_str)
        .filter(|ts| !ts.is_empty())
        .ok_or_else(|| malformed("block_actions without container.message_ts"))?
        .to_owned();
    let actions = payload
        .get("actions")
        .and_then(Value::as_array)
        .ok_or_else(|| malformed("block_actions without actions"))?;
    if actions.len() != 1 {
        return Err(malformed(format!(
            "block_actions carries {} actions; exactly one is accepted",
            actions.len()
        )));
    }
    let action = &actions[0];
    if action.get("action_id").and_then(Value::as_str) != Some(CHOICE_ACTION_ID) {
        return Err(malformed("block_actions for an unknown control"));
    }
    let value = action
        .get("value")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| malformed("block_actions action without value"))?
        .to_owned();
    let is_dm = channel.starts_with('D');
    if interaction_gated(live, &channel, is_dm) {
        return Ok(None);
    }
    let thread = payload
        .get("message")
        .and_then(|message| message.get("thread_ts"))
        .and_then(Value::as_str)
        .filter(|ts| !ts.is_empty())
        .map(ToOwned::to_owned);
    let (kind, route_thread) = interaction_kind(is_dm, thread, "");
    let timestamp = parse_ts_f64(&prompt_ts)?;
    Ok(Some(Event {
        msg: InboundMessage {
            platform: PLATFORM.to_owned(),
            chat_id: channel.clone(),
            user_id: user,
            text: String::new(),
            message_id: Some(prompt_ts.clone()),
            timestamp,
        },
        route: Route {
            chat: channel,
            kind,
            thread: route_thread,
            scope: Some(live.team.clone()),
        },
        event_id: button_event_id(trigger),
        files: Vec::new(),
        addressed: true,
        callback: Some((prompt_ts, value)),
        bot: false,
    }))
}

/// Thread ts for watermarking an inbound message: the event's `thread_ts`
/// when present, else the message's own `ts` (top-level messages are their
/// own thread root). Extracted from the payload so normalization stays
/// faithful to the frozen `InboundMessage` shape.
pub fn thread_ts_of(raw: &str) -> Option<String> {
    let value: Value = serde_json::from_str(raw).ok()?;
    let event = value
        .get("payload")
        .and_then(|p| p.get("event"))
        .or_else(|| value.get("event"))?;
    let msg = event
        .get("message")
        .filter(|_| event.get("subtype").and_then(Value::as_str) == Some("message_changed"))
        .unwrap_or(event);
    str_field(msg, "thread_ts")
        .or_else(|| str_field(msg, "ts"))
        .map(ToOwned::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn envelope(event: Value) -> String {
        json_frame("ev-1", Value::Object(serde_json::Map::new()), event)
    }

    fn json_frame(id: &str, _extra: Value, event: Value) -> String {
        serde_json::json!({
            "envelope_id": id,
            "type": "events_api",
            "accepts_response_payload": false,
            "payload": {"type": "event_callback", "event": event},
        })
        .to_string()
    }

    #[test]
    fn message_event_normalizes() {
        let raw = envelope(serde_json::json!({
            "type": "message", "user": "U1", "channel": "C1",
            "text": "hello world", "ts": "1700000000.000123",
            "channel_type": "channel",
        }));
        let msg = normalize_envelope(&raw).expect("ok").expect("some");
        assert_eq!(msg.platform, "slack");
        assert_eq!(msg.chat_id, "C1");
        assert_eq!(msg.user_id, "U1");
        assert_eq!(msg.text, "hello world");
        assert_eq!(msg.message_id.as_deref(), Some("1700000000.000123"));
        assert!((msg.timestamp - 1700000000.000123).abs() < 1e-6);
        assert_eq!(extract_envelope_id(&raw).as_deref(), Some("ev-1"));
        assert_eq!(ack_payload("ev-1"), "{\"envelope_id\":\"ev-1\"}");
    }

    #[test]
    fn app_mention_and_message_changed_normalize() {
        let mention = envelope(serde_json::json!({
            "type": "app_mention", "user": "U2", "channel": "C9",
            "text": "<@UBOT> ping", "ts": "1700000001.5",
        }));
        let msg = normalize_envelope(&mention).expect("ok").expect("some");
        assert_eq!(msg.user_id, "U2");

        let edited = envelope(serde_json::json!({
            "type": "message", "subtype": "message_changed",
            "channel": "C1", "event_ts": "1700000002.0",
            "message": {"type":"message","user":"U1","ts":"1700000000.000123","text":"edited"},
        }));
        let msg = normalize_envelope(&edited).expect("ok").expect("some");
        assert_eq!(msg.text, "edited");
        assert_eq!(msg.message_id.as_deref(), Some("1700000000.000123"));
    }

    #[test]
    fn slash_command_normalizes() {
        let raw = serde_json::json!({
            "envelope_id": "cmd-1", "type": "slash_commands",
            "payload": {"type": "slash_commands", "command": "/status",
                        "text": "now", "user_id": "U1", "channel_id": "D1"},
        })
        .to_string();
        let msg = normalize_envelope(&raw).expect("ok").expect("some");
        assert_eq!(msg.text, "/status now");
        assert_eq!(msg.chat_id, "D1");
        assert_eq!(msg.user_id, "U1");
    }

    #[test]
    fn drops_non_conversational_frames() {
        let hello = r#"{"type":"hello","num_connections":1}"#;
        assert!(normalize_envelope(hello).expect("ok").is_none());

        let bot = envelope(serde_json::json!({
            "type": "message", "subtype": "bot_message", "bot_id": "B1",
            "user": "U9", "channel": "C1", "text": "echo", "ts": "1700000000.1",
        }));
        assert!(normalize_envelope(&bot).expect("ok").is_none());

        let joined = envelope(serde_json::json!({
            "type": "message", "subtype": "channel_join",
            "user": "U1", "channel": "C1", "text": "joined", "ts": "1700000000.1",
        }));
        assert!(normalize_envelope(&joined).expect("ok").is_none());

        let reaction = envelope(serde_json::json!({
            "type": "reaction_added", "user": "U1",
        }));
        assert!(normalize_envelope(&reaction).expect("ok").is_none());
    }

    #[test]
    fn malformed_frames_are_errors_not_panics() {
        for raw in [
            "{not json",
            "",
            r#"{"type":"events_api"}"#, // no payload
            r#"{"envelope_id":"x","type":"events_api","payload":{"type":"event_callback"}}"#,
            // message missing channel
            r#"{"envelope_id":"x","type":"events_api","payload":{"type":"event_callback","event":{"type":"message","user":"U1","text":"hi","ts":"1700000000.1"}}}"#,
            // message missing user
            r#"{"envelope_id":"x","type":"events_api","payload":{"type":"event_callback","event":{"type":"message","channel":"C1","text":"hi","ts":"1700000000.1"}}}"#,
            // message missing ts
            r#"{"envelope_id":"x","type":"events_api","payload":{"type":"event_callback","event":{"type":"message","channel":"C1","user":"U1","text":"hi"}}}"#,
            // unparseable ts
            r#"{"envelope_id":"x","type":"events_api","payload":{"type":"event_callback","event":{"type":"message","channel":"C1","user":"U1","text":"hi","ts":"soon"}}}"#,
        ] {
            match normalize_envelope(raw) {
                Err(AdapterError::Malformed { platform, .. }) => assert_eq!(platform, "slack"),
                other => panic!("expected Malformed for {raw:?}, got {other:?}"),
            }
        }
        assert_eq!(extract_envelope_id("{not json"), None);
    }

    fn live_default() -> crate::adapter::SlackLive {
        crate::adapter::SlackLive {
            mode: crate::adapter::SlackMode::Socket,
            team: "T1".to_owned(),
            checkpoint: std::path::PathBuf::from("slack-T1.json"),
            require_mention: true,
            thread_require_mention: false,
            strict_mention: false,
            ignore_other_user_mentions: false,
            thread_followup_silence: false,
            disable_dms: false,
            reply_in_thread: true,
            dm_top_level_threads_as_sessions: true,
            allowed_channels: Vec::new(),
            ignored_channels: Vec::new(),
            free_response_channels: Vec::new(),
            require_mention_channels: Vec::new(),
            commands: Vec::new(),
        }
    }

    fn rich_payload(event: Value) -> Value {
        serde_json::json!({
            "type": "event_callback", "team_id": "T1", "event_id": "Ev1",
            "event": event,
        })
    }

    #[test]
    fn app_mention_and_message_share_workspace_key() {
        use std::collections::HashSet;
        let live = live_default();
        let touched: HashSet<(String, String)> = HashSet::new();
        let mention = normalize_rich_message(
            &rich_payload(serde_json::json!({
                "type": "app_mention", "user": "U1", "channel": "C1",
                "text": "<@UBOT> hi", "ts": "1.000001", "channel_type": "channel",
            })),
            &live,
            Some("UBOT"),
            &touched,
        )
        .expect("ok")
        .expect("some");
        let message = normalize_rich_message(
            &rich_payload(serde_json::json!({
                "type": "message", "user": "U1", "channel": "C1",
                "text": "<@UBOT> hi", "ts": "1.000001", "channel_type": "channel",
            })),
            &live,
            Some("UBOT"),
            &touched,
        )
        .expect("ok")
        .expect("some");
        assert_eq!(mention.event_id, "1.000001");
        assert_eq!(mention.event_id, message.event_id);
        assert_eq!(mention.route.scope.as_deref(), Some("T1"));
        assert_eq!(message.route.scope.as_deref(), Some("T1"));
        assert_eq!(
            hermes_gateway::messaging::chat_key("", &mention, false, false),
            hermes_gateway::messaging::chat_key("", &message, false, false)
        );
        assert!(mention.addressed && message.addressed);
        assert_eq!(mention.msg.text, "hi");
        assert_eq!(mention.msg.message_id.as_deref(), Some("1.000001"));
    }

    #[test]
    fn rich_drops_foreign_team_own_user_and_unknown_bot() {
        use std::collections::HashSet;
        let live = live_default();
        let touched: HashSet<(String, String)> = HashSet::new();
        let foreign = serde_json::json!({
            "type": "event_callback", "team_id": "T2",
            "event": {"type": "app_mention", "user": "U1", "channel": "C1",
                      "text": "<@UBOT> hi", "ts": "1.000001"},
        });
        assert!(
            normalize_rich_message(&foreign, &live, Some("UBOT"), &touched)
                .expect("ok")
                .is_none()
        );
        // Slack Connect DM author from another workspace.
        let connect = rich_payload(serde_json::json!({
            "type": "message", "user": "U9", "user_team": "T9", "channel": "D1",
            "text": "hi", "ts": "1.000002", "channel_type": "im",
        }));
        assert!(
            normalize_rich_message(&connect, &live, Some("UBOT"), &touched)
                .expect("ok")
                .is_none()
        );
        let own = rich_payload(serde_json::json!({
            "type": "message", "user": "UBOT", "channel": "C1",
            "text": "echo", "ts": "1.000003", "channel_type": "channel",
        }));
        assert!(
            normalize_rich_message(&own, &live, Some("UBOT"), &touched)
                .expect("ok")
                .is_none()
        );
        // Identity unresolved: rich messages stay unavailable.
        let pending = rich_payload(serde_json::json!({
            "type": "app_mention", "user": "U1", "channel": "C1",
            "text": "<@UBOT> hi", "ts": "1.000004", "channel_type": "channel",
        }));
        assert!(
            normalize_rich_message(&pending, &live, None, &touched)
                .expect("ok")
                .is_none()
        );
    }

    #[test]
    fn rich_kinds_and_thread_roots() {
        use hermes_gateway::Kind;
        use std::collections::HashSet;
        let live = live_default();
        let touched: HashSet<(String, String)> = HashSet::new();
        let dm = normalize_rich_message(
            &rich_payload(serde_json::json!({
                "type": "message", "user": "U1", "channel": "D1",
                "text": "hello", "ts": "1.000010", "channel_type": "im",
            })),
            &live,
            Some("UBOT"),
            &touched,
        )
        .expect("ok")
        .expect("dm some");
        assert_eq!(dm.route.kind, Kind::Dm);
        assert!(dm.addressed);
        assert_eq!(dm.route.thread.as_deref(), Some("1.000010"));

        let mut flat = live_default();
        flat.dm_top_level_threads_as_sessions = false;
        let dm_flat = normalize_rich_message(
            &rich_payload(serde_json::json!({
                "type": "message", "user": "U1", "channel": "D1",
                "text": "hello", "ts": "1.000010", "channel_type": "im",
            })),
            &flat,
            Some("UBOT"),
            &touched,
        )
        .expect("ok")
        .expect("dm some");
        assert_eq!(dm_flat.route.thread, None);

        let mpim = normalize_rich_message(
            &rich_payload(serde_json::json!({
                "type": "message", "user": "U1", "channel": "G1",
                "text": "<@UBOT> hi", "ts": "1.000011", "channel_type": "mpim",
            })),
            &live,
            Some("UBOT"),
            &touched,
        )
        .expect("ok")
        .expect("mpim some");
        assert_eq!(mpim.route.kind, Kind::Group);

        let reply = normalize_rich_message(
            &rich_payload(serde_json::json!({
                "type": "message", "user": "U1", "channel": "C1",
                "text": "<@UBOT> again", "ts": "2.000001", "thread_ts": "1.000001",
                "channel_type": "channel",
            })),
            &live,
            Some("UBOT"),
            &touched,
        )
        .expect("ok")
        .expect("reply some");
        assert_eq!(reply.route.kind, Kind::Thread);
        assert_eq!(reply.route.thread.as_deref(), Some("1.000001"));
        assert_eq!(reply.event_id, "2.000001");

        let edited = normalize_rich_message(
            &rich_payload(serde_json::json!({
                "type": "message", "subtype": "message_changed", "channel": "C1",
                "event_ts": "3.000001",
                "message": {"type": "message", "user": "U1", "ts": "1.000020",
                            "text": "<@UBOT> edited", "channel_type": "channel"},
            })),
            &live,
            Some("UBOT"),
            &touched,
        )
        .expect("ok")
        .expect("edited some");
        assert_eq!(edited.event_id, "1.000020");
    }

    #[test]
    fn rich_mention_and_channel_gates() {
        use std::collections::HashSet;
        let live = live_default();
        let touched: HashSet<(String, String)> = HashSet::new();
        // Unmentioned top-level in a mention-required channel: dropped.
        let quiet = rich_payload(serde_json::json!({
            "type": "message", "user": "U1", "channel": "C1",
            "text": "hello", "ts": "1.000030", "channel_type": "channel",
        }));
        assert!(
            normalize_rich_message(&quiet, &live, Some("UBOT"), &touched)
                .expect("ok")
                .is_none()
        );
        // Free channel bypasses, unless also listed as require-mention.
        let mut free = live_default();
        free.free_response_channels = vec!["C2".to_owned()];
        let free_msg = rich_payload(serde_json::json!({
            "type": "message", "user": "U1", "channel": "C2",
            "text": "hello", "ts": "1.000031", "channel_type": "channel",
        }));
        let got = normalize_rich_message(&free_msg, &free, Some("UBOT"), &touched)
            .expect("ok")
            .expect("free some");
        assert!(got.addressed);
        let mut free_strict = live_default();
        free_strict.free_response_channels = vec!["C2".to_owned()];
        free_strict.require_mention_channels = vec!["C2".to_owned()];
        assert!(
            normalize_rich_message(&free_msg, &free_strict, Some("UBOT"), &touched)
                .expect("ok")
                .is_none()
        );
        // Bot-touched thread follow-up wakes without a mention.
        let mut touched2: HashSet<(String, String)> = HashSet::new();
        touched2.insert(("C1".to_owned(), "1.000001".to_owned()));
        let follow = rich_payload(serde_json::json!({
            "type": "message", "user": "U1", "channel": "C1",
            "text": "more", "ts": "2.500001", "thread_ts": "1.000001",
            "channel_type": "channel",
        }));
        let got = normalize_rich_message(&follow, &live, Some("UBOT"), &touched2)
            .expect("ok")
            .expect("follow some");
        assert!(got.addressed);
        // Thread-require-mention turns the same follow-up unaddressed.
        let mut treq = live_default();
        treq.thread_require_mention = true;
        let got = normalize_rich_message(&follow, &treq, Some("UBOT"), &touched2)
            .expect("ok")
            .expect("follow some");
        assert!(!got.addressed);
        // Silence drops that unaddressed follow-up entirely.
        let mut silent = live_default();
        silent.thread_require_mention = true;
        silent.thread_followup_silence = true;
        assert!(
            normalize_rich_message(&follow, &silent, Some("UBOT"), &touched2)
                .expect("ok")
                .is_none()
        );
        // Ignored channels always drop; allowlist does not gate DMs.
        let mut gated = live_default();
        gated.ignored_channels = vec!["C1".to_owned()];
        gated.allowed_channels = vec!["C9".to_owned()];
        assert!(
            normalize_rich_message(&quiet, &gated, Some("UBOT"), &touched)
                .expect("ok")
                .is_none()
        );
        let dm = rich_payload(serde_json::json!({
            "type": "message", "user": "U1", "channel": "D1",
            "text": "hi", "ts": "1.000032", "channel_type": "im",
        }));
        assert!(
            normalize_rich_message(&dm, &gated, Some("UBOT"), &touched)
                .expect("ok")
                .is_some()
        );
        // Tagging someone else stays quiet when configured.
        let mut other = live_default();
        other.ignore_other_user_mentions = true;
        other.free_response_channels = vec!["C2".to_owned()];
        let tagged_other = rich_payload(serde_json::json!({
            "type": "message", "user": "U1", "channel": "C2",
            "text": "<@U5> hi", "ts": "1.000033", "channel_type": "channel",
        }));
        assert!(
            normalize_rich_message(&tagged_other, &other, Some("UBOT"), &touched)
                .expect("ok")
                .is_none()
        );
    }

    #[test]
    fn non_finite_timestamps_are_malformed() {
        for ts in ["inf", "NaN", "1e400", "-inf"] {
            assert!(parse_ts_f64(ts).is_err(), "ts {ts} must be refused");
        }
        assert_eq!(
            parse_ts_f64("1700000000.000123").ok(),
            Some(1700000000.000123)
        );
    }

    #[test]
    fn thread_ts_extraction() {
        let raw = envelope(serde_json::json!({
            "type": "message", "user": "U1", "channel": "C1", "text": "reply",
            "ts": "1700000005.0", "thread_ts": "1700000000.000123",
        }));
        assert_eq!(thread_ts_of(&raw).as_deref(), Some("1700000000.000123"));
        let top = envelope(serde_json::json!({
            "type": "message", "user": "U1", "channel": "C1", "text": "root",
            "ts": "1700000000.000123",
        }));
        assert_eq!(thread_ts_of(&top).as_deref(), Some("1700000000.000123"));
        assert_eq!(thread_ts_of("{bad"), None);
    }
}
