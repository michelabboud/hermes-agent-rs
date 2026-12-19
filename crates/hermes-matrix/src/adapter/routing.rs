//! Rich Matrix room-message routing (feature `live`): normalizes sync
//! `m.room.message` events into gateway [`Event`]s.
//!
//! The gate order ports Python `_resolve_message_context`: room
//! admission first (DM-only default, plus the nonempty
//! `allowed_rooms` restriction for groups), then the mention gate
//! for non-DM rooms (explicit tag, free room, participating thread
//! or slash text), then synthetic-thread selection. The reply
//! fallback quote is stripped before text mentions are tested, so
//! quoting the bot never addresses it (Plan 02 M1). Encrypted
//! events are never normalized here: anything whose `type` is not
//! `m.room.message` (including `m.room.encrypted`) is skipped, and
//! room-state refusal for encrypted rooms is the sync owner's job
//! (M2); no plaintext is ever produced from an encrypted event.

use crate::adapter::{MatrixAdapter, MatrixScope, PLATFORM_ID};
use crate::client::MatrixClient;
use crate::dm::{RoomAdmission, classify_room};
use crate::ids::{EventId, RoomId, UserId};
use hermes_gateway::{Event, FileKind, InboundMessage, Kind, RemoteFile, Route};
use serde_json::{Map, Value};
use tokio::sync::mpsc::error::TrySendError;

/// Why rich room-message ingestion refused an event. Settlement
/// guidance for the sync caller: `Ok(None)` and the permanent
/// variants (`InvalidId`, `Malformed`) are settled drops;
/// `MissingOwnId` is a configuration error and must fail setup;
/// `QueueFull` is transient backpressure (settle false and retry);
/// `Closed` means the adapter is shutting down.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RoutingError {
    /// Rich mode has no usable own MXID in `MatrixConfig`.
    #[error("matrix own user id is not configured")]
    MissingOwnId,
    /// Room, sender, event, thread-root or reply-anchor id failed
    /// validation.
    #[error("invalid matrix identifier: {0}")]
    InvalidId(String),
    /// The event shape is structurally unusable (for example a
    /// non-object `content`).
    #[error("malformed matrix event: {0}")]
    Malformed(String),
    /// The bounded rich queue (256) is full; retry after drain.
    #[error("rich inbound queue is full")]
    QueueFull,
    /// The adapter has been shut down.
    #[error("matrix adapter is shut down")]
    Closed,
}

fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

/// Case-insensitive substring test.
fn contains_ci(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    if needle.is_ascii() && haystack.is_ascii() {
        return find_ascii_ci(haystack, needle).is_some();
    }
    haystack.to_lowercase().contains(&needle.to_lowercase())
}

/// Case-insensitive whole-word test (Python `re.search(r"\b...\b")`):
/// the match must not be flanked by word characters.
fn contains_word_ci(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let hay: Vec<char> = haystack.to_lowercase().chars().collect();
    let nee: Vec<char> = needle.to_lowercase().chars().collect();
    if nee.is_empty() || nee.len() > hay.len() {
        return false;
    }
    (0..=(hay.len() - nee.len())).any(|start| {
        hay[start..start + nee.len()] == nee[..]
            && (start == 0 || !is_word_char(hay[start - 1]))
            && (start + nee.len() >= hay.len() || !is_word_char(hay[start + nee.len()]))
    })
}

/// Byte index of an ASCII needle matched case-insensitively.
fn find_ascii_ci(haystack: &str, needle: &str) -> Option<usize> {
    let hay = haystack.as_bytes();
    let nee = needle.as_bytes();
    if nee.is_empty() || nee.len() > hay.len() {
        return None;
    }
    (0..=(hay.len() - nee.len())).find(|&start| {
        hay[start..start + nee.len()]
            .iter()
            .zip(nee.iter())
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
    })
}

/// Replace every case-insensitive occurrence of `needle`.
fn replace_ci(haystack: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() {
        return haystack.to_owned();
    }
    let hay: Vec<char> = haystack.chars().collect();
    let nee: Vec<char> = needle.chars().collect();
    let needle_lower: Vec<char> = needle.to_lowercase().chars().collect();
    if needle_lower.len() != nee.len() {
        return haystack.to_owned();
    }
    let mut out = String::with_capacity(haystack.len());
    let mut i = 0;
    while i < hay.len() {
        if i + nee.len() <= hay.len()
            && hay[i..i + nee.len()]
                .iter()
                .zip(needle_lower.iter())
                .all(|(c, lower)| c.to_lowercase().eq(std::iter::once(*lower)))
        {
            out.push_str(replacement);
            i += nee.len();
            continue;
        }
        out.push(hay[i]);
        i += 1;
    }
    out
}

/// Remove `@localpart` tokens not preceded by a word character
/// (Python `(?<![\w])@localpart\b`, case-insensitive).
fn remove_at_localpart(text: &str, localpart: &str) -> String {
    let hay: Vec<char> = text.chars().collect();
    let nee: Vec<char> = localpart.chars().collect();
    if nee.is_empty() {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < hay.len() {
        let preceded_ok = i == 0 || !is_word_char(hay[i - 1]);
        let followed_ok = i + 1 + nee.len() >= hay.len() || !is_word_char(hay[i + 1 + nee.len()]);
        if hay[i] == '@'
            && preceded_ok
            && followed_ok
            && i + 1 + nee.len() <= hay.len()
            && hay[i + 1..i + 1 + nee.len()]
                .iter()
                .zip(nee.iter())
                .all(|(a, b)| a.to_lowercase().eq(b.to_lowercase()))
        {
            i += 1 + nee.len();
            continue;
        }
        out.push(hay[i]);
        i += 1;
    }
    out
}

/// Collapse runs of spaces/tabs to one space, drop whitespace
/// before sentence punctuation, and trim (Python `_strip_mention`
/// spacing rules).
fn normalize_spacing(text: &str) -> String {
    let collapsed: Vec<char> = {
        let mut out = Vec::with_capacity(text.len());
        let mut run = 0usize;
        for ch in text.chars() {
            if ch == ' ' || ch == '\t' {
                run += 1;
                if run == 1 {
                    out.push(ch);
                }
            } else {
                run = 0;
                out.push(ch);
            }
        }
        out
    };
    let punct = &[',', '.', ';', ':', '!', '?'];
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < collapsed.len() {
        if collapsed[i].is_whitespace() {
            let mut j = i;
            while j < collapsed.len() && collapsed[j].is_whitespace() {
                j += 1;
            }
            if !(j < collapsed.len() && punct.contains(&collapsed[j])) {
                out.extend(&collapsed[i..j]);
            }
            i = j;
        } else {
            out.push(collapsed[i]);
            i += 1;
        }
    }
    out.trim().to_owned()
}

/// Strip explicit tag tokens only: Matrix.to links to the bot, the
/// complete bot MXID, then `@localpart`. Bare localpart words are
/// never removed (Python `_strip_mention`).
fn strip_mention(body: &str, own_id: &str, localpart: &str) -> String {
    let mut out = body.to_owned();
    for scheme in ["https://matrix.to/#/", "http://matrix.to/#/"] {
        out = replace_ci(&out, &format!("{scheme}{own_id}"), "");
    }
    out = replace_ci(&out, own_id, "");
    if !localpart.is_empty() {
        out = remove_at_localpart(&out, localpart);
    }
    normalize_spacing(&out)
}

/// Strip the inline `> quote\n\nreply` fallback prefix; unchanged
/// when absent (Python `_strip_reply_fallback`).
fn strip_reply_fallback(body: &str) -> String {
    if !body.starts_with("> ") {
        return body.to_owned();
    }
    let mut stripped: Vec<&str> = Vec::new();
    let mut past_fallback = false;
    for line in body.split('\n') {
        if !past_fallback {
            if line.starts_with("> ") || line == ">" {
                continue;
            }
            past_fallback = true;
            if line.is_empty() {
                continue;
            }
        }
        stripped.push(line);
    }
    if stripped.is_empty() {
        body.to_owned()
    } else {
        stripped.join("\n")
    }
}

/// `formatted_body` with every `<blockquote>…</blockquote>` span
/// removed, so a quoted mention pill never counts as a new tag.
fn formatted_without_blockquotes(formatted: &str) -> String {
    let mut out = String::with_capacity(formatted.len());
    let mut rest = formatted;
    loop {
        let Some(open) = find_ascii_ci(rest, "<blockquote") else {
            out.push_str(rest);
            return out;
        };
        out.push_str(&rest[..open]);
        let after_open = &rest[open..];
        match find_ascii_ci(after_open, "</blockquote>") {
            Some(close) => {
                rest = &after_open[close + "</blockquote>".len()..];
            }
            None => return out,
        }
    }
}

/// Validate one `mxc://server/media` attachment id, returning the
/// `(server, media)` segments. The server must satisfy
/// [`crate::ids::valid_server_name`]; the media id is one nonempty
/// segment of ASCII alphanumerics, `_` or `-`. Any query string,
/// fragment, or extra path segment is rejected: only a single clean
/// segment is ever persisted as a file id or requested from the
/// homeserver.
pub(crate) fn parse_mxc_uri(uri: &str) -> Option<(String, String)> {
    let rest = uri.strip_prefix("mxc://")?;
    if rest.contains(['?', '#']) {
        return None;
    }
    let (server, media) = rest.split_once('/')?;
    if server.is_empty() || !crate::ids::valid_server_name(server) {
        return None;
    }
    if media.is_empty()
        || media.contains('/')
        || !media
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return None;
    }
    Some((server.to_owned(), media.to_owned()))
}

/// Inbound media class for one admitted `m.image`/`m.audio`/`m.video`
/// /`m.file` event (Python `_classify_inbound_media`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MediaClass {
    Image,
    Voice,
    Audio,
    Video,
    Document,
}

/// Build the single [`RemoteFile`] for an admitted media event.
/// Returns `None` when no validated `mxc://` id can be persisted
/// (missing/invalid `url`); the caller drops the event.
fn media_file(content: &Map<String, Value>, body: &str, class: MediaClass) -> Option<RemoteFile> {
    let url = content.get("url").and_then(Value::as_str)?;
    let (server, media) = parse_mxc_uri(url)?;
    let info = content.get("info").and_then(Value::as_object);
    let mime = info
        .and_then(|info| info.get("mimetype"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let size = info
        .and_then(|info| info.get("size"))
        .and_then(Value::as_u64);
    let name = content
        .get("filename")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| {
            let base = body.rsplit('/').next().filter(|base| !base.is_empty())?;
            Some(base.to_owned())
        });
    let kind = match class {
        MediaClass::Image => FileKind::Image,
        MediaClass::Voice => FileKind::Voice,
        MediaClass::Audio => FileKind::Audio,
        MediaClass::Video => FileKind::Video,
        MediaClass::Document => FileKind::Document,
    };
    Some(RemoteFile {
        id: format!("mxc://{server}/{media}"),
        kind,
        name,
        mime,
        size,
    })
}

/// Whether the (quote-stripped) text explicitly tags the bot:
/// `m.mentions.user_ids`, the complete MXID, the Python localpart
/// word rule, or a rendered Matrix.to link outside blockquotes.
fn content_mentions_bot(reply_text: &str, content: &Value, own_id: &str, localpart: &str) -> bool {
    if let Some(ids) = content
        .get("m.mentions")
        .and_then(|mentions| mentions.get("user_ids"))
        .and_then(Value::as_array)
        && ids
            .iter()
            .filter_map(Value::as_str)
            .any(|id| id.eq_ignore_ascii_case(own_id))
    {
        return true;
    }
    if contains_ci(reply_text, own_id) {
        return true;
    }
    if contains_word_ci(reply_text, localpart) {
        return true;
    }
    if let Some(formatted) = content.get("formatted_body").and_then(Value::as_str) {
        let outside = formatted_without_blockquotes(formatted);
        if contains_ci(&outside, &format!("matrix.to/#/{own_id}")) {
            return true;
        }
    }
    false
}

impl<C: MatrixClient> MatrixAdapter<C> {
    /// Normalize one sync timeline event into a rich [`Event`] and
    /// offer it to the bounded rich queue (256). `Ok(Some(event))`
    /// means admitted and queued; `Ok(None)` means policy drop
    /// (not a message, self-send, unaddressed room text, duplicate)
    /// and counts as settled for the sync cursor. Errors follow
    /// the settlement mapping on [`RoutingError`]. The raw event
    /// id is preserved as both `msg.message_id` and `event_id`;
    /// an existing `m.thread` root (or a synthetic root chosen by
    /// `MatrixRouting`) rides in `route.thread`, distinct from it.
    pub fn ingest_room_event(
        &self,
        room_id: &str,
        joined_member_count: Option<usize>,
        event: &Value,
    ) -> Result<Option<Event>, RoutingError> {
        if event.get("type").and_then(Value::as_str) != Some("m.room.message") {
            return Ok(None);
        }
        let content_value = event
            .get("content")
            .ok_or_else(|| RoutingError::Malformed("content is missing".to_owned()))?;
        let content_obj = content_value
            .as_object()
            .ok_or_else(|| RoutingError::Malformed("content is not an object".to_owned()))?;

        let relates_to: Option<&Map<String, Value>> = match content_obj.get("m.relates_to") {
            None | Some(Value::Null) => None,
            Some(value) => Some(value.as_object().ok_or_else(|| {
                RoutingError::Malformed("m.relates_to is not an object".to_owned())
            })?),
        };
        if relates_to
            .and_then(|relates| relates.get("rel_type"))
            .and_then(Value::as_str)
            == Some("m.replace")
        {
            return Ok(None);
        }

        // Encrypted attachment metadata never enters the queue: a
        // `content.file` object means the bytes are ciphertext the
        // plaintext client cannot (and must not try to) use.
        if content_obj.contains_key("file") {
            return Ok(None);
        }

        let msgtype = content_obj
            .get("msgtype")
            .and_then(Value::as_str)
            .unwrap_or("");
        // Plain text (notices only when configured), else one media
        // class. `m.audio` with the MSC3245 voice marker rides Voice;
        // anything else is not admitted.
        let media_class = match msgtype {
            "m.text" => None,
            "m.notice" if self.config.process_notices => None,
            "m.image" => Some(MediaClass::Image),
            "m.video" => Some(MediaClass::Video),
            "m.file" => Some(MediaClass::Document),
            "m.audio" => Some(
                if content_obj
                    .get("org.matrix.msc3245.voice")
                    .is_some_and(|marker| !marker.is_null())
                {
                    MediaClass::Voice
                } else {
                    MediaClass::Audio
                },
            ),
            _ => return Ok(None),
        };
        let is_notice = media_class.is_none() && msgtype == "m.notice";

        let own_raw = self
            .config
            .own_user_id
            .as_deref()
            .filter(|own| !own.trim().is_empty())
            .ok_or(RoutingError::MissingOwnId)?;
        let own = UserId::parse_user_id(own_raw)
            .map_err(|_| RoutingError::MissingOwnId)?
            .to_string();
        let localpart = own
            .strip_prefix('@')
            .and_then(|rest| rest.split(':').next())
            .unwrap_or("")
            .to_owned();

        let room = RoomId::parse_room_id(room_id)
            .map_err(|e| RoutingError::InvalidId(format!("room_id: {e}")))?;
        let sender_raw = event
            .get("sender")
            .and_then(Value::as_str)
            .ok_or_else(|| RoutingError::InvalidId("sender: missing".to_owned()))?;
        let sender = UserId::parse_user_id(sender_raw)
            .map_err(|e| RoutingError::InvalidId(format!("sender: {e}")))?;
        if own.eq_ignore_ascii_case(sender.as_str()) {
            return Ok(None);
        }
        let event_id_raw = event
            .get("event_id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .ok_or_else(|| RoutingError::InvalidId("event_id: missing".to_owned()))?;
        let event_id = EventId::parse(event_id_raw)
            .map_err(|e| RoutingError::InvalidId(format!("event_id: {e}")))?
            .to_string();

        if self.seen.lock().expect("dedup lock").contains(&event_id) {
            return Ok(None);
        }

        let body = match content_obj.get("body") {
            None => return Ok(None),
            Some(Value::String(body)) if body.is_empty() => return Ok(None),
            Some(Value::String(body)) => body.clone(),
            Some(_) => {
                return Err(RoutingError::Malformed("body is not a string".to_owned()));
            }
        };

        // Media events persist only a validated mxc id: an invalid
        // or missing url drops the event before it can reach any
        // gate or the queue.
        let files = match media_class {
            None => Vec::new(),
            Some(class) => match media_file(content_obj, &body, class) {
                Some(file) => vec![file],
                None => return Ok(None),
            },
        };

        let thread_root: Option<String> = match relates_to
            .and_then(|relates| relates.get("rel_type"))
            .and_then(Value::as_str)
        {
            Some("m.thread") => {
                let root_raw = relates_to
                    .and_then(|relates| relates.get("event_id"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| RoutingError::InvalidId("thread root: missing".to_owned()))?;
                Some(
                    EventId::parse(root_raw)
                        .map_err(|e| RoutingError::InvalidId(format!("thread root: {e}")))?
                        .to_string(),
                )
            }
            _ => None,
        };

        let reply_anchor: Option<String> = match relates_to
            .and_then(|relates| relates.get("m.in_reply_to"))
        {
            None | Some(Value::Null) => None,
            Some(anchor) => {
                let anchor_obj = anchor.as_object().ok_or_else(|| {
                    RoutingError::Malformed("m.in_reply_to is not an object".to_owned())
                })?;
                let anchor_raw = anchor_obj
                    .get("event_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| RoutingError::InvalidId("reply anchor: missing".to_owned()))?;
                Some(
                    EventId::parse(anchor_raw)
                        .map_err(|e| RoutingError::InvalidId(format!("reply anchor: {e}")))?
                        .to_string(),
                )
            }
        };

        let room_text = room.as_str();
        let admission = classify_room(room_text, joined_member_count, &self.config);
        let is_dm = admission == RoomAdmission::Dm;
        if admission == RoomAdmission::GroupRejected {
            return Ok(None);
        }
        if !is_dm
            && !self.config.allowed_rooms.is_empty()
            && !self.config.allowed_rooms.contains(room_text)
        {
            return Ok(None);
        }

        let reply_text = if reply_anchor.is_some() {
            strip_reply_fallback(&body)
        } else {
            body
        };
        let mentioned = content_mentions_bot(&reply_text, content_value, &own, &localpart);

        if !is_dm {
            let is_free = self.routing.free_response_rooms.contains(room_text);
            let in_bot_thread = thread_root
                .as_deref()
                .is_some_and(|root| self.participates_in_thread(root));
            if self.routing.require_mention && !is_free && !in_bot_thread {
                if !mentioned && !reply_text.starts_with('/') {
                    return Ok(None);
                }
            } else if self.routing.thread_require_mention && in_bot_thread && !is_free && !mentioned
            {
                return Ok(None);
            }
        }

        let text = if mentioned {
            strip_mention(&reply_text, &own, &localpart)
        } else {
            reply_text
        };

        let thread_root = match thread_root {
            Some(root) => Some(root),
            None => {
                let synthetic = if is_dm {
                    (self.routing.dm_mention_threads && mentioned) || self.routing.dm_auto_thread
                } else {
                    self.routing.session_scope == MatrixScope::Thread
                        || (self.routing.session_scope != MatrixScope::Room
                            && self.routing.auto_thread)
                };
                synthetic.then(|| event_id.clone())
            }
        };
        let timestamp_ms = event
            .get("origin_server_ts")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let rich_event = Event {
            msg: InboundMessage {
                platform: PLATFORM_ID.to_owned(),
                chat_id: room.to_string(),
                user_id: sender.to_string(),
                text,
                message_id: Some(event_id.clone()),
                timestamp: timestamp_ms as f64 / 1000.0,
            },
            route: Route {
                chat: room.to_string(),
                kind: if is_dm { Kind::Dm } else { Kind::Group },
                thread: thread_root,
                scope: None,
            },
            event_id: event_id.clone(),
            files,
            addressed: true,
            callback: None,
            bot: is_notice,
        };

        if self.is_closed() {
            return Err(RoutingError::Closed);
        }
        let offered = {
            let sender_slot = self.rich_sender.lock().expect("rich sender lock");
            match sender_slot.as_ref() {
                Some(tx) => tx.try_send(rich_event.clone()),
                None => return Err(RoutingError::Closed),
            }
        };
        match offered {
            Ok(()) => {
                self.seen.lock().expect("dedup lock").insert(&event_id);
                if let Some(root) = &rich_event.route.thread {
                    self.mark_thread_participation(root);
                }
                Ok(Some(rich_event))
            }
            Err(TrySendError::Full(_)) => Err(RoutingError::QueueFull),
            Err(TrySendError::Closed(_)) => Err(RoutingError::Closed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::{MatrixAdapter, MatrixRouting, MatrixScope};
    use crate::client::FakeMatrixClient;
    use crate::config::MatrixConfig;
    use hermes_gateway::{Kind, PlatformAdapter};
    use serde_json::json;

    const ROOM: &str = "!room:hs.example.invalid";
    const OTHER_ROOM: &str = "!other:hs.example.invalid";
    const BOT: &str = "@hermes:hs.example.invalid";
    const ALICE: &str = "@alice:example.org";

    fn config() -> MatrixConfig {
        let mut cfg = MatrixConfig::new("https://hs.example.invalid").unwrap();
        cfg.own_user_id = Some(BOT.to_owned());
        cfg
    }

    fn group_config() -> MatrixConfig {
        let mut cfg = config();
        cfg.allow_group_rooms = true;
        cfg
    }

    fn build_adapter(cfg: MatrixConfig, routing: MatrixRouting) -> MatrixAdapter<FakeMatrixClient> {
        MatrixAdapter::new(cfg, FakeMatrixClient::new()).with_routing(routing)
    }

    fn group_adapter(routing: MatrixRouting) -> MatrixAdapter<FakeMatrixClient> {
        build_adapter(group_config(), routing)
    }

    fn msg(event_id: &str, sender: &str, body: &str) -> serde_json::Value {
        json!({
            "event_id": event_id,
            "sender": sender,
            "type": "m.room.message",
            "origin_server_ts": 1_700_000_000_000u64,
            "content": {"msgtype": "m.text", "body": body},
        })
    }

    fn reply_to(event: &mut serde_json::Value, anchor: &str) {
        event["content"]["m.relates_to"] = json!({
            "m.in_reply_to": {"event_id": anchor},
        });
    }

    #[test]
    fn reply_quote_alone_does_not_address_matrix_bot() {
        let adapter = group_adapter(MatrixRouting::default());
        let mut event = msg(
            "$m1:hs.example.invalid",
            ALICE,
            "> <@hermes:hs.example.invalid> hello bot\n\nordinary room chat",
        );
        reply_to(&mut event, "$orig:hs.example.invalid");
        let got = adapter
            .ingest_room_event(ROOM, Some(30), &event)
            .expect("ingest");
        assert_eq!(got, None);
    }

    #[test]
    fn quoted_bot_plus_new_mention_admits_with_quote_and_tag_stripped() {
        let adapter = group_adapter(MatrixRouting::default());
        let mut event = msg(
            "$m1:hs.example.invalid",
            ALICE,
            "> <@hermes:hs.example.invalid> quoted\n\n@hermes:hs.example.invalid please help",
        );
        reply_to(&mut event, "$orig:hs.example.invalid");
        let got = adapter
            .ingest_room_event(ROOM, Some(30), &event)
            .expect("ingest")
            .expect("admitted");
        assert_eq!(got.msg.text, "please help");
        assert_eq!(
            got.msg.message_id.as_deref(),
            Some("$m1:hs.example.invalid")
        );
        assert_eq!(got.event_id, "$m1:hs.example.invalid");
    }

    #[test]
    fn explicit_m_mentions_addresses_and_strips_tag() {
        let adapter = group_adapter(MatrixRouting::default());
        let mut event = msg(
            "$m1:hs.example.invalid",
            ALICE,
            "@hermes:hs.example.invalid deploy now",
        );
        event["content"]["m.mentions"] = json!({"user_ids": [BOT]});
        let got = adapter
            .ingest_room_event(ROOM, Some(30), &event)
            .expect("ingest")
            .expect("admitted");
        assert_eq!(got.msg.text, "deploy now");
    }

    #[test]
    fn matrix_to_link_addresses_group_message() {
        let adapter = group_adapter(MatrixRouting::default());
        let mut event = msg("$m1:hs.example.invalid", ALICE, "deploy now");
        event["content"]["formatted_body"] = json!(
            "<a href=\"https://matrix.to/#/@hermes:hs.example.invalid\">hermes</a> deploy now"
        );
        let got = adapter
            .ingest_room_event(ROOM, Some(30), &event)
            .expect("ingest")
            .expect("admitted");
        assert_eq!(got.msg.text, "deploy now");
    }

    #[test]
    fn localpart_word_addresses_without_stripping_bare_word() {
        let adapter = group_adapter(MatrixRouting::default());
        let event = msg("$m1:hs.example.invalid", ALICE, "hermes, deploy now");
        let got = adapter
            .ingest_room_event(ROOM, Some(30), &event)
            .expect("ingest")
            .expect("admitted");
        assert_eq!(got.msg.text, "hermes, deploy now");

        let event = msg("$m2:hs.example.invalid", ALICE, "shermes deploy now");
        assert_eq!(
            adapter
                .ingest_room_event(ROOM, Some(30), &event)
                .expect("ingest"),
            None
        );
    }

    #[test]
    fn free_room_and_slash_bypass_mention_gate() {
        let mut routing = MatrixRouting::default();
        routing.free_response_rooms.insert(ROOM.to_owned());
        let adapter = group_adapter(routing);
        let event = msg("$m1:hs.example.invalid", ALICE, "room chat");
        assert!(
            adapter
                .ingest_room_event(ROOM, Some(30), &event)
                .expect("ingest")
                .is_some()
        );

        let adapter = group_adapter(MatrixRouting::default());
        let event = msg("$m2:hs.example.invalid", ALICE, "/help");
        let got = adapter
            .ingest_room_event(ROOM, Some(30), &event)
            .expect("ingest")
            .expect("admitted");
        assert_eq!(got.msg.text, "/help");
    }

    #[test]
    fn dm_bypasses_mention_and_keeps_dm_kind() {
        let adapter = build_adapter(config(), MatrixRouting::default());
        let event = msg("$m1:hs.example.invalid", ALICE, "hi there");
        let got = adapter
            .ingest_room_event(ROOM, Some(2), &event)
            .expect("ingest")
            .expect("admitted");
        assert_eq!(got.route.kind, Kind::Dm);
        assert_eq!(got.route.thread, None);
        assert!(got.addressed);
        assert!(!got.bot);
        assert!((got.msg.timestamp - 1_700_000_000.0).abs() < 1e-9);
    }

    #[test]
    fn unknown_count_never_confers_dm() {
        let adapter = build_adapter(config(), MatrixRouting::default());
        let event = msg(
            "$m1:hs.example.invalid",
            ALICE,
            "@hermes:hs.example.invalid hi",
        );
        assert_eq!(
            adapter
                .ingest_room_event(ROOM, None, &event)
                .expect("ingest"),
            None
        );
        assert_eq!(
            adapter
                .ingest_room_event(ROOM, Some(3), &event)
                .expect("ingest"),
            None
        );
    }

    #[test]
    fn nonempty_allowed_rooms_restricts_groups_despite_allow_group() {
        let mut cfg = group_config();
        cfg.allowed_rooms.insert(OTHER_ROOM.to_owned());
        let adapter = build_adapter(cfg, MatrixRouting::default());
        let event = msg(
            "$m1:hs.example.invalid",
            ALICE,
            "@hermes:hs.example.invalid hi",
        );
        assert_eq!(
            adapter
                .ingest_room_event(ROOM, Some(30), &event)
                .expect("ingest"),
            None
        );
        let got = adapter
            .ingest_room_event(OTHER_ROOM, Some(30), &event)
            .expect("ingest")
            .expect("listed room admitted");
        assert_eq!(got.route.kind, Kind::Group);
    }

    #[test]
    fn malformed_ids_are_refused() {
        let adapter = group_adapter(MatrixRouting::default());
        let good = msg(
            "$m1:hs.example.invalid",
            ALICE,
            "@hermes:hs.example.invalid hi",
        );
        assert!(matches!(
            adapter.ingest_room_event("not-a-room", Some(30), &good),
            Err(RoutingError::InvalidId(_))
        ));
        let bad_sender = msg("$m1:hs.example.invalid", "alice", "hi");
        assert!(matches!(
            adapter.ingest_room_event(ROOM, Some(2), &bad_sender),
            Err(RoutingError::InvalidId(_))
        ));
        let bad_event = msg("nope", ALICE, "hi");
        assert!(matches!(
            adapter.ingest_room_event(ROOM, Some(2), &bad_event),
            Err(RoutingError::InvalidId(_))
        ));
        let mut missing_event = msg("$m1:hs.example.invalid", ALICE, "hi");
        missing_event
            .as_object_mut()
            .expect("object")
            .remove("event_id");
        assert!(matches!(
            adapter.ingest_room_event(ROOM, Some(2), &missing_event),
            Err(RoutingError::InvalidId(_))
        ));
        let mut bad_root = msg("$m1:hs.example.invalid", ALICE, "hi");
        bad_root["content"]["m.relates_to"] = json!({
            "rel_type": "m.thread", "event_id": "bad-root",
        });
        assert!(matches!(
            adapter.ingest_room_event(ROOM, Some(2), &bad_root),
            Err(RoutingError::InvalidId(_))
        ));
        let mut bad_anchor = msg("$m1:hs.example.invalid", ALICE, "hi");
        reply_to(&mut bad_anchor, "bad-anchor");
        assert!(matches!(
            adapter.ingest_room_event(ROOM, Some(2), &bad_anchor),
            Err(RoutingError::InvalidId(_))
        ));
    }

    #[test]
    fn self_sender_is_dropped_case_folded() {
        let adapter = build_adapter(config(), MatrixRouting::default());
        let event = msg(
            "$m1:hs.example.invalid",
            "@HERMES:hs.example.invalid",
            "echo",
        );
        assert_eq!(
            adapter
                .ingest_room_event(ROOM, Some(2), &event)
                .expect("ingest"),
            None
        );
    }

    #[test]
    fn missing_own_id_is_configuration_error() {
        let mut cfg = config();
        cfg.own_user_id = None;
        let adapter = build_adapter(cfg, MatrixRouting::default());
        let event = msg("$m1:hs.example.invalid", ALICE, "hi");
        assert!(matches!(
            adapter.ingest_room_event(ROOM, Some(2), &event),
            Err(RoutingError::MissingOwnId)
        ));
    }

    #[test]
    fn notice_gated_and_tagged_bot() {
        let mut event = msg("$m1:hs.example.invalid", ALICE, "notice text");
        event["content"]["msgtype"] = json!("m.notice");
        let adapter = build_adapter(config(), MatrixRouting::default());
        assert_eq!(
            adapter
                .ingest_room_event(ROOM, Some(2), &event)
                .expect("ingest"),
            None
        );
        let mut cfg = config();
        cfg.process_notices = true;
        let adapter = build_adapter(cfg, MatrixRouting::default());
        let got = adapter
            .ingest_room_event(ROOM, Some(2), &event)
            .expect("ingest")
            .expect("admitted");
        assert!(got.bot);
    }

    #[test]
    fn reply_edit_and_encrypted_events_are_skipped() {
        let adapter = build_adapter(config(), MatrixRouting::default());
        let mut edit = msg("$m1:hs.example.invalid", ALICE, "edited");
        edit["content"]["m.relates_to"] = json!({
            "rel_type": "m.replace", "event_id": "$m1:hs.example.invalid",
        });
        assert_eq!(
            adapter
                .ingest_room_event(ROOM, Some(2), &edit)
                .expect("ingest"),
            None
        );
        let encrypted = json!({
            "event_id": "$e1:hs.example.invalid",
            "sender": ALICE,
            "type": "m.room.encrypted",
            "origin_server_ts": 1_700_000_000_000u64,
            "content": {"msgtype": "m.room.encrypted", "ciphertext": "x"},
        });
        assert_eq!(
            adapter
                .ingest_room_event(ROOM, Some(2), &encrypted)
                .expect("ingest"),
            None
        );
    }

    #[test]
    fn existing_thread_root_wins_and_stays_distinct_from_message() {
        let routing = MatrixRouting {
            require_mention: false,
            session_scope: MatrixScope::Room,
            ..MatrixRouting::default()
        };
        let adapter = group_adapter(routing);
        let mut event = msg("$m:hs.example.invalid", ALICE, "follow up");
        event["content"]["m.relates_to"] = json!({
            "rel_type": "m.thread",
            "event_id": "$r:hs.example.invalid",
            "is_falling_back": true,
            "m.in_reply_to": {"event_id": "$r:hs.example.invalid"},
        });
        let got = adapter
            .ingest_room_event(ROOM, Some(30), &event)
            .expect("ingest")
            .expect("admitted");
        assert_eq!(got.route.thread.as_deref(), Some("$r:hs.example.invalid"));
        assert_eq!(got.msg.message_id.as_deref(), Some("$m:hs.example.invalid"));
        assert_eq!(got.event_id, "$m:hs.example.invalid");
        assert_eq!(got.route.kind, Kind::Group);
        assert_eq!(got.msg.chat_id, ROOM);
        assert_eq!(got.route.chat, ROOM);
    }

    #[test]
    fn synthetic_thread_follows_session_scope() {
        let group = |routing: MatrixRouting, id: &str| {
            let adapter = group_adapter(routing);
            let event = msg(id, ALICE, "hello room");
            adapter
                .ingest_room_event(ROOM, Some(30), &event)
                .expect("ingest")
                .expect("admitted")
        };
        let routing = MatrixRouting {
            require_mention: false,
            session_scope: MatrixScope::Room,
            auto_thread: true,
            ..MatrixRouting::default()
        };
        assert_eq!(group(routing, "$a:hs.example.invalid").route.thread, None);

        let routing = MatrixRouting {
            require_mention: false,
            session_scope: MatrixScope::Thread,
            auto_thread: false,
            ..MatrixRouting::default()
        };
        assert_eq!(
            group(routing, "$b:hs.example.invalid")
                .route
                .thread
                .as_deref(),
            Some("$b:hs.example.invalid")
        );

        let routing = MatrixRouting {
            require_mention: false,
            session_scope: MatrixScope::Auto,
            auto_thread: false,
            ..MatrixRouting::default()
        };
        assert_eq!(group(routing, "$c:hs.example.invalid").route.thread, None);

        let routing = MatrixRouting {
            dm_auto_thread: true,
            ..MatrixRouting::default()
        };
        let adapter = build_adapter(config(), routing);
        let event = msg("$d:hs.example.invalid", ALICE, "hi");
        let got = adapter
            .ingest_room_event(ROOM, Some(2), &event)
            .expect("ingest")
            .expect("admitted");
        assert_eq!(got.route.thread.as_deref(), Some("$d:hs.example.invalid"));

        let routing = MatrixRouting {
            dm_mention_threads: true,
            ..MatrixRouting::default()
        };
        let adapter = build_adapter(config(), routing);
        let event = msg(
            "$e:hs.example.invalid",
            ALICE,
            "@hermes:hs.example.invalid hi",
        );
        let got = adapter
            .ingest_room_event(ROOM, Some(2), &event)
            .expect("ingest")
            .expect("admitted");
        assert_eq!(got.route.thread.as_deref(), Some("$e:hs.example.invalid"));
        assert_eq!(got.msg.text, "hi");
    }

    #[test]
    fn participating_thread_followup_and_thread_require_mention() {
        let first = msg(
            "$a:hs.example.invalid",
            ALICE,
            "@hermes:hs.example.invalid first",
        );
        let follow_up = |id: &str, body: &str| {
            let mut event = msg(id, ALICE, body);
            event["content"]["m.relates_to"] = json!({
                "rel_type": "m.thread",
                "event_id": "$a:hs.example.invalid",
                "is_falling_back": true,
                "m.in_reply_to": {"event_id": "$a:hs.example.invalid"},
            });
            event
        };

        let adapter = group_adapter(MatrixRouting::default());
        let got = adapter
            .ingest_room_event(ROOM, Some(30), &first)
            .expect("ingest")
            .expect("admitted");
        assert_eq!(got.route.thread.as_deref(), Some("$a:hs.example.invalid"));
        let got = adapter
            .ingest_room_event(
                ROOM,
                Some(30),
                &follow_up("$b:hs.example.invalid", "follow up"),
            )
            .expect("ingest")
            .expect("participating thread admits follow-up");
        assert_eq!(got.route.thread.as_deref(), Some("$a:hs.example.invalid"));

        let routing = MatrixRouting {
            thread_require_mention: true,
            ..MatrixRouting::default()
        };
        let adapter = group_adapter(routing);
        assert!(
            adapter
                .ingest_room_event(ROOM, Some(30), &first)
                .expect("ingest")
                .is_some()
        );
        assert_eq!(
            adapter
                .ingest_room_event(
                    ROOM,
                    Some(30),
                    &follow_up("$b:hs.example.invalid", "follow up"),
                )
                .expect("ingest"),
            None
        );
        assert!(
            adapter
                .ingest_room_event(
                    ROOM,
                    Some(30),
                    &follow_up("$c:hs.example.invalid", "@hermes:hs.example.invalid again",),
                )
                .expect("ingest")
                .is_some()
        );
    }

    #[test]
    fn mention_strip_preserves_other_mentions() {
        let adapter = build_adapter(config(), MatrixRouting::default());
        let event = msg(
            "$m1:hs.example.invalid",
            ALICE,
            "@hermes:hs.example.invalid ask @bob:example.org please",
        );
        let got = adapter
            .ingest_room_event(ROOM, Some(2), &event)
            .expect("ingest")
            .expect("admitted");
        assert_eq!(got.msg.text, "ask @bob:example.org please");
    }

    #[test]
    fn rich_duplicate_event_is_dropped() {
        let adapter = build_adapter(config(), MatrixRouting::default());
        let event = msg("$dup:hs.example.invalid", ALICE, "hi");
        assert!(
            adapter
                .ingest_room_event(ROOM, Some(2), &event)
                .expect("ingest")
                .is_some()
        );
        assert_eq!(
            adapter
                .ingest_room_event(ROOM, Some(2), &event)
                .expect("ingest"),
            None
        );
    }

    #[tokio::test]
    async fn rich_queue_roundtrip_through_next_event() {
        let adapter = build_adapter(config(), MatrixRouting::default());
        let event = msg("$m1:hs.example.invalid", ALICE, "hi there");
        let admitted = adapter
            .ingest_room_event(ROOM, Some(2), &event)
            .expect("ingest")
            .expect("admitted");
        let got = adapter.next_event().await.expect("rich event");
        assert_eq!(got, admitted);
    }

    #[tokio::test]
    async fn rich_queue_full_errors_without_deduping() {
        let adapter = build_adapter(config(), MatrixRouting::default());
        for i in 0..256 {
            let event = msg(&format!("$q{i}:hs.example.invalid"), ALICE, "hi");
            assert!(
                adapter
                    .ingest_room_event(ROOM, Some(2), &event)
                    .expect("ingest")
                    .is_some()
            );
        }
        let overflow = msg("$q256:hs.example.invalid", ALICE, "hi");
        assert!(matches!(
            adapter.ingest_room_event(ROOM, Some(2), &overflow),
            Err(RoutingError::QueueFull)
        ));
        let first = adapter.next_event().await.expect("first queued");
        assert_eq!(first.event_id, "$q0:hs.example.invalid");
        assert!(
            adapter
                .ingest_room_event(ROOM, Some(2), &overflow)
                .expect("retry after drain")
                .is_some()
        );
    }

    #[test]
    fn mention_stripped_even_when_require_mention_false() {
        let routing = MatrixRouting {
            require_mention: false,
            ..MatrixRouting::default()
        };
        let adapter = group_adapter(routing);
        let event = msg(
            "$mstrip:hs.example.invalid",
            ALICE,
            "@hermes:hs.example.invalid hi there",
        );
        let got = adapter
            .ingest_room_event(ROOM, Some(30), &event)
            .expect("ingest")
            .expect("admitted");
        assert_eq!(got.msg.text, "hi there");
    }

    #[tokio::test]
    async fn queue_full_does_not_mark_thread_participation() {
        let adapter = group_adapter(MatrixRouting::default());
        for i in 0..256 {
            let event = msg(
                &format!("$f{i}:hs.example.invalid"),
                ALICE,
                "@hermes:hs.example.invalid hi",
            );
            assert!(
                adapter
                    .ingest_room_event(ROOM, Some(30), &event)
                    .expect("ingest")
                    .is_some()
            );
        }
        let threaded = |id: &str, body: &str| {
            let mut event = msg(id, ALICE, body);
            event["content"]["m.relates_to"] = json!({
                "rel_type": "m.thread",
                "event_id": "$root:hs.example.invalid",
                "is_falling_back": true,
                "m.in_reply_to": {"event_id": "$root:hs.example.invalid"},
            });
            event
        };
        let admitted = threaded("$t1:hs.example.invalid", "@hermes:hs.example.invalid start");
        assert!(matches!(
            adapter.ingest_room_event(ROOM, Some(30), &admitted),
            Err(RoutingError::QueueFull)
        ));
        let _ = adapter.next_event().await.expect("drain one slot");
        let follow_up = threaded("$t2:hs.example.invalid", "follow up");
        assert_eq!(
            adapter
                .ingest_room_event(ROOM, Some(30), &follow_up)
                .expect("ingest follow-up"),
            None,
            "dropped event must not mark thread participation"
        );
    }

    fn media_event(
        event_id: &str,
        msgtype: &str,
        body: &str,
        url: Option<&str>,
        file: Option<serde_json::Value>,
        extra: Option<(&str, serde_json::Value)>,
    ) -> serde_json::Value {
        let mut event = msg(event_id, ALICE, body);
        event["content"]["msgtype"] = json!(msgtype);
        if let Some(url) = url {
            event["content"]["url"] = json!(url);
        }
        if let Some(file) = file {
            event["content"]["file"] = file;
        }
        if let Some((key, value)) = extra {
            event["content"][key] = value;
        }
        event
    }

    #[test]
    fn encrypted_matrix_attachment_never_enters_queue() {
        let adapter = build_adapter(config(), MatrixRouting::default());
        // Canonical encrypted-file shape: msgtype stays m.file, the
        // plaintext url is absent and content.file carries the
        // encrypted-attachment metadata (key/iv/hashes/url).
        let encrypted = media_event(
            "$enc:hs.example.invalid",
            "m.file",
            "secret.bin",
            None,
            Some(json!({
                "key": {"k": "x", "kty": "oct"},
                "iv": "AAAAAAAAAAAAAAAAAAAAAA",
                "hashes": {"sha256": "abc"},
                "url": "mxc://hs.example.invalid/encmedia",
                "v": "v2",
            })),
            None,
        );
        assert_eq!(
            adapter
                .ingest_room_event(ROOM, Some(2), &encrypted)
                .expect("ingest"),
            None
        );
        // An encrypted image (msgtype preserved, no plaintext url)
        // is dropped the same way.
        let encrypted_image = media_event(
            "$encimg:hs.example.invalid",
            "m.image",
            "secret.png",
            None,
            Some(json!({"url": "mxc://hs.example.invalid/encmedia", "v": "v2"})),
            None,
        );
        assert_eq!(
            adapter
                .ingest_room_event(ROOM, Some(2), &encrypted_image)
                .expect("ingest"),
            None
        );
    }

    #[test]
    fn inbound_image_maps_to_file_with_validated_mxc() {
        let adapter = build_adapter(config(), MatrixRouting::default());
        let mut event = media_event(
            "$img:hs.example.invalid",
            "m.image",
            "photo.png",
            Some("mxc://cdn.example.invalid/abc123XYZ-_"),
            None,
            None,
        );
        event["content"]["info"] = json!({"mimetype": "image/png", "size": 1234});
        let got = adapter
            .ingest_room_event(ROOM, Some(2), &event)
            .expect("ingest")
            .expect("image admitted");
        assert_eq!(got.files.len(), 1);
        assert_eq!(got.files[0].id, "mxc://cdn.example.invalid/abc123XYZ-_");
        assert_eq!(got.files[0].kind, hermes_gateway::FileKind::Image);
        assert_eq!(got.files[0].name.as_deref(), Some("photo.png"));
        assert_eq!(got.files[0].mime.as_deref(), Some("image/png"));
        assert_eq!(got.files[0].size, Some(1234));
    }

    #[test]
    fn inbound_voice_marker_maps_audio_to_voice() {
        let adapter = build_adapter(config(), MatrixRouting::default());
        let voice = media_event(
            "$v:hs.example.invalid",
            "m.audio",
            "voice.ogg",
            Some("mxc://hs.example.invalid/voice1"),
            None,
            Some(("org.matrix.msc3245.voice", json!({}))),
        );
        let got = adapter
            .ingest_room_event(ROOM, Some(2), &voice)
            .expect("ingest")
            .expect("voice admitted");
        assert_eq!(got.files.len(), 1);
        assert_eq!(got.files[0].kind, hermes_gateway::FileKind::Voice);

        let plain = media_event(
            "$a:hs.example.invalid",
            "m.audio",
            "song.ogg",
            Some("mxc://hs.example.invalid/audio1"),
            None,
            None,
        );
        let got = adapter
            .ingest_room_event(ROOM, Some(2), &plain)
            .expect("ingest")
            .expect("audio admitted");
        assert_eq!(got.files[0].kind, hermes_gateway::FileKind::Audio);
    }

    #[test]
    fn inbound_media_with_bad_mxc_is_dropped() {
        let adapter = build_adapter(config(), MatrixRouting::default());
        for bad in [
            "https://cdn.example.invalid/abc",
            "mxc://",
            "mxc:///media",
            "mxc://hs.example.invalid/",
            "mxc://hs.example.invalid/a/b",
            "mxc://hs.example.invalid/has space",
            "mxc://hs.example.invalid/media?query=1",
            "mxc://hs.example.invalid/media#frag",
            "mxc://bad host!/media",
        ] {
            let event = media_event(
                "$bad:hs.example.invalid",
                "m.video",
                "clip.mp4",
                Some(bad),
                None,
                None,
            );
            assert_eq!(
                adapter
                    .ingest_room_event(ROOM, Some(2), &event)
                    .expect("ingest"),
                None,
                "bad mxc {bad:?} must not enter the queue"
            );
        }
        // Missing url entirely is dropped as well.
        let event = media_event(
            "$nou:hs.example.invalid",
            "m.video",
            "clip.mp4",
            None,
            None,
            None,
        );
        assert_eq!(
            adapter
                .ingest_room_event(ROOM, Some(2), &event)
                .expect("ingest"),
            None
        );
    }
}
