//! Bot API envelope and update parsing.
//!
//! Every function here is total: malformed provider payloads yield
//! [`AdapterError::Malformed`], never a panic.

use hermes_gateway::{AdapterError, Event, FileKind, InboundMessage, Kind, RemoteFile, Route};
use serde_json::{Map, Value};

use crate::config::PLATFORM;

pub(crate) fn malformed(detail: impl Into<String>) -> AdapterError {
    AdapterError::Malformed {
        platform: PLATFORM.to_owned(),
        detail: detail.into(),
    }
}

fn platform_error(message: impl Into<String>) -> AdapterError {
    AdapterError::Platform {
        platform: PLATFORM.to_owned(),
        message: message.into(),
    }
}

/// One decoded Bot API response envelope.
#[derive(Debug, Clone, PartialEq)]
pub struct Envelope {
    /// `result` payload when `ok` is true.
    pub result: Option<Value>,
    /// Telegram `error_code` when `ok` is false.
    pub error_code: Option<i64>,
    /// Telegram `description` when `ok` is false.
    pub description: Option<String>,
    /// `parameters.retry_after` in seconds, when present (HTTP 429).
    pub retry_after: Option<u64>,
}

/// Decode a Bot API response body into an [`Envelope`].
///
/// # Errors
/// [`AdapterError::Malformed`] when the body is not a JSON object with a
/// boolean `ok` field — the provider contract violation case.
pub fn parse_envelope(body: &str) -> Result<Envelope, AdapterError> {
    let value: Value = serde_json::from_str(body)
        .map_err(|e| malformed(format!("response is not valid JSON: {e}")))?;
    parse_envelope_value(&value)
}

/// Decode an already-parsed Bot API envelope value.
pub fn parse_envelope_value(value: &Value) -> Result<Envelope, AdapterError> {
    let obj = value
        .as_object()
        .ok_or_else(|| malformed("response envelope is not a JSON object"))?;
    let ok = obj
        .get("ok")
        .and_then(Value::as_bool)
        .ok_or_else(|| malformed("response envelope lacks boolean `ok`"))?;
    if ok {
        let result = obj.get("result").cloned();
        if result.is_none() {
            return Err(malformed("successful response lacks `result`"));
        }
        Ok(Envelope {
            result,
            error_code: None,
            description: None,
            retry_after: None,
        })
    } else {
        let retry_after = obj
            .get("parameters")
            .and_then(|p| p.get("retry_after"))
            .and_then(Value::as_u64);
        Ok(Envelope {
            result: None,
            error_code: obj.get("error_code").and_then(Value::as_i64),
            description: obj
                .get("description")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            retry_after,
        })
    }
}

/// Extract the provider `message_id` from a `sendMessage` result.
///
/// # Errors
/// [`AdapterError::Malformed`] when the result has no integer
/// `message_id`.
pub fn receipt_from_send_result(result: &Value) -> Result<String, AdapterError> {
    // Telegram message ids are integers; accept a numeric string too so
    // a stub/proxy that stringifies them does not break delivery.
    if let Some(id) = result.get("message_id") {
        if let Some(n) = id.as_i64() {
            return Ok(n.to_string());
        }
        if let Some(s) = id.as_str()
            && !s.is_empty()
        {
            return Ok(s.to_owned());
        }
    }
    Err(malformed("sendMessage result lacks integer `message_id`"))
}

/// Best-effort human-readable provider error for a failed envelope.
pub fn envelope_error(env: &Envelope) -> AdapterError {
    match (env.error_code, &env.description) {
        (Some(code), Some(desc)) => platform_error(format!("HTTP {code}: {desc}")),
        (Some(code), None) => platform_error(format!("HTTP {code}")),
        (None, Some(desc)) => platform_error(desc.clone()),
        (None, None) => platform_error("unknown provider error"),
    }
}

fn id_to_string(value: Option<&Value>) -> Option<String> {
    match value {
        Some(Value::Number(n)) => Some(n.to_string()),
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        _ => None,
    }
}

/// Normalise one Bot API `Message` object into an [`InboundMessage`].
///
/// `text` falls back to `caption` for media messages. The sender id
/// falls back to `sender_chat.id`, then to the chat id (channel posts
/// have no `from.user`).
///
/// # Errors
/// [`AdapterError::Malformed`] when `chat.id` or `message_id` is missing
/// or of an unexpected type.
pub fn message_to_inbound(message: &Value) -> Result<InboundMessage, AdapterError> {
    let obj = message
        .as_object()
        .ok_or_else(|| malformed("message is not a JSON object"))?;

    let chat = obj
        .get("chat")
        .ok_or_else(|| malformed("message lacks `chat`"))?;
    let chat_id =
        id_to_string(chat.get("id")).ok_or_else(|| malformed("message chat lacks numeric `id`"))?;

    let user_id = id_to_string(obj.get("from").and_then(|f| f.get("id")))
        .or_else(|| id_to_string(obj.get("sender_chat").and_then(|c| c.get("id"))))
        .unwrap_or_else(|| chat_id.clone());

    let text = obj
        .get("text")
        .and_then(Value::as_str)
        .or_else(|| obj.get("caption").and_then(Value::as_str))
        .unwrap_or("")
        .to_owned();

    let message_id = id_to_string(obj.get("message_id"));

    let timestamp = obj.get("date").and_then(Value::as_f64).unwrap_or(0.0);

    Ok(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id,
        user_id,
        text,
        message_id,
        timestamp,
    })
}

/// Normalise one full Bot API `Update` object.
///
/// Only `message` and `channel_post` updates produce an inbound message;
/// every other update kind (`edited_message`, `callback_query`, ...)
/// returns `Ok(None)` — they are outside this adapter's subset.
///
/// # Errors
/// [`AdapterError::Malformed`] when the update is not an object, lacks
/// an integer `update_id`, or carries a malformed message object.
pub fn update_to_inbound(update: &Value) -> Result<Option<InboundMessage>, AdapterError> {
    let obj = update
        .as_object()
        .ok_or_else(|| malformed("update is not a JSON object"))?;
    if obj.get("update_id").and_then(Value::as_i64).is_none() {
        return Err(malformed("update lacks integer `update_id`"));
    }
    for key in ["message", "channel_post"] {
        if let Some(msg) = obj.get(key) {
            return message_to_inbound(msg).map(Some);
        }
    }
    Ok(None)
}

/// Extract `update_id` from an update object, for offset advancement.
pub fn update_id(update: &Value) -> Option<i64> {
    update.get("update_id").and_then(Value::as_i64)
}

fn present<'a>(obj: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    obj.get(key).filter(|v| !v.is_null())
}

fn object_value<'a>(value: &'a Value, desc: &str) -> Result<&'a Map<String, Value>, AdapterError> {
    value
        .as_object()
        .ok_or_else(|| malformed(format!("{desc} is not a JSON object")))
}

fn required_object<'a>(
    obj: &'a Map<String, Value>,
    key: &str,
    desc: &str,
) -> Result<&'a Map<String, Value>, AdapterError> {
    let value = present(obj, key).ok_or_else(|| malformed(format!("{desc} lacks `{key}`")))?;
    object_value(value, &format!("{desc} `{key}`"))
}

fn required_integer(obj: &Map<String, Value>, key: &str, desc: &str) -> Result<i64, AdapterError> {
    present(obj, key)
        .and_then(Value::as_i64)
        .ok_or_else(|| malformed(format!("{desc} lacks integer `{key}`")))
}

fn positive_integer(obj: &Map<String, Value>, key: &str, desc: &str) -> Result<i64, AdapterError> {
    let n = required_integer(obj, key, desc)?;
    if n <= 0 {
        return Err(malformed(format!("{desc} `{key}` must be positive")));
    }
    Ok(n)
}

fn nonzero_integer(obj: &Map<String, Value>, key: &str, desc: &str) -> Result<i64, AdapterError> {
    let n = required_integer(obj, key, desc)?;
    if n == 0 {
        return Err(malformed(format!("{desc} `{key}` must be nonzero")));
    }
    Ok(n)
}

fn bool_field(obj: &Map<String, Value>, key: &str, desc: &str) -> Result<bool, AdapterError> {
    match present(obj, key) {
        None => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(malformed(format!("{desc} `{key}` is not a boolean"))),
    }
}

fn optional_string_field(
    obj: &Map<String, Value>,
    key: &str,
    desc: &str,
) -> Result<Option<String>, AdapterError> {
    match present(obj, key) {
        None => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(malformed(format!("{desc} `{key}` is not a string"))),
    }
}

fn entities_slice<'a>(
    obj: &'a Map<String, Value>,
    key: &str,
    desc: &str,
) -> Result<&'a [Value], AdapterError> {
    match present(obj, key) {
        None => Ok(&[]),
        Some(Value::Array(items)) => Ok(items),
        Some(_) => Err(malformed(format!("{desc} `{key}` is not an array"))),
    }
}

fn message_timestamp(obj: &Map<String, Value>) -> Result<f64, AdapterError> {
    match present(obj, "date") {
        None => Ok(0.0),
        Some(Value::Number(n)) => n
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| malformed("message `date` is not finite")),
        Some(_) => Err(malformed("message `date` is not a number")),
    }
}

/// Actor identity extracted from an owner object's `from` user.
struct Actor {
    user_id: String,
    bot: bool,
}

fn user_actor(obj: &Map<String, Value>, desc: &str) -> Result<Option<Actor>, AdapterError> {
    let Some(from) = present(obj, "from") else {
        return Ok(None);
    };
    let from_obj = object_value(from, &format!("{desc} sender `from`"))?;
    let id = positive_integer(from_obj, "id", &format!("{desc} sender"))?;
    let bot = bool_field(from_obj, "is_bot", &format!("{desc} sender"))?;
    Ok(Some(Actor {
        user_id: id.to_string(),
        bot,
    }))
}

fn actor_from_message(message: &Map<String, Value>) -> Result<Option<Actor>, AdapterError> {
    if let Some(actor) = user_actor(message, "message")? {
        return Ok(Some(actor));
    }
    if let Some(sender_chat) = present(message, "sender_chat") {
        let obj = object_value(sender_chat, "message `sender_chat`")?;
        let id = nonzero_integer(obj, "id", "message sender chat")?;
        let bot = bool_field(obj, "is_bot", "message sender chat")?;
        return Ok(Some(Actor {
            user_id: id.to_string(),
            bot,
        }));
    }
    Ok(None)
}

/// Chat identity and forum flag of one message.
struct ChatParts {
    chat_id: String,
    kind: Kind,
    is_forum: bool,
}

fn chat_parts(message: &Map<String, Value>) -> Result<ChatParts, AdapterError> {
    let chat = required_object(message, "chat", "message")?;
    let id = nonzero_integer(chat, "id", "message chat")?;
    let chat_type = present(chat, "type")
        .and_then(Value::as_str)
        .ok_or_else(|| malformed("message chat lacks string `type`"))?;
    let kind = match chat_type {
        "private" => Kind::Dm,
        "group" | "supergroup" => Kind::Group,
        "channel" => Kind::Channel,
        _ => return Err(malformed("message chat has an unknown `type`")),
    };
    let is_forum = bool_field(chat, "is_forum", "message chat")?;
    Ok(ChatParts {
        chat_id: id.to_string(),
        kind,
        is_forum,
    })
}

fn message_thread(
    message: &Map<String, Value>,
    chat: &ChatParts,
) -> Result<Option<String>, AdapterError> {
    match present(message, "message_thread_id") {
        Some(value) => {
            let n = value
                .as_i64()
                .ok_or_else(|| malformed("message `message_thread_id` is not an integer"))?;
            if n <= 0 {
                return Err(malformed("message `message_thread_id` must be positive"));
            }
            Ok(Some(n.to_string()))
        }
        None if chat.is_forum => Ok(Some("1".to_owned())),
        None => Ok(None),
    }
}

fn metadata_string(obj: &Map<String, Value>, key: &str) -> Option<String> {
    obj.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn metadata_size(obj: &Map<String, Value>) -> Option<u64> {
    let value = obj.get("file_size")?;
    if let Some(u) = value.as_u64() {
        return Some(u);
    }
    value.as_i64().and_then(|n| u64::try_from(n).ok())
}

fn remote_file(obj: &Map<String, Value>, kind: FileKind) -> Option<RemoteFile> {
    let id = obj
        .get("file_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())?;
    Some(RemoteFile {
        id: id.to_owned(),
        kind,
        name: metadata_string(obj, "file_name"),
        mime: metadata_string(obj, "mime_type"),
        size: metadata_size(obj),
    })
}

fn dimension(obj: &Map<String, Value>, key: &str) -> u128 {
    obj.get(key)
        .and_then(Value::as_i64)
        .and_then(|n| u128::try_from(n).ok())
        .unwrap_or(0)
}

/// The single usable attachment of a message, if any: the photo with
/// the largest pixel area, else one voice, audio, video or document
/// in that order. Metadata is copied as untrusted provider data;
/// nothing is fetched here.
fn select_files(message: &Map<String, Value>) -> Result<Vec<RemoteFile>, AdapterError> {
    if let Some(photo) = present(message, "photo") {
        let sizes = photo
            .as_array()
            .ok_or_else(|| malformed("message `photo` is not an array"))?;
        let mut best: Option<(u128, RemoteFile)> = None;
        for entry in sizes {
            let Some(obj) = entry.as_object() else {
                continue;
            };
            let Some(file) = remote_file(obj, FileKind::Image) else {
                continue;
            };
            let area = dimension(obj, "width") * dimension(obj, "height");
            if best
                .as_ref()
                .is_none_or(|(area_best, _)| area >= *area_best)
            {
                best = Some((area, file));
            }
        }
        match best {
            Some((_, file)) => return Ok(vec![file]),
            None if !sizes.is_empty() => {
                return Err(malformed("message `photo` lacks a usable `file_id`"));
            }
            None => {}
        }
    }
    for (key, kind) in [
        ("voice", FileKind::Voice),
        ("audio", FileKind::Audio),
        ("video", FileKind::Video),
        ("document", FileKind::Document),
    ] {
        if let Some(value) = present(message, key) {
            let obj = object_value(value, &format!("message `{key}`"))?;
            let file = remote_file(obj, kind)
                .ok_or_else(|| malformed(format!("message `{key}` lacks a usable `file_id`")))?;
            return Ok(vec![file]);
        }
    }
    Ok(Vec::new())
}

/// Validated parts of one Bot API `Message` object, before actor and
/// addressing rules are applied.
struct MessageParts {
    chat_id: String,
    kind: Kind,
    thread: Option<String>,
    message_id: String,
    timestamp: f64,
    text: Option<String>,
    caption: Option<String>,
    raw_text: String,
    files: Vec<RemoteFile>,
}

fn message_parts(message: &Map<String, Value>) -> Result<MessageParts, AdapterError> {
    let chat = chat_parts(message)?;
    let message_id = positive_integer(message, "message_id", "message")?;
    let timestamp = message_timestamp(message)?;
    let text = optional_string_field(message, "text", "message")?;
    let caption = optional_string_field(message, "caption", "message")?;
    let raw_text = match (&text, &caption) {
        (Some(t), _) if !t.is_empty() => t.clone(),
        (_, Some(c)) => c.clone(),
        (Some(t), None) => t.clone(),
        (None, None) => String::new(),
    };
    let thread = message_thread(message, &chat)?;
    let files = select_files(message)?;
    Ok(MessageParts {
        chat_id: chat.chat_id,
        kind: chat.kind,
        thread,
        message_id: message_id.to_string(),
        timestamp,
        text,
        caption,
        raw_text,
        files,
    })
}

fn is_reply_to_bot(message: &Map<String, Value>, bot_id: &str, thread: &Option<String>) -> bool {
    let bot_id = bot_id.trim();
    if bot_id.is_empty() {
        return false;
    }
    let Some(replied) = present(message, "reply_to_message").and_then(Value::as_object) else {
        return false;
    };
    // A forum topic creation anchor is not a reply to the bot.
    if present(replied, "forum_topic_created").is_some()
        && let (Some(replied_id), Some(thread_id)) = (
            present(replied, "message_id").and_then(Value::as_i64),
            thread.as_deref().and_then(|t| t.parse::<i64>().ok()),
        )
        && replied_id == thread_id
    {
        return false;
    }
    let Some(from) = present(replied, "from").and_then(Value::as_object) else {
        return false;
    };
    present(from, "id")
        .and_then(Value::as_i64)
        .is_some_and(|id| id.to_string() == bot_id)
}

fn text_sources<'a>(
    parts: &'a MessageParts,
    entities: &'a [Value],
    caption_entities: &'a [Value],
) -> Vec<(&'a str, &'a [Value])> {
    let mut sources = Vec::new();
    if let Some(text) = &parts.text {
        sources.push((text.as_str(), entities));
    }
    if let Some(caption) = &parts.caption {
        sources.push((caption.as_str(), caption_entities));
    }
    sources
}

fn message_addressed(
    message: &Map<String, Value>,
    parts: &MessageParts,
    sources: &[(&str, &[Value])],
    bot_id: &str,
    username: &str,
    require_mention: bool,
    free: &[String],
) -> bool {
    if parts.kind == Kind::Dm || !require_mention {
        return true;
    }
    if free.iter().any(|chat| chat.trim() == parts.chat_id) {
        return true;
    }
    if is_reply_to_bot(message, bot_id, &parts.thread) {
        return true;
    }
    if sources
        .iter()
        .any(|(text, entities)| crate::address::mentions_bot(text, entities, bot_id, username))
    {
        return true;
    }
    if sources.iter().all(|(_, entities)| entities.is_empty())
        && sources
            .iter()
            .any(|(text, _)| crate::address::raw_mentions_bot(text, username))
    {
        return true;
    }
    sources
        .iter()
        .any(|(text, _)| crate::address::command_addresses_bot(text, username))
}

fn message_update_event(
    message_value: &Value,
    update_id: i64,
    bot_id: &str,
    username: &str,
    require_mention: bool,
    free: &[String],
) -> Result<Option<Event>, AdapterError> {
    let message = object_value(message_value, "update message")?;
    let parts = message_parts(message)?;
    let Some(actor) = actor_from_message(message)? else {
        return Ok(None);
    };
    let entities = entities_slice(message, "entities", "message")?;
    let caption_entities = entities_slice(message, "caption_entities", "message")?;
    let sources = text_sources(&parts, entities, caption_entities);
    if sources
        .iter()
        .any(|(text, _)| crate::address::foreign_command_target(text, username).is_some())
    {
        return Ok(None);
    }
    let addressed = message_addressed(
        message,
        &parts,
        &sources,
        bot_id,
        username,
        require_mention,
        free,
    );
    let text = crate::address::clean_bot_trigger_text(&parts.raw_text, username);
    Ok(Some(Event {
        msg: InboundMessage {
            platform: PLATFORM.to_owned(),
            chat_id: parts.chat_id.clone(),
            user_id: actor.user_id,
            text,
            message_id: Some(parts.message_id.clone()),
            timestamp: parts.timestamp,
        },
        route: Route {
            chat: parts.chat_id,
            kind: parts.kind,
            thread: parts.thread,
            scope: None,
        },
        event_id: update_id.to_string(),
        files: parts.files,
        addressed,
        callback: None,
        bot: actor.bot,
    }))
}

fn callback_query_id(callback: &Map<String, Value>) -> Result<String, AdapterError> {
    match present(callback, "id") {
        Some(Value::String(s)) if !s.is_empty() => Ok(s.clone()),
        Some(Value::Number(n)) => match n.as_i64() {
            Some(id) => Ok(id.to_string()),
            None => Err(malformed("callback query `id` is not an integer")),
        },
        _ => Err(malformed("callback query lacks a usable `id`")),
    }
}

fn callback_update_event(
    callback_value: &Value,
    update_id: i64,
) -> Result<Option<Event>, AdapterError> {
    let callback = object_value(callback_value, "update `callback_query`")?;
    // Inline-only callbacks carry no chat target and are dropped.
    let Some(message_value) = present(callback, "message") else {
        return Ok(None);
    };
    let Some(actor) = user_actor(callback, "callback query")? else {
        return Ok(None);
    };
    let message = object_value(message_value, "callback message")?;
    let parts = message_parts(message)?;
    let query_id = callback_query_id(callback)?;
    let data = match present(callback, "data") {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => return Err(malformed("callback query `data` is not a string")),
    };
    Ok(Some(Event {
        msg: InboundMessage {
            platform: PLATFORM.to_owned(),
            chat_id: parts.chat_id.clone(),
            user_id: actor.user_id,
            text: parts.raw_text,
            message_id: Some(parts.message_id.clone()),
            timestamp: parts.timestamp,
        },
        route: Route {
            chat: parts.chat_id,
            kind: parts.kind,
            thread: parts.thread,
            scope: None,
        },
        event_id: update_id.to_string(),
        files: parts.files,
        addressed: true,
        callback: Some((query_id, data)),
        bot: actor.bot,
    }))
}

/// Convert one full Bot API `Update` object into a rich [`Event`].
///
/// `bot_id` is this bot's decimal user id and `username` its handle
/// without `@` (a leading `@` is tolerated). Required fields are
/// strict: `update_id` must be a nonnegative integer, `message_id`
/// and a user sender id positive integers, and the chat id a nonzero
/// signed integer with a known `type`. Malformed required fields are
/// [`AdapterError::Malformed`]. Unsupported update kinds, senderless
/// posts with no `sender_chat`, inline-only callbacks, and commands
/// addressed at a different bot are `Ok(None)`.
///
/// Private chats map to [`Kind::Dm`], groups and supergroups to
/// [`Kind::Group`], channels to [`Kind::Channel`]. A
/// `message_thread_id` is preserved; a forum chat without one uses
/// the General topic `"1"`. The decimal `update_id` is the event id.
/// For callbacks the actor is `callback.from`, never the author of
/// `callback.message`; that message supplies only the target.
///
/// Legacy [`message_to_inbound`] and [`update_to_inbound`] keep their
/// permissive behaviour for existing consumers.
pub fn update_to_event(
    v: &Value,
    bot_id: &str,
    username: &str,
    require_mention: bool,
    free: &[String],
) -> Result<Option<Event>, AdapterError> {
    let obj = object_value(v, "update")?;
    let update_id = required_integer(obj, "update_id", "update")?;
    if update_id < 0 {
        return Err(malformed("update `update_id` must not be negative"));
    }
    if let Some(message) = present(obj, "message") {
        return message_update_event(message, update_id, bot_id, username, require_mention, free);
    }
    if let Some(message) = present(obj, "channel_post") {
        return message_update_event(message, update_id, bot_id, username, require_mention, free);
    }
    if let Some(callback) = present(obj, "callback_query") {
        return callback_update_event(callback, update_id);
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use hermes_gateway::{Event, FileKind, Kind};

    use super::*;

    fn telegram_event(update: &Value) -> Result<Option<Event>, AdapterError> {
        update_to_event(update, "999", "MyBot", false, &[])
    }

    #[test]
    fn envelope_success_and_error() {
        let ok = parse_envelope(r#"{"ok":true,"result":{"message_id":9}}"#).expect("ok");
        assert_eq!(ok.result.unwrap()["message_id"], 9);

        let err =
            parse_envelope(r#"{"ok":false,"error_code":429,"description":"Too Many","parameters":{"retry_after":7}}"#)
                .expect("error envelope parses");
        assert_eq!(err.error_code, Some(429));
        assert_eq!(err.retry_after, Some(7));
    }

    #[test]
    fn envelope_malformed_bodies() {
        for body in ["not json", "[]", "{}", r#"{"ok":"yes"}"#, r#"{"ok":true}"#] {
            let err = parse_envelope(body).expect_err("must be malformed");
            assert!(
                matches!(err, AdapterError::Malformed { .. }),
                "body {body:?} gave {err:?}"
            );
        }
    }

    #[test]
    fn receipt_requires_message_id() {
        let v: Value = serde_json::json!({"message_id": 4242});
        assert_eq!(receipt_from_send_result(&v).expect("receipt"), "4242");
        let missing: Value = serde_json::json!({"chat": {"id": 1}});
        assert!(matches!(
            receipt_from_send_result(&missing),
            Err(AdapterError::Malformed { .. })
        ));
    }

    #[test]
    fn message_parsing_text_and_caption_fallback() {
        let msg: Value = serde_json::json!({
            "message_id": 5, "date": 1_700_000_000,
            "chat": {"id": -1001, "type": "supergroup"},
            "from": {"id": 77},
            "caption": "a photo"
        });
        let inbound = message_to_inbound(&msg).expect("inbound");
        assert_eq!(inbound.chat_id, "-1001");
        assert_eq!(inbound.user_id, "77");
        assert_eq!(inbound.text, "a photo");
        assert_eq!(inbound.message_id.as_deref(), Some("5"));
        assert_eq!(inbound.timestamp, 1_700_000_000.0);
        assert_eq!(inbound.platform, "telegram");
    }

    #[test]
    fn message_missing_chat_is_malformed_not_panic() {
        let msg: Value = serde_json::json!({"message_id": 1, "text": "hi"});
        assert!(matches!(
            message_to_inbound(&msg),
            Err(AdapterError::Malformed { .. })
        ));
        let garbage: Value = serde_json::json!("a string, not an object");
        assert!(matches!(
            message_to_inbound(&garbage),
            Err(AdapterError::Malformed { .. })
        ));
    }

    #[test]
    fn channel_post_without_from_falls_back_to_sender_chat() {
        let upd: Value = serde_json::json!({
            "update_id": 3,
            "channel_post": {
                "message_id": 8, "date": 42,
                "chat": {"id": -55},
                "sender_chat": {"id": -55},
                "text": "announcement"
            }
        });
        let inbound = update_to_inbound(&upd)
            .expect("parses")
            .expect("channel post yields inbound");
        assert_eq!(inbound.user_id, "-55");
        assert_eq!(inbound.text, "announcement");
    }

    #[test]
    fn non_message_updates_yield_none() {
        let upd: Value = serde_json::json!({
            "update_id": 9,
            "callback_query": {"id": "cb1"}
        });
        assert_eq!(update_to_inbound(&upd).expect("parses"), None);
    }

    #[test]
    fn update_without_update_id_is_malformed() {
        let upd: Value = serde_json::json!({"message": {"message_id": 1}});
        assert!(matches!(
            update_to_inbound(&upd),
            Err(AdapterError::Malformed { .. })
        ));
    }

    #[test]
    fn telegram_event_matrix() {
        // Private text.
        let upd: Value = serde_json::json!({
            "update_id": 10,
            "message": {
                "message_id": 9, "date": 100,
                "from": {"id": 42, "is_bot": false},
                "chat": {"id": 42, "type": "private"},
                "text": "hi"
            }
        });
        let ev = telegram_event(&upd)
            .expect("private parses")
            .expect("private event");
        assert_eq!(ev.event_id, "10");
        assert_eq!(ev.route.chat, "42");
        assert_eq!(ev.route.kind, Kind::Dm);
        assert_eq!(ev.route.thread, None);
        assert_eq!(ev.route.scope, None);
        assert_eq!(ev.msg.platform, "telegram");
        assert_eq!(ev.msg.chat_id, "42");
        assert_eq!(ev.msg.user_id, "42");
        assert_eq!(ev.msg.text, "hi");
        assert_eq!(ev.msg.message_id.as_deref(), Some("9"));
        assert_eq!(ev.msg.timestamp, 100.0);
        assert!(ev.files.is_empty());
        assert!(ev.addressed);
        assert!(!ev.bot);
        assert_eq!(ev.callback, None);

        // Supergroup topic 7.
        let upd: Value = serde_json::json!({
            "update_id": 11,
            "message": {
                "message_id": 20, "date": 101,
                "from": {"id": 42},
                "chat": {"id": -100, "type": "supergroup", "is_forum": true},
                "message_thread_id": 7, "is_topic_message": true,
                "text": "topic hi"
            }
        });
        let ev = telegram_event(&upd)
            .expect("topic parses")
            .expect("topic event");
        assert_eq!(ev.route.kind, Kind::Group);
        assert_eq!(ev.route.chat, "-100");
        assert_eq!(ev.route.thread.as_deref(), Some("7"));
        assert_eq!(ev.msg.text, "topic hi");

        // Forum General topic defaults to "1".
        let upd: Value = serde_json::json!({
            "update_id": 12,
            "message": {
                "message_id": 21, "date": 102,
                "from": {"id": 42},
                "chat": {"id": -100, "type": "supergroup", "is_forum": true},
                "text": "general"
            }
        });
        let ev = telegram_event(&upd)
            .expect("general parses")
            .expect("general event");
        assert_eq!(ev.route.kind, Kind::Group);
        assert_eq!(ev.route.thread.as_deref(), Some("1"));

        // Caption plus three photo sizes: largest by pixel area wins.
        let upd: Value = serde_json::json!({
            "update_id": 13,
            "message": {
                "message_id": 22, "date": 103,
                "from": {"id": 42},
                "chat": {"id": 42, "type": "private"},
                "caption": "a photo",
                "photo": [
                    {"file_id": "small", "width": 10, "height": 10, "file_size": 100},
                    {"file_id": "large", "width": 100, "height": 50, "file_size": 5000},
                    {"file_id": "medium", "width": 50, "height": 50, "file_size": 2000}
                ]
            }
        });
        let ev = telegram_event(&upd)
            .expect("photo parses")
            .expect("photo event");
        assert_eq!(ev.msg.text, "a photo");
        assert_eq!(ev.files.len(), 1);
        assert_eq!(ev.files[0].id, "large");
        assert_eq!(ev.files[0].kind, FileKind::Image);
        assert_eq!(ev.files[0].size, Some(5000));
        assert_eq!(ev.files[0].mime, None);
        assert_eq!(ev.files[0].name, None);

        // Audio, video, voice and document, each as the single attachment.
        for (key, file, kind, mime, name, size) in [
            (
                "audio",
                serde_json::json!({"file_id": "aud", "mime_type": "audio/mpeg", "file_size": 123, "file_name": "a.mp3"}),
                FileKind::Audio,
                Some("audio/mpeg"),
                Some("a.mp3"),
                Some(123),
            ),
            (
                "video",
                serde_json::json!({"file_id": "vid", "mime_type": "video/mp4", "file_size": 456, "file_name": "v.mp4"}),
                FileKind::Video,
                Some("video/mp4"),
                Some("v.mp4"),
                Some(456),
            ),
            (
                "voice",
                serde_json::json!({"file_id": "voi", "mime_type": "audio/ogg", "file_size": 55}),
                FileKind::Voice,
                Some("audio/ogg"),
                None,
                Some(55),
            ),
            (
                "document",
                serde_json::json!({"file_id": "doc", "mime_type": "application/pdf", "file_size": 999, "file_name": "d.pdf"}),
                FileKind::Document,
                Some("application/pdf"),
                Some("d.pdf"),
                Some(999),
            ),
        ] {
            let mut message = serde_json::json!({
                "message_id": 30, "date": 104,
                "from": {"id": 42},
                "chat": {"id": 42, "type": "private"}
            });
            message[key] = file;
            if key == "document" {
                message["caption"] = serde_json::json!("report");
            }
            let upd = serde_json::json!({"update_id": 14, "message": message});
            let ev = telegram_event(&upd)
                .expect("media parses")
                .expect("media event");
            assert_eq!(ev.files.len(), 1, "{key}");
            assert_eq!(ev.files[0].kind, kind, "{key}");
            assert_eq!(ev.files[0].mime.as_deref(), mime, "{key}");
            assert_eq!(ev.files[0].name.as_deref(), name, "{key}");
            assert_eq!(ev.files[0].size, size, "{key}");
            if key == "document" {
                assert_eq!(ev.msg.text, "report");
            } else {
                assert_eq!(ev.msg.text, "", "{key} media-only text");
            }
        }

        // Channel post: the sender chat is the actor, never a chat-id substitute for a user.
        let upd: Value = serde_json::json!({
            "update_id": 15,
            "channel_post": {
                "message_id": 40, "date": 105,
                "chat": {"id": -100, "type": "channel"},
                "sender_chat": {"id": -100},
                "text": "announcement"
            }
        });
        let ev = telegram_event(&upd)
            .expect("channel parses")
            .expect("channel event");
        assert_eq!(ev.route.kind, Kind::Channel);
        assert_eq!(ev.msg.user_id, "-100");
        assert!(!ev.bot);
    }

    #[test]
    fn telegram_callback_actor() {
        let upd: Value = serde_json::json!({
            "update_id": 20,
            "callback_query": {
                "id": "cb-1",
                "from": {"id": 8, "is_bot": false},
                "message": {
                    "message_id": 30, "date": 100,
                    "from": {"id": 9, "is_bot": true},
                    "chat": {"id": -8, "type": "supergroup"},
                    "text": "approve?"
                },
                "data": "ea:once:abc"
            }
        });
        let ev = update_to_event(&upd, "9", "MyBot", true, &[])
            .expect("callback parses")
            .expect("callback event");
        assert_eq!(ev.msg.user_id, "8");
        assert!(!ev.bot);
        assert_eq!(
            ev.callback,
            Some(("cb-1".to_owned(), "ea:once:abc".to_owned()))
        );
        assert_eq!(ev.route.chat, "-8");
        assert_eq!(ev.msg.chat_id, "-8");
        assert_eq!(ev.msg.message_id.as_deref(), Some("30"));
        assert_eq!(ev.event_id, "20");
        assert_eq!(ev.msg.text, "approve?");
        assert!(ev.addressed);

        // A bot actor carries its own flag, not the message author's.
        let mut bot_actor = upd.clone();
        bot_actor["callback_query"]["from"]["is_bot"] = serde_json::json!(true);
        let ev = update_to_event(&bot_actor, "9", "MyBot", true, &[])
            .expect("callback parses")
            .expect("callback event");
        assert!(ev.bot);
        assert_eq!(ev.msg.user_id, "8");

        // Inline-only callbacks have no chat target and are dropped.
        let inline: Value = serde_json::json!({
            "update_id": 21,
            "callback_query": {
                "id": "cb-2",
                "from": {"id": 8},
                "inline_message_id": "inline-1",
                "data": "ea:once:abc"
            }
        });
        assert_eq!(telegram_event(&inline).expect("inline parses"), None);
    }

    #[test]
    fn telegram_other_bot() {
        // A command aimed at another bot is ignored even in a DM.
        let dm: Value = serde_json::json!({
            "update_id": 30,
            "message": {
                "message_id": 1, "date": 1,
                "from": {"id": 42},
                "chat": {"id": 42, "type": "private"},
                "text": "/stop@OtherBot now"
            }
        });
        assert_eq!(telegram_event(&dm).expect("parses"), None);

        let group: Value = serde_json::json!({
            "update_id": 31,
            "message": {
                "message_id": 2, "date": 1,
                "from": {"id": 42},
                "chat": {"id": -8, "type": "group"},
                "text": "/stop@OtherBot"
            }
        });
        assert_eq!(telegram_event(&group).expect("parses"), None);

        // Missing sender with no sender chat is ignored, not given the chat id.
        let anon: Value = serde_json::json!({
            "update_id": 32,
            "message": {
                "message_id": 3, "date": 1,
                "chat": {"id": 42, "type": "private"},
                "text": "hi"
            }
        });
        assert_eq!(telegram_event(&anon).expect("parses"), None);

        // Edited messages are unsupported updates here.
        let edited: Value = serde_json::json!({
            "update_id": 33,
            "edited_message": {
                "message_id": 4, "date": 1,
                "from": {"id": 42},
                "chat": {"id": 42, "type": "private"},
                "text": "edited"
            }
        });
        assert_eq!(telegram_event(&edited).expect("parses"), None);
    }

    #[test]
    fn telegram_addressing() {
        let base_group = |extra: Value| {
            let mut message = serde_json::json!({
                "message_id": 5, "date": 1,
                "from": {"id": 42},
                "chat": {"id": -8, "type": "supergroup"},
                "text": "hello"
            });
            if let Value::Object(map) = &extra {
                for (k, v) in map {
                    message[k] = v.clone();
                }
            }
            serde_json::json!({"update_id": 40, "message": message})
        };
        let ask = |upd: &Value, free: &[String]| {
            update_to_event(upd, "999", "MyBot", true, free)
                .expect("parses")
                .expect("event")
        };

        // Unmentioned group message under require_mention is present but unaddressed.
        let ev = ask(&base_group(serde_json::json!({})), &[]);
        assert!(!ev.addressed);
        assert_eq!(ev.msg.text, "hello");

        // In a free-response chat it is addressed with no mention.
        let ev = ask(&base_group(serde_json::json!({})), &["-8".to_owned()]);
        assert!(ev.addressed);

        // Mention entity addresses and the leading trigger is stripped.
        let upd = base_group(serde_json::json!({
            "text": "@MyBot hello",
            "entities": [{"type": "mention", "offset": 0, "length": 6}]
        }));
        let ev = ask(&upd, &[]);
        assert!(ev.addressed);
        assert_eq!(ev.msg.text, "hello");

        // A reply to the bot addresses without stripping anything.
        let upd = base_group(serde_json::json!({
            "text": "thanks",
            "reply_to_message": {"message_id": 1, "from": {"id": 999}}
        }));
        let ev = ask(&upd, &[]);
        assert!(ev.addressed);
        assert_eq!(ev.msg.text, "thanks");

        // Our command suffix is stripped case-insensitively; arguments survive.
        let upd = base_group(serde_json::json!({"text": "/NEW@mybot please reset"}));
        let ev = ask(&upd, &[]);
        assert!(ev.addressed);
        assert_eq!(ev.msg.text, "/NEW please reset");

        // UTF-16 entity offsets: the emoji before the mention counts twice.
        let upd = base_group(serde_json::json!({
            "text": "\u{1f600} @MyBot hi",
            "entities": [{"type": "mention", "offset": 3, "length": 6}]
        }));
        let ev = ask(&upd, &[]);
        assert!(ev.addressed);
        assert_eq!(ev.msg.text, "\u{1f600} @MyBot hi");

        // DMs are addressed even when mentions are required in groups.
        let dm: Value = serde_json::json!({
            "update_id": 41,
            "message": {
                "message_id": 6, "date": 1,
                "from": {"id": 42},
                "chat": {"id": 42, "type": "private"},
                "text": "hi"
            }
        });
        let ev = ask(&dm, &[]);
        assert!(ev.addressed);
        assert_eq!(ev.route.kind, Kind::Dm);
    }

    #[test]
    fn telegram_malformed_required_fields() {
        let valid_message = |upd: Value| upd;
        let cases: Vec<Value> = vec![
            // Negative update id.
            serde_json::json!({"update_id": -1, "message": {"message_id": 1, "from": {"id": 42}, "chat": {"id": 42, "type": "private"}, "text": "hi"}}),
            // Missing update id.
            serde_json::json!({"message": {"message_id": 1, "from": {"id": 42}, "chat": {"id": 42, "type": "private"}, "text": "hi"}}),
            // Zero message id.
            serde_json::json!({"update_id": 1, "message": {"message_id": 0, "from": {"id": 42}, "chat": {"id": 42, "type": "private"}, "text": "hi"}}),
            // Zero sender id.
            serde_json::json!({"update_id": 1, "message": {"message_id": 1, "from": {"id": 0}, "chat": {"id": 42, "type": "private"}, "text": "hi"}}),
            // Zero chat id.
            serde_json::json!({"update_id": 1, "message": {"message_id": 1, "from": {"id": 42}, "chat": {"id": 0, "type": "private"}, "text": "hi"}}),
            // String message id is not an integer id.
            serde_json::json!({"update_id": 1, "message": {"message_id": "1", "from": {"id": 42}, "chat": {"id": 42, "type": "private"}, "text": "hi"}}),
            // Missing chat type.
            serde_json::json!({"update_id": 1, "message": {"message_id": 1, "from": {"id": 42}, "chat": {"id": 42}, "text": "hi"}}),
            // Unknown chat type.
            serde_json::json!({"update_id": 1, "message": {"message_id": 1, "from": {"id": 42}, "chat": {"id": 42, "type": "weird"}, "text": "hi"}}),
            // Not an object at all.
            serde_json::json!([1, 2, 3]),
        ];
        for upd in cases {
            let upd = valid_message(upd);
            assert!(
                matches!(telegram_event(&upd), Err(AdapterError::Malformed { .. })),
                "update {upd} must be malformed"
            );
        }

        // Unsupported update kinds with a valid id are ignored.
        let poll: Value = serde_json::json!({"update_id": 5, "poll": {"id": "p"}});
        assert_eq!(telegram_event(&poll).expect("parses"), None);
    }

    #[test]
    fn telegram_media_priority() {
        // Photo wins over document; voice wins over audio, video and document.
        let upd: Value = serde_json::json!({
            "update_id": 50,
            "message": {
                "message_id": 1, "date": 1,
                "from": {"id": 42},
                "chat": {"id": 42, "type": "private"},
                "photo": [{"file_id": "ph", "width": 1, "height": 1}],
                "document": {"file_id": "doc"}
            }
        });
        let ev = telegram_event(&upd).expect("parses").expect("event");
        assert_eq!(ev.files[0].kind, FileKind::Image);

        let upd: Value = serde_json::json!({
            "update_id": 51,
            "message": {
                "message_id": 1, "date": 1,
                "from": {"id": 42},
                "chat": {"id": 42, "type": "private"},
                "voice": {"file_id": "voi"},
                "audio": {"file_id": "aud"},
                "video": {"file_id": "vid"},
                "document": {"file_id": "doc"}
            }
        });
        let ev = telegram_event(&upd).expect("parses").expect("event");
        assert_eq!(ev.files[0].kind, FileKind::Voice);
        assert_eq!(ev.files[0].id, "voi");
    }
}
