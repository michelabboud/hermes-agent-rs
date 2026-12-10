//! Socket Mode envelope → [`InboundMessage`] normalization.
//!
//! Pure functions over raw frame text: the receive loop acks first, then
//! normalizes. Malformed frames are `Err(AdapterError::Malformed)` values,
//! never panics. Frames that are valid but not conversational (hello,
//! bot-authored under the default policy, non-allowlisted subtypes,
//! non-message payloads) normalize to `Ok(None)` and are dropped by the
//! loop after acking.

use hermes_gateway::{AdapterError, InboundMessage};
use serde_json::Value;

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

fn str_field<'a>(value: &'a Value, field: &str) -> Option<&'a str> {
    value
        .get(field)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
}

fn parse_ts_f64(ts: &str) -> Result<f64, AdapterError> {
    ts.parse::<f64>()
        .map_err(|_| malformed(format!("unparseable ts: {ts}")))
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
    let payload = match value.get("payload") {
        Some(p) => p.clone(),
        None => {
            if value.get("event").is_some() || value.get("command").is_some() {
                value.clone()
            } else {
                return Err(malformed("missing payload"));
            }
        }
    };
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
