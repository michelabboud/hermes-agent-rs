//! Bot API envelope and update parsing.
//!
//! Every function here is total: malformed provider payloads yield
//! [`AdapterError::Malformed`], never a panic.

use hermes_gateway::{AdapterError, InboundMessage};
use serde_json::Value;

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
