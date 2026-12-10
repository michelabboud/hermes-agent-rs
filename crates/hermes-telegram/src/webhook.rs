//! Webhook-mode helpers.
//!
//! Telegram signs nothing; the deployment instead configures a secret
//! token that Telegram echoes in the `X-Telegram-Bot-Api-Secret-Token`
//! header on every webhook POST. Verification fails closed: a missing
//! or empty expected secret rejects every request.

use hermes_gateway::{AdapterError, InboundMessage};
use serde_json::Value;

use crate::config::PLATFORM;
use crate::parse::{malformed, update_to_inbound};

/// Header Telegram uses to present the configured webhook secret token.
pub const WEBHOOK_SECRET_HEADER: &str = "X-Telegram-Bot-Api-Secret-Token";

/// Constant-time secret comparison. `None` presented, or an empty
/// expected secret, never verifies.
pub fn verify_webhook_secret(expected: &str, presented: Option<&str>) -> bool {
    if expected.is_empty() {
        return false;
    }
    let Some(presented) = presented else {
        return false;
    };
    let a = expected.as_bytes();
    let b = presented.as_bytes();
    // Length difference folded in, then compare over the longer length
    // so the loop does not exit early on the first mismatch.
    let mut diff: u8 = if a.len() == b.len() { 0 } else { 1 };
    let n = a.len().max(b.len());
    for i in 0..n {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= x ^ y;
    }
    diff == 0
}

/// Verify the secret header and parse a webhook POST body into an
/// [`InboundMessage`].
///
/// Returns `Ok(None)` for well-formed updates that carry no message
/// (for example `callback_query` updates, outside this adapter's
/// subset).
///
/// # Errors
/// - [`AdapterError::Platform`] when the secret does not verify.
/// - [`AdapterError::Malformed`] when the body is not valid JSON or the
///   update payload cannot be normalised.
pub fn handle_webhook_payload(
    expected_secret: &str,
    presented_secret: Option<&str>,
    body: &[u8],
) -> Result<Option<InboundMessage>, AdapterError> {
    if !verify_webhook_secret(expected_secret, presented_secret) {
        return Err(AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message: "webhook secret verification failed".to_owned(),
        });
    }
    parse_update_payload(body)
}

/// Parse a webhook POST body (one Bot API `Update`) into an inbound
/// message, without secret verification. Prefer
/// [`handle_webhook_payload`] where a secret is configured.
///
/// # Errors
/// [`AdapterError::Malformed`] on invalid JSON or a malformed update.
pub fn parse_update_payload(body: &[u8]) -> Result<Option<InboundMessage>, AdapterError> {
    let text = std::str::from_utf8(body)
        .map_err(|e| malformed(format!("webhook body is not UTF-8: {e}")))?;
    let value: Value = serde_json::from_str(text)
        .map_err(|e| malformed(format!("webhook body is not valid JSON: {e}")))?;
    update_to_inbound(&value)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECRET: &str = "s3cr3t-token";
    const BODY: &str = r#"{
        "update_id": 11,
        "message": {
            "message_id": 100, "date": 1700000000,
            "chat": {"id": 555, "type": "private"},
            "from": {"id": 555},
            "text": "hello webhook"
        }
    }"#;

    #[test]
    fn correct_secret_accepts_and_parses() {
        let inbound = handle_webhook_payload(SECRET, Some(SECRET), BODY.as_bytes())
            .expect("accepted")
            .expect("message inbound");
        assert_eq!(inbound.text, "hello webhook");
        assert_eq!(inbound.chat_id, "555");
    }

    #[test]
    fn wrong_or_missing_secret_rejected() {
        for presented in [Some("wrong"), Some(""), Some("s3cr3t"), None] {
            let err = handle_webhook_payload(SECRET, presented, BODY.as_bytes())
                .expect_err("must reject");
            assert!(
                matches!(err, AdapterError::Platform { .. }),
                "presented {presented:?} gave {err:?}"
            );
        }
    }

    #[test]
    fn empty_expected_secret_fails_closed() {
        assert!(!verify_webhook_secret("", Some("")));
        assert!(!verify_webhook_secret("", Some("anything")));
        assert!(handle_webhook_payload("", Some(""), BODY.as_bytes()).is_err());
    }

    #[test]
    fn malformed_json_body_is_malformed_error() {
        let err =
            handle_webhook_payload(SECRET, Some(SECRET), b"{not json").expect_err("malformed");
        assert!(matches!(err, AdapterError::Malformed { .. }), "{err:?}");
        let err = parse_update_payload(b"\xff\xfe binary").expect_err("malformed utf8");
        assert!(matches!(err, AdapterError::Malformed { .. }), "{err:?}");
    }

    #[test]
    fn non_message_update_with_valid_secret_yields_none() {
        let body = br#"{"update_id": 1, "callback_query": {"id": "x"}}"#;
        assert_eq!(
            handle_webhook_payload(SECRET, Some(SECRET), body).expect("ok"),
            None
        );
    }
}
