//! Rough token estimation for context-pressure decisions.
//!
//! The default estimator is the documented heuristic `ceil(chars / 4)` over
//! Unicode scalar values (Python `CHARS_PER_TOKEN = 4`;
//! `agent/model_metadata.py::estimate_tokens_rough`). It is a budgeting
//! heuristic only — never billing truth (pricing is owned by `hermes-llm`).
//!
//! With the default-off `tiktoken` feature, [`estimate_tokens`] uses a real
//! BPE tokenizer (`tiktoken-rs` 0.12.1, cl100k_base) instead; encoding
//! failures fall back to the rough estimator. [`estimate_tokens_rough`]
//! always stays the heuristic so callers can pin either measure.

use hermes_contracts::MessageRecord;

/// Rough token estimate: `ceil(chars / 4)` over Unicode scalar values.
/// Empty text estimates to 0.
pub fn estimate_tokens_rough(text: &str) -> usize {
    text.chars().count().div_ceil(4)
}

/// Best available token estimate: real BPE under the `tiktoken` feature,
/// the rough `chars / 4` heuristic otherwise.
pub fn estimate_tokens(text: &str) -> usize {
    #[cfg(feature = "tiktoken")]
    {
        estimate_tokens_tiktoken(text)
    }
    #[cfg(not(feature = "tiktoken"))]
    {
        let _ = text;
        estimate_tokens_rough(text)
    }
}

/// Real BPE estimate via `tiktoken-rs` (cl100k_base); falls back to the
/// rough heuristic when the encoder is unavailable or encoding fails.
#[cfg(feature = "tiktoken")]
pub fn estimate_tokens_tiktoken(text: &str) -> usize {
    use std::sync::OnceLock;
    use tiktoken_rs::CoreBPE;

    static ENCODER: OnceLock<Option<CoreBPE>> = OnceLock::new();
    let encoder = ENCODER.get_or_init(|| tiktoken_rs::cl100k_base().ok());
    match encoder {
        Some(enc) => enc.encode_ordinary(text).len(),
        None => estimate_tokens_rough(text),
    }
}

/// Rough token estimate for one message record: content text plus the
/// tool envelope fields that ride the wire (`tool_name`, `tool_call_id`,
/// serialized `tool_calls`). Mirrors Python
/// `context_compressor._estimate_msg_budget_tokens` in subset form
/// (no image/reasoning charges in Wave 2).
pub fn estimate_message_tokens_rough(message: &MessageRecord) -> usize {
    let mut tokens = 0usize;
    if let Some(content) = &message.content {
        tokens += estimate_tokens(content);
    }
    if let Some(tool_name) = &message.tool_name {
        tokens += estimate_tokens(tool_name);
    }
    if let Some(tool_call_id) = &message.tool_call_id {
        tokens += estimate_tokens(tool_call_id);
    }
    if let Some(tool_calls) = &message.tool_calls {
        tokens += estimate_tokens(&tool_calls.to_string());
    }
    tokens
}

/// Rough token estimate for a message list (pre-flight only).
pub fn estimate_messages_tokens_rough(messages: &[MessageRecord]) -> usize {
    messages.iter().map(estimate_message_tokens_rough).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(role: &str, content: &str) -> MessageRecord {
        MessageRecord {
            role: role.into(),
            content: Some(content.into()),
            tool_name: None,
            tool_calls: None,
            tool_call_id: None,
            timestamp: 0.0,
            message_uid: None,
        }
    }

    #[test]
    fn rough_is_chars_div_4_rounded_up() {
        assert_eq!(estimate_tokens_rough(""), 0);
        assert_eq!(estimate_tokens_rough("a"), 1);
        assert_eq!(estimate_tokens_rough("abcd"), 1);
        assert_eq!(estimate_tokens_rough("abcde"), 2);
        assert_eq!(estimate_tokens_rough("abcdefgh"), 2);
        // Counts Unicode scalar values, not bytes: "é" is 2 bytes, 1 char.
        assert_eq!(estimate_tokens_rough("éééé"), 1);
        assert_eq!(estimate_tokens_rough("ééééé"), 2);
    }

    #[test]
    fn messages_sum_record_estimates() {
        let msgs = vec![record("user", "abcd"), record("assistant", "abcdefgh")];
        // Expected via whichever estimator is active (rough by
        // default, real BPE under the `tiktoken` feature).
        let expected = estimate_tokens("abcd") + estimate_tokens("abcdefgh");
        assert_eq!(estimate_messages_tokens_rough(&msgs), expected);
        assert_eq!(estimate_messages_tokens_rough(&[]), 0);
    }

    #[test]
    fn tool_envelope_fields_are_charged() {
        let mut msg = record("tool", "abcd");
        msg.tool_name = Some("read_file".into());
        let with_name = estimate_message_tokens_rough(&msg);
        msg.tool_name = None;
        assert!(with_name > estimate_message_tokens_rough(&msg));
    }

    #[cfg(feature = "tiktoken")]
    #[test]
    fn tiktoken_counts_real_tokens() {
        // cl100k_base: "hello world" is 2 tokens; rough would also say 3 (11/4 ceil).
        assert_eq!(estimate_tokens_tiktoken("hello world"), 2);
        assert_eq!(estimate_tokens("hello world"), 2);
        assert_eq!(estimate_tokens_tiktoken(""), 0);
    }
}
