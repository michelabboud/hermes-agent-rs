//! Overflow compaction of the working transcript (Wave 2 subset).
//!
//! Python scores 413/context-length recovery progress in serialized BYTES
//! (`agent/message_sanitization.py::serialized_messages_bytes`, used by
//! `agent/turn_overflow.py::_recover_payload_too_large`) because a 413 is a
//! byte-size error the token estimator cannot see (base64 images price flat
//! in tokens). This module ports that byte score and replaces Python's
//! summarising compressor (`ContextEngine`, Wave 2-D) with a documented
//! drop-middle compaction for this crate:
//!
//! - Keep the first `head` messages (system prompt + seeding turns) and the
//!   last `tail` messages (the current task). Drop everything between.
//! - Pair-safety: the kept tail never starts mid tool exchange (a leading
//!   `tool` row pulls its assistant `tool_calls` row in from the dropped
//!   middle), and the kept head drops any tool batch cut short by the
//!   middle removal.
//! - Working-transcript only: durable rows in `SessionPort` are untouched,
//!   so the next turn reloads full history. Python rewrites persisted
//!   messages on compression; that destructive rewrite is deferred until
//!   the real compressor lands (W2-D).
//!
//! Progress mirrors Python's break condition: the restart is worthwhile
//! only when the message count fell or the serialized byte size dropped
//! below 95% of the original.

/// Exact serialized byte size of a working transcript, mirroring Python
/// `serialized_messages_bytes`: compact JSON separators, UTF-8 bytes,
/// non-serializable values already normalized away by construction here.
pub fn serialized_bytes(messages: &[serde_json::Value]) -> usize {
    // serde_json::to_string is compact (no spaces), matching Python's
    // json.dumps(..., separators=(",", ":")) byte count for JSON values.
    serde_json::to_string(messages).map_or(0, |text| text.len())
}

/// Drop middle messages keeping `head` + `tail` (pair-safe, see module docs).
/// Returns `true` when the transcript shrank.
pub fn compact_transcript(messages: &mut Vec<serde_json::Value>, head: usize, tail: usize) -> bool {
    if messages.len() <= head.saturating_add(tail) {
        return false;
    }
    let mut split = messages.len() - tail;
    // Tail must not start with orphan tool results: pull the exchange heads
    // (assistant tool_calls rows) back into the kept tail.
    while split > 0 && messages.get(split).and_then(role_of) == Some("tool") {
        split -= 1;
    }
    if split <= head {
        // Keeping the full tail exchange would leave no middle to drop.
        return false;
    }
    let mut kept_head = head;
    // If the head cuts through tool results, back up over the whole batch.
    while kept_head > 0
        && (role_of(&messages[kept_head]) == Some("tool")
            || has_tool_calls(&messages[kept_head - 1]))
    {
        kept_head -= 1;
    }
    let tail_rows: Vec<serde_json::Value> = messages.drain(split..).collect();
    messages.truncate(kept_head);
    messages.extend(tail_rows);
    true
}

/// Python's restart-progress condition: count fell, or bytes fell under 95%.
pub fn made_progress(
    before_len: usize,
    before_bytes: usize,
    messages: &[serde_json::Value],
) -> bool {
    messages.len() < before_len || {
        let after = serialized_bytes(messages);
        before_bytes > 0 && after * 100 < before_bytes * 95
    }
}

fn role_of(message: &serde_json::Value) -> Option<&str> {
    message.get("role").and_then(serde_json::Value::as_str)
}

fn has_tool_calls(message: &serde_json::Value) -> bool {
    message
        .get("tool_calls")
        .is_some_and(|calls| !calls.is_null() && calls.as_array().is_none_or(|a| !a.is_empty()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn msg(role: &str, content: &str) -> serde_json::Value {
        json!({"role": role, "content": content})
    }

    #[test]
    fn serialized_bytes_matches_compact_json() {
        let messages = vec![msg("user", "héllo")];
        assert_eq!(
            serialized_bytes(&messages),
            serde_json::to_string(&messages).unwrap().len()
        );
        assert_eq!(serialized_bytes(&[]), 2); // "[]"
    }

    #[test]
    fn drops_middle_keeping_head_and_tail() {
        let mut messages: Vec<_> = (0..8).map(|i| msg("user", &i.to_string())).collect();
        let before = serialized_bytes(&messages);
        assert!(compact_transcript(&mut messages, 2, 4));
        assert_eq!(messages.len(), 6);
        assert_eq!(messages[0]["content"], "0");
        assert_eq!(messages[1]["content"], "1");
        assert_eq!(messages[2]["content"], "4");
        assert!(made_progress(8, before, &messages));
    }

    #[test]
    fn no_progress_when_transcript_too_small() {
        let mut messages = vec![msg("user", "a"), msg("assistant", "b")];
        assert!(!compact_transcript(&mut messages, 2, 4));
        assert_eq!(messages.len(), 2);
    }

    #[test]
    fn tail_pulls_in_tool_exchange_head() {
        let mut messages = vec![
            msg("system", "s"),
            msg("user", "u1"),
            msg("user", "ux"),
            msg("user", "uy"),
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "c1"}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "r1"}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "r2"}),
            msg("user", "u2"),
            msg("assistant", "a2"),
            msg("user", "u3"),
        ];
        // head=2, tail=4 would start at index 6 (a tool row); the cut must
        // walk back to the assistant tool_calls row at index 4.
        assert!(compact_transcript(&mut messages, 2, 4));
        assert_ne!(
            messages[2].get("role").and_then(|r| r.as_str()),
            Some("tool")
        );
        assert!(has_tool_calls(&messages[2]));
    }

    #[test]
    fn head_drops_a_partially_kept_parallel_tool_batch() {
        let mut messages = vec![
            msg("system", "s"),
            json!({"role": "assistant", "tool_calls": [{"id": "c1"}, {"id": "c2"}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "first result"}),
            json!({"role": "tool", "tool_call_id": "c2", "content": "second result"}),
            msg("user", "old"),
            msg("user", "new"),
        ];
        assert!(compact_transcript(&mut messages, 3, 1));
        assert_eq!(messages, vec![msg("system", "s"), msg("user", "new")]);
    }

    #[test]
    fn head_drops_dangling_tool_calls_row() {
        let mut messages = vec![
            msg("system", "s"),
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "c1"}]}),
            msg("user", "u1"),
            msg("assistant", "a1"),
            msg("user", "u2"),
            msg("assistant", "a2"),
            msg("user", "u3"),
        ];
        assert!(compact_transcript(&mut messages, 2, 2));
        assert!(!has_tool_calls(messages.last().unwrap()));
        assert!(
            !messages.iter().take(2).any(has_tool_calls),
            "kept head rows carry no dangling tool_calls"
        );
    }
}
