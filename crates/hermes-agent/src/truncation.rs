//! Length-truncation continuation helpers (Wave 2 subset).
//!
//! Ports the text-continuation core of Python `agent/turn_truncation.py`
//! (`_continue_text`) and `agent/conversation_loop.py`
//! (`_get_continuation_prompt`, `_join_truncated_parts`,
//! `_continuation_overlap_length`): when `finish_reason == "length"` the
//! loop keeps the visible fragment, appends a synthetic continuation
//! nudge, and re-calls — bounded by `max_length_continuations`. At the
//! ceiling the fragment trail collapses into one joined assistant row.
//!
//! Deliberately out of subset: runaway-repetition stream cuts, thinking-
//! budget-exhaustion aborts, window-filled detection, boosted output caps
//! for truncated tool calls (the loop refuses to dispatch a length-cut
//! tool call instead), and think-block stripping.

/// Continuation prompt after an output-length truncation; verbatim from
/// Python `session_rules/turns.py::_LENGTH_CONTINUATION_OUTPUT_LIMIT`.
pub const LENGTH_CONTINUATION_OUTPUT_LIMIT: &str = "[System: Your previous response was truncated by the output length limit. Continue exactly where you left off. Do not restart or repeat prior text. Finish the answer directly.]";

/// Continuation prompt after a wedged/dropped stream (partial-stream stub);
/// verbatim from Python `session_rules/turns.py::_LENGTH_CONTINUATION_NETWORK_STUB`.
pub const LENGTH_CONTINUATION_NETWORK_STUB: &str = "[System: The previous response was cut off by a network error mid-stream — a transport interruption, NOT a change in your capabilities. Your tools are still fully available; call them as normal and ignore any earlier claim that you lack tool access. Continue the task from where you left off. Do not restart or repeat prior text.]";

/// Nudge appended (working transcript only) after an empty response.
pub const EMPTY_RESPONSE_NUDGE: &str = "[System: Your previous response was empty. Produce your final answer as plain text now (or make the tool call you were planning).]";

/// Pick the continuation prompt for one truncated attempt.
pub fn continuation_prompt(is_partial_stub: bool) -> &'static str {
    if is_partial_stub {
        LENGTH_CONTINUATION_NETWORK_STUB
    } else {
        LENGTH_CONTINUATION_OUTPUT_LIMIT
    }
}

/// Minimum overlap for seam dedup (Python `_MIN_CONTINUATION_OVERLAP = 32`).
pub const MIN_CONTINUATION_OVERLAP: usize = 32;

/// Longest continuation prefix repeating the previous suffix (Python
/// `_continuation_overlap_length`, KMP). Below the 32-char floor on either
/// side there is no dedup: short fragments join verbatim.
pub fn continuation_overlap_length(previous: &str, continuation: &str) -> usize {
    let previous: Vec<char> = previous.chars().collect();
    let continuation: Vec<char> = continuation.chars().collect();
    if previous.len() < MIN_CONTINUATION_OVERLAP || continuation.len() < MIN_CONTINUATION_OVERLAP {
        return 0;
    }
    let mut prefix_lengths = vec![0usize; continuation.len()];
    let mut matched = 0usize;
    for index in 1..continuation.len() {
        while matched > 0 && continuation[index] != continuation[matched] {
            matched = prefix_lengths[matched - 1];
        }
        if continuation[index] == continuation[matched] {
            matched += 1;
        }
        prefix_lengths[index] = matched;
    }
    matched = 0;
    let last_index = previous.len() - 1;
    for (index, ch) in previous.iter().enumerate() {
        while matched > 0 && *ch != continuation[matched] {
            matched = prefix_lengths[matched - 1];
        }
        if *ch == continuation[matched] {
            matched += 1;
            if matched == continuation.len() {
                if index == last_index {
                    return matched;
                }
                matched = prefix_lengths[matched - 1];
            }
        }
    }
    if matched >= MIN_CONTINUATION_OVERLAP {
        matched
    } else {
        0
    }
}

/// Join continuation fragments (Python `_join_truncated_parts`): a newline
/// separates two parts when neither side carries whitespace, and overlap
/// dedup applies only at a partial-stream-stub seam.
pub fn join_truncated_parts(parts: &[(String, bool)]) -> String {
    let mut joined = String::new();
    let mut previous_was_stub = false;
    for (part, is_stub) in parts {
        let mut part: &str = part;
        if previous_was_stub && !joined.is_empty() && !part.is_empty() {
            // Python scans only the tail of `joined` as long as `part`; keep
            // the same window, counted in chars.
            let tail_chars = part.chars().count();
            let skip = joined.chars().count().saturating_sub(tail_chars);
            let tail_start = joined
                .char_indices()
                .nth(skip)
                .map_or(joined.len(), |(byte, _)| byte);
            let tail = &joined[tail_start..];
            let overlap_chars = continuation_overlap_length(tail, part);
            if overlap_chars > 0 {
                part = part
                    .char_indices()
                    .nth(overlap_chars)
                    .map_or("", |(byte, _)| &part[byte..]);
            }
        }
        if !joined.is_empty()
            && !joined.ends_with(|c: char| c.is_whitespace())
            && !part.is_empty()
            && !part.starts_with(|c: char| c.is_whitespace())
        {
            joined.push('\n');
        }
        joined.push_str(part);
        previous_was_stub = *is_stub;
    }
    joined
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuation_prompts_are_python_verbatim() {
        assert_eq!(continuation_prompt(false), LENGTH_CONTINUATION_OUTPUT_LIMIT);
        assert_eq!(continuation_prompt(true), LENGTH_CONTINUATION_NETWORK_STUB);
        assert!(LENGTH_CONTINUATION_OUTPUT_LIMIT.contains("Continue exactly where you left off"));
    }

    #[test]
    fn join_inserts_newline_only_at_tight_seams() {
        assert_eq!(
            join_truncated_parts(&[("Hello".into(), false), ("world".into(), false)]),
            "Hello\nworld"
        );
        assert_eq!(
            join_truncated_parts(&[("Hello ".into(), false), ("world".into(), false)]),
            "Hello world"
        );
        assert_eq!(
            join_truncated_parts(&[("Hello".into(), false), (" world".into(), false)]),
            "Hello world"
        );
        assert_eq!(join_truncated_parts(&[]), "");
    }

    #[test]
    fn stub_seam_dedups_repeated_overlap() {
        let prev = "x".repeat(40) + "the quick brown fox jumps over the lazy dog.";
        let cont = "the quick brown fox jumps over the lazy dog. and then some more text here";
        let joined = join_truncated_parts(&[(prev.clone(), true), (cont.into(), false)]);
        assert_eq!(joined, format!("{prev} and then some more text here"));
        // Same seam without the stub flag keeps both copies.
        let joined = join_truncated_parts(&[
            (prev.clone(), false),
            (
                "the quick brown fox jumps over the lazy dog. and then some more text here".into(),
                false,
            ),
        ]);
        assert!(joined.contains("dog.\nthe quick"));
    }

    #[test]
    fn overlap_is_floored_at_32_chars() {
        assert_eq!(
            continuation_overlap_length("short tail", "tail and more"),
            0
        );
        let prev = "a".repeat(40);
        assert_eq!(continuation_overlap_length(&prev, &"a".repeat(40)), 40);
    }
}
