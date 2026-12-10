//! Model-visible compression/elision marker, ported from Python
//! `agent/compression_marker.py`.
//!
//! The marker lands inside text the model may later replay, so it must not
//! read like something the model would write itself: non-prose delimiters,
//! an explicit "NOT part of the original" disclaimer, and per-instance
//! counts keep a copied marker visibly wrong and stale.

/// Decimal grouping with commas, mirroring Python's `:,` format spec
/// (`f"{n:,}"`): `1234567` -> `"1,234,567"`.
pub(crate) fn group_thousands(value: usize) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Render the elision marker for `omitted` of `total` chars (Python
/// `_elision_marker` first sentence of the compression-marker template;
/// counts use Python `:,` grouping).
pub fn elision_marker(omitted: usize, total: usize) -> String {
    format!(
        "⟪HERMES-CONTEXT-COMPRESSION: {} of {} chars omitted here by \
         Hermes's context compressor.⟫",
        group_thousands(omitted),
        group_thousands(total)
    )
}

/// Widest marker for any text under ~1 TB (Python `ELISION_MARKER_MAX_LEN`).
pub fn elision_marker_max_len() -> usize {
    elision_marker(10usize.pow(12) - 1, 10usize.pow(12) - 1)
        .chars()
        .count()
}

/// Cap `text` at `limit` chars, marking the elision (Python `elide`).
///
/// `text` is returned unchanged when it already fits. Otherwise the result
/// is `head + marker` with accurate omitted/total counts and never exceeds
/// `limit`, unless `limit` cannot hold the marker at all, in which case the
/// marker alone is returned. All lengths are Unicode scalar counts.
pub fn elide(text: &str, limit: usize) -> String {
    let total = text.chars().count();
    if total <= limit {
        return text.to_owned();
    }
    let marker = elision_marker(total, total);
    let marker_len = marker.chars().count();
    if limit <= marker_len {
        return marker;
    }
    let head_len = limit - marker_len;
    let kept: String = text.chars().take(head_len).collect();
    let kept = kept.trim_end();
    let kept_len = kept.chars().count();
    format!("{kept}{}", elision_marker(total - kept_len, total))
}

/// Keep `head` chars from the start and `tail` from the end, eliding the
/// middle (Python `elide_middle`). Lengths are Unicode scalar counts.
pub fn elide_middle(text: &str, head: usize, tail: usize) -> String {
    let total = text.chars().count();
    if total <= head + tail {
        return text.to_owned();
    }
    let marker = elision_marker(total - head - tail, total);
    let head_text: String = text.chars().take(head).collect();
    let tail_text: String = text.chars().skip(total - tail).collect();
    format!("{head_text}{marker}{tail_text}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unchanged_when_fits() {
        assert_eq!(elide("abc", 3), "abc");
        assert_eq!(elide("abc", 10), "abc");
        assert_eq!(elide_middle("abcde", 2, 3), "abcde");
    }

    #[test]
    fn elide_respects_limit_and_counts() {
        let text = "a".repeat(500);
        let out = elide(&text, 200);
        assert!(out.chars().count() <= 200, "len {}", out.chars().count());
        assert!(out.contains("⟪HERMES-CONTEXT-COMPRESSION:"), "{out}");
        assert!(out.contains("of 500 chars omitted"), "{out}");
        // Head survives before the marker.
        assert!(out.starts_with("aaaa"), "{out}");
    }

    #[test]
    fn elide_marker_only_when_limit_too_small() {
        let out = elide(&"x".repeat(100), 10);
        assert!(out.contains("HERMES-CONTEXT-COMPRESSION"), "{out}");
        assert!(out.contains("of 100 chars omitted"), "{out}");
    }

    #[test]
    fn elide_middle_keeps_head_and_tail() {
        let text: String = (0..100)
            .map(|i| char::from(b'a' + (i % 26) as u8))
            .collect();
        let out = elide_middle(&text, 10, 10);
        assert!(out.starts_with(&text[..10]), "{out}");
        assert!(out.ends_with(&text[90..]), "{out}");
        assert!(out.contains("of 100 chars omitted"), "{out}");
        assert!(out.contains("80 of 100"), "{out}");
    }
}
