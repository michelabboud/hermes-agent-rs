//! Collapsible multiline paste chips (09-G3).
//!
//! A folded paste keeps its exact bytes in the draft (or in the
//! immutable submitted user text); only rendering folds the byte
//! range to its chip label. The byte range binds the chip to that
//! one occurrence: typing the same label by hand creates no span,
//! and the exact model input is never spliced or replaced.

use std::ops::Range;

/// One paste occurrence. `range` points into the draft while
/// composing, or into the stamped submitted user text once sent.
/// `label` is the folded chip; `expanded` shows the full text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PasteSpan {
    pub(super) range: Range<usize>,
    pub(super) label: String,
    pub(super) expanded: bool,
}

/// A staged submission awaiting its turn (`begin_turn` takes the
/// first entry whose exact text matches, by occurrence).
#[derive(Debug, Clone)]
pub(super) struct StagedPastes {
    pub(super) text: String,
    pub(super) spans: Vec<PasteSpan>,
}

/// Fold threshold in lines (upstream `LARGE_PASTE.lines`).
pub(super) const FOLD_LINES: usize = 5;
/// Preview head kept before the line-count chip.
const PREVIEW_HEAD: usize = 16;
/// Preview tail kept after the line-count chip.
const PREVIEW_TAIL: usize = 28;
/// Retained sent/staged entries (upstream `MAX_STAGED`).
pub(super) const MAX_RETAINED_ENTRIES: usize = 16;
/// Retained text budget in bytes (upstream `MAX_STAGED_CHARS`).
pub(super) const MAX_RETAINED_BYTES: usize = 8 * 1024 * 1024;

/// Whether `text` (already newline-normalized) folds to a chip.
pub(super) fn should_fold(text: &str) -> bool {
    text.split('\n').count() >= FOLD_LINES
}

/// Byte size an entry charges against the retention budget.
pub(super) fn entry_bytes(text_len: usize, spans: &[PasteSpan]) -> usize {
    text_len
        + spans
            .iter()
            .map(|s| s.range.end.saturating_sub(s.range.start) + s.label.len())
            .sum::<usize>()
}

/// Whitespace-normalized preview: runs collapse to one space,
/// `]]` splits to `] ]` so paste text cannot close the chip, and
/// previews over 48 chars keep the first 16 and last 28 chars.
fn edge_preview(text: &str) -> (String, Option<String>) {
    let one: String = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace("]]", "] ]");
    let chars: Vec<char> = one.chars().collect();
    if chars.len() <= PREVIEW_HEAD + PREVIEW_TAIL + 4 {
        return (one, None);
    }
    let head: String = chars[..PREVIEW_HEAD]
        .iter()
        .collect::<String>()
        .trim_end()
        .to_owned();
    let tail: String = chars[chars.len() - PREVIEW_TAIL..]
        .iter()
        .collect::<String>()
        .trim_start()
        .to_owned();
    (head, Some(tail))
}

/// The folded chip label for one paste (upstream
/// `pasteTokenLabel`): preview around the line count.
pub(super) fn paste_label(text: &str) -> String {
    let chip = format!("{} lines", text.split('\n').count());
    let (head, tail) = edge_preview(text);
    match tail {
        Some(tail) => format!("[[ {head}.. {chip} .. {tail} ]]"),
        None if head.is_empty() => format!("[[ {chip} ]]"),
        None => format!("[[ {head} {chip} ]]"),
    }
}

fn clamp_boundary(text: &str, mut at: usize) -> usize {
    at = at.min(text.len());
    while at > 0 && !text.is_char_boundary(at) {
        at -= 1;
    }
    at
}

/// Keep spans on the same characters across a pure insertion of
/// `len` bytes at `at`. Inserting inside (or at the end of) a
/// folded span opens it; inserting at its start shifts it whole.
pub(super) fn shift_for_insert(spans: &mut [PasteSpan], at: usize, len: usize) {
    if len == 0 {
        return;
    }
    for span in spans.iter_mut() {
        if at <= span.range.start {
            span.range.start += len;
            span.range.end += len;
        } else if at < span.range.end {
            span.range.end += len;
            span.expanded = true;
        } else if at == span.range.end && span.expanded {
            // Typing at the end of an expanded span joins it;
            // at the end of a folded chip the new text sits
            // after the occurrence, outside it.
            span.range.end += len;
        }
    }
}

/// Keep spans on the same characters across the edit `prev` ->
/// `next` (common prefix/suffix diff, upstream `shiftSpan`).
/// An edit overlapping a folded span opens it; an edit replacing
/// a whole span drops it; an edit before a span shifts it.
pub(super) fn shift_spans(prev: &str, next: &str, spans: &mut Vec<PasteSpan>) {
    if spans.is_empty() || prev == next {
        return;
    }
    let prev_chars: Vec<(usize, char)> = prev.char_indices().collect();
    let next_chars: Vec<(usize, char)> = next.char_indices().collect();
    let max = prev_chars.len().min(next_chars.len());
    let mut head_chars = 0usize;
    while head_chars < max && prev_chars[head_chars].1 == next_chars[head_chars].1 {
        head_chars += 1;
    }
    let mut tail_chars = 0usize;
    while tail_chars < max - head_chars
        && prev_chars[prev_chars.len() - 1 - tail_chars].1
            == next_chars[next_chars.len() - 1 - tail_chars].1
    {
        tail_chars += 1;
    }
    let head = prev_chars
        .get(head_chars)
        .map(|(b, _)| *b)
        .unwrap_or(prev.len());
    let old_end = if tail_chars == 0 {
        prev.len()
    } else {
        prev_chars[prev_chars.len() - tail_chars].0
    };
    let new_end = if tail_chars == 0 {
        next.len()
    } else {
        next_chars[next_chars.len() - tail_chars].0
    };
    let delta = new_end as isize - old_end as isize;
    spans.retain_mut(|span| {
        let (mut start, mut end) = (span.range.start, span.range.end);
        if old_end <= start {
            start = (start as isize + delta).max(0) as usize;
            end = (end as isize + delta).max(0) as usize;
        } else if head > end {
            // Edit sits after the span: nothing moves.
        } else if head >= start && old_end <= end {
            // Pure insertion at a folded span's end sits
            // outside the occurrence; at an expanded span's
            // end it joins the span (upstream insideSpan).
            let insertion_at_end = head == end && old_end == head;
            if insertion_at_end && !span.expanded {
                // unchanged
            } else {
                if head < end && old_end > start {
                    span.expanded = true;
                }
                end = (end as isize + delta).max(0) as usize;
            }
        } else if head <= start && old_end >= end {
            return false;
        } else if head < start {
            if head < end && old_end > start {
                span.expanded = true;
            }
            start = head;
            end = (end as isize + delta).max(0) as usize;
        } else {
            span.expanded = true;
            end = new_end;
        }
        if end <= start {
            return false;
        }
        span.range = start..end;
        true
    });
}

/// Folded spans swallow caret movement: a step landing strictly
/// inside one jumps to the span boundary in the move direction.
pub(super) fn jump_folded(spans: &[PasteSpan], target: usize, right: bool) -> usize {
    for span in spans {
        if span.expanded {
            continue;
        }
        if span.range.start < target && target < span.range.end {
            return if right {
                span.range.end
            } else {
                span.range.start
            };
        }
    }
    target
}

fn flatten(text: &str) -> Vec<char> {
    text.chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect()
}

/// Composer display for `input`: folded ranges show their label,
/// expanded ranges show the full text with newlines flattened to
/// spaces (the composer is one row; draft bytes never change).
/// Returns the display chars and the cursor as a char count.
pub(super) fn composer_display(
    input: &str,
    spans: &[PasteSpan],
    cursor: usize,
) -> (Vec<char>, usize) {
    let cursor = clamp_boundary(input, cursor);
    let mut valid: Vec<&PasteSpan> = spans
        .iter()
        .filter(|s| {
            s.range.start <= s.range.end
                && s.range.end <= input.len()
                && input.is_char_boundary(s.range.start)
                && input.is_char_boundary(s.range.end)
        })
        .collect();
    valid.sort_by_key(|s| s.range.start);
    let mut out: Vec<char> = Vec::new();
    let mut display_cursor: Option<usize> = None;
    let mut pos = 0usize;
    let push_plain = |out: &mut Vec<char>, text: &str, a: usize, b: usize| {
        out.extend(flatten(&text[a..b]));
    };
    for span in valid {
        if span.range.start < pos {
            continue;
        }
        if display_cursor.is_none() && cursor >= pos && cursor <= span.range.start {
            display_cursor = Some(out.len() + input[pos..cursor].chars().count());
        }
        push_plain(&mut out, input, pos, span.range.start);
        if span.expanded {
            if display_cursor.is_none() && cursor > span.range.start && cursor < span.range.end {
                display_cursor = Some(out.len() + input[span.range.start..cursor].chars().count());
            }
            push_plain(&mut out, input, span.range.start, span.range.end);
        } else {
            out.extend(span.label.chars());
            if display_cursor.is_none() && cursor > span.range.start && cursor < span.range.end {
                display_cursor = Some(out.len());
            }
        }
        pos = span.range.end;
    }
    if display_cursor.is_none() && cursor >= pos {
        display_cursor = Some(out.len() + input[pos..cursor].chars().count());
    }
    push_plain(&mut out, input, pos, input.len());
    let fallback = out.len();
    (out, display_cursor.unwrap_or(fallback))
}

/// Sent user-row display lines: folded ranges collapse to their
/// label, expanded ranges show the full text split on newlines.
/// `global_open` (Ctrl+P with no draft chip) overrides per-span
/// expansion for every sent section.
pub(super) fn sent_user_lines(
    text: &str,
    spans: &[PasteSpan],
    global_open: Option<bool>,
) -> Vec<String> {
    let mut valid: Vec<&PasteSpan> = spans
        .iter()
        .filter(|s| {
            s.range.start <= s.range.end
                && s.range.end <= text.len()
                && text.is_char_boundary(s.range.start)
                && text.is_char_boundary(s.range.end)
        })
        .collect();
    valid.sort_by_key(|s| s.range.start);
    let mut lines: Vec<String> = vec![String::new()];
    let push_segment = |lines: &mut Vec<String>, segment: &str| {
        for (index, part) in segment.split('\n').enumerate() {
            if index > 0 {
                lines.push(String::new());
            }
            lines.last_mut().expect("one line").push_str(part);
        }
    };
    let mut pos = 0usize;
    for span in valid {
        if span.range.start < pos {
            continue;
        }
        push_segment(&mut lines, &text[pos..span.range.start]);
        if global_open.unwrap_or(span.expanded) {
            push_segment(&mut lines, &text[span.range.start..span.range.end]);
        } else {
            push_segment(&mut lines, &span.label);
        }
        pos = span.range.end;
    }
    push_segment(&mut lines, &text[pos..]);
    lines
}
