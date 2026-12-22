//! Incremental Server-Sent Events framing for MCP HTTP transports
//! (plan 08, task D2).
//!
//! [`SseDecoder`] turns a byte stream into [`SseEvent`]s across
//! arbitrarily split reads: a CRLF pair, a line, or one UTF-8
//! character may straddle any two [`SseDecoder::push`] calls. Both
//! the pending bytes and the in-progress event stay under the MCP
//! message cap (`MAX_LINE_BYTES`, shared with the parent),
//! checked *before* any allocation grows, so
//! a hostile server cannot exhaust the reader by never sending a
//! blank line.
//!
//! Framing follows the SSE wire shape the MCP transports use:
//! CRLF or LF lines, `:` comments, blank-line event separators,
//! `event:` types (defaulting to `message`), repeated `data:`
//! lines joined with `\n`, and optional `id:` values. Heartbeat
//! and control fields (`retry:`, unknown fields, data-less
//! events) are ignored. Event IDs are data only: they are never
//! sent back as headers without validation (the HTTP wire
//! validates before storing or carrying them).

use super::super::MAX_LINE_BYTES;

/// One parsed Server-Sent Event: the `event:` type (`message`
/// when the server sent none), the `data:` lines joined with
/// `\n`, and the last `id:` value when the server sent one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SseEvent {
    pub(crate) event: String,
    pub(crate) data: String,
    pub(crate) id: Option<String>,
}

/// Incremental SSE decoder. Feed raw stream bytes to [`push`](Self::push);
/// each call returns the events completed by those bytes.
#[derive(Default)]
pub(crate) struct SseDecoder {
    /// Bytes not yet forming a complete line (a partial line, a
    /// trailing lone `\r` awaiting its `\n`, or a split UTF-8
    /// tail — decoded only once the line is whole).
    pending: Vec<u8>,
    /// In-progress event fields, reset on every dispatch.
    event_type: Option<String>,
    data_lines: Vec<String>,
    event_id: Option<String>,
    /// Bytes held in `event_type` + `data_lines` + `event_id`:
    /// the second bound, so buffered event text cannot grow
    /// past the cap while the blank separator never arrives.
    held: usize,
}

impl SseDecoder {
    pub(crate) fn new() -> Self {
        Self {
            pending: Vec::new(),
            event_type: None,
            data_lines: Vec::new(),
            event_id: None,
            held: 0,
        }
    }

    /// Push stream bytes, returning the events those bytes
    /// complete. Bytes that do not yet form a whole line (or a
    /// whole CRLF pair) wait for the next push; completed lines
    /// decode lossily exactly like the stdio NDJSON reader, so a
    /// split multi-byte character can never corrupt framing.
    /// Both bounds below are checked before any allocation
    /// grows; oversize input is a fatal framing error naming
    /// the cap only, never server bytes.
    pub(crate) fn push(&mut self, bytes: &[u8]) -> Result<Vec<SseEvent>, String> {
        if self.pending.len().saturating_add(bytes.len()) > MAX_LINE_BYTES {
            return Err(format!(
                "mcp SSE stream exceeded the {MAX_LINE_BYTES}-byte framing cap; \
                 connection reset"
            ));
        }
        self.pending.extend_from_slice(bytes);
        let mut events = Vec::new();
        while let Some((content, consumed)) = self.take_line() {
            let line = String::from_utf8_lossy(&self.pending[..content]).into_owned();
            self.pending.drain(..consumed);
            if let Some(event) = self.feed_line(&line)? {
                events.push(event);
            }
        }
        Ok(events)
    }

    /// Content length plus consume length of the first complete
    /// line, or `None` when the buffer holds no whole line yet.
    /// CRLF consumes both bytes; a lone CR breaks the line too,
    /// except in trailing position, where it waits one more
    /// push to learn whether its LF is still coming.
    fn take_line(&self) -> Option<(usize, usize)> {
        let break_at = self
            .pending
            .iter()
            .position(|byte| *byte == b'\r' || *byte == b'\n')?;
        if self.pending[break_at] == b'\n' {
            return Some((break_at, break_at + 1));
        }
        if break_at + 1 == self.pending.len() {
            return None;
        }
        if self.pending[break_at + 1] == b'\n' {
            return Some((break_at, break_at + 2));
        }
        Some((break_at, break_at + 1))
    }

    /// Feed one terminator-free line: blank lines dispatch,
    /// `:` lines are comments, and `field: value` lines set
    /// event fields (one leading space stripped). Heartbeat and
    /// control fields (`retry:`, unknown names) are ignored.
    fn feed_line(&mut self, line: &str) -> Result<Option<SseEvent>, String> {
        if line.is_empty() {
            return Ok(self.dispatch());
        }
        if line.starts_with(':') {
            return Ok(None);
        }
        let (field, mut value) = match line.split_once(':') {
            Some((field, value)) => (field, value),
            None => (line, ""),
        };
        value = value.strip_prefix(' ').unwrap_or(value);
        match field {
            "event" => {
                self.hold(value.len())?;
                self.event_type = Some(value.to_string());
            }
            "data" => {
                self.hold(value.len())?;
                self.data_lines.push(value.to_string());
            }
            "id" => {
                if value.contains('\0') {
                    return Ok(None);
                }
                self.hold(value.len())?;
                self.event_id = if value.is_empty() {
                    None
                } else {
                    Some(value.to_string())
                };
            }
            _ => {}
        }
        Ok(None)
    }

    /// Dispatch the in-progress event at a blank line. Only
    /// events carrying data go out (typeless ones default to
    /// `message`); data-less blocks are heartbeats and reset
    /// silently.
    fn dispatch(&mut self) -> Option<SseEvent> {
        let data = std::mem::take(&mut self.data_lines).join("\n");
        let event_type = self.event_type.take();
        let event_id = self.event_id.take();
        self.held = 0;
        if data.is_empty() {
            return None;
        }
        Some(SseEvent {
            event: event_type.unwrap_or_else(|| "message".to_string()),
            data,
            id: event_id,
        })
    }

    /// Account `len` bytes of in-progress event text against the
    /// message cap before the caller stores them.
    fn hold(&mut self, len: usize) -> Result<(), String> {
        self.held = self.held.saturating_add(len);
        if self.held > MAX_LINE_BYTES {
            return Err(format!(
                "mcp SSE event exceeded the {MAX_LINE_BYTES}-byte framing cap; \
                 connection reset"
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_splits_event_and_utf8_across_chunks() {
        let mut decoder = SseDecoder::new();
        // A CRLF pair split across pushes, a two-byte UTF-8
        // character (`é`) split mid-code-point, comments, an ID,
        // and a second event with repeated data lines.
        let first = ":session opened\nid: evt-1\nevent: message\r";
        let e_acute = "é";
        let e_bytes = e_acute.as_bytes();
        assert_eq!(e_bytes.len(), 2);
        let mut second = Vec::from("\ndata: {\"text\": \"h");
        second.push(e_bytes[0]);
        let mut third = vec![e_bytes[1]];
        third.extend_from_slice(
            b"llo\"}\n\nevent: message\ndata: line1\ndata: line2\nid: evt-2\n\n",
        );
        assert!(decoder.push(first.as_bytes()).expect("push").is_empty());
        assert!(decoder.push(&second).expect("push").is_empty());
        let events = decoder.push(&third).expect("push");
        assert_eq!(
            events,
            vec![
                SseEvent {
                    event: "message".to_string(),
                    data: "{\"text\": \"héllo\"}".to_string(),
                    id: Some("evt-1".to_string()),
                },
                SseEvent {
                    event: "message".to_string(),
                    data: "line1\nline2".to_string(),
                    id: Some("evt-2".to_string()),
                },
            ]
        );
        // Heartbeats and control fields dispatch nothing: a
        // comment-only block, a retry field, and a data-less
        // typed event are all ignored.
        let quiet = decoder
            .push(b": ping\nretry: 3000\n\nevent: ping\n\n")
            .expect("push");
        assert!(quiet.is_empty());
    }

    #[test]
    fn sse_rejects_over_cap() {
        // Bytes past the MCP message cap are refused before any
        // allocation grows, without echoing server bytes.
        let mut decoder = SseDecoder::new();
        let over = vec![b'x'; MAX_LINE_BYTES + 1];
        let detail = decoder.push(&over).expect_err("over-cap push must fail");
        assert_eq!(
            detail,
            format!(
                "mcp SSE stream exceeded the {MAX_LINE_BYTES}-byte framing cap; connection reset"
            )
        );
    }
}
