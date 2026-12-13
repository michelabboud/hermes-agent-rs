//! Hand-rolled SSE parser + chat-completions stream accumulator.
//!
//! Ports the semantics of the Python streaming path to the frozen
//! [`NormalizedEvent`](crate::NormalizedEvent) vocabulary:
//!
//! - Line grammar mirrors Python `_parse_provider_sse_events`
//!   (`chat_completion_helpers.py`): `:` comment lines are keepalives,
//!   `field:value` strips exactly one leading space from the value,
//!   blank lines flush the current event. Only `data:` payloads drive
//!   events; `event:`/`id:`/`retry:` fields are recognized and ignored
//!   (except an `event: error` frame, which records a stream error).
//! - Empty `data:` frames are legal SSE keepalives and are ignored here.
//!   (Python's agent layer translates a stream of nothing-but-empty
//!   frames into its own retry-without-streaming signal; that policy
//!   lives above the transport, not in this parser.)
//! - Malformed non-empty payloads are tolerated and skipped, counted in
//!   [`SseAccumulator::skipped_lines`]. Citable Python behavior:
//!   `_json_object_from_text` suppresses `JSONDecodeError` and returns
//!   `None`, and the SSE event parser continues with the next event.
//!   The SDK-level raise in `_iter_provider_stream_chunks` is error
//!   translation for agent retry policy, above this layer.
//! - A payload split across several `data:` lines is reassembled
//!   (joined with `\n`, per SSE) when the fragments alone do not parse
//!   but the join does; a held fragment that never completes is dropped
//!   and counted as skipped.
//! - `[DONE]` terminates the stream: later bytes are ignored and the
//!   terminal [`NormalizedEvent::Finish`] is emitted once. EOF without
//!   `[DONE]` also emits `Finish`, with `reason: None` when no chunk
//!   carried a finish reason (Python: a stream ending without
//!   `finish_reason` is a drop, not a clean stop).
//! - An error-shaped payload (top-level `"error"` key, or an
//!   `event: error` frame) records [`SseAccumulator::stream_error`];
//!   the transport turns that into `TransportError::Provider`, mirroring
//!   Python `_provider_stream_error_from_text` raising
//!   `ProviderStreamError`.
//! - Tool-call deltas are assembled with Python `_ToolCallAccumulator`
//!   (`chat_completion_helpers_tool_calls.py`) semantics: slot keyed by
//!   the delta `index` (default 0); a fresh id at a reused index opens
//!   a new slot only when the delta carries a name that differs from
//!   the slot's name, or the same name after the slot's arguments have
//!   structurally closed (bracket scan). Names are assigned, never
//!   concatenated (some providers resend the full name per fragment).
//! - Finish reasons are folded with Python `normalize_finish_reason`
//!   (`message_sanitization.py`): lowercase, `max_tokens` -> `length`,
//!   `end` -> `stop`, `function_call` -> `tool_calls`.
//! - `delta.refusal` text is accumulated separately and never emitted
//!   as a text delta (Python routes it to `message.refusal`); it is
//!   promoted into [`response`](SseAccumulator::response) text only
//!   when it is the sole payload, with finish reason `content_filter`,
//!   mirroring `ChatCompletionsTransport.normalize_response`.

use std::collections::{HashMap, HashSet};

use serde_json::Value;

use crate::tool_history::{raw_tool_id, unique_tool_id};
use crate::types::NormalizedEvent;

/// Fold a wire `finish_reason` to the lowercase OpenAI contract value.
pub fn normalize_finish_reason(raw: &str) -> String {
    let lowered = raw.to_lowercase();
    match lowered.as_str() {
        "max_tokens" => "length".to_string(),
        "end" => "stop".to_string(),
        "function_call" => "tool_calls".to_string(),
        _ => lowered,
    }
}

/// Summary of a provider error value, truncated to 512 chars.
pub(crate) fn error_summary(err: &Value) -> String {
    let text = match err {
        Value::String(s) => s.clone(),
        Value::Object(map) => match map.get("message").and_then(Value::as_str) {
            Some(message) => message.to_string(),
            None => err.to_string(),
        },
        other => other.to_string(),
    };
    text.chars().take(512).collect()
}

/// One assembled streamed tool call (a `_ToolCallAccumulator` slot).
#[derive(Debug, Default)]
struct ToolSlot {
    id: String,
    raw_id: String,
    name: String,
    arg_parts: Vec<String>,
    notified: bool,
    // Incremental bracket-scan state for `_arguments_closed`:
    // (depth, in_string, escaped, started).
    scan_depth: i64,
    scan_in_string: bool,
    scan_escaped: bool,
    scan_started: bool,
}

impl ToolSlot {
    fn scan_fragment(&mut self, fragment: &str) {
        for ch in fragment.chars() {
            if self.scan_in_string {
                if self.scan_escaped {
                    self.scan_escaped = false;
                } else if ch == '\\' {
                    self.scan_escaped = true;
                } else if ch == '"' {
                    self.scan_in_string = false;
                }
            } else if ch == '"' {
                self.scan_in_string = true;
            } else if ch == '{' || ch == '[' {
                self.scan_depth += 1;
                self.scan_started = true;
            } else if ch == '}' || ch == ']' {
                self.scan_depth -= 1;
            }
        }
    }

    fn arguments_closed(&self) -> bool {
        self.scan_started && self.scan_depth == 0 && !self.scan_in_string
    }

    fn joined_arguments(&self) -> String {
        self.arg_parts.concat()
    }
}

/// Incremental SSE byte parser + chat-completions accumulator.
///
/// Feed arbitrary byte chunks with [`push_bytes`](Self::push_bytes)
/// (splits may fall anywhere, including mid-line and mid-escape), then
/// call [`finish`](Self::finish) at EOF. Events are returned per feed
/// in wire order; the terminal `Finish` event comes from `[DONE]` or
/// from `finish()`, exactly once.
#[derive(Debug)]
pub struct SseAccumulator {
    byte_buf: Vec<u8>,
    pending_data: String,
    pending_event: Option<String>,
    done: bool,
    finish_emitted: bool,
    finish_reason: Option<String>,
    usage: Option<Value>,
    stream_error: Option<String>,
    skipped_lines: usize,
    text_parts: Vec<String>,
    refusal_parts: Vec<String>,
    reasoning_details: Vec<Value>,
    slots: Vec<ToolSlot>,
    seen_ids: HashSet<String>,
    active_slot_by_idx: HashMap<i64, usize>,
}

impl Default for SseAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl SseAccumulator {
    /// Empty accumulator.
    pub fn new() -> Self {
        SseAccumulator {
            byte_buf: Vec::new(),
            pending_data: String::new(),
            pending_event: None,
            done: false,
            finish_emitted: false,
            finish_reason: None,
            usage: None,
            stream_error: None,
            skipped_lines: 0,
            text_parts: Vec::new(),
            refusal_parts: Vec::new(),
            reasoning_details: Vec::new(),
            slots: Vec::new(),
            seen_ids: HashSet::new(),
            active_slot_by_idx: HashMap::new(),
        }
    }

    /// Feed one arbitrary byte chunk; returns events completed by it.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<NormalizedEvent> {
        if self.done {
            return Vec::new();
        }
        self.byte_buf.extend_from_slice(bytes);
        let mut events = Vec::new();
        while let Some(pos) = self.byte_buf.iter().position(|b| *b == b'\n') {
            let line_bytes: Vec<u8> = self.byte_buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            let line = line.trim_end_matches('\n').trim_end_matches('\r');
            events.extend(self.process_line(line));
            if self.done {
                self.byte_buf.clear();
                break;
            }
        }
        events
    }

    /// Flush at EOF: process a trailing unterminated line, drop any
    /// held incomplete payload (counted as skipped), and emit the
    /// terminal `Finish` if `[DONE]` did not already. Idempotent.
    pub fn finish(&mut self) -> Vec<NormalizedEvent> {
        if self.finish_emitted {
            return Vec::new();
        }
        let mut events = Vec::new();
        if !self.done {
            if !self.byte_buf.is_empty() {
                let line = String::from_utf8_lossy(&self.byte_buf).into_owned();
                self.byte_buf.clear();
                let line = line.trim_end_matches('\r');
                events.extend(self.process_line(line));
            }
            if !self.pending_data.is_empty() {
                self.skipped_lines += 1;
                self.pending_data.clear();
            }
        }
        events.extend(self.emit_finish());
        events
    }

    fn emit_finish(&mut self) -> Vec<NormalizedEvent> {
        if self.finish_emitted {
            return Vec::new();
        }
        self.finish_emitted = true;
        vec![NormalizedEvent::Finish {
            reason: self.finish_reason().map(str::to_owned),
        }]
    }

    /// Whether `[DONE]` was seen.
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Normalized finish reason from the chunks seen so far.
    pub fn finish_reason(&self) -> Option<&str> {
        if self.stream_error.is_some() {
            return Some("failed");
        }
        let calls_complete = !self.slots.is_empty()
            && self.slots.iter().all(|slot| {
                let arguments = slot.joined_arguments();
                !slot.name.is_empty()
                    && arguments_complete(&arguments)
                    // Without a finish reason or `[DONE]`, absent arguments mean
                    // that the stream dropped before they arrived.
                    && (self.finish_reason.is_some() || self.done || !arguments.trim().is_empty())
            });
        tool_round_finish(
            self.finish_reason.as_deref(),
            !self.slots.is_empty(),
            calls_complete,
        )
    }

    /// Last usage object seen (including choiceless usage chunks).
    pub fn usage(&self) -> Option<&Value> {
        self.usage.as_ref()
    }

    /// First provider stream error summary, if any chunk carried one.
    pub fn stream_error(&self) -> Option<&str> {
        self.stream_error.as_deref()
    }

    /// Count of malformed payloads dropped (held fragments that never
    /// completed also count, once each).
    pub fn skipped_lines(&self) -> usize {
        self.skipped_lines
    }

    fn process_line(&mut self, line: &str) -> Vec<NormalizedEvent> {
        if self.done {
            return Vec::new();
        }
        if line.is_empty() {
            // Event boundary: a still-held incomplete payload is dropped.
            if !self.pending_data.is_empty() {
                self.skipped_lines += 1;
                self.pending_data.clear();
            }
            self.pending_event = None;
            return Vec::new();
        }
        if line.starts_with(':') {
            return Vec::new(); // SSE comment keepalive
        }
        let (field, value) = match line.find(':') {
            Some(pos) => (line[..pos].trim().to_lowercase(), &line[pos + 1..]),
            None => (line.trim().to_lowercase(), ""),
        };
        let value = value.strip_prefix(' ').unwrap_or(value);
        match field.as_str() {
            "data" => self.on_data(value),
            "event" => {
                self.pending_event = Some(value.trim().to_string());
                Vec::new()
            }
            _ => Vec::new(), // id:, retry:, unknown fields: recognized, ignored
        }
    }

    fn on_data(&mut self, value: &str) -> Vec<NormalizedEvent> {
        let trimmed = value.trim();
        if trimmed == "[DONE]" {
            self.done = true;
            self.pending_data.clear();
            return self.emit_finish();
        }
        if trimmed.is_empty() {
            return Vec::new(); // empty data: keepalive frame: no-op
        }
        let combined = if self.pending_data.is_empty() {
            value.to_string()
        } else {
            format!("{}\n{}", self.pending_data, value)
        };
        match parse_object(combined.trim()) {
            Ok(chunk) => {
                self.pending_data.clear();
                self.handle_chunk(&chunk)
            }
            Err(()) => {
                if !self.pending_data.is_empty() {
                    // The held fragment may be garbage while this line
                    // stands alone: drop the fragment, keep the line.
                    if let Ok(chunk) = parse_object(trimmed) {
                        self.skipped_lines += 1;
                        self.pending_data.clear();
                        return self.handle_chunk(&chunk);
                    }
                }
                if combined.trim_start().starts_with('{') {
                    // Possibly one JSON payload split across data: lines.
                    self.pending_data = combined;
                } else {
                    self.skipped_lines += 1;
                    self.pending_data.clear();
                }
                Vec::new()
            }
        }
    }

    fn handle_chunk(&mut self, chunk: &Value) -> Vec<NormalizedEvent> {
        let mut events = Vec::new();
        if let Some(err) = chunk.get("error").filter(|v| !v.is_null()) {
            if self.stream_error.is_none() {
                self.stream_error = Some(error_summary(err));
            }
            return events;
        }
        if self
            .pending_event
            .as_deref()
            .is_some_and(|e| e.eq_ignore_ascii_case("error"))
            && self.stream_error.is_none()
        {
            self.stream_error = Some(error_summary(chunk));
            return events;
        }
        if let Some(usage) = chunk.get("usage").filter(|v| !v.is_null()) {
            self.usage = Some(usage.clone());
        }
        let choices = chunk.get("choices").and_then(Value::as_array);
        let Some(choice) = choices.and_then(|c| c.first()) else {
            // Choiceless chunk (usage frame). Python `_choiceless_chunk`
            // stamps "stop" on a terminal lastOne frame with no reason yet.
            let last_one = chunk
                .get("lastOne")
                .or_else(|| chunk.get("last_one"))
                .filter(|v| !v.is_null());
            let terminal = match last_one {
                Some(Value::Bool(b)) => *b,
                Some(Value::Number(n)) => n.as_i64() == Some(1),
                Some(Value::String(s)) => s == "true",
                _ => false,
            };
            if terminal && self.finish_reason.is_none() {
                self.finish_reason = Some("stop".to_string());
            }
            return events;
        };
        // Finish reason is read before any content handling (Python
        // reads it before the content-shape continues for the same reason).
        if let Some(fr) = choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            && !matches!(
                self.finish_reason.as_deref(),
                Some("length" | "content_filter")
            )
        {
            self.finish_reason = Some(normalize_finish_reason(fr));
        }
        let delta = choice.get("delta").filter(|v| v.is_object());
        let is_snapshot = delta.is_none();
        let delta = delta.or_else(|| choice.get("message").filter(|v| v.is_object()));
        let Some(delta) = delta else {
            return events;
        };
        if let Some(content) = delta.get("content") {
            let text = flatten_text(content);
            if !text.is_empty() {
                self.text_parts.push(text.clone());
                events.push(NormalizedEvent::TextDelta(text));
            }
        }
        // Reasoning deltas (DeepSeek `reasoning_content`, OpenRouter
        // `reasoning`) ride alongside content but are not text.
        for key in ["reasoning_content", "reasoning"] {
            if let Some(reasoning) = delta.get(key).and_then(Value::as_str)
                && !reasoning.is_empty()
            {
                events.push(NormalizedEvent::ReasoningDelta(reasoning.to_string()));
                break;
            }
        }
        if let Some(details) = delta.get("reasoning_details").and_then(Value::as_array) {
            self.reasoning_details.extend(details.iter().cloned());
        }
        if let Some(refusal) = delta.get("refusal").and_then(Value::as_str)
            && !refusal.is_empty()
        {
            self.refusal_parts.push(refusal.to_string());
        }
        if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
            for (position, tc) in tool_calls.iter().enumerate() {
                events.extend(self.feed_tool_delta(tc, position, is_snapshot));
            }
        }
        events
    }

    fn feed_tool_delta(
        &mut self,
        tc: &Value,
        position: usize,
        is_snapshot: bool,
    ) -> Vec<NormalizedEvent> {
        let raw_idx = tc["index"].as_i64().unwrap_or(position as i64);
        let tc_id = raw_tool_id(&tc["id"]);
        let function = tc.get("function").cloned().unwrap_or(Value::Null);
        let name_in = function
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mut args_frag = match function.get("arguments") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        };

        let mut active = self.active_slot_by_idx.get(&raw_idx).copied();
        if is_snapshot
            && !tc_id.is_empty()
            && active.is_none_or(|idx| self.slots[idx].raw_id != tc_id)
        {
            active = self
                .slots
                .iter()
                .rposition(|slot| slot.raw_id == tc_id)
                .or(active);
        }
        let active = active.filter(|&index| {
            let slot = &self.slots[index];
            // A named delta can open another call on a reused index. A
            // repeated name and id still refer to the same slot, and an
            // id that first arrives late cannot rename the emitted events.
            let changed_id = !slot.raw_id.is_empty() && !tc_id.is_empty() && tc_id != slot.raw_id;
            let unnamed_identity = slot.raw_id.is_empty() && tc_id.is_empty();
            let new_call = !name_in.is_empty()
                && !slot.name.is_empty()
                && (slot.name != name_in
                    || (slot.arguments_closed()
                        && (changed_id
                            || (unnamed_identity && !is_snapshot && !args_frag.is_empty()))));

            !new_call
        });
        let active = active.unwrap_or_else(|| {
            let index = self.slots.len();
            self.slots.push(ToolSlot::default());
            self.active_slot_by_idx.insert(raw_idx, index);
            index
        });
        let slot = &mut self.slots[active];
        if !tc_id.is_empty() {
            slot.raw_id = tc_id;
        }
        if slot.id.is_empty() && (!name_in.is_empty() || !args_frag.is_empty()) {
            slot.id = unique_tool_id(&mut self.seen_ids, &slot.raw_id);
        }
        if !name_in.is_empty() {
            slot.name = name_in; // assignment, not +=: names arrive complete
        }
        let mut events = Vec::new();
        if !slot.name.is_empty() && !slot.notified {
            slot.notified = true;
            events.push(NormalizedEvent::ToolCallStarted {
                id: slot.id.clone(),
                name: slot.name.clone(),
            });
        }
        if is_snapshot {
            if slot.arguments_closed() {
                args_frag.clear();
            } else if let Some(suffix) = args_frag.strip_prefix(&slot.joined_arguments()) {
                args_frag = suffix.to_owned();
            }
        }
        if !args_frag.is_empty() {
            slot.arg_parts.push(args_frag.clone());
            slot.scan_fragment(&args_frag);
            events.push(NormalizedEvent::ToolCallArgsDelta {
                id: slot.id.clone(),
                fragment: args_frag,
            });
        }
        events
    }

    pub(crate) fn reasoning_details(&self) -> &[Value] {
        &self.reasoning_details
    }

    /// Assemble the accumulated stream into a [`NormalizedResponse`]:
    /// text joined, named tool slots in slot order with argument text
    /// parsed to a JSON value (raw string kept when unparseable, `{}`
    /// when empty), refusal promoted when it is the sole payload.
    /// Usable mid-stream; later feeds keep accumulating.
    pub fn response(&self) -> crate::types::NormalizedResponse {
        use crate::types::{NormalizedResponse, ToolCallReq};
        let mut text = self.text_parts.concat();
        let mut tool_calls: Vec<ToolCallReq> = Vec::new();
        for slot in &self.slots {
            if slot.name.is_empty() {
                continue;
            }
            tool_calls.push(ToolCallReq {
                id: slot.id.clone(),
                name: slot.name.clone(),
                arguments: parse_arguments(&slot.joined_arguments()),
            });
        }
        let mut finish_reason = self.finish_reason().map(str::to_owned);
        let refusal: String = self.refusal_parts.concat();
        if text.is_empty() && !refusal.is_empty() && tool_calls.is_empty() {
            // Python normalize_response: sole-payload refusal becomes the
            // content with a terminal content_filter reason.
            text = refusal;
            if matches!(finish_reason.as_deref(), None | Some("stop")) {
                finish_reason = Some("content_filter".to_string());
            }
        }
        NormalizedResponse {
            text,
            tool_calls,
            finish_reason,
            usage: self.usage.clone(),
        }
    }
}

/// Parse a JSON object payload; `Err(())` for non-JSON or non-object.
fn parse_object(text: &str) -> Result<Value, ()> {
    let value: Value = serde_json::from_str(text).map_err(|_| ())?;
    if value.is_object() {
        Ok(value)
    } else {
        Err(())
    }
}

/// Parse streamed argument text into the normalized value: empty ->
/// `{}`, valid JSON -> that value, otherwise the raw string.
pub(crate) fn parse_arguments(raw: &str) -> Value {
    if raw.trim().is_empty() {
        return serde_json::json!({});
    }
    serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
}

/// Distinguish a complete argument payload from a cut-off JSON fragment.
/// Malformed text that was not cut off counts as complete: the tool then
/// reports the error and the model can correct the call.
pub(crate) fn arguments_complete(raw: &str) -> bool {
    raw.trim().is_empty()
        || match serde_json::from_str::<Value>(raw) {
            Ok(_) => true,
            Err(error) => !error.is_eof(),
        }
}

/// Chat Completions finish for a response that may hold tool calls. Relays end
/// complete tool rounds with `stop` or without a reason, so complete calls
/// decide, except after an output cap, a filter or a reported failure.
pub(crate) fn tool_round_finish(
    finish: Option<&str>,
    has_calls: bool,
    calls_complete: bool,
) -> Option<&str> {
    match finish {
        Some(
            "length" | "content_filter" | "incomplete" | "error" | "failed" | "cancelled"
            | "canceled" | "abort" | "aborted",
        ) => finish,
        _ if has_calls && calls_complete => Some("tool_calls"),
        Some(_) if has_calls => Some("incomplete"),
        Some("tool_calls") => Some("incomplete"),
        _ => finish,
    }
}

/// Visible text from a wire content value, mirroring Python
/// `flatten_message_text(content, sep="")` over `_text_from_part`:
/// strings as-is, null -> empty, arrays join the text of each part in
/// `text`/`content`/`input_text`/`output_text`/`summary_text` (first
/// string key wins), skipping image/audio part types.
pub(crate) fn flatten_text(content: &Value) -> String {
    match content {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts.iter().map(text_from_part).collect(),
        other => text_from_part(other),
    }
}

fn text_from_part(part: &Value) -> String {
    match part {
        Value::String(s) => s.clone(),
        Value::Object(map) => {
            let ty = map
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_lowercase();
            if matches!(
                ty.as_str(),
                "image" | "image_url" | "input_image" | "audio" | "input_audio"
            ) {
                return String::new();
            }
            for key in [
                "text",
                "content",
                "input_text",
                "output_text",
                "summary_text",
            ] {
                if let Some(s) = map.get(key).and_then(Value::as_str) {
                    return s.to_string();
                }
            }
            String::new()
        }
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::NormalizedEvent;

    fn feed_all(acc: &mut SseAccumulator, fixture: &str) -> Vec<NormalizedEvent> {
        let mut events = acc.push_bytes(fixture.as_bytes());
        events.extend(acc.finish());
        events
    }

    #[test]
    fn text_deltas_across_split_chunks() {
        let mut acc = SseAccumulator::new();
        // Split mid-line and mid-JSON: nothing until lines complete.
        let mut events = acc.push_bytes(b"data: {\"choices\":[{\"delta\":{\"content\":\"Hel");
        assert!(events.is_empty());
        events.extend(acc.push_bytes(
            b"lo\"},\"finish_reason\":null}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\" world\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        ));
        events.extend(acc.finish());
        assert_eq!(
            events,
            vec![
                NormalizedEvent::TextDelta("Hello".into()),
                NormalizedEvent::TextDelta(" world".into()),
                NormalizedEvent::Finish {
                    reason: Some("stop".into())
                },
            ]
        );
        assert_eq!(acc.response().text, "Hello world");
    }

    #[test]
    fn reasoning_content_is_a_separate_event_not_text() {
        let mut acc = SseAccumulator::new();
        let events = feed_all(
            &mut acc,
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think-1 \",\"content\":\"\"},\"finish_reason\":null}]}\n\n\
             data: {\"choices\":[{\"delta\":{\"reasoning\":\"think-2\",\"content\":\"Answer\"},\"finish_reason\":\"stop\"}]}\n\n\
             data: [DONE]\n\n",
        );
        assert_eq!(
            events,
            vec![
                NormalizedEvent::ReasoningDelta("think-1 ".into()),
                NormalizedEvent::TextDelta("Answer".into()),
                NormalizedEvent::ReasoningDelta("think-2".into()),
                NormalizedEvent::Finish {
                    reason: Some("stop".into())
                },
            ]
        );
        assert_eq!(acc.response().text, "Answer");
    }

    #[test]
    fn tool_call_split_across_chunks() {
        let mut acc = SseAccumulator::new();
        let fixture = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"file_read\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"path\\\": \\\"/tmp\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"/x.txt\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let events = feed_all(&mut acc, fixture);
        assert_eq!(
            events,
            vec![
                NormalizedEvent::ToolCallStarted {
                    id: "call_1".into(),
                    name: "file_read".into()
                },
                NormalizedEvent::ToolCallArgsDelta {
                    id: "call_1".into(),
                    fragment: "{\"path\": \"/tmp".into()
                },
                NormalizedEvent::ToolCallArgsDelta {
                    id: "call_1".into(),
                    fragment: "/x.txt\"}".into()
                },
                NormalizedEvent::Finish {
                    reason: Some("tool_calls".into())
                },
            ]
        );
        let resp = acc.response();
        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(resp.tool_calls[0].name, "file_read");
        assert_eq!(
            resp.tool_calls[0].arguments,
            serde_json::json!({"path": "/tmp/x.txt"})
        );
        assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
    }

    #[test]
    fn done_terminates_and_later_bytes_ignored() {
        let mut acc = SseAccumulator::new();
        let events = feed_all(
            &mut acc,
            "data: {\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"late\"}}]}\n\n",
        );
        assert_eq!(events.len(), 2);
        assert_eq!(acc.response().text, "a");
        assert!(acc.is_done());
        assert!(acc.finish().is_empty(), "Finish emitted exactly once");
    }

    #[test]
    fn eof_without_done_emits_finish_none() {
        let mut acc = SseAccumulator::new();
        let events = feed_all(
            &mut acc,
            "data: {\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n\n",
        );
        assert_eq!(
            events.last(),
            Some(&NormalizedEvent::Finish { reason: None })
        );
    }

    #[test]
    fn malformed_and_keepalive_lines_skipped() {
        let mut acc = SseAccumulator::new();
        let fixture = concat!(
            ": ping\n\n",
            "event: ping\n\n",
            "data:\n\n",
            "data: not json at all\n\n",
            "data: {broken json\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let events = feed_all(&mut acc, fixture);
        assert_eq!(acc.response().text, "ok");
        assert!(acc.skipped_lines() >= 2, "skipped={}", acc.skipped_lines());
        assert_eq!(
            events.last(),
            Some(&NormalizedEvent::Finish {
                reason: Some("stop".into())
            })
        );
    }

    #[test]
    fn crlf_and_no_trailing_newline() {
        let mut acc = SseAccumulator::new();
        let mut events =
            acc.push_bytes(b"data: {\"choices\":[{\"delta\":{\"content\":\"x\"},\"finish_reason\":\"end\"}]}\r\n\r\n");
        // Trailing line without newline flushed by finish().
        events.extend(acc.push_bytes(b"data: [DONE]"));
        events.extend(acc.finish());
        assert_eq!(acc.response().text, "x");
        assert_eq!(acc.finish_reason(), Some("stop")); // end -> stop alias
    }

    #[test]
    fn finish_reason_aliases_and_usage_frame() {
        let mut acc = SseAccumulator::new();
        let fixture = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"\"},\"finish_reason\":\"MAX_TOKENS\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"total_tokens\":9}}\n\n",
            "data: [DONE]\n\n",
        );
        feed_all(&mut acc, fixture);
        assert_eq!(acc.finish_reason(), Some("length"));
        assert_eq!(acc.usage(), Some(&serde_json::json!({"total_tokens": 9})));
        assert_eq!(normalize_finish_reason("FUNCTION_CALL"), "tool_calls");
        assert_eq!(normalize_finish_reason("Stop"), "stop");
    }

    #[test]
    fn error_payload_recorded() {
        let mut acc = SseAccumulator::new();
        feed_all(
            &mut acc,
            "data: {\"error\":{\"message\":\"boom\"}}\n\ndata: [DONE]\n\n",
        );
        assert_eq!(acc.stream_error(), Some("boom"));
    }

    #[test]
    fn payload_split_across_data_lines() {
        let mut acc = SseAccumulator::new();
        let fixture = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"split\"},\n",
            "data: \"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let events = feed_all(&mut acc, fixture);
        assert_eq!(acc.response().text, "split");
        assert_eq!(
            events.last(),
            Some(&NormalizedEvent::Finish {
                reason: Some("stop".into())
            })
        );
    }

    #[test]
    fn reused_index_second_call_opens_new_slot() {
        // Ollama-style: same raw index 0, second named call with fresh id.
        let mut acc = SseAccumulator::new();
        let fixture = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"a_tool\",\"arguments\":\"{}\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c2\",\"function\":{\"name\":\"b_tool\",\"arguments\":\"{\\\"k\\\":1}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        feed_all(&mut acc, fixture);
        let resp = acc.response();
        assert_eq!(resp.tool_calls.len(), 2);
        assert_eq!(resp.tool_calls[0].name, "a_tool");
        assert_eq!(resp.tool_calls[1].name, "b_tool");
        assert_eq!(resp.tool_calls[1].arguments, serde_json::json!({"k": 1}));
    }

    #[test]
    fn a_reported_failure_is_not_turned_into_a_tool_round() {
        for reason in ["error", "failed", "cancelled", "incomplete", "length"] {
            assert_eq!(tool_round_finish(Some(reason), true, true), Some(reason));
        }
        for reason in [None, Some("stop"), Some("tool_calls")] {
            assert_eq!(tool_round_finish(reason, true, true), Some("tool_calls"));
        }
    }

    #[test]
    fn completed_message_snapshot_does_not_restart_a_streamed_tool() {
        let mut acc = SseAccumulator::new();
        let fixture = concat!(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":3,"id":"call_a","function":{"name":"echo","arguments":"{}"}}]}}]}"#,
            "\n\n",
            r#"data: {"choices":[{"message":{"tool_calls":[{"id":"call_a","function":{"name":"echo","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#,
            "\n\ndata: [DONE]\n\n",
        );
        let events = feed_all(&mut acc, fixture);
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, NormalizedEvent::ToolCallStarted { .. }))
                .count(),
            1
        );
        assert_eq!(
            acc.response().tool_calls[0].arguments,
            serde_json::json!({})
        );
    }

    #[test]
    fn refusal_sole_payload_promoted_in_response_only() {
        let mut acc = SseAccumulator::new();
        let fixture = concat!(
            "data: {\"choices\":[{\"delta\":{\"refusal\":\"no can do\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let events = feed_all(&mut acc, fixture);
        assert!(
            events
                .iter()
                .all(|e| !matches!(e, NormalizedEvent::TextDelta(_))),
            "refusal must not stream as text: {events:?}"
        );
        let resp = acc.response();
        assert_eq!(resp.text, "no can do");
        assert_eq!(resp.finish_reason.as_deref(), Some("content_filter"));
    }

    #[test]
    fn flatten_text_shapes() {
        assert_eq!(flatten_text(&Value::Null), "");
        assert_eq!(flatten_text(&serde_json::json!("hi")), "hi");
        assert_eq!(
            flatten_text(&serde_json::json!([
                {"type": "text", "text": "a"},
                {"type": "image_url", "image_url": {"url": "x"}},
                {"type": "output_text", "output_text": "b"}
            ])),
            "ab"
        );
    }
}
