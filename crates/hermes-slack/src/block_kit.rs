//! Block Kit payload builders (subset of Python `block_kit.py`).
//!
//! Builds `section`, `header`, `divider`, and `actions` blocks plus the
//! `chat.postMessage` envelope. Hard Slack limits are enforced by
//! [`sanitize_blocks`]: 50 blocks per message, 3000 chars per section text,
//! 150 chars per header. Every payload ships a plain `text` fallback, as
//! Slack requires for notifications and screen readers.

use serde_json::{Value, json};

/// Slack cap: 50 blocks per message.
pub const MAX_BLOCKS: usize = 50;
/// Slack cap: 3000 characters in section/context text objects.
pub const MAX_SECTION_TEXT: usize = 3000;
/// Slack cap: 150 characters in header text.
pub const MAX_HEADER_TEXT: usize = 150;
/// Slack allows 40,000 chars; Python leaves margin at 39,000.
pub const MAX_MESSAGE_LENGTH: usize = 39000;
/// Cap on elements inside one `actions` block.
pub const MAX_ACTIONS_ELEMENTS: usize = 25;

/// Clamp `s` to at most `limit` chars, ending with an ellipsis when cut.
pub fn clamp_ellipsis(s: &str, limit: usize) -> String {
    if s.chars().count() <= limit {
        return s.to_owned();
    }
    if limit == 0 {
        return String::new();
    }
    let keep = limit.saturating_sub(1);
    let mut out: String = s.chars().take(keep).collect();
    out.push('…');
    out
}

/// `{"type":"section","text":{"type":"mrkdwn","text":…}}` (clamped to 3000).
pub fn section_block(text: &str) -> Value {
    json!({
        "type": "section",
        "text": {"type": "mrkdwn", "text": clamp_ellipsis(text, MAX_SECTION_TEXT)},
    })
}

/// `{"type":"header","text":{"type":"plain_text","text":…,"emoji":true}}`.
pub fn header_block(text: &str) -> Value {
    json!({
        "type": "header",
        "text": {
            "type": "plain_text",
            "text": clamp_ellipsis(text, MAX_HEADER_TEXT),
            "emoji": true,
        },
    })
}

/// `{"type":"divider"}`.
pub fn divider_block() -> Value {
    json!({"type": "divider"})
}

/// One `button` element. `style` is `"primary"` / `"danger"` when given.
pub fn button_block(text: &str, action_id: &str, value: &str, style: Option<&str>) -> Value {
    let mut btn = json!({
        "type": "button",
        "text": {"type": "plain_text", "text": text, "emoji": true},
        "action_id": action_id,
        "value": value,
    });
    if let Some(style) = style {
        btn["style"] = json!(style);
    }
    btn
}

/// `{"type":"actions","elements":[…]}` (capped at 25 elements).
pub fn actions_block(buttons: Vec<Value>) -> Value {
    let elements: Vec<Value> = buttons.into_iter().take(MAX_ACTIONS_ELEMENTS).collect();
    json!({"type": "actions", "elements": elements})
}

/// Clamp a blocks payload to Slack limits: at most 50 blocks, section text
/// 3000 chars, header text 150 chars, actions elements 25. Unknown block
/// types are dropped (a payload Slack rejects wholesale is worse than a
/// missing decorative block); the plain-text fallback always remains.
pub fn sanitize_blocks(blocks: &[Value]) -> Vec<Value> {
    const KNOWN: &[&str] = &[
        "section",
        "header",
        "divider",
        "actions",
        "context",
        "rich_text",
        "image",
        "file",
        "video",
        "table",
    ];
    let mut out = Vec::new();
    for block in blocks.iter().take(MAX_BLOCKS) {
        let Some(kind) = block.get("type").and_then(Value::as_str) else {
            continue;
        };
        if !KNOWN.contains(&kind) {
            continue;
        }
        let mut block = block.clone();
        match kind {
            "section" | "context" => {
                if let Some(text) = block.pointer("/text/text").and_then(Value::as_str) {
                    let clamped = clamp_ellipsis(text, MAX_SECTION_TEXT);
                    block["text"]["text"] = json!(clamped);
                }
            }
            "header" => {
                if let Some(text) = block.pointer("/text/text").and_then(Value::as_str) {
                    let clamped = clamp_ellipsis(text, MAX_HEADER_TEXT);
                    block["text"]["text"] = json!(clamped);
                }
            }
            "actions" => {
                if let Some(elements) = block.get("elements").and_then(Value::as_array) {
                    let kept: Vec<Value> = elements
                        .iter()
                        .take(MAX_ACTIONS_ELEMENTS)
                        .cloned()
                        .collect();
                    block["elements"] = json!(kept);
                }
            }
            _ => {}
        }
        out.push(block);
    }
    out
}

/// Split `text` into chunks of at most `limit` chars on char boundaries.
pub fn chunk_text(text: &str, limit: usize) -> Vec<String> {
    if limit == 0 {
        return vec![String::new()];
    }
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut current_len = 0usize;
    for ch in text.chars() {
        if current_len + 1 > limit && !current.is_empty() {
            chunks.push(std::mem::take(&mut current));
            current_len = 0;
        }
        current.push(ch);
        current_len += 1;
    }
    chunks.push(current);
    chunks
}

/// Build a `chat.postMessage`-shaped payload.
///
/// Always carries `channel`, plain-text `text` fallback, and `mrkdwn: true`.
/// `thread_ts` is set only when `thread_ts` is `Some`. `blocks`, when given,
/// are sanitized; an empty-after-sanitize list is omitted entirely.
pub fn post_message_payload(
    channel: &str,
    text: &str,
    thread_ts: Option<&str>,
    blocks: Option<&[Value]>,
) -> Value {
    let mut payload = json!({
        "channel": channel,
        "text": text,
        "mrkdwn": true,
    });
    if let Some(thread) = thread_ts {
        payload["thread_ts"] = json!(thread);
    }
    if let Some(blocks) = blocks {
        let sanitized = sanitize_blocks(blocks);
        if !sanitized.is_empty() {
            payload["blocks"] = json!(sanitized);
        }
    }
    payload
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn section_and_header_shapes_and_clamps() {
        let s = section_block("hello");
        assert_eq!(s["type"], "section");
        assert_eq!(s["text"]["type"], "mrkdwn");
        assert_eq!(s["text"]["text"], "hello");

        let long = "a".repeat(4000);
        let clamped = section_block(&long);
        assert_eq!(
            clamped["text"]["text"].as_str().unwrap().chars().count(),
            3000
        );
        assert!(clamped["text"]["text"].as_str().unwrap().ends_with('…'));

        let h = header_block(&"h".repeat(300));
        assert_eq!(h["type"], "header");
        assert_eq!(h["text"]["type"], "plain_text");
        assert_eq!(h["text"]["text"].as_str().unwrap().chars().count(), 150);
    }

    #[test]
    fn actions_shape_and_element_cap() {
        let btn = button_block("Approve", "hermes_approve_1", "yes", Some("primary"));
        assert_eq!(btn["type"], "button");
        assert_eq!(btn["action_id"], "hermes_approve_1");
        assert_eq!(btn["value"], "yes");
        assert_eq!(btn["style"], "primary");
        assert_eq!(btn["text"]["text"], "Approve");
        let no_style = button_block("No", "a", "v", None);
        assert!(no_style.get("style").is_none());

        let many: Vec<Value> = (0..30)
            .map(|i| button_block("B", "a", &i.to_string(), None))
            .collect();
        let block = actions_block(many);
        assert_eq!(block["type"], "actions");
        assert_eq!(block["elements"].as_array().unwrap().len(), 25);
    }

    #[test]
    fn sanitize_caps_blocks_and_drops_unknown() {
        let mut blocks: Vec<Value> = (0..60).map(|_| section_block("x")).collect();
        blocks.push(json!({"type": "nonsense", "text": {"type": "mrkdwn", "text": "boom"}}));
        let out = sanitize_blocks(&blocks);
        assert_eq!(out.len(), 50);
        assert!(out.iter().all(|b| b["type"] != "nonsense"));

        // Oversized section built by hand is clamped in place.
        let hand = vec![json!({"type":"section","text":{"type":"mrkdwn","text":"z".repeat(5000)}})];
        let out = sanitize_blocks(&hand);
        assert_eq!(
            out[0]["text"]["text"].as_str().unwrap().chars().count(),
            3000
        );
    }

    #[test]
    fn post_payload_shape() {
        let p = post_message_payload("C1", "hi", Some("111.222"), None);
        assert_eq!(p["channel"], "C1");
        assert_eq!(p["text"], "hi");
        assert_eq!(p["mrkdwn"], true);
        assert_eq!(p["thread_ts"], "111.222");
        assert!(p.get("blocks").is_none());

        let flat = post_message_payload("C1", "hi", None, None);
        assert!(flat.get("thread_ts").is_none());

        let with_blocks =
            post_message_payload("C1", "fallback", None, Some(&[section_block("body")]));
        assert_eq!(with_blocks["blocks"][0]["type"], "section");
        assert_eq!(with_blocks["text"], "fallback");
    }

    #[test]
    fn chunking_respects_char_limit() {
        assert_eq!(chunk_text("abc", 39000), vec!["abc"]);
        let long = "é".repeat(10);
        let chunks = chunk_text(&long, 4);
        assert_eq!(chunks.len(), 3);
        assert!(chunks.iter().all(|c| c.chars().count() <= 4));
        assert_eq!(chunks.concat(), long);
    }
}
