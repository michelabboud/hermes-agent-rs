//! LSP value types used on both surfaces (subset, serde passthrough).
//!
//! Diagnostics and hover payloads travel as [`serde_json::Value`] where
//! the backend owns the shape; the structs here cover the fields this
//! crate itself inspects (positions, ranges, versions, symbols).

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// LSP position. `character` is a UTF-16 code-unit offset within the line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Position {
    /// Zero-based line number.
    pub line: u32,
    /// Zero-based UTF-16 code-unit offset in the line.
    pub character: u32,
}

/// LSP range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Range {
    /// Start position.
    pub start: Position,
    /// End position.
    pub end: Position,
}

impl Range {
    /// Single-line range on `line` from `start` to `end` (UTF-16 units).
    pub fn line(line: u32, start: u32, end: u32) -> Self {
        Self {
            start: Position {
                line,
                character: start,
            },
            end: Position {
                line,
                character: end,
            },
        }
    }
}

/// `textDocument/didOpen` document item.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TextDocumentItem {
    /// Document URI.
    pub uri: String,
    /// Language identifier.
    #[serde(rename = "languageId")]
    pub language_id: String,
    /// Document version (starts at 0, per LSP convention).
    pub version: i32,
    /// Full document text.
    pub text: String,
}

/// `textDocument/didChange` / `didSave` document identifier.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VersionedTextDocumentIdentifier {
    /// Document URI.
    pub uri: String,
    /// Document version; absent for versionless changes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<i32>,
}

/// One `textDocument/didChange` content change event. Without `range`
/// the event replaces the whole document; with `range` it is an
/// incremental edit in UTF-16 positions.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TextDocumentContentChangeEvent {
    /// Optional edited range.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<Range>,
    /// Optional range length in UTF-16 units (informational).
    #[serde(
        default,
        rename = "rangeLength",
        skip_serializing_if = "Option::is_none"
    )]
    pub range_length: Option<u32>,
    /// Replacement text.
    pub text: String,
}

/// `textDocument/publishDiagnostics` params, as sent by a backend.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PublishDiagnosticsParams {
    /// Document URI.
    pub uri: String,
    /// Diagnostics (backend-owned shape, passed through verbatim).
    #[serde(default)]
    pub diagnostics: Vec<Value>,
    /// Document version these diagnostics were computed for, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<i32>,
}

/// LSP `SymbolKind` discriminator values used by the local extractor.
pub mod symbol_kind {
    /// Class.
    pub const CLASS: u8 = 5;
    /// Method.
    pub const METHOD: u8 = 6;
    /// Enum.
    pub const ENUM: u8 = 10;
    /// Interface.
    pub const INTERFACE: u8 = 11;
    /// Function.
    pub const FUNCTION: u8 = 12;
    /// Constant.
    pub const CONSTANT: u8 = 14;
    /// Struct.
    pub const STRUCT: u8 = 23;
}

/// Flat `DocumentSymbol` (subset: no children; range covers the
/// declaration line, `selectionRange` covers the name).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DocumentSymbol {
    /// Symbol name.
    pub name: String,
    /// Kind discriminator (see [`symbol_kind`]).
    pub kind: u8,
    /// Full range of the declaration.
    pub range: Range,
    /// Range of the name token.
    #[serde(rename = "selectionRange")]
    pub selection_range: Range,
    /// Nested symbols (always empty in the local subset).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<DocumentSymbol>,
}

/// Convert a filesystem path to a `file://` URI.
pub fn path_to_uri(path: &str) -> String {
    let escaped = path.replace('\\', "/");
    let prefixed = if escaped.starts_with('/') {
        escaped
    } else {
        format!("/{escaped}")
    };
    format!("file://{prefixed}")
}

/// Convert a `file://` URI back to a path, percent-decoding `%XX`.
/// Non-file URIs return `None`.
pub fn uri_to_path(uri: &str) -> Option<String> {
    let rest = uri.strip_prefix("file://")?;
    let rest = rest.strip_prefix("//").unwrap_or(rest);
    // file://host/path: drop a non-empty, non-localhost host segment.
    let path = if let Some(stripped) = rest.strip_prefix("localhost/") {
        format!("/{stripped}")
    } else if rest.starts_with('/') {
        rest.to_string()
    } else {
        match rest.find('/') {
            Some(idx) => rest[idx..].to_string(),
            None => rest.to_string(),
        }
    };
    Some(percent_decode(&path))
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(hi), Some(lo)) = (hi, lo) {
                out.push(((hi << 4) | lo) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Byte offset of an LSP [`Position`] in `text`, honouring UTF-16
/// code-unit columns. Returns `None` for out-of-range positions
/// (callers drop the edit; never panic).
pub fn position_to_byte_offset(text: &str, pos: &Position) -> Option<usize> {
    // Walk lines directly: offsets are cheap at document scale here.
    let mut cur_line: u32 = 0;
    let mut offset = 0usize;
    let bytes = text.as_bytes();
    while cur_line < pos.line {
        let rel = bytes.iter().skip(offset).position(|&b| b == b'\n')?;
        offset += rel + 1;
        cur_line += 1;
    }
    // Consume `character` UTF-16 units on this line.
    let mut units: u32 = 0;
    let mut idx = offset;
    while units < pos.character {
        let rest = &text[idx..];
        let ch = rest.chars().next()?;
        if ch == '\n' {
            // Column past end of line: clamp to line end.
            return Some(idx);
        }
        units += ch.len_utf16() as u32;
        idx += ch.len_utf8();
    }
    Some(idx)
}

/// LSP [`Position`] for a byte offset (clamps into the last line).
pub fn byte_offset_to_position(text: &str, offset: usize) -> Position {
    let offset = offset.min(text.len());
    let mut line: u32 = 0;
    let mut line_start = 0usize;
    for (idx, ch) in text.char_indices() {
        if idx >= offset {
            break;
        }
        if ch == '\n' {
            line += 1;
            line_start = idx + 1;
        }
    }
    let character: u32 = text[line_start..offset]
        .chars()
        .map(|c| c.len_utf16() as u32)
        .sum();
    Position { line, character }
}

/// End position of `text` (Python `_end_position` parity).
pub fn end_position(text: &str) -> Position {
    byte_offset_to_position(text, text.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uri_round_trip() {
        assert_eq!(path_to_uri("/home/u/a.py"), "file:///home/u/a.py");
        assert_eq!(
            uri_to_path("file:///home/u/a.py").as_deref(),
            Some("/home/u/a.py")
        );
        assert_eq!(
            uri_to_path("file:///home/u/my%20file.py").as_deref(),
            Some("/home/u/my file.py")
        );
        assert_eq!(uri_to_path("untitled:Untitled-1"), None);
    }

    #[test]
    fn utf16_position_math() {
        // "é" is 1 UTF-16 unit, 2 bytes; emoji is 2 units, 4 bytes.
        let text = "aé😀b\nsecond\n";
        let pos = Position {
            line: 0,
            character: 4, // a(1) + é(1) + emoji(2) -> before b
        };
        let off = position_to_byte_offset(text, &pos).unwrap();
        assert_eq!(&text[off..], "b\nsecond\n");
        let pos2 = Position {
            line: 1,
            character: 3,
        };
        let off2 = position_to_byte_offset(text, &pos2).unwrap();
        assert_eq!(&text[off2..], "ond\n");
        let back = byte_offset_to_position(text, off);
        assert_eq!(back, pos);
    }

    #[test]
    fn out_of_range_position_is_none_not_panic() {
        let text = "one\ntwo\n";
        assert_eq!(
            position_to_byte_offset(
                text,
                &Position {
                    line: 9,
                    character: 0
                }
            ),
            None
        );
        // Column past end of line clamps to the newline.
        let off = position_to_byte_offset(
            text,
            &Position {
                line: 0,
                character: 99,
            },
        )
        .unwrap();
        assert_eq!(&text[off..], "\ntwo\n");
    }

    #[test]
    fn end_position_counts_last_line() {
        assert_eq!(
            end_position("ab\ncd"),
            Position {
                line: 1,
                character: 2
            }
        );
        assert_eq!(
            end_position(""),
            Position {
                line: 0,
                character: 0
            }
        );
    }
}
