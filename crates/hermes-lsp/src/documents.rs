//! Version-tagged document store with full/incremental sync support.
//!
//! Semantics sampled from Python `agent/lsp/client.py`: `didOpen`
//! starts a document at version 0 (re-open sends a change), each
//! `didChange` bumps the version *before* any awaited send so
//! versionless pushes arriving mid-send still tag fresh, and the
//! tracked set is LRU-capped (`MAX_TRACKED_FILES = 64`) with eviction
//! behaving as `didClose`.

use std::collections::{HashMap, VecDeque};

use crate::types::{
    DocumentSymbol, Range, TextDocumentContentChangeEvent, TextDocumentItem,
    position_to_byte_offset, symbol_kind,
};

/// Maximum tracked documents before LRU eviction (Python parity).
pub const MAX_TRACKED_FILES: usize = 64;

/// One tracked document.
#[derive(Debug, Clone, PartialEq)]
pub struct Document {
    /// Document URI.
    pub uri: String,
    /// Language identifier from `didOpen`.
    pub language_id: String,
    /// Current version (freshness token).
    pub version: i32,
    /// Current text.
    pub text: String,
}

impl From<&TextDocumentItem> for Document {
    fn from(item: &TextDocumentItem) -> Self {
        Self {
            uri: item.uri.clone(),
            language_id: item.language_id.clone(),
            version: item.version,
            text: item.text.clone(),
        }
    }
}

impl From<&Document> for TextDocumentItem {
    fn from(doc: &Document) -> Self {
        Self {
            uri: doc.uri.clone(),
            language_id: doc.language_id.clone(),
            version: doc.version,
            text: doc.text.clone(),
        }
    }
}

/// Why a document operation was refused. Operations never panic.
#[derive(Debug, Clone, PartialEq)]
pub enum DocumentError {
    /// `didChange` for a URI that is not open.
    NotOpen(String),
    /// Change version is older than the tracked version (stale drop).
    StaleVersion {
        /// URI.
        uri: String,
        /// Version carried by the change.
        got: i32,
        /// Currently tracked version.
        current: i32,
    },
    /// Incremental range does not resolve inside the document.
    BadRange(String),
}

/// Versioned store of open documents.
#[derive(Debug, Default)]
pub struct DocumentStore {
    docs: HashMap<String, Document>,
    order: VecDeque<String>,
}

impl DocumentStore {
    /// Empty store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of tracked documents.
    pub fn len(&self) -> usize {
        self.docs.len()
    }

    /// Whether the store is empty.
    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    /// Look up a document by URI.
    pub fn get(&self, uri: &str) -> Option<&Document> {
        self.docs.get(uri)
    }

    /// All tracked documents as backend `didOpen` items (replay set).
    pub fn items(&self) -> Vec<TextDocumentItem> {
        self.order
            .iter()
            .filter_map(|uri| self.docs.get(uri))
            .map(TextDocumentItem::from)
            .collect()
    }

    fn touch(&mut self, uri: &str) {
        self.order.retain(|u| u != uri);
        self.order.push_back(uri.to_string());
    }

    /// `textDocument/didOpen`. Re-opening an open URI replaces it and
    /// continues at the supplied version (callers send a change).
    /// Returns the evicted URI when the LRU cap forced an eviction.
    pub fn open(&mut self, item: TextDocumentItem) -> Option<String> {
        let uri = item.uri.clone();
        let is_new = !self.docs.contains_key(&uri);
        self.docs.insert(uri.clone(), Document::from(&item));
        self.touch(&uri);
        if is_new && self.docs.len() > MAX_TRACKED_FILES {
            let evicted = self.order.pop_front()?;
            self.docs.remove(&evicted);
            return Some(evicted);
        }
        None
    }

    /// `textDocument/didChange`: apply events in order. The version is
    /// bumped before events are applied (mid-send freshness parity);
    /// a versionless change increments by one. Stale versions drop.
    pub fn change(
        &mut self,
        uri: &str,
        version: Option<i32>,
        events: &[TextDocumentContentChangeEvent],
    ) -> Result<i32, DocumentError> {
        let doc = self
            .docs
            .get_mut(uri)
            .ok_or_else(|| DocumentError::NotOpen(uri.to_string()))?;
        if let Some(v) = version {
            if v < doc.version {
                return Err(DocumentError::StaleVersion {
                    uri: uri.to_string(),
                    got: v,
                    current: doc.version,
                });
            }
            doc.version = v;
        } else {
            doc.version += 1;
        }
        let new_version = doc.version;
        let mut text = std::mem::take(&mut doc.text);
        for event in events {
            text = apply_change(&text, event)
                .map_err(|e| DocumentError::BadRange(format!("{uri}: {e}")))?;
        }
        doc.text = text;
        self.touch(uri);
        Ok(new_version)
    }

    /// `textDocument/didClose`: remove and return the document.
    pub fn close(&mut self, uri: &str) -> Option<Document> {
        self.order.retain(|u| u != uri);
        self.docs.remove(uri)
    }

    /// `textDocument/didSave`: no local state change.
    pub fn save(&self, uri: &str) -> bool {
        self.docs.contains_key(uri)
    }
}

/// Apply one content-change event. Range-less events replace the whole
/// document; ranged events splice in UTF-16 positions.
pub fn apply_change(text: &str, event: &TextDocumentContentChangeEvent) -> Result<String, String> {
    let Some(range) = event.range else {
        return Ok(event.text.clone());
    };
    let start = position_to_byte_offset(text, &range.start)
        .ok_or_else(|| format!("start position out of range: {:?}", range.start))?;
    let end = position_to_byte_offset(text, &range.end)
        .ok_or_else(|| format!("end position out of range: {:?}", range.end))?;
    if end < start {
        return Err(format!("range end before start: {range:?}"));
    }
    let mut out = String::with_capacity(text.len() - (end - start) + event.text.len());
    out.push_str(&text[..start]);
    out.push_str(&event.text);
    out.push_str(&text[end..]);
    Ok(out)
}

/// Local `documentSymbol` subset: line-oriented declaration scan for
/// the common `fn`/`def`/`class`/`function`/`func`/`struct`/`enum`/
/// `trait`/`interface`/`const`/`type` declarations across Rust,
/// Python, JS/TS and Go sources. This is a labelled heuristic cache,
/// not a parser: ranges cover the declaration line only and nesting
/// is not computed. It exists so the front surface can answer
/// hover-free symbol queries without awaiting the language server.
pub fn local_document_symbols(doc: &Document) -> Vec<DocumentSymbol> {
    let mut symbols = Vec::new();
    for (idx, raw) in doc.text.lines().enumerate() {
        let line = idx as u32;
        let mut rest = raw.trim_start();
        // Strip common visibility / async prefixes.
        for prefix in [
            "pub ",
            "pub(crate) ",
            "public ",
            "export ",
            "async ",
            "static ",
        ] {
            if let Some(stripped) = rest.strip_prefix(prefix) {
                rest = stripped.trim_start();
            }
        }
        let Some((kind, name)) = parse_declaration(rest) else {
            continue;
        };
        if name.is_empty()
            || !name
                .chars()
                .next()
                .is_some_and(|c| c.is_alphabetic() || c == '_')
        {
            continue;
        }
        let name_start = raw.find(name).unwrap_or(0) as u32;
        // Names are ASCII identifiers by construction below, so the
        // byte offset equals the UTF-16 offset for the selection range.
        let name_len = name.chars().count() as u32;
        symbols.push(DocumentSymbol {
            name: name.to_string(),
            kind,
            range: Range::line(line, 0, raw.chars().count() as u32),
            selection_range: Range::line(line, name_start, name_start + name_len),
            children: Vec::new(),
        });
    }
    symbols
}

fn parse_declaration(rest: &str) -> Option<(u8, &str)> {
    // (keyword, kind) pairs, longest first so `class` wins over `c…`.
    const KEYWORDS: &[(&str, u8)] = &[
        ("function", symbol_kind::FUNCTION),
        ("interface", symbol_kind::INTERFACE),
        ("struct", symbol_kind::STRUCT),
        ("trait", symbol_kind::INTERFACE),
        ("class", symbol_kind::CLASS),
        ("enum", symbol_kind::ENUM),
        ("const", symbol_kind::CONSTANT),
        ("type", symbol_kind::FUNCTION),
        ("func", symbol_kind::FUNCTION),
        ("def", symbol_kind::FUNCTION),
        ("fn", symbol_kind::FUNCTION),
    ];
    for (kw, kind) in KEYWORDS {
        if let Some(after) = rest.strip_prefix(kw)
            && after.starts_with(|c: char| c.is_whitespace())
        {
            let name = after.trim_start();
            let end = name
                .find(|c: char| !(c.is_alphanumeric() || c == '_'))
                .unwrap_or(name.len());
            if end > 0 {
                return Some((*kind, &name[..end]));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Position, Range};

    fn item(uri: &str, version: i32, text: &str) -> TextDocumentItem {
        TextDocumentItem {
            uri: uri.to_string(),
            language_id: "rust".to_string(),
            version,
            text: text.to_string(),
        }
    }

    #[test]
    fn open_change_close_versioning() {
        let mut store = DocumentStore::new();
        store.open(item("file:///a.rs", 0, "fn main() {}\n"));
        let ev = TextDocumentContentChangeEvent {
            range: None,
            range_length: None,
            text: "fn other() {}\n".to_string(),
        };
        let v = store.change("file:///a.rs", Some(1), &[ev]).unwrap();
        assert_eq!(v, 1);
        assert_eq!(store.get("file:///a.rs").unwrap().text, "fn other() {}\n");
        // Versionless bumps by one.
        let ev = TextDocumentContentChangeEvent {
            range: None,
            range_length: None,
            text: "fn third() {}\n".to_string(),
        };
        assert_eq!(store.change("file:///a.rs", None, &[ev]).unwrap(), 2);
        let closed = store.close("file:///a.rs").expect("doc present");
        assert_eq!(closed.version, 2);
        assert!(store.is_empty());
        assert!(store.close("file:///a.rs").is_none());
    }

    #[test]
    fn stale_change_is_dropped() {
        let mut store = DocumentStore::new();
        store.open(item("file:///a.rs", 5, "fn main() {}\n"));
        let ev = TextDocumentContentChangeEvent {
            range: None,
            range_length: None,
            text: "fn stale() {}\n".to_string(),
        };
        let err = store.change("file:///a.rs", Some(3), &[ev]).unwrap_err();
        assert!(matches!(err, DocumentError::StaleVersion { .. }));
        assert_eq!(store.get("file:///a.rs").unwrap().text, "fn main() {}\n");
        assert_eq!(store.get("file:///a.rs").unwrap().version, 5);
    }

    #[test]
    fn change_on_unopened_uri_errors_without_panic() {
        let mut store = DocumentStore::new();
        let ev = TextDocumentContentChangeEvent {
            range: None,
            range_length: None,
            text: "x".to_string(),
        };
        assert!(matches!(
            store.change("file:///nope.rs", Some(1), &[ev]),
            Err(DocumentError::NotOpen(_))
        ));
    }

    #[test]
    fn incremental_edit_uses_utf16_positions() {
        let mut store = DocumentStore::new();
        store.open(item("file:///a.txt", 0, "aé😀b\n"));
        let ev = TextDocumentContentChangeEvent {
            range: Some(Range {
                start: Position {
                    line: 0,
                    character: 4,
                },
                end: Position {
                    line: 0,
                    character: 5,
                },
            }),
            range_length: Some(1),
            text: "Z".to_string(),
        };
        store.change("file:///a.txt", Some(1), &[ev]).unwrap();
        assert_eq!(store.get("file:///a.txt").unwrap().text, "aé😀Z\n");
    }

    #[test]
    fn lru_cap_evicts_oldest() {
        let mut store = DocumentStore::new();
        let mut last_evicted = None;
        for i in 0..(MAX_TRACKED_FILES + 2) {
            last_evicted = store.open(item(&format!("file:///f{i}.rs"), 0, "fn x() {}\n"));
        }
        assert_eq!(store.len(), MAX_TRACKED_FILES);
        assert!(last_evicted.is_some());
        assert!(store.get("file:///f0.rs").is_none());
        assert!(store.get("file:///f1.rs").is_none());
        assert!(store.get("file:///f2.rs").is_some());
    }

    #[test]
    fn local_symbols_cover_rust_and_python_declarations() {
        let doc = Document {
            uri: "file:///a.rs".to_string(),
            language_id: "rust".to_string(),
            version: 0,
            text: "pub fn compute() {}\nstruct Point { x: i32 }\ndef helper():\nclass Widget:\nconst MAX: usize = 3;\nlet ignored = 1;\n".to_string(),
        };
        let syms = local_document_symbols(&doc);
        let names: Vec<&str> = syms.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["compute", "Point", "helper", "Widget", "MAX"]);
        assert_eq!(syms[0].kind, symbol_kind::FUNCTION);
        assert_eq!(syms[1].kind, symbol_kind::STRUCT);
        assert_eq!(syms[3].kind, symbol_kind::CLASS);
        assert_eq!(syms[4].kind, symbol_kind::CONSTANT);
        assert_eq!(syms[0].selection_range.start.line, 0);
    }

    #[test]
    fn local_symbols_empty_for_plain_text() {
        let doc = Document {
            uri: "file:///a.txt".to_string(),
            language_id: "plaintext".to_string(),
            version: 0,
            text: "just some prose\nwith lines\n".to_string(),
        };
        assert!(local_document_symbols(&doc).is_empty());
    }
}
