//! OOXML package reading and Word text extraction, ported from
//! Python `tools/read_extract.py` (`_open_zip`, `_zip_xml`,
//! `_extract_docx`, `_joined`). Packages are opened from memory and
//! never unpacked to disk; every inflated part counts against one
//! shared byte budget.

use std::io::Read as _;

use roxmltree::{Document, Node, ParsingOptions};

use super::{MAX_DOCUMENT_BYTES, group_thousands};

/// Most package entries admitted (the budget is on inflated XML, but
/// the entry table itself stays bounded too).
const MAX_PARTS: usize = 4096;
/// Per-document XML node cap (roxmltree `nodes_limit`).
const MAX_XML_NODES: u32 = 500_000;
/// WordprocessingML main namespace. Parts match namespaces by URI,
/// never by prefix.
const W_NS: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
/// The one required part for Word extraction.
const DOCUMENT_PART: &str = "word/document.xml";

/// Extract plain text from a whole DOCX package. Paragraphs join
/// `w:t` text, tabs and breaks in traversal order with ruby (`w:rt`)
/// guides skipped; breaks split lines. Errors are model-facing
/// strings for the `read_file` error wrapper.
pub(super) fn extract_docx(bytes: &[u8]) -> Result<String, String> {
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(bytes))
        .map_err(|error| format!("Not a valid DOCX: {error}"))?;
    if archive.len() > MAX_PARTS {
        return Err(format!(
            "DOCX package has {} entries, over the {}-entry limit",
            group_thousands(archive.len() as u64),
            group_thousands(MAX_PARTS as u64)
        ));
    }
    let mut remaining = MAX_DOCUMENT_BYTES;
    let xml = read_part(&mut archive, DOCUMENT_PART, &mut remaining)?
        .ok_or_else(|| format!("Missing {DOCUMENT_PART}"))?;
    let document = parse_xml(&xml, DOCUMENT_PART)?;
    joined(paragraph_lines(&document))
}

/// Read one package part as UTF-8 text under the shared inflated
/// budget: `Ok(None)` when the part is absent. The declared size is
/// checked against `remaining` before inflating, the read itself is
/// capped at `remaining + 1`, and only actual inflated bytes are
/// debited.
fn read_part(
    archive: &mut zip::ZipArchive<std::io::Cursor<&[u8]>>,
    name: &str,
    remaining: &mut usize,
) -> Result<Option<String>, String> {
    let entry = match archive.by_name(name) {
        Ok(entry) => entry,
        Err(zip::result::ZipError::FileNotFound) => return Ok(None),
        Err(error) => return Err(format!("Failed to open package part {name}: {error}")),
    };
    if entry.size() > *remaining as u64 {
        return Err(expanded_limit_error(name, entry.size()));
    }
    let mut buf = Vec::new();
    entry
        .take((*remaining + 1) as u64)
        .read_to_end(&mut buf)
        .map_err(|error| format!("Failed to read package part {name}: {error}"))?;
    if buf.len() > *remaining {
        return Err(expanded_limit_error(name, buf.len() as u64));
    }
    *remaining -= buf.len();
    String::from_utf8(buf)
        .map(Some)
        .map_err(|_| format!("Invalid UTF-8 in {name}"))
}

fn expanded_limit_error(name: &str, expanded: u64) -> String {
    format!(
        "Package part {name} expands to {} bytes, over the {}-byte limit",
        group_thousands(expanded),
        group_thousands(MAX_DOCUMENT_BYTES as u64)
    )
}

/// Parse one XML part with DTDs prohibited (roxmltree's default) and
/// the node cap applied. Failures name the part and carry only the
/// parser's position message, never part body text.
fn parse_xml<'xml>(xml: &'xml str, name: &str) -> Result<Document<'xml>, String> {
    let options = ParsingOptions {
        nodes_limit: MAX_XML_NODES,
        ..ParsingOptions::default()
    };
    Document::parse_with_options(xml, options).map_err(|error| match &error {
        roxmltree::Error::DtdDetected => {
            format!("Refused XML (entity declarations) in {name}: {error}")
        }
        _ => format!("Malformed XML in {name}: {error}"),
    })
}

/// One output line per break-separated fragment of every `w:p`, in
/// document order (Python `root.iter` includes nested paragraphs
/// too, so a paragraph inside a paragraph contributes twice).
fn paragraph_lines(document: &Document<'_>) -> Vec<String> {
    let mut lines = Vec::new();
    for paragraph in document.descendants().filter(|node| is_w(*node, "p")) {
        let mut text = String::new();
        // Iterative pre-order walk: deeply nested parts must not
        // overflow the call stack, and `w:rt` subtrees (the ruby
        // phonetic guide) are pruned whole.
        let mut stack = vec![paragraph];
        while let Some(node) = stack.pop() {
            if is_w(node, "rt") {
                continue;
            }
            if is_w(node, "t") {
                text.push_str(node.text().unwrap_or_default());
            } else if is_w(node, "tab") {
                text.push('\t');
            } else if is_w(node, "br") || is_w(node, "cr") {
                text.push('\n');
            }
            stack.extend(node.children().rev());
        }
        lines.extend(text.split('\n').map(str::to_string));
    }
    lines
}

/// True when `node` is a WordprocessingML element with this local
/// name (matched by namespace URI, not prefix).
fn is_w(node: Node<'_, '_>, local_name: &str) -> bool {
    if !node.is_element() {
        return false;
    }
    let tag = node.tag_name();
    tag.namespace() == Some(W_NS) && tag.name() == local_name
}

/// Join lines with one trailing newline; empty extractions fail
/// (Python `_joined`).
fn joined(lines: Vec<String>) -> Result<String, String> {
    if !lines.iter().any(|line| !line.trim().is_empty()) {
        return Err("DOCX contains no extractable text".to_string());
    }
    Ok(format!("{}\n", lines.join("\n").trim_end_matches('\n')))
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Write};

    use hermes_contracts::{ToolCall, ToolRegistry};
    use serde_json::json;
    use zip::write::SimpleFileOptions;
    use zip::{CompressionMethod, ZipWriter};

    use super::*;
    use crate::registry::HermesToolRegistry;

    fn docx_package(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut buf = Vec::new();
        {
            let mut writer = ZipWriter::new(Cursor::new(&mut buf));
            let options = SimpleFileOptions::default()
                .compression_method(CompressionMethod::Deflated)
                .compression_level(Some(1));
            for (name, data) in entries {
                writer.start_file(*name, options).unwrap();
                writer.write_all(data).unwrap();
            }
            writer.finish().unwrap();
        }
        buf
    }

    #[tokio::test]
    async fn docx_preserves_runs_and_breaks() {
        let document_xml = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p>
      <w:r><w:t xml:space="preserve">Hello </w:t></w:r>
      <w:r><w:t>world</w:t><w:tab/><w:t>again</w:t><w:br/></w:r>
      <w:r><w:t>second line</w:t></w:r>
      <w:r><w:ruby><w:rt><w:r><w:t>ANNOTATION</w:t></w:r></w:rt><w:rubyBase><w:r><w:t> base</w:t></w:r></w:rubyBase></w:ruby></w:r>
    </w:p>
    <word:p xmlns:word="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <word:r><word:t>New para</word:t></word:r>
    </word:p>
    <x:p xmlns:x="http://example.com/not-word"><x:r><x:t>WRONGNS</x:t></x:r></x:p>
  </w:body>
</w:document>"#;
        let package = docx_package(&[("word/document.xml", document_xml.as_bytes())]);

        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("report.docx");
        std::fs::write(&path, &package).unwrap();
        let registry = HermesToolRegistry::with_base_dir(dir.path());
        registry.register_file_read().unwrap();
        let out = registry
            .dispatch(ToolCall {
                name: "read_file".to_string(),
                arguments: json!({"path": path.to_string_lossy()}),
            })
            .await
            .unwrap();

        assert_eq!(out["is_error"], json!(false), "{out}");
        assert_eq!(out["extracted_document"], json!(true));
        assert_eq!(out["file_size"], json!(package.len()));
        assert_eq!(
            out["content"],
            json!("1|Hello world\tagain\n2|second line base\n3|New para")
        );
    }

    #[test]
    fn document_xml_refuses_dtd() {
        let document_xml = r#"<?xml version="1.0"?>
<!DOCTYPE w:document [ <!ENTITY xxe "boom-secret"> ]>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body><w:p><w:r><w:t>&xxe;</w:t></w:r></w:p></w:body>
</w:document>"#;
        let package = docx_package(&[("word/document.xml", document_xml.as_bytes())]);
        let error = extract_docx(&package).unwrap_err();
        assert!(error.contains("word/document.xml"), "{error}");
        assert!(error.contains("Refused XML"), "{error}");
        assert!(!error.contains("boom-secret"), "{error}");
    }

    #[test]
    fn package_rejects_expanded_limit() {
        let filler = "a".repeat(MAX_DOCUMENT_BYTES + 1);
        let document_xml = format!(
            r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>{filler}</w:t></w:r></w:p></w:body></w:document>"#
        );
        let package = docx_package(&[("word/document.xml", document_xml.as_bytes())]);
        let error = extract_docx(&package).unwrap_err();
        assert!(error.contains("word/document.xml"), "{error}");
        assert!(error.contains("limit"), "{error}");
    }
}
