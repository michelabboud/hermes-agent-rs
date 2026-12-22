//! OOXML package reading and Word/Excel text extraction, ported
//! from Python `tools/read_extract.py` (`_open_zip`, `_zip_xml`,
//! `_extract_docx`, `_extract_xlsx`, `_joined`). Packages are opened
//! from memory and never unpacked to disk; every inflated part
//! counts against one shared byte budget.

use std::collections::HashMap;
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
/// SpreadsheetML main namespace. Parts match namespaces by URI,
/// never by prefix.
const S_NS: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
/// Office document relationships namespace (the `r:id` attribute).
const R_NS: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
/// Package relationships namespace (`xl/_rels/workbook.xml.rels`).
const PKG_REL_NS: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
/// Optional shared-strings part.
const SHARED_STRINGS_PART: &str = "xl/sharedStrings.xml";
/// Optional workbook relationships part.
const WORKBOOK_RELS_PART: &str = "xl/_rels/workbook.xml.rels";
/// The one required part for Excel extraction.
const WORKBOOK_PART: &str = "xl/workbook.xml";
/// Row elements kept per sheet (Python `_MAX_XLSX_ROWS_PER_SHEET`).
const MAX_XLSX_ROWS: usize = 5000;
/// Columns kept per sheet, A through IV (Python `_MAX_XLSX_COLS`).
const MAX_XLSX_COLS: usize = 256;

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
    joined(
        paragraph_lines(&document),
        "DOCX contains no extractable text",
    )
}

/// Extract plain text from a whole XLSX package. Visible sheets
/// render in workbook order as a heading, tab-separated rows and a
/// blank line; hidden, missing and malformed sheets are skipped.
/// Optional parts (shared strings, workbook relationships) fall
/// back to empty when absent or malformed, while the shared budget
/// and a malformed required `xl/workbook.xml` stay fatal (Python
/// `_extract_xlsx`). Errors are model-facing strings for the
/// `read_file` error wrapper.
pub(super) fn extract_xlsx(bytes: &[u8]) -> Result<String, String> {
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(bytes))
        .map_err(|error| format!("Not a valid XLSX: {error}"))?;
    if archive.len() > MAX_PARTS {
        return Err(format!(
            "XLSX package has {} entries, over the {}-entry limit",
            group_thousands(archive.len() as u64),
            group_thousands(MAX_PARTS as u64)
        ));
    }
    let mut remaining = MAX_DOCUMENT_BYTES;
    let shared = shared_strings(&mut archive, &mut remaining)?;
    let rels = workbook_rels(&mut archive, &mut remaining)?;
    let workbook_xml = read_part(&mut archive, WORKBOOK_PART, &mut remaining)?
        .ok_or_else(|| format!("Missing {WORKBOOK_PART}"))?;
    let workbook = parse_xml(&workbook_xml, WORKBOOK_PART)?;

    let mut out: Vec<String> = Vec::new();
    for sheet in workbook.descendants().filter(|node| is_s(*node, "sheet")) {
        if matches!(plain_attr(sheet, "state"), Some("hidden" | "veryHidden")) {
            continue;
        }
        let rid = sheet.attribute((R_NS, "id")).unwrap_or_default();
        let Some(rel) = rels.get(rid) else {
            continue;
        };
        if rel.external {
            continue;
        }
        let Some(part) = normalize_sheet_part(&rel.target) else {
            continue;
        };
        let xml = match read_part(&mut archive, &part, &mut remaining) {
            Ok(Some(xml)) => xml,
            Ok(None) => continue,
            Err(error) if is_invalid_utf8_error(&error) => continue,
            Err(error) => return Err(error),
        };
        let document = match parse_xml(&xml, &part) {
            Ok(document) => document,
            Err(_) => continue,
        };
        let rows = sheet_rows(&document, &shared);
        out.push(format!(
            "# ── Sheet: {} ──",
            plain_attr(sheet, "name").unwrap_or("Sheet")
        ));
        if rows.is_empty() {
            out.push("(empty)".to_string());
        } else {
            out.extend(rows.iter().map(|row| row.join("\t")));
        }
        out.push(String::new());
    }
    joined(out, "XLSX has no visible sheets with content")
}

/// One workbook relationship: its target plus whether the package
/// marked it external (external targets are never followed).
struct WorkbookRel {
    target: String,
    external: bool,
}

/// Shared strings from the optional part, in document order. Absent
/// or malformed XML yields no strings (upstream fallback); budget
/// and corrupt-entry failures stay fatal.
fn shared_strings(
    archive: &mut zip::ZipArchive<std::io::Cursor<&[u8]>>,
    remaining: &mut usize,
) -> Result<Vec<String>, String> {
    let Some(xml) = optional_part_text(archive, SHARED_STRINGS_PART, remaining)? else {
        return Ok(Vec::new());
    };
    match parse_xml(&xml, SHARED_STRINGS_PART) {
        Ok(document) => Ok(document
            .descendants()
            .filter(|node| is_s(*node, "si"))
            .map(xlsx_string_text)
            .collect()),
        Err(_) => Ok(Vec::new()),
    }
}

/// Workbook relationships by `Id` from the optional rels part.
/// Absent or malformed XML yields no relationships (upstream
/// fallback); budget and corrupt-entry failures stay fatal.
fn workbook_rels(
    archive: &mut zip::ZipArchive<std::io::Cursor<&[u8]>>,
    remaining: &mut usize,
) -> Result<HashMap<String, WorkbookRel>, String> {
    let Some(xml) = optional_part_text(archive, WORKBOOK_RELS_PART, remaining)? else {
        return Ok(HashMap::new());
    };
    let document = match parse_xml(&xml, WORKBOOK_RELS_PART) {
        Ok(document) => document,
        Err(_) => return Ok(HashMap::new()),
    };
    let mut rels = HashMap::new();
    for rel in document
        .descendants()
        .filter(|node| in_ns(*node, PKG_REL_NS, "Relationship"))
    {
        let Some(id) = plain_attr(rel, "Id").filter(|id| !id.is_empty()) else {
            continue;
        };
        rels.insert(
            id.to_string(),
            WorkbookRel {
                target: plain_attr(rel, "Target").unwrap_or_default().to_string(),
                external: plain_attr(rel, "TargetMode")
                    .is_some_and(|mode| mode.eq_ignore_ascii_case("external")),
            },
        );
    }
    Ok(rels)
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
    in_ns(node, W_NS, local_name)
}

/// True when `node` is a SpreadsheetML element with this local
/// name (matched by namespace URI, not prefix).
fn is_s(node: Node<'_, '_>, local_name: &str) -> bool {
    in_ns(node, S_NS, local_name)
}

/// True when `node` is an element in namespace `ns` with this
/// local name (matched by namespace URI, not prefix).
fn in_ns(node: Node<'_, '_>, ns: &str, local_name: &str) -> bool {
    if !node.is_element() {
        return false;
    }
    let tag = node.tag_name();
    tag.namespace() == Some(ns) && tag.name() == local_name
}

/// Join lines with one trailing newline; empty extractions fail
/// with `empty_error` (Python `_joined`).
fn joined(lines: Vec<String>, empty_error: &str) -> Result<String, String> {
    if !lines.iter().any(|line| !line.trim().is_empty()) {
        return Err(empty_error.to_string());
    }
    Ok(format!("{}\n", lines.join("\n").trim_end_matches('\n')))
}

/// Rows of one worksheet (Python `_sheet_rows`): at most
/// `MAX_XLSX_ROWS` row elements, cells placed by reference (or the
/// next column when no reference is given) up to `MAX_XLSX_COLS`
/// columns, gaps kept empty, trailing all-blank rows removed. As
/// upstream, cells are every `c` descendant of the row element.
fn sheet_rows(document: &Document<'_>, shared: &[String]) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    for row in document
        .descendants()
        .filter(|node| is_s(*node, "row"))
        .take(MAX_XLSX_ROWS)
    {
        let mut cells: HashMap<usize, String> = HashMap::new();
        let mut max_col: i64 = -1;
        for cell in row.descendants().filter(|node| is_s(*node, "c")) {
            let col = match plain_attr(cell, "r") {
                Some(reference) if !reference.is_empty() => col_index(reference),
                _ => usize::try_from(max_col + 1).unwrap_or(usize::MAX),
            };
            if col < MAX_XLSX_COLS {
                cells.insert(col, cell_value(cell, shared));
                max_col = max_col.max(col as i64);
            }
        }
        let row_cells = if max_col < 0 {
            Vec::new()
        } else {
            (0..=usize::try_from(max_col).unwrap_or_default())
                .map(|index| cells.get(&index).cloned().unwrap_or_default())
                .collect()
        };
        rows.push(row_cells);
    }
    while rows
        .last()
        .is_some_and(|row| !row.iter().any(|value| !value.trim().is_empty()))
    {
        rows.pop();
    }
    rows
}

/// Text of one cell (Python `_cell_value`): `v` is the cached text,
/// formulas included. Shared-string and inline-string cells resolve
/// through the string tables; booleans render as `TRUE`/`FALSE`;
/// errors keep `v` or fall back to `#ERROR`.
fn cell_value(cell: Node<'_, '_>, shared: &[String]) -> String {
    let value = cell
        .children()
        .find(|child| is_s(*child, "v"))
        .and_then(|value| value.text())
        .unwrap_or_default();
    match plain_attr(cell, "t").unwrap_or_default() {
        "s" => value
            .trim()
            .parse::<i64>()
            .ok()
            .and_then(|index| usize::try_from(index).ok())
            .and_then(|index| shared.get(index))
            .cloned()
            .unwrap_or_default(),
        "inlineStr" => cell
            .children()
            .find(|child| is_s(*child, "is"))
            .map(xlsx_string_text)
            .unwrap_or_default(),
        "b" => {
            if matches!(value.trim(), "1" | "true" | "TRUE") {
                "TRUE".to_string()
            } else {
                "FALSE".to_string()
            }
        }
        "e" => {
            if value.is_empty() {
                "#ERROR".to_string()
            } else {
                value.to_string()
            }
        }
        _ => value.to_string(),
    }
}

/// Base text of an `si`/`is` (Python `_xlsx_string_text`): direct
/// `t` children and the `t` of direct `r` runs only. Phonetic runs
/// (`rPh`) are siblings of those children, so they never contribute.
fn xlsx_string_text(item: Node<'_, '_>) -> String {
    let mut text = String::new();
    for child in item.children() {
        if is_s(child, "t") {
            text.push_str(child.text().unwrap_or_default());
        } else if is_s(child, "r")
            && let Some(run_text) = child.children().find(|node| is_s(*node, "t"))
        {
            text.push_str(run_text.text().unwrap_or_default());
        }
    }
    text
}

/// 0-based column of a cell reference: `A1` -> 0, `AB7` -> 27
/// (bijective base-26 over the leading letters, Python
/// `_col_index`). Saturating so over-cap references simply fall
/// outside `MAX_XLSX_COLS` instead of overflowing.
fn col_index(reference: &str) -> usize {
    let mut idx: u32 = 0;
    for ch in reference.chars().take_while(|ch| ch.is_alphabetic()) {
        let upper = ch.to_uppercase().next().unwrap_or(ch);
        let value = (upper as u32).saturating_sub(u32::from('A') - 1);
        idx = idx.saturating_mul(26).saturating_add(value);
    }
    usize::try_from(idx.saturating_sub(1)).unwrap_or(usize::MAX)
}

/// Normalize a worksheet relationship target to a package part
/// name under `xl/` (Python: strip leading `/`, prefix `xl/`
/// unless already `xl/`-prefixed, then `posixpath.normpath`).
/// `None` when normalization leaves `xl/`; the caller also
/// rejects relationships marked external.
fn normalize_sheet_part(target: &str) -> Option<String> {
    let stripped = target.trim_start_matches('/');
    let joined = if stripped.starts_with("xl/") {
        stripped.to_string()
    } else {
        format!("xl/{stripped}")
    };
    let mut parts: Vec<&str> = Vec::new();
    for segment in joined.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                if parts.last().is_some_and(|last| *last != "..") {
                    parts.pop();
                } else {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    let normalized = parts.join("/");
    (normalized == "xl" || normalized.starts_with("xl/")).then_some(normalized)
}

/// Read an optional part's text: absent and invalid-UTF-8 parts
/// read as `None` (the malformed-XML fallback happens at the
/// parse site, mirroring upstream `_zip_xml(optional=True)`);
/// budget and corrupt-entry failures from `read_part` propagate.
fn optional_part_text(
    archive: &mut zip::ZipArchive<std::io::Cursor<&[u8]>>,
    name: &str,
    remaining: &mut usize,
) -> Result<Option<String>, String> {
    match read_part(archive, name, remaining) {
        Ok(part) => Ok(part),
        Err(error) if is_invalid_utf8_error(&error) => Ok(None),
        Err(error) => Err(error),
    }
}

/// True for `read_part`'s invalid-UTF-8 failures (its other
/// failures are budget or corrupt-entry errors, which stay fatal).
fn is_invalid_utf8_error(error: &str) -> bool {
    error.starts_with("Invalid UTF-8 in ")
}

/// Value of the no-namespace attribute `local_name`, if present
/// (attributes match by local name only when unqualified).
fn plain_attr<'a>(node: Node<'a, '_>, local_name: &str) -> Option<&'a str> {
    node.attributes()
        .find(|attr| attr.namespace().is_none() && attr.name() == local_name)
        .map(|attr| attr.value())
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

    fn zip_package(entries: &[(&str, &[u8])]) -> Vec<u8> {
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
        let package = zip_package(&[("word/document.xml", document_xml.as_bytes())]);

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
        let package = zip_package(&[("word/document.xml", document_xml.as_bytes())]);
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
        let package = zip_package(&[("word/document.xml", document_xml.as_bytes())]);
        let error = extract_docx(&package).unwrap_err();
        assert!(error.contains("word/document.xml"), "{error}");
        assert!(error.contains("limit"), "{error}");
    }

    #[tokio::test]
    async fn xlsx_visible_sheets_keep_sparse_columns() {
        let shared_strings = r#"<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="3" uniqueCount="3">
  <si><t>Alpha</t></si>
  <si><r><t>Beta</t></r><rPh sb="0" eb="1"><t>PHONETIC</t></rPh></si>
  <si><r><t>shared-</t></r><r><t>joined</t></r></si>
</sst>"#;
        let workbook = r#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="Data" sheetId="1" r:id="rId1"/>
    <sheet name="Secret" sheetId="2" state="hidden" r:id="rId2"/>
  </sheets>
</workbook>"#;
        let rels = r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>
</Relationships>"#;
        let sheet1 = r#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1">
      <c r="A1" t="s"><v>0</v></c>
      <c r="C1" t="s"><v>1</v></c>
      <c r="D1" t="inlineStr"><is><t>Inline</t></is></c>
      <c r="E1" t="str"><f>CONCAT(A1,C1)</f><v>cached-value</v></c>
      <c r="F1" t="b"><v>1</v></c>
      <c r="G1" t="e"><v>#DIV/0!</v></c>
      <c r="H1" t="e"><f>1/0</f></c>
    </row>
    <row r="2">
      <c t="s"><v>2</v></c>
      <c t="b"><v>0</v></c>
      <c r="D2" t="s"><v>99</v></c>
    </row>
  </sheetData>
</worksheet>"#;
        let sheet2 = r#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1"><c r="A1" t="inlineStr"><is><t>HIDDEN_TEXT</t></is></c></row>
  </sheetData>
</worksheet>"#;
        let package = zip_package(&[
            ("xl/sharedStrings.xml", shared_strings.as_bytes()),
            ("xl/_rels/workbook.xml.rels", rels.as_bytes()),
            ("xl/workbook.xml", workbook.as_bytes()),
            ("xl/worksheets/sheet1.xml", sheet1.as_bytes()),
            ("xl/worksheets/sheet2.xml", sheet2.as_bytes()),
        ]);

        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("report.xlsx");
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
        let content = out["content"].as_str().unwrap();
        assert!(content.contains("# ── Sheet: Data ──"), "{content}");
        assert!(
            content.contains("Alpha\t\tBeta\tInline\tcached-value\tTRUE\t#DIV/0!\t#ERROR"),
            "{content}"
        );
        assert!(content.contains("shared-joined\tFALSE"), "{content}");
        assert!(!content.contains("PHONETIC"), "{content}");
        assert!(!content.contains("HIDDEN_TEXT"), "{content}");
        assert!(!content.contains("Secret"), "{content}");
    }

    #[tokio::test]
    async fn xlsx_clamps_rows_and_columns() {
        let mut sheet = String::from(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>"#,
        );
        sheet.push_str(
            r#"<row r="1"><c r="A1" t="inlineStr"><is><t>first</t></is></c><c r="IW1" t="inlineStr"><is><t>IW_MARKER</t></is></c></row>"#,
        );
        for row in 2..=5001 {
            if row == 5001 {
                sheet.push_str(
                    r#"<row r="5001"><c r="A5001" t="inlineStr"><is><t>ROW5001_MARKER</t></is></c></row>"#,
                );
            } else {
                sheet.push_str(&format!(r#"<row r="{row}"/>"#));
            }
        }
        sheet.push_str("</sheetData></worksheet>");
        let workbook = r#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets><sheet name="Clamp" sheetId="1" r:id="rId1"/></sheets>
</workbook>"#;
        let rels = r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
</Relationships>"#;
        let package = zip_package(&[
            ("xl/_rels/workbook.xml.rels", rels.as_bytes()),
            ("xl/workbook.xml", workbook.as_bytes()),
            ("xl/worksheets/sheet1.xml", sheet.as_bytes()),
        ]);

        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("clamp.xlsx");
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
        let content = out["content"].as_str().unwrap();
        assert!(!content.contains("IW_MARKER"), "{content}");
        assert!(!content.contains("ROW5001_MARKER"), "{content}");
        assert_eq!(content, "1|# ── Sheet: Clamp ──\n2|first");
    }
}
