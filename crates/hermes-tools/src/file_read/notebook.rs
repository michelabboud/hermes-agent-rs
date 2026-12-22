//! Jupyter notebook cell extraction, ported from Python
//! `tools/read_extract.py` `_extract_notebook` (source only; cell
//! outputs are A3b). `.ipynb` bytes decode lossily, parse as JSON,
//! and render per-kind numbered cell headings.

use serde_json::Value;

/// Extract plain text from a whole `.ipynb` notebook: one heading
/// per known cell kind with per-kind counters (raw headings carry
/// no number), the cell source with trailing newlines removed, and
/// a blank line after each cell. Errors are model-facing strings
/// for the `read_file` extraction wrapper; `display` is unused
/// until A3b's output truncation hint names the original path.
pub(super) fn extract_notebook(bytes: &[u8], _display: &str) -> Result<String, String> {
    let text = String::from_utf8_lossy(bytes);
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let root: Value =
        serde_json::from_str(text).map_err(|error| format!("Not a valid notebook: {error}"))?;
    let Some(root) = root.as_object() else {
        return Err("Notebook root is not an object".to_string());
    };
    // A v4 `cells` array wins even when empty; otherwise walk the
    // nbformat v3 `worksheets[].cells[]` nesting.
    let mut cells: Vec<&Value> = Vec::new();
    if let Some(v4_cells) = root.get("cells").and_then(Value::as_array) {
        cells.extend(v4_cells.iter());
    } else if let Some(worksheets) = root.get("worksheets").and_then(Value::as_array) {
        for worksheet in worksheets {
            if let Some(worksheet_cells) = worksheet
                .as_object()
                .and_then(|sheet| sheet.get("cells"))
                .and_then(Value::as_array)
            {
                cells.extend(worksheet_cells.iter());
            }
        }
    }
    if cells.is_empty() {
        return Err("Notebook contains no cells".to_string());
    }
    let (mut markdown_count, mut code_count, mut raw_count) = (0usize, 0usize, 0usize);
    let mut lines: Vec<String> = Vec::new();
    for cell in cells {
        let Some(cell) = cell.as_object() else {
            continue;
        };
        let (label, counter) = match cell.get("cell_type").and_then(Value::as_str) {
            Some("markdown") => {
                markdown_count += 1;
                ("Markdown", markdown_count)
            }
            Some("code") => {
                code_count += 1;
                ("Code", code_count)
            }
            Some("raw") => {
                raw_count += 1;
                ("Raw", raw_count)
            }
            _ => continue,
        };
        let suffix = if label == "Raw" {
            String::new()
        } else {
            format!(" {counter}")
        };
        lines.push(format!("# ── {label} cell{suffix} ──"));
        lines.push(
            source_text(cell.get("source"))
                .trim_end_matches('\n')
                .to_string(),
        );
        lines.push(String::new());
    }
    joined(lines, "Notebook contains no readable cells")
}

/// Notebook `source` fields are a string or a list of string
/// fragments (Python `_source_text`); anything else reads empty.
fn source_text(source: Option<&Value>) -> String {
    match source {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts.iter().filter_map(Value::as_str).collect(),
        _ => String::new(),
    }
}

/// Join extracted lines with a single trailing newline; raise the
/// empty error when nothing non-blank was rendered (Python
/// `_joined`).
fn joined(lines: Vec<String>, empty_error: &str) -> Result<String, String> {
    if !lines.iter().any(|line| !line.trim().is_empty()) {
        return Err(empty_error.to_string());
    }
    Ok(format!("{}\n", lines.join("\n").trim_end_matches('\n')))
}

#[cfg(test)]
mod tests {
    use hermes_contracts::{ToolCall, ToolRegistry};
    use serde_json::json;

    use super::*;
    use crate::registry::HermesToolRegistry;

    async fn read_via_handler(
        dir: &tempfile::TempDir,
        name: &str,
        bytes: &[u8],
    ) -> serde_json::Value {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        let registry = HermesToolRegistry::with_base_dir(dir.path());
        registry.register_file_read().unwrap();
        registry
            .dispatch(ToolCall {
                name: "read_file".to_string(),
                arguments: json!({"path": path.to_string_lossy()}),
            })
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn notebook_renders_cell_kinds_and_legacy_worksheets() {
        let v4 = json!({
            "cells": [
                {"cell_type": "markdown", "source": ["# Title\n", "intro\n"]},
                {"cell_type": "code", "source": "x = 1\n"},
                {"cell_type": "code", "source": ["y = 2\n", "z = 3\n\n"]},
                {"cell_type": "raw", "source": "raw text"},
                {"cell_type": "heading", "source": "SHOULD NOT APPEAR"},
                {"cell_type": "markdown", "source": "second md\n"}
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5
        })
        .to_string();
        let dir = tempfile::TempDir::new().unwrap();
        let out = read_via_handler(&dir, "v4.ipynb", v4.as_bytes()).await;
        assert_eq!(out["is_error"], json!(false), "{out}");
        assert_eq!(out["extracted_document"], json!(true));
        assert_eq!(out["file_size"], json!(v4.len()));
        assert_eq!(
            out["content"],
            json!(
                "1|# ── Markdown cell 1 ──\n2|# Title\n3|intro\n4|\n\
                 5|# ── Code cell 1 ──\n6|x = 1\n7|\n\
                 8|# ── Code cell 2 ──\n9|y = 2\n10|z = 3\n11|\n\
                 12|# ── Raw cell ──\n13|raw text\n14|\n\
                 15|# ── Markdown cell 2 ──\n16|second md"
            )
        );

        let v3 = json!({
            "worksheets": [{
                "cells": [
                    {"cell_type": "code", "source": ["print(1)\n"]},
                    {"cell_type": "raw", "source": "v3 raw"},
                    {"cell_type": "markdown", "source": "v3 md\n"}
                ]
            }],
            "nbformat": 3
        })
        .to_string();
        let out = read_via_handler(&dir, "v3.ipynb", v3.as_bytes()).await;
        assert_eq!(out["is_error"], json!(false), "{out}");
        assert_eq!(out["extracted_document"], json!(true));
        assert_eq!(
            out["content"],
            json!(
                "1|# ── Code cell 1 ──\n2|print(1)\n3|\n\
                 4|# ── Raw cell ──\n5|v3 raw\n6|\n\
                 7|# ── Markdown cell 1 ──\n8|v3 md"
            )
        );
    }

    #[tokio::test]
    async fn invalid_notebook_falls_back_to_text() {
        let dir = tempfile::TempDir::new().unwrap();
        let out = read_via_handler(&dir, "bad.ipynb", b"{not json\nline2\n").await;
        assert_eq!(out["is_error"], json!(false), "{out}");
        assert_ne!(out["extracted_document"], json!(true));
        assert_eq!(out["total_lines"], json!(2));
        assert_eq!(out["content"], json!("1|{not json\n2|line2"));
    }

    #[test]
    fn notebook_error_messages_match_upstream() {
        assert_eq!(
            extract_notebook(b"[1, 2]", "x.ipynb").unwrap_err(),
            "Notebook root is not an object"
        );
        assert_eq!(
            extract_notebook(br#"{"cells": []}"#, "x.ipynb").unwrap_err(),
            "Notebook contains no cells"
        );
        // An empty v4 `cells` array wins over legacy worksheets.
        assert_eq!(
            extract_notebook(
                br#"{"cells": [], "worksheets": [{"cells": [{"cell_type": "code", "source": "x"}]}]}"#,
                "x.ipynb"
            )
            .unwrap_err(),
            "Notebook contains no cells"
        );
        assert_eq!(
            extract_notebook(
                br#"{"cells": [{"cell_type": "heading", "source": "x"}]}"#,
                "x.ipynb"
            )
            .unwrap_err(),
            "Notebook contains no readable cells"
        );
        let parse_error = extract_notebook(b"{nope", "x.ipynb").unwrap_err();
        assert!(
            parse_error.starts_with("Not a valid notebook: "),
            "{parse_error}"
        );
    }

    #[test]
    fn notebook_strips_bom() {
        let mut bytes = vec![0xef, 0xbb, 0xbf];
        bytes.extend_from_slice(br#"{"cells": [{"cell_type": "code", "source": "x = 1"}]}"#);
        assert_eq!(
            extract_notebook(&bytes, "x.ipynb").unwrap(),
            "# ── Code cell 1 ──\nx = 1\n"
        );
    }
}
