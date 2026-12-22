//! Jupyter notebook cell extraction, ported from Python
//! `tools/read_extract.py` `_extract_notebook`, including
//! `_notebook_outputs` (cell outputs are A3b). `.ipynb` bytes
//! decode lossily, parse as JSON, and render per-kind numbered
//! cell headings plus compact code-cell outputs.

use serde_json::{Map, Value};

/// Per-code-cell output cap in Unicode characters (Python
/// `_MAX_OUTPUT_CHARS`), so one runaway training log cannot
/// flood the extraction.
const MAX_OUTPUT_CHARS: usize = 20_000;
/// Jupyter widget mimebundle key; widgets render as an omission.
const WIDGET_MIME: &str = "application/vnd.jupyter.widget-view+json";
/// nbformat v3 stores mime data flat on the output dict under
/// these keys (Python `_V3_MIME_KEYS`).
const V3_MIME_KEYS: [(&str, &str); 4] = [
    ("png", "image/png"),
    ("jpeg", "image/jpeg"),
    ("svg", "image/svg+xml"),
    ("html", "text/html"),
];

/// Extract plain text from a whole `.ipynb` notebook: one heading
/// per known cell kind with per-kind counters (raw headings carry
/// no number), the cell source with trailing newlines removed, a
/// blank line after each cell, and for code cells with output an
/// `# ── Output (cell {n}) ──` block. Errors are model-facing
/// strings for the `read_file` extraction wrapper; `display`
/// names the original file in the output truncation hint.
pub(super) fn extract_notebook(bytes: &[u8], display: &str) -> Result<String, String> {
    let text = String::from_utf8_lossy(bytes);
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let root: Value =
        serde_json::from_str(text).map_err(|error| format!("Not a valid notebook: {error}"))?;
    let Some(root) = root.as_object() else {
        return Err("Notebook root is not an object".to_string());
    };
    // A v4 `cells` array wins even when empty; otherwise walk the
    // nbformat v3 `worksheets[].cells[]` nesting. Each cell keeps
    // its exact array indices as a jq pointer for the output
    // truncation hint (non-object worksheets are skipped, as in
    // Python, without renumbering the rest).
    let mut cells: Vec<(String, &Value)> = Vec::new();
    if let Some(v4_cells) = root.get("cells").and_then(Value::as_array) {
        cells.extend(
            v4_cells
                .iter()
                .enumerate()
                .map(|(i, cell)| (format!(".cells[{i}].outputs"), cell)),
        );
    } else if let Some(worksheets) = root.get("worksheets").and_then(Value::as_array) {
        for (wi, worksheet) in worksheets.iter().enumerate() {
            let Some(sheet) = worksheet.as_object() else {
                continue;
            };
            if let Some(sheet_cells) = sheet.get("cells").and_then(Value::as_array) {
                cells.extend(
                    sheet_cells
                        .iter()
                        .enumerate()
                        .map(|(ci, cell)| (format!(".worksheets[{wi}].cells[{ci}].outputs"), cell)),
                );
            }
        }
    }
    if cells.is_empty() {
        return Err("Notebook contains no cells".to_string());
    }
    let (mut markdown_count, mut code_count, mut raw_count) = (0usize, 0usize, 0usize);
    let mut lines: Vec<String> = Vec::new();
    for (jq_pointer, cell) in &cells {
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
        if label == "Code" {
            let rendered = notebook_outputs(cell, jq_pointer, display);
            if !rendered.is_empty() {
                lines.push(format!("# ── Output (cell {counter}) ──"));
                lines.push(rendered.trim_end_matches('\n').to_string());
                lines.push(String::new());
            }
        }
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

/// All outputs of one code cell joined with newlines, capped at
/// [`MAX_OUTPUT_CHARS`] Unicode characters (Python
/// `_notebook_outputs`). Over the cap, keep the prefix and append
/// the omitted count plus a `jq` recovery hint naming the
/// original file (shell-quoted once) at the cell's exact array
/// indices; the hint appears only when both are known.
fn notebook_outputs(cell: &Map<String, Value>, jq_pointer: &str, filename: &str) -> String {
    let Some(outputs) = cell.get("outputs").and_then(Value::as_array) else {
        return String::new();
    };
    let joined = outputs
        .iter()
        .map(notebook_output_text)
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    let total = joined.chars().count();
    if total <= MAX_OUTPUT_CHARS {
        return joined;
    }
    let hint = if !jq_pointer.is_empty() && !filename.is_empty() {
        format!(
            " — full output: jq -r '{jq_pointer}' {}",
            shell_quote(filename)
        )
    } else {
        String::new()
    };
    let prefix: String = joined.chars().take(MAX_OUTPUT_CHARS).collect();
    format!(
        "{prefix}\n… [{} output chars truncated{hint}]",
        comma_group(total - MAX_OUTPUT_CHARS)
    )
}

/// One notebook output as compact text (Python
/// `_notebook_output_text`): stream and traceback text kept,
/// token-heavy payloads (images, HTML, widgets) become sized
/// placeholders. Embedded image bytes never reach the output.
fn notebook_output_text(output: &Value) -> String {
    let Some(output) = output.as_object() else {
        return String::new();
    };
    match output.get("output_type").and_then(Value::as_str) {
        Some("stream") => {
            let body = clean_stream_text(&source_text(output.get("text")));
            if body.trim().is_empty() {
                String::new()
            } else {
                body
            }
        }
        Some("error" | "pyerr") => {
            let tb_text = match output.get("traceback") {
                Some(Value::Array(lines)) => clean_stream_text(
                    &lines
                        .iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join("\n"),
                ),
                _ => String::new(),
            };
            let header = format!(
                "Error: {}: {}",
                value_text(output.get("ename")),
                value_text(output.get("evalue"))
            )
            .trim_end_matches([':', ' '])
            .to_string();
            format!("{header}\n{tb_text}").trim_end().to_string()
        }
        Some("execute_result" | "display_data" | "pyout") => data_output_text(output),
        _ => String::new(),
    }
}

/// Render an `execute_result`/`display_data`/`pyout` mimebundle in
/// Python priority order: widget omission, plain text, Markdown,
/// first image placeholder (estimated decoded size), HTML
/// placeholder (character count), then the MIME names. Without a
/// `data` object, v3 flat fields are promoted the same way.
fn data_output_text(output: &Map<String, Value>) -> String {
    let mut entries: Vec<(String, &Value)> = Vec::new();
    if let Some(data) = output.get("data").and_then(Value::as_object) {
        entries.extend(data.iter().map(|(mime, value)| (mime.clone(), value)));
    } else {
        if matches!(output.get("text"), Some(Value::String(_) | Value::Array(_))) {
            entries.push(("text/plain".to_string(), output.get("text").unwrap()));
        }
        for (key, mime) in V3_MIME_KEYS {
            if let Some(value) = output.get(key) {
                entries.push((mime.to_string(), value));
            }
        }
    }
    if entries.iter().any(|(mime, _)| mime.as_str() == WIDGET_MIME) {
        return "[interactive widget — omitted]".to_string();
    }
    for mime in ["text/plain", "text/markdown"] {
        if let Some((_, value)) = entries.iter().find(|(entry_mime, _)| entry_mime == mime) {
            let body = clean_stream_text(&source_text(Some(value)));
            if !body.trim().is_empty() {
                return body;
            }
        }
    }
    for (mime, value) in &entries {
        if mime.starts_with("image/") {
            return format!(
                "[{mime} output — {}, omitted]",
                human_size(base64_bytes(&source_text(Some(value))))
            );
        }
    }
    if let Some((_, value)) = entries.iter().find(|(mime, _)| mime == "text/html") {
        return format!(
            "[text/html output — {} chars, omitted]",
            comma_group(source_text(Some(value)).chars().count())
        );
    }
    let names = entries
        .iter()
        .map(|(mime, _)| mime.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let names = if names.is_empty() {
        "unknown".to_string()
    } else {
        names
    };
    format!("[{names} output — omitted]")
}

/// Python `str()` for the scalar `ename`/`evalue` fields: strings
/// pass through, missing reads empty, and other scalars use their
/// Python spelling.
fn value_text(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Null) => "None".to_string(),
        Some(Value::Bool(true)) => "True".to_string(),
        Some(Value::Bool(false)) => "False".to_string(),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

/// Strip ANSI escapes and keep only the final nonempty
/// carriage-return frame of each line (tqdm redraws), after CRLF
/// normalization (Python `_clean_stream_text`).
fn clean_stream_text(text: &str) -> String {
    let normalized = strip_ansi(text).replace("\r\n", "\n");
    normalized
        .split('\n')
        .map(|line| {
            line.split('\r')
                .rfind(|frame| !frame.is_empty())
                .unwrap_or("")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Strip ANSI escape sequences, mirroring Python
/// `utils.text.strip_ansi`'s ECMA-48 regex: CSI, OSC, DCS/SOS/
/// PM/APC strings, nF and single-byte escapes, plus the 8-bit
/// C1 forms. Unterminated sequences are left untouched, as the
/// regex leaves them.
fn strip_ansi(text: &str) -> String {
    if !text
        .chars()
        .any(|ch| ch == '\u{1b}' || ('\u{80}'..='\u{9f}').contains(&ch))
    {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '\u{1b}' {
            let consumed = match chars.get(i + 1) {
                Some('[') => csi_end(&chars, i + 2),
                Some(']') => osc_end(&chars, i + 2, false),
                Some('P' | 'X' | '^' | '_') => string_end(&chars, i + 2),
                Some(p) if ('\u{20}'..='\u{2f}').contains(p) => {
                    let mut j = i + 1;
                    while j < chars.len() && ('\u{20}'..='\u{2f}').contains(&chars[j]) {
                        j += 1;
                    }
                    if j < chars.len() && ('\u{30}'..='\u{7e}').contains(&chars[j]) {
                        Some(j + 1)
                    } else {
                        None
                    }
                }
                Some(p) if ('\u{30}'..='\u{7e}').contains(p) => Some(i + 2),
                _ => None,
            };
            if let Some(end) = consumed {
                i = end;
                continue;
            }
            out.push(ch);
            i += 1;
            continue;
        }
        if ch == '\u{9b}'
            && let Some(end) = csi_end(&chars, i + 1)
        {
            i = end;
            continue;
        }
        if ch == '\u{9d}'
            && let Some(end) = osc_end(&chars, i + 1, true)
        {
            i = end;
            continue;
        }
        if ('\u{80}'..='\u{9f}').contains(&ch) {
            i += 1;
            continue;
        }
        out.push(ch);
        i += 1;
    }
    out
}

/// End (exclusive) of a CSI sequence whose parameter bytes start
/// at `start`: parameter bytes, intermediate bytes, one final byte.
fn csi_end(chars: &[char], start: usize) -> Option<usize> {
    let mut j = start;
    while j < chars.len() && ('\u{30}'..='\u{3f}').contains(&chars[j]) {
        j += 1;
    }
    while j < chars.len() && ('\u{20}'..='\u{2f}').contains(&chars[j]) {
        j += 1;
    }
    if j < chars.len() && ('\u{40}'..='\u{7e}').contains(&chars[j]) {
        Some(j + 1)
    } else {
        None
    }
}

/// End (exclusive) of an OSC sequence starting at `start`:
/// through its BEL terminator (and ST for the 7-bit form, plus
/// the 8-bit ST for the 8-bit form).
fn osc_end(chars: &[char], start: usize, eight_bit: bool) -> Option<usize> {
    let mut j = start;
    while j < chars.len() {
        if chars[j] == '\u{7}' || (eight_bit && chars[j] == '\u{9c}') {
            return Some(j + 1);
        }
        if !eight_bit && chars[j] == '\u{1b}' && chars.get(j + 1) == Some(&'\\') {
            return Some(j + 2);
        }
        j += 1;
    }
    None
}

/// End (exclusive) of a DCS/SOS/PM/APC string starting at
/// `start`: through its ST terminator (ESC backslash).
fn string_end(chars: &[char], start: usize) -> Option<usize> {
    let mut j = start;
    while j < chars.len() {
        if chars[j] == '\u{1b}' && chars.get(j + 1) == Some(&'\\') {
            return Some(j + 2);
        }
        j += 1;
    }
    None
}

/// Approximate decoded size of a base64 payload, whitespace and
/// other non-alphabet bytes ignored (Python `_base64_bytes`).
fn base64_bytes(payload: &str) -> usize {
    let clean: Vec<char> = payload
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '+' | '/' | '='))
        .collect();
    let padding = clean.iter().rev().take_while(|&&ch| ch == '=').count();
    (clean.len() * 3 / 4).saturating_sub(padding.min(2))
}

/// `"{n} B"` below a kilobyte, else whole kilobytes with
/// Python's round-half-even (`round(n / 1024)`) (Python
/// `_human_size`). Integer arithmetic keeps the .5 cases exact.
fn human_size(n_bytes: usize) -> String {
    if n_bytes < 1024 {
        return format!("{n_bytes} B");
    }
    let (quotient, remainder) = (n_bytes / 1024, n_bytes % 1024);
    let rounded = if remainder > 512 || (remainder == 512 && quotient % 2 == 1) {
        quotient + 1
    } else {
        quotient
    };
    format!("{rounded} KB")
}

/// Decimal comma grouping (Python f"{n:,}").
fn comma_group(n: usize) -> String {
    let mut groups: Vec<String> = Vec::new();
    let mut rest = n;
    loop {
        if rest < 1000 {
            groups.push(rest.to_string());
            break;
        }
        groups.push(format!("{:03}", rest % 1000));
        rest /= 1000;
    }
    groups.reverse();
    groups.join(",")
}

/// Quote a path for the recovery command (Python `shlex.quote`),
/// as in `pdf.rs`.
fn shell_quote(path: &str) -> String {
    let safe = !path.is_empty()
        && path.bytes().all(|byte| {
            byte.is_ascii_alphanumeric()
                || matches!(
                    byte,
                    b'_' | b'@' | b'%' | b'+' | b'=' | b':' | b',' | b'.' | b'/' | b'-'
                )
        });
    if safe {
        path.to_string()
    } else {
        format!("'{}'", path.replace('\'', "'\"'\"'"))
    }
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
    fn notebook_outputs_prefer_text_and_hide_binary() {
        let png_b64 = "QUJD".repeat(512);
        let html = format!("<div>{}</div>", "H".repeat(2000));
        let notebook = json!({
            "cells": [
                {"cell_type": "markdown", "source": "intro"},
                {
                    "cell_type": "code",
                    "source": "print(1)",
                    "outputs": [
                        {
                            "output_type": "stream",
                            "name": "stdout",
                            "text": "\u{1b}[31mred\u{1b}[0m old\rnew final\nsecond\r\nline3\n"
                        },
                        {
                            "output_type": "error",
                            "ename": "ValueError",
                            "evalue": "bad input",
                            "traceback": [
                                "\u{1b}[31mTraceback (most recent call last):\u{1b}[0m",
                                "ValueError: bad input"
                            ]
                        }
                    ]
                },
                {
                    "cell_type": "code",
                    "source": "plot()",
                    "outputs": [{
                        "output_type": "display_data",
                        "data": {"image/png": png_b64, "text/html": "<b>SECRET</b>"}
                    }]
                },
                {
                    "cell_type": "code",
                    "source": "show()",
                    "outputs": [{
                        "output_type": "display_data",
                        "data": {"text/html": html}
                    }]
                },
                {
                    "cell_type": "code",
                    "source": "widget()",
                    "outputs": [{
                        "output_type": "display_data",
                        "data": {
                            "application/vnd.jupyter.widget-view+json": {"model_id": "x"},
                            "text/plain": "widget fallback"
                        }
                    }]
                },
                {
                    "cell_type": "code",
                    "source": "md()",
                    "outputs": [{
                        "output_type": "execute_result",
                        "data": {"text/plain": "  \n ", "text/markdown": "**bold md**"}
                    }]
                },
                {
                    "cell_type": "code",
                    "source": "legacy()",
                    "outputs": [{"output_type": "pyout", "text": "v3 pyout text"}]
                },
                {
                    "cell_type": "code",
                    "source": "legacy_img()",
                    "outputs": [{"output_type": "pyout", "png": "QUJD"}]
                },
                {
                    "cell_type": "code",
                    "source": "old_err()",
                    "outputs": [{
                        "output_type": "pyerr",
                        "ename": "KeyError",
                        "evalue": "'k'",
                        "traceback": ["KeyError: 'k'"]
                    }]
                },
                {
                    "cell_type": "code",
                    "source": "json_out()",
                    "outputs": [{
                        "output_type": "display_data",
                        "data": {"application/json": {"a": 1}}
                    }]
                },
                {
                    "cell_type": "code",
                    "source": "quiet()",
                    "outputs": [{"output_type": "mystery", "text": "SHOULD_NOT_APPEAR"}]
                }
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5
        })
        .to_string();
        let out = extract_notebook(notebook.as_bytes(), "nb.ipynb").unwrap();
        // ANSI stripped, final CR frame per line kept, CRLF normalized.
        assert!(
            out.contains(
                "# ── Output (cell 1) ──\nnew final\nsecond\nline3\n\n\
                 Error: ValueError: bad input\nTraceback (most recent call last):\n\
                 ValueError: bad input"
            ),
            "{out}"
        );
        assert!(!out.contains('\u{1b}'), "{out}");
        assert!(!out.contains("red old"), "{out}");
        // Sized placeholders; raw binary and HTML payloads never appear.
        assert!(out.contains("[image/png output — 2 KB, omitted]"), "{out}");
        assert!(!out.contains("QUJDQUJD"), "{out}");
        assert!(
            out.contains("[text/html output — 2,011 chars, omitted]"),
            "{out}"
        );
        assert!(!out.contains("SECRET"), "{out}");
        assert!(!out.contains("HHHH"), "{out}");
        assert!(out.contains("[interactive widget — omitted]"), "{out}");
        assert!(!out.contains("widget fallback"), "{out}");
        assert!(out.contains("**bold md**"), "{out}");
        assert!(out.contains("v3 pyout text"), "{out}");
        assert!(out.contains("[image/png output — 3 B, omitted]"), "{out}");
        assert!(out.contains("Error: KeyError: 'k'\nKeyError: 'k'"), "{out}");
        assert!(out.contains("[application/json output — omitted]"), "{out}");
        assert!(!out.contains("SHOULD_NOT_APPEAR"), "{out}");
        assert_eq!(out.matches("# ── Output").count(), 9, "{out}");

        // Python round-half-even kilobytes and comma grouping.
        assert_eq!(human_size(1023), "1023 B");
        assert_eq!(human_size(1536), "2 KB");
        assert_eq!(human_size(2560), "2 KB");
        assert_eq!(human_size(3584), "4 KB");
        assert_eq!(comma_group(0), "0");
        assert_eq!(comma_group(1234567), "1,234,567");
        assert_eq!(base64_bytes("QUJD"), 3);
        assert_eq!(base64_bytes("QUI="), 2);
    }

    #[test]
    fn notebook_cell_output_caps_at_20000_chars() {
        let long = "a".repeat(21_000);
        let v4 = json!({
            "cells": [
                {"cell_type": "markdown", "source": "intro"},
                {"cell_type": "code", "source": "x = 1"},
                {
                    "cell_type": "code",
                    "source": "y = 2",
                    "outputs": [{"output_type": "stream", "name": "stdout", "text": long}]
                }
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5
        })
        .to_string();
        let out = extract_notebook(v4.as_bytes(), "my notebook.ipynb").unwrap();
        assert!(out.contains(&"a".repeat(20_000)), "prefix kept: {out}");
        assert!(!out.contains(&"a".repeat(20_001)), "cap enforced: {out}");
        assert!(
            out.contains(
                "… [1,000 output chars truncated — full output: \
                 jq -r '.cells[2].outputs' 'my notebook.ipynb']"
            ),
            "{out}"
        );

        let v3 = json!({
            "worksheets": [
                {"cells": [{"cell_type": "markdown", "source": "m"}]},
                {
                    "cells": [{
                        "cell_type": "code",
                        "source": "z = 3",
                        "outputs": [{"output_type": "stream", "text": "a".repeat(21_000)}]
                    }]
                }
            ],
            "nbformat": 3
        })
        .to_string();
        let out = extract_notebook(v3.as_bytes(), "nb.ipynb").unwrap();
        assert!(
            out.contains(
                "… [1,000 output chars truncated — full output: \
                 jq -r '.worksheets[1].cells[0].outputs' nb.ipynb]"
            ),
            "{out}"
        );

        // Exactly at the cap: no truncation hint.
        let exact = json!({
            "cells": [{
                "cell_type": "code",
                "source": "x = 1",
                "outputs": [{"output_type": "stream", "text": "b".repeat(20_000)}]
            }],
            "nbformat": 4
        })
        .to_string();
        let out = extract_notebook(exact.as_bytes(), "nb.ipynb").unwrap();
        assert!(!out.contains("truncated"), "{out}");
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
