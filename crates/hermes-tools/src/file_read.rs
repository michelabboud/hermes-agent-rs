//! `read_file` tool: line-numbered, paginated text reads over the host
//! filesystem, ported from Python `tools/file_tools.py` `read_file_tool`
//! plus `ShellFileOperations.read_file` (native path) and
//! `ReadResult.to_dict` semantics. The Wave 1 package name for this tool
//! is `file_read`; the registered (model-facing) name stays Python's
//! `read_file`, and dispatch accepts `file_read` as a legacy alias.
//!
//! Wave 1 subset — deferred to Wave 2 with their owning subsystems:
//! sandbox/remote terminal backends (host paths only here), document
//! extraction for other formats, secret redaction, read dedup/loop tracking,
//! UTF-16 transcoding, directory listing (directories are an error result
//! here), unicode-variant filename recovery, and config-driven budgets
//! (`file_read_max_chars`, `tool_output.max_*` — Python defaults are
//! compiled in). The whole file is read into memory before windowing;
//! Python streams, so very large files cost more here.

use std::path::{Component, Path, PathBuf};

use hermes_contracts::ToolSpec;
use serde_json::{Map, Value, json};

use tokio::io::AsyncReadExt;

use crate::registry::{HermesToolRegistry, ToolHandler, handler_fn};

mod anydoc;
mod notebook;
mod ooxml;
mod pdf;

pub(crate) use pdf::extract_pdf;

/// Canonical (Python) tool name.
pub const READ_FILE_NAME: &str = "read_file";
/// Wave 1 package name, accepted as a dispatch alias for `read_file`.
pub const FILE_READ_ALIAS: &str = "file_read";

/// Python `DEFAULT_READ_LIMIT`.
pub const DEFAULT_READ_LIMIT: i64 = 2000;
/// Python default `tool_output.max_lines` cap on one page.
pub const MAX_READ_LINES: i64 = 2000;
/// Python default `tool_output.max_line_length` per-line clamp.
pub const MAX_LINE_LENGTH: usize = 2000;
/// Python default `file_read_max_chars` budget on formatted content.
pub const MAX_READ_CHARS: usize = 100_000;
/// Python `_LARGE_FILE_HINT_BYTES`.
pub const LARGE_FILE_HINT_BYTES: u64 = 512_000;
/// Python `MAX_DOCUMENT_BYTES`: raw-byte cap on one document read and
/// on the extracted text a converter may emit.
pub(crate) const MAX_DOCUMENT_BYTES: usize = 50 * 1024 * 1024;
/// Bytes sampled for binary detection, as in Python.
const BINARY_SAMPLE_BYTES: usize = 1000;
/// Directory entries considered for missing-file suggestions (`ls | head -50`).
const SIMILAR_SCAN_CAP: usize = 50;

/// The hand-written JSON schema for `read_file`, ported from Python
/// `READ_FILE_SCHEMA` (this tool extracts PDF, DOCX and XLSX documents and
/// refuses other binary/document files instead of extracting them).
pub fn read_file_spec() -> ToolSpec {
    ToolSpec {
        name: READ_FILE_NAME.to_string(),
        description: "Read a text file with line numbers and pagination. Extracts text from PDF documents (requires Poppler pdftotext), DOCX and XLSX documents, Jupyter notebooks (.ipynb), and PowerPoint and legacy Office documents (requires firecrawl-anydoc 0.2.4 in HERMES_ANYDOC_PYTHON). Use this instead of cat/head/tail in terminal. Output format: 'LINE_NUM|CONTENT'. Reads exceeding ~100K characters are truncated on a line boundary and return a next_offset; continue with offset to read the rest. Cannot read images/binary — use vision_analyze for images.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File to read (absolute, relative to the working directory, or ~/path)"
                },
                "offset": {
                    "type": "integer",
                    "description": "Line number to start reading from (1-indexed); negative reads the last N lines",
                    "default": 1
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of lines to read. Reads are additionally capped at a ~100K-character budget with a next_offset continuation.",
                    "default": DEFAULT_READ_LIMIT,
                    "maximum": MAX_READ_LINES
                }
            },
            "required": ["path"]
        }),
    }
}

impl HermesToolRegistry {
    /// Register the `read_file` tool bound to this registry's base
    /// directory for relative paths.
    pub fn register_file_read(&self) -> hermes_contracts::ContractsResult<()> {
        self.register_with_handler_opts(
            read_file_spec(),
            file_read_handler(self.base_dir().to_path_buf()),
            crate::registry::RegistrationOptions {
                parallel_safe: true,
            },
        )
    }
}

/// Build the `read_file` handler resolving relative paths under `base_dir`.
pub fn file_read_handler(base_dir: PathBuf) -> ToolHandler {
    handler_fn(move |args: Value| {
        let base_dir = base_dir.clone();
        async move { Ok(read_file_payload(&base_dir, &args).await) }
    })
}

/// Read `args` (`path`, optional `offset`/`limit`) under `base_dir` and
/// return the Python `ReadResult.to_dict` payload. Failures are payloads
/// with an `error` key (the dispatcher envelopes them), never `Err`.
async fn read_file_payload(base_dir: &Path, args: &Value) -> Value {
    let Some(path_arg) = args.get("path").and_then(Value::as_str) else {
        return error_payload("read_file: missing required field 'path'".to_string());
    };
    if path_arg.trim().is_empty() {
        return error_payload("read_file: missing required field 'path'".to_string());
    }
    let raw_offset = arg_int(args.get("offset"), DEFAULT_OFFSET);
    let raw_limit = arg_int(args.get("limit"), DEFAULT_READ_LIMIT);
    let (offset, limit) = normalize_read_pagination(raw_offset, raw_limit);

    let resolved = resolve_path(base_dir, &expand_tilde(path_arg));

    // Probe with stat only (never open): a directory, FIFO, socket or
    // device must be refused before anything can block on it, and a
    // dangling symlink is an entry, not an absent path. Python's guard
    // order is directory handling → binary-extension → existence; the
    // missing-file payload is therefore built after the extension check.
    enum Probe {
        Regular(u64),
        Missing,
        NotRegular,
        Failed(String),
    }
    let probe = match tokio::fs::metadata(&resolved).await {
        Ok(metadata) if metadata.is_file() => Probe::Regular(metadata.len()),
        Ok(_) => Probe::NotRegular,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            if tokio::fs::symlink_metadata(&resolved).await.is_ok() {
                Probe::NotRegular
            } else {
                Probe::Missing
            }
        }
        Err(error) => Probe::Failed(format!("Failed to read file: {error}")),
    };
    match &probe {
        Probe::NotRegular => return error_payload(not_regular_message(path_arg)),
        Probe::Failed(message) => return error_payload(message.clone()),
        _ => {}
    }

    // PDFs extract through Poppler before the binary bypass and before
    // the unbounded read. Missing PDFs fall through to the missing-file
    // path below.
    if lower_suffix(&resolved.to_string_lossy()) == ".pdf" && matches!(&probe, Probe::Regular(_)) {
        return read_pdf_payload(path_arg, &resolved, offset, limit, raw_offset).await;
    }

    // DOCX extracts natively before the binary bypass, on the same
    // bounded read; missing DOCX files keep the binary-extension
    // refusal below (the pre-existing guard order).
    if lower_suffix(&resolved.to_string_lossy()) == ".docx" && matches!(&probe, Probe::Regular(_)) {
        return read_docx_payload(path_arg, &resolved, offset, limit, raw_offset).await;
    }

    // XLSX extracts natively before the binary bypass, on the same
    // bounded read; missing XLSX files keep the binary-extension
    // refusal below (the pre-existing guard order).
    if lower_suffix(&resolved.to_string_lossy()) == ".xlsx" && matches!(&probe, Probe::Regular(_)) {
        return read_xlsx_payload(path_arg, &resolved, offset, limit, raw_offset).await;
    }

    // Jupyter notebooks extract natively before the binary sniff, on
    // the same bounded read; parse/render failures fall back to the
    // ordinary text payload over the bounded bytes. Missing
    // notebooks keep the missing-file path below.
    if lower_suffix(&resolved.to_string_lossy()) == ".ipynb" && matches!(&probe, Probe::Regular(_))
    {
        return read_notebook_payload(path_arg, &resolved, offset, limit, raw_offset).await;
    }

    // PowerPoint and legacy Office extract through the anydoc helper
    // on the same bounded read; DOCX/XLSX stay native above. Missing
    // files keep the guard order below.
    if matches!(&probe, Probe::Regular(_)) {
        let dotted = lower_suffix(&resolved.to_string_lossy());
        if anydoc::ANYDOC_SUFFIXES.contains(&dotted.as_str()) {
            return read_anydoc_payload(path_arg, &resolved, offset, limit, raw_offset).await;
        }
    }

    if has_binary_extension(&resolved.to_string_lossy()) {
        let suffix = lower_suffix(&resolved.to_string_lossy());
        return error_payload(format!(
            "Cannot read binary file '{path_arg}' ({suffix}). Use vision_analyze for images, or terminal to inspect binary files."
        ));
    }

    let file_size = match probe {
        Probe::Regular(size) => size,
        Probe::Missing => {
            let mut payload = base_payload("", 0, 0);
            payload.insert(
                "error".to_string(),
                Value::String(format!("File not found: {path_arg}")),
            );
            payload.insert("not_found".to_string(), Value::Bool(true));
            let similar = similar_files(&resolved).await;
            if !similar.is_empty() {
                payload.insert(
                    "similar_files".to_string(),
                    Value::Array(similar.into_iter().map(Value::String).collect()),
                );
            }
            return Value::Object(payload);
        }
        Probe::NotRegular | Probe::Failed(_) => unreachable!("handled above"),
    };

    let bytes = match tokio::fs::read(&resolved).await {
        Ok(bytes) => bytes,
        Err(error) => {
            return error_payload(format!("Failed to read file: {error}"));
        }
    };
    let sample = &bytes[..bytes.len().min(BINARY_SAMPLE_BYTES)];
    if is_likely_binary_bytes(sample) {
        let mut payload = base_payload("", 0, file_size);
        payload.insert("is_binary".to_string(), Value::Bool(true));
        payload.insert(
            "error".to_string(),
            Value::String(describe_binary_file(sample, file_size)),
        );
        return Value::Object(payload);
    }
    assemble_text_payload(&bytes, file_size, offset, limit, raw_offset)
}

/// Bounded `.pdf` read through Poppler extraction. Only runs for probe
/// regular files; the payload keeps the original byte size and gains
/// the `extracted_document` flag (Python `_read_extracted_document`).
async fn read_pdf_payload(
    path_arg: &str,
    resolved: &Path,
    offset: i64,
    limit: i64,
    raw_offset: i64,
) -> Value {
    let bytes = match read_bounded_document(path_arg, resolved, "pdf").await {
        Ok(bytes) => bytes,
        Err(payload) => return payload,
    };
    let file_size = bytes.len() as u64;
    match extract_pdf(&bytes, path_arg).await {
        Ok(text) => extracted_payload(&text, file_size, offset, limit, raw_offset),
        Err(error) => error_payload(pdf_error(path_arg, &error)),
    }
}

/// Bounded `.docx` read through native OOXML extraction on a blocking
/// worker (ZIP inflation is CPU-bound). Same payload shape as PDF.
async fn read_docx_payload(
    path_arg: &str,
    resolved: &Path,
    offset: i64,
    limit: i64,
    raw_offset: i64,
) -> Value {
    let bytes = match read_bounded_document(path_arg, resolved, "docx").await {
        Ok(bytes) => bytes,
        Err(payload) => return payload,
    };
    let file_size = bytes.len() as u64;
    match tokio::task::spawn_blocking(move || ooxml::extract_docx(&bytes)).await {
        Ok(Ok(text)) => extracted_payload(&text, file_size, offset, limit, raw_offset),
        Ok(Err(error)) => error_payload(document_error(path_arg, "docx", &error)),
        Err(error) => error_payload(document_error(
            path_arg,
            "docx",
            &format!("document extraction worker failed: {error}"),
        )),
    }
}

/// Bounded `.xlsx` read through native OOXML extraction on a
/// blocking worker (ZIP inflation is CPU-bound). Same payload
/// shape as DOCX.
async fn read_xlsx_payload(
    path_arg: &str,
    resolved: &Path,
    offset: i64,
    limit: i64,
    raw_offset: i64,
) -> Value {
    let bytes = match read_bounded_document(path_arg, resolved, "xlsx").await {
        Ok(bytes) => bytes,
        Err(payload) => return payload,
    };
    let file_size = bytes.len() as u64;
    match tokio::task::spawn_blocking(move || ooxml::extract_xlsx(&bytes)).await {
        Ok(Ok(text)) => extracted_payload(&text, file_size, offset, limit, raw_offset),
        Ok(Err(error)) => error_payload(document_error(path_arg, "xlsx", &error)),
        Err(error) => error_payload(document_error(
            path_arg,
            "xlsx",
            &format!("document extraction worker failed: {error}"),
        )),
    }
}

/// Bounded `.ipynb` read through native notebook extraction.
/// Extraction failures fall back to the ordinary text payload over
/// the already-bounded bytes (Python `_read_extracted_document`
/// returns None for `.ipynb`); oversize stays the bounded read's
/// document budget error and never re-reads unbounded.
async fn read_notebook_payload(
    path_arg: &str,
    resolved: &Path,
    offset: i64,
    limit: i64,
    raw_offset: i64,
) -> Value {
    let bytes = match read_bounded_document(path_arg, resolved, "ipynb").await {
        Ok(bytes) => bytes,
        Err(payload) => return payload,
    };
    let file_size = bytes.len() as u64;
    match notebook::extract_notebook(&bytes, path_arg) {
        Ok(text) => extracted_payload(&text, file_size, offset, limit, raw_offset),
        Err(_) => assemble_text_payload(&bytes, file_size, offset, limit, raw_offset),
    }
}

/// Bounded PowerPoint/legacy Office read through the anydoc helper.
/// Same payload shape as PDF; the helper subprocess is async, so no
/// blocking worker.
async fn read_anydoc_payload(
    path_arg: &str,
    resolved: &Path,
    offset: i64,
    limit: i64,
    raw_offset: i64,
) -> Value {
    let dotted = lower_suffix(&resolved.to_string_lossy());
    let label = dotted.strip_prefix('.').unwrap_or(&dotted);
    let bytes = match read_bounded_document(path_arg, resolved, label).await {
        Ok(bytes) => bytes,
        Err(payload) => return payload,
    };
    let file_size = bytes.len() as u64;
    match anydoc::extract_anydoc(&bytes, path_arg).await {
        Ok(text) => extracted_payload(&text, file_size, offset, limit, raw_offset),
        Err(error) => error_payload(document_error(path_arg, label, &error)),
    }
}

/// Open once, require a regular file again on the handle (the path may
/// have been swapped since the probe; a FIFO or device read here could
/// block forever), and read at most `MAX_DOCUMENT_BYTES + 1` bytes so
/// oversize is told from exactly-at-limit without a second stat.
/// Failures are ready error payloads for the caller to return.
async fn read_bounded_document(
    path_arg: &str,
    resolved: &Path,
    suffix: &str,
) -> Result<Vec<u8>, Value> {
    let file = match tokio::fs::File::open(resolved).await {
        Ok(file) => file,
        Err(error) => {
            return Err(error_payload(format!("Failed to read file: {error}")));
        }
    };
    if !file
        .metadata()
        .await
        .is_ok_and(|metadata| metadata.is_file())
    {
        return Err(error_payload(not_regular_message(path_arg)));
    }
    let mut bytes = Vec::new();
    if let Err(error) = file
        .take((MAX_DOCUMENT_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .await
    {
        return Err(error_payload(format!("Failed to read file: {error}")));
    }
    if bytes.len() > MAX_DOCUMENT_BYTES {
        return Err(error_payload(document_error(
            path_arg,
            suffix,
            &format!(
                "Document too large to convert ({} bytes, limit is {})",
                group_thousands(bytes.len() as u64),
                group_thousands(MAX_DOCUMENT_BYTES as u64)
            ),
        )));
    }
    Ok(bytes)
}

/// Assemble extracted document text with the common gutter/pagination
/// and the `extracted_document` flag (Python
/// `_read_extracted_document`).
fn extracted_payload(
    text: &str,
    file_size: u64,
    offset: i64,
    limit: i64,
    raw_offset: i64,
) -> Value {
    let mut payload = assemble_text_payload(text.as_bytes(), file_size, offset, limit, raw_offset);
    if let Some(map) = payload.as_object_mut() {
        map.insert("extracted_document".to_string(), Value::Bool(true));
    }
    payload
}

/// Binary conversion failure wrapper (Python `_read_extracted_document`).
fn pdf_error(path: &str, error: &str) -> String {
    document_error(path, "pdf", error)
}

/// Binary conversion failure wrapper for one document suffix.
fn document_error(path: &str, suffix: &str, error: &str) -> String {
    format!(
        "Cannot read '{path}' (.{suffix}): document extraction failed — {error}. \
         Use terminal utilities to inspect or convert the file."
    )
}

const DEFAULT_OFFSET: i64 = 1;

fn not_regular_message(path: &str) -> String {
    format!(
        "Cannot read '{path}': not a regular file (directory, dangling symlink, FIFO, socket, or device). Reading it could block indefinitely."
    )
}

/// `ReadResult.to_dict` base fields (Python keeps `False`/`0`/`""` values;
/// only `None` and `[]` are omitted).
fn base_payload(content: &str, total_lines: u64, file_size: u64) -> Map<String, Value> {
    let mut payload = Map::new();
    payload.insert("content".to_string(), Value::String(content.to_string()));
    payload.insert("total_lines".to_string(), json!(total_lines));
    payload.insert("file_size".to_string(), json!(file_size));
    payload.insert("truncated".to_string(), Value::Bool(false));
    payload.insert("is_binary".to_string(), Value::Bool(false));
    payload.insert("is_image".to_string(), Value::Bool(false));
    payload.insert("not_found".to_string(), Value::Bool(false));
    payload
}

fn error_payload(message: String) -> Value {
    let mut payload = base_payload("", 0, 0);
    payload.insert("error".to_string(), Value::String(message));
    Value::Object(payload)
}

/// Lenient integer argument read, mirroring Python `_coerce_int` plus the
/// float truncation `int()` performs. Unparseable input yields `default`.
pub(crate) fn arg_int(value: Option<&Value>, default: i64) -> i64 {
    match value {
        Some(Value::Number(number)) => {
            if let Some(i) = number.as_i64() {
                i
            } else if let Some(u) = number.as_u64() {
                i64::try_from(u).unwrap_or(i64::MAX)
            } else if let Some(f) = number.as_f64() {
                if f.is_finite() {
                    // Python int(float) truncates toward zero.
                    f.clamp(i64::MIN as f64, i64::MAX as f64) as i64
                } else {
                    default
                }
            } else {
                default
            }
        }
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            trimmed
                .parse::<i64>()
                .ok()
                .or_else(|| {
                    trimmed
                        .parse::<f64>()
                        .ok()
                        .filter(|f| f.is_finite())
                        .map(|f| f as i64)
                })
                .unwrap_or(default)
        }
        _ => default,
    }
}

/// Python `normalize_read_pagination` (offset floor 1, limit clamped to
/// `[1, MAX_READ_LINES]`). Negative offsets are clamped here and recovered
/// as tail reads by the caller from the raw value, exactly as Python's
/// `tail_request(raw_offset, ...)` does.
fn normalize_read_pagination(offset: i64, limit: i64) -> (i64, i64) {
    (offset.max(1), limit.clamp(1, MAX_READ_LINES))
}

/// Expand a leading `~` or `~/` against `$HOME`. `~user` forms are left
/// as-is here (Python expands them via the backend shell); they resolve
/// as relative paths under the base dir in this skeleton.
pub(crate) fn expand_tilde(path: &str) -> String {
    if (path == "~" || path.starts_with("~/"))
        && let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return format!("{home}{}", &path[1..]);
    }
    path.to_string()
}

/// Resolve `path` against `base_dir` when relative, then normalize `.` and
/// `..` lexically (no filesystem access, symlinks preserved as written).
/// Python resolves through the task's terminal cwd with symlink
/// resolution; the lexical form is this skeleton's host-only equivalent.
pub(crate) fn resolve_path(base_dir: &Path, path: &str) -> PathBuf {
    let candidate = Path::new(path);
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        base_dir.join(candidate)
    };
    normalize_lexically(&joined)
}

fn normalize_lexically(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        out.push(".");
    }
    out
}

/// Turn decoded file bytes into the success payload: BOM strip on a
/// page starting at line 1, pagination (including negative-offset tail
/// reads), line-number guttering, the 100K-char budget, conflict-block
/// notice and the large-file hint — Python `_assemble_read_result` +
/// `_apply_char_budget` order.
fn assemble_text_payload(
    bytes: &[u8],
    file_size: u64,
    offset: i64,
    limit: i64,
    raw_offset: i64,
) -> Value {
    let text_owned = String::from_utf8_lossy(bytes).into_owned();
    let total_lines = text_owned.lines().count() as i64;

    // Negative raw offset: last N lines, page still bounded by `limit`
    // (Python `tail_request` + `tail_start`).
    let (start, page_limit) = if raw_offset < 0 {
        let tail = -raw_offset;
        let first = (total_lines - tail + 1).max(1);
        (first, tail.min(limit))
    } else {
        (offset, limit)
    };
    let end_line = start + page_limit - 1;

    if file_size == 0 {
        let mut payload = base_payload("", 0, 0);
        payload.insert(
            "hint".to_string(),
            Value::String("File is empty (0 bytes).".to_string()),
        );
        return Value::Object(payload);
    }
    if start > total_lines && total_lines > 0 {
        let mut payload = base_payload("", total_lines as u64, file_size);
        payload.insert(
            "hint".to_string(),
            Value::String(format!(
                "Note: offset {start} is beyond the end of the file ({total_lines} lines total). Retry with offset <= {total_lines}."
            )),
        );
        return Value::Object(payload);
    }

    let body: &str = if start == 1 {
        text_owned.strip_prefix('\u{feff}').unwrap_or(&text_owned)
    } else {
        &text_owned
    };
    let lines: Vec<&str> = body.lines().collect();
    let from = (start - 1).max(0) as usize;
    let to = (end_line.max(start - 1) as usize).min(lines.len());
    let selected = if from <= to {
        &lines[from..to]
    } else {
        &[] as &[&str]
    };

    let truncated_lines = selected
        .iter()
        .any(|line| line.chars().count() > MAX_LINE_LENGTH);
    let mut formatted = String::new();
    for (index, line) in selected.iter().enumerate() {
        if index > 0 {
            formatted.push('\n');
        }
        formatted.push_str(&(start as usize + index).to_string());
        formatted.push('|');
        if line.chars().count() > MAX_LINE_LENGTH {
            formatted.extend(line.chars().take(MAX_LINE_LENGTH));
            formatted.push_str("... [truncated]");
        } else {
            formatted.push_str(line);
        }
    }

    let truncated = total_lines > end_line;
    let mut hint: Option<String> = if truncated {
        Some(format!(
            "Use offset={} to continue reading (showing {start}-{end_line} of {total_lines} lines)",
            end_line + 1
        ))
    } else {
        None
    };

    let mut payload = base_payload(&formatted, total_lines as u64, file_size);
    payload.insert("truncated".to_string(), Value::Bool(truncated));
    if truncated_lines {
        payload.insert("truncated_lines".to_string(), Value::Bool(true));
    }

    // Char budget on the formatted content (Python `_apply_char_budget`
    // runs before redaction and replaces the pagination hint).
    if formatted.chars().count() > MAX_READ_CHARS {
        let (trimmed, lines_kept) = truncate_to_char_budget(&formatted, MAX_READ_CHARS);
        let next_offset = start + lines_kept as i64;
        let mut budget_hint = format!(
            "Output truncated at the {}-char read budget after {lines_kept} line(s) (showing lines {start}-{}) of {total_lines}). Use offset={next_offset} to continue.",
            group_thousands(MAX_READ_CHARS as u64),
            next_offset - 1
        );
        if trimmed.split('\n').next().map_or(0, |l| l.chars().count()) >= MAX_READ_CHARS {
            budget_hint.push_str(
                " Note: the first line alone exceeded the budget and was clamped mid-line; its remainder is not retrievable via offset.",
            );
            payload.insert("truncated_lines".to_string(), Value::Bool(true));
        }
        payload.insert("content".to_string(), Value::String(trimmed.clone()));
        payload.insert("truncated".to_string(), Value::Bool(true));
        payload.insert(
            "truncated_by".to_string(),
            Value::String("bytes".to_string()),
        );
        payload.insert("next_offset".to_string(), json!(next_offset));
        hint = Some(budget_hint);
        formatted = trimmed;
    }
    if let Some(hint_text) = hint {
        payload.insert("hint".to_string(), Value::String(hint_text));
    }

    let conflicts = count_conflict_blocks(&formatted);
    if conflicts > 0 {
        payload.insert("conflict_blocks".to_string(), json!(conflicts));
        payload.insert(
            "_hint".to_string(),
            Value::String(format!(
                "{conflicts} unresolved git merge-conflict block(s) (<<<<<<< / ======= / >>>>>>>) in this range. Resolve them (keep one side or combine, delete the markers) before editing around them."
            )),
        );
    }
    let now_truncated = payload.get("truncated").and_then(Value::as_bool) == Some(true);
    if file_size > LARGE_FILE_HINT_BYTES && limit > 200 && now_truncated {
        payload.entry("_hint".to_string()).or_insert_with(|| {
            Value::String(format!(
                "This file is large ({} bytes). Consider reading only the section you need with offset and limit to keep context usage efficient.",
                group_thousands(file_size)
            ))
        });
    }
    Value::Object(payload)
}

/// `100000` → `"100,000"`, as in Python's `f"{n:,}"` hint wording.
pub(crate) fn group_thousands(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, ch) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Trim to the last complete line within `max_chars` (Python
/// `_truncate_to_char_budget`); returns `(kept, lines_kept)`.
fn truncate_to_char_budget(content: &str, max_chars: usize) -> (String, usize) {
    if content.chars().count() <= max_chars {
        let lines = if content.is_empty() {
            0
        } else {
            content.split('\n').count()
        };
        return (content.to_string(), lines);
    }
    let mut kept: Vec<&str> = Vec::new();
    let mut running = 0usize;
    for line in content.split('\n') {
        let addition = line.chars().count() + usize::from(!kept.is_empty());
        if running + addition > max_chars {
            break;
        }
        kept.push(line);
        running += addition;
    }
    if kept.is_empty() {
        let first = content.split('\n').next().unwrap_or_default();
        let clamped: String = first.chars().take(max_chars).collect();
        return (clamped, 1);
    }
    let count = kept.len();
    (kept.join("\n"), count)
}

/// Balanced `<<<<<<< `/`>>>>>>> ` pairs in a line-numbered page (Python
/// counts regex matches of both markers and takes the min).
fn count_conflict_blocks(formatted: &str) -> usize {
    let (mut opens, mut closes) = (0usize, 0usize);
    for line in formatted.lines() {
        let Some((_, rest)) = line.split_once('|') else {
            continue;
        };
        if rest.starts_with("<<<<<<< ") {
            opens += 1;
        } else if rest.starts_with(">>>>>>> ") {
            closes += 1;
        }
    }
    if opens == 0 { 0 } else { opens.min(closes) }
}

// --- Binary detection (Python `binary_extensions` + `file_operations`) ---

/// Extensions refused as binary before any read, ported from Python
/// `BINARY_EXTENSIONS`. `.pdf` is deliberately absent there and here.
const BINARY_EXTENSIONS: &[&str] = &[
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".tiff", ".tif", ".mp4", ".mov",
    ".avi", ".mkv", ".webm", ".wmv", ".flv", ".m4v", ".mpeg", ".mpg", ".mp3", ".wav", ".ogg",
    ".flac", ".aac", ".m4a", ".wma", ".aiff", ".opus", ".zip", ".tar", ".gz", ".bz2", ".7z",
    ".rar", ".xz", ".z", ".tgz", ".iso", ".exe", ".dll", ".so", ".dylib", ".bin", ".o", ".a",
    ".obj", ".lib", ".app", ".msi", ".deb", ".rpm", ".doc", ".docx", ".xls", ".xlsx", ".ppt",
    ".pptx", ".odt", ".ods", ".odp", ".ttf", ".otf", ".woff", ".woff2", ".eot", ".pyc", ".pyo",
    ".class", ".jar", ".war", ".ear", ".node", ".wasm", ".rlib", ".sqlite", ".sqlite3", ".db",
    ".mdb", ".idx", ".psd", ".ai", ".eps", ".sketch", ".fig", ".xd", ".blend", ".3ds", ".max",
    ".swf", ".fla", ".lockb", ".dat", ".data",
];

fn lower_suffix(path: &str) -> String {
    match path.rfind('.') {
        Some(index) => path[index..].to_lowercase(),
        None => String::new(),
    }
}

pub(crate) fn has_binary_extension(path: &str) -> bool {
    let suffix = lower_suffix(path);
    // SQLite sidecars (`x.db-wal`) count as their database's extension.
    for marker in ["-wal", "-shm", "-journal"] {
        if let Some(base) = suffix.strip_suffix(marker)
            && [".db", ".sqlite", ".sqlite3"].contains(&base)
        {
            return BINARY_EXTENSIONS.contains(&base);
        }
    }
    BINARY_EXTENSIONS.contains(&suffix.as_str())
}

/// Byte-layer binary check (Python `_is_likely_binary_bytes`): text iff
/// valid UTF-8, allowing one incomplete multibyte sequence at the very
/// end of the sample (the byte-boundary cut artifact).
fn is_likely_binary_bytes(sample: &[u8]) -> bool {
    if sample.is_empty() {
        return false;
    }
    if sample.contains(&0) {
        return true;
    }
    match std::str::from_utf8(sample) {
        Ok(_) => false,
        Err(error) => error.valid_up_to() < sample.len().saturating_sub(3),
    }
}

const MAGIC_SIGNATURES: &[(&[u8], &str)] = &[
    (b"\x89PNG\r\n\x1a\n", "PNG image data"),
    (b"\xff\xd8\xff", "JPEG image data"),
    (b"GIF87a", "GIF image data"),
    (b"GIF89a", "GIF image data"),
    (b"RIFF", "RIFF container (WAV/AVI/WebP family)"),
    (b"%PDF-", "PDF document"),
    (b"PK\x03\x04", "ZIP archive (also docx/xlsx/jar/apk)"),
    (b"PK\x05\x06", "ZIP archive (empty)"),
    (b"\x1f\x8b", "gzip compressed data"),
    (b"BZh", "bzip2 compressed data"),
    (b"\xfd7zXZ\x00", "xz compressed data"),
    (b"7z\xbc\xaf\x27\x1c", "7-Zip archive"),
    (b"\x7fELF", "ELF executable"),
    (b"MZ", "Windows PE executable"),
    (b"\xcf\xfa\xed\xfe", "Mach-O executable (64-bit)"),
    (b"\xca\xfe\xba\xbe", "Mach-O universal binary / Java class"),
    (b"SQLite format 3\x00", "SQLite database"),
    (b"OggS", "Ogg container"),
    (b"fLaC", "FLAC audio"),
    (b"\x00\x00\x00", "ISO media container (MP4/MOV family)"),
    (b"BM", "BMP image data"),
    (b"II*\x00", "TIFF image data (little-endian)"),
    (b"MM\x00*", "TIFF image data (big-endian)"),
];

fn identify_binary_bytes(sample: &[u8]) -> &'static str {
    for (prefix, name) in MAGIC_SIGNATURES {
        if sample.starts_with(prefix) {
            if name.starts_with("ISO media") && sample.get(4..8) != Some(b"ftyp") {
                continue;
            }
            return name;
        }
    }
    "unknown binary"
}

fn describe_binary_file(sample: &[u8], file_size: u64) -> String {
    let kind = identify_binary_bytes(sample);
    let size = if file_size >= 1024 * 1024 {
        format!("{:.1} MB", file_size as f64 / (1024.0 * 1024.0))
    } else if file_size >= 1024 {
        format!("{:.1} KB", file_size as f64 / 1024.0)
    } else {
        format!("{file_size} bytes")
    };
    format!("Binary file ({kind}, {size}) — cannot display as text.")
}

/// Up to 5 similar names from the missing file's directory, scored as in
/// Python `_suggest_similar_files` (minus its `difflib` ratio rule).
/// Directory listing is name-sorted before the scan cap, so ties break
/// alphabetically; Python's `ls` order is locale-sorted similarly.
async fn similar_files(resolved: &Path) -> Vec<String> {
    let Some(filename) = resolved.file_name().and_then(|n| n.to_str()) else {
        return Vec::new();
    };
    let dir = resolved.parent().unwrap_or_else(|| Path::new("."));
    let Ok(mut entries) = tokio::fs::read_dir(dir).await else {
        return Vec::new();
    };
    let mut names: Vec<String> = Vec::new();
    while let Ok(Some(entry)) = entries.next_entry().await {
        if let Some(name) = entry.file_name().to_str() {
            names.push(name.to_string());
        }
    }
    names.sort();
    let lower_name = filename.to_lowercase();
    let basename_no_ext = Path::new(filename)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_lowercase();
    let ext = lower_suffix(filename);
    let mut scored: Vec<(i32, String)> = Vec::new();
    for name in names.iter().take(SIMILAR_SCAN_CAP) {
        if name == filename {
            continue;
        }
        let lf = name.to_lowercase();
        let stem = Path::new(name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_lowercase();
        let name_ext = lower_suffix(name);
        let mut score = 0;
        if lf == lower_name {
            score = 100;
        } else if stem == basename_no_ext && !basename_no_ext.is_empty() {
            // Python compares splitext stems; an empty stem (dotfile with
            // no stem) must not match every other empty stem. The stem
            // equality still requires the same basename above.
            score = 90;
        } else if lf.starts_with(&lower_name) || lower_name.starts_with(&lf) {
            score = 70;
        } else if lf.contains(&lower_name) {
            score = 60;
        } else if lower_name.contains(&lf) && lf.chars().count() > 2 {
            score = 40;
        } else if !ext.is_empty() && name_ext == ext {
            let mine: std::collections::HashSet<char> = lower_name.chars().collect();
            let theirs: std::collections::HashSet<char> = lf.chars().collect();
            let shared = mine.intersection(&theirs).count();
            let needed =
                (lower_name.chars().count().max(lf.chars().count()) as f64 * 0.4).ceil() as usize;
            if shared >= needed {
                score = 30;
            }
        }
        if score > 0 {
            scored.push((score, dir.join(name).to_string_lossy().into_owned()));
        }
    }
    scored.sort_by_key(|a| std::cmp::Reverse(a.0));
    scored.into_iter().take(5).map(|(_, path)| path).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_extension_guard() {
        assert!(has_binary_extension("x.PNG"));
        assert!(has_binary_extension("/a/b/photo.jpeg"));
        assert!(has_binary_extension("state.db"));
        assert!(has_binary_extension("state.db-wal"));
        assert!(has_binary_extension("state.sqlite3-shm"));
        assert!(!has_binary_extension("notes.md"));
        assert!(!has_binary_extension("paper.pdf"));
        assert!(!has_binary_extension("report.docx-wal"));
        assert!(!has_binary_extension("/a.b/noext"));
    }

    #[test]
    fn binary_sniff() {
        assert!(!is_likely_binary_bytes(b""));
        assert!(!is_likely_binary_bytes(b"plain text\n"));
        assert!(is_likely_binary_bytes(b"text\x00bin"));
        assert!(is_likely_binary_bytes(&[0xff, 0xfe, 0x41, 0x00]));
        // Incomplete multibyte tail on the sample boundary is still text.
        let mut sample = b"abc".to_vec();
        sample.extend_from_slice(&[0xf0, 0x9f]);
        assert!(!is_likely_binary_bytes(&sample));
        // Invalid byte mid-sample is binary.
        assert!(is_likely_binary_bytes(&[
            b'a', 0xff, b'b', b'c', b'd', b'e'
        ]));
    }

    #[test]
    fn binary_description_names_magic() {
        assert_eq!(
            describe_binary_file(b"\x89PNG\r\n\x1a\nrest", 2048),
            "Binary file (PNG image data, 2.0 KB) — cannot display as text."
        );
        assert_eq!(
            describe_binary_file(b"hello\x00", 12),
            "Binary file (unknown binary, 12 bytes) — cannot display as text."
        );
    }

    #[test]
    fn pagination_clamps() {
        assert_eq!(normalize_read_pagination(0, 0), (1, 1));
        assert_eq!(normalize_read_pagination(-5, 99999), (1, 2000));
        assert_eq!(normalize_read_pagination(3, 10), (3, 10));
    }

    #[test]
    fn assemble_numbers_clamps_and_budgets() {
        let text = "one\ntwo\nthree\n";
        let payload = assemble_text_payload(text.as_bytes(), 14, 1, 2000, 1);
        assert_eq!(payload["content"], json!("1|one\n2|two\n3|three"));
        assert_eq!(payload["total_lines"], json!(3));
        assert_eq!(payload["truncated"], json!(false));

        // Tail read: last 2 lines, numbered from their true positions.
        let tail = assemble_text_payload(text.as_bytes(), 14, 1, 2000, -2);
        assert_eq!(tail["content"], json!("2|two\n3|three"));

        // Long line clamps at MAX_LINE_LENGTH characters.
        let long_line = "x".repeat(MAX_LINE_LENGTH + 10);
        let long_payload =
            assemble_text_payload(long_line.as_bytes(), long_line.len() as u64, 1, 2000, 1);
        assert_eq!(long_payload["truncated_lines"], json!(true));
        assert!(
            long_payload["content"]
                .as_str()
                .unwrap()
                .ends_with("... [truncated]")
        );

        // Char budget trims on a complete-line boundary with continuation.
        let big = (0..60)
            .map(|_| "y".repeat(2000))
            .collect::<Vec<_>>()
            .join("\n");
        let big_payload = assemble_text_payload(big.as_bytes(), big.len() as u64, 1, 2000, 1);
        assert_eq!(big_payload["truncated_by"], json!("bytes"));
        assert!(big_payload["next_offset"].as_i64().unwrap() > 1);
        assert!(big_payload["content"].as_str().unwrap().chars().count() <= MAX_READ_CHARS);
        assert!(
            big_payload["hint"]
                .as_str()
                .unwrap()
                .contains("char read budget")
        );
    }

    #[test]
    fn assemble_empty_and_past_eof() {
        let empty = assemble_text_payload(b"", 0, 1, 2000, 1);
        assert_eq!(empty["hint"], json!("File is empty (0 bytes)."));
        let past = assemble_text_payload(b"a\nb\n", 4, 99, 2000, 99);
        assert_eq!(past["content"], json!(""));
        assert!(
            past["hint"]
                .as_str()
                .unwrap()
                .contains("beyond the end of the file")
        );
    }

    #[test]
    fn conflict_blocks_need_both_sides() {
        let page = "1|<<<<<<< HEAD\n2|ours\n3|=======\n4|theirs\n5|>>>>>>> branch";
        assert_eq!(count_conflict_blocks(page), 1);
        assert_eq!(count_conflict_blocks("1|<<<<<<< only an opener"), 0);
        assert_eq!(count_conflict_blocks("1|prose >>>>>>> not numbered"), 0);
    }

    #[test]
    fn paths_resolve_lexically() {
        let resolved = resolve_path(Path::new("/tmp/base"), "sub/../file.txt");
        assert_eq!(resolved, PathBuf::from("/tmp/base/file.txt"));
        let absolute = resolve_path(Path::new("/tmp/base"), "/etc/hosts");
        assert_eq!(absolute, PathBuf::from("/etc/hosts"));
    }
}
