//! `write_file` and `patch` tools: atomic whole-file writes and
//! targeted find-and-replace edits over the host filesystem, ported
//! from Python `tools/file_tools.py` (`write_file_tool` / `patch_tool`)
//! plus `ShellFileOperations.write_file` / `patch_replace` semantics
//! (native-path subset). Registered names stay Python's: `write_file`
//! and `patch`.
//!
//! Wave 2 subset — deviations from Python, deliberate:
//! - Patch matching is exact (after LF normalization), not Python's
//!   9-strategy fuzzy matcher. The unique-match rule is preserved:
//!   zero occurrences is an error (with already-applied detection),
//!   multiple occurrences refuse unless `replace_all=true`. The V4A
//!   `patch` shape is refused with a teaching error instead of parsed.
//! - No syntax/lint gates, LSP diagnostics, stale-write/read-tracking
//!   guards, sensitive-path or approval checks (those belong to the
//!   Wave 2 security crate and the agent loop), and no sandbox/remote
//!   backends — host paths under the registry base dir only, relative
//!   paths resolved lexically as in `read_file`.
//! - Non-UTF-8 files are decoded lossily for patching (Python
//!   round-trips arbitrary bytes via surrogateescape).
//! - The internal-content refusal covers line-numbered `read_file`
//!   display text; Python's additional dedup-status-text check rides
//!   with read tracking, which Wave 1 did not implement.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use hermes_contracts::ToolSpec;
use serde_json::{Map, Value, json};

use crate::file_read::{expand_tilde, resolve_path};
use crate::registry::{HermesToolRegistry, ToolHandler, handler_fn};

/// Canonical (Python) tool name for whole-file writes.
pub const WRITE_FILE_NAME: &str = "write_file";
/// Canonical (Python) tool name for find-and-replace edits.
pub const PATCH_NAME: &str = "patch";

const UTF8_BOM: &[u8] = &[0xEF, 0xBB, 0xBF];

/// Hand-written JSON schema for `write_file`, ported from Python
/// `WRITE_FILE_SCHEMA` with the unimplemented guards removed from the
/// description (no read-tracking refusal, no syntax auto-checks).
pub fn file_write_spec() -> ToolSpec {
    ToolSpec {
        name: WRITE_FILE_NAME.to_string(),
        description: "Write content to a file, completely replacing existing content. Use this instead of echo/cat heredoc in terminal. Creates parent directories automatically. Writes atomically (temp file + rename) and verifies the on-disk bytes (verified:true). OVERWRITES the entire file — use 'patch' for targeted edits.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to write (will be created if it doesn't exist, overwritten if it does)"},
                "content": {"type": "string", "description": "Complete content to write to the file"}
            },
            "required": ["path", "content"]
        }),
    }
}

/// Hand-written JSON schema for `patch`, ported from Python
/// `PATCH_SCHEMA` (replace shape only).
pub fn file_patch_spec() -> ToolSpec {
    ToolSpec {
        name: PATCH_NAME.to_string(),
        description: "Targeted find-and-replace edits in files. Use this instead of sed/awk in terminal. Finds a unique string and replaces it. Returns a unified diff.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to edit."},
                "old_string": {"type": "string", "description": "Exact text to find and replace. Must be unique in the file unless replace_all=true. Include surrounding context lines to ensure uniqueness."},
                "new_string": {"type": "string", "description": "Changed replacement text; it must differ from old_string. Pass empty string '' to delete the matched text."},
                "replace_all": {"type": "boolean", "description": "Replace all occurrences instead of requiring a unique match", "default": false}
            },
            "required": ["path", "old_string", "new_string"]
        }),
    }
}

impl HermesToolRegistry {
    /// Register the `write_file` tool bound to this registry's base dir.
    pub fn register_file_write(&self) -> hermes_contracts::ContractsResult<()> {
        self.register_with_handler(
            file_write_spec(),
            file_write_handler(self.base_dir().to_path_buf()),
        )
    }

    /// Register the `patch` tool bound to this registry's base dir.
    pub fn register_file_patch(&self) -> hermes_contracts::ContractsResult<()> {
        self.register_with_handler(
            file_patch_spec(),
            file_patch_handler(self.base_dir().to_path_buf()),
        )
    }
}

/// Build the `write_file` handler resolving relative paths under `base_dir`.
pub fn file_write_handler(base_dir: PathBuf) -> ToolHandler {
    handler_fn(move |args: Value| {
        let base_dir = base_dir.clone();
        async move { Ok(write_file_payload(&base_dir, &args)) }
    })
}

/// Build the `patch` handler resolving relative paths under `base_dir`.
pub fn file_patch_handler(base_dir: PathBuf) -> ToolHandler {
    handler_fn(move |args: Value| {
        let base_dir = base_dir.clone();
        async move { Ok(patch_payload(&base_dir, &args)) }
    })
}

fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// True when content is dominated by `read_file`'s `LINE_NUM|CONTENT`
/// display (≥60% of non-empty lines are numbered, consecutively) —
/// Python `_looks_like_read_file_line_numbered_content`.
fn looks_like_read_file_display(content: &str) -> bool {
    let lines: Vec<&str> = content
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    if lines.len() < 2 {
        return false;
    }
    let mut numbered: Vec<i64> = Vec::new();
    for line in &lines {
        let trimmed = line.trim_start();
        if let Some((prefix, _)) = trimmed.split_once('|')
            && let Ok(number) = prefix.parse::<i64>()
        {
            numbered.push(number);
        }
    }
    if numbered.len() < 2 || (numbered.len() as f64 / lines.len() as f64) < 0.6 {
        return false;
    }
    let consecutive = numbered
        .windows(2)
        .filter(|pair| pair[1] == pair[0] + 1)
        .count();
    consecutive >= numbered.len() - 1
}

fn write_error_payload(message: String, resolved: Option<&Path>) -> Value {
    let mut payload = Map::new();
    payload.insert("bytes_written".to_string(), json!(0));
    payload.insert("dirs_created".to_string(), Value::Bool(false));
    payload.insert("error".to_string(), Value::String(message));
    if let Some(resolved) = resolved {
        payload.insert(
            "resolved_path".to_string(),
            Value::String(resolved.display().to_string()),
        );
    }
    Value::Object(payload)
}

/// Normalize every line ending in `content` to `\n` or `\r\n`.
fn normalize_line_endings(content: &str, ending: &str) -> String {
    let lf = content.replace("\r\n", "\n").replace('\r', "\n");
    if ending == "\r\n" {
        lf.replace('\n', "\r\n")
    } else {
        lf
    }
}

/// `"\\r\\n"` when the text uses CRLF, else `None` (Python
/// `_detect_line_ending`).
fn detect_line_ending(content: &str) -> Option<&'static str> {
    if content.contains("\r\n") {
        Some("\r\n")
    } else {
        None
    }
}

/// Atomically write `bytes` to `path`: parent directories are created,
/// bytes land in a temp file in the destination directory, are synced,
/// and rename over the target. Returns whether parent directories had
/// to be created. An existing target's permissions are preserved;
/// new files get `0644` (modulo the temp file's `0600` replaced on
/// unix — see below).
pub(crate) fn atomic_write(path: &Path, bytes: &[u8]) -> std::io::Result<bool> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    let dirs_created = match parent {
        Some(parent) => {
            let existed = parent.exists();
            std::fs::create_dir_all(parent)?;
            !existed
        }
        None => false,
    };
    let dir = parent.unwrap_or_else(|| Path::new("."));
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    temp.write_all(bytes)?;
    temp.as_file_mut().sync_all()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = match std::fs::metadata(path) {
            Ok(metadata) => metadata.permissions().mode() & 0o777,
            Err(_) => 0o644,
        };
        std::fs::set_permissions(temp.path(), std::fs::Permissions::from_mode(mode))?;
    }
    temp.persist(path).map_err(|error| error.error)?;
    Ok(dirs_created)
}

/// Write `args` (`path`, `content`) under `base_dir` and return the
/// Python `WriteResult.to_dict` payload (plus `resolved_path` /
/// `files_modified`, as `write_file_tool` stamps). Failures are
/// payloads with an `error` key, never `Err`.
fn write_file_payload(base_dir: &Path, args: &Value) -> Value {
    let Some(path_arg) = args.get("path").and_then(Value::as_str) else {
        return write_error_payload(
            "write_file: missing required field 'path'. Re-emit the tool call with both 'path' and 'content' set.".to_string(),
            None,
        );
    };
    if path_arg.trim().is_empty() {
        return write_error_payload(
            "write_file: missing required field 'path'. Re-emit the tool call with both 'path' and 'content' set.".to_string(),
            None,
        );
    }
    let Some(content_value) = args.get("content") else {
        return write_error_payload(
            "write_file: missing required field 'content'. The tool call included a path but no content argument — this is almost always a dropped-arg bug under context pressure. Re-emit the tool call with the full content payload, or use execute_code with hermes_tools.write_file() for very large files.".to_string(),
            None,
        );
    };
    let Some(content) = content_value.as_str() else {
        return write_error_payload(
            format!(
                "write_file: 'content' must be a string, got {}.",
                json_kind(content_value)
            ),
            None,
        );
    };
    let resolved = resolve_path(base_dir, &expand_tilde(path_arg));
    if looks_like_read_file_display(content) {
        return write_error_payload(
            "Refusing to write internal read_file display text as file content. Strip read_file line-number prefixes or reconstruct the intended file contents before writing.".to_string(),
            Some(&resolved),
        );
    }
    if resolved.is_dir() {
        return write_error_payload(
            format!("Failed to write file: {path_arg}: Is a directory"),
            Some(&resolved),
        );
    }
    // Probe the existing target for BOM / line-ending preservation
    // (Python `_probe_write_target`): models send bare-LF, BOM-less text.
    let (has_bom, original_ending) = match std::fs::read(&resolved) {
        Ok(existing) => (
            existing.starts_with(UTF8_BOM),
            detect_line_ending(&String::from_utf8_lossy(&existing)),
        ),
        Err(_) => (false, None),
    };
    let mut body = content.to_string();
    if original_ending == Some("\r\n") {
        body = normalize_line_endings(&body, "\r\n");
    }
    if has_bom && !body.starts_with('\u{feff}') {
        body.insert(0, '\u{feff}');
    }
    let bytes = body.as_bytes();
    let dirs_created = match atomic_write(&resolved, bytes) {
        Ok(created) => created,
        Err(error) => {
            return write_error_payload(format!("Failed to write file: {error}"), Some(&resolved));
        }
    };
    // Verify the intended bytes landed (Python `_verify_written_hash`:
    // a mismatch is a hard error, never a flag).
    match std::fs::read(&resolved) {
        Ok(on_disk) if on_disk.as_slice() == bytes => {}
        Ok(_) => {
            return write_error_payload(
                format!(
                    "Write verification failed for {}: on-disk content differs from intended write",
                    resolved.display()
                ),
                Some(&resolved),
            );
        }
        Err(error) => {
            return write_error_payload(
                format!(
                    "Write verification failed for {}: {error}",
                    resolved.display()
                ),
                Some(&resolved),
            );
        }
    }
    let mut payload = Map::new();
    payload.insert("bytes_written".to_string(), json!(bytes.len()));
    payload.insert("dirs_created".to_string(), Value::Bool(dirs_created));
    payload.insert("verified".to_string(), Value::Bool(true));
    payload.insert(
        "resolved_path".to_string(),
        Value::String(resolved.display().to_string()),
    );
    payload.insert(
        "files_modified".to_string(),
        json!([resolved.display().to_string()]),
    );
    Value::Object(payload)
}

fn patch_error_payload(message: String) -> Value {
    json!({"success": false, "error": message})
}

/// Patch `args` (`path`, `old_string`, `new_string`, optional
/// `replace_all`) under `base_dir`; returns the Python
/// `PatchResult.to_dict` payload. Failures are payloads with an
/// `error` key and `success: false`, never `Err`.
fn patch_payload(base_dir: &Path, args: &Value) -> Value {
    if args.get("patch").is_some_and(|value| value.is_string()) && args.get("old_string").is_none()
    {
        return patch_error_payload(
            "V4A patch format is not supported by this build. Re-emit as path/old_string/new_string (replace_all=true for multiple matches).".to_string(),
        );
    }
    let Some(path_arg) = args
        .get("path")
        .and_then(Value::as_str)
        .filter(|path| !path.trim().is_empty())
    else {
        return patch_error_payload("path required".to_string());
    };
    let (Some(old_string), Some(new_string)) = (
        args.get("old_string").and_then(Value::as_str),
        args.get("new_string").and_then(Value::as_str),
    ) else {
        return patch_error_payload("old_string and new_string required".to_string());
    };
    if old_string.is_empty() {
        return patch_error_payload("old_string must not be empty".to_string());
    }
    if old_string == new_string {
        return patch_error_payload("old_string and new_string must differ".to_string());
    }
    let replace_all = args
        .get("replace_all")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let resolved = resolve_path(base_dir, &expand_tilde(path_arg));
    let data = match std::fs::read(&resolved) {
        Ok(data) => data,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return patch_error_payload(format!("Failed to read file: {path_arg}"));
        }
        Err(error) => {
            return patch_error_payload(format!("Failed to read file: {path_arg}: {error}"));
        }
    };
    let has_bom = data.starts_with(UTF8_BOM);
    let raw_text = String::from_utf8_lossy(&data).into_owned();
    let bomless = raw_text.strip_prefix('\u{feff}').unwrap_or(&raw_text);
    let file_ending = detect_line_ending(bomless);
    // Match and diff on LF-normalized text (models send bare-LF
    // old/new strings; CRLF files stay consistent via the ending
    // normalization on write).
    let match_content = normalize_line_endings(bomless, "\n");
    let old_lf = normalize_line_endings(old_string, "\n");
    let new_lf = normalize_line_endings(new_string, "\n");

    let match_count = match_content.matches(&old_lf).count();
    if match_count == 0 {
        // Already-applied detection (Python `_no_match_result`): a
        // re-sent edit that already landed is a success-shaped no-op.
        if !new_lf.is_empty() && match_content.contains(&new_lf) && !match_content.contains(&old_lf)
        {
            return json!({
                "success": true,
                "no_change": true,
                "note": format!(
                    "File already contains the target text — the edit appears to be already applied to {path_arg}. No write performed; do not re-send this patch."
                ),
                "resolved_path": resolved.display().to_string(),
            });
        }
        return patch_error_payload(format!("Could not find match for old_string in {path_arg}"));
    }
    if match_count > 1 && !replace_all {
        return patch_error_payload(format!(
            "old_string occurs {match_count} times in {path_arg}; it must be unique unless replace_all=true. Include surrounding context lines to ensure uniqueness."
        ));
    }
    let new_content_lf = if replace_all {
        match_content.replace(&old_lf, &new_lf)
    } else {
        match_content.replacen(&old_lf, &new_lf, 1)
    };
    let mut body = match file_ending {
        Some(ending) => normalize_line_endings(&new_content_lf, ending),
        None => new_content_lf.clone(),
    };
    if has_bom {
        body.insert(0, '\u{feff}');
    }
    if let Err(error) = atomic_write(&resolved, body.as_bytes()) {
        return patch_error_payload(format!("Failed to write changes: {error}"));
    }
    // Post-write verification (Python `_verify_patch_persisted`):
    // re-read and compare after BOM/ending normalization.
    match std::fs::read(&resolved) {
        Ok(on_disk) => {
            let disk_text = String::from_utf8_lossy(&on_disk).into_owned();
            let disk_bomless = disk_text.strip_prefix('\u{feff}').unwrap_or(&disk_text);
            if normalize_line_endings(disk_bomless, "\n") != new_content_lf {
                return patch_error_payload(format!(
                    "Post-write verification failed for {path_arg}: on-disk content differs from intended write. The patch did not persist. Re-read the file and try again."
                ));
            }
        }
        Err(_) => {
            return patch_error_payload(format!(
                "Post-write verification failed: could not re-read {path_arg}"
            ));
        }
    }
    let diff = unified_diff(&match_content, &new_content_lf, path_arg);
    let mut payload = Map::new();
    payload.insert("success".to_string(), Value::Bool(true));
    if !diff.is_empty() {
        payload.insert("diff".to_string(), Value::String(diff));
    }
    payload.insert(
        "files_modified".to_string(),
        json!([resolved.display().to_string()]),
    );
    payload.insert(
        "resolved_path".to_string(),
        Value::String(resolved.display().to_string()),
    );
    Value::Object(payload)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiffOp {
    Equal(usize, usize), // (old index, new index)
    Delete(usize),
    Insert(usize),
}

/// Unified diff with 3 context lines (Python `difflib.unified_diff`
/// shape: `--- path` / `+++ path` headers, `@@ -start,len +start,len @@`
/// hunks with difflib's range formatting). LCS over lines; pathological
/// inputs fall back to a single whole-file hunk.
pub fn unified_diff(old: &str, new: &str, path: &str) -> String {
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    let ops: Vec<DiffOp> = if (old_lines.len() as u64) * (new_lines.len() as u64) > 9_000_000 {
        let mut ops: Vec<DiffOp> = (0..old_lines.len()).map(DiffOp::Delete).collect();
        ops.extend((0..new_lines.len()).map(DiffOp::Insert));
        ops
    } else {
        lcs_ops(&old_lines, &new_lines)
    };
    if ops.iter().all(|op| matches!(op, DiffOp::Equal(..))) {
        return String::new();
    }
    const CONTEXT: usize = 3;
    // File positions (old index, new index) at each op boundary.
    let mut positions: Vec<(usize, usize)> = Vec::with_capacity(ops.len() + 1);
    let (mut old_pos, mut new_pos) = (0usize, 0usize);
    positions.push((old_pos, new_pos));
    for op in &ops {
        match op {
            DiffOp::Equal(..) => {
                old_pos += 1;
                new_pos += 1;
            }
            DiffOp::Delete(_) => old_pos += 1,
            DiffOp::Insert(_) => new_pos += 1,
        }
        positions.push((old_pos, new_pos));
    }

    let mut out = format!("--- {path}\n+++ {path}\n");
    let mut index = 0;
    while index < ops.len() {
        if matches!(ops[index], DiffOp::Equal(..)) {
            index += 1;
            continue;
        }
        // First change of a hunk: include up to CONTEXT preceding equals
        // (everything before index is Equal by construction).
        let group_start = index.saturating_sub(CONTEXT);
        let mut last_change = index;
        let mut scan = index + 1;
        while scan < ops.len() {
            match ops[scan] {
                DiffOp::Equal(..) => {
                    if scan - last_change > CONTEXT * 2 {
                        break;
                    }
                }
                _ => last_change = scan,
            }
            scan += 1;
        }
        let group_end = (last_change + 1 + CONTEXT).min(ops.len());
        let (old_begin, new_begin) = positions[group_start];
        let (old_end, new_end) = positions[group_end];
        out.push_str(&format!(
            "@@ -{} +{} @@\n",
            format_range(old_begin, old_end - old_begin),
            format_range(new_begin, new_end - new_begin)
        ));
        for op in &ops[group_start..group_end] {
            match *op {
                DiffOp::Equal(old_index, _) => {
                    out.push(' ');
                    out.push_str(old_lines[old_index]);
                    out.push('\n');
                }
                DiffOp::Delete(old_index) => {
                    out.push('-');
                    out.push_str(old_lines[old_index]);
                    out.push('\n');
                }
                DiffOp::Insert(new_index) => {
                    out.push('+');
                    out.push_str(new_lines[new_index]);
                    out.push('\n');
                }
            }
        }
        index = group_end;
    }
    out
}

fn lcs_ops(old_lines: &[&str], new_lines: &[&str]) -> Vec<DiffOp> {
    let (n, m) = (old_lines.len(), new_lines.len());
    // dp[i][j] = LCS length of old[i..] and new[j..], row-major (n+1)x(m+1).
    let width = m + 1;
    let mut dp = vec![0usize; (n + 1) * width];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i * width + j] = if old_lines[i] == new_lines[j] {
                dp[(i + 1) * width + j + 1] + 1
            } else {
                dp[(i + 1) * width + j].max(dp[i * width + j + 1])
            };
        }
    }
    let mut ops = Vec::with_capacity(n + m);
    let (mut i, mut j) = (0, 0);
    while i < n && j < m {
        if old_lines[i] == new_lines[j] {
            ops.push(DiffOp::Equal(i, j));
            i += 1;
            j += 1;
        } else if dp[(i + 1) * width + j] >= dp[i * width + j + 1] {
            ops.push(DiffOp::Delete(i));
            i += 1;
        } else {
            ops.push(DiffOp::Insert(j));
            j += 1;
        }
    }
    while i < n {
        ops.push(DiffOp::Delete(i));
        i += 1;
    }
    while j < m {
        ops.push(DiffOp::Insert(j));
        j += 1;
    }
    ops
}

/// difflib `_format_range_unified`: a length-1 range prints bare;
/// a length-0 range prints the line before.
fn format_range(start: usize, len: usize) -> String {
    let beginning = start + 1;
    if len == 1 {
        beginning.to_string()
    } else if len == 0 {
        format!("{},0", beginning - 1)
    } else {
        format!("{beginning},{len}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_basic_replace() {
        let diff = unified_diff("a\nb\nc\nd\ne\nf\ng\n", "a\nB\nc\nd\ne\nf\ng\n", "f.txt");
        assert!(diff.starts_with("--- f.txt\n+++ f.txt\n"), "{diff}");
        // Change at line 2 of 7: 1 leading + 3 trailing context lines.
        assert!(diff.contains("@@ -1,5 +1,5 @@\n"), "{diff}");
        assert!(diff.contains("-b\n+B\n"), "{diff}");
        assert!(diff.contains(" a\n"), "{diff}");
        assert!(diff.contains(" e\n"), "{diff}");
        assert!(!diff.contains(" f\n"), "{diff}");
    }

    #[test]
    fn diff_two_hunks_far_apart() {
        let old: Vec<String> = (0..20).map(|i| format!("line{i}")).collect();
        let mut new = old.clone();
        new[1] = "changed1".to_string();
        new[18] = "changed18".to_string();
        let diff = unified_diff(&old.join("\n"), &new.join("\n"), "f.txt");
        assert_eq!(diff.matches("@@").count(), 4, "{diff}"); // 2 headers x "@@ -.. +.. @@"
        assert!(diff.contains("-line1\n+changed1"));
        assert!(diff.contains("-line18\n+changed18"));
    }
}
