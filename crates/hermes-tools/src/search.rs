//! `search_files` tool: regex content search and glob file search
//! over the host filesystem, ported from Python `tools/file_tools.py`
//! `search_tool` and the `SearchResult.to_dict` contract in
//! `file_operations_common.py`. Registered name stays Python's
//! `search_files`.
//!
//! Backend: the `ignore` crate's walker (gitignore/hidden aware,
//! directory order sorted for byte-stable discovery) plus the `regex`
//! crate per line — Python shells out to ripgrep; the model-facing
//! payload (pagination, output modes, path-grouped densification,
//! truncation flags) is preserved, the transport is not.
//!
//! Wave 2 subset deviations, deliberate:
//! - No sensitive-file omission filtering, repeated-search loop
//!   guard, macOS protected-folder handling, or not-found caching
//!   (task/session tracking and approval policy live elsewhere).
//! - Binary files (NUL in the first 1000 bytes or a binary extension)
//!   and files over 10 MB are skipped rather than searched.
//! - Match line content is capped at 2000 chars per row.
//! - `modified` order sorts by file mtime, newest first (exact, like
//!   Python; it scans the full tree before paging).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use globset::{GlobBuilder, GlobMatcher};
use hermes_contracts::ToolSpec;
use regex::Regex;
use serde_json::{Map, Value, json};

use crate::file_read::{arg_int, expand_tilde, has_binary_extension, resolve_path};
use crate::registry::{HermesToolRegistry, RegistrationOptions, ToolHandler, handler_fn};

/// Canonical (Python) tool name.
pub const SEARCH_FILES_NAME: &str = "search_files";
/// Python `DEFAULT_SEARCH_LIMIT`.
pub const DEFAULT_SEARCH_LIMIT: i64 = 50;
/// Python `DEFAULT_SEARCH_OFFSET`.
pub const DEFAULT_SEARCH_OFFSET: i64 = 0;

/// Files larger than this are skipped by content search.
pub const MAX_SEARCH_FILE_BYTES: u64 = 10_000_000;
/// Hard cap on collected rows before truncation is declared.
const MAX_COLLECTED_ROWS: usize = 100_000;
/// Per-row content cap in chars.
const MAX_ROW_CONTENT_CHARS: usize = 2000;
const BINARY_SAMPLE_BYTES: usize = 1000;

/// Hand-written JSON schema for `search_files`, ported from Python
/// `SEARCH_FILES_SCHEMA`.
pub fn search_files_spec() -> ToolSpec {
    ToolSpec {
        name: SEARCH_FILES_NAME.to_string(),
        description: "Search file contents or find files by name. Use this instead of grep/rg/find/ls in terminal. Gitignore-aware walker with regex content search; hidden and gitignored files are skipped.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regex for content search; glob (e.g. '*.py', '*config*') for file search."},
                "target": {"type": "string", "enum": ["content", "files"], "description": "'content' searches inside files, 'files' finds files by name.", "default": "content"},
                "path": {"type": "string", "description": "Directory or file to search in.", "default": "."},
                "file_glob": {"type": "string", "description": "Content search only: filter files by pattern (e.g. '*.py')."},
                "limit": {"type": "integer", "description": "Maximum number of results.", "default": DEFAULT_SEARCH_LIMIT},
                "offset": {"type": "integer", "description": "Skip first N results for pagination.", "default": DEFAULT_SEARCH_OFFSET},
                "order": {"type": "string", "enum": ["discovery", "modified"], "description": "File search only: 'discovery' is fast bounded traversal order; 'modified' is exact global newest-first and may scan the full tree.", "default": "discovery"},
                "output_mode": {"type": "string", "enum": ["content", "files_only", "count"], "description": "Content search only: 'content' shows matching lines with line numbers, 'files_only' lists file paths, 'count' shows match counts per file.", "default": "content"},
                "context": {"type": "integer", "description": "Content search only: lines of context before and after each match.", "default": 0}
            },
            "required": ["pattern"]
        }),
    }
}

impl HermesToolRegistry {
    /// Register the `search_files` tool bound to this registry's base dir.
    pub fn register_search_files(&self) -> hermes_contracts::ContractsResult<()> {
        self.register_with_handler_opts(
            search_files_spec(),
            search_handler(self.base_dir().to_path_buf()),
            RegistrationOptions {
                parallel_safe: true,
            },
        )
    }

    /// Register the whole file-tool family (`write_file`, `patch`,
    /// `search_files`) bound to this registry's base dir.
    pub fn register_file_tools(&self) -> hermes_contracts::ContractsResult<()> {
        self.register_file_write()?;
        self.register_file_patch()?;
        self.register_search_files()
    }
}

/// Build the `search_files` handler resolving relative paths under
/// `base_dir`. The walk/scan runs on a blocking thread.
pub fn search_handler(base_dir: PathBuf) -> ToolHandler {
    handler_fn(move |args: Value| {
        let base_dir = base_dir.clone();
        async move {
            let outcome =
                tokio::task::spawn_blocking(move || search_payload(&base_dir, &args)).await;
            Ok(match outcome {
                Ok(payload) => payload,
                Err(error) => error_payload(format!("search_files failed: {error}")),
            })
        }
    })
}

fn error_payload(message: String) -> Value {
    json!({"total_count": 0, "error": message})
}

#[derive(Debug, Clone)]
struct MatchRow {
    path: String,
    line: usize,
    content: String,
    mtime: SystemTime,
}

/// Python `normalize_search_pagination`: offset ≥ 0, limit ≥ 1.
fn normalize_pagination(offset: i64, limit: i64) -> (usize, usize) {
    (
        offset.max(DEFAULT_SEARCH_OFFSET) as usize,
        limit.max(1) as usize,
    )
}

struct WalkOutcome {
    files: Vec<PathBuf>,
    skipped_unreadable: usize,
}

/// Collect candidate files under `root` (itself when a file), in
/// sorted discovery order, honoring ignore rules.
fn collect_files(root: &Path) -> WalkOutcome {
    if root.is_file() {
        return WalkOutcome {
            files: vec![root.to_path_buf()],
            skipped_unreadable: 0,
        };
    }
    let mut files = Vec::new();
    let mut skipped_unreadable = 0usize;
    let walker = ignore::WalkBuilder::new(root)
        .standard_filters(true)
        .sort_by_file_path(|a, b| a.cmp(b))
        .build();
    for entry in walker {
        match entry {
            Ok(entry) => {
                if entry.file_type().is_some_and(|kind| kind.is_file()) {
                    files.push(entry.path().to_path_buf());
                }
            }
            Err(_) => skipped_unreadable += 1,
        }
    }
    WalkOutcome {
        files,
        skipped_unreadable,
    }
}

fn build_matcher(pattern: &str) -> Result<GlobMatcher, String> {
    GlobBuilder::new(pattern)
        .literal_separator(false)
        .build()
        .map(|glob| glob.compile_matcher())
        .map_err(|error| format!("Invalid glob '{pattern}': {error}"))
}

fn glob_matches(matcher: &GlobMatcher, path: &Path, root: &Path) -> bool {
    if matcher.is_match(path) {
        return true;
    }
    if let Some(name) = path.file_name().map(Path::new)
        && matcher.is_match(name)
    {
        return true;
    }
    if let Ok(relative) = path.strip_prefix(root)
        && matcher.is_match(relative)
    {
        return true;
    }
    false
}

fn file_mtime(path: &Path) -> SystemTime {
    std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

fn truncate_row_content(line: &str) -> String {
    line.chars().take(MAX_ROW_CONTENT_CHARS).collect()
}

/// Densify page rows into the path-grouped text block (Python
/// `SearchResult._densify_matches`, lossless for ≥5 rows).
fn densify(rows: &[MatchRow]) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut current_path: Option<&str> = None;
    for row in rows {
        if current_path != Some(row.path.as_str()) {
            out.push(row.path.clone());
            current_path = Some(row.path.as_str());
        }
        out.push(format!("  {}: {}", row.line, row.content.trim_end()));
    }
    out.join("\n")
}

/// Search `args` under `base_dir`; returns the `SearchResult.to_dict`
/// payload. Failures are payloads with an `error` key, never `Err`.
fn search_payload(base_dir: &Path, args: &Value) -> Value {
    let raw_target = args
        .get("target")
        .and_then(Value::as_str)
        .unwrap_or("content");
    let target = match raw_target {
        "grep" => "content",
        "find" => "files",
        other => other,
    };
    if target != "content" && target != "files" {
        return error_payload(format!(
            "Invalid search target '{raw_target}'; expected 'content' or 'files'."
        ));
    }
    let path_arg = match args.get("path") {
        Some(Value::String(text)) if !text.trim().is_empty() => text.as_str(),
        _ => ".",
    };
    let pattern = args.get("pattern").and_then(Value::as_str).unwrap_or("");
    if target != "files" && pattern.is_empty() {
        return error_payload(
            "search_files is missing required argument(s): pattern. The tool was NOT invoked. A content search needs text or a regex to look for; to list files use target='files'.".to_string(),
        );
    }
    let output_mode = args
        .get("output_mode")
        .and_then(Value::as_str)
        .unwrap_or("content");
    if target == "content" && !matches!(output_mode, "content" | "files_only" | "count") {
        return error_payload(format!(
            "Invalid output_mode '{output_mode}'; expected 'content', 'files_only', or 'count'."
        ));
    }
    let order = args
        .get("order")
        .and_then(Value::as_str)
        .unwrap_or("discovery");
    if target == "files" && !matches!(order, "discovery" | "modified") {
        return error_payload(format!(
            "Invalid file search order '{order}'; expected 'discovery' or 'modified'."
        ));
    }
    let (offset, limit) = normalize_pagination(
        arg_int(args.get("offset"), DEFAULT_SEARCH_OFFSET),
        arg_int(args.get("limit"), DEFAULT_SEARCH_LIMIT),
    );
    let context = arg_int(args.get("context"), 0).clamp(0, 100) as usize;

    let root = resolve_path(base_dir, &expand_tilde(path_arg));
    if !root.exists() {
        return error_payload(format!("Path not found: {path_arg}"));
    }
    if !root.is_file() && !root.is_dir() {
        return error_payload(format!("Path not found: {path_arg}"));
    }

    let walk = collect_files(&root);
    let mut finish = |payload: &mut Map<String, Value>, total: usize, truncated: bool| {
        payload.insert("total_count".to_string(), json!(total));
        if truncated {
            payload.insert("truncated".to_string(), Value::Bool(true));
            payload.insert("total_count_is_lower_bound".to_string(), Value::Bool(true));
        }
        if walk.skipped_unreadable > 0 {
            let warning = format!(
                "Skipped {} unreadable path(s) during search.",
                walk.skipped_unreadable
            );
            payload.insert("warning".to_string(), Value::String(warning));
        }
    };

    if target == "files" {
        return files_payload(
            pattern,
            &root,
            &walk.files,
            order,
            offset,
            limit,
            &mut finish,
        );
    }
    content_payload(
        pattern,
        &root,
        &walk.files,
        args.get("file_glob").and_then(Value::as_str),
        output_mode,
        order,
        context,
        offset,
        limit,
        &mut finish,
    )
}

#[allow(clippy::too_many_arguments)]
type FinishFn<'a> = dyn FnMut(&mut Map<String, Value>, usize, bool) + 'a;

fn files_payload(
    pattern: &str,
    root: &Path,
    files: &[PathBuf],
    order: &str,
    offset: usize,
    limit: usize,
    finish: &mut FinishFn<'_>,
) -> Value {
    let matcher = if pattern.is_empty() {
        None
    } else {
        match build_matcher(pattern) {
            Ok(matcher) => Some(matcher),
            Err(message) => return error_payload(message),
        }
    };
    let mut matched: Vec<PathBuf> = Vec::new();
    let mut truncated = false;
    let early_stop = order == "discovery";
    for file in files {
        let hit = match &matcher {
            None => true,
            Some(matcher) => glob_matches(matcher, file, root),
        };
        if hit {
            matched.push(file.clone());
            if early_stop && matched.len() > offset + limit {
                truncated = true;
                break;
            }
        }
    }
    if order == "modified" {
        let mut times: HashMap<PathBuf, SystemTime> =
            matched.iter().map(|p| (p.clone(), file_mtime(p))).collect();
        matched.sort_by(|a, b| times.get(b).cmp(&times.get(a)).then_with(|| a.cmp(b)));
        let _ = &mut times;
    }
    let total = matched.len();
    let page: Vec<Value> = matched
        .iter()
        .skip(offset)
        .take(limit)
        .map(|path| Value::String(path.display().to_string()))
        .collect();
    let mut payload = Map::new();
    finish(&mut payload, total, truncated);
    if !page.is_empty() {
        payload.insert("files".to_string(), Value::Array(page));
    }
    Value::Object(payload)
}

#[allow(clippy::too_many_arguments)]
fn content_payload(
    pattern: &str,
    root: &Path,
    files: &[PathBuf],
    file_glob: Option<&str>,
    output_mode: &str,
    order: &str,
    context: usize,
    offset: usize,
    limit: usize,
    finish: &mut FinishFn<'_>,
) -> Value {
    let regex = match Regex::new(pattern) {
        Ok(regex) => regex,
        Err(error) => return error_payload(format!("Invalid regex '{pattern}': {error}")),
    };
    let glob = match file_glob {
        Some(glob_pattern) => match build_matcher(glob_pattern) {
            Ok(matcher) => Some(matcher),
            Err(message) => return error_payload(message),
        },
        None => None,
    };
    let count_only = output_mode == "count";
    let early_stop = order == "discovery" && !count_only;
    let mut rows: Vec<MatchRow> = Vec::new();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut files_with_match: Vec<String> = Vec::new();
    let mut truncated = false;

    'outer: for file in files {
        if let Some(matcher) = &glob
            && !glob_matches(matcher, file, root)
        {
            continue;
        }
        let metadata = match std::fs::metadata(file) {
            Ok(metadata) if metadata.len() <= MAX_SEARCH_FILE_BYTES => metadata,
            _ => continue,
        };
        if has_binary_extension(&file.to_string_lossy()) {
            continue;
        }
        let bytes = match std::fs::read(file) {
            Ok(bytes) => bytes,
            Err(_) => continue,
        };
        let sample = &bytes[..bytes.len().min(BINARY_SAMPLE_BYTES)];
        if sample.contains(&0) {
            continue;
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };
        let display = file.display().to_string();
        let mtime = metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        let lines: Vec<&str> = text.lines().collect();
        let mut match_lines: BTreeSet<usize> = BTreeSet::new();
        for (index, line) in lines.iter().enumerate() {
            if regex.is_match(line) {
                match_lines.insert(index);
            }
        }
        if match_lines.is_empty() {
            continue;
        }
        *counts.entry(display.clone()).or_insert(0) += match_lines.len();
        if !files_with_match.contains(&display) {
            files_with_match.push(display.clone());
        }
        if !count_only {
            let mut row_lines: BTreeSet<usize> = BTreeSet::new();
            for &index in &match_lines {
                let from = index.saturating_sub(context);
                let to = (index + context).min(lines.len().saturating_sub(1));
                for row_index in from..=to {
                    row_lines.insert(row_index);
                }
            }
            for row_index in row_lines {
                rows.push(MatchRow {
                    path: display.clone(),
                    line: row_index + 1,
                    content: truncate_row_content(lines[row_index]),
                    mtime,
                });
                if rows.len() > MAX_COLLECTED_ROWS {
                    truncated = true;
                    break 'outer;
                }
            }
            let over_page = if output_mode == "files_only" {
                files_with_match.len() > offset + limit
            } else {
                rows.len() > offset + limit
            };
            if early_stop && over_page {
                truncated = true;
                break;
            }
        }
    }

    let mut payload = Map::new();
    if count_only {
        let total: usize = counts.values().sum();
        finish(&mut payload, total, truncated);
        if !counts.is_empty() {
            payload.insert(
                "counts".to_string(),
                Value::Object(
                    counts
                        .into_iter()
                        .map(|(path, count)| (path, json!(count)))
                        .collect(),
                ),
            );
        }
        return Value::Object(payload);
    }
    if order == "modified" {
        rows.sort_by(|a, b| {
            b.mtime
                .cmp(&a.mtime)
                .then(a.path.cmp(&b.path))
                .then(a.line.cmp(&b.line))
        });
        let mut seen: Vec<String> = Vec::new();
        for row in &rows {
            if !seen.contains(&row.path) {
                seen.push(row.path.clone());
            }
        }
        files_with_match = seen;
    }
    if output_mode == "files_only" {
        let total = files_with_match.len();
        let page: Vec<Value> = files_with_match
            .into_iter()
            .skip(offset)
            .take(limit)
            .map(Value::String)
            .collect();
        finish(&mut payload, total, truncated);
        if !page.is_empty() {
            payload.insert("files".to_string(), Value::Array(page));
        }
        return Value::Object(payload);
    }
    // output_mode == "content"
    if rows.len() > offset + limit {
        truncated = true;
    }
    let total = rows.len();
    let page_end = (offset + limit).min(rows.len());
    let page: &[MatchRow] = if offset < rows.len() {
        &rows[offset..page_end]
    } else {
        &[]
    };
    finish(&mut payload, total, truncated);
    if !page.is_empty() {
        if page.len() >= 5 {
            payload.insert(
                "matches_format".to_string(),
                Value::String(
                    "path-grouped: each file path on its own line, followed by indented '<line>: <content>' rows for matches in that file".to_string(),
                ),
            );
            payload.insert("matches_text".to_string(), Value::String(densify(page)));
        } else {
            payload.insert(
                "matches".to_string(),
                Value::Array(
                    page.iter()
                        .map(|row| {
                            json!({"path": row.path, "line": row.line, "content": row.content})
                        })
                        .collect(),
                ),
            );
        }
    }
    Value::Object(payload)
}
