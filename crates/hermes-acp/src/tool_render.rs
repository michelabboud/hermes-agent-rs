//! Tool-call rendering for ACP wire updates: titles, start content,
//! locations, completion formatters, failure detection, and plan
//! updates. Ports the semantics of upstream `acp_adapter/tools.py`
//! (`build_tool_title`, `build_tool_start`, `build_tool_complete`,
//! `build_tool_abandoned`, `extract_locations`,
//! `_tool_result_failed`, the per-tool completion formatters, and
//! the generic structured formatter) plus the preview builders of
//! `agent/display.py` (`build_tool_preview` and friends) and the
//! todo-plan translation of `acp_adapter/events.py`.
//!
//! Deliberate divergences, both in the safe direction:
//!
//! - `browser_type` typed text and `browser_exec` code are never
//!   previewed (upstream redacts them first; suppressing the
//!   preview entirely can never leak a typed secret into a title).
//! - Shell previews (`terminal`/`execute_code`) run through
//!   `sanitize_command_for_display` before summarisation, as
//!   upstream `_preview_shell` does: credentials in the command
//!   are replaced with `***` wholesale (upstream's
//!   `redact_sensitive_text` keeps a token head/tail) and hidden
//!   characters/padding are made visible, so a secret embedded in
//!   a command can never ride the ≤80-char title preview.
//! - Arguments are redacted field-aware before any rendering or
//!   truncation, centrally in [`build_start_render`] /
//!   [`build_tool_complete`] (live and replay paths share both):
//!   `terminal` commands run through the display sanitizer,
//!   `execute_code` code through credential masking, browser
//!   fill/typed fields are suppressed outright, and secret-named
//!   keys plus secret-shaped strings are masked in every emitted
//!   field class (title, content, locations, raw input/output).
//!   Completions also scrub exact secret argument values from the
//!   result text, so a tool echoing its fill/key cannot ride the
//!   completion content or `rawOutput`.
//! - Edit diff/snapshot content blocks (`write_file`/`patch`/
//!   `skill_manage` approval diffs, skill_manage start/completion
//!   diffs) are a named follow-on: the Rust loop has no edit
//!   snapshot capture yet, so those tools render their text
//!   builders/formatters instead of invented diffs. The
//!   [`crate::types::ToolCallContent::Diff`] wire variant exists.

use hermes_agent::turn_factory::base64url_decode;
use serde_json::{Map, Value};

use crate::types::{AgentPlanUpdate, PlanEntry, ToolCallContent, ToolCallLocation};

/// Parsed tool arguments as an object map (upstream `Args`).
pub type Args = Map<String, Value>;

/// One rendered tool-call start: title, content, locations, and
/// raw input, mirroring upstream `build_tool_start`'s fields.
#[derive(Debug, Clone, PartialEq)]
pub struct StartRender {
    /// `<tool_name>: <preview>` or the bare tool name.
    pub title: String,
    /// Start content blocks, when the tool has any.
    pub content: Option<Vec<ToolCallContent>>,
    /// File locations when the arguments carry a `path`.
    pub locations: Vec<ToolCallLocation>,
    /// Parsed raw arguments (unknown tools only, upstream).
    pub raw_input: Option<Value>,
}

/// One rendered tool-call completion (upstream
/// `build_tool_complete`): terminal status, formatted content,
/// and the raw-output suppression rule.
#[derive(Debug, Clone, PartialEq)]
pub struct CompleteRender {
    /// `true` when the call closed as `failed`.
    pub failed: bool,
    /// Completion content blocks (`None` only for successful
    /// `web_extract`, upstream errors-only rule).
    pub content: Option<Vec<ToolCallContent>>,
    /// Raw result text for unpolished unstructured tools.
    pub raw_output: Option<Value>,
}

// --- small shared helpers (upstream tools.py) --------------------------------

/// Python truthiness for JSON values: `null`/`false`/`0`/`""`/`[]`/
/// `{}` are falsy, everything else truthy.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `data.get(key)` truthiness (missing key is falsy).
fn ftruthy(data: &Args, key: &str) -> bool {
    data.get(key).is_some_and(truthy)
}

/// Python `str(value)` approximation for display paths: `None`/
/// `True`/`False` spellings, numbers plain, strings verbatim,
/// containers as compact JSON.
fn py_str(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// `str(data[key])` when truthy, else `""` (upstream `_arg` with a
/// single key and empty default).
fn fstr(data: &Args, key: &str) -> String {
    match data.get(key) {
        Some(v) if truthy(v) => py_str(v),
        _ => String::new(),
    }
}

/// First truthy `data[key]` over `keys` as a stripped string,
/// else `default` (upstream `_arg`).
fn arg_str(data: &Args, keys: &[&str], default: &str) -> String {
    for key in keys {
        if let Some(v) = data.get(*key)
            && truthy(v)
        {
            let s = py_str(v);
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    default.to_string()
}

/// First truthy `data[key]` over `keys` (upstream `_first`),
/// returned as a display string via [`py_str`].
fn first_str(data: &Args, keys: &[&str], default: &str) -> String {
    for key in keys {
        if let Some(v) = data.get(*key)
            && truthy(v)
        {
            return py_str(v);
        }
    }
    default.to_string()
}

/// Non-empty-after-strip string (upstream `_nonempty`).
fn nonempty(text: Option<&str>) -> Option<String> {
    text.filter(|t| !t.trim().is_empty()).map(str::to_string)
}

/// `"{count} {word}"` with plural suffix unless count is 1
/// (upstream `_plural`).
fn plural(count: i64, word: &str, suffix: &str) -> String {
    format!("{count} {word}{}", if count != 1 { suffix } else { "" })
}

/// Thousands-separated integer (Python `f"{n:,}"`).
fn comma(n: i64) -> String {
    let sign = if n < 0 { "-" } else { "" };
    let digits = n.unsigned_abs().to_string();
    let bytes = digits.as_bytes();
    let mut out = String::from(sign);
    for (i, b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(*b as char);
    }
    out
}

/// Integer value of a JSON number, when integral (upstream
/// `isinstance(v, int)` checks; booleans are not ints here —
/// Python `True` is an `int`, but tool payloads do not rely on
/// that coincidence in the ported paths).
fn as_int(value: &Value) -> Option<i64> {
    match value {
        Value::Number(n) => n
            .as_i64()
            .or_else(|| n.as_u64().and_then(|u| i64::try_from(u).ok())),
        _ => None,
    }
}

/// Decode a JSON string; undecodable strings yield `None`. Falls
/// back to decoding the first JSON value so payloads with a
/// trailing human hint (`{...}\n\n[Hint: ...]`) keep the
/// structured path (upstream `_json_loads_maybe`).
fn json_loads_maybe(text: &str) -> Option<Value> {
    if let Ok(v) = serde_json::from_str::<Value>(text) {
        return Some(v);
    }
    let mut stream = serde_json::Deserializer::from_str(text.trim_start()).into_iter::<Value>();
    match stream.next() {
        Some(Ok(v)) => Some(v),
        _ => None,
    }
}

/// Tool-call arguments as an object: JSON strings are decoded
/// (undecodable → `{"raw": ...}`), non-objects become `{}` —
/// upstream `coerce_tool_args`. The observer seam already hands
/// a parsed [`Value`]; this normalises it (and fragment-parsed
/// values) to the object map the builders index.
pub fn coerce_tool_args(raw: &Value) -> Args {
    match raw {
        Value::String(text) => match serde_json::from_str::<Value>(text) {
            Ok(Value::Object(map)) => map,
            Ok(_) => Args::new(),
            Err(_) => {
                let mut map = Args::new();
                map.insert("raw".to_string(), Value::String(text.clone()));
                map
            }
        },
        Value::Object(map) => map.clone(),
        _ => Args::new(),
    }
}

/// Pretty JSON for argument echoes (upstream `_args_json`).
fn args_json(arguments: &Value) -> String {
    serde_json::to_string_pretty(arguments).unwrap_or_else(|_| py_str(arguments))
}

/// Char-based truncation with upstream tail note (upstream
/// `_truncate_text`, limit 5000 by default).
fn truncate_text(text: &str, limit: usize) -> String {
    let count = text.chars().count();
    if count <= limit {
        return text.to_string();
    }
    let keep = limit.saturating_sub(100);
    let head: String = text.chars().take(keep).collect();
    format!("{head}\n... ({count} chars total, truncated)")
}

/// Markdown fence that template backticks in the text cannot
/// break (upstream `_fenced_text`).
fn fenced_text(text: &str, language: &str) -> String {
    let longest = text
        .split('`')
        .skip(1)
        .step_by(2)
        .map(|part| part.chars().count())
        .max()
        .unwrap_or(0);
    let fence = "`".repeat((longest + 1).max(3));
    format!("{fence}{language}\n{text}\n{fence}")
}

/// Collapse whitespace runs to single spaces (upstream
/// `display._oneline`).
fn oneline(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Tail-truncate to `limit` chars with `...`; `0` means
/// unlimited; the result never exceeds `limit` (upstream
/// `display._tail_trunc`).
fn tail_trunc(text: &str, limit: usize) -> String {
    if limit == 0 || text.chars().count() <= limit {
        return text.to_string();
    }
    if limit <= 3 {
        return ".".repeat(limit);
    }
    let head: String = text.chars().take(limit - 3).collect();
    format!("{head}...")
}

/// `text[:n]` plus `...` when longer (upstream `display._clip`).
fn clip(text: &str, n: usize) -> String {
    if text.chars().count() > n {
        let head: String = text.chars().take(n).collect();
        format!("{head}...")
    } else {
        text.to_string()
    }
}

/// Tools whose results render through curated formatters and
/// never carry `rawOutput` (upstream `_POLISHED_TOOLS`).
fn is_polished(tool_name: &str) -> bool {
    matches!(
        tool_name,
        "todo"
            | "memory"
            | "session_search"
            | "delegate_task"
            | "read_file"
            | "write_file"
            | "patch"
            | "search_files"
            | "terminal"
            | "process"
            | "execute_code"
            | "skill_view"
            | "skills_list"
            | "skill_manage"
            | "web_search"
            | "web_extract"
            | "browser_navigate"
            | "browser_click"
            | "browser_type"
            | "browser_press"
            | "browser_scroll"
            | "browser_back"
            | "browser_snapshot"
            | "browser_console"
            | "browser_get_images"
            | "browser_vision"
            | "vision_analyze"
            | "image_generate"
            | "text_to_speech"
            | "cronjob"
            | "send_message"
            | "clarify"
            | "discord"
            | "discord_admin"
            | "kanban_create"
            | "kanban_show"
            | "kanban_comment"
            | "kanban_complete"
            | "kanban_block"
            | "kanban_request_review"
            | "kanban_request_changes"
            | "kanban_link"
            | "kanban_heartbeat"
    )
}

/// Whether a finished tool result clearly failed (upstream
/// `_tool_result_failed`): the executor's `Error executing tool`
/// prefix, structured `success`/`ok` false, a nonzero integer
/// `exit_code`/`returncode`, or — polished tools only — an
/// `error` payload with no `content`. Deliberately conservative:
/// plain text containing "error" does not fail.
pub fn tool_result_failed(result: Option<&str>, tool_name: Option<&str>) -> bool {
    if let Some(text) = result
        && text.starts_with("Error executing tool '")
    {
        return true;
    }
    let Some(text) = result else { return false };
    let Some(Value::Object(data)) = json_loads_maybe(text) else {
        return false;
    };
    let exit_code = data.get("exit_code").or_else(|| data.get("returncode"));
    let flag_failed = ["success", "ok"]
        .iter()
        .any(|k| data.get(*k) == Some(&Value::Bool(false)));
    let nonzero_exit = exit_code.and_then(as_int).is_some_and(|c| c != 0);
    if flag_failed || nonzero_exit {
        return true;
    }
    tool_name.is_some_and(is_polished) && ftruthy(&data, "error") && !ftruthy(&data, "content")
}

// --- tool previews (upstream agent/display.py) -------------------------------

/// Primary-argument preview keys (upstream `_PRIMARY_ARGS`).
fn primary_arg_key(tool_name: &str) -> Option<&'static str> {
    Some(match tool_name {
        "terminal" => "command",
        "web_search" => "query",
        "web_extract" => "urls",
        "read_file" | "write_file" | "patch" => "path",
        "search_files" => "pattern",
        "browser_navigate" => "url",
        "browser_click" => "ref",
        "browser_type" => "text",
        "image_generate" => "prompt",
        "text_to_speech" => "text",
        "vision_analyze" => "question",
        "skill_view" => "name",
        "skills_list" => "category",
        "cronjob_manage" => "action",
        "execute_code" | "browser_exec" => "code",
        "delegate_task" => "goal",
        "skill_manage" => "name",
        _ => return None,
    })
}

/// Fallback preview keys, checked by presence (upstream
/// `_FALLBACK_PREVIEW_KEYS`).
const FALLBACK_PREVIEW_KEYS: [&str; 8] = [
    "query", "text", "command", "path", "name", "prompt", "code", "goal",
];

/// `L{offset}` / `L{offset}-{offset+limit-1}` label (upstream
/// `_read_file_line_label`): empty unless offset is a positive int.
fn read_file_line_label(args: &Args) -> String {
    let offset = args.get("offset").and_then(as_int);
    let Some(offset) = offset.filter(|o| *o > 0) else {
        return String::new();
    };
    let limit = args.get("limit").and_then(as_int);
    match limit.filter(|l| *l > 1) {
        Some(limit) => format!("L{offset}-{}", offset + limit - 1),
        None => format!("L{offset}"),
    }
}

/// First truthy string among `keys` (upstream `a or b or c`).
fn first_truthy_str(args: &Args, keys: &[&str]) -> Option<String> {
    keys.iter()
        .filter_map(|k| args.get(*k))
        .find(|v| truthy(v))
        .map(py_str)
}

/// Basename of a `/`-separated path (upstream `Path(...).name`
/// after backslash normalisation).
fn path_basename(path: &str) -> String {
    let normalized = path.replace('\\', "/");
    normalized
        .rsplit('/')
        .next()
        .unwrap_or(&normalized)
        .to_string()
}

/// One-line preview of a tool call's primary argument (upstream
/// `build_tool_preview`): per-tool builders where upstream has
/// them, else the primary/fallback argument lookup. Returns
/// `None` when the arguments yield no preview. `browser_type`/
/// `browser_exec` typed input is never previewed (see module
/// docs); upstream redacts it before display.
pub fn build_tool_preview(tool_name: &str, args: &Args, max_len: usize) -> Option<String> {
    if args.is_empty() {
        return None;
    }
    // Title previews ride the same field-aware redaction as every
    // other emitted field, even for direct callers of this builder.
    let redacted = redact_args_for_tool(tool_name, args);
    let args = &redacted;
    match tool_name {
        "browser_type" | "browser_exec" => return None,
        "read_file" => {
            let path = first_truthy_str(args, &["path", "file", "filepath"])?;
            let base = path_basename(&path);
            let label = if base.is_empty() { path } else { base };
            let text = format!("{label} {}", read_file_line_label(args));
            let text = text.trim();
            if text.is_empty() {
                return None;
            }
            return Some(tail_trunc(text, max_len));
        }
        "terminal" => {
            let command = args.get("command")?;
            if !truthy(command) {
                return None;
            }
            // Upstream `_preview_shell`: sanitize before summarizing,
            // so neither a credential nor hidden padding can ride the
            // ≤80-char title preview sent to the ACP client.
            let preview = tail_trunc(
                &summarize_shell_command(&sanitize_command_for_display(&py_str(command))),
                max_len,
            );
            return (!preview.is_empty()).then_some(preview);
        }
        "execute_code" => {
            let code = args.get("code")?;
            if !truthy(code) {
                return None;
            }
            let preview = tail_trunc(
                &summarize_shell_command(&sanitize_command_for_display(&py_str(code))),
                max_len,
            );
            return (!preview.is_empty()).then_some(preview);
        }
        "skill_view" => {
            let name = oneline(&fstr(args, "name"));
            let file_path = args.get("file_path").filter(|v| truthy(v));
            let label = match (name.is_empty(), file_path) {
                (false, Some(fp)) => format!("{name} → {}", oneline(&py_str(fp))),
                (true, Some(fp)) => oneline(&py_str(fp)),
                (false, None) => name,
                (true, None) => String::new(),
            };
            let preview = tail_trunc(&label, max_len);
            return (!preview.is_empty()).then_some(preview);
        }
        "clarify" => {
            let questions = args.get("questions")?.as_array()?;
            let first = questions.first()?.as_object()?;
            let preview = tail_trunc(&oneline(&fstr(first, "question")), max_len);
            return (!preview.is_empty()).then_some(preview);
        }
        "send_message" => {
            let target = args
                .get("target")
                .filter(|v| truthy(v))
                .map(py_str)
                .unwrap_or_else(|| "?".to_string());
            let message = tail_trunc(&oneline(&fstr(args, "message")), 20);
            return Some(format!("to {target}: \"{message}\""));
        }
        "session_search" => {
            let query = clip(&oneline(&fstr(args, "query")), 25);
            return Some(format!("recall: \"{query}\""));
        }
        "memory" => return Some(preview_memory(args)),
        "delegate_task" => return preview_delegate_task(args, max_len),
        "process" | "process_manage" => {
            let action = fstr(args, "action");
            let sid: String = fstr(args, "session_id").chars().take(16).collect();
            let data = fstr(args, "data");
            let quoted = if data.is_empty() {
                String::new()
            } else {
                let clipped: String = oneline(&data).chars().take(20).collect();
                format!("\"{clipped}\"")
            };
            let timeout = args.get("timeout").filter(|v| truthy(v));
            let suffix = match (timeout, action == "wait") {
                (Some(t), true) => format!("{}s", py_str(t)),
                _ => String::new(),
            };
            let text = [action, sid, quoted, suffix]
                .into_iter()
                .filter(|p| !p.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            return (!text.is_empty()).then_some(text);
        }
        "todo" | "todo_list" => {
            return Some(match args.get("todos") {
                None | Some(Value::Null) => "reading task list".to_string(),
                Some(v) => {
                    let verb = if ftruthy(args, "merge") {
                        "updating"
                    } else {
                        "planning"
                    };
                    let count = match v {
                        Value::Array(a) => a.len(),
                        Value::String(s) => s.chars().count(),
                        _ => 0,
                    };
                    format!("{verb} {count} task(s)")
                }
            });
        }
        _ => {}
    }
    primary_arg_preview(tool_name, args, max_len)
}

/// Primary/fallback argument preview (upstream
/// `_primary_arg_preview`): key presence matters, not truthiness;
/// list values preview their first element.
fn primary_arg_preview(tool_name: &str, args: &Args, max_len: usize) -> Option<String> {
    let key = primary_arg_key(tool_name).or_else(|| {
        FALLBACK_PREVIEW_KEYS
            .iter()
            .find(|k| args.contains_key(**k))
            .copied()
    })?;
    let value = args.get(key)?;
    let raw = match value {
        Value::Array(items) => items.first().map(py_str).unwrap_or_default(),
        other => py_str(other),
    };
    let preview = oneline(&raw);
    (!preview.is_empty()).then(|| tail_trunc(&preview, max_len))
}

/// Memory preview (upstream `_preview_memory`): first operation
/// of an `operations[]` batch, with a `(N more)` suffix. The
/// target always comes from the outer arguments (upstream reads
/// `args.get("target")` even for batched ops).
fn preview_memory(args: &Args) -> String {
    let target = fstr(args, "target");
    if let Some(Value::Array(items)) = args.get("operations")
        && !items.is_empty()
    {
        let Some(map) = items.first().and_then(Value::as_object) else {
            return preview_memory_op(args, &target, "");
        };
        let extra = items.len() - 1;
        let more = if extra > 0 {
            format!(" ({extra} more)")
        } else {
            String::new()
        };
        return preview_memory_op(map, &target, &more);
    }
    preview_memory_op(args, &target, "")
}

fn preview_memory_op(op: &Args, target: &str, more: &str) -> String {
    let action = fstr(op, "action");
    if action == "add" {
        let content = {
            let v = op
                .get("content")
                .filter(|x| truthy(x))
                .or_else(|| op.get("new_text").filter(|x| truthy(x)));
            v.map(|x| clip(&oneline(&py_str(x)), 25))
                .unwrap_or_default()
        };
        format!("+{target}: \"{content}\"{more}")
    } else if action == "replace" || action == "patch" || action == "remove" {
        let old_raw = oneline(&fstr(op, "old_text"));
        let old: String = if old_raw.is_empty() {
            "<missing old_text>".to_string()
        } else {
            old_raw.chars().take(20).collect()
        };
        let sign = if action == "remove" { "-" } else { "~" };
        format!("{sign}{target}: \"{old}\"{more}")
    } else {
        action
    }
}

/// Delegate-task preview (upstream `_preview_delegate_task`).
fn preview_delegate_task(args: &Args, max_len: usize) -> Option<String> {
    let action = fstr(args, "action").to_lowercase();
    if ["list", "steer", "stop"].contains(&action.as_str()) {
        let sub = fstr(args, "subagent_id");
        let text = tail_trunc(format!("{action} {sub}").trim(), max_len);
        return (!text.is_empty()).then_some(text);
    }
    if let Some(Value::Array(tasks)) = args.get("tasks").filter(|v| truthy(v)) {
        let goals: Vec<String> = tasks
            .iter()
            .filter_map(Value::as_object)
            .map(|t| {
                let goal = t.get("goal").map(py_str).unwrap_or_else(|| "?".to_string());
                let one = oneline(&goal);
                tail_trunc(if one.is_empty() { "?" } else { &one }, 40)
            })
            .collect();
        let text = if goals.is_empty() {
            format!("{} parallel tasks", tasks.len())
        } else {
            format!("{} tasks: {}", goals.len(), goals.join(" | "))
        };
        return Some(tail_trunc(&text, max_len));
    }
    let goal = args.get("goal")?;
    let one = oneline(&py_str(goal));
    let preview = tail_trunc(&one, max_len);
    (!preview.is_empty()).then_some(preview)
}

// --- display sanitisation (upstream display.py `_preview_shell`) -------------

/// Sanitize a shell/code string before it becomes an ACP title
/// preview (upstream `display._preview_shell`:
/// `summarize_shell_command(sanitize_command_for_display(cmd))`).
///
/// Two layers:
///
/// - Credentials are replaced with `***` (secret assignments,
///   `--password`/`--token`-style CLI flags, `docker login -p`,
///   `Authorization`/`Bearer`/`Basic` values, URL userinfo passwords,
///   known vendor-prefixed keys such as `AKIA…`, and JWT-shaped
///   triples). Upstream reaches this layer through
///   `redact_sensitive_text`, which keeps the head/tail of long
///   tokens; here the whole value is replaced, because the preview
///   is capped at 80 chars and must never carry a secret fragment.
///   Variable references (`$TOKEN`, `${TOKEN}`) stay readable except
///   for password-class names, matching upstream.
/// - Hidden content is made visible per upstream
///   `agent/redact_approval_display.sanitize_command_for_display`:
///   invisible code points (controls, format/private-use ranges,
///   variation selectors, blank glyphs, line/paragraph separators)
///   become `\uXXXX` escapes (4+ repeats collapse to
///   `⟨\uXXXX ×n⟩`), blank-line runs and padding runs collapse to
///   `⟨+n …⟩` markers. Ordinary non-ASCII text is untouched.
fn sanitize_command_for_display(text: &str) -> String {
    collapse_padding(&collapse_blank_lines(&escape_hidden(&mask_credentials(
        text,
    ))))
}

/// Approval-space characters (upstream `_APPROVAL_SPACE`).
fn is_approval_space(c: char) -> bool {
    matches!(
        c,
        ' ' | '\t' | '\u{00a0}' | '\u{1680}' | '\u{2000}'
            ..='\u{200a}' | '\u{202f}' | '\u{205f}' | '\u{3000}'
    )
}

fn push_range(out: &mut String, chars: &[char], range: std::ops::Range<usize>) {
    for c in &chars[range] {
        out.push(*c);
    }
}

/// Case-insensitive ASCII word test at `i`; the following char must
/// not continue the word.
fn word_at(chars: &[char], i: usize, word: &str) -> bool {
    let w: Vec<char> = word.chars().collect();
    if i + w.len() > chars.len() {
        return false;
    }
    if !chars[i..i + w.len()]
        .iter()
        .zip(&w)
        .all(|(a, b)| a.eq_ignore_ascii_case(b))
    {
        return false;
    }
    match chars.get(i + w.len()) {
        Some(c) => !(c.is_ascii_alphanumeric() || *c == '_'),
        None => true,
    }
}

/// One value span located by [`scan_value`].
struct ValueSpan {
    inner_start: usize,
    inner_end: usize,
    end: usize,
}

/// Scan one value at `start`: a quoted string (double quotes honour
/// backslash escapes, single quotes the shell `'\''` splice) or a
/// bare run ending at whitespace or a shell delimiter. Unterminated
/// quotes run to the end of the text (upstream `_QUOTED_FLAG_VALUE`).
fn scan_value(chars: &[char], start: usize) -> Option<ValueSpan> {
    if start >= chars.len() {
        return None;
    }
    let quote = chars[start];
    if quote == '"' || quote == '\'' {
        let mut k = start + 1;
        while k < chars.len() {
            if quote == '"' && chars[k] == '\\' {
                k = (k + 2).min(chars.len());
                continue;
            }
            if quote == '\'' && chars[k] == '\\' && chars.get(k + 1) == Some(&'\'') {
                k += 2;
                continue;
            }
            if chars[k] == quote {
                break;
            }
            k += 1;
        }
        let inner_end = k.min(chars.len());
        let end = if k < chars.len() { k + 1 } else { chars.len() };
        return Some(ValueSpan {
            inner_start: start + 1,
            inner_end,
            end,
        });
    }
    let mut k = start;
    while k < chars.len() {
        let ch = chars[k];
        if ch.is_whitespace() || matches!(ch, ';' | '|' | '&' | '<' | '>' | '"' | '\'') {
            break;
        }
        k += 1;
    }
    if k == start {
        return None;
    }
    Some(ValueSpan {
        inner_start: start,
        inner_end: k,
        end: k,
    })
}

/// Whether the span is a variable reference (`$VAR`, `${VAR}`) or an
/// already-masked placeholder (upstream `is_reference_value`).
fn is_reference_span(chars: &[char], span: &ValueSpan) -> bool {
    let inner = &chars[span.inner_start..span.inner_end];
    !inner.is_empty()
        && (inner[0] == '$'
            || inner.iter().all(|c| *c == '*')
            || inner == ['[', 'R', 'E', 'D', 'A', 'C', 'T', 'E', 'D', ']'])
}

/// Emit `chars[start..value_start]` plus `***` for the value,
/// advancing `i` to just past the value's inner text (a closing
/// quote, when present, is copied by the main scan). References
/// stay verbatim unless the name is password-class. Returns false
/// (emitting nothing) when there is no maskable value.
fn emit_masked_value(
    chars: &[char],
    out: &mut String,
    i: &mut usize,
    start: usize,
    value_start: usize,
    password_class: bool,
    record_secret: &mut impl FnMut(&[char]),
) -> bool {
    let Some(span) = scan_value(chars, value_start) else {
        return false;
    };
    if span.inner_end == span.inner_start {
        return false;
    }
    // An unquoted value starting with '-' is the next flag, not a
    // value (quoted values have inner_start == value_start + 1).
    if span.inner_start == value_start && chars[span.inner_start] == '-' {
        return false;
    }
    if is_reference_span(chars, &span) && !password_class {
        push_range(out, chars, start..span.end);
        *i = span.end;
        return true;
    }
    record_secret(&chars[span.inner_start..span.inner_end]);
    push_range(out, chars, start..span.inner_start);
    out.push_str("***");
    *i = span.inner_end;
    true
}

fn skip_spaces_tabs(chars: &[char], mut k: usize) -> usize {
    while k < chars.len() && (chars[k] == ' ' || chars[k] == '\t') {
        k += 1;
    }
    k
}

/// Whether the shell segment before `flag_start` is a container
/// `login` (upstream `_CLI_LOGIN_P_RE` gate for `-p`).
fn has_login_prefix(chars: &[char], flag_start: usize) -> bool {
    let seg_start = chars[..flag_start]
        .iter()
        .rposition(|c| matches!(c, ';' | '|' | '&' | '\n'))
        .map_or(0, |p| p + 1);
    let segment: String = chars[seg_start..flag_start].iter().collect();
    let tokens: Vec<String> = segment
        .split_whitespace()
        .map(|t| t.trim_matches(['"', '\'']).to_lowercase())
        .collect();
    tokens
        .windows(2)
        .any(|w| matches!(w[0].as_str(), "docker" | "podman" | "nerdctl") && w[1] == "login")
}

/// Mask a CLI secret flag value (`--password=…`, `--token …`,
/// `docker login -p …`; upstream `_CLI_SECRET_FLAG_RE` subset).
fn try_mask_flag(
    chars: &[char],
    out: &mut String,
    i: &mut usize,
    record_secret: &mut impl FnMut(&[char]),
) -> bool {
    let start = *i;
    if start > 0 {
        let p = chars[start - 1];
        if p.is_ascii_alphanumeric() || p == '_' || p == '-' {
            return false;
        }
    }
    let dashes = if chars.get(start + 1) == Some(&'-') {
        2
    } else {
        1
    };
    let name_start = start + dashes;
    if name_start >= chars.len() || !chars[name_start].is_ascii_alphabetic() {
        return false;
    }
    let mut j = name_start;
    while j < chars.len()
        && (chars[j].is_ascii_alphanumeric() || chars[j] == '-' || chars[j] == '_')
    {
        j += 1;
    }
    let name: String = chars[name_start..j]
        .iter()
        .collect::<String>()
        .to_lowercase();
    if dashes == 1 && name == "p" {
        if !has_login_prefix(chars, start) {
            return false;
        }
        let k = skip_spaces_tabs(chars, j);
        if k == j {
            return false;
        }
        return emit_masked_value(chars, out, i, start, k, true, record_secret);
    }
    const FLAG_NAMES: [&str; 14] = [
        "password",
        "passwd",
        "passphrase",
        "pass",
        "token",
        "apikey",
        "clientsecret",
        "accesskey",
        "accountkey",
        "authtoken",
        "sessiontoken",
        "secret",
        "bearer",
        "credential",
    ];
    let compact: String = name.chars().filter(|c| *c != '-' && *c != '_').collect();
    let stripped = compact.strip_suffix('s');
    let is_secret =
        FLAG_NAMES.contains(&compact.as_str()) || stripped.is_some_and(|s| FLAG_NAMES.contains(&s));
    if !is_secret {
        return false;
    }
    const PASSWORD_NAMES: [&str; 4] = ["password", "passwd", "passphrase", "pass"];
    let password_class = PASSWORD_NAMES.contains(&compact.as_str())
        || stripped.is_some_and(|s| PASSWORD_NAMES.contains(&s));
    let mut k = skip_spaces_tabs(chars, j);
    if k < chars.len() && chars[k] == '=' {
        k = skip_spaces_tabs(chars, k + 1);
    } else if k == j {
        return false;
    }
    emit_masked_value(chars, out, i, start, k, password_class, record_secret)
}

/// Mask `Authorization: …` / `Bearer …` / `Basic …` values
/// (upstream header + bearer passes).
fn try_mask_bearer(
    chars: &[char],
    out: &mut String,
    i: &mut usize,
    record_secret: &mut impl FnMut(&[char]),
) -> bool {
    let start = *i;
    if start > 0 && (chars[start - 1].is_ascii_alphanumeric() || chars[start - 1] == '_') {
        return false;
    }
    if word_at(chars, start, "authorization") {
        let mut j = skip_spaces_tabs(chars, start + "authorization".len());
        if chars.get(j) != Some(&':') {
            return false;
        }
        j = skip_spaces_tabs(chars, j + 1);
        if word_at(chars, j, "bearer") || word_at(chars, j, "basic") {
            return false; // the scheme arm below owns this value
        }
        return emit_masked_value(chars, out, i, start, j, false, record_secret);
    }
    let scheme_len = if word_at(chars, start, "bearer") {
        6
    } else if word_at(chars, start, "basic") {
        5
    } else {
        return false;
    };
    let after = start + scheme_len;
    if after >= chars.len() || !(chars[after] == ' ' || chars[after] == '\t') {
        return false;
    }
    let j = skip_spaces_tabs(chars, after);
    emit_masked_value(chars, out, i, start, j, false, record_secret)
}

/// Secret-name classification for assignment keys (upstream
/// `_ENV_ASSIGN_RE` / `_ENV_ASSIGN_LOWER_RE` / dotted-config subset):
/// `Some(password_class)` when the key names a credential. Segment
/// matching rejects prose words such as `keyboard=`/`passage=`;
/// all-caps keys tolerate the keyword embedded (`MYTOKEN=`).
fn secret_key_class(key: &[char]) -> Option<bool> {
    let key_str: String = key.iter().collect();
    let lower = key_str.to_lowercase();
    let segments: Vec<&str> = lower
        .split(['_', '.', '-'])
        .filter(|s| !s.is_empty())
        .collect();
    const SECRET_SEGMENTS: [&str; 13] = [
        "key",
        "pass",
        "pw",
        "token",
        "secret",
        "password",
        "passwd",
        "passphrase",
        "credential",
        "credentials",
        "auth",
        "apikey",
        "bearer",
    ];
    let password_class = lower.contains("password")
        || lower.contains("passwd")
        || lower.contains("passphrase")
        || segments.iter().any(|s| matches!(*s, "pass" | "pw"));
    let segment_hit = segments.iter().any(|s| SECRET_SEGMENTS.contains(s));
    let suffix_hit = [
        "password",
        "passwd",
        "passphrase",
        "apikey",
        "token",
        "secret",
        "credential",
        "credentials",
    ]
    .iter()
    .any(|suf| lower.ends_with(suf));
    let all_caps = !key_str.bytes().any(|b| b.is_ascii_lowercase())
        && key_str.bytes().any(|b| b.is_ascii_uppercase());
    let embedded_hit = all_caps
        && [
            "apikey",
            "password",
            "passwd",
            "passphrase",
            "token",
            "secret",
            "credential",
        ]
        .iter()
        .any(|n| lower.contains(n));
    if segment_hit || suffix_hit || embedded_hit {
        Some(password_class)
    } else {
        None
    }
}

/// Mask `NAME=value` / `NAME: value` / `"name": "value"` secret
/// assignments (upstream env/config assignment passes).
fn try_mask_assignment(
    chars: &[char],
    out: &mut String,
    i: &mut usize,
    record_secret: &mut impl FnMut(&[char]),
) -> bool {
    let start = *i;
    let c = chars[start];
    if !(c.is_ascii_alphabetic() || c == '_') {
        return false;
    }
    if start > 0 {
        let p = chars[start - 1];
        if p.is_ascii_alphanumeric() || p == '_' || p == '.' || p == '-' || p == '/' {
            return false;
        }
    }
    let mut j = start;
    while j < chars.len()
        && (chars[j].is_ascii_alphanumeric() || matches!(chars[j], '_' | '.' | '-'))
    {
        j += 1;
    }
    let key_end = j;
    // A quoted key (`"password": …`) closes before the separator.
    if j < chars.len() && (chars[j] == '"' || chars[j] == '\'') {
        j += 1;
    }
    let mut k = skip_spaces_tabs(chars, j);
    if k >= chars.len() || (chars[k] != '=' && chars[k] != ':') {
        return false;
    }
    if chars[k] == ':' && matches!(chars.get(k + 1), Some(':') | Some('/')) {
        return false;
    }
    k = skip_spaces_tabs(chars, k + 1);
    let Some(password_class) = secret_key_class(&chars[start..key_end]) else {
        return false;
    };
    emit_masked_value(chars, out, i, start, k, password_class, record_secret)
}

/// Body charset for vendor-prefix patterns.
#[derive(Clone, Copy, PartialEq)]
enum BodyKind {
    Alnum,
    AlnumUndash,
    AlnumUndashDot,
    UpperAlnum,
}

fn body_contains(kind: BodyKind, c: char) -> bool {
    match kind {
        BodyKind::Alnum => c.is_ascii_alphanumeric(),
        BodyKind::AlnumUndash => c.is_ascii_alphanumeric() || c == '_' || c == '-',
        BodyKind::AlnumUndashDot => c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.',
        BodyKind::UpperAlnum => c.is_ascii_uppercase() || c.is_ascii_digit(),
    }
}

/// Vendor key prefixes (upstream `_PREFIX_PATTERNS` in
/// `agent/redact.py`) with their minimum body lengths, longest
/// prefix first.
const PREFIX_PATTERNS: &[(&str, usize, BodyKind)] = &[
    ("github_pat_", 10, BodyKind::AlnumUndash),
    ("ctx7sk-", 10, BodyKind::AlnumUndash),
    ("retaindb_", 10, BodyKind::Alnum),
    ("glagent-", 10, BodyKind::AlnumUndashDot),
    ("glsoat-", 10, BodyKind::AlnumUndashDot),
    ("glffct-", 10, BodyKind::AlnumUndashDot),
    ("glcbt-", 10, BodyKind::AlnumUndashDot),
    ("glptt-", 10, BodyKind::AlnumUndashDot),
    ("glimt-", 10, BodyKind::AlnumUndashDot),
    ("gloas-", 10, BodyKind::AlnumUndashDot),
    ("glpat-", 10, BodyKind::AlnumUndashDot),
    ("glrtr-", 10, BodyKind::AlnumUndashDot),
    ("glwt-", 10, BodyKind::AlnumUndashDot),
    ("gldt-", 10, BodyKind::AlnumUndashDot),
    ("glrt-", 10, BodyKind::AlnumUndashDot),
    ("glft-", 10, BodyKind::AlnumUndashDot),
    ("bb_live_", 10, BodyKind::AlnumUndash),
    ("sk_live_", 10, BodyKind::Alnum),
    ("sk_test_", 10, BodyKind::Alnum),
    ("rk_live_", 10, BodyKind::Alnum),
    ("dop_v1_", 10, BodyKind::AlnumUndash),
    ("doo_v1_", 10, BodyKind::AlnumUndash),
    ("am_org_", 20, BodyKind::Alnum),
    ("mem0_", 10, BodyKind::Alnum),
    ("tvly-", 10, BodyKind::AlnumUndash),
    ("pypi-", 10, BodyKind::AlnumUndash),
    ("AIza", 30, BodyKind::AlnumUndash),
    ("GOCSPX-", 8, BodyKind::AlnumUndash),
    ("xapp-", 10, BodyKind::AlnumUndash),
    ("xoxb-", 10, BodyKind::AlnumUndash),
    ("xoxp-", 10, BodyKind::AlnumUndash),
    ("xoxa-", 10, BodyKind::AlnumUndash),
    ("xoxr-", 10, BodyKind::AlnumUndash),
    ("xoxs-", 10, BodyKind::AlnumUndash),
    ("AKIA", 16, BodyKind::UpperAlnum),
    ("ASIA", 16, BodyKind::UpperAlnum),
    ("ghp_", 10, BodyKind::Alnum),
    ("gho_", 10, BodyKind::Alnum),
    ("ghu_", 10, BodyKind::Alnum),
    ("ghs_", 10, BodyKind::Alnum),
    ("ghr_", 10, BodyKind::Alnum),
    ("hf_", 10, BodyKind::Alnum),
    ("r8_", 10, BodyKind::Alnum),
    ("npm_", 10, BodyKind::Alnum),
    ("ntn_", 10, BodyKind::Alnum),
    ("exa_", 10, BodyKind::Alnum),
    ("gsk_", 10, BodyKind::Alnum),
    ("syt_", 10, BodyKind::Alnum),
    ("brv_", 10, BodyKind::Alnum),
    ("am_", 20, BodyKind::Alnum),
    ("xai-", 30, BodyKind::AlnumUndash),
    ("fw-", 30, BodyKind::AlnumUndash),
    ("fw_", 30, BodyKind::AlnumUndash),
    ("fpk_", 30, BodyKind::AlnumUndash),
    ("hsk-", 10, BodyKind::AlnumUndash),
    ("pplx-", 10, BodyKind::Alnum),
    ("fal_", 10, BodyKind::AlnumUndash),
    ("fc-", 10, BodyKind::Alnum),
    ("sk-", 10, BodyKind::AlnumUndashDot),
];

/// Mask a vendor-prefixed key token at `i` (upstream prefix pass).
fn try_mask_prefix(chars: &[char], i: usize) -> Option<usize> {
    if i > 0 {
        let p = chars[i - 1];
        if p.is_ascii_alphanumeric() || p == '_' || p == '.' || p == '-' {
            return None;
        }
    }
    for (prefix, min_body, kind) in PREFIX_PATTERNS {
        if !starts_with_at(chars, i, prefix) {
            continue;
        }
        let body_start = i + prefix.len();
        let mut k = body_start;
        while k < chars.len() && body_contains(*kind, chars[k]) {
            k += 1;
        }
        let mut body_end = k;
        if *kind == BodyKind::AlnumUndashDot {
            while body_end > body_start && chars[body_end - 1] == '.' {
                body_end -= 1;
            }
        }
        if body_end - body_start >= *min_body {
            return Some(body_end);
        }
    }
    None
}

fn run_end(chars: &[char], start: usize) -> usize {
    let mut k = start;
    while k < chars.len()
        && (chars[k].is_ascii_alphanumeric() || chars[k] == '_' || chars[k] == '-')
    {
        k += 1;
    }
    k
}

/// Mask a compact JWT at `i` only when its JOSE header decodes.
fn try_mask_jwt(chars: &[char], i: usize) -> Option<usize> {
    if i > 0 {
        let p = chars[i - 1];
        if p.is_ascii_alphanumeric() || p == '_' || p == '.' || p == '-' {
            return None;
        }
    }
    let e1 = run_end(chars, i);
    if e1 - i < 8 || chars.get(e1) != Some(&'.') {
        return None;
    }
    let s2 = e1 + 1;
    let e2 = run_end(chars, s2);
    if e2 == s2 || chars.get(e2) != Some(&'.') {
        return None;
    }
    let s3 = e2 + 1;
    let e3 = run_end(chars, s3);
    let encoded: String = chars[i..e1].iter().collect();
    let header: Value = serde_json::from_slice(&base64url_decode(&encoded)?).ok()?;
    let alg = header.get("alg")?.as_str()?;
    if alg.is_empty() || (e3 == s3 && alg != "none") {
        return None;
    }
    Some(e3)
}

/// Replace credentials in a command string with `***` (see
/// [`sanitize_command_for_display`] for the layering).
fn mask_credentials(text: &str) -> String {
    mask_and_record_credentials(text, &mut |_| {})
}

/// Use the same credential spans for input display and for scrubbing
/// tool output that echoes just the value, without its assignment or flag.
fn mask_and_record_credentials(text: &str, record_secret: &mut impl FnMut(&[char])) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if starts_with_at(&chars, i, "://") {
            let start = i + 3;
            let mut k = start;
            while k < chars.len()
                && chars[k] != '@'
                && chars[k] != '/'
                && !chars[k].is_whitespace()
                && chars[k] != '"'
                && chars[k] != '\''
            {
                k += 1;
            }
            let mut masked = false;
            if chars.get(k) == Some(&'@')
                && let Some(colon) = (start..k).find(|&j| chars[j] == ':')
            {
                let pass = &chars[colon + 1..k];
                if !pass.is_empty() && !pass.iter().all(|c| *c == '*') {
                    record_secret(pass);
                    out.push_str("://");
                    push_range(&mut out, &chars, start..colon + 1);
                    out.push_str("***@");
                    i = k + 1;
                    masked = true;
                }
            }
            if !masked {
                out.push_str("://");
                i += 3;
            }
            continue;
        }
        if chars[i] == '-' && try_mask_flag(&chars, &mut out, &mut i, record_secret) {
            continue;
        }
        if try_mask_bearer(&chars, &mut out, &mut i, record_secret) {
            continue;
        }
        if let Some(end) = try_mask_prefix(&chars, i) {
            record_secret(&chars[i..end]);
            out.push_str("***");
            i = end;
            continue;
        }
        if let Some(end) = try_mask_jwt(&chars, i) {
            record_secret(&chars[i..end]);
            out.push_str("***");
            i = end;
            continue;
        }
        if try_mask_assignment(&chars, &mut out, &mut i, record_secret) {
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

// --- field-aware argument redaction (before rendering) -----------------------

/// Replacement shown wherever a value is suppressed.
const REDACTED: &str = "***";

/// Whether typed/filled content must never be emitted for a tool.
fn is_browser_tool(tool_name: &str) -> bool {
    matches!(
        tool_name,
        "browser_exec" | "browser_type" | "browser_cdp" | "browser_dialog" | "browser_vault"
    )
}

/// Argument names carrying typed/filled/code input for browser tools
/// (upstream suppresses typing previews; the value must not ride
/// content or raw input either). Matched case-insensitively at any
/// nesting depth.
fn browser_suppressed_key(key: &str) -> bool {
    matches!(
        key.to_lowercase().as_str(),
        "text"
            | "value"
            | "values"
            | "code"
            | "expression"
            | "script"
            | "input"
            | "typed"
            | "typed_text"
            | "fill"
            | "fill_text"
            | "fill_value"
            | "form_values"
            | "prompt_text"
            | "entry_text"
    )
}

/// Whether an argument name denotes a credential: password / token /
/// secret / api-key / authorization / cookie-class names, including
/// compound and camelCase forms (`accessToken`, `client_secret`).
/// Pure metadata keys (`token_count`, `secret_total`) stay readable:
/// their values are counts, not credentials.
fn split_key_segments(key: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut current = String::new();
    let mut prev_was_lower_or_digit = false;
    for c in key.chars() {
        if !c.is_ascii_alphanumeric() {
            if !current.is_empty() {
                segments.push(std::mem::take(&mut current));
            }
            prev_was_lower_or_digit = false;
            continue;
        }
        if prev_was_lower_or_digit && c.is_ascii_uppercase() && !current.is_empty() {
            segments.push(std::mem::take(&mut current));
        }
        prev_was_lower_or_digit = c.is_ascii_lowercase() || c.is_ascii_digit();
        current.push(c.to_ascii_lowercase());
    }
    if !current.is_empty() {
        segments.push(current);
    }
    segments
}

fn is_sensitive_key(key: &str) -> bool {
    let lower = key.to_lowercase();
    let compact: String = lower
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    const STRONG: [&str; 16] = [
        "password",
        "passwd",
        "passphrase",
        "apikey",
        "authorization",
        "cookie",
        "credential",
        "privatekey",
        "accesskey",
        "signingkey",
        "encryptionkey",
        "sshkey",
        "secretkey",
        "masterkey",
        "sessionkey",
        "authkey",
    ];
    if STRONG.iter().any(|n| compact.contains(n)) {
        return true;
    }
    let segments = split_key_segments(key);
    if segments.iter().any(|s| {
        matches!(
            s.as_str(),
            "count" | "total" | "usage" | "length" | "bytes" | "size"
        )
    }) {
        return false;
    }
    segments.iter().any(|s| {
        matches!(
            s.as_str(),
            "secret" | "token" | "auth" | "bearer" | "pass" | "pw"
        )
    }) || compact.ends_with("token")
        || compact.ends_with("secret")
}

fn is_browser_suppressed_arg(tool_name: &str, key: &str) -> bool {
    is_browser_tool(tool_name) && (browser_suppressed_key(key) || key.eq_ignore_ascii_case("raw"))
}

/// Redact one argument value for `tool_name` before any rendering:
/// browser fill fields and secret-named keys collapse to `***`
/// wholesale; `terminal` command text runs through
/// [`sanitize_command_for_display`]; `execute_code` code through
/// [`mask_credentials`]; every other string through
/// [`mask_credentials`] (vendor prefixes, JWT shapes, secret
/// assignments, bearer/basic values, URL userinfo).
fn redact_value_for_tool(tool_name: &str, key: Option<&str>, value: &Value) -> Value {
    if let Some(k) = key
        && (is_browser_suppressed_arg(tool_name, k) || is_sensitive_key(k))
    {
        return Value::String(REDACTED.to_string());
    }
    match value {
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), redact_value_for_tool(tool_name, Some(k), v)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| redact_value_for_tool(tool_name, key, item))
                .collect(),
        ),
        Value::String(s) => {
            if let Some(k) = key {
                if tool_name == "terminal" && k.eq_ignore_ascii_case("command") {
                    return Value::String(sanitize_command_for_display(s));
                }
                if tool_name == "execute_code" && k.eq_ignore_ascii_case("code") {
                    return Value::String(mask_credentials(s));
                }
            }
            Value::String(mask_credentials(s))
        }
        other => other.clone(),
    }
}

/// Field-aware redaction of a whole argument object (see
/// [`redact_value_for_tool`]). Applied centrally by the start,
/// title/preview, and completion builders so live updates and
/// history replay emit identical, secret-free fields.
fn redact_args_for_tool(tool_name: &str, args: &Args) -> Args {
    match redact_value_for_tool(tool_name, None, &Value::Object(args.clone())) {
        Value::Object(map) => map,
        _ => args.clone(),
    }
}

/// Collect every string leaf under a suppressed/sensitive value.
fn collect_secret_leaves(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(s) => {
            if !s.is_empty() && s != REDACTED {
                out.push(s.clone());
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_secret_leaves(item, out);
            }
        }
        Value::Object(map) => {
            for v in map.values() {
                collect_secret_leaves(v, out);
            }
        }
        _ => {}
    }
}

/// Walk arguments mirroring [`redact_value_for_tool`]'s decisions,
/// collecting browser fill and credential values so completion
/// text can be scrubbed of echoes.
fn collect_arg_secrets(tool_name: &str, value: &Value, key: Option<&str>, out: &mut Vec<String>) {
    if let Some(k) = key
        && (is_browser_suppressed_arg(tool_name, k) || is_sensitive_key(k))
    {
        collect_secret_leaves(value, out);
        return;
    }
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                collect_arg_secrets(tool_name, v, Some(k), out);
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_arg_secrets(tool_name, item, key, out);
            }
        }
        Value::String(text)
            if matches!(
                (tool_name, key),
                ("terminal", Some("command")) | ("execute_code", Some("code"))
            ) =>
        {
            mask_and_record_credentials(text, &mut |span| {
                out.push(span.iter().collect());
            });
        }
        _ => {}
    }
}

/// Exact secret strings carried by `args` for `tool_name`,
/// longest first (whole-value scrubbing before fragments).
fn arg_secret_values(tool_name: &str, args: &Args) -> Vec<String> {
    let mut out = Vec::new();
    collect_arg_secrets(tool_name, &Value::Object(args.clone()), None, &mut out);
    out.sort_unstable_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    out.dedup();
    out
}

/// Replace exact occurrences of `secrets` in `text` with the mask.
fn scrub_secret_values(text: &str, secrets: &[String]) -> String {
    let mut out = text.to_string();
    for secret in secrets {
        if !secret.is_empty() {
            out = out.replace(secret.as_str(), REDACTED);
        }
    }
    out
}

fn sanitize_json_value(value: Value, secrets: &[String]) -> Value {
    match value {
        Value::String(s) => Value::String(mask_credentials(&scrub_secret_values(&s, secrets))),
        Value::Array(items) => Value::Array(
            items
                .into_iter()
                .map(|v| sanitize_json_value(v, secrets))
                .collect(),
        ),
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(key, value)| {
                    let value = if is_sensitive_key(&key) && !value.is_null() {
                        Value::String(REDACTED.to_owned())
                    } else {
                        sanitize_json_value(value, secrets)
                    };
                    (key, value)
                })
                .collect(),
        ),
        other => other,
    }
}

/// Sanitize a completion result before formatters, truncation, or
/// `rawOutput` see it: exact scrubbing of secret argument values
/// runs BEFORE credential-shaped masking so compound secrets are
/// removed in full, and valid JSON payloads sanitize only string
/// leaves so JSON structure, keys, and escaped characters survive
/// intact.
fn sanitize_result_text(result: &str, secrets: &[String]) -> String {
    let trimmed = result.trim_start();
    let mut stream = serde_json::Deserializer::from_str(trimmed).into_iter::<Value>();
    if let Some(Ok(parsed @ (Value::Object(_) | Value::Array(_) | Value::String(_)))) =
        stream.next()
    {
        let sanitized = sanitize_json_value(parsed, secrets);
        let mut text = sanitized.to_string();
        let suffix = &trimmed[stream.byte_offset()..];
        text.push_str(&mask_credentials(&scrub_secret_values(suffix, secrets)));
        return text;
    }
    mask_credentials(&scrub_secret_values(result, secrets))
}

/// Whether a code point is invisible per upstream
/// `_escape_approval_run` (category C*, Zl/Zp, blank glyphs,
/// variation selectors), approximated with explicit ranges since
/// Rust std exposes no Unicode category table.
fn is_hidden_char(c: char) -> bool {
    const BLANK_GLYPHS: &[char] = &[
        '\u{034f}', '\u{115f}', '\u{1160}', '\u{17b4}', '\u{17b5}', '\u{180b}', '\u{180c}',
        '\u{180d}', '\u{180f}', '\u{2800}', '\u{3164}', '\u{ffa0}',
    ];
    if BLANK_GLYPHS.contains(&c) {
        return true;
    }
    let cp = c as u32;
    matches!(
        cp,
        0xFE00..=0xFE0F
            | 0xE0100..=0xE01EF
            | 0x2028..=0x2029
            | 0x00AD
            | 0x0600..=0x0605
            | 0x061C
            | 0x06DD
            | 0x070F
            | 0x0890..=0x0891
            | 0x08E2
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x2064
            | 0x2066..=0x206F
            | 0xFEFF
            | 0xFFF0..=0xFFFB
            | 0x110BD
            | 0x110CD
            | 0x13430..=0x13438
            | 0x1BCA0..=0x1BCA3
            | 0x1D173..=0x1D17A
            | 0xE0001
            | 0xE0020..=0xE007F
            | 0xE000..=0xF8FF
            | 0xF0000..=0xFFFFD
            | 0x100000..=0x10FFFD
    ) || (c.is_control() && c != '\t' && c != '\n')
}

/// Python `unicode_escape` spelling of one hidden char.
fn escape_char(c: char) -> String {
    let cp = c as u32;
    if cp < 0x100 {
        format!("\\x{cp:02x}")
    } else if cp <= 0xFFFF {
        format!("\\u{cp:04x}")
    } else {
        format!("\\U{cp:08x}")
    }
}

/// Escape invisible chars (upstream `_escape_approval_run`):
/// normal hidden text stays untouched; runs of 4+ identical hidden
/// chars show once with their count.
fn escape_hidden(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if !is_hidden_char(c) {
            out.push(c);
            continue;
        }
        let mut n = 1usize;
        while chars.peek() == Some(&c) {
            chars.next();
            n += 1;
        }
        let esc = escape_char(c);
        if n >= 4 {
            out.push_str(&format!("⟨{esc} ×{n}⟩"));
        } else {
            for _ in 0..n {
                out.push_str(&esc);
            }
        }
    }
    out
}

/// Collapse 3+ blank lines to a `⟨+n blank lines⟩` marker
/// (upstream `_APPROVAL_BLANK_RE`).
fn collapse_blank_lines(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '\n' {
            let mut j = i + 1;
            let mut blanks = 0usize;
            loop {
                let mut k = j;
                while k < chars.len() && is_approval_space(chars[k]) {
                    k += 1;
                }
                if k < chars.len() && chars[k] == '\n' {
                    blanks += 1;
                    j = k + 1;
                } else {
                    break;
                }
            }
            if blanks >= 3 {
                out.push('\n');
                out.push_str(&format!("⟨+{blanks} blank lines⟩\n"));
                i = j;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Collapse padding runs that could push the tail off screen
/// (upstream `_APPROVAL_PAD_RE`): 21+ mid-line spaces after visible
/// text, or 65+ line-leading spaces.
fn collapse_padding(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let mut at_line_start = true;
    let mut seen_nonspace = false;
    while i < chars.len() {
        let c = chars[i];
        if c == '\n' {
            out.push(c);
            i += 1;
            at_line_start = true;
            seen_nonspace = false;
            continue;
        }
        if is_approval_space(c) {
            let run_start = i;
            while i < chars.len() && is_approval_space(chars[i]) {
                i += 1;
            }
            let run = i - run_start;
            if (at_line_start && run >= 65) || (!at_line_start && seen_nonspace && run >= 21) {
                out.push_str(&format!(" ⟨+{run} whitespace chars⟩ "));
                at_line_start = false;
                seen_nonspace = true;
            } else {
                push_range(&mut out, &chars, run_start..i);
            }
            continue;
        }
        out.push(c);
        i += 1;
        at_line_start = false;
        seen_nonspace = true;
    }
    out
}

// --- shell command summarisation (upstream display.py) -----------------------

/// Shell heads dropped from compound previews (upstream
/// `_SHELL_SILENT_HEADS`).
const SHELL_SILENT_HEADS: [&str; 9] = [
    "cd", "pushd", "popd", "export", "set", "unset", "source", ".", "true",
];
/// Pipeline tail heads stripped per segment (upstream
/// `_SHELL_PIPE_TAIL_HEADS` plus the `false`/`:` silent heads are
/// kept in the silent set below via the same list upstream uses).
const SHELL_PIPE_TAIL_HEADS: [&str; 5] = ["head", "tail", "wc", "sort", "uniq"];

/// `(char_index, char, inside_quotes)` scan (upstream
/// `_scan_quoted`): a quote closes unless backslash-escaped.
fn scan_quoted(text: &str) -> Vec<(usize, char, bool)> {
    let mut out = Vec::new();
    let mut quote: Option<char> = None;
    for (i, ch) in text.chars().enumerate() {
        if let Some(q) = quote {
            out.push((i, ch, true));
            if ch == q && text.chars().nth(i.wrapping_sub(1)) != Some('\\') {
                quote = None;
            }
        } else if ch == '\'' || ch == '"' {
            quote = Some(ch);
            out.push((i, ch, true));
        } else {
            out.push((i, ch, false));
        }
    }
    out
}

/// Split on unquoted whitespace (upstream `_split_shell_words`).
fn split_shell_words(segment: &str) -> Vec<String> {
    let mut parts: Vec<Vec<char>> = vec![Vec::new()];
    for (_, ch, quoted) in scan_quoted(segment) {
        if !quoted && ch.is_whitespace() {
            parts.push(Vec::new());
        } else {
            parts.last_mut().expect("one open part").push(ch);
        }
    }
    parts
        .into_iter()
        .filter(|p| !p.is_empty())
        .map(|p| p.into_iter().collect())
        .collect()
}

/// Basename of a command head (upstream `_shell_basename`).
fn shell_basename(head: &str) -> &str {
    head.rsplit('/').next().unwrap_or("")
}

/// Drop a trailing `| head/tail/...` stage (upstream
/// `_strip_shell_pipe_tail`).
fn strip_shell_pipe_tail(segment: &str) -> String {
    let words = split_shell_words(segment);
    for i in 0..words.len() {
        if words[i] == "|" {
            let next = words.get(i + 1).map(|w| shell_basename(w)).unwrap_or("");
            if SHELL_PIPE_TAIL_HEADS.contains(&next) {
                return words[..i].join(" ").trim().to_string();
            }
        }
    }
    segment.trim().to_string()
}

/// Split on unquoted `&&`/`||`/`;`/newline, dropping pipe tails
/// per segment (upstream `_split_shell_compound`).
fn split_shell_compound(command: &str) -> Vec<String> {
    let chars: Vec<char> = command.chars().collect();
    let mut raw: Vec<Vec<char>> = vec![Vec::new()];
    let mut skip = false;
    for (i, ch, quoted) in scan_quoted(command) {
        if skip {
            skip = false;
        } else if !quoted && (starts_with_at(&chars, i, "&&") || starts_with_at(&chars, i, "||")) {
            raw.push(Vec::new());
            skip = true;
        } else if !quoted && (ch == ';' || ch == '\n') {
            raw.push(Vec::new());
        } else {
            raw.last_mut().expect("one open segment").push(ch);
        }
    }
    raw.into_iter()
        .map(|buf| {
            let joined: String = buf.into_iter().collect();
            strip_shell_pipe_tail(joined.trim())
        })
        .filter(|s| !s.is_empty())
        .collect()
}

fn starts_with_at(chars: &[char], i: usize, pat: &str) -> bool {
    let pat_chars: Vec<char> = pat.chars().collect();
    chars.len() >= i + pat_chars.len() && chars[i..i + pat_chars.len()] == pat_chars[..]
}

/// Word is a `VAR=value` assignment head (upstream
/// `^[A-Za-z_]\w*=`).
fn is_assignment_word(word: &str) -> bool {
    let mut chars = word.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    for c in chars {
        if c == '=' {
            return true;
        }
        if !(c.is_ascii_alphanumeric() || c == '_') {
            return false;
        }
    }
    false
}

/// Command name of a segment, skipping leading assignments
/// (upstream `_shell_head_word`).
fn shell_head_word(segment: &str) -> String {
    let words = split_shell_words(segment);
    let mut head = String::new();
    for word in words {
        if is_assignment_word(&word) {
            continue;
        }
        head = word;
        break;
    }
    shell_basename(&head).to_string()
}

/// Word matches `^\d*(>>?|<)$` (redirection operator).
fn is_redirect_op(word: &str) -> bool {
    let rest = word.trim_start_matches(|c: char| c.is_ascii_digit());
    matches!(rest, ">" | ">>" | "<")
}

/// Word matches `^\d*(>&|<&)\d+$` (fd duplication).
fn is_fd_dup(word: &str) -> bool {
    let Some(rest) = word
        .strip_prefix(|c: char| c.is_ascii_digit())
        .filter(|r| !r.is_empty() || word.len() > 1)
        .or_else(|| {
            if word.starts_with(">&") || word.starts_with("<&") {
                Some(&word[1..])
            } else {
                None
            }
        })
    else {
        return false;
    };
    let rest = rest.strip_prefix(">&").or_else(|| rest.strip_prefix("<&"));
    match rest {
        Some(tail) => !tail.is_empty() && tail.chars().all(|c| c.is_ascii_digit()),
        None => false,
    }
}

/// Drop redirections from a segment (upstream
/// `_clean_shell_segment`).
fn clean_shell_segment(segment: &str) -> String {
    let words = split_shell_words(segment);
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < words.len() {
        let word = &words[i];
        if is_redirect_op(word) {
            i += 2;
        } else if is_fd_dup(word) {
            i += 1;
        } else {
            out.push(word.clone());
            i += 1;
        }
    }
    out.join(" ").trim().to_string()
}

/// Boundary-echo segments are plumbing, not intent (upstream
/// `_is_shell_boundary_echo`).
fn is_shell_boundary_echo(segment: &str) -> bool {
    let words = split_shell_words(segment);
    let Some(first) = words.first() else {
        return false;
    };
    if shell_basename(first) != "echo" {
        return false;
    }
    let rest = words[1..].join(" ");
    rest.contains("--")
        || rest.contains("_exit=")
        || rest.contains("$?")
        || rest.contains("${")
        || rest.contains("PIPESTATUS")
        || rest
            .split(|c: char| c.is_whitespace())
            .any(|w| w == "=" || w.ends_with('='))
            && rest.contains('$')
}

/// Compact shell wrapper/plumbing for display (upstream
/// `summarize_shell_command`): single segments are cleaned;
/// compound commands keep their first meaningful segment plus
/// a `+ N command(s)` tail.
fn summarize_shell_command(command: &str) -> String {
    let original = oneline(command);
    if original.is_empty() {
        return String::new();
    }
    let segments = split_shell_compound(&original);
    if segments.len() <= 1 {
        let cleaned = segments
            .first()
            .map(|s| clean_shell_segment(s))
            .unwrap_or_default();
        return if cleaned.is_empty() {
            original
        } else {
            cleaned
        };
    }
    let mut core: Vec<String> = Vec::new();
    for segment in &segments {
        let cleaned = clean_shell_segment(segment);
        if !cleaned.is_empty()
            && !SHELL_SILENT_HEADS.contains(&shell_head_word(&cleaned).as_str())
            && shell_head_word(&cleaned) != "false"
            && shell_head_word(&cleaned) != ":"
            && !is_shell_boundary_echo(&cleaned)
        {
            core.push(cleaned);
        }
    }
    if core.is_empty() {
        return original;
    }
    let count = core.len() - 1;
    if count == 0 {
        return core[0].clone();
    }
    if count == 1 {
        format!("{} + {count} command", core[0])
    } else {
        format!("{} + {count} commands", core[0])
    }
}

/// Tool display title: `<tool_name>: <preview>` with the preview
/// capped at 80 chars (upstream `build_tool_title`); bare tool
/// name when the arguments yield no preview.
pub fn build_tool_title(tool_name: &str, args: &Args) -> String {
    match build_tool_preview(tool_name, args, 80) {
        Some(preview) if !preview.is_empty() => format!("{tool_name}: {preview}"),
        _ => tool_name.to_string(),
    }
}

/// File locations from tool arguments (upstream
/// `extract_locations`): `path` plus `offset`/`line` as the
/// 1-based line, when present and positive.
pub fn extract_locations(arguments: &Args) -> Vec<ToolCallLocation> {
    let Some(path_value) = arguments.get("path").filter(|v| truthy(v)) else {
        return Vec::new();
    };
    let path = py_str(path_value);
    if mask_credentials(&path) != path {
        return Vec::new();
    }
    let line = ["offset", "line"]
        .iter()
        .filter_map(|k| arguments.get(*k))
        .find(|v| truthy(v))
        .and_then(as_int)
        .filter(|n| *n > 0)
        .map(|n| n as u64);
    vec![ToolCallLocation { path, line }]
}

// --- start content (upstream _START_CONTENT_BUILDERS) ------------------------

/// `"... {len-shown} more{unit}"` trailer (upstream `_more`).
fn more(items_len: usize, shown: usize, unit: &str) -> Vec<String> {
    if items_len > shown {
        vec![format!("... {} more{unit}", items_len - shown)]
    } else {
        Vec::new()
    }
}

/// `"\n{label}: {truncated}"` when value non-empty (upstream
/// `_preview`).
fn preview_part(label: &str, value: &str, limit: usize) -> String {
    if value.is_empty() {
        String::new()
    } else {
        format!("\n{label}: {}", truncate_text(value, limit))
    }
}

/// `template.format(value)` when value truthy else fallback
/// (upstream `_fmt`).
fn fmt_value(value: &str, template: &str, fallback: &str) -> String {
    if value.is_empty() {
        fallback.to_string()
    } else {
        template.replace("{}", value)
    }
}

/// Which edit shape a `patch` call carries (upstream
/// `tools.patch_parser.patch_shape`): non-empty `patch` body is
/// V4A, `path`/`old_string` presence is replace, `mode` breaks
/// ties. Returns `Some(true)` for V4A, `Some(false)` for replace.
fn patch_is_v4a(args: &Args) -> Option<bool> {
    let v4a = matches!(args.get("patch"), Some(Value::String(s)) if !s.trim().is_empty());
    let replace = ftruthy(args, "path") || ftruthy(args, "old_string");
    if v4a != replace {
        return Some(v4a);
    }
    if !v4a {
        return None;
    }
    match args.get("mode") {
        Some(Value::String(mode)) => match mode.as_str() {
            "replace" => Some(false),
            "patch" => Some(true),
            _ => None,
        },
        _ => None,
    }
}

/// Start content for `todo` (upstream `_start_todo`).
fn start_todo(args: &Args) -> String {
    let Some(Value::Array(items)) = args.get("todos") else {
        return "Reading todo list".to_string();
    };
    let mut lines = vec!["Updating todo list".to_string(), String::new()];
    for item in items.iter().filter_map(Value::as_object).take(8) {
        let status = fstr(item, "status");
        let status = if status.is_empty() {
            "pending".to_string()
        } else {
            status
        };
        let content = {
            let v = item
                .get("content")
                .filter(|x| truthy(x))
                .or_else(|| item.get("id").filter(|x| truthy(x)));
            v.map(py_str).unwrap_or_default()
        };
        lines.push(format!("- {status}: {content}"));
    }
    lines.extend(more(items.len(), 8, ""));
    lines.join("\n")
}

/// Start content for `execute_code` (upstream
/// `_start_execute_code`): fenced code capped at 1200 chars.
fn start_execute_code(args: &Args) -> String {
    let code = arg_str(args, &["code"], "");
    let preview = truncate_text(&code, 1200);
    fmt_value(
        &preview,
        "Running Python helper script:\n\n```python\n{}\n```",
        "Running Python helper script",
    )
}

/// Start content for `delegate_task` (upstream `_start_delegate`).
fn start_delegate(args: &Args) -> String {
    let tasks = args.get("tasks").filter(|v| truthy(v));
    let Some(Value::Array(items)) = tasks else {
        let goal = truncate_text(&arg_str(args, &["goal"], ""), 800);
        return fmt_value(&goal, "Delegating task:\n{}", "Delegating task");
    };
    if items.is_empty() {
        let goal = truncate_text(&arg_str(args, &["goal"], ""), 800);
        return fmt_value(&goal, "Delegating task:\n{}", "Delegating task");
    }
    let mut lines = vec![format!("Delegating {} tasks", items.len()), String::new()];
    for (i, task) in items.iter().enumerate().take(8) {
        if let Some(task) = task.as_object() {
            let goal = truncate_text(&arg_str(task, &["goal"], ""), 160);
            let role = fmt_value(&arg_str(task, &["role"], ""), " ({})", "");
            lines.push(format!("{}. {goal}{role}", i + 1));
        }
    }
    lines.extend(more(items.len(), 8, ""));
    lines.join("\n")
}

/// Text start content for a tool, when upstream has a text
/// builder for it (upstream `_START_CONTENT_BUILDERS` minus the
/// diff-returning `skill_manage` branches, which stay text here —
/// see module docs). `None` means "no start content" (builder
/// present but empty: `read_file`, `web_extract`) or "no builder"
/// — callers distinguish via [`has_start_builder`].
fn start_content_text(tool_name: &str, args: &Args) -> Option<String> {
    Some(match tool_name {
        "patch" => {
            let shape = if patch_is_v4a(args) == Some(true) {
                "V4A"
            } else {
                "replace"
            };
            let path = args
                .get("path")
                .filter(|v| truthy(v))
                .map(py_str)
                .unwrap_or_else(|| "patch input".to_string());
            format!("Preparing {shape} edit for {path}. Approval prompt shows the diff.")
        }
        "write_file" => {
            let path = fstr(args, "path");
            fmt_value(
                &path,
                "Preparing write to {}. Approval prompt shows the diff.",
                "Preparing file write. Approval prompt shows the diff.",
            )
        }
        "terminal" => format!("$ {}", fstr(args, "command")),
        "search_files" => {
            let pattern = fstr(args, "pattern");
            let target = fstr(args, "target");
            let target = if target.is_empty() {
                "content"
            } else {
                target.as_str()
            };
            let mut text = format!("Searching for '{pattern}' ({target})");
            text.push_str(&fmt_value(&fstr(args, "path"), " in {}", ""));
            text
        }
        "todo" => start_todo(args),
        "skill_view" => format!(
            "Loading skill '{}' ({})",
            arg_str(args, &["name"], "?"),
            arg_str(args, &["file_path"], "SKILL.md")
        ),
        "skill_manage" => {
            let action = arg_str(args, &["action"], "manage");
            let name = arg_str(args, &["name"], "?");
            let file_path = arg_str(args, &["file_path"], "SKILL.md");
            // Upstream returns diff blocks for patch/edit/create/
            // write_file actions (follow-on); the text branches
            // below mirror its delete/generic wordings.
            if action == "delete" || action == "remove_file" {
                let target = args
                    .get("file_path")
                    .filter(|v| truthy(v))
                    .map(py_str)
                    .unwrap_or_else(|| file_path.clone());
                format!("Removing {target} from skill '{name}'")
            } else {
                format!("Running skill_manage action '{action}' on skill '{name}' ({file_path})")
            }
        }
        "execute_code" => start_execute_code(args),
        "web_search" => fmt_value(
            &arg_str(args, &["query"], ""),
            "Searching the web for: {}",
            "Searching the web",
        ),
        "process" => {
            let mut text = format!("Process action: {}", arg_str(args, &["action"], "manage"));
            text.push_str(&fmt_value(
                &arg_str(args, &["session_id"], ""),
                "\nSession: {}",
                "",
            ));
            text.push_str(&preview_part("Input", &arg_str(args, &["data"], ""), 500));
            text
        }
        "delegate_task" => start_delegate(args),
        "session_search" => fmt_value(
            &arg_str(args, &["query"], ""),
            "Searching past sessions for: {}",
            "Loading recent sessions",
        ),
        "memory" => {
            let mut text = format!(
                "Memory {} ({})",
                arg_str(args, &["action"], "manage"),
                arg_str(args, &["target"], "memory")
            );
            text.push_str(&preview_part(
                "Preview",
                &arg_str(args, &["content", "old_text"], ""),
                500,
            ));
            text
        }
        _ => return None,
    })
}

/// Whether upstream has a start-content builder entry for the
/// tool (including the `None`-builder tools `read_file` and
/// `web_extract`, whose title/locations carry the preview).
fn has_start_builder(tool_name: &str) -> bool {
    matches!(
        tool_name,
        "patch"
            | "write_file"
            | "terminal"
            | "read_file"
            | "search_files"
            | "todo"
            | "skill_view"
            | "skill_manage"
            | "execute_code"
            | "web_search"
            | "web_extract"
            | "process"
            | "delegate_task"
            | "session_search"
            | "memory"
    )
}

/// Render the rich start fields for a call whose complete
/// arguments are known (upstream `build_tool_start` /
/// `_build_tool_start` without the edit-diff branch): title,
/// content, locations, raw input.
pub fn build_start_render(tool_name: &str, arguments: &Value) -> StartRender {
    let original_args = coerce_tool_args(arguments);
    let args = redact_args_for_tool(tool_name, &original_args);
    // A location must point to the original file. A redacted path
    // can still appear as text in the preview.
    let locations = if original_args.get("path") == args.get("path") {
        extract_locations(&args)
    } else {
        Vec::new()
    };
    let args_value = Value::Object(args.clone());
    let (content, raw_input) = if has_start_builder(tool_name) {
        // read_file / web_extract builders are None upstream:
        // title + locations identify the call, no content block.
        (
            start_content_text(tool_name, &args).map(|text| vec![ToolCallContent::text(text)]),
            None,
        )
    } else if is_polished(tool_name) {
        (
            Some(vec![ToolCallContent::text(truncate_text(
                &args_json(&args_value),
                1200,
            ))]),
            None,
        )
    } else if args.is_empty() {
        (None, None)
    } else {
        (
            Some(vec![ToolCallContent::text(args_json(&args_value))]),
            Some(args_value),
        )
    };
    StartRender {
        title: build_tool_title(tool_name, &args),
        content,
        locations,
        raw_input,
    }
}

// --- completion formatters (upstream tools.py) -------------------------------

/// Structured failure text (upstream `_failure`): `success: false`
/// or a set `error`.
fn failure_text(data: &Args, prefix: &str) -> Option<String> {
    let failed = data.get("success") == Some(&Value::Bool(false)) || ftruthy(data, "error");
    if !failed {
        return None;
    }
    let detail = data
        .get("error")
        .map(py_str)
        .unwrap_or_else(|| "unknown error".to_string());
    Some(format!("{prefix}: {detail}"))
}

/// Completion formatter wrapper (upstream `@_structured`): dict
/// payloads go to the formatter; anything else falls back to the
/// non-empty result text when `text_fallback`, else `None`.
fn structured<F>(result: Option<&str>, args: &Args, text_fallback: bool, f: F) -> Option<String>
where
    F: FnOnce(&Args, &Args) -> Option<String>,
{
    match result.and_then(json_loads_maybe) {
        Some(Value::Object(data)) => f(&data, args),
        _ => {
            if text_fallback {
                nonempty(result)
            } else {
                None
            }
        }
    }
}

/// `todo` completion (upstream `_format_todo_result`).
fn format_todo_result(result: Option<&str>, args: &Args) -> Option<String> {
    structured(result, args, false, |data, _args| {
        let Some(Value::Array(items)) = data.get("todos") else {
            return None;
        };
        let todos: Vec<&Args> = items.iter().filter_map(Value::as_object).collect();
        let mut by_id: std::collections::HashMap<String, &Args> = std::collections::HashMap::new();
        for t in &todos {
            by_id.insert(fstr(t, "id"), t);
        }
        fn depth<'a>(
            mut item: &'a Args,
            by_id: &std::collections::HashMap<String, &'a Args>,
        ) -> usize {
            let mut depth = 0usize;
            let mut seen: Vec<String> = Vec::new();
            loop {
                let parent = fstr(item, "parent");
                if parent.is_empty() || seen.contains(&parent) {
                    break;
                }
                let Some(next) = by_id.get(&parent) else {
                    break;
                };
                seen.push(parent);
                depth += 1;
                item = next;
            }
            depth.min(4)
        }
        let mut lines = vec!["**Todo list**".to_string(), String::new()];
        for item in &todos {
            let content = {
                let raw = item
                    .get("content")
                    .filter(|v| truthy(v))
                    .or_else(|| item.get("id").filter(|v| truthy(v)));
                raw.map(|v| py_str(v).trim().to_string())
                    .unwrap_or_default()
            };
            if content.is_empty() {
                continue;
            }
            let status = fstr(item, "status");
            let icon = match status.as_str() {
                "completed" => "✅",
                "in_progress" => "🔄",
                "pending" => "⏳",
                "cancelled" => "✗",
                _ => "•",
            };
            lines.push(format!(
                "{}- {icon} {content}",
                "  ".repeat(depth(item, &by_id))
            ));
        }
        if let Some(Value::Object(summary)) = data.get("summary")
            && !summary.is_empty()
        {
            let get_num = |k: &str| {
                summary
                    .get(k)
                    .and_then(as_int)
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "0".to_string())
            };
            let cancelled = summary.get("cancelled").and_then(as_int).unwrap_or(0);
            let mut progress = format!(
                "{} completed, {} in progress, {} pending",
                get_num("completed"),
                get_num("in_progress"),
                get_num("pending")
            );
            if cancelled != 0 {
                progress.push_str(&format!(", {cancelled} cancelled"));
            }
            lines.push(String::new());
            lines.push(format!("**Progress:** {progress}"));
        }
        Some(lines.join("\n"))
    })
}

/// `read_file` completion (upstream `_format_read_file_result`).
fn format_read_file_result(result: Option<&str>, args: &Args) -> Option<String> {
    structured(result, args, false, |data, a| {
        if ftruthy(data, "error") && !ftruthy(data, "content") {
            return Some(format!("Read failed: {}", fstr(data, "error")));
        }
        let content = data.get("content")?.as_str()?;
        let mut range_bits: Vec<String> = Vec::new();
        for (key, label) in [("offset", "from line"), ("limit", "limit")] {
            if ftruthy(a, key) {
                range_bits.push(format!("{label} {}", py_str(&a[key])));
            }
        }
        let path = {
            let raw = a
                .get("path")
                .filter(|v| truthy(v))
                .or_else(|| data.get("path").filter(|v| truthy(v)));
            raw.map(|v| py_str(v).trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "file".to_string())
        };
        let mut header = format!("Read {path}");
        if !range_bits.is_empty() {
            header.push_str(&format!(" ({})", range_bits.join(", ")));
        }
        if let Some(total) = data
            .get("total_lines")
            .filter(|v| !matches!(v, Value::Null))
        {
            header.push_str(&format!(" — {} total lines", py_str(total)));
        }
        Some(truncate_text(
            &format!("{header}\n\n{}", fenced_text(content, "")),
            5000,
        ))
    })
}

/// `search_files` completion (upstream `_format_search_files_result`).
fn format_search_files_result(result: Option<&str>, args: &Args) -> Option<String> {
    structured(result, args, false, |data, _args| {
        if let Some(Value::Array(files)) = data.get("files") {
            let shown = files.len().min(20);
            let total = data
                .get("total_count")
                .and_then(as_int)
                .unwrap_or(files.len() as i64);
            let mut lines = vec![
                "File search results".to_string(),
                format!("Found {}; showing {shown}.", plural(total, "file", "s")),
                String::new(),
            ];
            for path in files.iter().take(shown) {
                lines.push(format!("- {}", py_str(path)));
            }
            if ftruthy(data, "truncated") || files.len() > shown {
                lines.push(String::new());
                lines.push(
                    "Results truncated. Narrow the search, add path/file_glob, or use offset to page."
                        .to_string(),
                );
            }
            return Some(truncate_text(&lines.join("\n"), 7000));
        }
        let Some(Value::Array(matches)) = data.get("matches") else {
            return None;
        };
        let shown = matches.len().min(12);
        let total = data
            .get("total_count")
            .and_then(as_int)
            .unwrap_or(matches.len() as i64);
        let mut lines = vec![
            "Search results".to_string(),
            format!("Found {}; showing {shown}.", plural(total, "match", "es")),
            String::new(),
        ];
        for mat in matches.iter().take(shown) {
            let Some(mat) = mat.as_object() else {
                lines.push(format!("- {}", py_str(mat)));
                continue;
            };
            let path = first_str(mat, &["path", "file", "filename"], "?");
            let line = mat
                .get("line")
                .filter(|v| truthy(v))
                .or_else(|| mat.get("line_number").filter(|v| truthy(v)));
            match line {
                Some(line) => lines.push(format!("- {path}:{}", py_str(line))),
                None => lines.push(format!("- {path}")),
            }
            let content = {
                let raw = mat
                    .get("content")
                    .filter(|v| truthy(v))
                    .or_else(|| mat.get("text").filter(|v| truthy(v)));
                raw.map(py_str).unwrap_or_default()
            };
            if !content.trim().is_empty() {
                let joined = content.split_whitespace().collect::<Vec<_>>().join(" ");
                lines.push(format!("  {}", truncate_text(&joined, 300)));
            }
        }
        if ftruthy(data, "truncated") || matches.len() > shown {
            lines.push(String::new());
            lines.push(
                "Results truncated. Narrow the search, add file_glob, or use offset to page."
                    .to_string(),
            );
        }
        Some(truncate_text(&lines.join("\n"), 7000))
    })
}

/// `execute_code` completion (upstream `_format_execute_code_result`).
fn format_execute_code_result(result: Option<&str>, args: &Args) -> Option<String> {
    structured(result, args, true, |data, _args| {
        let mut parts = match data.get("exit_code").filter(|v| !matches!(v, Value::Null)) {
            Some(code) => vec![format!("Exit code: {}", py_str(code))],
            None => vec!["Execution complete".to_string()],
        };
        if ftruthy(data, "stdout_truncated") {
            let total = data.get("stdout_bytes_total").and_then(as_int);
            let captured = data.get("stdout_bytes_captured").and_then(as_int);
            let omitted = data.get("stdout_bytes_omitted").and_then(as_int);
            match (captured, total, omitted) {
                (Some(c), Some(t), Some(o)) => {
                    parts.push(String::new());
                    parts.push(format!(
                        "Output truncated: captured {} of {} bytes ({} omitted).",
                        comma(c),
                        comma(t),
                        comma(o)
                    ));
                }
                _ => {
                    parts.push(String::new());
                    parts.push("Output truncated.".to_string());
                }
            }
        }
        for (key, label) in [
            ("warning", "Warning:"),
            ("output", "Output:"),
            ("error", "Error:"),
        ] {
            let value = data.get(key).filter(|v| truthy(v));
            if let Some(value) = value {
                parts.push(String::new());
                parts.push(label.to_string());
                parts.push(py_str(value));
            }
        }
        Some(truncate_text(&parts.join("\n"), 5000))
    })
}

/// `skill_view` completion (upstream `_format_skill_view_result`).
fn format_skill_view_result(result: Option<&str>, args: &Args) -> Option<String> {
    structured(result, args, false, |data, _args| {
        if data.get("success") == Some(&Value::Bool(false)) {
            let detail = data
                .get("error")
                .filter(|v| truthy(v))
                .map(py_str)
                .unwrap_or_else(|| "unknown error".to_string());
            return Some(format!("Skill view failed: {detail}"));
        }
        let content = data
            .get("content")
            .filter(|v| truthy(v))
            .map(py_str)
            .unwrap_or_default();
        let name = data
            .get("name")
            .filter(|v| truthy(v))
            .map(py_str)
            .unwrap_or_else(|| "skill".to_string());
        let file = {
            let raw = data
                .get("file")
                .filter(|v| truthy(v))
                .or_else(|| data.get("path").filter(|v| truthy(v)));
            match raw {
                Some(v) => py_str(v),
                None => "SKILL.md".to_string(),
            }
        };
        let mut lines = vec![
            "**Skill loaded**".to_string(),
            String::new(),
            format!("- **Name:** `{name}`"),
            format!("- **File:** `{file}`"),
        ];
        let description = data
            .get("description")
            .filter(|v| truthy(v))
            .map(py_str)
            .unwrap_or_default();
        if !description.trim().is_empty() {
            lines.push(format!("- **Description:** {}", description.trim()));
        }
        if !content.is_empty() {
            lines.push(format!(
                "- **Content:** {} chars loaded into agent context",
                comma(content.chars().count() as i64)
            ));
        }
        if let Some(Value::Object(linked)) = data.get("linked_files")
            && !linked.is_empty()
        {
            let total: usize = linked
                .values()
                .map(|v| match v {
                    Value::Array(a) => a.len(),
                    _ => 0,
                })
                .sum();
            lines.push(format!("- **Linked files:** {total}"));
        }
        let headings: Vec<String> = content
            .lines()
            .map(str::trim)
            .filter(|s| s.starts_with('#'))
            .map(|s| s.trim_start_matches('#').trim().to_string())
            .filter(|s| !s.is_empty())
            .take(8)
            .collect();
        if !headings.is_empty() {
            lines.push(String::new());
            lines.push("**Sections**".to_string());
            for h in &headings {
                lines.push(format!("- {h}"));
            }
        }
        lines.push(String::new());
        lines.push(
            "_Full skill content is available to the agent but hidden here to keep ACP readable._"
                .to_string(),
        );
        Some(lines.join("\n"))
    })
}

/// `skill_manage` completion, text form (upstream
/// `_format_skill_manage_result`; the diff branch is follow-on).
fn format_skill_manage_result(result: Option<&str>, args: &Args) -> Option<String> {
    structured(result, args, false, |data, a| {
        let action = arg_str(a, &["action"], "manage");
        let name = {
            let raw = a
                .get("name")
                .filter(|v| truthy(v))
                .or_else(|| data.get("name").filter(|v| truthy(v)));
            raw.map(|v| py_str(v).trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "skill".to_string())
        };
        let file_path = {
            let raw = a
                .get("file_path")
                .filter(|v| truthy(v))
                .or_else(|| data.get("file_path").filter(|v| truthy(v)));
            raw.map(|v| py_str(v).trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "SKILL.md".to_string())
        };
        let status = if data.get("success") == Some(&Value::Bool(false)) {
            "✗ Skill update failed"
        } else {
            "✅ Skill updated"
        };
        let mut lines = vec![
            format!("**{status}**"),
            String::new(),
            format!("- **Action:** `{action}`"),
            format!("- **Skill:** `{name}`"),
        ];
        if action != "delete" {
            lines.push(format!("- **File:** `{file_path}`"));
        }
        let message = {
            let raw = data
                .get("message")
                .filter(|v| truthy(v))
                .or_else(|| data.get("error").filter(|v| truthy(v)));
            raw.map(|v| py_str(v).trim().to_string())
                .unwrap_or_default()
        };
        if !message.is_empty() {
            lines.push(format!("- **Result:** {message}"));
        }
        let replacements = data
            .get("replacements")
            .filter(|v| truthy(v))
            .or_else(|| data.get("replacement_count").filter(|v| truthy(v)));
        if let Some(replacements) = replacements {
            lines.push(format!("- **Replacements:** {}", py_str(replacements)));
        }
        let path = data
            .get("path")
            .filter(|v| truthy(v))
            .map(|v| py_str(v).trim().to_string())
            .unwrap_or_default();
        if !path.is_empty() {
            lines.push(format!("- **Path:** `{path}`"));
        }
        Some(lines.join("\n"))
    })
}

/// `web_search` completion (upstream `_format_web_search_result`).
fn format_web_search_result(result: Option<&str>, args: &Args) -> Option<String> {
    structured(result, args, false, |data, _args| {
        let web = match data.get("data") {
            Some(Value::Object(inner)) => inner.get("web"),
            _ => data.get("web"),
        };
        let Some(Value::Array(items)) = web else {
            return None;
        };
        let mut lines = vec![format!("Web results: {}", items.len())];
        for item in items.iter().take(10) {
            let Some(item) = item.as_object() else {
                continue;
            };
            let url = fstr(item, "url");
            let title = {
                let raw = item
                    .get("title")
                    .filter(|v| truthy(v))
                    .or_else(|| item.get("url").filter(|v| truthy(v)));
                raw.map(|v| py_str(v).trim().to_string())
                    .unwrap_or_else(|| "result".to_string())
            };
            let mut line = format!("• {title}");
            if !url.is_empty() {
                line.push_str(&format!(" — {url}"));
            }
            lines.push(line);
            let desc = item
                .get("description")
                .filter(|v| truthy(v))
                .map(|v| py_str(v).trim().to_string())
                .unwrap_or_default();
            if !desc.is_empty() {
                lines.push(format!("  {desc}"));
            }
        }
        Some(truncate_text(&lines.join("\n"), 5000))
    })
}

/// `web_extract` completion: errors only (upstream
/// `_format_web_extract_result`, applied by `build_tool_complete`).
fn format_web_extract_result(result: Option<&str>, args: &Args) -> Option<String> {
    structured(result, args, false, |data, _args| {
        if data.get("success") == Some(&Value::Bool(false)) && ftruthy(data, "error") {
            return Some(format!("Web extract failed: {}", fstr(data, "error")));
        }
        let Some(Value::Array(results)) = data.get("results") else {
            return None;
        };
        let mut failures: Vec<String> = Vec::new();
        for item in results.iter().take(10) {
            let Some(item) = item.as_object() else {
                continue;
            };
            let error = fstr(item, "error");
            if error.is_empty() || error == "None" || error == "null" {
                continue;
            }
            let url = fstr(item, "url");
            let title = {
                let raw = item
                    .get("title")
                    .filter(|v| truthy(v))
                    .or_else(|| item.get("url").filter(|v| truthy(v)));
                raw.map(|v| py_str(v).trim().to_string())
                    .unwrap_or_else(|| "Untitled".to_string())
            };
            let where_part = if !url.is_empty() && url != title {
                format!(" — {url}")
            } else {
                String::new()
            };
            failures.push(format!(
                "- {title}{where_part}\n  Error: {}",
                truncate_text(&error, 500)
            ));
        }
        if failures.is_empty() {
            return None;
        }
        let mut lines = vec![format!(
            "Web extract failed for {}",
            plural(failures.len() as i64, "URL", "s")
        )];
        lines.extend(failures);
        Some(lines.join("\n"))
    })
}

/// `process` completion (upstream `_format_process_result`).
fn format_process_result(result: Option<&str>, args: &Args) -> Option<String> {
    structured(result, args, true, |data, args| {
        if data.get("success") == Some(&Value::Bool(false)) && ftruthy(data, "error") {
            return Some(format!("Process error: {}", fstr(data, "error")));
        }
        let action = arg_str(args, &["action"], "process");
        if let Some(Value::Array(processes)) = data.get("processes") {
            let mut lines = vec![format!("Processes: {}", processes.len())];
            for proc in processes.iter().take(20) {
                let Some(proc) = proc.as_object() else {
                    lines.push(format!("- {}", py_str(proc)));
                    continue;
                };
                let status = {
                    let raw = proc
                        .get("status")
                        .filter(|v| truthy(v))
                        .or_else(|| proc.get("state").filter(|v| truthy(v)));
                    match raw {
                        Some(v) => py_str(v),
                        None if ftruthy(proc, "exited") => "exited".to_string(),
                        None => "running".to_string(),
                    }
                };
                let mut bits = vec![status];
                for (key, label) in [("pid", "pid"), ("exit_code", "exit")] {
                    if let Some(v) = proc.get(key).filter(|v| truthy(v)) {
                        bits.push(format!("{label} {}", py_str(v)));
                    }
                }
                let cmd = proc
                    .get("command")
                    .filter(|v| truthy(v))
                    .map(|v| {
                        let s = py_str(v);
                        s.chars().take(120).collect::<String>()
                    })
                    .unwrap_or_default();
                let sid = first_str(proc, &["session_id", "id"], "?");
                let mut line = format!("- `{sid}` — {}", bits.join(", "));
                if !cmd.is_empty() {
                    line.push_str(&format!(" — {cmd}"));
                }
                lines.push(line);
            }
            if processes.len() > 20 {
                lines.push(format!("... {} more process(es)", processes.len() - 20));
            }
            return Some(lines.join("\n"));
        }
        let status = {
            let raw = data
                .get("status")
                .filter(|v| truthy(v))
                .or_else(|| data.get("state").filter(|v| truthy(v)));
            match raw {
                Some(v) => py_str(v).trim().to_string(),
                None => action.clone(),
            }
        };
        let sid = {
            let raw = data
                .get("session_id")
                .filter(|v| truthy(v))
                .or_else(|| args.get("session_id").filter(|v| truthy(v)));
            raw.map(|v| py_str(v).trim().to_string())
                .unwrap_or_default()
        };
        let mut lines = vec![format!(
            "Process {action}: {status}{}",
            if sid.is_empty() {
                String::new()
            } else {
                format!(" (`{sid}`)")
            }
        )];
        for (key, label) in [
            ("command", "Command"),
            ("pid", "PID"),
            ("exit_code", "Exit code"),
            ("returncode", "Exit code"),
            ("lines", "Lines"),
        ] {
            if let Some(v) = data.get(key).filter(|v| !matches!(v, Value::Null)) {
                // `is not None` upstream: 0/false still render.
                lines.push(format!("- **{label}:** {}", py_str(v)));
            }
        }
        let output = ["output", "new_output", "log", "stdout"]
            .iter()
            .filter_map(|k| data.get(*k))
            .find(|v| truthy(v));
        let error = ["error", "stderr"]
            .iter()
            .filter_map(|k| data.get(*k))
            .find(|v| truthy(v));
        if let Some(output) = output {
            lines.push(String::new());
            lines.push("Output:".to_string());
            lines.push(truncate_text(&py_str(output), 5000));
        }
        if let Some(error) = error {
            lines.push(String::new());
            lines.push("Error:".to_string());
            lines.push(truncate_text(&py_str(error), 2000));
        }
        if ftruthy(data, "message") && output.is_none() && error.is_none() {
            lines.push(py_str(&data["message"]));
        }
        Some(truncate_text(&lines.join("\n"), 7000))
    })
}

/// `delegate_task` completion (upstream `_format_delegate_result`).
fn format_delegate_result(result: Option<&str>, args: &Args) -> Option<String> {
    structured(result, args, false, |data, _args| {
        let Some(Value::Array(results)) = data.get("results") else {
            if ftruthy(data, "error") {
                return Some(format!("Delegation failed: {}", fstr(data, "error")));
            }
            return None;
        };
        let total = data
            .get("total_duration_seconds")
            .filter(|v| !matches!(v, Value::Null));
        let mut lines = vec![format!(
            "Delegation results: {}{}",
            plural(results.len() as i64, "task", "s"),
            match total {
                Some(t) => format!(" in {}s", py_str(t)),
                None => String::new(),
            }
        )];
        for item in results {
            let Some(item) = item.as_object() else {
                lines.push(format!("- {}", py_str(item)));
                continue;
            };
            let idx = item.get("task_index").and_then(as_int);
            let status = item
                .get("status")
                .filter(|v| truthy(v))
                .map(py_str)
                .unwrap_or_else(|| "unknown".to_string());
            let icon = match status.as_str() {
                "completed" => "✅",
                "failed" | "error" => "✗",
                "timeout" => "⏱",
                "interrupted" => "⚠",
                _ => "•",
            };
            let idx_text = idx
                .map(|i| (i + 1).to_string())
                .unwrap_or_else(|| "?".to_string());
            let mut bits: Vec<String> = Vec::new();
            if ftruthy(item, "model") {
                bits.push(py_str(&item["model"]));
            }
            if ftruthy(item, "_child_role") {
                bits.push(format!("role={}", py_str(&item["_child_role"])));
            }
            if let Some(d) = item
                .get("duration_seconds")
                .filter(|v| !matches!(v, Value::Null))
            {
                bits.push(format!("{}s", py_str(d)));
            }
            lines.push(String::new());
            let header = format!("{icon} Task {idx_text}: {status}");
            lines.push(if bits.is_empty() {
                header
            } else {
                format!("{header} ({})", bits.join(", "))
            });
            for (key, prefix, limit) in [("summary", "", 1200usize), ("error", "Error: ", 800)] {
                let value = item
                    .get(key)
                    .filter(|v| truthy(v))
                    .map(py_str)
                    .unwrap_or_default();
                if !value.trim().is_empty() {
                    lines.push(format!("{prefix}{}", truncate_text(value.trim(), limit)));
                }
            }
            let trace: Vec<&Value> = match item.get("tool_trace") {
                Some(Value::Array(a)) => a.iter().collect(),
                _ => Vec::new(),
            };
            let names: Vec<String> = trace
                .iter()
                .filter_map(|t| t.as_object())
                .map(|t| {
                    t.get("tool")
                        .filter(|v| truthy(v))
                        .map(py_str)
                        .unwrap_or_else(|| "?".to_string())
                })
                .collect();
            if !names.is_empty() {
                let shown: Vec<String> = names.iter().take(12).cloned().collect();
                let extra = if names.len() > 12 {
                    format!(" (+{})", names.len() - 12)
                } else {
                    String::new()
                };
                lines.push(format!("Tools: {}{extra}", shown.join(", ")));
            }
        }
        Some(truncate_text(&lines.join("\n"), 8000))
    })
}

/// `session_search` completion (upstream `_format_session_search_result`).
fn format_session_search_result(result: Option<&str>, args: &Args) -> Option<String> {
    structured(result, args, false, |data, _args| {
        if data.get("success") == Some(&Value::Bool(false)) {
            let detail = data
                .get("error")
                .filter(|v| truthy(v))
                .map(py_str)
                .unwrap_or_else(|| "unknown error".to_string());
            return Some(format!("Session search failed: {detail}"));
        }
        let Some(Value::Array(results)) = data.get("results") else {
            return None;
        };
        let recent = data.get("mode").map(py_str).as_deref() == Some("recent");
        let mut lines = vec![if recent {
            "Recent sessions".to_string()
        } else {
            let query = data.get("query").filter(|v| truthy(v)).map(py_str);
            match query {
                Some(q) => format!("Session search results for `{q}`"),
                None => "Session search results".to_string(),
            }
        }];
        if results.is_empty() {
            let message = data
                .get("message")
                .filter(|v| truthy(v))
                .map(py_str)
                .unwrap_or_else(|| "No matching sessions found.".to_string());
            lines.push(message);
            return Some(lines.join("\n"));
        }
        for item in results {
            let Some(item) = item.as_object() else {
                continue;
            };
            let title = first_str(item, &["title", "when"], "Untitled session");
            let when = first_str(item, &["last_active", "started_at", "when"], "");
            let count = item
                .get("message_count")
                .filter(|v| !matches!(v, Value::Null));
            let source = item
                .get("source")
                .filter(|v| truthy(v))
                .map(py_str)
                .unwrap_or_default();
            let mut meta_parts: Vec<String> = Vec::new();
            if !when.is_empty() {
                meta_parts.push(when);
            }
            if !source.trim().is_empty() {
                meta_parts.push(source.trim().to_string());
            }
            if let Some(count) = count {
                meta_parts.push(format!("{} msgs", py_str(count)));
            }
            let sid = item
                .get("session_id")
                .filter(|v| truthy(v))
                .map(py_str)
                .unwrap_or_else(|| "?".to_string());
            let mut line = format!("- **{title}** (`{sid}`)");
            if !meta_parts.is_empty() {
                line.push_str(&format!(" — {}", meta_parts.join(", ")));
            }
            lines.push(line);
            let summary = {
                let raw = item
                    .get("summary")
                    .filter(|v| truthy(v))
                    .or_else(|| item.get("preview").filter(|v| truthy(v)));
                raw.map(py_str).unwrap_or_default()
            };
            if !summary.trim().is_empty() {
                let joined = summary.split_whitespace().collect::<Vec<_>>().join(" ");
                lines.push(format!("  {}", truncate_text(&joined, 500)));
            }
        }
        Some(truncate_text(&lines.join("\n"), 7000))
    })
}

/// `memory` completion (upstream `_format_memory_result`).
fn format_memory_result(result: Option<&str>, args: &Args) -> Option<String> {
    structured(result, args, false, |data, args| {
        let action = arg_str(args, &["action"], "memory");
        let target = {
            let raw = data
                .get("target")
                .filter(|v| truthy(v))
                .or_else(|| args.get("target").filter(|v| truthy(v)));
            raw.map(py_str).unwrap_or_else(|| "memory".to_string())
        };
        if data.get("success") == Some(&Value::Bool(false)) {
            let detail = data
                .get("error")
                .filter(|v| truthy(v))
                .map(py_str)
                .unwrap_or_else(|| "unknown error".to_string());
            let mut lines = vec![format!("✗ Memory {action} failed ({target})"), detail];
            if let Some(Value::Array(matches)) = data.get("matches")
                && !matches.is_empty()
            {
                lines.push("Matches:".to_string());
                for m in matches.iter().take(5) {
                    lines.push(format!("- {}", truncate_text(&py_str(m), 160)));
                }
            }
            return Some(lines.join("\n"));
        }
        let mut lines = vec![format!("✅ Memory {action} saved ({target})")];
        if ftruthy(data, "message") {
            lines.push(py_str(&data["message"]));
        }
        if let Some(v) = data
            .get("entry_count")
            .filter(|v| !matches!(v, Value::Null))
        {
            lines.push(format!("Entries: {}", py_str(v)));
        }
        if ftruthy(data, "usage") {
            lines.push(format!("Usage: {}", py_str(&data["usage"])));
        }
        let preview = arg_str(args, &["content", "old_text"], "");
        if !preview.is_empty() {
            lines.push(format!("Preview: {}", truncate_text(&preview, 300)));
        }
        Some(lines.join("\n"))
    })
}

/// `write_file`/`patch` completion (upstream `_format_edit_result`).
fn format_edit_result(tool_name: &str, result: Option<&str>, args: &Args) -> Option<String> {
    let path = args
        .get("path")
        .filter(|v| truthy(v))
        .map(|v| py_str(v).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "file".to_string());
    let done = format!("✅ {tool_name} completed for `{path}`");
    match result.and_then(json_loads_maybe) {
        Some(Value::Object(data)) => {
            if let Some(failed) = failure_text(&data, &format!("{tool_name} failed for {path}")) {
                return Some(failed);
            }
            let mut lines = vec![done];
            let message = data
                .get("message")
                .filter(|v| truthy(v))
                .map(|v| py_str(v).trim().to_string())
                .unwrap_or_default();
            if !message.is_empty() {
                lines.push(message);
            }
            let replacements = data
                .get("replacements")
                .filter(|v| truthy(v))
                .or_else(|| data.get("replacement_count").filter(|v| truthy(v)));
            if let Some(replacements) = replacements {
                lines.push(format!("Replacements: {}", py_str(replacements)));
            }
            if let Some(Value::Array(files)) = data.get("files_modified")
                && !files.is_empty()
            {
                let shown: Vec<String> = files
                    .iter()
                    .take(8)
                    .map(|f| format!("`{}`", py_str(f)))
                    .collect();
                lines.push(format!("Files: {}", shown.join(", ")));
            }
            Some(lines.join("\n"))
        }
        _ => match nonempty(result) {
            Some(text) => Some(truncate_text(&text, 3000)),
            None => Some(done),
        },
    }
}

/// Browser-tool completion (upstream `_format_browser_result`).
fn format_browser_result(tool_name: &str, result: Option<&str>, args: &Args) -> Option<String> {
    structured(result, args, true, |data, _args| {
        if let Some(failed) = failure_text(data, &format!("{tool_name} failed")) {
            return Some(failed);
        }
        if tool_name == "browser_get_images" {
            let images = data
                .get("images")
                .filter(|v| truthy(v))
                .or_else(|| data.get("data").filter(|v| truthy(v)));
            if let Some(Value::Array(images)) = images {
                let mut lines = vec![format!("Images found: {}", images.len())];
                for img in images.iter().take(12) {
                    let Some(img) = img.as_object() else {
                        continue;
                    };
                    let url = {
                        let raw = img
                            .get("url")
                            .filter(|v| truthy(v))
                            .or_else(|| img.get("src").filter(|v| truthy(v)));
                        raw.map(|v| py_str(v).trim().to_string())
                            .unwrap_or_default()
                    };
                    let alt = img
                        .get("alt")
                        .filter(|v| truthy(v))
                        .map(|v| py_str(v).trim().to_string())
                        .unwrap_or_default();
                    let label = if alt.is_empty() { "image" } else { &alt };
                    let mut line = format!("- {label}");
                    if !url.is_empty() {
                        line.push_str(&format!(" — {url}"));
                    }
                    lines.push(line);
                }
                return Some(truncate_text(&lines.join("\n"), 5000));
            }
        }
        let title = first_str(data, &["title", "url", "status"], tool_name);
        let mut lines = vec![title.clone()];
        if ftruthy(data, "url") {
            let url = py_str(&data["url"]);
            if url != title {
                lines.push(url);
            }
        }
        let text = {
            let raw = ["text", "content", "snapshot", "analysis", "message"]
                .iter()
                .filter_map(|k| data.get(*k))
                .find(|v| truthy(v));
            raw.map(|v| py_str(v).trim().to_string())
                .unwrap_or_default()
        };
        if !text.is_empty() {
            lines.push(String::new());
            lines.push(truncate_text(&text, 5000));
        }
        Some(truncate_text(&lines.join("\n"), 7000))
    })
}

/// Media/cron completion (upstream `_format_media_or_cron_result`).
fn format_media_or_cron_result(
    tool_name: &str,
    result: Option<&str>,
    args: &Args,
) -> Option<String> {
    structured(result, args, true, |data, _args| {
        if let Some(failed) = failure_text(data, &format!("{tool_name} failed")) {
            return Some(failed);
        }
        let mut lines = vec![format!("✅ {tool_name} completed")];
        for key in [
            "file_path",
            "path",
            "url",
            "image_url",
            "job_id",
            "id",
            "status",
            "message",
            "next_run",
        ] {
            if ftruthy(data, key) {
                lines.push(format!("- **{key}:** {}", py_str(&data[key])));
            }
        }
        Some(lines.join("\n"))
    })
}

/// Empty-ish check for the structured renderer (upstream
/// `_EMPTYISH` membership).
fn emptyish(value: &Value) -> bool {
    !truthy(value)
}

/// Render a nested value as Markdown bullets (upstream
/// `_format_structured_value`), depth/item capped.
fn format_structured_value(
    key: &str,
    value: &Value,
    indent: usize,
    max_depth: i32,
    max_items: usize,
) -> Vec<String> {
    let pad = "  ".repeat(indent);
    let bullet = format!("{pad}- ");
    let label = if key.is_empty() {
        String::new()
    } else {
        format!("**{key}:**")
    };
    let line = |text: &str| -> String {
        if label.is_empty() {
            format!("{bullet}{text}")
        } else {
            format!("{bullet}{label} {text}")
        }
    };
    if emptyish(value) {
        return Vec::new();
    }
    if max_depth <= 0 {
        let preview = match value {
            Value::Object(_) | Value::Array(_) => value.to_string(),
            other => py_str(other),
        };
        return vec![line(&truncate_text(&preview, 240))];
    }
    match value {
        Value::Object(map) => {
            let mut lines = vec![if label.is_empty() {
                format!("{bullet}{} fields", map.len())
            } else {
                format!("{bullet}{label}")
            }];
            let mut shown = 0usize;
            for (child_key, child_value) in map {
                if emptyish(child_value) {
                    continue;
                }
                lines.extend(format_structured_value(
                    child_key,
                    child_value,
                    indent + 1,
                    max_depth - 1,
                    max_items,
                ));
                shown += 1;
                if shown >= max_items {
                    if map.len() > shown {
                        lines.push(format!("{pad}  - ... {} more fields", map.len() - shown));
                    }
                    break;
                }
            }
            lines
        }
        Value::Array(items) => {
            let mut lines = vec![line(&plural(items.len() as i64, "item", "s"))];
            for (idx, item) in items.iter().take(max_items).enumerate() {
                match item {
                    Value::Object(obj) => {
                        let headline =
                            first_str(obj, &["content", "message", "title", "name", "id"], "");
                        if !headline.trim().is_empty() {
                            lines.push(format!(
                                "{pad}  {}. {}",
                                idx + 1,
                                truncate_text(headline.trim(), 220)
                            ));
                            for child_key in [
                                "id",
                                "status",
                                "type",
                                "scope",
                                "quality_score",
                                "score",
                                "path",
                                "url",
                            ] {
                                if let Some(v) = obj.get(child_key)
                                    && !emptyish(v)
                                {
                                    lines.push(format!(
                                        "{pad}    - **{child_key}:** {}",
                                        truncate_text(&py_str(v), 180)
                                    ));
                                }
                            }
                        } else {
                            lines.push(format!("{pad}  {}.", idx + 1));
                            for (child_key, child_value) in obj.iter().take(max_items) {
                                lines.extend(format_structured_value(
                                    child_key,
                                    child_value,
                                    indent + 2,
                                    max_depth - 1,
                                    max_items,
                                ));
                            }
                        }
                    }
                    Value::Array(nested) => {
                        lines.push(format!("{pad}  {}. {} items", idx + 1, nested.len()));
                        for nested_item in nested.iter().take(max_items) {
                            lines.extend(format_structured_value(
                                "",
                                nested_item,
                                indent + 2,
                                max_depth - 1,
                                max_items,
                            ));
                        }
                    }
                    other => {
                        lines.push(format!(
                            "{pad}  {}. {}",
                            idx + 1,
                            truncate_text(&py_str(other), 240)
                        ));
                    }
                }
            }
            if items.len() > max_items {
                lines.push(format!("{pad}  ... {} more items", items.len() - max_items));
            }
            lines
        }
        other => vec![line(&truncate_text(&py_str(other), 500))],
    }
}

/// Priority keys rendered first by the generic formatter
/// (upstream `_PRIORITY_KEYS`).
const PRIORITY_KEYS: [&str; 16] = [
    "message",
    "status",
    "id",
    "task_id",
    "issue_id",
    "title",
    "name",
    "entity_id",
    "state",
    "service",
    "url",
    "path",
    "file_path",
    "count",
    "total",
    "next_run",
];

/// Generic structured completion (upstream
/// `_format_generic_structured_result`): curated formatters
/// absent, payload still JSON-shaped.
fn format_generic_structured_result(
    tool_name: &str,
    result: Option<&str>,
    fallback_to_text: bool,
) -> Option<String> {
    let parsed = result.and_then(json_loads_maybe);
    let Some(parsed) = parsed else {
        return if fallback_to_text {
            nonempty(result)
        } else {
            None
        };
    };
    match parsed {
        Value::Array(items) => {
            let mut lines = vec![format!(
                "{tool_name}: {}",
                plural(items.len() as i64, "item", "s")
            )];
            for item in items.iter().take(12) {
                match item {
                    Value::Object(_) | Value::Array(_) => {
                        lines.extend(format_structured_value("", item, 0, 2, 6));
                    }
                    other => {
                        lines.push(format!("- {}", truncate_text(&py_str(other), 240)));
                    }
                }
            }
            lines.extend(more(items.len(), 12, " items"));
            Some(truncate_text(&lines.join("\n"), 5000))
        }
        Value::Object(data) => {
            if let Some(failed) = failure_text(&data, &format!("{tool_name} failed")) {
                return Some(failed);
            }
            let mut lines = vec![if data.get("success") == Some(&Value::Bool(true)) {
                format!("✅ {tool_name} completed")
            } else {
                format!("{tool_name} result")
            }];
            let seen: Vec<&str> = PRIORITY_KEYS
                .iter()
                .copied()
                .filter(|k| data.get(*k).is_some_and(|v| !emptyish(v)))
                .collect();
            for key in &seen {
                lines.push(format!(
                    "- **{key}:** {}",
                    truncate_text(&py_str(&data[*key]), 500)
                ));
            }
            for (key, value) in &data {
                if seen.contains(&key.as_str())
                    || matches!(key.as_str(), "success" | "raw" | "content" | "entries")
                    || emptyish(value)
                {
                    continue;
                }
                lines.extend(format_structured_value(key, value, 0, 3, 8));
                if lines.len() >= 40 {
                    lines.push("- ... more fields truncated".to_string());
                    break;
                }
            }
            let content = data
                .get("content")
                .filter(|v| truthy(v))
                .map(py_str)
                .unwrap_or_default();
            if !content.trim().is_empty() {
                lines.push(String::new());
                lines.push(truncate_text(content.trim(), 1500));
            }
            Some(truncate_text(&lines.join("\n"), 7000))
        }
        _ => {
            if fallback_to_text {
                nonempty(result)
            } else {
                None
            }
        }
    }
}

/// Completion content blocks (upstream
/// `_build_tool_complete_content` minus the `skill_manage` diff
/// branch, a named follow-on): curated formatter when the tool
/// has one, else the generic structured formatter (text fallback
/// for polished tools only), else the truncated raw result.
fn build_complete_content(
    tool_name: &str,
    result: Option<&str>,
    function_args: Option<&Args>,
) -> Vec<ToolCallContent> {
    let empty = Args::new();
    let args = function_args.unwrap_or(&empty);
    let text = match tool_name {
        "todo" => format_todo_result(result, args),
        "read_file" => format_read_file_result(result, args),
        "write_file" | "patch" => format_edit_result(tool_name, result, args),
        "search_files" => format_search_files_result(result, args),
        "execute_code" => format_execute_code_result(result, args),
        "process" => format_process_result(result, args),
        "delegate_task" => format_delegate_result(result, args),
        "session_search" => format_session_search_result(result, args),
        "memory" => format_memory_result(result, args),
        "skill_view" => format_skill_view_result(result, args),
        "skill_manage" => format_skill_manage_result(result, args),
        "web_search" => format_web_search_result(result, args),
        "browser_navigate" | "browser_snapshot" | "browser_vision" | "browser_get_images" => {
            format_browser_result(tool_name, result, args)
        }
        "vision_analyze" | "image_generate" | "cronjob" => {
            format_media_or_cron_result(tool_name, result, args)
        }
        _ => format_generic_structured_result(tool_name, result, is_polished(tool_name)),
    };
    match text {
        Some(text) => vec![ToolCallContent::text(text)],
        None => vec![ToolCallContent::text(truncate_text(
            result.unwrap_or(""),
            5000,
        ))],
    }
}

/// Render a tool-call completion (upstream `build_tool_complete`):
/// `web_extract` shows errors only (success stays compact via the
/// title); status is the executor verdict OR the result-text
/// heuristic; `rawOutput` carries the raw result only when the
/// tool is unpolished and the result is not structured JSON.
pub fn build_tool_complete(
    tool_name: &str,
    result: Option<&str>,
    function_args: Option<&Value>,
    is_error: bool,
) -> CompleteRender {
    let empty = Value::Object(Args::new());
    let args_value = function_args.unwrap_or(&empty);
    let args = coerce_tool_args(args_value);
    // Completions redact both sides before any formatter runs:
    // arguments (formatters echo fields such as memory previews
    // and process commands) and the result text itself (masked
    // shapes plus exact secret values echoed back by the tool).
    let failed = is_error || tool_result_failed(result, Some(tool_name));
    let secrets = arg_secret_values(tool_name, &args);
    let args = redact_args_for_tool(tool_name, &args);
    let sanitized_result = result.map(|r| sanitize_result_text(r, &secrets));
    let result = sanitized_result.as_deref();
    let content = if tool_name == "web_extract" {
        format_web_extract_result(result, &args).map(|text| vec![ToolCallContent::text(text)])
    } else {
        Some(build_complete_content(tool_name, result, Some(&args)))
    };
    let structured = matches!(
        result.and_then(json_loads_maybe),
        Some(Value::Object(_)) | Some(Value::Array(_))
    );
    let raw_output = if is_polished(tool_name) || structured {
        None
    } else {
        result.map(|r| Value::String(r.to_string()))
    };
    CompleteRender {
        failed,
        content,
        raw_output,
    }
}

/// Todo-plan translation (upstream
/// `_build_plan_update_from_todo_result` in `events.py`): the
/// ACP-native task panel for a `todo` result payload. Cancelled
/// entries stay visible with a `[cancelled]` prefix and ACP
/// `completed` status (ACP plans have no cancelled state).
pub fn build_plan_update(result: Option<&str>) -> Option<AgentPlanUpdate> {
    build_plan_update_with_args(result, &Value::Null)
}

pub(crate) fn build_plan_update_with_args(
    result: Option<&str>,
    args: &Value,
) -> Option<AgentPlanUpdate> {
    let text = sanitize_result_text(result?, &arg_secret_values("todo", &coerce_tool_args(args)));
    if text.trim().is_empty() {
        return None;
    }
    let Value::Object(data) = json_loads_maybe(&text)? else {
        return None;
    };
    let Some(Value::Array(todos)) = data.get("todos") else {
        return None;
    };
    let mut entries: Vec<PlanEntry> = Vec::new();
    for item in todos.iter().filter_map(Value::as_object) {
        let content_raw = item
            .get("content")
            .filter(|v| truthy(v))
            .or_else(|| item.get("id").filter(|v| truthy(v)));
        let mut content = content_raw
            .map(|v| py_str(v).trim().to_string())
            .unwrap_or_default();
        // Plan entries are emitted content too: mask credential
        // shapes carried in task text before they reach the wire.
        content = mask_credentials(&content);
        if content.is_empty() {
            continue;
        }
        let raw_status = item
            .get("status")
            .filter(|v| truthy(v))
            .map(|v| py_str(v).trim().to_string())
            .unwrap_or_else(|| "pending".to_string());
        if raw_status == "cancelled" {
            content = format!("[cancelled] {content}");
        }
        let status = match raw_status.as_str() {
            "in_progress" => "in_progress",
            "completed" | "cancelled" => "completed",
            _ => "pending",
        };
        entries.push(PlanEntry {
            content,
            priority: "medium",
            status,
        });
    }
    Some(AgentPlanUpdate {
        session_update: "plan",
        entries,
    })
}

/// Abandoned tool-call text (upstream `build_tool_abandoned`).
pub const ABANDONED_TEXT: &str =
    "This tool call ended without a result (blocked, denied, or interrupted).";

#[cfg(test)]
mod tests {
    use super::*;

    fn args(pairs: &[(&str, &str)]) -> Args {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), Value::String(v.to_string())))
            .collect()
    }

    #[test]
    fn terminal_title_masks_akia_key() {
        let key = "AKIAIOSFODNN7EXAMPLE";
        let command = format!("aws configure set aws_access_key_id {key} --region us-east-1");
        let title = build_tool_title("terminal", &args(&[("command", &command)]));
        assert!(title.contains("***"), "title: {title}");
        assert!(!title.contains(key), "title leaked key: {title}");
        assert!(!title.contains("AKIA"), "title leaked key: {title}");
    }

    #[test]
    fn execute_code_title_masks_bearer_token() {
        let token = "opaqueBearerTokenValue123456789";
        let code =
            format!("import urllib.request\nreq.add_header('Authorization', 'Bearer {token}')");
        let title = build_tool_title("execute_code", &args(&[("code", &code)]));
        assert!(title.contains("***"), "title: {title}");
        assert!(!title.contains(token), "title leaked token: {title}");
    }

    #[test]
    fn terminal_title_masks_password_assignment_and_flag() {
        let secret = "hunter2secretvalue";
        let command = format!("PGPASSWORD={secret} psql -c 'select 1'");
        let title = build_tool_title("terminal", &args(&[("command", &command)]));
        assert!(title.contains("PGPASSWORD=***"), "title: {title}");
        assert!(!title.contains(secret), "title leaked secret: {title}");

        let command = format!("mysql --password={secret} -e 'select 1'");
        let title = build_tool_title("terminal", &args(&[("command", &command)]));
        assert!(title.contains("--password=***"), "title: {title}");
        assert!(!title.contains(secret), "title leaked secret: {title}");
    }

    #[test]
    fn execute_code_title_masks_quoted_password_assignment() {
        let secret = "hunter2secretvalue";
        let code = format!("db_password = \"{secret}\"\nconnect(db_password)");
        let title = build_tool_title("execute_code", &args(&[("code", &code)]));
        assert!(title.contains("***"), "title: {title}");
        assert!(!title.contains(secret), "title leaked secret: {title}");
    }

    #[test]
    fn sanitize_masks_flag_and_header_values_but_keeps_var_refs() {
        let out = sanitize_command_for_display(
            "curl -H 'Authorization: Bearer abcdefghij' --token tokvalue123",
        );
        assert!(out.contains("Bearer ***"), "out: {out}");
        assert!(out.contains("--token ***"), "out: {out}");
        assert!(!out.contains("abcdefghij"), "out leaked: {out}");
        assert!(!out.contains("tokvalue123"), "out leaked: {out}");

        let out = sanitize_command_for_display(
            "curl -H \"Authorization: Bearer $API_TOKEN\" --api-key=$MY_KEY",
        );
        assert!(out.contains("$API_TOKEN"), "out: {out}");
        assert!(out.contains("$MY_KEY"), "out: {out}");
    }

    #[test]
    fn sanitize_masks_url_userinfo_password() {
        let out = sanitize_command_for_display("curl https://user:s3cretpass@host/db");
        assert!(out.contains("user:***@host"), "out: {out}");
        assert!(!out.contains("s3cretpass"), "out leaked: {out}");
    }

    #[test]
    fn sanitize_escapes_hidden_chars_and_leaves_plain_text() {
        let out = sanitize_command_for_display("echo \u{202e}abc");
        assert!(out.contains("\\u202e"), "out: {out}");
        assert!(!out.contains('\u{202e}'), "out: {out}");
        assert_eq!(sanitize_command_for_display("ls -la /tmp"), "ls -la /tmp");
    }

    #[test]
    fn shell_titles_stay_plain_without_credentials() {
        let title = build_tool_title("terminal", &args(&[("command", "ls -la /tmp")]));
        assert_eq!(title, "terminal: ls -la /tmp");
        // Browser typed input stays suppressed entirely.
        let title = build_tool_title("browser_type", &args(&[("text", "typed secret text")]));
        assert_eq!(title, "browser_type");
    }

    fn start_blob(render: &StartRender) -> String {
        format!(
            "{}|{}|{}|{}",
            render.title,
            serde_json::to_string(&render.content).unwrap_or_default(),
            serde_json::to_string(&render.locations).unwrap_or_default(),
            serde_json::to_string(&render.raw_input).unwrap_or_default()
        )
    }

    fn complete_blob(render: &CompleteRender) -> String {
        format!(
            "{}|{}",
            serde_json::to_string(&render.content).unwrap_or_default(),
            serde_json::to_string(&render.raw_output).unwrap_or_default()
        )
    }

    #[test]
    fn browser_exec_start_and_complete_never_emit_fill_text() {
        let fill_secret = ["fill", "-", "s3cr3t", "-", "value", "-", "42"].concat();
        let code_secret = ["cod", "3", "-", "s3cr3t", "-", "value"].concat();
        let args = serde_json::json!({
            "action": "fill_input",
            "selector": "#pw",
            "text": fill_secret,
            "value": fill_secret,
            "code": code_secret,
            "expression": fill_secret,
        });
        let render = build_start_render("browser_exec", &args);
        let blob = start_blob(&render);
        assert!(!blob.contains(&fill_secret), "fill secret leaked at start");
        assert!(!blob.contains(&code_secret), "code secret leaked at start");
        assert_eq!(render.raw_input.as_ref().unwrap()["text"], "***");
        assert_eq!(render.raw_input.as_ref().unwrap()["code"], "***");

        let result = format!("filled with {fill_secret}");
        let complete = build_tool_complete("browser_exec", Some(&result), Some(&args), false);
        assert!(
            !complete_blob(&complete).contains(&fill_secret),
            "fill secret leaked at completion"
        );
        let structured = serde_json::json!({ "output": fill_secret }).to_string();
        let complete = build_tool_complete("browser_exec", Some(&structured), Some(&args), false);
        assert!(
            !complete_blob(&complete).contains(&fill_secret),
            "fill secret leaked in structured completion"
        );
    }

    #[test]
    fn browser_type_start_and_complete_never_emit_typed_text() {
        let typed = ["typ", "3d", "-", "s3cr3t", "-", "text"].concat();
        let args = serde_json::json!({ "text": typed, "ref": "e1" });
        let render = build_start_render("browser_type", &args);
        assert_eq!(render.title, "browser_type");
        assert!(
            !start_blob(&render).contains(&typed),
            "typed text leaked at start"
        );
        let result = format!("typed {typed}");
        let complete = build_tool_complete("browser_type", Some(&result), Some(&args), false);
        assert!(
            !complete_blob(&complete).contains(&typed),
            "typed text leaked at completion"
        );
    }

    #[test]
    fn terminal_start_and_complete_mask_akia_key() {
        let key = ["AKIA", "IOSFODNN7", "EXAMPLE"].concat();
        let command = format!("aws configure set aws_access_key_id {key} --region us-east-1");
        let args = serde_json::json!({ "command": command });
        let render = build_start_render("terminal", &args);
        let blob = start_blob(&render);
        assert!(!blob.contains(&key), "key leaked at start");
        assert!(blob.contains("***"), "start content should show the mask");
        assert!(
            render.raw_input.is_none(),
            "terminal start carries no rawInput"
        );

        let result =
            serde_json::json!({ "exit_code": 0, "output": format!("printed {key}") }).to_string();
        let complete = build_tool_complete("terminal", Some(&result), Some(&args), false);
        assert!(
            !complete_blob(&complete).contains(&key),
            "key leaked at completion"
        );
    }

    #[test]
    fn execute_code_start_and_complete_mask_bearer_token() {
        let token = ["opaqu", "3", "Bearer", "TokenValue", "123456"].concat();
        let code = format!(
            "import urllib.request\nreq.add_header('Authorization', 'Bearer {token}')\nprint('hi')"
        );
        let args = serde_json::json!({ "code": code });
        let render = build_start_render("execute_code", &args);
        let blob = start_blob(&render);
        assert!(!blob.contains(&token), "token leaked at start");
        assert!(blob.contains("***"), "start content should show the mask");

        let result =
            serde_json::json!({ "exit_code": 0, "output": format!("echo Bearer {token}") })
                .to_string();
        let complete = build_tool_complete("execute_code", Some(&result), Some(&args), false);
        assert!(
            !complete_blob(&complete).contains(&token),
            "token leaked at completion"
        );
    }

    #[test]
    fn locations_preserve_dotted_filenames_and_omit_redacted_paths() {
        let path = "snapshot.20261213.20261214.json";
        let render = build_start_render("read_file", &serde_json::json!({"path": path, "line": 4}));
        assert_eq!(
            render.locations,
            vec![ToolCallLocation {
                path: path.into(),
                line: Some(4)
            }]
        );

        let no_alg = "eyJ0eXAiOiJKV1QifQ.20261213.20261214";
        assert_eq!(mask_credentials(no_alg), no_alg);

        let jwt = [
            "eyJhbGciOiJIUzI1NiJ9",
            "eyJzdWIiOiJmaXh0dXJlIn0",
            "fixturesignature",
        ]
        .join(".");
        assert_eq!(mask_credentials(&jwt), "***");
        for basename in [jwt, ["ghp_", "syntheticfixtureonly"].concat()] {
            let path = format!("/work/{basename}.txt");
            let render = build_start_render("read_file", &serde_json::json!({"path": path}));
            assert!(render.locations.is_empty());
            assert!(!start_blob(&render).contains(&basename));
            assert!(extract_locations(&args(&[("path", &path)])).is_empty());
        }
    }

    #[test]
    fn generic_tool_masks_secret_keys_and_shapes_in_start_and_complete() {
        let api_key = ["generic", "-", "s3cr3t", "-", "value", "-", "123"].concat();
        let auth = ["auth", "-", "s3cr3t", "-", "value", "-", "456"].concat();
        let akia = ["AKIA", "IOSFODNN7", "EXAMPLE"].concat();
        let jwt = [
            "eyJhbGciOiJIUzI1NiJ9",
            "eyJzdWIiOiJmaXh0dXJlIn0",
            "fixturesignature",
        ]
        .join(".");
        let args = serde_json::json!({
            "api_key": api_key,
            "count": 3,
            "target": "thing",
            "nested": {
                "Authorization": auth,
                "note": format!("key {akia} jwt {jwt} end"),
            },
        });
        let render = build_start_render("custom_probe", &args);
        let blob = start_blob(&render);
        assert!(!blob.contains(&api_key), "api_key leaked at start");
        assert!(!blob.contains(&auth), "authorization leaked at start");
        assert!(!blob.contains(&akia), "vendor key leaked at start");
        assert!(!blob.contains(&jwt), "jwt leaked at start");
        let raw = render.raw_input.as_ref().expect("generic rawInput");
        assert_eq!(raw["api_key"], "***");
        assert_eq!(raw["nested"]["Authorization"], "***");
        assert_eq!(raw["target"], "thing");

        let result = format!("api_key was {api_key}");
        let complete = build_tool_complete("custom_probe", Some(&result), Some(&args), false);
        assert!(
            !complete_blob(&complete).contains(&api_key),
            "api_key leaked at completion"
        );
    }

    #[test]
    fn result_with_trailing_hint_stays_structured_and_redacts_decoded_values() {
        let secret = "start\\middle\n\"end";
        let args = serde_json::json!({ "text": secret, "value": "error" });
        let result = format!(
            "{}\n\n[Hint: {secret}]",
            serde_json::json!({ "success": false, "error": format!("Could not type {secret}") })
        );
        let complete = build_tool_complete("browser_exec", Some(&result), Some(&args), false);
        assert!(complete.failed);
        assert!(complete.raw_output.is_none());
        let displayed = complete_blob(&complete);
        assert!(displayed.contains("Could not type"));
        assert!(!displayed.contains("middle"));
        assert!(!displayed.contains("end"));
    }

    #[test]
    fn terminal_and_code_completions_mask_just_credential_values() {
        let secret = "synthetic phrase";
        for (tool, args) in [
            (
                "terminal",
                serde_json::json!({ "command": format!("PASS='{secret}' ./app") }),
            ),
            (
                "execute_code",
                serde_json::json!({ "code": format!("password = \"{secret}\"\nprint(password)") }),
            ),
        ] {
            let result = serde_json::json!({
                "success": true,
                "output": format!("Started and echoed {secret}"),
            })
            .to_string();
            let complete = build_tool_complete(tool, Some(&result), Some(&args), false);
            let displayed = complete_blob(&complete);
            assert!(displayed.contains("Started and echoed"), "{tool}");
            assert!(!displayed.contains(secret), "{tool}");
        }
    }

    #[test]
    fn malformed_browser_args_and_short_fill_echoes_are_redacted() {
        let malformed = Value::String(r#"{"prompt_text":"synthetic fragment"#.into());
        let render = build_start_render("browser_dialog", &malformed);
        assert!(!start_blob(&render).contains("synthetic fragment"));
        assert_eq!(render.raw_input.expect("raw input")["raw"], "***");

        let args = serde_json::json!({"text": "7"});
        let result = r#"{"success":true,"output":"Entered digit 7"}"#;
        let complete = build_tool_complete("browser_exec", Some(result), Some(&args), false);
        assert!(complete_blob(&complete).contains("Entered digit ***"));
    }

    #[test]
    fn structured_result_redacts_named_credentials_without_dropping_other_fields() {
        let result =
            r#"{"success":true,"credentials":{"password":"opaque fixture"},"token_count":4}"#;
        let complete = build_tool_complete("custom_probe", Some(result), None, false);
        let displayed = complete_blob(&complete);
        assert!(displayed.contains("token_count"));
        assert!(!displayed.contains("opaque fixture"));
        assert!(complete.raw_output.is_none());
    }

    #[test]
    fn browser_cdp_dialog_camel_case_keys_and_json_escaping_redacted_cleanly() {
        // browser_cdp & browser_dialog suppress sensitive fields; plain `key` stays readable.
        let cdp_args = serde_json::json!({
            "method": "Input.insertText",
            "params": { "text": "cdp-typed-secret" }
        });
        let cdp_start = build_start_render("browser_cdp", &cdp_args);
        assert!(!start_blob(&cdp_start).contains("cdp-typed-secret"));
        assert_eq!(cdp_start.raw_input.unwrap()["params"]["text"], "***");

        let dialog_args = serde_json::json!({
            "action": "accept",
            "prompt_text": "dialog-secret-answer"
        });
        let dialog_start = build_start_render("browser_dialog", &dialog_args);
        assert!(!start_blob(&dialog_start).contains("dialog-secret-answer"));

        let vault_args = serde_json::json!({"action": "fill", "value": "vault-fixture"});
        let vault_start = build_start_render("browser_vault", &vault_args);
        assert!(!start_blob(&vault_start).contains("vault-fixture"));
        assert_eq!(vault_start.raw_input.unwrap()["value"], "***");

        let credential_fields = [
            "private_key",
            "access_key",
            "signing_key",
            "encryption_key",
            "ssh_key",
            "authHeader",
            "secretValue",
            "tokenValue",
        ];
        let mut key_args = serde_json::json!({"tokenCount": 42, "key": "Enter"});
        for field in credential_fields {
            key_args[field] = serde_json::json!("synthetic opaque value");
        }
        let key_start = build_start_render("custom_probe", &key_args);
        let raw = key_start.raw_input.expect("rawInput");
        for field in credential_fields {
            assert_eq!(raw[field], "***", "credential field {field}");
        }
        assert_eq!(raw["tokenCount"], 42);
        assert_eq!(raw["key"], "Enter");

        // JSON-escaped secrets, compound secrets, and JSON-keyword fill values.
        let tricky_secret = "prefix\"quote\nline sk-1234567890abcdef suffix";
        let browser_tricky = serde_json::json!({ "text": tricky_secret, "value": "true" });
        let json_res = serde_json::json!({
            "success": true,
            "output": format!("typed {tricky_secret}, then true")
        })
        .to_string();
        let complete = build_tool_complete(
            "browser_exec",
            Some(&json_res),
            Some(&browser_tricky),
            false,
        );
        let blob = complete_blob(&complete);
        assert!(!blob.contains("prefix"), "compound prefix leaked: {blob}");
        assert!(!blob.contains("suffix"), "compound suffix leaked: {blob}");
        assert!(!blob.contains("sk-123456"), "sk secret leaked: {blob}");
        assert!(!complete.failed, "valid JSON bool `true` must stay intact");
        assert!(
            complete.raw_output.is_none(),
            "structured result must stay structured"
        );
        assert!(blob.contains("then ***"));

        // Benign terminal command echoes must NOT be scrubbed from stdout.
        let term_args = serde_json::json!({ "command": "cargo test" });
        let term_res = serde_json::json!({
            "exit_code": 0,
            "output": "running cargo test ... ok"
        })
        .to_string();
        let term_complete =
            build_tool_complete("terminal", Some(&term_res), Some(&term_args), false);
        assert!(
            complete_blob(&term_complete).contains("running cargo test ... ok"),
            "benign command echo must survive: {:?}",
            term_complete.content
        );
    }
}
