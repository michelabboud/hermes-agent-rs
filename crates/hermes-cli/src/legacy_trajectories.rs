//! Legacy `--save-trajectories` / `--save-sample` trajectory export (package P3).
//!
//! Python sources this ports (read in full):
//! - Flags: `agent/legacy_cli.py:50-53` — `--save-trajectories` /
//!   `--save_trajectories` and `--save-sample` / `--save_sample`, both
//!   `store_true`, forwarded at `agent/legacy_cli.py:89-90`.
//! - Dispatch: `run_agent.main(..., save_trajectories, save_sample)`
//!   (`legacy_cli.py:80-93`); the agent gets `save_trajectories`
//!   (`run_agent.py:1602`) and the sample is written after the
//!   conversation returns (`run_agent.py:1619-1620`).
//! - Append path: `AIAgent._save_trajectory`
//!   (`agent/session_persistence.py:606-612`), gated on
//!   `save_trajectories` and `host_feature_enabled("trajectory_export")`,
//!   called from the turn finalizer (`agent/turn_finalizer.py:754`).
//! - Append writer: `save_trajectory` (`agent/trajectory.py:93-115`):
//!   filename `trajectory_samples.jsonl` when completed else
//!   `failed_trajectories.jsonl`, entry
//!   `{conversations, timestamp, model, completed}`, compact
//!   `json.dumps(..., ensure_ascii=False) + "\n"`, flock + write +
//!   flush, errors logged not raised. `open(filename, "a")` is bare,
//!   so files land in the current working directory (no subdir).
//! - Converter: `convert_to_trajectory_format`
//!   (`agent/agent_runtime_helpers.py:174-200`, helpers `:100-172`):
//!   ShareGPT `{from, value}` turns. Scratchpad conversion lives in
//!   `agent/trajectory.py` (`convert_scratchpad_to_think`); the
//!   multimodal normalizer in `agent/tool_dispatch_helpers.py:402-415`.
//! - Sample writer: `_save_sample_trajectory` (`run_agent.py:1530-1545`):
//!   `sample_{uuid4()[:8]}.json` in the CWD, entry is the append shape
//!   plus `query`, written with `json.dumps(..., indent=2)` via
//!   `open(..., "w")`, errors printed not raised.
//!
//! # Wiring contract (integrator)
//!
//! 1. Declare the module in `crates/hermes-cli/src/main.rs`:
//!    `mod legacy_trajectories;` (or `pub mod legacy_trajectories;`).
//! 2. Add top-level clap bools `save_trajectories`
//!    (`--save-trajectories`, alias `--save_trajectories`) and
//!    `save_sample` (`--save-sample`, alias `--save_sample`), matching
//!    `legacy_cli.py:50-53`. Other packages own the remaining fields.
//! 3. After a legacy turn completes and its messages are durable in
//!    the own-profile store, load them through `SessionPort`
//!    (`StoreHolder::load_messages`, the pattern in `main.rs`
//!    `seed_system_once`), map with [`inputs_from_records`] (reasoning
//!    maps to `None` until the store exposes it), and build a
//!    [`TrajectoryRecordInput`] with `model`, `completed`,
//!    `user_query`, `timestamp_iso: None`, `tools_blob` (the Python
//!    `_format_tools_for_system_message()` equivalent — e.g. serialized
//!    `HermesToolRegistry::definitions()`; this module only substitutes
//!    it into the template), `include_query: false`, and `messages`.
//! 4. `--save-trajectories`: build the record with
//!    [`trajectory_record_json`] and call
//!    [`append_trajectories`]`(&dir, &[record])`. On `Err`, print/log a
//!    warning and continue — Python logs and the turn still succeeds,
//!    so a trajectory failure must not fail the legacy run. `dir` is
//!    [`trajectories_dir`]`(&cwd)` for `<cwd>/trajectories`, or `cwd`
//!    itself for Python's exact bare-CWD layout. `cwd` comes from
//!    `std::env::current_dir()` (fallback `"."` on error).
//! 5. `--save-sample`: same input with `include_query: true`, then
//!    [`save_sample`]`(&dir, &record)`; warn-and-continue on error and
//!    surface the returned path like `run_agent.py:1542`
//!    ("Sample trajectory saved to: ...").
//! 6. Both flags may be set: Python appends inside turn finalization
//!    and writes the sample after `run_conversation` returns — do both.
//! 7. Local own-profile only: the Python `trajectory_export` host gate
//!    (`session_persistence.py:609`) suppresses hosted-tenant export.
//!    Never call these functions with another profile's messages or a
//!    hosted transcript; this module opens no database itself.
//!
//! # Deliberate divergences from Python
//!
//! - Redaction: Python wraps both entries in `redact_trajectory_value`
//!   (`agent/trajectory.py`) at the persistence boundary. No equivalent
//!   entry redactor exists in this crate's dependency graph yet, so
//!   records built here are unredacted. Apply a Rust redactor before
//!   appending/saving when one is available; until then, do not feed
//!   secret-bearing sessions through these writers.
//! - Locking: Python holds `flock` (or an `msvcrt` range lock) around
//!   write + flush (`agent/trajectory.py`, #12684). Rust std has no
//!   `flock` without `libc`; appends use one `write_all` on an
//!   `O_APPEND` handle plus `flush`. Concurrent multi-process appends
//!   of very large lines could interleave; a single legacy invocation
//!   is unaffected.
//! - Timestamp: Python uses local naive `datetime.now().isoformat()`.
//!   [`trajectory_record_json`] uses `timestamp_iso` verbatim when set,
//!   else UTC [`now_iso8601_utc`] (`Z` suffix). Pass a local ISO string
//!   to match Python byte-for-byte.
//! - Malformed tool calls: Python assumes validated calls (a `KeyError`
//!   would be swallowed by the turn-finalizer guard). Rust never
//!   panics: non-object entries are skipped, a missing name becomes
//!   `"unknown"`, missing/invalid arguments become `{}`, and an
//!   explicit JSON `null` arguments value is preserved verbatim.
//! - Multimodal normalization is a no-op here: Python rewrites image
//!   parts and multimodal tool results
//!   (`tool_dispatch_helpers.py:402-415`), but `MessageRecord.content`
//!   is text-only (`Option<String>`).
//! - [`trajectories_dir`] groups under `<cwd>/trajectories` per the P3
//!   spec; Python itself writes bare filenames in the CWD. Pass `cwd`
//!   directly as `dir` for exact Python layout. A profile-home
//!   alternative (e.g. `<profile_home>/trajectories`) is deliberately
//!   not the default: Python is CWD-relative.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use hermes_contracts::MessageRecord;
use serde_json::{Value, json};

/// Subdirectory name returned by [`trajectories_dir`].
pub const TRAJECTORIES_DIR_NAME: &str = "trajectories";
/// JSONL file for completed conversations (Python `save_trajectory` default).
pub const TRAJECTORY_SAMPLES_FILENAME: &str = "trajectory_samples.jsonl";
/// JSONL file for incomplete conversations (Python `save_trajectory` default).
pub const FAILED_TRAJECTORIES_FILENAME: &str = "failed_trajectories.jsonl";
/// Prefix of every `--save-sample` file (Python: `sample_{uuid4()[:8]}.json`).
pub const SAMPLE_FILENAME_PREFIX: &str = "sample_";
/// Extension of every `--save-sample` file.
pub const SAMPLE_FILENAME_EXTENSION: &str = "json";

/// Python `_TRAJECTORY_SYSTEM_PROMPT` (`agent_runtime_helpers.py:100-112`)
/// after `str.format(tools=...)` expansion; `{tools}` is substituted once.
const TRAJECTORY_SYSTEM_PROMPT_TEMPLATE: &str = concat!(
    "You are a function calling AI model. You are provided with function signatures within <tools> </tools> XML tags. ",
    "You may call one or more functions to assist with the user query. If available tools are not relevant in assisting ",
    "with user query, just respond in natural conversational language. Don't make assumptions about what values to plug ",
    "into functions. After calling & executing the functions, you will be provided with function results within ",
    "<tool_response> </tool_response> XML tags. Here are the available tools:\n",
    "<tools>\n{tools}\n</tools>\n",
    "For each function call return a JSON object, with the following pydantic model json schema for each:\n",
    "{'title': 'FunctionCall', 'type': 'object', 'properties': {'name': {'title': 'Name', 'type': 'string'}, ",
    "'arguments': {'title': 'Arguments', 'type': 'object'}}, 'required': ['name', 'arguments']}\n",
    "Each function call should be enclosed within <tool_call> </tool_call> XML tags.\n",
    "Example:\n<tool_call>\n{'name': <function-name>,'arguments': <args-dict>}\n</tool_call>"
);

/// One store message as plain owned data, mirroring `MessageRecord`
/// fields (`crates/hermes-contracts/src/session.rs:95-111`) plus the
/// Python-only `reasoning` field the converter reads
/// (`agent_runtime_helpers.py` `_trajectory_gpt_prefix`). Loaded store
/// rows map `reasoning` to `None` until the store exposes it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TrajectoryMessageInput {
    /// Speaker role (`"user"`, `"assistant"`, `"tool"`, `"system"`, …).
    pub role: String,
    /// Message text content, if any.
    pub content: Option<String>,
    /// Tool name for `role = "tool"` rows, if any. Kept for parity with
    /// `MessageRecord`; Python names tool responses positionally from
    /// the assistant's `tool_calls`, not from this field.
    pub tool_name: Option<String>,
    /// Serialized tool calls for assistant rows, if any.
    pub tool_calls: Option<Value>,
    /// Id of the tool call this result answers, if any.
    pub tool_call_id: Option<String>,
    /// Epoch-seconds timestamp.
    pub timestamp: f64,
    /// Durable per-message identity, if the caller stamped one.
    pub message_uid: Option<String>,
    /// Native reasoning text (Python `msg["reasoning"]`), if any.
    pub reasoning: Option<String>,
}

impl TrajectoryMessageInput {
    /// Map one own-store [`MessageRecord`] into trajectory input data.
    pub fn from_record(record: &MessageRecord) -> Self {
        Self {
            role: record.role.clone(),
            content: record.content.clone(),
            tool_name: record.tool_name.clone(),
            tool_calls: record.tool_calls.clone(),
            tool_call_id: record.tool_call_id.clone(),
            timestamp: record.timestamp,
            message_uid: record.message_uid.clone(),
            reasoning: None,
        }
    }
}

impl From<&MessageRecord> for TrajectoryMessageInput {
    fn from(record: &MessageRecord) -> Self {
        Self::from_record(record)
    }
}

impl From<MessageRecord> for TrajectoryMessageInput {
    fn from(record: MessageRecord) -> Self {
        Self::from_record(&record)
    }
}

/// Map own-store records (loaded via `SessionPort::load_messages`) into
/// trajectory inputs, preserving transcript order.
pub fn inputs_from_records(records: &[MessageRecord]) -> Vec<TrajectoryMessageInput> {
    records
        .iter()
        .map(TrajectoryMessageInput::from_record)
        .collect()
}

/// Everything [`trajectory_record_json`] needs for one record. Session
/// fields (`model`, `completed`, `user_query`) plus the transcript.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TrajectoryRecordInput {
    /// Model id recorded on the entry (Python `model`).
    pub model: String,
    /// Whether the conversation completed; selects the JSONL file.
    pub completed: bool,
    /// User query echoed as the header human turn (and, for samples,
    /// the `query` field). Python passes the summarized user message
    /// for appends and the raw query for samples.
    pub user_query: String,
    /// ISO-8601 timestamp string recorded verbatim; `None` (or blank)
    /// uses [`now_iso8601_utc`]. Tests inject a fixed value.
    pub timestamp_iso: Option<String>,
    /// Tool-definitions blob substituted into the system template
    /// (Python `agent._format_tools_for_system_message()` result).
    pub tools_blob: String,
    /// `false` for the append shape `{conversations, timestamp, model,
    /// completed}`; `true` adds `query` for the sample shape
    /// (`run_agent.py:1535-1538`).
    pub include_query: bool,
    /// Transcript messages in order; index 0 is skipped exactly like
    /// Python (assumed to be the system row already in the header).
    pub messages: Vec<TrajectoryMessageInput>,
}

/// `(year, month, day)` for `days` since 1970-01-01 (proleptic
/// Gregorian calendar; Howard Hinnant's civil-from-days algorithm).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Format epoch seconds/nanoseconds as UTC ISO-8601:
/// `1970-01-01T00:00:00Z`, with a fractional part (trailing zeros
/// trimmed) only when `nanos` is nonzero.
pub fn format_iso8601_utc(epoch_secs: i64, nanos: u32) -> String {
    let days = epoch_secs.div_euclid(86_400);
    let secs_of_day = epoch_secs.rem_euclid(86_400);
    let (hour, minute, second) = (
        (secs_of_day / 3_600) as u32,
        ((secs_of_day % 3_600) / 60) as u32,
        (secs_of_day % 60) as u32,
    );
    let (year, month, day) = civil_from_days(days);
    let base = format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}");
    if nanos == 0 {
        format!("{base}Z")
    } else {
        let frac = format!("{nanos:09}");
        format!("{base}.{}Z", frac.trim_end_matches('0'))
    }
}

/// Current UTC time as ISO-8601 (see [`format_iso8601_utc`]). Falls
/// back to the epoch if the system clock reads before 1970.
pub fn now_iso8601_utc() -> String {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => format_iso8601_utc(d.as_secs() as i64, d.subsec_nanos()),
        Err(_) => format_iso8601_utc(0, 0),
    }
}

/// Try to fill `buf` from the OS CSPRNG (`/dev/urandom`, Unix only).
/// Returns `false` on non-Unix targets or any read failure; never
/// panics.
#[cfg(unix)]
fn fill_from_urandom(buf: &mut [u8]) -> bool {
    use std::io::Read;
    match std::fs::File::open("/dev/urandom") {
        Ok(mut f) => f.read_exact(buf).is_ok(),
        Err(_) => false,
    }
}

/// Non-Unix fallback is always the time/counter seed in
/// [`fill_random_bytes`].
#[cfg(not(unix))]
fn fill_from_urandom(_buf: &mut [u8]) -> bool {
    false
}

/// Fill `buf` with random-looking bytes using std only. Primary source
/// is the OS CSPRNG via `/dev/urandom` when readable; otherwise a
/// SplitMix64 stream seeded from system-time nanoseconds, the process
/// id, and a process-global atomic counter (distinct per call). The
/// fallback only needs to avoid collisions between sample filenames,
/// which the Python 8-hex truncation already bounds to 32 bits.
fn fill_random_bytes(buf: &mut [u8]) {
    if fill_from_urandom(buf) {
        return;
    }
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut state =
        nanos ^ (u64::from(std::process::id()) << 32) ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for chunk in buf.chunks_mut(8) {
        // SplitMix64 step.
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        chunk.copy_from_slice(&z.to_le_bytes()[..chunk.len()]);
    }
}

/// Mint a fresh UUID v4-shaped string (`8-4-4-4-12` hex, version `4`,
/// variant `[89ab]`), std-only. Entropy source: `/dev/urandom` when
/// available, else the seeded fallback in [`fill_random_bytes`].
pub fn new_uuid_v4_string() -> String {
    let mut bytes = [0u8; 16];
    fill_random_bytes(&mut bytes);
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let hex = |slice: &[u8]| slice.iter().map(|b| format!("{b:02x}")).collect::<String>();
    format!(
        "{}-{}-{}-{}-{}",
        hex(&bytes[0..4]),
        hex(&bytes[4..6]),
        hex(&bytes[6..8]),
        hex(&bytes[8..10]),
        hex(&bytes[10..16])
    )
}

/// Sample filename for a UUID string, mirroring Python
/// `f"sample_{str(uuid.uuid4())[:8]}.json"` (`run_agent.py:1532`):
/// only the first 8 characters of the UUID are used.
pub fn sample_filename_for(uuid_str: &str) -> String {
    let prefix: String = uuid_str.chars().take(8).collect();
    format!("{SAMPLE_FILENAME_PREFIX}{prefix}.{SAMPLE_FILENAME_EXTENSION}")
}

/// A fresh sample filename with a newly minted UUID (see
/// [`sample_filename_for`]).
pub fn new_sample_filename() -> String {
    sample_filename_for(&new_uuid_v4_string())
}

/// JSON-dump a string the way Python `json.dumps(..., ensure_ascii=False)`
/// does for the cases trajectories contain: raw UTF-8, only quotes,
/// backslashes, and control characters escaped.
fn dumps_string(value: &str) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "\"\"".to_owned())
}

/// JSON-dump a value with Python's default separators (`", "`, `": "`)
/// and `ensure_ascii=False`, matching the `<tool_call>` /
/// `<tool_response>` payloads Python builds with bare `json.dumps`.
/// Object key order follows the underlying `Value` map; callers that
/// need Python's insertion order build the payload string manually.
fn dumps_value(value: &Value) -> String {
    match value {
        Value::Null => "null".to_owned(),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_owned(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => dumps_string(s),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(dumps_value).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(k, v)| format!("{}: {}", dumps_string(k), dumps_value(v)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

/// Python `convert_scratchpad_to_think` (`agent/trajectory.py`):
/// `<REASONING_SCRATCHPAD>` tags become `<think>` tags.
fn convert_scratchpad_to_think(content: &str) -> String {
    content
        .replace("<REASONING_SCRATCHPAD>", "<think>")
        .replace("</REASONING_SCRATCHPAD>", "</think>")
}

/// Python `_trajectory_gpt_prefix` (`agent_runtime_helpers.py:115-119`):
/// leading `<think>` block from native reasoning, if any.
fn trajectory_gpt_prefix(msg: &TrajectoryMessageInput) -> String {
    match &msg.reasoning {
        Some(r) if !r.trim().is_empty() => format!("<think>\n{r}\n</think>\n"),
        _ => String::new(),
    }
}

/// Python `_with_think_block` (`agent_runtime_helpers.py:122-124`):
/// every gpt turn carries a `<think>` block (empty if none).
fn with_think_block(content: &str) -> String {
    if content.contains("<think>") {
        content.to_owned()
    } else {
        format!("<think>\n</think>\n{content}")
    }
}

/// Raw tool-call entries of an assistant message. Python branches on
/// truthiness of `msg["tool_calls"]`; a missing/null/non-array value
/// or an empty array takes the plain-text branch here.
fn tool_calls_list(msg: &TrajectoryMessageInput) -> Vec<Value> {
    match &msg.tool_calls {
        Some(Value::Array(items)) => items.clone(),
        _ => Vec::new(),
    }
}

/// Parse one `function.arguments` value like Python
/// `_trajectory_tool_call_turn` (`agent_runtime_helpers.py:127-144`):
/// strings are JSON-decoded (invalid JSON degrades to `{}`), other
/// values pass through verbatim, a missing key degrades to `{}`.
fn parse_tool_arguments(raw: Option<&Value>) -> Value {
    match raw {
        None => json!({}),
        Some(Value::String(s)) => {
            if s.trim().is_empty() {
                json!({})
            } else {
                serde_json::from_str(s).unwrap_or_else(|_| json!({}))
            }
        }
        Some(other) => other.clone(),
    }
}

/// Function fields from a Chat Completions call or a locally stored flat call.
fn tool_call_function(call: &Value) -> Option<&serde_json::Map<String, Value>> {
    call.get("function").and_then(Value::as_object).or_else(|| {
        call.get("name").and_then(Value::as_str)?;
        call.as_object()
    })
}

/// Python `_trajectory_tool_call_turn`: reasoning prefix, optional
/// scratchpad-converted content, then one `<tool_call>` block per
/// well-formed call, think-blocked and right-trimmed.
fn trajectory_tool_call_turn(msg: &TrajectoryMessageInput, calls: &[Value]) -> String {
    let mut content = trajectory_gpt_prefix(msg);
    if let Some(text) = &msg.content
        && !text.trim().is_empty()
    {
        content.push_str(&convert_scratchpad_to_think(text));
        content.push('\n');
    }
    for call in calls {
        let Some(function) = tool_call_function(call) else {
            continue;
        };
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        let arguments = parse_tool_arguments(function.get("arguments"));
        let payload = format!(
            "{{\"name\": {}, \"arguments\": {}}}",
            dumps_string(name),
            dumps_value(&arguments)
        );
        content.push_str("<tool_call>\n");
        content.push_str(&payload);
        content.push_str("\n</tool_call>\n");
    }
    with_think_block(&content).trim_end().to_owned()
}

/// Python `_trajectory_tool_responses` (`agent_runtime_helpers.py:147-171`):
/// collect `<tool_response>` blocks for the tool run starting at
/// `start`. Match names by call ID when available, with positional
/// matching for older data without IDs. JSON-looking content is
/// decoded and re-dumped compactly. Returns
/// the blocks plus the index just past the run.
fn trajectory_tool_responses(
    calls: &[Value],
    messages: &[TrajectoryMessageInput],
    start: usize,
) -> (Vec<String>, usize) {
    let mut blocks = Vec::new();
    let mut j = start;
    fn call_id(call: &Value) -> Option<&str> {
        call.get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
    }

    let has_call_ids = calls.iter().any(|call| call_id(call).is_some());
    while j < messages.len() && messages[j].role == "tool" {
        let tool_msg = &messages[j];
        let content_value: Value = match &tool_msg.content {
            None => Value::Null,
            Some(text) => {
                let trimmed = text.trim();
                if trimmed.starts_with('{') || trimmed.starts_with('[') {
                    serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.clone()))
                } else {
                    Value::String(text.clone())
                }
            }
        };
        let call = match tool_msg.tool_call_id.as_deref().filter(|id| !id.is_empty()) {
            Some(id) if has_call_ids => calls.iter().find(|call| call_id(call) == Some(id)),
            _ => calls.get(blocks.len()),
        };
        let tool_name = call
            .and_then(tool_call_function)
            .and_then(|function| function.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        let payload = format!(
            "{{\"tool_call_id\": {}, \"name\": {}, \"content\": {}}}",
            dumps_string(tool_msg.tool_call_id.as_deref().unwrap_or("")),
            dumps_string(tool_name),
            dumps_value(&content_value)
        );
        let block = format!("<tool_response>\n{payload}\n</tool_response>");
        blocks.push(block);
        j += 1;
    }
    (blocks, j)
}

/// Convert one transcript to ShareGPT `conversations` turns, mirroring
/// `convert_to_trajectory_format` (`agent_runtime_helpers.py:174-200`):
/// a system turn (template with `tools_blob` substituted) and a human
/// turn (`user_query`) lead; `messages[0]` is then skipped
/// unconditionally; assistant turns become `gpt` (tool calls with
/// their following tool run as one `tool` turn), user turns become
/// `human`, and every other role outside a tool run is dropped. With
/// no messages the result is exactly the two header turns, as in
/// Python. Never panics on malformed tool-call data.
pub fn convert_to_trajectory_format(input: &TrajectoryRecordInput) -> Vec<Value> {
    let system_value = TRAJECTORY_SYSTEM_PROMPT_TEMPLATE.replacen("{tools}", &input.tools_blob, 1);
    let mut trajectory = vec![
        json!({"from": "system", "value": system_value}),
        json!({"from": "human", "value": input.user_query}),
    ];
    let messages = &input.messages;
    let mut i = 1usize;
    while i < messages.len() {
        let msg = &messages[i];
        if msg.role == "assistant" {
            let calls = tool_calls_list(msg);
            if !calls.is_empty() {
                let turn = trajectory_tool_call_turn(msg, &calls);
                trajectory.push(json!({"from": "gpt", "value": turn}));
                let (responses, next) = trajectory_tool_responses(&calls, messages, i + 1);
                if !responses.is_empty() {
                    let joined = responses.join("\n");
                    trajectory.push(json!({"from": "tool", "value": joined}));
                    i = next;
                    continue;
                }
            } else {
                let text = msg.content.as_deref().unwrap_or("");
                let content = format!(
                    "{}{}",
                    trajectory_gpt_prefix(msg),
                    convert_scratchpad_to_think(text)
                );
                let value = with_think_block(&content).trim().to_owned();
                trajectory.push(json!({"from": "gpt", "value": value}));
            }
        } else if msg.role == "user" {
            let value = msg.content.clone().map_or(Value::Null, Value::String);
            trajectory.push(json!({"from": "human", "value": value}));
        }
        i += 1;
    }
    trajectory
}

/// Build one Python trajectory record from session fields plus
/// messages: `{conversations, timestamp, model, completed}`, plus
/// `query` when `input.include_query` is set (the `--save-sample`
/// shape, `run_agent.py:1535-1538`). The timestamp is
/// `input.timestamp_iso` verbatim when non-blank, else
/// [`now_iso8601_utc`]. The returned value is unredacted (see the
/// module-level redaction divergence).
pub fn trajectory_record_json(input: &TrajectoryRecordInput) -> Value {
    let timestamp = match &input.timestamp_iso {
        Some(t) if !t.trim().is_empty() => t.clone(),
        _ => now_iso8601_utc(),
    };
    let mut record = json!({
        "conversations": convert_to_trajectory_format(input),
        "timestamp": timestamp,
        "model": input.model,
        "completed": input.completed,
    });
    if input.include_query
        && let Some(map) = record.as_object_mut()
    {
        map.insert("query".to_owned(), json!(input.user_query));
    }
    record
}

/// Directory grouping for trajectory files: `<cwd>/trajectories`.
/// Python writes bare filenames in the CWD (no subdir); pass `cwd`
/// itself to [`append_trajectories`] / [`save_sample`] for exact
/// Python layout. A profile-home alternative is deliberately not
/// offered as the default (see module docs).
pub fn trajectories_dir(cwd: &Path) -> PathBuf {
    cwd.join(TRAJECTORIES_DIR_NAME)
}

/// JSONL filename for a record's `completed` flag, mirroring
/// `save_trajectory` (`agent/trajectory.py:96-97`).
pub fn trajectory_filename(completed: bool) -> &'static str {
    if completed {
        TRAJECTORY_SAMPLES_FILENAME
    } else {
        FAILED_TRAJECTORIES_FILENAME
    }
}

/// A record's completed flag; missing/non-boolean degrades to `false`
/// (failed file), matching Python's `completed` parameter being
/// required — foreign values simply route to the failed file.
fn record_completed(record: &Value) -> bool {
    record
        .get("completed")
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// Append records as compact JSONL lines under `dir`, creating `dir`
/// recursively when missing. Each record goes to
/// `trajectory_samples.jsonl` or `failed_trajectories.jsonl` by its
/// `completed` field, mirroring `save_trajectory`
/// (`agent/trajectory.py:93-115`): one `write_all` of the compact line
/// plus `"\n"` on an append handle, then `flush`. Lines are compact
/// UTF-8 JSON (`ensure_ascii=False` equivalent). Returns `dir` on
/// success; an empty `records` slice is a no-op that touches nothing.
/// Errors carry the offending path and OS error; never panics.
pub fn append_trajectories(dir: &Path, records: &[Value]) -> Result<PathBuf, String> {
    if records.is_empty() {
        return Ok(dir.to_path_buf());
    }
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("create trajectories dir {}: {e}", dir.display()))?;
    for record in records {
        let path = dir.join(trajectory_filename(record_completed(record)));
        let mut line = serde_json::to_string(record).map_err(|e| {
            format!(
                "serialize trajectory for {path}: {e}",
                path = path.display()
            )
        })?;
        line.push('\n');
        let mut options = OpenOptions::new();
        options.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let mut file = options
            .open(&path)
            .map_err(|e| format!("open trajectory file {}: {e}", path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let permissions = file
                .metadata()
                .map_err(|e| format!("inspect trajectory file {}: {e}", path.display()))?
                .permissions();
            if permissions.mode() & 0o077 != 0 {
                file.set_permissions(std::fs::Permissions::from_mode(permissions.mode() & 0o700))
                    .map_err(|e| format!("secure trajectory file {}: {e}", path.display()))?;
            }
        }
        file.write_all(line.as_bytes())
            .map_err(|e| format!("write trajectory file {}: {e}", path.display()))?;
        file.flush()
            .map_err(|e| format!("flush trajectory file {}: {e}", path.display()))?;
    }
    Ok(dir.to_path_buf())
}

/// Write ONE record to a fresh `sample_<8 hex>.json` file under `dir`
/// (created recursively when missing), pretty-printed with 2-space
/// indent and no trailing newline, mirroring `_save_sample_trajectory`
/// (`run_agent.py:1530-1545`). As in Python (`open(..., "w")`), an
/// existing file with the same name is replaced. Returns the file
/// path; errors carry path context and never panic.
pub fn save_sample(dir: &Path, record: &Value) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("create trajectories dir {}: {e}", dir.display()))?;
    let path = dir.join(new_sample_filename());
    let text = serde_json::to_string_pretty(record)
        .map_err(|e| format!("serialize sample for {path}: {e}", path = path.display()))?;
    crate::backup_zip::write_private_export(&path, text.as_bytes())?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[cfg(unix)]
    #[test]
    fn trajectory_exports_protect_new_files_and_existing_append_targets() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = tempfile::tempdir().unwrap();
        let existing = dir.path().join(TRAJECTORY_SAMPLES_FILENAME);
        fs::write(&existing, "{}\n").unwrap();
        fs::set_permissions(&existing, fs::Permissions::from_mode(0o644)).unwrap();
        let done = serde_json::json!({"completed": true});
        let failed = serde_json::json!({"completed": false});
        append_trajectories(dir.path(), &[done.clone(), failed]).unwrap();
        let sample = save_sample(dir.path(), &done).unwrap();

        assert_eq!(fs::read_to_string(&existing).unwrap().lines().count(), 2);
        for path in [
            existing,
            dir.path().join(trajectory_filename(false)),
            sample,
        ] {
            assert_eq!(path.metadata().unwrap().permissions().mode() & 0o777, 0o600);
        }
    }

    fn msg(role: &str, content: Option<&str>) -> TrajectoryMessageInput {
        TrajectoryMessageInput {
            role: role.to_owned(),
            content: content.map(ToOwned::to_owned),
            ..Default::default()
        }
    }

    fn base_input(messages: Vec<TrajectoryMessageInput>) -> TrajectoryRecordInput {
        TrajectoryRecordInput {
            model: "provider/model".to_owned(),
            completed: true,
            user_query: "hello".to_owned(),
            timestamp_iso: Some("2024-01-02T03:04:05".to_owned()),
            tools_blob: "TOOLS-BLOB".to_owned(),
            include_query: false,
            messages,
        }
    }

    fn sorted_keys(value: &Value) -> Vec<String> {
        let mut keys: Vec<String> = value
            .as_object()
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default();
        keys.sort();
        keys
    }

    fn turn(conversations: &[Value], index: usize) -> (&str, &str) {
        let entry = &conversations[index];
        (
            entry["from"].as_str().expect("from string"),
            entry["value"].as_str().expect("value string"),
        )
    }

    #[test]
    fn record_shape_matches_python_append_entry() {
        let input = base_input(vec![
            msg("system", Some("sys")),
            msg("user", Some("hello")),
            msg("assistant", Some("hi")),
        ]);
        let record = trajectory_record_json(&input);
        assert_eq!(
            sorted_keys(&record),
            ["completed", "conversations", "model", "timestamp"]
        );
        assert_eq!(record["model"], "provider/model");
        assert_eq!(record["timestamp"], "2024-01-02T03:04:05");
        assert_eq!(record["completed"], true);
        let conversations = record["conversations"].as_array().expect("conversations");
        for entry in conversations {
            assert_eq!(sorted_keys(entry), ["from", "value"]);
        }
        // Header human turn plus the loop's user turn: Python duplicates
        // the query when messages[1] is the user row (see module docs).
        assert_eq!(conversations.len(), 4);
        assert_eq!(turn(conversations, 1), ("human", "hello"));
        assert_eq!(turn(conversations, 2), ("human", "hello"));
        assert_eq!(turn(conversations, 3), ("gpt", "<think>\n</think>\nhi"));
    }

    #[test]
    fn record_shape_sample_adds_query() {
        let mut input = base_input(vec![msg("system", Some("sys"))]);
        input.include_query = true;
        let record = trajectory_record_json(&input);
        assert_eq!(
            sorted_keys(&record),
            ["completed", "conversations", "model", "query", "timestamp"]
        );
        assert_eq!(record["query"], "hello");
    }

    #[test]
    fn system_template_substitutes_tools_exactly() {
        let input = base_input(vec![msg("system", Some("sys"))]);
        let conversations = convert_to_trajectory_format(&input);
        let expected = r#"You are a function calling AI model. You are provided with function signatures within <tools> </tools> XML tags. You may call one or more functions to assist with the user query. If available tools are not relevant in assisting with user query, just respond in natural conversational language. Don't make assumptions about what values to plug into functions. After calling & executing the functions, you will be provided with function results within <tool_response> </tool_response> XML tags. Here are the available tools:
<tools>
TOOLS-BLOB
</tools>
For each function call return a JSON object, with the following pydantic model json schema for each:
{'title': 'FunctionCall', 'type': 'object', 'properties': {'name': {'title': 'Name', 'type': 'string'}, 'arguments': {'title': 'Arguments', 'type': 'object'}}, 'required': ['name', 'arguments']}
Each function call should be enclosed within <tool_call> </tool_call> XML tags.
Example:
<tool_call>
{'name': <function-name>,'arguments': <args-dict>}
</tool_call>"#;
        assert_eq!(turn(&conversations, 0), ("system", expected));
    }

    #[test]
    fn empty_messages_yields_header_turns_only() {
        let record = trajectory_record_json(&base_input(vec![]));
        let conversations = record["conversations"].as_array().expect("conversations");
        assert_eq!(conversations.len(), 2);
        assert_eq!(turn(conversations, 0).0, "system");
        assert_eq!(turn(conversations, 1), ("human", "hello"));
        // A lone first message is skipped regardless of role (Python i=1).
        let record = trajectory_record_json(&base_input(vec![msg("user", Some("only"))]));
        let conversations = record["conversations"].as_array().expect("conversations");
        assert_eq!(conversations.len(), 2);
    }

    #[test]
    fn tool_call_turn_and_responses_match_python() {
        let mut assistant = msg("assistant", Some("checking"));
        assistant.reasoning = Some("think1".to_owned());
        assistant.tool_calls = Some(json!([{
            "id": "c1",
            "type": "function",
            "function": {"name": "read_file", "arguments": "{\"path\": \"x\"}"}
        }]));
        let mut tool1 = msg("tool", Some("{\"ok\": true}"));
        tool1.tool_call_id = Some("c1".to_owned());
        let mut tool2 = msg("tool", Some("plain result"));
        tool2.tool_call_id = Some("c2".to_owned());
        let input = base_input(vec![
            msg("system", Some("sys")),
            assistant,
            tool1,
            tool2,
            msg("assistant", Some("done")),
        ]);
        let conversations = convert_to_trajectory_format(&input);
        assert_eq!(conversations.len(), 5);
        assert_eq!(
            turn(&conversations, 2),
            (
                "gpt",
                "<think>\nthink1\n</think>\nchecking\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"x\"}}\n</tool_call>"
            )
        );
        assert_eq!(
            turn(&conversations, 3),
            (
                "tool",
                "<tool_response>\n{\"tool_call_id\": \"c1\", \"name\": \"read_file\", \"content\": {\"ok\": true}}\n</tool_response>\n<tool_response>\n{\"tool_call_id\": \"c2\", \"name\": \"unknown\", \"content\": \"plain result\"}\n</tool_response>"
            )
        );
        assert_eq!(turn(&conversations, 4), ("gpt", "<think>\n</think>\ndone"));
    }

    #[test]
    fn stored_flat_tool_call_and_result_keep_their_names_in_trajectories() {
        let mut assistant = msg("assistant", None);
        assistant.tool_calls = Some(json!([{
            "id": "c1", "name": "read_file", "arguments": {"path": "x"}
        }]));
        let mut result = msg("tool", Some("file body"));
        result.tool_call_id = Some("c1".to_owned());
        let conversations = convert_to_trajectory_format(&base_input(vec![
            msg("system", Some("sys")),
            assistant,
            result,
        ]));
        assert!(
            turn(&conversations, 2)
                .1
                .contains(r#"{"name": "read_file", "arguments": {"path": "x"}}"#)
        );
        assert!(
            turn(&conversations, 3)
                .1
                .contains(r#"{"tool_call_id": "c1", "name": "read_file", "content": "file body"}"#)
        );
    }

    #[test]
    fn tool_results_follow_ids_when_reordered_or_missing() {
        let calls = [
            json!({"id": "first", "name": "read_file"}),
            json!({"id": "second", "name": "search_files"}),
        ];
        let result = |id: Option<&str>| TrajectoryMessageInput {
            tool_call_id: id.map(str::to_owned),
            ..msg("tool", Some("result"))
        };
        let results = [result(Some("second")), result(Some("unmatched"))];
        let (blocks, _) = trajectory_tool_responses(&calls, &results, 0);
        assert!(blocks[0].contains(r#""name": "search_files""#));
        assert!(blocks[1].contains(r#""name": "unknown""#));

        let (blocks, _) = trajectory_tool_responses(&calls, &[result(None)], 0);
        assert!(blocks[0].contains(r#""name": "read_file""#));
        let (blocks, _) = trajectory_tool_responses(
            &[json!({"name": "read_file"})],
            &[result(Some("legacy"))],
            0,
        );
        assert!(blocks[0].contains(r#""name": "read_file""#));
    }

    #[test]
    fn scratchpad_reasoning_and_empty_gpt_turns() {
        let mut reasoning_msg = msg("assistant", Some("answer"));
        reasoning_msg.reasoning = Some("why".to_owned());
        let input = base_input(vec![
            msg("system", Some("sys")),
            msg(
                "assistant",
                Some("<REASONING_SCRATCHPAD>plan</REASONING_SCRATCHPAD>final"),
            ),
            reasoning_msg,
            msg("assistant", None),
        ]);
        let conversations = convert_to_trajectory_format(&input);
        assert_eq!(conversations.len(), 5);
        assert_eq!(turn(&conversations, 2), ("gpt", "<think>plan</think>final"));
        assert_eq!(
            turn(&conversations, 3),
            ("gpt", "<think>\nwhy\n</think>\nanswer")
        );
        assert_eq!(turn(&conversations, 4), ("gpt", "<think>\n</think>"));
    }

    #[test]
    fn malformed_tool_calls_degrade_without_panic() {
        let mut assistant = msg("assistant", Some("working"));
        assistant.tool_calls = Some(json!([
            {"function": {"name": "bad_args", "arguments": "not json"}},
            42,
            {"nope": 1},
            {"function": {"arguments": {"already": "object"}}},
            {"function": {"name": "null_args", "arguments": null}}
        ]));
        let input = base_input(vec![
            msg("system", Some("sys")),
            assistant,
            msg("tool", Some("orphan result")),
            // Orphan tool run above is consumed positionally; a stray
            // developer/system row after index 0 is dropped entirely.
            msg("developer", Some("note")),
        ]);
        let conversations = convert_to_trajectory_format(&input);
        assert_eq!(turn(&conversations, 2).0, "gpt");
        let gpt = turn(&conversations, 2).1;
        assert!(
            gpt.contains("{\"name\": \"bad_args\", \"arguments\": {}}"),
            "{gpt}"
        );
        assert!(
            gpt.contains("{\"name\": \"unknown\", \"arguments\": {\"already\": \"object\"}}"),
            "{gpt}"
        );
        assert!(
            gpt.contains("{\"name\": \"null_args\", \"arguments\": null}"),
            "{gpt}"
        );
        assert_eq!(turn(&conversations, 3).0, "tool");
        assert!(turn(&conversations, 3).1.contains("orphan result"));
        assert_eq!(conversations.len(), 4);
        // Empty tool_calls array takes the plain-text branch in Python.
        let mut plain = msg("assistant", Some("plain"));
        plain.tool_calls = Some(json!([]));
        let input = base_input(vec![msg("system", Some("sys")), plain]);
        let conversations = convert_to_trajectory_format(&input);
        assert_eq!(turn(&conversations, 2), ("gpt", "<think>\n</think>\nplain"));
    }

    #[test]
    fn from_message_record_mapping() {
        let record = MessageRecord {
            role: "assistant".to_owned(),
            content: Some("text".to_owned()),
            tool_name: None,
            tool_calls: Some(json!([{"function": {"name": "f", "arguments": "{}"}}])),
            tool_call_id: None,
            timestamp: 1_700_000_000.5,
            message_uid: Some("uid-1".to_owned()),
        };
        let input = TrajectoryMessageInput::from_record(&record);
        assert_eq!(input.role, "assistant");
        assert_eq!(input.content.as_deref(), Some("text"));
        assert_eq!(input.tool_calls, record.tool_calls);
        assert_eq!(input.timestamp, 1_700_000_000.5);
        assert_eq!(input.message_uid.as_deref(), Some("uid-1"));
        assert_eq!(input.reasoning, None);
        let via_from: TrajectoryMessageInput = (&record).into();
        assert_eq!(via_from, input);
        assert_eq!(
            inputs_from_records(std::slice::from_ref(&record)),
            vec![input.clone()]
        );
        let owned: TrajectoryMessageInput = record.into();
        assert_eq!(owned, input);
    }

    #[test]
    fn default_timestamp_is_populated() {
        let mut input = base_input(vec![]);
        input.timestamp_iso = None;
        let record = trajectory_record_json(&input);
        let ts = record["timestamp"].as_str().expect("timestamp string");
        assert!(ts.ends_with('Z'), "{ts}");
        assert!(ts.len() >= 20, "{ts}");
    }

    #[test]
    fn iso8601_format_known_values() {
        assert_eq!(format_iso8601_utc(0, 0), "1970-01-01T00:00:00Z");
        assert_eq!(format_iso8601_utc(1_700_000_000, 0), "2023-11-14T22:13:20Z");
        assert_eq!(
            format_iso8601_utc(1_700_000_000, 123_456_000),
            "2023-11-14T22:13:20.123456Z"
        );
        assert_eq!(format_iso8601_utc(-86_400, 0), "1969-12-31T00:00:00Z");
        assert_eq!(format_iso8601_utc(951_782_400, 0), "2000-02-29T00:00:00Z");
        let now = now_iso8601_utc();
        assert!(now.ends_with('Z') && now.len() >= 20, "{now}");
    }

    #[test]
    fn uuid_v4_shape_and_uniqueness() {
        let check_shape = |uuid_str: &str| {
            let chars: Vec<char> = uuid_str.chars().collect();
            assert_eq!(chars.len(), 36, "{uuid_str}");
            for &pos in &[8usize, 13, 18, 23] {
                assert_eq!(chars[pos], '-', "{uuid_str}");
            }
            assert_eq!(chars[14], '4', "{uuid_str}");
            assert!("89ab".contains(chars[19]), "{uuid_str}");
            for (i, c) in chars.iter().enumerate() {
                if ![8, 13, 18, 23].contains(&i) {
                    assert!(c.is_ascii_hexdigit(), "{uuid_str}");
                }
            }
        };
        let first = new_uuid_v4_string();
        let second = new_uuid_v4_string();
        check_shape(&first);
        check_shape(&second);
        assert_ne!(first, second);
        assert_eq!(
            sample_filename_for("01234567-89ab-4cde-8abc-0123456789ab"),
            "sample_01234567.json"
        );
    }

    #[test]
    fn trajectories_dir_and_filename_resolution() {
        assert_eq!(
            trajectories_dir(Path::new("/work")),
            PathBuf::from("/work/trajectories")
        );
        assert_eq!(
            trajectories_dir(Path::new("work")),
            PathBuf::from("work/trajectories")
        );
        assert_eq!(trajectory_filename(true), "trajectory_samples.jsonl");
        assert_eq!(trajectory_filename(false), "failed_trajectories.jsonl");
    }

    #[test]
    fn append_creates_dir_and_appends_across_calls() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir = trajectories_dir(tmp.path());
        assert!(!dir.exists());
        let done_input = base_input(vec![
            msg("system", Some("sys")),
            msg("assistant", Some("hi")),
        ]);
        let done = trajectory_record_json(&done_input);
        let mut failed_input = done_input.clone();
        failed_input.completed = false;
        let failed = trajectory_record_json(&failed_input);
        assert_eq!(
            append_trajectories(&dir, std::slice::from_ref(&done)),
            Ok(dir.clone())
        );
        assert_eq!(
            append_trajectories(&dir, &[failed.clone(), done.clone()]),
            Ok(dir.clone())
        );
        let read_lines = |name: &str| -> Vec<Value> {
            let text = fs::read_to_string(dir.join(name)).expect("read jsonl");
            text.lines()
                .map(|line| serde_json::from_str(line).expect("jsonl line"))
                .collect()
        };
        assert_eq!(
            read_lines(TRAJECTORY_SAMPLES_FILENAME),
            vec![done.clone(), done]
        );
        assert_eq!(read_lines(FAILED_TRAJECTORIES_FILENAME), vec![failed]);
        // Compact single-line records, each newline-terminated.
        let raw = fs::read_to_string(dir.join(TRAJECTORY_SAMPLES_FILENAME)).expect("raw");
        assert!(raw.ends_with('\n'));
        assert_eq!(raw.lines().count(), 2);
    }

    #[test]
    fn append_empty_and_missing_completed() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir = tmp.path().join("never-created");
        assert_eq!(append_trajectories(&dir, &[]), Ok(dir.clone()));
        assert!(!dir.exists());
        let foreign = json!({"conversations": [], "note": "no completed field"});
        append_trajectories(&dir, std::slice::from_ref(&foreign)).expect("append foreign");
        let text = fs::read_to_string(dir.join(FAILED_TRAJECTORIES_FILENAME)).expect("failed");
        let parsed: Value = serde_json::from_str(text.trim()).expect("parse");
        assert_eq!(parsed, foreign);
        assert!(!dir.join(TRAJECTORY_SAMPLES_FILENAME).exists());
    }

    #[test]
    fn save_sample_filename_pattern_and_content() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir = trajectories_dir(tmp.path()).join("samples");
        let mut input = base_input(vec![
            msg("system", Some("sys")),
            msg("assistant", Some("hi")),
        ]);
        input.include_query = true;
        let record = trajectory_record_json(&input);
        let path = save_sample(&dir, &record).expect("save sample");
        let name = path
            .file_name()
            .expect("file name")
            .to_string_lossy()
            .into_owned();
        let is_sample = |name: &str| -> bool {
            let Some(mid) = name
                .strip_prefix(SAMPLE_FILENAME_PREFIX)
                .and_then(|s| s.strip_suffix(".json"))
            else {
                return false;
            };
            mid.len() == 8
                && mid
                    .chars()
                    .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c))
        };
        assert!(is_sample(&name), "{name}");
        assert!(
            name.starts_with("sample_") && name.ends_with(".json"),
            "{name}"
        );
        assert_eq!(path.parent(), Some(dir.as_path()));
        let text = fs::read_to_string(&path).expect("read sample");
        // Python parity: pretty indent=2 JSON, no trailing newline.
        assert_eq!(text, serde_json::to_string_pretty(&record).expect("pretty"));
        assert!(text.contains("\n  \""), "{text}");
        assert!(!text.ends_with('\n'));
        let parsed: Value = serde_json::from_str(&text).expect("parse sample");
        assert_eq!(parsed, record);
    }

    #[test]
    fn unwritable_dir_errors_without_panic() {
        let tmp = tempfile::tempdir().expect("tempdir");
        // A regular file where a directory is required: robust even
        // when tests run as root (unlike chmod-based read-only dirs).
        let blocker = tmp.path().join("blocker");
        fs::write(&blocker, b"x").expect("write blocker");
        let record = json!({"completed": true, "conversations": []});
        let err = append_trajectories(&blocker, std::slice::from_ref(&record))
            .expect_err("append must fail");
        assert!(err.contains("blocker"), "{err}");
        let err = save_sample(&blocker, &record).expect_err("sample must fail");
        assert!(err.contains("blocker"), "{err}");
        // Empty append is a no-op even for an unusable dir.
        assert!(append_trajectories(&blocker, &[]).is_ok());
    }
}
