//! Dashboard ops/system APIs (package P3): doctor, checkpoints,
//! hooks, prompt-size, backup, security-audit, curator, portal,
//! analytics, and builtin memory files.
//!
//! Every handler is confined to the target profile's own home
//! (resolved through [`crate::dashboard_api::profile_home`]):
//! - doctor: `hermes-observe` `collect_status`/`doctor_checks`
//!   over the profile's own paths (metadata only for `state.db`);
//! - backup: `hermes-store` portability export of the profile's
//!   own `state.db` into `<home>/backups/`;
//! - analytics: read-only SQL aggregates over the profile's own
//!   `state.db` via `hermes-store`'s never-create reader door;
//! - prompt-size: `hermes-context` tier assembly over profile
//!   facts read from the profile's own text files;
//! - security-audit: `hermes-security` secret scanner over the
//!   profile's own config/skill text files (findings carry file,
//!   kind, and line only — never secret text);
//! - hooks/curator/memory/portal: the profile's own `config.yaml`
//!   sections, `memories/` files, and `.env` key presence.
//!
//! Response shapes mirror the Python routers
//! (`web_routers/ops.py`, `status.py`, `analytics.py`) and the SPA
//! types in `web/src/lib/api.ts`, as noted per handler.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::State;
use axum::http::{StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};

use crate::dashboard_api::{ApiQuery, DashboardState, parse_query, profile_home};
use crate::dashboard_api_models::lock_profile_config;

type ApiResult<T> = Result<T, Response>;

fn err(status: StatusCode, detail: impl Into<String>) -> Response {
    (
        status,
        Json(json!({ "detail": detail.into(), "error": "api_error" })),
    )
        .into_response()
}

fn bad(detail: impl Into<String>) -> Response {
    err(StatusCode::BAD_REQUEST, detail)
}

fn not_found(detail: impl Into<String>) -> Response {
    err(StatusCode::NOT_FOUND, detail)
}

fn conflict(detail: impl Into<String>) -> Response {
    err(StatusCode::CONFLICT, detail)
}

fn server_err(detail: impl Into<String>) -> Response {
    err(StatusCode::INTERNAL_SERVER_ERROR, detail)
}

fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Resolve `?profile=` to (display name, home directory).
fn resolve(state: &DashboardState, uri: &Uri) -> ApiResult<(String, PathBuf)> {
    let query: ApiQuery = parse_query(uri.query().unwrap_or(""));
    let home = profile_home(state, query.profile.as_deref())?;
    let name = query
        .profile
        .map(|p| p.trim().to_owned())
        .filter(|p| !p.is_empty())
        .filter(|p| p != "current")
        .unwrap_or_else(|| "default".to_owned());
    Ok((name, home))
}

// ---- own-profile config.yaml / .env helpers ---------------------------

fn config_path_of(home: &Path) -> PathBuf {
    home.join("config.yaml")
}

fn read_config(home: &Path) -> ApiResult<Value> {
    match std::fs::read_to_string(config_path_of(home)) {
        Ok(text) if !text.trim().is_empty() => hermes_yaml::parse_yaml_to_value(&text)
            .map_err(|e| server_err(format!("config.yaml parse: {e}"))),
        Ok(_) => Ok(Value::Object(Map::new())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Value::Object(Map::new())),
        Err(e) => Err(server_err(format!("config.yaml read: {e}"))),
    }
}

fn write_config_locked(home: &Path, value: &Value) -> ApiResult<()> {
    let yaml_text =
        hermes_yaml::emit_yaml(value).map_err(|e| server_err(format!("config.yaml emit: {e}")))?;
    hermes_config::atomic_write_config_file(&config_path_of(home), yaml_text.as_bytes())
        .map_err(|e| server_err(e.to_string()))
}

/// Read a text file from the profile home; missing/unreadable = empty.
fn read_text_opt(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

fn file_len(path: &Path) -> u64 {
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

/// Key names present in the profile's own `.env` (values never read
/// into any response).
fn env_keys(home: &Path) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for line in read_text_opt(&home.join(".env")).lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((key, _)) = line.split_once('=') {
            let key = key.trim().trim_start_matches("export ").trim();
            if !key.is_empty() {
                out.insert(key.to_owned());
            }
        }
    }
    out
}

/// `(model, provider)` from the config `model` section, mirroring
/// `dashboard_api::profile_row` (string or object form).
fn config_model_provider(config: &Value) -> (String, String) {
    match config.get("model") {
        Some(Value::String(s)) => (s.clone(), String::new()),
        Some(Value::Object(map)) => {
            let model = map
                .get("default")
                .or_else(|| map.get("model"))
                .or_else(|| map.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let provider = map
                .get("provider")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            (model, provider)
        }
        _ => (String::new(), String::new()),
    }
}

// ---- GET|POST /api/ops/doctor -------------------------------------------
// Package shape: {checks:[{name,status,detail}]} from hermes-observe
// doctor_checks (registered for both GET and POST; Python is POST).

async fn doctor_handler(State(state): State<DashboardState>, uri: Uri) -> Response {
    let (name, home) = match resolve(&state, &uri) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let inputs = hermes_observe::StatusInputs {
        profile: name.clone(),
        profile_home: home.clone(),
        logs_dir: home.join("logs"),
        state_db_path: home.join("state.db"),
        metrics_db_path: home.join("metrics.db"),
    };
    let snapshot = match hermes_observe::collect_status(&inputs) {
        Ok(s) => s,
        Err(e) => return server_err(format!("doctor collect: {e}")),
    };
    let checks: Vec<Value> = hermes_observe::doctor_checks(&snapshot)
        .iter()
        .map(|c| {
            json!({
                "name": c.name,
                "status": if c.ok { "ok" } else { "fail" },
                "ok": c.ok,
                "detail": c.detail,
            })
        })
        .collect();
    let overall = if checks.iter().all(|c| c["ok"] == json!(true)) {
        "ok"
    } else {
        "degraded"
    };
    Json(json!({
        "checks": checks,
        "overall": overall,
        "profile": name,
    }))
    .into_response()
}

// ---- /api/ops/checkpoints (+ prune over backups/config-checkpoint) -----
// Python GET shape: {sessions:[{session,files,bytes}],total_bytes}
// over <home>/checkpoints. The package prune dir is
// <home>/backups/config-checkpoint (files); both are reported.

fn config_checkpoint_dir(home: &Path) -> PathBuf {
    home.join("backups").join("config-checkpoint")
}

fn dir_file_stats(dir: &Path) -> (u64, u64) {
    let mut files = 0u64;
    let mut bytes = 0u64;
    fn walk(path: &Path, files: &mut u64, bytes: &mut u64) {
        let Ok(entries) = std::fs::read_dir(path) else {
            return;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk(&p, files, bytes);
            } else if p.is_file() {
                *files += 1;
                *bytes += entry.metadata().map(|m| m.len()).unwrap_or(0);
            }
        }
    }
    walk(dir, &mut files, &mut bytes);
    (files, bytes)
}

async fn list_checkpoints(State(state): State<DashboardState>, uri: Uri) -> Response {
    let (_, home) = match resolve(&state, &uri) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    // Python: per-session shadow-store checkpoints under <home>/checkpoints.
    let mut sessions = Vec::new();
    let mut total_bytes = 0u64;
    let cp_dir = home.join("checkpoints");
    if let Ok(entries) = std::fs::read_dir(&cp_dir) {
        let mut children: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        children.sort();
        // Symlink confinement: only direct children of the profile's
        // own checkpoints dir are listed (no traversal).
        for child in children {
            let name = child
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let (files, bytes) = dir_file_stats(&child);
            total_bytes += bytes;
            sessions.push(json!({ "session": name, "files": files, "bytes": bytes }));
        }
    }
    // Package config-checkpoint files under <home>/backups/config-checkpoint.
    let mut config_checkpoints = Vec::new();
    if let Ok(entries) = std::fs::read_dir(config_checkpoint_dir(&home)) {
        let mut files: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file())
            .collect();
        files.sort();
        for f in files {
            let meta = std::fs::metadata(&f).ok();
            let modified = meta
                .as_ref()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| crate::dashboard_api::iso_from_unix(d.as_secs()))
                .unwrap_or_default();
            config_checkpoints.push(json!({
                "name": f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                "bytes": meta.map(|m| m.len()).unwrap_or(0),
                "modified_at": modified,
            }));
        }
    }
    Json(json!({
        "sessions": sessions,
        "total_bytes": total_bytes,
        "config_checkpoints": config_checkpoints,
    }))
    .into_response()
}

/// Prune the single oldest config-checkpoint file (by mtime, then
/// name). The backups dir is created only here (on prune), never
/// by a read.
async fn prune_checkpoints(
    State(state): State<DashboardState>,
    uri: Uri,
    _body: Option<Json<Value>>,
) -> Response {
    let (_, home) = match resolve(&state, &uri) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let dir = config_checkpoint_dir(&home);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        return server_err(format!("create {}: {e}", dir.display()));
    }
    let mut candidates: Vec<(SystemTime, String, PathBuf)> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let modified = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(UNIX_EPOCH);
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            candidates.push((modified, name, p));
        }
    }
    candidates.sort();
    let mut pruned = Vec::new();
    if let Some((_, name, path)) = candidates.into_iter().next() {
        match std::fs::remove_file(&path) {
            Ok(()) => pruned.push(name),
            Err(e) => return server_err(format!("prune {name}: {e}")),
        }
    }
    Json(json!({ "ok": true, "pruned": pruned, "dir": dir.display().to_string() })).into_response()
}

// ---- GET /api/ops/hooks ---------------------------------------------------
// Python shape: {hooks:[{event,matcher,command,timeout,allowed,
// approved_at,executable}], valid_events} from the config `hooks:`
// block plus <home>/shell-hooks-allowlist.json consent records.

const VALID_EVENTS: &[&str] = &[
    "agent_loop_stopped",
    "api_request_error",
    "kanban_task_blocked",
    "kanban_task_claimed",
    "kanban_task_completed",
    "on_human_input_request",
    "on_human_input_resolved",
    "on_interim_message",
    "on_kanban_dispatch_tick",
    "on_kanban_task_updated",
    "on_kanban_worker_exited",
    "on_kanban_worker_spawned",
    "on_kanban_worker_stale_claim",
    "on_room_member_activity",
    "on_session_delete",
    "on_session_end",
    "on_session_finalize",
    "on_session_open",
    "on_session_prompt",
    "on_session_prompt_settled",
    "on_session_reset",
    "on_session_start",
    "on_skill_lifecycle",
    "on_stream_delta",
    "on_stream_end",
    "on_stream_start",
    "on_tool_start",
    "post_api_request",
    "post_approval_response",
    "post_auxiliary_call",
    "post_gateway_admission",
    "post_llm_call",
    "post_tool_call",
    "pre_api_request",
    "pre_approval_request",
    "post_tool_call",
    "pre_auxiliary_call",
    "pre_gateway_dispatch",
    "pre_llm_call",
    "pre_tool_call",
    "pre_transcription",
    "pre_verify",
    "subagent_start",
    "subagent_stop",
    "transform_api_error_classification",
    "transform_llm_output",
    "transform_terminal_output",
    "transform_tool_result",
];

fn hook_executable(home: &Path, command: &str) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        // Approximation of Python `_command_script_path`: first token
        // with a script extension, else first path-like token.
        let script_exts = [
            ".sh", ".bash", ".zsh", ".fish", ".py", ".rb", ".pl", ".lua", ".js",
        ];
        let mut candidate: Option<String> = None;
        for tok in command.split_whitespace() {
            let lower = tok.to_lowercase();
            if script_exts.iter().any(|e| lower.ends_with(e)) {
                candidate = Some(tok.trim_matches(|c| c == '"' || c == '\'').to_owned());
                break;
            }
        }
        if candidate.is_none() {
            candidate = command
                .split_whitespace()
                .find(|t| t.contains('/'))
                .map(|t| t.trim_matches(|c| c == '"' || c == '\'').to_owned());
        }
        let Some(raw) = candidate else { return false };
        let expanded = if let Some(rest) = raw.strip_prefix("~/") {
            home.join(rest)
        } else if raw == "~" {
            home.to_path_buf()
        } else {
            PathBuf::from(&raw)
        };
        std::fs::metadata(&expanded)
            .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        let _ = (home, command);
        false
    }
}

async fn list_hooks(State(state): State<DashboardState>, uri: Uri) -> Response {
    let (_, home) = match resolve(&state, &uri) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let config = match read_config(&home) {
        Ok(c) => c,
        Err(resp) => return resp,
    };
    // Consent allowlist: <home>/shell-hooks-allowlist.json
    // {"approvals":[{"event","command","approved_at"}]}.
    let allowlist_text = read_text_opt(&home.join("shell-hooks-allowlist.json"));
    let approvals: Vec<Value> = serde_json::from_str::<Value>(&allowlist_text)
        .ok()
        .and_then(|v| v.get("approvals").cloned())
        .filter(|v| v.is_array())
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    let mut hooks = Vec::new();
    if let Some(hooks_cfg) = config.get("hooks").and_then(Value::as_object) {
        for (event, entries) in hooks_cfg {
            if event == "output_spill" || event == "outbound" {
                continue;
            }
            let Some(entries) = entries.as_array() else {
                continue;
            };
            for entry in entries {
                let Some(command) = entry.get("command").and_then(Value::as_str) else {
                    continue;
                };
                if command.trim().is_empty() {
                    continue;
                }
                // Matcher is honored only for tool events (Python).
                let matcher = if event == "pre_tool_call" || event == "post_tool_call" {
                    entry
                        .get("matcher")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned)
                } else {
                    None
                };
                let timeout = entry.get("timeout").and_then(Value::as_i64).unwrap_or(60);
                let approval = approvals.iter().find(|a| {
                    a.get("event").and_then(Value::as_str) == Some(event.as_str())
                        && a.get("command").and_then(Value::as_str) == Some(command)
                });
                hooks.push(json!({
                    "event": event,
                    "matcher": matcher,
                    "command": command,
                    "timeout": timeout,
                    "allowed": approval.is_some(),
                    "approved_at": approval
                        .and_then(|a| a.get("approved_at"))
                        .cloned()
                        .unwrap_or(Value::Null),
                    "executable": hook_executable(&home, command),
                }));
            }
        }
    }
    let mut valid_events: Vec<&str> = VALID_EVENTS.to_vec();
    valid_events.sort_unstable();
    valid_events.dedup();
    Json(json!({ "hooks": hooks, "valid_events": valid_events })).into_response()
}

// ---- POST /api/ops/prompt-size ---------------------------------------------
// Real counts from hermes-context tier assembly over profile facts
// (SOUL.md identity, memories/*.md facts, skills index, config model).

/// Profile memory facts via the shared `hermes-context` loader
/// (§-delimited entries, bounded to the target cap). A missing or
/// unreadable file yields no facts so prompt-size stays a report,
/// never a 500.
fn memory_facts(home: &Path, target: hermes_context::MemoryTarget) -> Vec<String> {
    hermes_context::load_profile_memory_facts(home, target).unwrap_or_default()
}

fn skills_index(home: &Path) -> String {
    let Ok(entries) = std::fs::read_dir(home.join("skills")) else {
        return String::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort();
    names.truncate(500);
    names
        .iter()
        .map(|n| format!("- {n}:"))
        .collect::<Vec<_>>()
        .join("\n")
}

async fn prompt_size(State(state): State<DashboardState>, uri: Uri) -> Response {
    let (name, home) = match resolve(&state, &uri) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let config = match read_config(&home) {
        Ok(c) => c,
        Err(resp) => return resp,
    };
    let (model, provider) = config_model_provider(&config);
    let identity = read_text_opt(&home.join("SOUL.md"));
    let mem_facts = memory_facts(&home, hermes_context::MemoryTarget::Memory);
    let user_line_facts = memory_facts(&home, hermes_context::MemoryTarget::User);
    let today = crate::dashboard_api::iso_from_unix(now_unix_s());
    let date = today.get(..10).unwrap_or(&today).to_owned();
    let facts = hermes_context::PromptFacts {
        version: String::new(),
        identity,
        home_display: home.display().to_string(),
        default_root_display: String::new(),
        profile_name: name,
        date,
        model,
        provider,
        skills_index_text: skills_index(&home),
        memory_facts: mem_facts,
        user_facts: user_line_facts,
        ..hermes_context::PromptFacts::default()
    };
    let prompt = hermes_context::assemble_system_prompt_min(&facts);
    let parts = hermes_context::assemble_system_prompt_parts_min(&facts);
    let sections = [
        ("stable", parts.stable.chars().count()),
        ("context", parts.context.chars().count()),
        ("volatile", parts.volatile.chars().count()),
    ]
    .iter()
    .map(|(n, c)| json!({ "name": n, "chars": c }))
    .collect::<Vec<_>>();
    Json(json!({
        "total_chars": prompt.chars().count(),
        "total_bytes": prompt.len(),
        "sections": sections,
        "sources": {
            "config_yaml_bytes": file_len(&config_path_of(&home)),
            "soul_bytes": file_len(&home.join("SOUL.md")),
            "memory_bytes": file_len(&home.join("memories").join("MEMORY.md")),
            "user_bytes": file_len(&home.join("memories").join("USER.md")),
        },
    }))
    .into_response()
}

// ---- POST /api/ops/backup ----------------------------------------------------
// hermes-store portability export of the profile's own state.db into
// <home>/backups/. A requested output name is reduced to its file
// name component and always lands inside that dir.

fn backup_stamp() -> String {
    let iso = crate::dashboard_api::iso_from_unix(now_unix_s());
    iso.chars().filter(|c| *c != '-' && *c != ':').collect()
}

async fn run_backup(
    State(state): State<DashboardState>,
    uri: Uri,
    body: Option<Json<Value>>,
) -> Response {
    let (_, home) = match resolve(&state, &uri) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let db_path = home.join("state.db");
    if !db_path.is_file() {
        return not_found("no session database (state.db) to back up");
    }
    let backups = home.join("backups");
    let requested = body
        .as_ref()
        .and_then(|Json(v)| v.get("output").and_then(Value::as_str))
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    let file_name = match requested {
        Some(raw) => {
            // Confine: basename only, never a caller-supplied path.
            let base = Path::new(&raw)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let base = base.trim().trim_matches('.');
            if base.is_empty() {
                return bad("output must name a file inside the backups directory");
            }
            if Path::new(base).extension().is_none() {
                format!("{base}.db")
            } else {
                base.to_owned()
            }
        }
        None => {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0);
            format!(
                "hermes-backup-{}-{}-{}.db",
                backup_stamp(),
                std::process::id(),
                nanos
            )
        }
    };
    let output = backups.join(&file_name);
    let holder = match hermes_store::StoreHolder::open_own_db(&db_path) {
        Ok(h) => h,
        Err(e) => return server_err(format!("open own state.db: {e}")),
    };
    match hermes_store::portability::export_snapshot(&holder, &output) {
        Ok(report) => Json(json!({
            "ok": true,
            "archive": output.display().to_string(),
            "output_path": report.output_path.display().to_string(),
            "session_count": report.session_count,
            "message_count": report.message_count,
            "schema_version": report.schema_version,
            "bytes": file_len(&output),
        }))
        .into_response(),
        Err(e) => server_err(format!("backup export: {e}")),
    }
}

// ---- POST /api/ops/security-audit ---------------------------------------------
// hermes-security scanner over the profile's own config + skills text
// files. Findings carry {file,kind,line} only, capped.

const AUDIT_MAX_FILES: usize = 2000;
const AUDIT_MAX_FILE_BYTES: u64 = 512 * 1024;
const AUDIT_MAX_FINDINGS: usize = 500;

fn collect_audit_files(home: &Path, out: &mut Vec<PathBuf>) {
    let mut roots: Vec<PathBuf> = vec![
        home.join("config.yaml"),
        home.join("SOUL.md"),
        home.join("memories").join("MEMORY.md"),
        home.join("memories").join("USER.md"),
    ];
    roots.push(home.join("skills"));
    fn walk(dir: &Path, out: &mut Vec<PathBuf>, budget: &mut usize) {
        if *budget == 0 {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            if *budget == 0 {
                return;
            }
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            if name.starts_with('.') {
                continue;
            }
            if p.is_dir() {
                walk(&p, out, budget);
            } else if p.is_file() {
                out.push(p);
                *budget -= 1;
            }
        }
    }
    let mut budget = AUDIT_MAX_FILES;
    for root in roots {
        if root.is_file() {
            out.push(root);
        } else if root.is_dir() {
            walk(&root, out, &mut budget);
        }
        if out.len() >= AUDIT_MAX_FILES {
            break;
        }
    }
    out.truncate(AUDIT_MAX_FILES);
}

async fn security_audit(State(state): State<DashboardState>, uri: Uri) -> Response {
    let (_, home) = match resolve(&state, &uri) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let mut files = Vec::new();
    collect_audit_files(&home, &mut files);
    use hermes_security::SecretScanner as _;
    let scanner = hermes_security::RegexSecretScanner::new();
    let mut findings: Vec<Value> = Vec::new();
    let mut scanned_files = 0usize;
    let mut truncated = false;
    'outer: for path in &files {
        if file_len(path) > AUDIT_MAX_FILE_BYTES {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(path) else {
            continue;
        };
        scanned_files += 1;
        let rel = path
            .strip_prefix(&home)
            .unwrap_or(path)
            .display()
            .to_string();
        for finding in scanner.scan_text(&text) {
            if findings.len() >= AUDIT_MAX_FINDINGS {
                truncated = true;
                break 'outer;
            }
            let line = text
                .get(..finding.start.min(text.len()))
                .unwrap_or("")
                .matches('\n')
                .count()
                + 1;
            findings.push(json!({ "file": rel, "kind": finding.kind, "line": line }));
        }
    }
    findings.sort_by(|a, b| {
        a["file"]
            .as_str()
            .unwrap_or("")
            .cmp(b["file"].as_str().unwrap_or(""))
            .then_with(|| a["line"].as_u64().cmp(&b["line"].as_u64()))
            .then_with(|| {
                a["kind"]
                    .as_str()
                    .unwrap_or("")
                    .cmp(b["kind"].as_str().unwrap_or(""))
            })
    });
    Json(json!({
        "findings": findings,
        "scanned_files": scanned_files,
        "truncated": truncated,
    }))
    .into_response()
}

// ---- /api/curator -----------------------------------------------------------
// Python shape: {enabled,paused,interval_hours,last_run_at,
// min_idle_hours,stale_after_days,archive_after_days}. Settings come
// from the config `curator:` section (Python defaults when absent);
// both curator runners read paused from <home>/skills/.curator_state.

fn curator_state(home: &Path) -> ApiResult<Value> {
    crate::curator_driver::read_curator_state(home)
        .map(|state| state.unwrap_or_else(|| json!({})))
        .map_err(server_err)
}

fn bounded_count(config: &Value, key: &str, default: i64) -> i64 {
    let v = config.get(key).and_then(Value::as_i64).unwrap_or(default);
    if v < 1 { default } else { v }
}

async fn get_curator(State(state): State<DashboardState>, uri: Uri) -> Response {
    let (_, home) = match resolve_curator_profile(state, uri).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let config = match read_config(&home) {
        Ok(c) => c,
        Err(resp) => return resp,
    };
    let section = config.get("curator").cloned().unwrap_or_else(|| json!({}));
    let state_file = match curator_state(&home) {
        Ok(state_file) => state_file,
        Err(resp) => return resp,
    };
    let paused = state_file.get("paused").and_then(Value::as_bool) == Some(true);
    let last_run_at = state_file
        .get("last_run_at")
        .cloned()
        .unwrap_or_else(|| section.get("last_run_at").cloned().unwrap_or(Value::Null));
    Json(json!({
        "enabled": section.get("enabled").and_then(Value::as_bool).unwrap_or(true),
        "paused": paused,
        "interval_hours": bounded_count(&section, "interval_hours", 168),
        "last_run_at": last_run_at,
        "min_idle_hours": section.get("min_idle_hours").and_then(Value::as_f64).unwrap_or(2.0),
        "stale_after_days": bounded_count(&section, "stale_after_days", 14),
        "archive_after_days": bounded_count(&section, "archive_after_days", 30),
    }))
    .into_response()
}

/// Validate the same canonical profile layout as the scheduler. Resolve
/// only the requested home, so a curator request need not scan all profiles.
async fn resolve_curator_profile(state: DashboardState, uri: Uri) -> ApiResult<(String, PathBuf)> {
    tokio::task::spawn_blocking(move || {
        let (name, home) = resolve(&state, &uri)?;
        let (root, canonical_home) = match (state.home().canonicalize(), home.canonicalize()) {
            (Ok(root), Ok(canonical_home)) => (root, canonical_home),
            (_, Err(e)) if e.kind() == std::io::ErrorKind::NotFound => {
                // Keep the existing missing-home semantics, but refuse
                // dangling aliases rather than letting a writer follow one.
                for path in home.ancestors().take(if name == "default" { 1 } else { 2 }) {
                    match std::fs::symlink_metadata(path) {
                        Ok(meta) if meta.file_type().is_symlink() => {
                            return Err(curator_profile_alias_refused());
                        }
                        Ok(_) => {}
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                        Err(e) => return Err(server_err(format!("inspect curator profile: {e}"))),
                    }
                }
                return Ok((name, home));
            }
            (Err(e), _) | (_, Err(e)) => {
                return Err(server_err(format!("resolve curator profile: {e}")));
            }
        };
        if name == "default" {
            let (_, python_home) =
                crate::cron_ticker::effective_home(&canonical_home).map_err(server_err)?;
            if python_home.is_some() {
                return Err((
                    StatusCode::FORBIDDEN,
                    Json(json!({
                        "error": "api_error",
                        "code": "python_live_profile",
                        "detail": "The curator cannot access the Python live profile",
                    })),
                )
                    .into_response());
            }
        } else if canonical_home != root.join("profiles").join(&name) {
            return Err(curator_profile_alias_refused());
        }
        Ok((name, canonical_home))
    })
    .await
    .map_err(|e| server_err(format!("curator profile resolution task failed: {e}")))?
}

fn curator_profile_alias_refused() -> Response {
    err(
        StatusCode::FORBIDDEN,
        "Profile directory resolves through a symlinked alias",
    )
}

async fn set_curator_paused(
    State(state): State<DashboardState>,
    uri: Uri,
    Json(body): Json<Value>,
) -> Response {
    let (_, home) = match resolve_curator_profile(state, uri).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let Some(paused) = body.get("paused").and_then(Value::as_bool) else {
        return bad("paused must be a boolean");
    };
    let result = tokio::task::spawn_blocking(move || {
        crate::curator_driver::update_curator_state(
            &home,
            || json!({}),
            |state| {
                state["paused"] = json!(paused);
                true
            },
        )
    })
    .await;
    match result {
        Ok(Ok(())) => {}
        Ok(Err(e)) if e.kind() == std::io::ErrorKind::WouldBlock => {
            return err(
                StatusCode::CONFLICT,
                "Another curator state update is in progress",
            );
        }
        Ok(Err(e)) => return server_err(e.to_string()),
        Err(e) => return server_err(format!("curator pause task failed: {e}")),
    }
    Json(json!({ "ok": true, "paused": paused })).into_response()
}

async fn run_curator(State(state): State<DashboardState>, uri: Uri) -> Response {
    use crate::cron_ticker::ProfileInfo;
    use crate::curator_driver::{CuratorDriver, CuratorProfileOutcome};

    let (name, home) = match resolve_curator_profile(state.clone(), uri).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let root = if name == "default" {
        home.clone()
    } else {
        home.parent()
            .and_then(|p| p.parent())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| home.clone())
    };
    let python_root = state.python_root();
    let info = ProfileInfo {
        name: name.clone(),
        home: home.clone(),
        root: root.clone(),
        python_root: python_root.clone(),
    };
    let driver =
        CuratorDriver::production_with_env_snapshot(root, python_root, state.env_snapshot());
    let now = hermes_agent::turn_factory::now_unix_secs();
    let outcome = tokio::task::spawn_blocking(move || {
        let mut driver = driver;
        driver.run_now(&info, now)
    })
    .await;
    let outcome = match outcome {
        Ok(o) => o,
        Err(e) => return server_err(format!("curator run task failed: {e}")),
    };
    match outcome {
        CuratorProfileOutcome::Ran {
            summary,
            counts,
            duration_secs,
            report_dir,
            state_save_error,
        } => Json(json!({
            "ok": true,
            "profile": name,
            "status": "ran",
            "summary": summary,
            "checked": counts.checked,
            "archived": counts.archived,
            "marked_stale": counts.marked_stale,
            "reactivated": counts.reactivated,
            "duration_seconds": duration_secs,
            "report_dir": report_dir.map(|d| d.display().to_string()),
            "state_save_error": state_save_error,
        }))
        .into_response(),
        CuratorProfileOutcome::SkippedDisabled => Json(json!({
            "ok": true, "profile": name, "status": "skipped_disabled",
            "summary": "curator.enabled is false",
        }))
        .into_response(),
        CuratorProfileOutcome::SkippedPaused => Json(json!({
            "ok": true, "profile": name, "status": "skipped_paused",
            "summary": "curator is paused",
        }))
        .into_response(),
        CuratorProfileOutcome::SkippedEstop => Json(json!({
            "ok": true, "profile": name, "status": "skipped_estop",
            "summary": "emergency stop engaged",
        }))
        .into_response(),
        CuratorProfileOutcome::SkippedNoSkillsDir => Json(json!({
            "ok": true, "profile": name, "status": "skipped_no_skills_dir",
            "summary": "profile has no skills directory",
        }))
        .into_response(),
        CuratorProfileOutcome::SkippedLocked => {
            conflict("another process holds the curator-run claim")
        }
        CuratorProfileOutcome::RefusedUnreadableState { error } => {
            server_err(format!("curator state unreadable: {error}"))
        }
        CuratorProfileOutcome::Failed { error } => {
            server_err(format!("curator pass failed: {error}"))
        }
        // Manual runs never seed/defer and never gate on
        // interval/idle, so these variants cannot occur here.
        CuratorProfileOutcome::Seeded
        | CuratorProfileOutcome::SkippedNotDue { .. }
        | CuratorProfileOutcome::SkippedNotIdle { .. } => {
            server_err("curator manual run returned a gated outcome")
        }
    }
}

// ---- GET /api/portal ----------------------------------------------------------
// Python PortalStatus shape plus the package `configured` flag.
// Derived only from own config + .env key presence (no secret values).

async fn get_portal(State(state): State<DashboardState>, uri: Uri) -> Response {
    let (_, home) = match resolve(&state, &uri) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let config = match read_config(&home) {
        Ok(c) => c,
        Err(resp) => return resp,
    };
    let (_, provider) = config_model_provider(&config);
    let has_nous_key = env_keys(&home).contains("NOUS_API_KEY");
    let configured = !provider.is_empty() || has_nous_key;
    let portal_section = config.get("portal").cloned().unwrap_or_else(|| json!({}));
    let portal_url = portal_section
        .get("portal_url")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .or_else(|| {
            if has_nous_key {
                Some("https://portal.nousresearch.com".to_owned())
            } else {
                None
            }
        });
    let inference_url = portal_section
        .get("inference_url")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    Json(json!({
        "configured": configured,
        "logged_in": has_nous_key,
        "portal_url": portal_url,
        "inference_url": inference_url,
        "provider": provider,
        "free_tier": false,
        "account_tier": Value::Null,
        "subscription_url": "https://portal.nousresearch.com/manage-subscription",
        "features": [],
    }))
    .into_response()
}

// ---- GET /api/analytics/usage, /api/analytics/models, /api/analytics ----------
// SPA shapes: AnalyticsResponse (daily/by_model/totals/skills) and
// ModelsAnalyticsResponse (models/totals/period_days). Aggregates are
// read-only SQL over the profile's own state.db `sessions` table.
// The package alias /api/analytics returns the usage shape plus a
// by_source breakdown. Skills/tools breakdowns have no Rust store
// source and are returned empty (see module docs/unresolved).

/// Days a usage query covers when none are asked for.
pub(crate) const USAGE_DEFAULT_DAYS: i64 = 30;
/// Most days a usage query covers.
pub(crate) const USAGE_MAX_DAYS: i64 = 365;

fn parse_days(uri: &Uri) -> i64 {
    for pair in uri.query().unwrap_or("").split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == "days"
            && let Ok(days) = v.parse::<i64>()
        {
            return days.clamp(1, USAGE_MAX_DAYS);
        }
    }
    USAGE_DEFAULT_DAYS
}

/// The sessions a usage query covers: those started since `?1` and, when
/// `?2` is a JSON array of session ids, only these. `NULL` covers the
/// whole profile.
const USAGE_SCOPE_SQL: &str =
    "started_at >= ?1 AND (?2 IS NULL OR id IN (SELECT value FROM json_each(?2)))";

/// The cost of one session as far as it is known, else `NULL`. A writer
/// that does not know a cost leaves it out, or stores zero with the status
/// `unknown` or none; zero counts only when the status vouches for it.
const KNOWN_COST_SQL: &str = "CASE WHEN COALESCE(cost_status, '') = 'unknown' THEN NULL \
     WHEN actual_cost_usd > 0 THEN actual_cost_usd \
     WHEN estimated_cost_usd > 0 THEN estimated_cost_usd \
     WHEN COALESCE(cost_status, '') <> '' THEN COALESCE(actual_cost_usd, estimated_cost_usd) \
     END";

/// The columns [`UsageSum::from_row`] reads, from column 0 on. Every token
/// count is null-safe; reasoning tokens are part of the output tokens.
fn usage_columns() -> String {
    const USED: &str = "(COALESCE(api_call_count,0) > 0 OR COALESCE(input_tokens,0) > 0 \
         OR COALESCE(output_tokens,0) > 0 OR COALESCE(cache_read_tokens,0) > 0 \
         OR COALESCE(cache_write_tokens,0) > 0)";
    format!(
        "COUNT(*), COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0), \
         COALESCE(SUM(cache_read_tokens),0), COALESCE(SUM(cache_write_tokens),0), \
         COALESCE(SUM(reasoning_tokens),0), COALESCE(SUM(api_call_count),0), \
         COALESCE(SUM(message_count),0), COALESCE(SUM(tool_call_count),0), \
         COALESCE(SUM(estimated_cost_usd),0.0), COALESCE(SUM(actual_cost_usd),0.0), \
         SUM({KNOWN_COST_SQL}), COUNT({KNOWN_COST_SQL}), \
         COALESCE(SUM({USED} AND ({KNOWN_COST_SQL}) IS NULL),0), \
         COALESCE(SUM(({KNOWN_COST_SQL}) IS NOT NULL AND cost_status = 'included'),0), \
         COALESCE(SUM(({KNOWN_COST_SQL}) IS NOT NULL AND cost_status IS NOT 'included' \
         AND COALESCE(actual_cost_usd,0) <= 0 AND cost_status IS NOT 'actual'),0)"
    )
}

/// What a set of sessions has used, as their rows record it.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct UsageSum {
    /// Sessions covered.
    pub sessions: i64,
    /// Uncached input tokens.
    pub input: i64,
    /// Output tokens, reasoning included.
    pub output: i64,
    /// Tokens read from a prompt cache.
    pub cache_read: i64,
    /// Tokens written to a prompt cache.
    pub cache_write: i64,
    /// The part of `output` that was reasoning.
    pub reasoning: i64,
    /// Model calls.
    pub api_calls: i64,
    /// Stored messages.
    pub messages: i64,
    /// Tool calls.
    pub tool_calls: i64,
    /// Sum of the estimated-cost column; an unknown cost counts as zero.
    estimated_cost: f64,
    /// Sum of the actual-cost column; an unknown cost counts as zero.
    actual_cost: f64,
    /// Sum of the costs that are known, `None` when none is.
    pub known_cost: Option<f64>,
    /// Sessions whose cost is known.
    pub priced: i64,
    /// Sessions that used tokens at a cost nobody recorded.
    pub unpriced: i64,
    /// Priced sessions that a subscription covers.
    pub included: i64,
    /// Priced sessions whose cost is an estimate.
    pub estimated: i64,
}

impl UsageSum {
    /// Read [`usage_columns`], which start at column `first`.
    fn from_row(
        first: usize,
        integer: impl Fn(usize) -> hermes_store::StoreResult<i64>,
        real: impl Fn(usize) -> hermes_store::StoreResult<Option<f64>>,
    ) -> hermes_store::StoreResult<Self> {
        let integer = |column: usize| integer(first + column);
        let real = |column: usize| real(first + column);
        Ok(Self {
            sessions: integer(0)?,
            input: integer(1)?,
            output: integer(2)?,
            cache_read: integer(3)?,
            cache_write: integer(4)?,
            reasoning: integer(5)?,
            api_calls: integer(6)?,
            messages: integer(7)?,
            tool_calls: integer(8)?,
            estimated_cost: real(9)?.unwrap_or(0.0),
            actual_cost: real(10)?.unwrap_or(0.0),
            known_cost: real(11)?,
            priced: integer(12)?,
            unpriced: integer(13)?,
            included: integer(14)?,
            estimated: integer(15)?,
        })
    }

    /// Every token billed once.
    pub fn total_tokens(&self) -> i64 {
        self.input
            .saturating_add(self.cache_read)
            .saturating_add(self.cache_write)
            .saturating_add(self.output)
    }

    /// Whether any provider figures were recorded. Without them a zero
    /// means "not measured".
    pub fn recorded(&self) -> bool {
        self.api_calls > 0 || self.total_tokens() > 0
    }
}

/// Usage in total and per model, the model with most input and output tokens
/// first.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct UsageReport {
    /// All covered sessions together.
    pub totals: UsageSum,
    /// The same by recorded model; `unknown` where none is.
    pub by_model: Vec<(String, UsageSum)>,
}

/// Usage of the sessions started since `since` (Unix seconds). `scope` is
/// the second parameter of [`USAGE_SCOPE_SQL`].
fn usage_report(
    store: &hermes_store::ReadOnlyStore,
    since: f64,
    scope: Option<&str>,
) -> hermes_store::StoreResult<UsageReport> {
    let columns = usage_columns();
    store.with_connection(|conn| {
        let mut stmt = conn.prepare(&format!(
            "SELECT {columns} FROM sessions WHERE {USAGE_SCOPE_SQL}"
        ))?;
        let mut rows = stmt.query((since, scope))?;
        let totals = match rows.next()? {
            Some(row) => UsageSum::from_row(0, |i| Ok(row.get(i)?), |i| Ok(row.get(i)?))?,
            None => UsageSum::default(),
        };
        let mut stmt = conn.prepare(&format!(
            "SELECT COALESCE(NULLIF(model,''), 'unknown'), {columns} FROM sessions \
             WHERE {USAGE_SCOPE_SQL} GROUP BY 1 \
             ORDER BY COALESCE(SUM(input_tokens),0) + COALESCE(SUM(output_tokens),0) DESC, 1"
        ))?;
        let mut rows = stmt.query((since, scope))?;
        let mut by_model = Vec::new();
        while let Some(row) = rows.next()? {
            let sum = UsageSum::from_row(1, |i| Ok(row.get(i)?), |i| Ok(row.get(i)?))?;
            by_model.push((row.get(0)?, sum));
        }
        Ok(UsageReport { totals, by_model })
    })
}

/// Usage of exactly those of the sessions `owned` that started since
/// `since` (Unix seconds). The ids are part of the query, so no other
/// session is read; an empty list covers nothing.
pub(crate) fn owned_usage(
    store: &hermes_store::ReadOnlyStore,
    owned: &[String],
    since: f64,
) -> hermes_store::StoreResult<UsageReport> {
    usage_report(store, since, Some(&json!(owned).to_string()))
}

fn empty_totals() -> Value {
    json!({
        "total_input": 0, "total_output": 0, "total_cache_read": 0,
        "total_reasoning": 0, "total_estimated_cost": 0.0,
        "total_actual_cost": 0.0, "total_sessions": 0, "total_api_calls": 0,
    })
}

async fn analytics_usage(State(state): State<DashboardState>, uri: Uri) -> Response {
    analytics_usage_inner(&state, &uri, false).await
}

async fn analytics_alias(State(state): State<DashboardState>, uri: Uri) -> Response {
    analytics_usage_inner(&state, &uri, true).await
}

async fn analytics_usage_inner(
    state: &DashboardState,
    uri: &Uri,
    include_sources: bool,
) -> Response {
    let (_, home) = match resolve(state, uri) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let days = parse_days(uri);
    let db_path = home.join("state.db");
    if !db_path.is_file() {
        let mut out = json!({
            "daily": [], "by_model": [], "totals": empty_totals(),
            "period_days": days,
            "skills": { "summary": {
                "total_skill_loads": 0, "total_skill_edits": 0,
                "total_skill_actions": 0, "distinct_skills_used": 0,
            }, "top_skills": [] },
            "tools": [],
        });
        if include_sources {
            out.as_object_mut()
                .expect("object")
                .insert("by_source".to_owned(), json!([]));
        }
        return Json(out).into_response();
    }
    let store = match hermes_store::ReadOnlyStore::open_read_only(&db_path) {
        Ok(s) => s,
        Err(e) => return server_err(format!("open own state.db read-only: {e}")),
    };
    let cutoff = now_unix_s() as f64 - (days as f64) * 86_400.0;
    let report = match usage_report(&store, cutoff, None) {
        Ok(report) => report,
        Err(e) => return server_err(format!("analytics query: {e}")),
    };
    let totals = json!({
        "total_sessions": report.totals.sessions,
        "total_input": report.totals.input,
        "total_output": report.totals.output,
        "total_cache_read": report.totals.cache_read,
        "total_reasoning": report.totals.reasoning,
        "total_estimated_cost": report.totals.estimated_cost,
        "total_actual_cost": report.totals.actual_cost,
        "total_api_calls": report.totals.api_calls,
    });
    let by_model: Vec<Value> = report
        .by_model
        .iter()
        .map(|(model, sum)| {
            json!({
                "model": model,
                "sessions": sum.sessions,
                "input_tokens": sum.input,
                "output_tokens": sum.output,
                "cache_read_tokens": sum.cache_read,
                "reasoning_tokens": sum.reasoning,
                "estimated_cost": sum.estimated_cost,
                "api_calls": sum.api_calls,
            })
        })
        .collect();
    let result = store.with_connection(|conn| {
        // daily (UTC day via SQLite date())
        let mut daily = Vec::new();
        {
            let mut stmt = conn.prepare(
                "SELECT COALESCE(date(started_at, 'unixepoch'), ''), COUNT(*), \
                 COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0), \
                 COALESCE(SUM(cache_read_tokens),0), COALESCE(SUM(reasoning_tokens),0), \
                 COALESCE(SUM(estimated_cost_usd),0.0), COALESCE(SUM(actual_cost_usd),0.0), \
                 COALESCE(SUM(api_call_count),0) \
                 FROM sessions WHERE started_at >= ?1 \
                 GROUP BY 1 ORDER BY 1",
            )?;
            let rows = stmt.query_map([cutoff], |row| {
                Ok(json!({
                    "day": row.get::<_, String>(0)?,
                    "sessions": row.get::<_, i64>(1)?,
                    "input_tokens": row.get::<_, i64>(2)?,
                    "output_tokens": row.get::<_, i64>(3)?,
                    "cache_read_tokens": row.get::<_, i64>(4)?,
                    "reasoning_tokens": row.get::<_, i64>(5)?,
                    "estimated_cost": row.get::<_, f64>(6)?,
                    "actual_cost": row.get::<_, f64>(7)?,
                    "api_calls": row.get::<_, i64>(8)?,
                }))
            })?;
            for r in rows {
                daily.push(r?);
            }
        }
        // by_source (package alias only; computed always, cheap)
        let mut by_source = Vec::new();
        {
            let mut stmt = conn.prepare(
                "SELECT COALESCE(NULLIF(source,''), 'unknown'), COUNT(*), \
                 COALESCE(SUM(message_count),0) \
                 FROM sessions WHERE started_at >= ?1 \
                 GROUP BY 1 ORDER BY 2 DESC",
            )?;
            let rows = stmt.query_map([cutoff], |row| {
                Ok(json!({
                    "source": row.get::<_, String>(0)?,
                    "sessions": row.get::<_, i64>(1)?,
                    "messages": row.get::<_, i64>(2)?,
                }))
            })?;
            for r in rows {
                by_source.push(r?);
            }
        }
        Ok((daily, by_source))
    });
    let (daily, by_source) = match result {
        Ok(v) => v,
        Err(e) => return server_err(format!("analytics query: {e}")),
    };
    let mut out = json!({
        "daily": daily,
        "by_model": by_model,
        "totals": totals,
        "period_days": days,
        "skills": { "summary": {
            "total_skill_loads": 0, "total_skill_edits": 0,
            "total_skill_actions": 0, "distinct_skills_used": 0,
        }, "top_skills": [] },
        "tools": [],
    });
    if include_sources {
        out.as_object_mut()
            .expect("object")
            .insert("by_source".to_owned(), json!(by_source));
    }
    Json(out).into_response()
}

async fn analytics_models(State(state): State<DashboardState>, uri: Uri) -> Response {
    let (_, home) = match resolve(&state, &uri) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let days = parse_days(&uri);
    let db_path = home.join("state.db");
    if !db_path.is_file() {
        let mut totals = empty_totals();
        totals
            .as_object_mut()
            .expect("object")
            .insert("distinct_models".to_owned(), json!(0));
        return Json(json!({ "models": [], "totals": totals, "period_days": days }))
            .into_response();
    }
    let store = match hermes_store::ReadOnlyStore::open_read_only(&db_path) {
        Ok(s) => s,
        Err(e) => return server_err(format!("open own state.db read-only: {e}")),
    };
    let cutoff = now_unix_s() as f64 - (days as f64) * 86_400.0;
    let result = store.with_connection(|conn| {
        let mut models = Vec::new();
        {
            let mut stmt = conn.prepare(
                "SELECT COALESCE(NULLIF(model,''), 'unknown'), \
                 COALESCE(billing_provider,''), COUNT(*), \
                 COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0), \
                 COALESCE(SUM(cache_read_tokens),0), COALESCE(SUM(reasoning_tokens),0), \
                 COALESCE(SUM(estimated_cost_usd),0.0), COALESCE(SUM(actual_cost_usd),0.0), \
                 COALESCE(SUM(api_call_count),0), COALESCE(SUM(tool_call_count),0), \
                 COALESCE(MAX(COALESCE(last_activity_at, started_at)),0) \
                 FROM sessions WHERE started_at >= ?1 \
                 GROUP BY 1, 2 ORDER BY (4 + 5) DESC",
            )?;
            let rows = stmt.query_map([cutoff], |row| {
                let sessions: i64 = row.get(2)?;
                let input: i64 = row.get(3)?;
                let output: i64 = row.get(4)?;
                let avg = if sessions > 0 {
                    (input + output) as f64 / sessions as f64
                } else {
                    0.0
                };
                Ok(json!({
                    "model": row.get::<_, String>(0)?,
                    "provider": row.get::<_, String>(1)?,
                    "sessions": sessions,
                    "input_tokens": input,
                    "output_tokens": output,
                    "cache_read_tokens": row.get::<_, i64>(5)?,
                    "reasoning_tokens": row.get::<_, i64>(6)?,
                    "estimated_cost": row.get::<_, f64>(7)?,
                    "actual_cost": row.get::<_, f64>(8)?,
                    "api_calls": row.get::<_, i64>(9)?,
                    "tool_calls": row.get::<_, i64>(10)?,
                    "last_used_at": row.get::<_, f64>(11)?,
                    "avg_tokens_per_session": avg,
                    "capabilities": {},
                }))
            })?;
            for r in rows {
                models.push(r?);
            }
        }
        let totals_row = conn.query_row(
            "SELECT COUNT(*), \
             COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0), \
             COALESCE(SUM(cache_read_tokens),0), COALESCE(SUM(reasoning_tokens),0), \
             COALESCE(SUM(estimated_cost_usd),0.0), COALESCE(SUM(actual_cost_usd),0.0), \
             COALESCE(SUM(api_call_count),0) \
             FROM sessions WHERE started_at >= ?1",
            [cutoff],
            |row| {
                Ok(json!({
                    "total_sessions": row.get::<_, i64>(0)?,
                    "total_input": row.get::<_, i64>(1)?,
                    "total_output": row.get::<_, i64>(2)?,
                    "total_cache_read": row.get::<_, i64>(3)?,
                    "total_reasoning": row.get::<_, i64>(4)?,
                    "total_estimated_cost": row.get::<_, f64>(5)?,
                    "total_actual_cost": row.get::<_, f64>(6)?,
                    "total_api_calls": row.get::<_, i64>(7)?,
                }))
            },
        )?;
        Ok((models, totals_row))
    });
    let (models, mut totals) = match result {
        Ok(v) => v,
        Err(e) => return server_err(format!("analytics query: {e}")),
    };
    let distinct_models = models
        .iter()
        .filter_map(|m| m["model"].as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    totals
        .as_object_mut()
        .expect("object")
        .insert("distinct_models".to_owned(), json!(distinct_models));
    Json(json!({ "models": models, "totals": totals, "period_days": days })).into_response()
}

// ---- /api/memory (builtin provider status / select / reset) ------------------
// Python shapes: GET {active, providers, builtin_files:{memory,user}}
// over <home>/memories/{MEMORY.md,USER.md}; PUT provider writes the
// config `memory.provider`; POST reset deletes builtin files.
// Plugin provider discovery/configure endpoints have no Rust backing
// and are not registered here (listed as unresolved).

const MEMORY_FILES: [(&str, &str); 2] = [("MEMORY.md", "memory"), ("USER.md", "user")];

async fn get_memory(State(state): State<DashboardState>, uri: Uri) -> Response {
    let (_, home) = match resolve(&state, &uri) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let config = match read_config(&home) {
        Ok(c) => c,
        Err(resp) => return resp,
    };
    let active = config
        .get("memory")
        .and_then(|m| m.get("provider"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let mut files = Map::new();
    for (fname, key) in MEMORY_FILES {
        files.insert(
            key.to_owned(),
            json!(file_len(&home.join("memories").join(fname))),
        );
    }
    Json(json!({
        "active": active,
        "providers": [],
        "builtin_files": Value::Object(files),
    }))
    .into_response()
}

async fn set_memory_provider(
    State(state): State<DashboardState>,
    uri: Uri,
    Json(body): Json<Value>,
) -> Response {
    let (_, home) = match resolve(&state, &uri) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let Some(provider) = body.get("provider").and_then(Value::as_str) else {
        return bad("provider must be a string");
    };
    let provider = provider.trim().to_owned();
    let _lock = match lock_profile_config(&home) {
        Ok(lock) => lock,
        Err(e) => return e,
    };
    let mut config = match read_config(&home) {
        Ok(c) => c,
        Err(resp) => return resp,
    };
    if !config.is_object() {
        config = json!({});
    }
    if let Some(obj) = config.as_object_mut() {
        let section = obj.entry("memory".to_owned()).or_insert_with(|| json!({}));
        if !section.is_object() {
            *section = json!({});
        }
        if let Some(section_obj) = section.as_object_mut() {
            section_obj.insert("provider".to_owned(), json!(provider));
        }
    }
    if let Err(resp) = write_config_locked(&home, &config) {
        return resp;
    }
    Json(json!({ "ok": true, "active": provider })).into_response()
}

async fn reset_memory(
    State(state): State<DashboardState>,
    uri: Uri,
    body: Option<Json<Value>>,
) -> Response {
    let (_, home) = match resolve(&state, &uri) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let target_raw = body
        .as_ref()
        .and_then(|Json(v)| v.get("target").and_then(Value::as_str))
        .unwrap_or("all");
    let target = target_raw.trim().to_lowercase();
    if !matches!(target.as_str(), "all" | "memory" | "user") {
        return bad("target must be all, memory, or user");
    }
    let mut deleted = Vec::new();
    for (fname, key) in MEMORY_FILES {
        if target != "all" && target != key {
            continue;
        }
        let path = home.join("memories").join(fname);
        if path.is_file() {
            match std::fs::remove_file(&path) {
                Ok(()) => deleted.push(fname),
                Err(e) => return server_err(format!("Could not delete {fname}: {e}")),
            }
        }
    }
    Json(json!({ "ok": true, "deleted": deleted })).into_response()
}

// ---- route registration ---------------------------------------------------------

/// All ops/system dashboard routes (merged by the integrator into
/// the dashboard router).
pub fn routes() -> axum::Router<crate::dashboard_api::DashboardState> {
    use axum::routing::{get, post, put};
    axum::Router::new()
        .route("/api/ops/doctor", get(doctor_handler).post(doctor_handler))
        .route("/api/ops/checkpoints", get(list_checkpoints))
        .route("/api/ops/checkpoints/prune", post(prune_checkpoints))
        .route(
            "/api/ops/hooks",
            get(list_hooks)
                // POST/DELETE write shell hooks upstream; not
                // wired here, so they answer the named 501 stub.
                .post(crate::dashboard_api_stubs::hooks_write_unavailable)
                .delete(crate::dashboard_api_stubs::hooks_write_unavailable),
        )
        .route("/api/ops/prompt-size", post(prompt_size))
        .route("/api/ops/backup", post(run_backup))
        .route("/api/ops/security-audit", post(security_audit))
        .route("/api/curator", get(get_curator))
        .route("/api/curator/paused", put(set_curator_paused))
        .route("/api/curator/run", post(run_curator))
        .route("/api/portal", get(get_portal))
        .route("/api/analytics", get(analytics_alias))
        .route("/api/analytics/usage", get(analytics_usage))
        .route("/api/analytics/models", get(analytics_models))
        .route("/api/memory", get(get_memory))
        .route("/api/memory/provider", put(set_memory_provider))
        .route("/api/memory/reset", post(reset_memory))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn test_state(home: &Path) -> DashboardState {
        Arc::new(crate::state::RuntimeState::new(4242, home.to_path_buf()))
    }

    fn uri(path: &str) -> Uri {
        path.parse().expect("uri")
    }

    async fn body_and_status(resp: Response) -> (StatusCode, Value) {
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body bytes");
        let value = serde_json::from_slice(&bytes).expect("json body");
        (status, value)
    }

    async fn body_json(resp: Response) -> Value {
        body_and_status(resp).await.1
    }

    fn insert_session(home: &Path, id: &str, source: &str, model: &str, started_at: f64) {
        let holder =
            hermes_store::StoreHolder::open_own_db(&home.join("state.db")).expect("holder");
        let sql = format!(
            "INSERT INTO sessions (id, source, model, billing_provider, started_at, \
             input_tokens, output_tokens, cache_read_tokens, reasoning_tokens, \
             estimated_cost_usd, actual_cost_usd, api_call_count, tool_call_count, \
             message_count, last_activity_at) VALUES ('{id}', '{source}', '{model}', \
             'testprov', {started_at}, 100, 50, 10, 5, 0.25, 0.25, 3, 2, 7, {started_at})"
        );
        holder
            .with_connection(|conn| {
                conn.execute_batch(&sql).expect("insert session");
                Ok(())
            })
            .expect("with_connection");
    }

    #[test]
    fn routes_construct_without_state() {
        let _router = routes();
    }

    #[tokio::test]
    async fn doctor_reports_checks_over_own_home() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let body = body_json(doctor_handler(State(state), uri("/api/ops/doctor")).await).await;
        let checks = body["checks"].as_array().expect("checks");
        assert_eq!(checks.len(), 4);
        assert_eq!(checks[0]["name"], "profile_home");
        assert_eq!(checks[0]["status"], "ok");
        assert_eq!(checks[0]["ok"], true);
        assert_eq!(body["overall"], "degraded");
        assert_eq!(body["profile"], "default");
    }

    #[tokio::test]
    async fn hooks_list_real_config_entries_with_consent() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join("config.yaml"),
            "hooks:\n  pre_tool_call:\n    - command: \"/bin/true --check\"\n      matcher: \"bash\"\n      timeout: 5\n    - command: \"/bin/false\"\n  session_start:\n    - command: \"/bin/echo hi\"\n",
        )
        .expect("config");
        std::fs::write(
            home.join("shell-hooks-allowlist.json"),
            json!({ "approvals": [{ "event": "pre_tool_call", "command": "/bin/true --check", "approved_at": "2026-01-01T00:00:00Z" }] })
                .to_string(),
        )
        .expect("allowlist");
        let state = test_state(home);
        let body = body_json(list_hooks(State(state), uri("/api/ops/hooks")).await).await;
        let hooks = body["hooks"].as_array().expect("hooks");
        assert_eq!(hooks.len(), 3);
        let first = hooks
            .iter()
            .find(|h| h["command"] == "/bin/true --check")
            .expect("approved hook");
        assert_eq!(first["allowed"], true);
        assert_eq!(first["approved_at"], "2026-01-01T00:00:00Z");
        assert_eq!(first["matcher"], "bash");
        assert_eq!(first["timeout"], 5);
        let third = hooks
            .iter()
            .find(|h| h["command"] == "/bin/false")
            .expect("unapproved hook");
        assert_eq!(third["allowed"], false);
        assert!(body["valid_events"].as_array().expect("events").len() > 10);
    }

    #[tokio::test]
    async fn checkpoints_list_and_prune_oldest() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let session_dir = home.join("checkpoints").join("sess-1");
        std::fs::create_dir_all(&session_dir).expect("session dir");
        std::fs::write(session_dir.join("state.bin"), b"12345").expect("checkpoint file");
        let cc = home.join("backups").join("config-checkpoint");
        std::fs::create_dir_all(&cc).expect("config checkpoint dir");
        std::fs::write(cc.join("aaa-old.db"), b"old").expect("old file");
        std::fs::write(cc.join("bbb-new.db"), b"new!").expect("new file");
        let state = test_state(home);
        let body =
            body_json(list_checkpoints(State(state.clone()), uri("/api/ops/checkpoints")).await)
                .await;
        assert_eq!(body["sessions"][0]["session"], "sess-1");
        assert_eq!(body["sessions"][0]["bytes"], 5);
        assert_eq!(body["total_bytes"], 5);
        assert_eq!(body["config_checkpoints"].as_array().expect("cc").len(), 2);
        let pruned = body_json(
            prune_checkpoints(
                State(state),
                uri("/api/ops/checkpoints/prune"),
                Some(Json(json!({}))),
            )
            .await,
        )
        .await;
        assert_eq!(pruned["pruned"], json!(["aaa-old.db"]));
        assert!(!cc.join("aaa-old.db").exists());
        assert!(cc.join("bbb-new.db").exists());
    }

    #[tokio::test]
    async fn prompt_size_counts_real_profile_facts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join("SOUL.md"), "You are a careful test agent.").expect("soul");
        std::fs::create_dir_all(home.join("memories")).expect("memories");
        // §-delimited entries, the on-disk memory format the shared
        // hermes-context loader parses (not raw lines).
        std::fs::write(
            home.join("memories").join("MEMORY.md"),
            "likes tea\n§\nprefers concise answers",
        )
        .expect("memory");
        std::fs::create_dir_all(home.join("skills").join("demo-skill")).expect("skill");
        std::fs::write(
            home.join("config.yaml"),
            "model:\n  provider: testprov\n  default: test-model\n",
        )
        .expect("config");
        let state = test_state(home);
        let body =
            body_json(prompt_size(State(state.clone()), uri("/api/ops/prompt-size")).await).await;
        assert!(body["total_chars"].as_u64().expect("total") > 0);
        let stable = body["sections"]
            .as_array()
            .expect("sections")
            .iter()
            .find(|s| s["name"] == "stable")
            .expect("stable")
            .clone();
        assert!(stable["chars"].as_u64().expect("stable chars") > 0);
        // Malformed profile must be a 400, never a panic.
        let (status, _) = body_and_status(
            prompt_size(State(state), uri("/api/ops/prompt-size?profile=..%2Fevil")).await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn backup_exports_own_state_db_and_missing_db_404s() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let state = test_state(home);
        let (status, _) = body_and_status(
            run_backup(
                State(state.clone()),
                uri("/api/ops/backup"),
                Some(Json(json!({}))),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        insert_session(home, "s1", "cli", "m1", now_unix_s() as f64);
        let body = body_json(
            run_backup(
                State(state),
                uri("/api/ops/backup"),
                Some(Json(json!({ "output": "../../evil-name.db" }))),
            )
            .await,
        )
        .await;
        assert_eq!(body["ok"], true);
        assert_eq!(body["session_count"], 1);
        let archive = PathBuf::from(body["archive"].as_str().expect("archive"));
        assert!(archive.parent().expect("parent").ends_with("backups"));
        assert_eq!(
            archive.file_name().expect("name"),
            "evil-name.db",
            "caller path must be confined to its basename inside backups/"
        );
        assert!(archive.is_file());
    }

    #[tokio::test]
    async fn security_audit_finds_secrets_without_leaking_them() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join("config.yaml"),
            "model:\n  provider: test\ntoken: sk-projScannerFixtureValue1234567890\n",
        )
        .expect("config");
        let state = test_state(home);
        let body =
            body_json(security_audit(State(state), uri("/api/ops/security-audit")).await).await;
        let findings = body["findings"].as_array().expect("findings");
        assert!(
            !findings.is_empty(),
            "expected at least one finding: {body}"
        );
        assert!(findings.iter().all(|f| f["file"] == "config.yaml"));
        assert!(
            findings
                .iter()
                .all(|f| f["line"].as_u64().expect("line") >= 1)
        );
        let rendered = body.to_string();
        assert!(
            !rendered.contains("wJalrXUtnFEMI"),
            "findings must not leak secret text"
        );
    }

    #[tokio::test]
    async fn curator_get_put_run_gates_and_malformed_400() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join("config.yaml"),
            "curator:\n  enabled: false\n  interval_hours: 24\n",
        )
        .expect("config");
        let state = test_state(home);
        let body = body_json(get_curator(State(state.clone()), uri("/api/curator")).await).await;
        assert_eq!(body["enabled"], false);
        assert_eq!(body["paused"], false);
        assert_eq!(body["interval_hours"], 24);
        assert_eq!(body["stale_after_days"], 14);
        let put = body_json(
            set_curator_paused(
                State(state.clone()),
                uri("/api/curator/paused"),
                Json(json!({ "paused": true })),
            )
            .await,
        )
        .await;
        assert_eq!(put, json!({ "ok": true, "paused": true }));
        let after = body_json(get_curator(State(state.clone()), uri("/api/curator")).await).await;
        assert_eq!(after["paused"], true);
        let (status, _) = body_and_status(
            set_curator_paused(
                State(state.clone()),
                uri("/api/curator/paused"),
                Json(json!({ "paused": "yes" })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        // Manual run with curator disabled: named 200 skip, no pass.
        let (status, run_body) =
            body_and_status(run_curator(State(state), uri("/api/curator/run")).await).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(run_body["ok"], true);
        assert_eq!(run_body["status"], "skipped_disabled");
    }

    #[tokio::test]
    async fn curator_pause_failure_leaves_config_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let config = b"curator:\n  enabled: true\n  paused: false\n";
        std::fs::write(home.join("config.yaml"), config).unwrap();
        // A directory at the state-file path prevents replacing it
        // with an atomically written state file.
        std::fs::create_dir_all(home.join("skills/.curator_state")).unwrap();
        let state = test_state(home);
        let response = set_curator_paused(
            State(state.clone()),
            uri("/api/curator/paused"),
            Json(json!({"paused": true})),
        )
        .await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(std::fs::read(home.join("config.yaml")).unwrap(), config);
        assert!(home.join("skills/.curator_state").is_dir());
        assert!(!home.join("config.yaml.lock").exists());
        let response = get_curator(State(state), uri("/api/curator")).await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn curator_pause_write_error_keeps_the_previous_effective_state() {
        use std::os::unix::fs::PermissionsExt as _;
        // Root can publish into a read-only directory. The directory
        // collision test also covers state I/O failure under root.
        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let config = b"curator:\n  enabled: true\n";
        std::fs::write(home.join("config.yaml"), config).unwrap();
        let skills = home.join("skills");
        std::fs::create_dir(&skills).unwrap();
        let state_path = skills.join(".curator_state");
        let original_state = br#"{"paused":false,"run_count":7}"#;
        std::fs::write(&state_path, original_state).unwrap();
        // The pause lock remains writable, so failure happens while
        // creating the temp file for the state publication itself.
        std::fs::File::create(state_path.with_extension("lock")).unwrap();
        let original_mode = std::fs::metadata(&skills).unwrap().permissions();
        std::fs::set_permissions(&skills, std::fs::Permissions::from_mode(0o555)).unwrap();
        let state = test_state(home);
        let response = set_curator_paused(
            State(state.clone()),
            uri("/api/curator/paused"),
            Json(json!({"paused": true})),
        )
        .await;
        std::fs::set_permissions(&skills, original_mode).unwrap();

        let (status, body) = body_and_status(response).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(
            body["detail"]
                .as_str()
                .unwrap()
                .contains("cannot write curator state")
        );
        assert_eq!(std::fs::read(&state_path).unwrap(), original_state);
        assert_eq!(std::fs::read(home.join("config.yaml")).unwrap(), config);
        let get = body_json(get_curator(State(state), uri("/api/curator")).await).await;
        assert_eq!(get["paused"], false);
    }

    #[tokio::test]
    async fn curator_pause_state_governs_get_manual_run_and_ticker() {
        use crate::curator_driver::{CuratorDriver, CuratorProfileOutcome};

        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let config = b"curator:\n  enabled: true\n  paused: false\n  consolidate: false\n";
        std::fs::write(home.join("config.yaml"), config).unwrap();
        std::fs::create_dir(home.join("skills")).unwrap();
        std::fs::write(
            home.join("skills/.curator_state"),
            br#"{"paused":true,"run_count":7}"#,
        )
        .unwrap();
        let state = test_state(home);
        let get = body_json(get_curator(State(state.clone()), uri("/api/curator")).await).await;
        assert_eq!(get["paused"], true);
        let manual =
            body_json(run_curator(State(state.clone()), uri("/api/curator/run")).await).await;
        assert_eq!(manual["status"], "skipped_paused");
        let mut driver = CuratorDriver::production_with_env_snapshot(
            home.to_path_buf(),
            None,
            state.env_snapshot(),
        );
        let report = driver.tick_cycle_at(now_unix_s() as i64);
        assert_eq!(
            report.outcome_for("default"),
            Some(&CuratorProfileOutcome::SkippedPaused)
        );

        let response = set_curator_paused(
            State(state.clone()),
            uri("/api/curator/paused"),
            Json(json!({"paused": false})),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let get = body_json(get_curator(State(state), uri("/api/curator")).await).await;
        assert_eq!(get["paused"], false);
        let saved: Value =
            serde_json::from_slice(&std::fs::read(home.join("skills/.curator_state")).unwrap())
                .unwrap();
        assert_eq!(saved["run_count"], 7);
        assert_eq!(saved["paused"], false);
        assert_eq!(std::fs::read(home.join("config.yaml")).unwrap(), config);
    }

    #[tokio::test]
    async fn curator_manual_run_forces_pass_past_interval_and_idle() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join("config.yaml"),
            "curator:\n  enabled: true\n  interval_hours: 9999\n  min_idle_hours: 9999\n  consolidate: false\n",
        )
        .expect("config");
        std::fs::create_dir_all(home.join("skills")).expect("skills dir");
        let state = test_state(home);
        let (status, body) =
            body_and_status(run_curator(State(state), uri("/api/curator/run")).await).await;
        assert_eq!(status, StatusCode::OK, "body: {body}");
        assert_eq!(body["status"], "ran");
        assert_eq!(body["ok"], true);
        // The pass persisted curator state (run_count bumped).
        let state_path = home.join("skills").join(".curator_state");
        let saved: Value =
            serde_json::from_str(&std::fs::read_to_string(&state_path).expect("state"))
                .expect("state json");
        assert_eq!(saved["run_count"], 1);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn curator_run_refuses_symlinked_alias_profile() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        // Real named profile `real` with skills + due state.
        let real = root.join("profiles/real");
        std::fs::create_dir_all(real.join("skills")).expect("real skills");
        std::fs::write(
            real.join("config.yaml"),
            "curator:\n  enabled: true\n  consolidate: false\n",
        )
        .expect("real config");
        // `alias` is a symlink to `real`: canonical containment
        // under the root passes, but enumeration canonicalizes it
        // to profiles/real != profiles/alias, so the ticker never
        // admits it — the manual run must refuse the alias too.
        std::os::unix::fs::symlink(&real, root.join("profiles/alias")).expect("alias link");
        let state = test_state(root);
        let (status, body) = body_and_status(
            run_curator(State(state.clone()), uri("/api/curator/run?profile=alias")).await,
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "alias refused: {body}");
        assert!(
            !real.join("skills/.curator_state").exists(),
            "no pass ran through the alias"
        );
        let (pause_status, pause_body) = body_and_status(
            set_curator_paused(
                State(state.clone()),
                uri("/api/curator/paused?profile=alias"),
                Json(json!({ "paused": true })),
            )
            .await,
        )
        .await;
        assert_eq!(
            pause_status,
            StatusCode::FORBIDDEN,
            "pause alias refused: {pause_body}"
        );
        let alias_get = get_curator(State(state.clone()), uri("/api/curator?profile=alias")).await;
        assert_eq!(alias_get.status(), StatusCode::FORBIDDEN);
        assert!(!real.join("skills/.curator_state").exists());
        assert!(!real.join("config.yaml.lock").exists());
        let real_get = get_curator(State(state), uri("/api/curator?profile=real")).await;
        assert_eq!(real_get.status(), StatusCode::OK);
        // The enumerated real profile itself still runs manually.
        let state = test_state(root);
        let (status, body) = body_and_status(
            run_curator(State(state.clone()), uri("/api/curator/run?profile=real")).await,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "real profile runs: {body}");
        assert_eq!(body["status"], "ran");
    }

    #[tokio::test]
    async fn curator_routes_identify_python_live_profile_refusal() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join(".hermes");
        std::fs::create_dir_all(home.join("skills")).unwrap();
        let state = test_state(&home);
        for response in [
            get_curator(State(state.clone()), uri("/api/curator")).await,
            set_curator_paused(
                State(state.clone()),
                uri("/api/curator/paused"),
                Json(json!({ "paused": true })),
            )
            .await,
            run_curator(State(state), uri("/api/curator/run")).await,
        ] {
            let (status, body) = body_and_status(response).await;
            assert_eq!(status, StatusCode::FORBIDDEN);
            assert_eq!(body["code"], "python_live_profile");
        }
        assert!(!home.join("config.yaml.lock").exists());
        assert!(!home.join("skills/.curator_state").exists());
    }

    #[tokio::test]
    async fn portal_derives_status_without_secrets() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let state = test_state(home);
        let body = body_json(get_portal(State(state.clone()), uri("/api/portal")).await).await;
        assert_eq!(body["configured"], false);
        assert_eq!(body["logged_in"], false);
        assert_eq!(body["provider"], "");
        std::fs::write(
            home.join("config.yaml"),
            "model:\n  provider: nous\n  default: hermes-3\n",
        )
        .expect("config");
        std::fs::write(
            home.join(".env"),
            "NOUS_API_KEY=nous-secret-value-1234567890\n",
        )
        .expect("env");
        let body = body_json(get_portal(State(state), uri("/api/portal")).await).await;
        assert_eq!(body["configured"], true);
        assert_eq!(body["logged_in"], true);
        assert_eq!(body["provider"], "nous");
        assert!(
            !body.to_string().contains("nous-secret-value"),
            "portal must not leak env values"
        );
    }

    #[tokio::test]
    async fn analytics_aggregates_own_sessions() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let now = now_unix_s() as f64;
        insert_session(home, "s1", "cli", "m1", now);
        insert_session(home, "s2", "cli", "m1", now - 40.0 * 86_400.0);
        let state = test_state(home);
        // No DB yet in a second home: empty aggregates, still 200.
        let empty_dir = tempfile::tempdir().expect("tempdir");
        let empty_state = test_state(empty_dir.path());
        let empty = body_json(
            analytics_usage(State(empty_state), uri("/api/analytics/usage?days=30")).await,
        )
        .await;
        assert_eq!(empty["totals"]["total_sessions"], 0);
        let usage = body_json(
            analytics_usage(State(state.clone()), uri("/api/analytics/usage?days=30")).await,
        )
        .await;
        assert_eq!(usage["totals"]["total_sessions"], 1);
        assert_eq!(usage["totals"]["total_input"], 100);
        assert_eq!(usage["by_model"][0]["model"], "m1");
        assert_eq!(usage["daily"].as_array().expect("daily").len(), 1);
        let alias =
            body_json(analytics_alias(State(state.clone()), uri("/api/analytics?days=365")).await)
                .await;
        assert_eq!(alias["totals"]["total_sessions"], 2);
        assert_eq!(alias["by_source"][0]["source"], "cli");
        assert_eq!(alias["by_source"][0]["sessions"], 2);
        let models =
            body_json(analytics_models(State(state), uri("/api/analytics/models?days=365")).await)
                .await;
        assert_eq!(models["models"].as_array().expect("models").len(), 1);
        assert_eq!(models["models"][0]["provider"], "testprov");
        assert_eq!(models["totals"]["distinct_models"], 1);
        assert_eq!(models["totals"]["total_sessions"], 2);
    }

    #[tokio::test]
    async fn analytics_ranks_models_and_scopes_owned_usage() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let now = now_unix_s() as f64;
        insert_session(home, "s1", "cli", "a-small", now);
        insert_session(home, "s2", "cli", "z-large", now);
        insert_session(home, "s3", "cli", "z-large", now);
        let usage = body_json(
            analytics_usage(State(test_state(home)), uri("/api/analytics/usage?days=30")).await,
        )
        .await;
        assert_eq!(usage["by_model"][0]["model"], "z-large");
        assert_eq!(usage["by_model"][1]["model"], "a-small");

        let store = hermes_store::ReadOnlyStore::open_read_only(&home.join("state.db"))
            .expect("read-only store");
        let owned = owned_usage(&store, &["s1".to_owned(), "gone".to_owned()], 0.0).expect("owned");
        assert_eq!((owned.totals.sessions, owned.totals.input), (1, 100));
        assert_eq!(owned.by_model.len(), 1);
        assert_eq!(owned.by_model[0].0, "a-small");
        // Owning nothing covers nothing, never the whole profile.
        let none = owned_usage(&store, &[], 0.0).expect("none");
        assert_eq!(none, UsageReport::default());
    }

    #[tokio::test]
    async fn memory_get_put_reset_flow_and_malformed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::create_dir_all(home.join("memories")).expect("memories");
        std::fs::write(home.join("memories").join("MEMORY.md"), "remember the tea")
            .expect("memory");
        std::fs::write(home.join("memories").join("USER.md"), "user facts here").expect("user");
        let state = test_state(home);
        let body = body_json(get_memory(State(state.clone()), uri("/api/memory")).await).await;
        assert_eq!(body["active"], "");
        assert_eq!(body["builtin_files"]["memory"], 16);
        assert_eq!(body["builtin_files"]["user"], 15);
        let put = body_json(
            set_memory_provider(
                State(state.clone()),
                uri("/api/memory/provider"),
                Json(json!({ "provider": "builtin" })),
            )
            .await,
        )
        .await;
        assert_eq!(put, json!({ "ok": true, "active": "builtin" }));
        let (status, _) = body_and_status(
            set_memory_provider(
                State(state.clone()),
                uri("/api/memory/provider"),
                Json(json!({ "provider": 123 })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (status, _) = body_and_status(
            reset_memory(
                State(state.clone()),
                uri("/api/memory/reset"),
                Some(Json(json!({ "target": "bogus" }))),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let reset = body_json(
            reset_memory(
                State(state),
                uri("/api/memory/reset"),
                Some(Json(json!({ "target": "memory" }))),
            )
            .await,
        )
        .await;
        assert_eq!(reset, json!({ "ok": true, "deleted": ["MEMORY.md"] }));
        assert!(!home.join("memories").join("MEMORY.md").exists());
        assert!(home.join("memories").join("USER.md").exists());
    }
}
