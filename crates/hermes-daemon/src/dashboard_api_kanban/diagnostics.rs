//! Kanban diagnostic projections (K08c): per-task distress signals for
//! three readers — the board cards, the task drawer, and
//! `GET /diagnostics`.
//!
//! The pure rules live in `hermes_kanban` ([`compute_task_diagnostics`]);
//! this module supplies what only the dashboard process knows:
//!
//! - the resolved [`DiagConfig`] (upstream `config_from_runtime_config`
//!   over `config_from_kanban_config`),
//! - the recorded-worker liveness verdict (upstream
//!   `kanban_db_dispatch._worker_alive`, minus rule evaluation),
//! - the claim-locality prefix the `stale_running` rule matches the
//!   task's lock against.
//!
//! Claim formats: the kernel stamps `host:pid:nonce` (`claimer_id`)
//! and the Rust dispatcher stamps `dispatch:<pid>:<task>`
//! (in-process, carrying no host). A `dispatch:` lock whose task
//! segment matches is local by construction; any other lock must
//! carry this host's prefix — a foreign host's lock never matches,
//! because its pids say nothing here. An unreadable `/proc`
//! fingerprint is unknown and irrelevant: it cannot prove a worker
//! dead, so liveness errs toward silence.

use std::collections::HashMap;
use std::path::Path;

use axum::Json;
use axum::Router;
use axum::extract::rejection::QueryRejection;
use axum::extract::{Query, State};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use hermes_kanban::{
    DiagConfig, DiagInput, Diagnostic, DiagnosticRows, KanbanDb, Task, TaskDiagnostics, TaskEvent,
    TaskRun, compute_task_diagnostics, now_unix, project_diagnostic_entries, warnings_summary,
};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{KResult, board_call, query_params, storage_error};
use crate::dashboard_api::{DashboardState, read_config_file};
use crate::pid_lock::{pid_is_live, process_start_time};

/// Full path of the diagnostics listing.
const DIAGNOSTICS_PATH: &str = "/api/plugins/kanban/diagnostics";

/// A config scalar as an integer threshold: integers, integers
/// written as strings, booleans (`true` is 1, as in Python
/// `int(value)`), and floats truncated toward zero. Anything else is
/// unset. Shared with `spawned`/`worker_bound` event payloads, whose
/// `pid`/`started_at` the kernel records in the same loose shapes.
fn config_int(value: Option<&Value>) -> Option<i64> {
    let value = value?;
    if let Some(n) = value.as_i64() {
        return Some(n);
    }
    if let Some(n) = value.as_u64() {
        return i64::try_from(n).ok();
    }
    if let Some(f) = value.as_f64() {
        return Some(f as i64);
    }
    if let Some(b) = value.as_bool() {
        return Some(i64::from(b));
    }
    value.as_str().and_then(|s| s.trim().parse::<i64>().ok())
}

/// Python `str(value or "")` for aux-slot and model-visibility
/// checks: falsy config values collapse to `""`, anything else
/// stringifies (a truthy number or container is never blank and never
/// `"auto"`).
fn slot_text(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(true)) => "True".to_string(),
        Some(Value::Bool(false)) => String::new(),
        Some(Value::Number(n)) => {
            let zero = n.as_i64().is_some_and(|i| i == 0)
                || n.as_u64().is_some_and(|u| u == 0)
                || n.as_f64().is_some_and(|f| f == 0.0);
            if zero { String::new() } else { n.to_string() }
        }
        Some(Value::Array(items)) if items.is_empty() => String::new(),
        Some(Value::Object(map)) if map.is_empty() => String::new(),
        Some(other) => other.to_string(),
    }
}

/// True when the aux slot was user-configured (upstream
/// `_aux_slot_explicit`): a provider other than `"auto"`, or any of
/// `model`/`base_url`/`api_key` set.
fn aux_slot_explicit(slot: Option<&Value>) -> bool {
    let Some(map) = slot.and_then(Value::as_object) else {
        return false;
    };
    let provider = slot_text(map.get("provider")).trim().to_lowercase();
    if !provider.is_empty() && provider != "auto" {
        return true;
    }
    ["model", "base_url", "api_key"]
        .iter()
        .any(|key| !slot_text(map.get(*key)).trim().is_empty())
}

/// Best-effort "a main model is configured" from the raw config
/// (upstream `_main_model_visible`): a `model` mapping needs both a
/// provider and a model name, a bare scalar just needs to be
/// non-blank. Unprovable is `false`, which errs toward NOT firing the
/// triage diagnostic.
fn main_model_visible(raw: &Value) -> bool {
    match raw.get("model") {
        Some(Value::Object(model)) => {
            let provider = slot_text(model.get("provider"));
            let name = slot_text(model.get("default"));
            let name = if name.trim().is_empty() {
                slot_text(model.get("model"))
            } else {
                name
            };
            let name = if name.trim().is_empty() {
                slot_text(model.get("name"))
            } else {
                name
            };
            !provider.trim().is_empty() && !name.trim().is_empty()
        }
        other => !slot_text(other).trim().is_empty(),
    }
}

/// Resolve the rule thresholds from the raw profile config (upstream
/// `config_from_runtime_config` over `config_from_kanban_config`):
/// `kanban.diagnostics.*` overrides, the failure chain (a present
/// primary wins over the legacy alias, then `kanban.failure_limit`,
/// default 2 at the rules), `kanban.auto_decompose`, and the triage
/// capability flags carried alongside. A missing `kanban` section is
/// all defaults with no runtime-config context, which keeps the
/// triage rule silent.
fn resolve_diag_config(raw: &Value) -> DiagConfig {
    let mut config = DiagConfig::default();
    let kanban = raw.get("kanban").and_then(Value::as_object);
    let diag = kanban
        .and_then(|k| k.get("diagnostics"))
        .and_then(Value::as_object);
    let at = |key: &str| config_int(diag.and_then(|d| d.get(key)));
    config.failure_threshold = at("failure_threshold");
    config.spawn_failure_threshold = at("spawn_failure_threshold");
    if let Some(limit) = kanban.and_then(|k| config_int(k.get("failure_limit"))) {
        config.failure_limit = limit;
    }
    if let Some(v) = at("crash_threshold") {
        config.crash_threshold = v;
    }
    if let Some(v) = at("blocked_stale_hours") {
        config.blocked_stale_hours = v;
    }
    if let Some(v) = at("stranded_threshold_seconds") {
        config.stranded_threshold_seconds = v;
    }
    if let Some(v) = at("stale_running_grace_seconds") {
        config.stale_running_grace_seconds = v;
    }
    if let Some(auto) = kanban
        .and_then(|k| k.get("auto_decompose"))
        .and_then(Value::as_bool)
    {
        config.auto_decompose = auto;
    }
    let aux = raw.get("auxiliary");
    config.decomposer_explicit = aux_slot_explicit(aux.and_then(|a| a.get("kanban_decomposer")));
    config.specifier_explicit = aux_slot_explicit(aux.and_then(|a| a.get("triage_specifier")));
    config.main_model_visible = main_model_visible(raw);
    // Upstream `triage_aux_status` returns `None` (rule silent) when
    // no auxiliary/kanban/model keys are present at all.
    config.has_runtime_config = aux.and_then(Value::as_object).is_some()
        || kanban.is_some_and(|k| !k.is_empty())
        || raw.get("model").is_some();
    config
}

/// The host name claims stamped on this machine carry: the same
/// `$HOSTNAME`-or-`unknown` resolution the kernel's `claimer_id`
/// uses, so locally-stamped locks match and foreign ones never do.
fn local_hostname() -> String {
    let host = std::env::var("HOSTNAME").unwrap_or_else(|_| "unknown".to_string());
    if host.trim().is_empty() {
        "unknown".to_string()
    } else {
        host
    }
}

/// The pid a claim lock attributes to this task's worker, when the
/// lock provably belongs here: `dispatch:<pid>:<task>` with a
/// matching task segment (the local dispatcher's in-process claims
/// carry no host), or `<host>:<pid>[:<nonce>]` with a matching host
/// (the kernel `claimer_id` shape, plus the two-part Python form on
/// migrated boards). Anything else — a foreign host, another task's
/// suffix, an unparsable pid — is not this task's worker.
fn claim_candidate_pid(lock: &str, task_id: &str, local_host: &str) -> Option<i64> {
    if let Some(rest) = lock.strip_prefix("dispatch:") {
        let (pid, task) = rest.split_once(':')?;
        if task != task_id {
            return None;
        }
        return pid.trim().parse::<i64>().ok().filter(|pid| *pid > 0);
    }
    let mut parts = lock.splitn(3, ':');
    let host = parts.next()?;
    let pid = parts.next()?;
    if host != local_host {
        return None;
    }
    pid.trim().parse::<i64>().ok().filter(|pid| *pid > 0)
}

/// The claim-locality prefix for one task's lock: a task-matching
/// `dispatch:` lock is local by construction (the local dispatcher
/// stamps it in-process), so it matches; anything else must carry
/// this host's prefix, and a foreign host's lock never matches.
fn match_prefix_for_claim(lock: Option<&str>, task_id: &str, local_host: &str) -> String {
    if let Some(lock) = lock
        && let Some(rest) = lock.strip_prefix("dispatch:")
        && let Some((_, task)) = rest.split_once(':')
        && task == task_id
    {
        return "dispatch:".to_string();
    }
    format!("{local_host}:")
}

/// Liveness of one recorded `(pid, started_at)` pair: the process
/// must exist and, when both fingerprints are readable, agree with
/// the recorded start time (the PID-reuse guard — the fingerprint is
/// the same `/proc` field 22 the driver stamps). An unreadable
/// fingerprint is unknown and irrelevant: it cannot prove the worker
/// dead.
fn worker_pair_alive(pid: i64, started_at: Option<i64>) -> bool {
    let Ok(pid) = u32::try_from(pid) else {
        return false;
    };
    if !pid_is_live(pid) {
        return false;
    }
    match (
        started_at.and_then(|s| u64::try_from(s).ok()),
        process_start_time(pid),
    ) {
        (Some(recorded), Some(current)) => recorded == current,
        _ => true,
    }
}

/// Whether any recorded worker for this task's current attempt is
/// alive (or cannot be proven dead): the task and current-run
/// `(pid, started_at)` pairs, the `spawned`/`worker_bound` event
/// payloads of the current run, and the claim-embedded pid when the
/// lock provably belongs here. Only this attempt's pids speak for
/// it: an earlier run's worker says nothing about whether the current
/// run is executing.
fn task_live_worker(task: &Task, events: &[TaskEvent], runs: &[TaskRun], local_host: &str) -> bool {
    let current = task
        .current_run_id
        .and_then(|id| runs.iter().find(|run| run.id == id));
    let fingerprint = current
        .and_then(|run| run.worker_started_at)
        .or(task.worker_started_at);
    let mut pairs: Vec<(i64, Option<i64>)> = Vec::new();
    if let Some(pid) = task.worker_pid {
        pairs.push((pid, task.worker_started_at));
    }
    if let Some(run) = current
        && let Some(pid) = run.worker_pid
    {
        pairs.push((pid, fingerprint));
    }
    for event in events {
        if !matches!(event.kind.as_str(), "spawned" | "worker_bound") {
            continue;
        }
        if let Some(run_id) = task.current_run_id
            && event.run_id != Some(run_id)
        {
            continue;
        }
        let payload = event
            .payload
            .as_deref()
            .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
            .and_then(|value| value.as_object().cloned())
            .unwrap_or_default();
        if let Some(pid) = config_int(payload.get("pid")) {
            pairs.push((pid, config_int(payload.get("started_at"))));
        }
    }
    if let Some(lock) = task.claim_lock.as_deref()
        && let Some(pid) = claim_candidate_pid(lock, &task.id, local_host)
    {
        pairs.push((pid, fingerprint));
    }
    pairs
        .into_iter()
        .any(|(pid, started_at)| worker_pair_alive(pid, started_at))
}

/// Attach ordered diagnostics and the card badge to a board/drawer
/// task object (upstream `_attach_diagnostics`): only when the list
/// is non-empty, so existing shapes never change.
pub(crate) fn attach_diagnostics(card: &mut Value, diagnostics: &[Diagnostic]) {
    if diagnostics.is_empty() {
        return;
    }
    let Some(object) = card.as_object_mut() else {
        return;
    };
    object.insert("diagnostics".to_string(), json!(diagnostics));
    if let Some(badge) = warnings_summary(diagnostics) {
        object.insert("warnings".to_string(), badge);
    }
}

/// Ordered diagnostics for every task in `rows`, keyed by task id:
/// one config resolution and one clock for the whole projection.
fn diagnostics_for_rows(
    rows: &DiagnosticRows,
    config: &DiagConfig,
    now: i64,
) -> HashMap<String, Vec<Diagnostic>> {
    let local_host = local_hostname();
    rows.tasks
        .iter()
        .map(|task| {
            let events = rows.events.get(&task.id).map(Vec::as_slice).unwrap_or(&[]);
            let runs = rows.runs.get(&task.id).map(Vec::as_slice).unwrap_or(&[]);
            let parents = rows.parents.get(&task.id).map(Vec::as_slice).unwrap_or(&[]);
            let children = rows
                .children
                .get(&task.id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let prefix = match_prefix_for_claim(task.claim_lock.as_deref(), &task.id, &local_host);
            let live = task_live_worker(task, events, runs, &local_host);
            let input = DiagInput {
                task,
                events,
                runs,
                parents,
                children,
                now,
                local_host_prefix: &prefix,
                live_worker: live,
                config,
            };
            (task.id.clone(), compute_task_diagnostics(&input))
        })
        .collect()
}

/// The serving profile's diagnostics config: an unreadable or
/// unparsable `config.yaml` degrades to defaults (no runtime-config
/// context), like the other read paths, so a broken file cannot fail
/// a board read.
fn load_diag_config(home: &Path) -> DiagConfig {
    resolve_diag_config(&read_config_file(home).unwrap_or_else(|_| json!({})))
}

/// Ordered diagnostics keyed by task id for the board projection
/// (archived tasks omitted, as upstream).
pub(crate) fn board_diagnostics(
    db: &KanbanDb,
    home: &Path,
    now: i64,
) -> KResult<HashMap<String, Vec<Diagnostic>>> {
    let rows = db.diagnostic_rows(None).map_err(storage_error)?;
    Ok(diagnostics_for_rows(&rows, &load_diag_config(home), now))
}

/// Ordered diagnostics for one drawer task (archived tasks included,
/// as upstream).
pub(crate) fn task_diagnostics(
    db: &KanbanDb,
    home: &Path,
    task_id: &str,
    now: i64,
) -> KResult<Vec<Diagnostic>> {
    let owned = task_id.to_owned();
    let rows = db
        .diagnostic_rows(Some(std::slice::from_ref(&owned)))
        .map_err(storage_error)?;
    let config = load_diag_config(home);
    Ok(diagnostics_for_rows(&rows, &config, now)
        .remove(task_id)
        .unwrap_or_default())
}

/// `GET /diagnostics` query. Unknown parameters are ignored.
#[derive(Debug, Default, Deserialize)]
struct DiagnosticsQuery {
    board: Option<String>,
    severity: Option<String>,
}

/// `GET /api/plugins/kanban/diagnostics`: tasks with an active
/// diagnostic, highest severity first then most recent — the shape
/// `hermes kanban diagnostics` consumes when the dashboard runs.
async fn get_diagnostics(
    State(state): State<DashboardState>,
    query: Result<Query<DiagnosticsQuery>, QueryRejection>,
) -> Response {
    match diagnostics_response(state, query).await {
        Ok(body) => Json(body).into_response(),
        Err(response) => response,
    }
}

async fn diagnostics_response(
    state: DashboardState,
    query: Result<Query<DiagnosticsQuery>, QueryRejection>,
) -> KResult<Value> {
    let query = query_params(query)?;
    let severity = query.severity.unwrap_or_default();
    board_call(state, query.board, move |board, db| {
        let rows = db.diagnostic_rows(None).map_err(storage_error)?;
        let config = load_diag_config(&board.home);
        let now = now_unix();
        let per_task = diagnostics_for_rows(&rows, &config, now);
        let tasks: Vec<TaskDiagnostics<'_>> = rows
            .tasks
            .iter()
            .map(|task| TaskDiagnostics {
                task,
                diagnostics: per_task.get(&task.id).cloned().unwrap_or_default(),
            })
            .collect();
        let (entries, count) = project_diagnostic_entries(&tasks, &severity);
        Ok(json!({ "diagnostics": entries, "count": count }))
    })
    .await
}

/// The diagnostics routes, by exact full path.
pub fn routes() -> Router<DashboardState> {
    Router::new().route(DIAGNOSTICS_PATH, get(get_diagnostics))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::RuntimeState;
    use hermes_kanban::{BlockKind, CreateTask, FailureDisposition, RecordFailure};
    use serde_json::json;
    use std::sync::Arc;

    /// Serve the whole kanban root router for `home` on an ephemeral
    /// loopback port and return its base URL.
    async fn serve(home: &Path) -> String {
        let state: DashboardState = Arc::new(RuntimeState::new(31337, home.to_path_buf()));
        let app = crate::dashboard_api_kanban::routes().with_state(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}/api/plugins/kanban")
    }

    async fn get(url: &str) -> (u16, Value) {
        let response = reqwest::get(url).await.expect("transport");
        let status = response.status().as_u16();
        let body = response.json::<Value>().await.unwrap_or(Value::Null);
        (status, body)
    }

    fn create(db: &KanbanDb, title: &str, now: i64) -> String {
        db.create_task(
            &CreateTask {
                title: title.into(),
                ..Default::default()
            },
            now,
        )
        .expect("create task")
        .id
    }

    /// One non-tripping recorded failure: the task must be `running`,
    /// so each failure is claimed first and requeued after.
    fn fail_once(db: &KanbanDb, task_id: &str, now: i64) {
        db.claim_task(task_id, Some("worker"), 3600, None, now)
            .expect("claim")
            .expect("claim won");
        let disposition = db
            .record_failure(
                task_id,
                &RecordFailure {
                    run_id: None,
                    error: "boom",
                    outcome: "failed",
                    failure_limit: 99,
                    force_trip: false,
                },
                now,
            )
            .expect("record failure");
        assert!(
            matches!(disposition, FailureDisposition::Requeued),
            "requeued, got {disposition:?}"
        );
    }

    fn find_card<'a>(board: &'a Value, task_id: &str) -> &'a Value {
        board["columns"]
            .as_array()
            .expect("columns")
            .iter()
            .flat_map(|column| column["tasks"].as_array().expect("tasks").iter())
            .find(|card| card["id"] == task_id)
            .unwrap_or(&Value::Null)
    }

    #[tokio::test]
    async fn diagnostics_filter_and_badge() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        let db = KanbanDb::open(&home.join("kanban.db")).expect("open default board");
        let now = now_unix();

        // Error task: two recorded failures trip `repeated_failures`
        // at the default threshold of 2.
        let err = create(&db, "failing task", now);
        // Warning task: three block/unblock cycles with rotating
        // kinds (a same-kind re-block routes to triage instead of
        // auditing `blocked`).
        let warn = create(&db, "cycling task", now);
        // Archived task with the same failing streak: excluded from
        // the listing and bare on the board.
        let arch = create(&db, "archived task", now);
        db.recompute_ready(99, now).expect("promote to ready");
        fail_once(&db, &err, now);
        fail_once(&db, &err, now);
        for (index, kind) in [
            BlockKind::NeedsInput,
            BlockKind::Capability,
            BlockKind::Transient,
            BlockKind::NeedsInput,
        ]
        .into_iter()
        .enumerate()
        {
            assert!(
                db.block_task(&warn, Some(kind), Some("waiting on input"), None, now)
                    .expect("block"),
                "block {index} lands"
            );
            if index < 3 {
                assert!(
                    db.unblock_task(&warn, now).expect("unblock"),
                    "unblock {index} lands"
                );
            }
        }
        fail_once(&db, &arch, now);
        fail_once(&db, &arch, now);
        assert!(db.archive_task(&arch, now).expect("archive"));
        drop(db);

        let base = serve(&home).await;

        // The listing carries the error task first, then the warning
        // task; the archived row is excluded and the count covers
        // entries, not hits.
        let (status, body) = get(&format!("{base}/diagnostics")).await;
        assert_eq!(status, 200);
        assert_eq!(body["count"], json!(2));
        let entries = body["diagnostics"].as_array().expect("entries");
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0]["task_id"], json!(err));
        assert_eq!(entries[0]["task_title"], json!("failing task"));
        assert!(entries[0]["task_status"].is_string());
        assert_eq!(entries[0]["task_assignee"], Value::Null);
        assert_eq!(
            entries[0]["diagnostics"][0]["kind"],
            json!("repeated_failures")
        );
        assert_eq!(entries[0]["diagnostics"][0]["severity"], json!("error"));
        assert_eq!(entries[1]["task_id"], json!(warn));
        assert_eq!(
            entries[1]["diagnostics"][0]["kind"],
            json!("block_unblock_cycling")
        );
        assert_eq!(entries[1]["diagnostics"][0]["severity"], json!("warning"));

        // An `error` minimum hides the warning task.
        let (status, body) = get(&format!("{base}/diagnostics?severity=error")).await;
        assert_eq!(status, 200);
        assert_eq!(body["count"], json!(1));
        assert_eq!(body["diagnostics"][0]["task_id"], json!(err));
        assert_eq!(
            body["diagnostics"][0]["diagnostics"]
                .as_array()
                .expect("hits")
                .len(),
            1
        );

        // An unknown nonempty threshold matches nothing.
        let (status, body) = get(&format!("{base}/diagnostics?severity=bogus")).await;
        assert_eq!(status, 200);
        assert_eq!(body["count"], json!(0));
        assert!(
            body["diagnostics"].as_array().is_some_and(Vec::is_empty),
            "{body}"
        );

        // Drawer and board badges agree on the error task.
        let (status, drawer) = get(&format!("{base}/tasks/{err}")).await;
        assert_eq!(status, 200);
        let (status, board) = get(&format!("{base}/board")).await;
        assert_eq!(status, 200);
        let card = find_card(&board, &err);
        assert!(card.is_object(), "error card on board: {board}");
        assert_eq!(card["warnings"], drawer["task"]["warnings"]);
        assert_eq!(card["warnings"]["highest_severity"], json!("error"));
        assert_eq!(card["warnings"]["count"], json!(2));
        assert!(
            card["diagnostics"]
                .as_array()
                .is_some_and(|d| !d.is_empty()),
            "{card}"
        );

        // The archived card carries no diagnostics on the board.
        let (status, board) = get(&format!("{base}/board?include_archived=true")).await;
        assert_eq!(status, 200);
        let card = find_card(&board, &arch);
        assert!(card.is_object(), "archived card on board: {board}");
        assert!(card.get("diagnostics").is_none(), "{card}");
        assert!(card.get("warnings").is_none(), "{card}");
    }

    #[test]
    fn claim_pid_parsing_matches_only_this_tasks_local_lock() {
        // The local dispatcher's claims carry no host but bind the task.
        assert_eq!(
            claim_candidate_pid("dispatch:4242:t_abc", "t_abc", "host"),
            Some(4242)
        );
        // Another task's suffix never matches.
        assert_eq!(
            claim_candidate_pid("dispatch:4242:t_other", "t_abc", "host"),
            None
        );
        // Malformed dispatch locks match nothing.
        assert_eq!(claim_candidate_pid("dispatch:", "t_abc", "host"), None);
        assert_eq!(claim_candidate_pid("dispatch:42", "t_abc", "host"), None);
        assert_eq!(
            claim_candidate_pid("dispatch:0:t_abc", "t_abc", "host"),
            None
        );
        assert_eq!(
            claim_candidate_pid("dispatch:nope:t_abc", "t_abc", "host"),
            None
        );
        // Kernel claims match on the host segment, nonce or not.
        assert_eq!(
            claim_candidate_pid("host:4242:nonce", "t_abc", "host"),
            Some(4242)
        );
        assert_eq!(
            claim_candidate_pid("host:4242", "t_abc", "host"),
            Some(4242)
        );
        // A foreign host's lock never matches: its pids say nothing here.
        assert_eq!(
            claim_candidate_pid("other:4242:nonce", "t_abc", "host"),
            None
        );
        assert_eq!(claim_candidate_pid("other:4242", "t_abc", "host"), None);
        assert_eq!(claim_candidate_pid("no-colons", "t_abc", "host"), None);

        // Prefix selection follows the same rule: task-matching
        // dispatch locks are local by construction, everything else
        // needs this host's prefix.
        assert_eq!(
            match_prefix_for_claim(Some("dispatch:4242:t_abc"), "t_abc", "host"),
            "dispatch:"
        );
        assert_eq!(
            match_prefix_for_claim(Some("dispatch:4242:t_other"), "t_abc", "host"),
            "host:"
        );
        assert_eq!(
            match_prefix_for_claim(Some("host:4242:nonce"), "t_abc", "host"),
            "host:"
        );
        assert_eq!(match_prefix_for_claim(None, "t_abc", "host"), "host:");
    }

    #[test]
    fn worker_pair_liveness_probes_without_foreign_pids() {
        // This process with its own fingerprint is alive; a wrong
        // fingerprint proves reuse. Neither probes another process.
        let pid = i64::from(std::process::id());
        let started = process_start_time(std::process::id()).map(|t| t as i64);
        assert!(started.is_some(), "test host reads its own start time");
        assert!(worker_pair_alive(pid, started));
        assert!(!worker_pair_alive(pid, started.map(|t| t + 1)));
        // Pids that cannot exist are dead without a probe that could
        // ever touch a live stranger.
        assert!(!worker_pair_alive(0, None));
        assert!(!worker_pair_alive(-3, None));
        assert!(!worker_pair_alive(i64::MAX, None));
    }

    #[test]
    fn diag_config_resolution_follows_the_failure_chain() {
        // Empty config: all defaults, no runtime-config context, so
        // the triage rule stays silent.
        let config = resolve_diag_config(&json!({}));
        assert_eq!(config, DiagConfig::default());
        assert!(!config.has_runtime_config);

        // The diagnostics overrides apply; the primary threshold wins
        // over the legacy alias even when falsy-but-present.
        let config = resolve_diag_config(&json!({
            "kanban": {
                "auto_decompose": false,
                "failure_limit": 5,
                "diagnostics": {
                    "failure_threshold": 0,
                    "spawn_failure_threshold": 7,
                    "crash_threshold": 4,
                    "blocked_stale_hours": 48,
                    "stranded_threshold_seconds": 60,
                    "stale_running_grace_seconds": 120,
                },
            },
        }));
        assert_eq!(config.failure_threshold, Some(0));
        assert_eq!(config.spawn_failure_threshold, Some(7));
        assert_eq!(config.failure_limit, 5);
        assert_eq!(config.crash_threshold, 4);
        assert_eq!(config.blocked_stale_hours, 48);
        assert_eq!(config.stranded_threshold_seconds, 60);
        assert_eq!(config.stale_running_grace_seconds, 120);
        assert!(!config.auto_decompose);
        assert!(config.has_runtime_config);

        // Aux slots and main-model visibility ride the same raw config.
        let config = resolve_diag_config(&json!({
            "model": { "provider": "anthropic", "default": "opus" },
            "auxiliary": {
                "kanban_decomposer": { "provider": "openai" },
                "triage_specifier": { "provider": "auto" },
            },
        }));
        assert!(config.decomposer_explicit);
        assert!(!config.specifier_explicit);
        assert!(config.main_model_visible);
        assert!(config.has_runtime_config);

        // A bare model scalar and an explicit-by-model slot count; an
        // empty kanban section alone is no runtime context.
        let config = resolve_diag_config(&json!({
            "model": "gpt",
            "auxiliary": { "triage_specifier": { "model": "x" } },
            "kanban": {},
        }));
        assert!(!config.decomposer_explicit);
        assert!(config.specifier_explicit);
        assert!(config.main_model_visible);
        assert!(config.has_runtime_config);
        let config = resolve_diag_config(&json!({ "kanban": {} }));
        assert!(!config.has_runtime_config);
    }
}
