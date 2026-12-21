//! Pure diagnostic rules over recorded task facts (Python
//! `kanban_diagnostics.py`): graph and liveness signals for the
//! dashboard. No writes and no process inspection happen here; the
//! caller supplies the host prefix and a live-worker verdict.

use serde::Serialize;
use serde_json::{Value, json};

use crate::types::{Task, TaskEvent, TaskRun, TaskStatus};

pub mod issues;

/// One active distress signal on a task (Python `Diagnostic`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Diagnostic {
    pub kind: String,
    pub severity: String,
    pub title: String,
    pub detail: String,
    pub actions: Vec<DiagnosticAction>,
    pub first_seen_at: i64,
    pub last_seen_at: i64,
    pub count: i64,
    pub run_id: Option<i64>,
    pub data: Value,
}

/// A recovery action rendered by the dashboard (Python
/// `DiagnosticAction`). Empty payloads serialize as `{}`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DiagnosticAction {
    pub kind: String,
    pub label: String,
    pub payload: Value,
    pub suggested: bool,
}

/// Diagnostic thresholds and triage capability flags (Python
/// `DEFAULT_CONFIG` plus the triage aux status booleans).
#[derive(Debug, Clone, PartialEq)]
pub struct DiagConfig {
    /// Primary failure threshold; `None` means unset (Python
    /// `_failure_threshold` is presence-based: a present primary, even
    /// `0`, wins over the legacy alias).
    pub failure_threshold: Option<i64>,
    /// Legacy alias for `failure_threshold` (Python
    /// `spawn_failure_threshold`); used only when the primary is unset.
    pub spawn_failure_threshold: Option<i64>,
    /// Dispatcher consecutive-failure budget; `0` means unset, in which
    /// case it falls back to the effective threshold. When neither
    /// threshold field is set, the threshold derives from this value
    /// (Python `compute_task_diagnostics`), defaulting to the
    /// `DEFAULT_CONFIG` threshold of 2 when unset here too.
    pub failure_limit: i64,
    pub crash_threshold: i64,
    pub blocked_stale_hours: i64,
    pub block_cycle_threshold: i64,
    pub block_cycle_window_seconds: i64,
    pub stranded_threshold_seconds: i64,
    pub stale_running_grace_seconds: i64,
    pub auto_decompose: bool,
    pub main_model_visible: bool,
    pub decomposer_explicit: bool,
    pub specifier_explicit: bool,
    pub has_runtime_config: bool,
}

impl Default for DiagConfig {
    fn default() -> Self {
        Self {
            failure_threshold: None,
            spawn_failure_threshold: None,
            failure_limit: 0,
            crash_threshold: 2,
            blocked_stale_hours: 24,
            block_cycle_threshold: 3,
            block_cycle_window_seconds: 86_400,
            stranded_threshold_seconds: 1800,
            stale_running_grace_seconds: 3600,
            auto_decompose: true,
            main_model_visible: false,
            decomposer_explicit: false,
            specifier_explicit: false,
            has_runtime_config: false,
        }
    }
}

/// One task's recorded facts for the pure rules. `parents`/`children`
/// carry each linked task's status; `live_worker` is the caller's
/// verdict that a recorded worker for the current run is alive (or
/// cannot be proven dead).
pub struct DiagInput<'a> {
    pub task: &'a Task,
    pub events: &'a [TaskEvent],
    pub runs: &'a [TaskRun],
    pub parents: &'a [(String, TaskStatus)],
    pub children: &'a [(String, TaskStatus)],
    pub now: i64,
    pub local_host_prefix: &'a str,
    pub live_worker: bool,
    pub config: &'a DiagConfig,
}

fn payload_obj(ev: &TaskEvent) -> serde_json::Map<String, Value> {
    let Some(raw) = ev.payload.as_deref() else {
        return serde_json::Map::new();
    };
    match serde_json::from_str::<Value>(raw) {
        Ok(Value::Object(map)) => map,
        _ => serde_json::Map::new(),
    }
}

fn latest_ts(events: &[TaskEvent], kinds: &[&str]) -> i64 {
    events
        .iter()
        .filter(|ev| kinds.contains(&ev.kind.as_str()))
        .map(|ev| ev.created_at)
        .max()
        .unwrap_or(0)
        .max(0)
}

fn cli_hint(label: String, command: String, suggested: bool) -> DiagnosticAction {
    DiagnosticAction {
        kind: "cli_hint".to_string(),
        label,
        payload: json!({ "command": command }),
        suggested,
    }
}

fn age_str(seconds: i64) -> String {
    if seconds >= 3600 {
        format!("{:.1}h", seconds as f64 / 3600.0)
    } else {
        format!("{}m", seconds / 60)
    }
}

fn age_severity(age: i64, threshold: i64) -> &'static str {
    if age >= threshold.saturating_mul(6) {
        "critical"
    } else if age >= threshold.saturating_mul(2) {
        "error"
    } else {
        "warning"
    }
}

fn base(kind: &str, severity: &str, title: String, detail: String) -> Diagnostic {
    Diagnostic {
        kind: kind.to_string(),
        severity: severity.to_string(),
        title,
        detail,
        actions: Vec::new(),
        first_seen_at: 0,
        last_seen_at: 0,
        count: 1,
        run_id: None,
        data: json!({}),
    }
}

fn rule_review_dependency_deadlock(input: &DiagInput<'_>) -> Option<Diagnostic> {
    let task = input.task;
    if task.status != TaskStatus::Blocked {
        return None;
    }
    let latest_block = input.events.iter().rev().find(|ev| ev.kind == "blocked")?;
    let payload = payload_obj(latest_block);
    let reason = payload
        .get("reason")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if !reason.to_lowercase().starts_with("review-required:") {
        return None;
    }
    let waiting: Vec<&(String, TaskStatus)> = input
        .children
        .iter()
        .filter(|(_, status)| *status == TaskStatus::Todo)
        .collect();
    if waiting.is_empty() {
        return None;
    }
    let child_ids: Vec<String> = waiting
        .iter()
        .filter(|(id, _)| !id.is_empty())
        .map(|(id, _)| id.clone())
        .collect();
    let task_id = task.id.clone();
    let mut actions = Vec::new();
    if !task_id.is_empty() {
        actions.push(cli_hint(
            "Complete the finished implementation phase".to_string(),
            format!("hermes kanban complete {task_id}"),
            true,
        ));
    }
    if !task_id.is_empty() && !child_ids.is_empty() {
        actions.push(cli_hint(
            "Or unlink the incorrectly gated reviewer".to_string(),
            format!("hermes kanban unlink {task_id} {}", child_ids[0]),
            false,
        ));
    }
    let blocked_at = if latest_block.created_at != 0 {
        latest_block.created_at
    } else {
        input.now
    };
    let mut d = base(
        "review_dependency_deadlock",
        "error",
        format!(
            "Review handoff blocks {} dependent task(s)",
            child_ids.len()
        ),
        "This implementation is sticky-blocked for review while its downstream task(s) require \
         the implementation to be done or archived before they can run. Complete the finished \
         phase, unlink the incorrect dependency, or migrate this workflow to the first-class \
         review lifecycle."
            .to_string(),
    );
    d.actions = actions;
    d.first_seen_at = blocked_at;
    d.last_seen_at = blocked_at;
    d.count = child_ids.len() as i64;
    d.data = json!({
        "blocked_parent_id": task_id,
        "waiting_child_ids": child_ids,
        "block_reason": reason,
    });
    Some(d)
}

fn rule_running_with_open_parents(input: &DiagInput<'_>) -> Option<Diagnostic> {
    let task = input.task;
    if task.status != TaskStatus::Running {
        return None;
    }
    let open: Vec<&(String, TaskStatus)> = input
        .parents
        .iter()
        .filter(|(id, status)| {
            !id.is_empty() && !matches!(status, TaskStatus::Done | TaskStatus::Archived)
        })
        .collect();
    if open.is_empty() {
        return None;
    }
    let parent_ids: Vec<String> = open.iter().map(|(id, _)| id.clone()).collect();
    let seen_at = match task.started_at {
        Some(ts) if ts != 0 => ts,
        _ => input.now,
    };
    let mut d = base(
        "running_with_open_parents",
        "warning",
        format!("Running while {} parent(s) are not done", parent_ids.len()),
        "This card is running concurrently with a parent it declares a dependency on, so the \
         parent's work is not serialised ahead of it and completion will be refused until every \
         parent is done or archived. Finish the parent, or unlink the edge if it was never meant \
         to gate this run."
            .to_string(),
    );
    d.actions = vec![cli_hint(
        "Unlink the parent that should not gate this run".to_string(),
        format!("hermes kanban unlink {} {}", parent_ids[0], task.id),
        false,
    )];
    d.first_seen_at = seen_at;
    d.last_seen_at = input.now;
    d.count = parent_ids.len() as i64;
    d.data = json!({
        "open_parents": open.iter().map(|(id, status)| json!({ "id": id, "status": status.as_str() })).collect::<Vec<_>>(),
    });
    Some(d)
}

fn rule_stuck_in_blocked(input: &DiagInput<'_>) -> Option<Diagnostic> {
    let task = input.task;
    if task.status != TaskStatus::Blocked {
        return None;
    }
    let last_blocked_ts = latest_ts(input.events, &["blocked"]);
    if last_blocked_ts == 0 {
        return None;
    }
    let age_hours = input.now.saturating_sub(last_blocked_ts) as f64 / 3600.0;
    if age_hours < input.config.blocked_stale_hours as f64 {
        return None;
    }
    if input.events.iter().any(|ev| {
        (ev.kind == "commented" || ev.kind == "unblocked") && ev.created_at > last_blocked_ts
    }) {
        return None;
    }
    let hours = age_hours as i64;
    let mut d = base(
        "stuck_in_blocked",
        "warning",
        format!("Task has been blocked for {hours}h"),
        format!(
            "This task transitioned to blocked {hours}h ago and has had no comments or \
             unblock attempts since. Blocked tasks are waiting for human input — check the block \
             reason and either unblock with feedback or answer with a comment."
        ),
    );
    d.actions = vec![DiagnosticAction {
        kind: "comment".to_string(),
        label: "Add a comment / unblock the task".to_string(),
        payload: json!({}),
        suggested: true,
    }];
    d.first_seen_at = last_blocked_ts;
    d.last_seen_at = last_blocked_ts;
    d.data = json!({
        "blocked_at": last_blocked_ts,
        "age_hours": (age_hours * 10.0).round() / 10.0,
    });
    Some(d)
}

fn rule_stranded_in_ready(input: &DiagInput<'_>) -> Option<Diagnostic> {
    let task = input.task;
    if task.status != TaskStatus::Ready {
        return None;
    }
    if matches!(&task.claim_lock, Some(lock) if !lock.is_empty()) {
        return None;
    }
    let assignee = task.assignee.clone().unwrap_or_default();
    if assignee.trim().is_empty() {
        return None;
    }
    let mut last_ready_ts = latest_ts(
        input.events,
        &["created", "promoted", "reclaimed", "unblocked"],
    );
    if last_ready_ts == 0 {
        last_ready_ts = task.created_at;
    }
    if last_ready_ts == 0 {
        return None;
    }
    let threshold = input.config.stranded_threshold_seconds;
    let age_seconds = input.now.saturating_sub(last_ready_ts);
    if age_seconds < threshold {
        return None;
    }
    let age = age_str(age_seconds);
    let quoted = format!("'{}'", assignee.replace('\\', "\\\\").replace('\'', "\\'"));
    let mut d = base(
        "stranded_in_ready",
        age_severity(age_seconds, threshold),
        format!("Ready for {age} with no worker"),
        format!(
            "This task has been ready for {age} but nothing has claimed it. Common causes: \
             assignee {quoted} is misspelled, the profile was deleted, or the external worker \
             pool for this lane is down. Confirm the assignee is correct and that a worker is \
             actually polling for it."
        ),
    );
    d.actions = vec![
        DiagnosticAction {
            kind: "reassign".to_string(),
            label: "Reassign to a different worker".to_string(),
            payload: json!({ "current_assignee": assignee }),
            suggested: false,
        },
        cli_hint(
            "Check dispatcher status".to_string(),
            "hermes kanban diagnostics".to_string(),
            false,
        ),
    ];
    d.first_seen_at = last_ready_ts;
    d.last_seen_at = last_ready_ts;
    d.data = json!({
        "ready_since": last_ready_ts,
        "age_seconds": age_seconds,
        "assignee": assignee,
        "threshold_seconds": threshold,
    });
    Some(d)
}

fn payload_pid(value: Option<&Value>) -> Option<i64> {
    let v = value?;
    if let Some(n) = v.as_i64() {
        Some(n)
    } else if let Some(n) = v.as_f64() {
        Some(n as i64)
    } else {
        v.as_str().and_then(|s| s.trim().parse::<i64>().ok())
    }
}

fn rule_stale_running(input: &DiagInput<'_>) -> Option<Diagnostic> {
    let task = input.task;
    if task.status != TaskStatus::Running {
        return None;
    }
    let grace = input.config.stale_running_grace_seconds;
    let expires = task.claim_expires?;
    if input.now.saturating_sub(expires) < grace {
        return None;
    }
    let lock = task.claim_lock.clone().unwrap_or_default();
    if !lock.starts_with(input.local_host_prefix) {
        return None;
    }
    let heartbeat = task.last_heartbeat_at;
    if let Some(hb) = heartbeat
        && input.now.saturating_sub(hb) <= crate::kernel::CLAIM_HEARTBEAT_MAX_STALE_SECONDS
    {
        return None;
    }
    if input.live_worker {
        return None;
    }
    let mut pids: Vec<i64> = Vec::new();
    if let Some(pid) = task.worker_pid
        && pid != 0
    {
        pids.push(pid);
    }
    for ev in input.events {
        if matches!(ev.kind.as_str(), "spawned" | "worker_bound") {
            if let Some(run_id) = task.current_run_id
                && ev.run_id != Some(run_id)
            {
                continue;
            }
            let payload = payload_obj(ev);
            if let Some(pid) = payload_pid(payload.get("pid"))
                && pid != 0
            {
                pids.push(pid);
            }
        }
    }
    pids.sort_unstable();
    pids.dedup();
    let expired_seconds = input.now - expires;
    let age = age_str(expired_seconds);
    let pids_text = if pids.is_empty() {
        "none".to_string()
    } else {
        pids.iter()
            .map(|p| p.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut d = base(
        "stale_running",
        age_severity(expired_seconds, grace),
        format!("Running {age} past its expired claim with no live worker"),
        format!(
            "Nothing is executing this card and nothing has reclaimed it: the claim expired \
             {age} ago, no heartbeat arrived inside the last hour, and no pid recorded for \
             the run ({pids_text}) is alive. The dispatcher declines a reclaim when the run's \
             owner receipt never resolved, so the card can hold its profile's worker slot \
             indefinitely while every card queued behind it stays deferred. Check the card's \
             log, then reclaim it."
        ),
    );
    d.actions = vec![
        DiagnosticAction {
            kind: "reclaim".to_string(),
            label: "Reclaim the dead claim".to_string(),
            payload: json!({}),
            suggested: true,
        },
        cli_hint(
            "Reclaim from the CLI".to_string(),
            format!("hermes kanban reclaim {}", task.id),
            false,
        ),
    ];
    d.first_seen_at = expires;
    d.last_seen_at = expires;
    d.data = json!({
        "claim_expires": expires,
        "expired_seconds": expired_seconds,
        "recorded_pids": pids,
        "last_heartbeat_at": heartbeat,
        "grace_seconds": grace,
    });
    Some(d)
}

/// Run the graph and liveness rules in Python `_RULES` relative order.
/// Pure: no writes, no process inspection.
pub fn graph_and_liveness(input: &DiagInput<'_>) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    for rule in [
        rule_review_dependency_deadlock as fn(&DiagInput<'_>) -> Option<Diagnostic>,
        rule_running_with_open_parents,
        rule_stuck_in_blocked,
        rule_stranded_in_ready,
        rule_stale_running,
    ] {
        if let Some(d) = rule(input) {
            out.push(d);
        }
    }
    out
}

/// Python `_RULES` order: the final tie-breaker after severity and
/// `last_seen_at` (Python's sort is stable over this order).
const RULE_KIND_ORDER: [&str; 11] = [
    "hallucinated_cards",
    "triage_aux_unavailable",
    "prose_phantom_refs",
    "repeated_failures",
    "repeated_crashes",
    "review_dependency_deadlock",
    "running_with_open_parents",
    "stuck_in_blocked",
    "block_unblock_cycling",
    "stranded_in_ready",
    "stale_running",
];

fn severity_rank(severity: &str) -> i64 {
    match severity {
        "critical" => 2,
        "error" => 1,
        "warning" => 0,
        _ => -1,
    }
}

fn rule_index(kind: &str) -> usize {
    RULE_KIND_ORDER
        .iter()
        .position(|k| *k == kind)
        .unwrap_or(RULE_KIND_ORDER.len())
}

/// Run every rule for one task (Python `compute_task_diagnostics`):
/// critical first, then error, warning; ties broken by most-recent
/// `last_seen_at`, then exact `_RULES` order. Pure over recorded facts.
pub fn compute_task_diagnostics(input: &DiagInput<'_>) -> Vec<Diagnostic> {
    let mut out = issues::event_issues(input);
    out.extend(issues::failure_issues(input));
    out.extend(graph_and_liveness(input));
    out.sort_by(|a, b| {
        severity_rank(&b.severity)
            .cmp(&severity_rank(&a.severity))
            .then_with(|| b.last_seen_at.cmp(&a.last_seen_at))
            .then_with(|| rule_index(&a.kind).cmp(&rule_index(&b.kind)))
    });
    out
}

/// True when `severity` meets or exceeds `threshold` (upstream
/// `severity_at_or_above`). An empty threshold disables filtering;
/// an unknown severity or threshold never matches.
pub fn severity_at_or_above(severity: &str, threshold: &str) -> bool {
    if threshold.is_empty() {
        return true;
    }
    match (severity_rank_opt(severity), severity_rank_opt(threshold)) {
        (Some(hit), Some(floor)) => hit >= floor,
        _ => false,
    }
}

fn severity_rank_opt(severity: &str) -> Option<i64> {
    match severity {
        "critical" => Some(2),
        "error" => Some(1),
        "warning" => Some(0),
        _ => None,
    }
}

/// Compact card badge summary (upstream
/// `_warnings_summary_from_diagnostics`): summed counts per kind,
/// total count, newest `last_seen_at`, and the worst known
/// severity (`None` when empty; unknown severities never win).
/// Returns `None` when there is nothing to summarize.
pub fn warnings_summary(diagnostics: &[Diagnostic]) -> Option<Value> {
    if diagnostics.is_empty() {
        return None;
    }
    let mut kinds = serde_json::Map::new();
    let mut count: i64 = 0;
    let mut latest: i64 = 0;
    let mut highest: Option<&str> = None;
    let mut highest_rank: i64 = -1;
    for diagnostic in diagnostics {
        let seen = kinds.entry(diagnostic.kind.clone()).or_insert(json!(0));
        if let Some(n) = seen.as_i64() {
            *seen = json!(n + diagnostic.count);
        }
        count += diagnostic.count;
        latest = latest.max(diagnostic.last_seen_at);
        if let Some(rank) = severity_rank_opt(&diagnostic.severity)
            && rank > highest_rank
        {
            highest_rank = rank;
            highest = Some(diagnostic.severity.as_str());
        }
    }
    Some(json!({
        "count": count,
        "kinds": kinds,
        "latest_at": latest,
        "highest_severity": highest,
    }))
}

/// One task's diagnostics awaiting projection.
pub struct TaskDiagnostics<'a> {
    pub task: &'a Task,
    pub diagnostics: Vec<Diagnostic>,
}

/// One `/diagnostics` entry: task identity plus its ordered,
/// threshold-filtered diagnostics.
#[derive(Debug, Clone, Serialize)]
pub struct DiagnosticEntry {
    pub task_id: String,
    pub task_title: String,
    pub task_status: String,
    pub task_assignee: Option<String>,
    pub diagnostics: Vec<Diagnostic>,
}

/// Project task diagnostics to `/diagnostics` entries: filter
/// each task's list by the severity threshold, drop emptied
/// tasks, sort by first-diagnostic severity descending then first
/// `last_seen_at` descending (task id ascending for ties), and
/// count the entries after filtering — not the hits.
pub fn project_diagnostic_entries(
    tasks: &[TaskDiagnostics<'_>],
    severity: &str,
) -> (Vec<DiagnosticEntry>, usize) {
    let mut entries: Vec<DiagnosticEntry> = tasks
        .iter()
        .filter_map(|task| {
            let diagnostics: Vec<Diagnostic> = task
                .diagnostics
                .iter()
                .filter(|diagnostic| severity_at_or_above(&diagnostic.severity, severity))
                .cloned()
                .collect();
            if diagnostics.is_empty() {
                return None;
            }
            Some(DiagnosticEntry {
                task_id: task.task.id.clone(),
                task_title: task.task.title.clone(),
                task_status: task.task.status.as_str().to_owned(),
                task_assignee: task.task.assignee.clone(),
                diagnostics,
            })
        })
        .collect();
    entries.sort_by(|a, b| {
        let rank = |entry: &DiagnosticEntry| {
            entry
                .diagnostics
                .first()
                .map(|first| severity_rank(&first.severity))
                .unwrap_or(-1)
        };
        let seen = |entry: &DiagnosticEntry| {
            entry
                .diagnostics
                .first()
                .map(|first| first.last_seen_at)
                .unwrap_or(0)
        };
        rank(b)
            .cmp(&rank(a))
            .then_with(|| seen(b).cmp(&seen(a)))
            .then_with(|| a.task_id.cmp(&b.task_id))
    });
    let count = entries.len();
    (entries, count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::BlockKind;

    const NOW: i64 = 10_000_000;

    fn task(status: TaskStatus) -> Task {
        Task {
            id: "t_task1".to_string(),
            title: "Card".to_string(),
            body: None,
            assignee: Some("worker".to_string()),
            status,
            priority: 0,
            created_by: None,
            created_at: NOW - 100_000,
            started_at: None,
            completed_at: None,
            workspace_kind: "scratch".to_string(),
            workspace_path: None,
            branch_name: None,
            project_id: None,
            claim_lock: None,
            claim_expires: None,
            tenant: None,
            result: None,
            idempotency_key: None,
            consecutive_failures: 0,
            worker_pid: None,
            worker_started_at: None,
            last_failure_error: None,
            max_runtime_seconds: None,
            last_heartbeat_at: None,
            current_run_id: None,
            skills: None,
            model_override: None,
            provider_override: None,
            reasoning_effort: None,
            max_retries: None,
            goal_mode: false,
            goal_max_turns: None,
            session_id: None,
            block_kind: None,
            block_recurrences: 0,
            completion_contract: None,
            scheduled_until: None,
            pr_url: None,
            pr_expected_head_sha: None,
        }
    }

    fn ev(id: i64, kind: &str, ts: i64) -> TaskEvent {
        TaskEvent {
            id,
            task_id: "t_task1".to_string(),
            run_id: None,
            kind: kind.to_string(),
            payload: None,
            created_at: ts,
        }
    }

    fn ev_run(id: i64, kind: &str, ts: i64, run_id: i64, payload: &str) -> TaskEvent {
        TaskEvent {
            id,
            task_id: "t_task1".to_string(),
            run_id: Some(run_id),
            kind: kind.to_string(),
            payload: Some(payload.to_string()),
            created_at: ts,
        }
    }

    fn run(
        input_task: &Task,
        parents: &[(String, TaskStatus)],
        children: &[(String, TaskStatus)],
        events: &[TaskEvent],
        live: bool,
    ) -> Vec<Diagnostic> {
        let cfg = DiagConfig::default();
        graph_and_liveness(&DiagInput {
            task: input_task,
            events,
            runs: &[],
            parents,
            children,
            now: NOW,
            local_host_prefix: "host",
            live_worker: live,
            config: &cfg,
        })
    }

    fn diag(kind: &str, severity: &str, last_seen_at: i64, count: i64) -> Diagnostic {
        Diagnostic {
            kind: kind.to_string(),
            severity: severity.to_string(),
            title: format!("{kind} title"),
            detail: format!("{kind} detail"),
            actions: Vec::new(),
            first_seen_at: last_seen_at,
            last_seen_at,
            count,
            run_id: None,
            data: json!({}),
        }
    }

    fn entry_task(id: &str) -> Task {
        Task {
            id: id.to_string(),
            title: format!("title {id}"),
            assignee: Some(format!("{id}-owner")),
            ..task(TaskStatus::Todo)
        }
    }

    #[test]
    fn diagnostics_filter_and_badge() {
        let tasks = [
            TaskDiagnostics {
                task: &entry_task("t_err"),
                diagnostics: vec![
                    diag("repeated_failures", "error", 300, 2),
                    diag("stale_running", "error", 200, 1),
                ],
            },
            TaskDiagnostics {
                task: &entry_task("t_warn"),
                diagnostics: vec![diag("stuck_in_triage", "warning", 100, 1)],
            },
            TaskDiagnostics {
                task: &entry_task("t_empty"),
                diagnostics: Vec::new(),
            },
            TaskDiagnostics {
                task: &entry_task("t_mystery"),
                diagnostics: vec![diag("future_kind", "mystery", 400, 1)],
            },
            TaskDiagnostics {
                task: &entry_task("t_dup_mystery"),
                diagnostics: vec![
                    diag("future_kind", "mystery", 400, 1),
                    diag("future_kind", "mystery", 400, 1),
                ],
            },
        ];

        // No filter: every non-empty task is an entry, ordered by
        // first-diagnostic severity then recency; the emptied task
        // drops out and the count covers entries, not hits.
        let (entries, count) = project_diagnostic_entries(&tasks, "");
        assert_eq!(count, 4);
        assert_eq!(entries.len(), 4);
        let ids: Vec<&str> = entries.iter().map(|entry| entry.task_id.as_str()).collect();
        assert_eq!(ids, ["t_err", "t_warn", "t_dup_mystery", "t_mystery"]);
        assert_eq!(entries[0].task_title, "title t_err");
        assert_eq!(entries[0].task_status, "todo");
        assert_eq!(entries[0].task_assignee.as_deref(), Some("t_err-owner"));
        assert_eq!(entries[0].diagnostics.len(), 2);

        // Badge: worst severity wins, counts sum, latest is newest.
        let badge = warnings_summary(&entries[0].diagnostics).expect("badge");
        assert_eq!(badge["highest_severity"], json!("error"));
        assert_eq!(badge["count"], json!(3));
        assert_eq!(badge["latest_at"], json!(300));
        assert_eq!(badge["kinds"]["repeated_failures"], json!(2));
        assert_eq!(badge["kinds"]["stale_running"], json!(1));
        assert!(warnings_summary(&[]).is_none());

        // Unknown severities never win the badge: newest first,
        // counts kept, highest stays null.
        let badge = warnings_summary(&entries[2].diagnostics).expect("badge");
        assert_eq!(badge["count"], json!(2));
        assert_eq!(badge["highest_severity"], Value::Null);

        // Threshold filters per diagnostic, then drops emptied
        // tasks: the error task keeps both hits, the warning and
        // mystery tasks fall out.
        let (entries, count) = project_diagnostic_entries(&tasks, "error");
        assert_eq!(count, 1);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].task_id, "t_err");
        assert_eq!(entries[0].diagnostics.len(), 2);

        // An unknown nonempty threshold matches nothing.
        let (entries, count) = project_diagnostic_entries(&tasks, "bogus");
        assert!(entries.is_empty());
        assert_eq!(count, 0);

        // Sort ties break by task id ascending.
        let tied = [
            TaskDiagnostics {
                task: &entry_task("t_b"),
                diagnostics: vec![diag("stuck_in_triage", "warning", 100, 1)],
            },
            TaskDiagnostics {
                task: &entry_task("t_a"),
                diagnostics: vec![diag("stuck_in_triage", "warning", 100, 1)],
            },
        ];
        let (entries, _) = project_diagnostic_entries(&tied, "");
        let ids: Vec<&str> = entries.iter().map(|entry| entry.task_id.as_str()).collect();
        assert_eq!(ids, ["t_a", "t_b"]);
    }

    fn find<'a>(diags: &'a [Diagnostic], kind: &str) -> Option<&'a Diagnostic> {
        diags.iter().find(|d| d.kind == kind)
    }

    #[test]
    fn diagnostic_graph_and_age_boundaries() {
        // Stranded: below threshold silent, at threshold warning, 2x error, 6x critical.
        let mut t = task(TaskStatus::Ready);
        let below = [ev(1, "created", NOW - 1799)];
        assert!(find(&run(&t, &[], &[], &below, false), "stranded_in_ready").is_none());
        let at = [ev(1, "created", NOW - 1800)];
        let d = run(&t, &[], &[], &at, false);
        let s = find(&d, "stranded_in_ready").expect("at threshold");
        assert_eq!(s.severity, "warning");
        assert_eq!(s.title, "Ready for 30m with no worker");
        let at2x = [ev(1, "created", NOW - 3600)];
        assert_eq!(
            find(&run(&t, &[], &[], &at2x, false), "stranded_in_ready")
                .expect("2x")
                .severity,
            "error"
        );
        let at6x = [ev(1, "created", NOW - 10_800)];
        assert_eq!(
            find(&run(&t, &[], &[], &at6x, false), "stranded_in_ready")
                .expect("6x")
                .severity,
            "critical"
        );
        // Latest ready-making event resets the timer.
        let promoted = [ev(1, "created", NOW - 90_000), ev(2, "promoted", NOW - 100)];
        assert!(find(&run(&t, &[], &[], &promoted, false), "stranded_in_ready").is_none());
        // Unassigned and claimed cards never strand.
        t.assignee = None;
        assert!(find(&run(&t, &[], &[], &at6x, false), "stranded_in_ready").is_none());
        t.assignee = Some("worker".to_string());
        t.claim_lock = Some("host:1:x".to_string());
        assert!(find(&run(&t, &[], &[], &at6x, false), "stranded_in_ready").is_none());

        // Stuck blocked: below 24h silent, at 24h warning; later comment/unblock clears.
        let bt = task(TaskStatus::Blocked);
        let below24 = [ev(1, "blocked", NOW - 86_399)];
        assert!(find(&run(&bt, &[], &[], &below24, false), "stuck_in_blocked").is_none());
        let at24 = [ev(1, "blocked", NOW - 86_400)];
        let d = run(&bt, &[], &[], &at24, false);
        let s = find(&d, "stuck_in_blocked").expect("24h");
        assert_eq!(s.title, "Task has been blocked for 24h");
        assert_eq!(s.data["blocked_at"], NOW - 86_400);
        let commented = [
            ev(1, "blocked", NOW - 86_400),
            ev(2, "commented", NOW - 100),
        ];
        assert!(find(&run(&bt, &[], &[], &commented, false), "stuck_in_blocked").is_none());
        let unblocked = [
            ev(1, "blocked", NOW - 86_400),
            ev(2, "unblocked", NOW - 100),
        ];
        assert!(find(&run(&bt, &[], &[], &unblocked, false), "stuck_in_blocked").is_none());

        // Running with open parents: archived/done parents satisfy.
        let mut rt = task(TaskStatus::Running);
        rt.started_at = Some(NOW - 500);
        let archived = [("t_parent".to_string(), TaskStatus::Archived)];
        assert!(
            find(
                &run(&rt, &archived, &[], &[], false),
                "running_with_open_parents"
            )
            .is_none()
        );
        let donep = [("t_parent".to_string(), TaskStatus::Done)];
        assert!(
            find(
                &run(&rt, &donep, &[], &[], false),
                "running_with_open_parents"
            )
            .is_none()
        );
        let openp = [("t_parent".to_string(), TaskStatus::Todo)];
        let d = run(&rt, &openp, &[], &[], false);
        let s = find(&d, "running_with_open_parents").expect("open parent");
        assert_eq!(s.severity, "warning");
        assert_eq!(s.data["open_parents"][0]["id"], "t_parent");
        assert_eq!(s.data["open_parents"][0]["status"], "todo");

        // Review deadlock: only todo children wait.
        let mut bt2 = task(TaskStatus::Blocked);
        bt2.block_kind = Some(BlockKind::NeedsInput);
        let rev = [ev_run(
            1,
            "blocked",
            NOW - 100,
            7,
            "{\"reason\":\"review-required: impl finished\"}",
        )];
        let todo_child = [("t_child".to_string(), TaskStatus::Todo)];
        let d = run(&bt2, &[], &todo_child, &rev, false);
        let s = find(&d, "review_dependency_deadlock").expect("deadlock");
        assert_eq!(s.title, "Review handoff blocks 1 dependent task(s)");
        assert_eq!(s.data["waiting_child_ids"][0], "t_child");
        let ready_child = [("t_child".to_string(), TaskStatus::Ready)];
        assert!(
            find(
                &run(&bt2, &[], &ready_child, &rev, false),
                "review_dependency_deadlock"
            )
            .is_none()
        );

        // Stale running: grace boundary, heartbeat, foreign host, live worker, pid history.
        let mut st = task(TaskStatus::Running);
        st.claim_lock = Some("host:4242:nonce".to_string());
        st.claim_expires = Some(NOW - 3600);
        st.worker_pid = Some(4242);
        st.current_run_id = Some(9);
        let d = run(&st, &[], &[], &[], false);
        let s = find(&d, "stale_running").expect("stale at grace");
        assert_eq!(s.severity, "warning");
        assert_eq!(s.data["recorded_pids"][0], 4242);
        st.claim_expires = Some(NOW - 3599);
        assert!(find(&run(&st, &[], &[], &[], false), "stale_running").is_none());
        st.claim_expires = Some(NOW - 7200);
        assert_eq!(
            find(&run(&st, &[], &[], &[], false), "stale_running")
                .expect("2x grace")
                .severity,
            "error"
        );
        st.claim_expires = Some(NOW - 3600);
        st.last_heartbeat_at = Some(NOW - 100);
        assert!(find(&run(&st, &[], &[], &[], false), "stale_running").is_none());
        st.last_heartbeat_at = None;
        st.claim_lock = Some("otherhost:4242:nonce".to_string());
        assert!(find(&run(&st, &[], &[], &[], false), "stale_running").is_none());
        st.claim_lock = Some("host:4242:nonce".to_string());
        assert!(find(&run(&st, &[], &[], &[], true), "stale_running").is_none());
        // Spawned pid on the current run joins history; another run's pid is ignored.
        let hist = [
            ev_run(1, "spawned", NOW - 7200, 9, "{\"pid\":7777}"),
            ev_run(2, "worker_bound", NOW - 7100, 3, "{\"pid\":9999}"),
        ];
        let d = run(&st, &[], &[], &hist, false);
        let s = find(&d, "stale_running").expect("stale with history");
        assert_eq!(s.data["recorded_pids"], json!([4242, 7777]));
        assert_eq!(s.run_id, None);
        let _ = bt2.id.clone();
    }
}
