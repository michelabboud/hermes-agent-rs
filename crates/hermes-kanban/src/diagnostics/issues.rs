//! Failure and event diagnostic rules (Python
//! `_rule_hallucinated_cards`, `_rule_triage_aux_unavailable`,
//! `_rule_prose_phantom_refs`, `_rule_repeated_failures`,
//! `_rule_repeated_crashes`, `_rule_block_unblock_cycling`).
//! Pure over recorded facts; malformed payloads parse as `{}`.

use super::{DiagConfig, DiagInput, Diagnostic, DiagnosticAction, base, cli_hint, payload_obj};
use crate::types::{TaskEvent, TaskRun, TaskStatus};
use serde_json::{Value, json};

fn positive_int(value: i64, default: i64) -> i64 {
    if value >= 1 { value } else { default }
}

/// Python `_failure_threshold` plus the `compute_task_diagnostics`
/// derivation over the typed config: a present primary (even `0`) wins,
/// then the legacy `spawn_failure_threshold` alias; when neither is set,
/// the threshold derives from `failure_limit` (defaulting to the
/// `DEFAULT_CONFIG` value 2). Callers positive_int the result where
/// Python does.
fn failure_threshold(cfg: &DiagConfig) -> i64 {
    if let Some(v) = cfg.failure_threshold.or(cfg.spawn_failure_threshold) {
        v
    } else if cfg.failure_limit >= 1 {
        positive_int(cfg.failure_limit, 2)
    } else {
        2
    }
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i != 0
            } else if let Some(u) = n.as_u64() {
                u != 0
            } else if let Some(f) = n.as_f64() {
                f != 0.0
            } else {
                true
            }
        }
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python `_latest_gave_up_is_terminal_provider`.
fn latest_gave_up_is_terminal_provider(events: &[TaskEvent]) -> bool {
    for ev in events.iter().rev() {
        if ev.kind == "gave_up" {
            let payload = payload_obj(ev);
            return payload.get("terminal_provider").is_some_and(truthy);
        }
        if matches!(
            ev.kind.as_str(),
            "unblocked" | "promoted" | "completed" | "claimed"
        ) {
            return false;
        }
    }
    false
}

fn runs_newest_first(runs: &[TaskRun]) -> Vec<&TaskRun> {
    let mut sorted: Vec<&TaskRun> = runs.iter().collect();
    sorted.sort_by_key(|r| r.id);
    sorted.reverse();
    sorted
}

/// Python `_active_hallucination_events`: hits with no
/// `completed`/`edited` event after them, in supplied (arrival) order.
fn active_hallucination_events<'a>(events: &'a [TaskEvent], kind: &str) -> Vec<&'a TaskEvent> {
    let mut active = Vec::new();
    for ev in events {
        if ev.kind == "completed" || ev.kind == "edited" {
            active.clear();
        } else if ev.kind == kind {
            active.push(ev);
        }
    }
    active
}

/// Python `_unique_payload_ids`: ordered, de-duplicated `payload[key]`.
fn unique_payload_ids(hits: &[&TaskEvent], key: &str) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    for ev in hits {
        let payload = payload_obj(ev);
        if let Some(Value::Array(items)) = payload.get(key) {
            for item in items {
                if !out.contains(item) {
                    out.push(item.clone());
                }
            }
        }
    }
    out
}

/// Python `_generic_recovery_actions`.
fn generic_recovery_actions(running: bool) -> Vec<DiagnosticAction> {
    let mut out = Vec::new();
    if running {
        out.push(DiagnosticAction {
            kind: "reclaim".to_string(),
            label: "Reclaim task".to_string(),
            payload: json!({}),
            suggested: false,
        });
    }
    out.push(DiagnosticAction {
        kind: "reassign".to_string(),
        label: "Reassign to different profile".to_string(),
        payload: json!({ "reclaim_first": running }),
        suggested: false,
    });
    out
}

fn log_hint_action(task_id: &str) -> DiagnosticAction {
    let cmd = format!("hermes kanban log {task_id}");
    cli_hint(format!("Check logs: {cmd}"), cmd, true)
}

fn is_secret_key(bare_key: &str) -> bool {
    // Hyphenated and underscored spellings are the same key
    // (`api-key`, `api_key`, `apikey`): normalize separators away.
    let normalized: String = bare_key
        .chars()
        .filter(|c| *c != '-' && *c != '_')
        .collect();
    normalized.contains("SECRET")
        || normalized.contains("TOKEN")
        || normalized.contains("PASSWORD")
        || normalized.contains("PASSWD")
        || normalized.contains("APIKEY")
        || normalized.contains("CREDENTIAL")
}

/// Redact credential-shaped values from a failure excerpt before it
/// reaches any diagnostic field (assignments, `Bearer`, `sk-` keys).
fn redact_failure_excerpt(text: &str) -> String {
    text.lines().map(redact_line).collect::<Vec<_>>().join("\n")
}

fn redact_line(line: &str) -> String {
    // Examine every assignment in the line, not just the first
    // separator: an excerpt can carry several credentials, and a
    // non-secret assignment must not shield a later one.
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    loop {
        let Some(at) = rest.find(['=', ':']) else {
            out.push_str(rest);
            break;
        };
        let key = rest[..at].trim().to_uppercase();
        let bare = key.split_whitespace().next_back().unwrap_or(&key);
        let bare = bare.trim_matches('"').trim_matches('\'');
        let secret = is_secret_key(bare);
        out.push_str(&rest[..=at]);
        let after = &rest[at + 1..];
        let skipped = after.len() - after.trim_start().len();
        out.push_str(&after[..skipped]);
        let value = &after[skipped..];
        let value_len = value
            .find(|c: char| c.is_whitespace())
            .unwrap_or(value.len());
        if secret {
            out.push_str("[REDACTED]");
        } else {
            out.push_str(&value[..value_len]);
        }
        rest = &value[value_len..];
    }
    redact_bearer_and_sk(&out)
}

fn redact_bearer_and_sk(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    loop {
        // Boundary-safe case-insensitive search on the original text:
        // byte offsets from a lowercased copy can split multi-byte
        // chars (e.g. U+212A KELVIN SIGN lowercases to 1-byte 'k').
        let mut bearer_at: Option<usize> = None;
        for (i, _) in rest.char_indices() {
            if rest
                .get(i..i + 7)
                .is_some_and(|s| s.eq_ignore_ascii_case("bearer "))
            {
                bearer_at = Some(i);
                break;
            }
        }
        let sk_at = rest.find("sk-");
        let (at, is_bearer) = match (bearer_at, sk_at) {
            (Some(b), Some(s)) => {
                if b <= s {
                    (b, true)
                } else {
                    (s, false)
                }
            }
            (Some(b), None) => (b, true),
            (None, Some(s)) => (s, false),
            (None, None) => break,
        };
        out.push_str(&rest[..at]);
        if is_bearer {
            out.push_str(&rest[at..at + 7]);
            let token = &rest[at + 7..];
            let end = token
                .find(|c: char| c.is_whitespace() || c == '"' || c == '\'')
                .unwrap_or(token.len());
            out.push_str("[REDACTED]");
            rest = &token[end..];
        } else {
            let token = &rest[at..];
            let end = token
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
                .unwrap_or(token.len());
            // Redact at a token boundary regardless of length (short
            // keys are still keys); an in-word `sk-` (`disk-space`)
            // is ordinary text, not a credential.
            let boundary_ok = at == 0
                || !rest[..at]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
            if end > 3 && boundary_ok {
                out.push_str("sk-[REDACTED]");
            } else {
                out.push_str(&token[..end]);
            }
            rest = &token[end..];
        }
    }
    out.push_str(rest);
    out
}

/// Python `_error_snippet` over an already-redacted excerpt: trimmed,
/// first 500 chars, ellipsis when truncated.
fn error_snippet(redacted: Option<&str>) -> String {
    let Some(raw) = redacted else {
        return String::new();
    };
    let trimmed = raw.trim();
    if trimmed.chars().count() > 500 {
        let head: String = trimmed.chars().take(500).collect();
        format!("{head}…")
    } else {
        trimmed.to_string()
    }
}

fn snippet_first_line(snippet: &str) -> String {
    let first = snippet.lines().next().unwrap_or("");
    first.chars().take(160).collect()
}
fn rule_hallucinated_cards(input: &DiagInput<'_>) -> Option<Diagnostic> {
    let hits = active_hallucination_events(input.events, "completion_blocked_hallucination");
    if hits.is_empty() {
        return None;
    }
    let mut actions = vec![DiagnosticAction {
        kind: "comment".to_string(),
        label: "Add a comment explaining what to do".to_string(),
        payload: json!({}),
        suggested: false,
    }];
    actions.extend(generic_recovery_actions(
        input.task.status == TaskStatus::Running,
    ));
    let mut d = base(
        "hallucinated_cards",
        "error",
        "Worker claimed cards that don't exist".to_string(),
        "The completing worker declared created_cards that either didn't exist or weren't \
         created by its profile. The completion was blocked and the task stayed in its prior \
         state. Usually means the worker hallucinated ids instead of capturing return values \
         from kanban_create."
            .to_string(),
    );
    d.actions = actions;
    d.first_seen_at = hits[0].created_at;
    d.last_seen_at = hits[hits.len() - 1].created_at;
    d.count = hits.len() as i64;
    d.data = json!({ "phantom_ids": unique_payload_ids(&hits, "phantom_cards") });
    Some(d)
}

fn rule_triage_aux_unavailable(input: &DiagInput<'_>) -> Option<Diagnostic> {
    if input.task.status != TaskStatus::Triage {
        return None;
    }
    let cfg = input.config;
    if !cfg.has_runtime_config {
        return None;
    }
    let (
        primary_slot,
        fallback_slot,
        primary_desc,
        detail_path,
        primary_explicit,
        fallback_explicit,
    ) = if cfg.auto_decompose {
        (
            "auxiliary.kanban_decomposer",
            "auxiliary.triage_specifier",
            "decomposer",
            "Auto-decompose is on, so the dispatcher needs \
                 auxiliary.kanban_decomposer (with auxiliary.triage_specifier as a fallback \
                 for non-fan-out tasks).",
            cfg.decomposer_explicit,
            cfg.specifier_explicit,
        )
    } else {
        (
            "auxiliary.triage_specifier",
            "auxiliary.kanban_decomposer",
            "specifier",
            "Auto-decompose is off, so triage tasks need \
                 `hermes kanban specify`, which uses auxiliary.triage_specifier.",
            cfg.specifier_explicit,
            cfg.decomposer_explicit,
        )
    };
    if primary_explicit || cfg.main_model_visible {
        return None;
    }
    let task_id = if input.task.id.is_empty() {
        "<task_id>".to_string()
    } else {
        input.task.id.clone()
    };
    let mut actions = vec![cli_hint(
        format!("Configure {primary_slot}"),
        format!("hermes config set {primary_slot}.provider auto"),
        true,
    )];
    if !fallback_explicit && !cfg.main_model_visible {
        actions.push(cli_hint(
            format!("Or configure fallback {fallback_slot}"),
            format!("hermes config set {fallback_slot}.provider auto"),
            false,
        ));
    }
    if !cfg.auto_decompose {
        let cmd = format!("hermes kanban specify {task_id}");
        actions.push(cli_hint(format!("Specify manually: {cmd}"), cmd, false));
    }
    let mut d = base(
        "triage_aux_unavailable",
        "warning",
        format!("Triage {primary_desc} has no usable model"),
        format!(
            "This task is still in triage and no working auxiliary model is visible to the \
             dispatcher. {detail_path} The default slot uses `provider: auto` which falls \
             back to the main model, but no main model is configured either. Configure the \
             slot directly or set a main model so the auto fallback can take over."
        ),
    );
    d.actions = actions;
    d.first_seen_at = input.now;
    d.last_seen_at = input.now;
    d.count = 1;
    d.data = json!({
        "task_id": task_id,
        "auto_decompose": cfg.auto_decompose,
        "primary_slot": primary_slot,
        "main_model_visible": cfg.main_model_visible,
    });
    Some(d)
}

fn rule_prose_phantom_refs(input: &DiagInput<'_>) -> Option<Diagnostic> {
    let hits = active_hallucination_events(input.events, "suspected_hallucinated_references");
    if hits.is_empty() {
        return None;
    }
    let mut d = base(
        "prose_phantom_refs",
        "warning",
        "Completion summary references unknown task ids".to_string(),
        "The completion summary mentions task ids that don't resolve in this board's \
         database. The completion itself succeeded, but downstream consumers parsing the \
         summary may be pointed at cards that never existed."
            .to_string(),
    );
    d.actions = generic_recovery_actions(input.task.status == TaskStatus::Running);
    d.first_seen_at = hits[0].created_at;
    d.last_seen_at = hits[hits.len() - 1].created_at;
    d.count = hits.len() as i64;
    d.data = json!({ "phantom_refs": unique_payload_ids(&hits, "phantom_refs") });
    Some(d)
}
fn rule_repeated_failures(input: &DiagInput<'_>) -> Option<Diagnostic> {
    if matches!(
        input.task.status,
        TaskStatus::Done | TaskStatus::Archived | TaskStatus::Running
    ) {
        return None;
    }
    let cfg = input.config;
    let threshold = positive_int(failure_threshold(cfg), 3);
    let failure_limit = positive_int(cfg.failure_limit, threshold);
    let failures = input.task.consecutive_failures;
    let terminal_trip = latest_gave_up_is_terminal_provider(input.events);
    if !terminal_trip && failures < threshold {
        return None;
    }
    let last_err = input
        .task
        .last_failure_error
        .as_deref()
        .map(redact_failure_excerpt);
    let assignee = input.task.assignee.as_deref().unwrap_or("");
    let most_recent_outcome = runs_newest_first(input.runs).iter().find_map(|r| {
        let oc = r.outcome.as_deref()?;
        if matches!(oc, "spawn_failed" | "timed_out" | "crashed") {
            Some(oc.to_string())
        } else {
            None
        }
    });
    let mut actions: Vec<DiagnosticAction> = Vec::new();
    if most_recent_outcome.as_deref() == Some("spawn_failed")
        && !assignee.is_empty()
        && assignee != "default"
    {
        let doctor = format!("hermes -p {assignee} doctor");
        let auth = format!("hermes -p {assignee} auth");
        actions.push(cli_hint(format!("Verify profile: {doctor}"), doctor, true));
        actions.push(cli_hint(format!("Fix profile auth: {auth}"), auth, false));
    } else if matches!(
        most_recent_outcome.as_deref(),
        Some("timed_out" | "crashed")
    ) && !input.task.id.is_empty()
    {
        actions.push(log_hint_action(&input.task.id));
    }
    actions.extend(generic_recovery_actions(
        input.task.status == TaskStatus::Running,
    ));
    let severity = if failures >= threshold.saturating_mul(2) {
        "critical"
    } else {
        "error"
    };
    let err_snippet = error_snippet(last_err.as_deref());
    let outcome_label = match most_recent_outcome.as_deref() {
        Some("spawn_failed") => "spawn",
        Some("timed_out") => "timeout",
        Some("crashed") => "crash",
        _ => "failure",
    };
    let (title, detail) = if terminal_trip {
        (
            "Provider rejected this profile's credential or model — blocked after one \
             attempt"
                .to_string(),
            format!(
                "The worker's provider call failed with an error a retry cannot fix \
                 (revoked or invalid API key, model not found), so the dispatcher blocked \
                 the task instead of spending the {failure_limit}-attempt retry budget on \
                 it. Full last error:\n\n{err_snippet}\n\nFix the assignee profile's \
                 provider credentials/model, then unblock the task."
            ),
        )
    } else if !err_snippet.is_empty() {
        (
            format!(
                "Agent {outcome_label} x{failures}: {}",
                snippet_first_line(&err_snippet)
            ),
            format!(
                "This task has failed {failures} times in a row (most recent: \
                 {outcome_label}). Full last error:\n\n{err_snippet}\n\nThe dispatcher \
                 circuit breaker is configured for {failure_limit} consecutive \
                 non-success attempts. Fix the root cause and reclaim or unblock the task \
                 to retry."
            ),
        )
    } else {
        (
            format!("Agent {outcome_label} x{failures} (no error recorded)"),
            format!(
                "This task has failed {failures} times in a row (most recent: \
                 {outcome_label}) but no error text was captured. Check the suggested \
                 command or the worker log."
            ),
        )
    };
    let mut d = base("repeated_failures", severity, title, detail);
    d.actions = actions;
    d.first_seen_at = input.now;
    d.last_seen_at = input.now;
    d.count = failures;
    d.data = json!({
        "consecutive_failures": failures,
        "most_recent_outcome": most_recent_outcome,
        "last_error": last_err,
        "failure_threshold": threshold,
        "failure_limit": failure_limit,
    });
    Some(d)
}

fn rule_repeated_crashes(input: &DiagInput<'_>) -> Option<Diagnostic> {
    if matches!(
        input.task.status,
        TaskStatus::Done | TaskStatus::Archived | TaskStatus::Running
    ) {
        return None;
    }
    if input.task.consecutive_failures >= failure_threshold(input.config) {
        return None;
    }
    let threshold = input.config.crash_threshold;
    let mut consecutive: i64 = 0;
    let mut last_err: Option<String> = None;
    for r in runs_newest_first(input.runs) {
        match r.outcome.as_deref() {
            Some("crashed") => {
                consecutive += 1;
                if last_err.is_none() {
                    last_err = r.error.clone();
                }
            }
            Some("completed" | "reclaimed") => break,
            _ => {}
        }
    }
    if consecutive < threshold {
        return None;
    }
    let mut actions: Vec<DiagnosticAction> = Vec::new();
    if !input.task.id.is_empty() {
        actions.push(log_hint_action(&input.task.id));
    }
    actions.extend(generic_recovery_actions(
        input.task.status == TaskStatus::Running,
    ));
    let severity = if consecutive >= threshold.saturating_mul(2) {
        "critical"
    } else {
        "error"
    };
    let last_err = last_err.as_deref().map(redact_failure_excerpt);
    let err_snippet = error_snippet(last_err.as_deref());
    let (title, detail) = if !err_snippet.is_empty() {
        (
            format!(
                "Agent crashed {consecutive}x: {}",
                snippet_first_line(&err_snippet)
            ),
            format!(
                "The last {consecutive} runs ended with outcome=crashed. Full last \
                 error:\n\n{err_snippet}"
            ),
        )
    } else {
        (
            format!("Agent crashed {consecutive}x (no error recorded)"),
            format!(
                "The last {consecutive} runs ended with outcome=crashed but no error \
                 text was captured. Check the worker log for more."
            ),
        )
    };
    let mut d = base("repeated_crashes", severity, title, detail);
    d.actions = actions;
    d.first_seen_at = input.now;
    d.last_seen_at = input.now;
    d.count = consecutive;
    d.data = json!({
        "consecutive_crashes": consecutive,
        "last_error": last_err,
    });
    Some(d)
}

fn rule_block_unblock_cycling(input: &DiagInput<'_>) -> Option<Diagnostic> {
    let cfg = input.config;
    let threshold = positive_int(cfg.block_cycle_threshold, 3);
    let window_seconds = cfg.block_cycle_window_seconds;
    let cycle_cutoff = input.now.saturating_sub(window_seconds);
    let mut cycles: i64 = 0;
    let mut seen_unblock_since_last_cycle = false;
    let mut initial_blocked_ts: i64 = 0;
    let mut last_cycle_blocked_ts: i64 = 0;
    for ev in input.events {
        let ts = ev.created_at;
        if ts < cycle_cutoff {
            continue;
        }
        match ev.kind.as_str() {
            "blocked" => {
                if initial_blocked_ts == 0 {
                    initial_blocked_ts = ts;
                }
                if seen_unblock_since_last_cycle {
                    cycles += 1;
                    last_cycle_blocked_ts = ts;
                    seen_unblock_since_last_cycle = false;
                }
            }
            "unblocked" => {
                seen_unblock_since_last_cycle = true;
            }
            _ => {}
        }
    }
    if cycles < threshold {
        return None;
    }
    let mut actions: Vec<DiagnosticAction> = Vec::new();
    if !input.task.id.is_empty() {
        let cmd = format!("hermes kanban events {}", input.task.id);
        actions.push(cli_hint(format!("Check block reasons: {cmd}"), cmd, true));
    }
    let mut d = base(
        "block_unblock_cycling",
        "warning",
        format!(
            "Task block→unblock cycled {cycles}x in {}h",
            window_seconds / 3600
        ),
        format!(
            "This task has been blocked {cycles} times after being unblocked, suggesting \
             the unblock is not addressing the root cause and the worker keeps hitting \
             the same wall. Review the block reasons in the event history; a different \
             intervention (reassign, change scope, archive) may be needed."
        ),
    );
    d.actions = actions;
    d.first_seen_at = if initial_blocked_ts != 0 {
        initial_blocked_ts
    } else {
        input.now
    };
    d.last_seen_at = if last_cycle_blocked_ts != 0 {
        last_cycle_blocked_ts
    } else {
        input.now
    };
    d.count = cycles;
    d.data = json!({
        "cycles": cycles,
        "window_seconds": window_seconds,
    });
    Some(d)
}

/// Event-driven rules in Python `_RULES` relative order.
pub fn event_issues(input: &DiagInput<'_>) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    for rule in [
        rule_hallucinated_cards as fn(&DiagInput<'_>) -> Option<Diagnostic>,
        rule_triage_aux_unavailable,
        rule_prose_phantom_refs,
        rule_block_unblock_cycling,
    ] {
        if let Some(d) = rule(input) {
            out.push(d);
        }
    }
    out
}

/// Failure-streak rules in Python `_RULES` relative order.
pub fn failure_issues(input: &DiagInput<'_>) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    for rule in [
        rule_repeated_failures as fn(&DiagInput<'_>) -> Option<Diagnostic>,
        rule_repeated_crashes,
    ] {
        if let Some(d) = rule(input) {
            out.push(d);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::{DiagConfig, compute_task_diagnostics};
    use crate::types::Task;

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

    fn evp(id: i64, kind: &str, ts: i64, payload: &str) -> TaskEvent {
        TaskEvent {
            payload: Some(payload.to_string()),
            ..ev(id, kind, ts)
        }
    }

    fn runrec(id: i64, outcome: &str, error: Option<&str>) -> TaskRun {
        TaskRun {
            id,
            task_id: "t_task1".to_string(),
            profile: None,
            step_key: None,
            status: "ended".to_string(),
            claim_lock: None,
            claim_expires: None,
            worker_pid: None,
            worker_started_at: None,
            max_runtime_seconds: None,
            last_heartbeat_at: None,
            started_at: NOW - 5000,
            ended_at: None,
            outcome: Some(outcome.to_string()),
            summary: None,
            metadata: None,
            error: error.map(str::to_string),
        }
    }

    fn diags(
        task: &Task,
        events: &[TaskEvent],
        runs: &[TaskRun],
        cfg: &DiagConfig,
    ) -> Vec<Diagnostic> {
        compute_task_diagnostics(&DiagInput {
            task,
            events,
            runs,
            parents: &[],
            children: &[],
            now: NOW,
            local_host_prefix: "host",
            live_worker: false,
            config: cfg,
        })
    }

    fn find<'a>(diags: &'a [Diagnostic], kind: &str) -> Option<&'a Diagnostic> {
        diags.iter().find(|d| d.kind == kind)
    }
    #[test]
    fn diagnostic_issue_clearing_and_order() {
        let cfg = DiagConfig::default();
        // Phantom ids dedup in arrival order; later clean completion clears.
        let t = task(TaskStatus::Todo);
        let hits = [
            evp(
                1,
                "completion_blocked_hallucination",
                NOW - 3000,
                r#"{"phantom_cards":["t_aaa","t_bbb"]}"#,
            ),
            evp(
                2,
                "completion_blocked_hallucination",
                NOW - 2000,
                r#"{"phantom_cards":["t_bbb","t_ccc"]}"#,
            ),
            evp(
                3,
                "suspected_hallucinated_references",
                NOW - 1500,
                r#"{"phantom_refs":["t_x","t_x","t_y"]}"#,
            ),
        ];
        let out = diags(&t, &hits, &[], &cfg);
        let h = find(&out, "hallucinated_cards").expect("hallucinated");
        assert_eq!(h.severity, "error");
        assert_eq!(h.count, 2);
        assert_eq!(h.first_seen_at, NOW - 3000);
        assert_eq!(h.last_seen_at, NOW - 2000);
        assert_eq!(h.data["phantom_ids"], json!(["t_aaa", "t_bbb", "t_ccc"]));
        assert_eq!(h.actions[0].kind, "comment");
        let p = find(&out, "prose_phantom_refs").expect("prose");
        assert_eq!(p.severity, "warning");
        assert_eq!(p.count, 1);
        assert_eq!(p.data["phantom_refs"], json!(["t_x", "t_y"]));
        // Malformed payload parses as {}: hit counts, no ids survive.
        let bad = [evp(
            1,
            "completion_blocked_hallucination",
            NOW - 100,
            "{not json",
        )];
        let out = diags(&t, &bad, &[], &cfg);
        let h = find(&out, "hallucinated_cards").expect("malformed hit");
        assert_eq!(h.data["phantom_ids"], json!([]));
        // Later clean completion (and edit) clears the active hits.
        let mut cleared: Vec<TaskEvent> = hits.to_vec();
        cleared.push(ev(4, "completed", NOW - 1000));
        let out = diags(&t, &cleared, &[], &cfg);
        assert!(find(&out, "hallucinated_cards").is_none());
        assert!(find(&out, "prose_phantom_refs").is_none());
        let edited = [
            evp(
                1,
                "completion_blocked_hallucination",
                NOW - 200,
                r#"{"phantom_cards":["t_aaa"]}"#,
            ),
            ev(2, "edited", NOW - 100),
        ];
        assert!(find(&diags(&t, &edited, &[], &cfg), "hallucinated_cards").is_none());

        // Repeated failures: threshold, mixed-outcome labels, redacted excerpt.
        let mut ft = task(TaskStatus::Blocked);
        ft.consecutive_failures = 2;
        ft.last_failure_error = Some("API_KEY=supersecret123 boom\nsecond line".to_string());
        let runs = [
            runrec(1, "spawn_failed", Some("spawn err")),
            runrec(2, "crashed", Some("crash err")),
        ];
        let out = diags(&ft, &[], &runs, &cfg);
        let f = find(&out, "repeated_failures").expect("failures at threshold");
        assert_eq!(f.severity, "error");
        assert_eq!(f.count, 2);
        assert!(
            f.title
                .starts_with("Agent crash x2: API_KEY=[REDACTED] boom"),
            "{}",
            f.title
        );
        assert!(!f.title.contains("supersecret123"), "{}", f.title);
        assert!(!f.detail.contains("supersecret123"), "{}", f.detail);
        assert!(!f.data.to_string().contains("supersecret123"), "{}", f.data);
        assert_eq!(f.data["consecutive_failures"], 2);
        assert_eq!(f.data["most_recent_outcome"], "crashed");
        assert_eq!(f.data["failure_threshold"], 2);
        assert_eq!(f.data["failure_limit"], 2);
        assert_eq!(f.actions[0].kind, "cli_hint");
        // Newest outcome wins the label: timeout, then spawn (doctor hint).
        let runs_to = [runrec(1, "crashed", None), runrec(2, "timed_out", None)];
        let out = diags(&ft, &[], &runs_to, &cfg);
        let f = find(&out, "repeated_failures").expect("timeout label");
        assert!(f.title.starts_with("Agent timeout x2"), "{}", f.title);
        let runs_spawn = [
            runrec(1, "timed_out", None),
            runrec(2, "spawn_failed", None),
        ];
        let out = diags(&ft, &[], &runs_spawn, &cfg);
        let f = find(&out, "repeated_failures").expect("spawn label");
        assert!(f.title.starts_with("Agent spawn x2"), "{}", f.title);
        assert_eq!(f.actions[0].kind, "cli_hint");
        assert_eq!(f.actions[0].payload["command"], "hermes -p worker doctor");
        assert!(f.actions[0].suggested);
        // 2x threshold escalates to critical; below threshold and running exempt.
        ft.consecutive_failures = 4;
        let out = diags(&ft, &[], &runs, &cfg);
        assert_eq!(
            find(&out, "repeated_failures").expect("critical").severity,
            "critical"
        );
        ft.consecutive_failures = 1;
        assert!(find(&diags(&ft, &[], &runs, &cfg), "repeated_failures").is_none());
        ft.consecutive_failures = 4;
        ft.status = TaskStatus::Running;
        let out = diags(&ft, &[], &runs, &cfg);
        assert!(find(&out, "repeated_failures").is_none());
        assert!(find(&out, "repeated_crashes").is_none());

        // Terminal provider trip fires below threshold; a later unblock
        // (or a malformed payload) clears the terminal verdict.
        let mut tt = task(TaskStatus::Blocked);
        tt.consecutive_failures = 1;
        tt.last_failure_error = Some("401 invalid key".to_string());
        let term = [evp(
            1,
            "gave_up",
            NOW - 500,
            r#"{"terminal_provider":true}"#,
        )];
        let out = diags(&tt, &term, &[], &cfg);
        let f = find(&out, "repeated_failures").expect("terminal trip");
        assert_eq!(f.severity, "error");
        assert_eq!(f.count, 1);
        assert_eq!(
            f.title,
            "Provider rejected this profile's credential or model — blocked after one attempt"
        );
        assert!(f.detail.contains("2-attempt"), "{}", f.detail);
        assert_eq!(f.data["consecutive_failures"], 1);
        let term_cleared = [
            evp(1, "gave_up", NOW - 500, r#"{"terminal_provider":true}"#),
            ev(2, "unblocked", NOW - 400),
        ];
        assert!(find(&diags(&tt, &term_cleared, &[], &cfg), "repeated_failures").is_none());
        let term_bad = [evp(1, "gave_up", NOW - 500, "{oops")];
        assert!(find(&diags(&tt, &term_bad, &[], &cfg), "repeated_failures").is_none());

        // Block/unblock cycling inside the window; outside does not count.
        let bt = task(TaskStatus::Blocked);
        let cyc = [
            ev(1, "blocked", NOW - 70_000),
            ev(2, "unblocked", NOW - 69_000),
            ev(3, "blocked", NOW - 68_000),
            ev(4, "unblocked", NOW - 67_000),
            ev(5, "blocked", NOW - 66_000),
            ev(6, "unblocked", NOW - 65_000),
            ev(7, "blocked", NOW - 64_000),
        ];
        let out = diags(&bt, &cyc, &[], &cfg);
        let b = find(&out, "block_unblock_cycling").expect("cycling");
        assert_eq!(b.severity, "warning");
        assert_eq!(b.count, 3);
        assert_eq!(b.data["cycles"], 3);
        assert_eq!(b.data["window_seconds"], 86_400);
        assert!(b.title.contains("cycled 3x in 24h"), "{}", b.title);
        assert_eq!(b.actions[0].kind, "cli_hint");
        assert!(
            b.actions[0].payload["command"]
                .as_str()
                .is_some_and(|c| c.contains("hermes kanban events"))
        );
        let two = [
            ev(1, "blocked", NOW - 70_000),
            ev(2, "unblocked", NOW - 69_000),
            ev(3, "blocked", NOW - 68_000),
            ev(4, "unblocked", NOW - 67_000),
            ev(5, "blocked", NOW - 66_000),
        ];
        assert!(find(&diags(&bt, &two, &[], &cfg), "block_unblock_cycling").is_none());
        let old = [
            ev(1, "blocked", NOW - 200_000),
            ev(2, "unblocked", NOW - 199_000),
            ev(3, "blocked", NOW - 198_000),
            ev(4, "unblocked", NOW - 197_000),
            ev(5, "blocked", NOW - 196_000),
        ];
        assert!(find(&diags(&bt, &old, &[], &cfg), "block_unblock_cycling").is_none());

        // Triage with no usable aux model; silent with a main model or
        // with no runtime-config context.
        let tri = task(TaskStatus::Triage);
        let tcfg = DiagConfig {
            has_runtime_config: true,
            ..DiagConfig::default()
        };
        let out = diags(&tri, &[], &[], &tcfg);
        let tr = find(&out, "triage_aux_unavailable").expect("triage");
        assert_eq!(tr.severity, "warning");
        assert_eq!(tr.title, "Triage decomposer has no usable model");
        assert_eq!(tr.data["task_id"], "t_task1");
        assert_eq!(tr.data["auto_decompose"], true);
        assert_eq!(tr.data["primary_slot"], "auxiliary.kanban_decomposer");
        assert_eq!(tr.data["main_model_visible"], false);
        assert_eq!(tr.actions[0].kind, "cli_hint");
        assert!(tr.actions[0].suggested);
        assert_eq!(
            tr.actions[0].payload["command"],
            "hermes config set auxiliary.kanban_decomposer.provider auto"
        );
        assert_eq!(tr.actions.len(), 2);
        let mcfg = DiagConfig {
            has_runtime_config: true,
            main_model_visible: true,
            ..DiagConfig::default()
        };
        assert!(find(&diags(&tri, &[], &[], &mcfg), "triage_aux_unavailable").is_none());
        assert!(find(&diags(&tri, &[], &[], &cfg), "triage_aux_unavailable").is_none());
        let scfg = DiagConfig {
            has_runtime_config: true,
            auto_decompose: false,
            ..DiagConfig::default()
        };
        let out = diags(&tri, &[], &[], &scfg);
        let tr = find(&out, "triage_aux_unavailable").expect("specifier");
        assert_eq!(tr.title, "Triage specifier has no usable model");
        assert_eq!(tr.data["primary_slot"], "auxiliary.triage_specifier");
        assert_eq!(tr.data["auto_decompose"], false);
        assert!(tr.actions.iter().any(|a| {
            a.payload["command"]
                .as_str()
                .is_some_and(|c| c.contains("hermes kanban specify"))
        }));

        // Final order: severity desc, last_seen desc, _RULES tie-break
        // (prose before block cycling at equal last_seen).
        let mut ot = task(TaskStatus::Blocked);
        ot.consecutive_failures = 4;
        ot.last_failure_error = Some("boom".to_string());
        let ordered = [
            ev(1, "blocked", NOW - 70_000),
            ev(2, "unblocked", NOW - 69_000),
            ev(3, "blocked", NOW - 68_000),
            ev(4, "unblocked", NOW - 67_000),
            ev(5, "blocked", NOW - 66_000),
            ev(6, "unblocked", NOW - 65_000),
            ev(7, "blocked", NOW - 64_000),
            evp(
                8,
                "suspected_hallucinated_references",
                NOW - 64_000,
                r#"{"phantom_refs":["t_p"]}"#,
            ),
            evp(
                9,
                "completion_blocked_hallucination",
                NOW - 60_000,
                r#"{"phantom_cards":["t_a"]}"#,
            ),
        ];
        let out = diags(&ot, &ordered, &[], &cfg);
        let kinds: Vec<&str> = out.iter().map(|d| d.kind.as_str()).collect();
        assert_eq!(
            kinds,
            [
                "repeated_failures",
                "hallucinated_cards",
                "prose_phantom_refs",
                "block_unblock_cycling"
            ]
        );

        // repeated_crashes positive path: trailing crashed streak at
        // the crash threshold, suppression off (failures below the raw
        // threshold), error redacted in title and data.
        let mut ct = task(TaskStatus::Blocked);
        ct.consecutive_failures = 1;
        let crash_runs = [
            runrec(11, "crashed", Some("segfault API_KEY=supersecret999")),
            runrec(10, "crashed", Some("segfault API_KEY=supersecret999")),
            runrec(9, "completed", None),
        ];
        let out = diags(&ct, &[], &crash_runs, &cfg);
        let cr = find(&out, "repeated_crashes").expect("repeated_crashes fires");
        assert_eq!(cr.severity, "error");
        assert_eq!(cr.count, 2);
        assert!(
            cr.title.starts_with("Agent crashed 2x: segfault"),
            "{}",
            cr.title
        );
        assert!(!cr.title.contains("supersecret999"), "{}", cr.title);
        assert_eq!(cr.data["consecutive_crashes"], 2);
        assert!(
            !cr.data["last_error"]
                .as_str()
                .unwrap_or("")
                .contains("supersecret999")
        );

        // Suppression: at/above the raw failure threshold the unified
        // repeated_failures rule owns the card and crashes stay silent.
        let mut cs = task(TaskStatus::Blocked);
        cs.consecutive_failures = 2;
        let out = diags(&cs, &[], &crash_runs, &cfg);
        assert!(find(&out, "repeated_crashes").is_none());

        // Presence-based threshold derivation (Python
        // `_failure_threshold` + `compute_task_diagnostics`): an
        // explicit primary 0 wins over the spawn alias and
        // positive_ints to 3; the alias applies when primary is unset;
        // failure_limit derives the threshold when neither is set.
        let mut vt = task(TaskStatus::Blocked);
        vt.consecutive_failures = 3;
        let vcfg = DiagConfig {
            failure_threshold: Some(0),
            spawn_failure_threshold: Some(7),
            ..Default::default()
        };
        let out = diags(&vt, &[], &[], &vcfg);
        let f = find(&out, "repeated_failures").expect("fires at positive_int(0, 3)");
        assert_eq!(f.data["failure_threshold"], 3);

        let mut vt7 = task(TaskStatus::Blocked);
        vt7.consecutive_failures = 7;
        let vcfg7 = DiagConfig {
            failure_threshold: None,
            spawn_failure_threshold: Some(7),
            ..Default::default()
        };
        let out = diags(&vt7, &[], &[], &vcfg7);
        let f = find(&out, "repeated_failures").expect("spawn alias threshold 7");
        assert_eq!(f.data["failure_threshold"], 7);

        let mut vt5 = task(TaskStatus::Blocked);
        vt5.consecutive_failures = 5;
        let vcfg5 = DiagConfig {
            failure_threshold: None,
            spawn_failure_threshold: None,
            failure_limit: 5,
            ..Default::default()
        };
        let out = diags(&vt5, &[], &[], &vcfg5);
        let f = find(&out, "repeated_failures").expect("failure_limit-derived threshold 5");
        assert_eq!(f.data["failure_threshold"], 5);
        assert_eq!(f.data["failure_limit"], 5);
    }

    #[test]
    fn redact_failure_excerpt_handles_hostile_shapes() {
        // U+212A KELVIN SIGN lowercases to 1-byte 'k': byte offsets
        // from a lowercased copy must never slice the original (the
        // previous implementation panicked here, aborting every rule).
        let out = redact_failure_excerpt("\u{212a} bearer supersecret1");
        assert!(!out.contains("supersecret1"), "{out}");
        assert!(out.contains("[REDACTED]"), "{out}");
        // Every assignment is examined, not just the first separator.
        let out = redact_failure_excerpt("API_KEY=aaa TOKEN=bbb");
        assert!(!out.contains("aaa"), "{out}");
        assert!(!out.contains("bbb"), "{out}");
        let out = redact_failure_excerpt("a=b PASSWORD=hunter2");
        assert!(!out.contains("hunter2"), "{out}");
        // Hyphenated keys match after '-'/'_' normalization.
        let out = redact_failure_excerpt("api-key: supersecret");
        assert!(!out.contains("supersecret"), "{out}");
        // Short sk- tokens redact at a token boundary; in-word
        // matches are ordinary text.
        let out = redact_failure_excerpt("key sk-live1 done");
        assert!(!out.contains("sk-live1"), "{out}");
        let out = redact_failure_excerpt("disk-space ok");
        assert_eq!(out, "disk-space ok");
    }
}
