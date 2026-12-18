//! Kanban dashboard wire projections: the JSON the upstream Python
//! kanban plugin sends for a task card (`_task_dict` with `task_age`),
//! a run (`Run.from_row`), an event (`Event.from_row`) and an
//! attachment (`_attachment_dict`).
//!
//! Every key is written by name rather than through the kernel
//! types' serde derives: those serialize Rust variant names
//! (`"Done"`, `"NeedsInput"`) and carry Rust-only columns, while the
//! dashboard speaks the stored Python strings (`"done"`,
//! `"needs_input"`) and the Python key set. Stored JSON text
//! (`task_runs.metadata`, `task_events.payload`) is decoded here; a
//! value that does not decode becomes `null`, never an error, so one
//! malformed row written by an outside process cannot break a board.

use hermes_kanban::{CardFacts, TaskAttachment, TaskEvent, TaskRun};
use serde_json::{Map, Value, json};

/// Characters of the latest run summary a card carries (Python
/// slices `summary[:200]`, which counts Unicode code points).
pub const CARD_SUMMARY_CHARS: usize = 200;

/// One task card. `now` is epoch seconds for the `age` block;
/// `preview` adds the board-only roll-ups (`link_counts`,
/// `comment_count`, `progress`).
///
/// Keys are the Python `Task` fields: the kernel [`hermes_kanban::Task`]
/// without the Rust-only `pr_url` / `pr_expected_head_sha` and the
/// internal `worker_started_at`, plus `workflow_template_id`,
/// `current_step_key`, `latest_summary` and `current_run_started_at`.
pub fn task_json(card: &CardFacts, now: i64, preview: bool) -> Value {
    let task = &card.task;
    let mut object = Map::new();
    let mut put = |key: &str, value: Value| {
        object.insert(key.to_string(), value);
    };
    put("id", json!(task.id));
    put("title", json!(task.title));
    put("body", json!(task.body));
    put("assignee", json!(task.assignee));
    put("status", json!(task.status.as_str()));
    put("priority", json!(task.priority));
    put("created_by", json!(task.created_by));
    put("created_at", json!(task.created_at));
    put("started_at", json!(task.started_at));
    put("completed_at", json!(task.completed_at));
    put("workspace_kind", json!(task.workspace_kind));
    put("workspace_path", json!(task.workspace_path));
    put("branch_name", json!(task.branch_name));
    put("project_id", json!(task.project_id));
    put("claim_lock", json!(task.claim_lock));
    put("claim_expires", json!(task.claim_expires));
    put("tenant", json!(task.tenant));
    put("result", json!(task.result));
    put("idempotency_key", json!(task.idempotency_key));
    put("consecutive_failures", json!(task.consecutive_failures));
    put("worker_pid", json!(task.worker_pid));
    put("last_failure_error", json!(task.last_failure_error));
    put("max_runtime_seconds", json!(task.max_runtime_seconds));
    put("last_heartbeat_at", json!(task.last_heartbeat_at));
    put("current_run_id", json!(task.current_run_id));
    put("workflow_template_id", json!(card.workflow_template_id));
    put("current_step_key", json!(card.current_step_key));
    put("skills", json!(task.skills));
    put("model_override", json!(task.model_override));
    put("provider_override", json!(task.provider_override));
    put("reasoning_effort", json!(task.reasoning_effort));
    put("max_retries", json!(task.max_retries));
    put("goal_mode", json!(task.goal_mode));
    put("goal_max_turns", json!(task.goal_max_turns));
    put("session_id", json!(task.session_id));
    put(
        "block_kind",
        json!(task.block_kind.map(|kind| kind.as_str())),
    );
    put("block_recurrences", json!(task.block_recurrences));
    put("completion_contract", json!(task.completion_contract));
    put("scheduled_until", json!(task.scheduled_until));
    put(
        "latest_summary",
        json!(card_summary(card.summary.as_deref())),
    );
    put("current_run_started_at", json!(card.current_run_started_at));
    put(
        "age",
        json!({
            "created_age_seconds": now - task.created_at,
            "started_age_seconds": task.started_at.map(|started| now - started),
            "time_to_complete_seconds": task
                .completed_at
                .map(|completed| completed - task.started_at.unwrap_or(task.created_at)),
        }),
    );
    if preview {
        put(
            "link_counts",
            json!({ "parents": card.parents, "children": card.children }),
        );
        put("comment_count", json!(card.comments));
        put(
            "progress",
            if card.children > 0 {
                json!({ "done": card.children_done, "total": card.children })
            } else {
                Value::Null
            },
        );
    }
    Value::Object(object)
}

/// The first [`CARD_SUMMARY_CHARS`] characters of a summary; an
/// absent or empty summary is `None`.
fn card_summary(summary: Option<&str>) -> Option<String> {
    summary
        .filter(|text| !text.is_empty())
        .map(|text| text.chars().take(CARD_SUMMARY_CHARS).collect())
}

/// One run. `metadata` is decoded to a JSON object; anything else
/// (absent, malformed, or a non-object value) is `null`.
/// `worker_started_at` is internal and not sent.
pub fn run_json(run: &TaskRun) -> Value {
    let metadata = run
        .metadata
        .as_deref()
        .and_then(|text| serde_json::from_str::<Value>(text).ok())
        .filter(Value::is_object)
        .unwrap_or(Value::Null);
    json!({
        "id": run.id,
        "task_id": run.task_id,
        "profile": run.profile,
        "step_key": run.step_key,
        "status": run.status,
        "claim_lock": run.claim_lock,
        "claim_expires": run.claim_expires,
        "worker_pid": run.worker_pid,
        "max_runtime_seconds": run.max_runtime_seconds,
        "last_heartbeat_at": run.last_heartbeat_at,
        "started_at": run.started_at,
        "ended_at": run.ended_at,
        "outcome": run.outcome,
        "summary": run.summary,
        "metadata": metadata,
        "error": run.error,
    })
}

/// One audit event. `payload` is decoded to any JSON value; absent
/// or malformed text is `null`.
pub fn event_json(event: &TaskEvent) -> Value {
    let payload = event
        .payload
        .as_deref()
        .and_then(|text| serde_json::from_str::<Value>(text).ok())
        .unwrap_or(Value::Null);
    json!({
        "id": event.id,
        "task_id": event.task_id,
        "run_id": event.run_id,
        "kind": event.kind,
        "payload": payload,
        "created_at": event.created_at,
    })
}

/// One attachment's metadata. The stored `size` column is the byte
/// size (`size_bytes` upstream) and is sent as `size`.
pub fn attachment_json(attachment: &TaskAttachment) -> Value {
    json!({
        "id": attachment.id,
        "task_id": attachment.task_id,
        "filename": attachment.filename,
        "content_type": attachment.content_type,
        "size": attachment.size,
        "uploaded_by": attachment.uploaded_by,
        "stored_path": attachment.stored_path,
        "created_at": attachment.created_at,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_kanban::{
        BlockKind, CardFacts, Task, TaskAttachment, TaskEvent, TaskRun, TaskStatus,
    };
    use serde_json::json;

    fn task() -> Task {
        Task {
            id: "t_0000beef".into(),
            title: "Ship the board".into(),
            body: Some("body".into()),
            assignee: Some("worker".into()),
            status: TaskStatus::Done,
            priority: 3,
            created_by: Some("michel".into()),
            created_at: 1_000,
            started_at: Some(1_100),
            completed_at: Some(1_400),
            workspace_kind: "scratch".into(),
            workspace_path: None,
            branch_name: None,
            project_id: None,
            claim_lock: None,
            claim_expires: None,
            tenant: Some("acme".into()),
            result: Some("ok".into()),
            idempotency_key: None,
            consecutive_failures: 0,
            worker_pid: Some(42),
            worker_started_at: Some(1_100),
            last_failure_error: None,
            max_runtime_seconds: None,
            last_heartbeat_at: None,
            current_run_id: Some(7),
            skills: Some(vec!["rust".into()]),
            model_override: None,
            provider_override: None,
            reasoning_effort: None,
            max_retries: None,
            goal_mode: true,
            goal_max_turns: Some(4),
            session_id: None,
            block_kind: Some(BlockKind::NeedsInput),
            block_recurrences: 1,
            completion_contract: None,
            scheduled_until: None,
            pr_url: Some("https://github.com/o/r/pull/1".into()),
            pr_expected_head_sha: Some("a".repeat(40)),
        }
    }

    fn card(summary: Option<String>) -> CardFacts {
        CardFacts {
            task: task(),
            workflow_template_id: Some("wf-review".into()),
            current_step_key: Some("draft".into()),
            summary,
            current_run_started_at: Some(1_350),
            parents: 2,
            children: 3,
            children_done: 1,
            comments: 5,
        }
    }

    #[test]
    fn python_card_wire() {
        // 201 multibyte characters: 'é' is two bytes, '🦀' four.
        let summary: String = "é".repeat(199) + "🦀🦀";
        assert_eq!(summary.chars().count(), 201);
        let value = task_json(&card(Some(summary)), 2_000, false);
        let object = value.as_object().expect("object");
        let latest = object["latest_summary"].as_str().expect("summary");
        assert_eq!(latest.chars().count(), 200);
        assert!(latest.ends_with("é🦀"));
        for dropped in ["worker_started_at", "pr_url", "pr_expected_head_sha"] {
            assert!(
                !object.contains_key(dropped),
                "{dropped} must not be on the wire"
            );
        }
        for preview_only in ["link_counts", "comment_count", "progress"] {
            assert!(
                !object.contains_key(preview_only),
                "{preview_only} is preview-only"
            );
        }
        assert_eq!(object["status"], "done");
        assert_eq!(object["block_kind"], "needs_input");
        assert_eq!(object["goal_mode"], true);
        assert_eq!(object["skills"], json!(["rust"]));
        assert_eq!(object["worker_pid"], 42);
        assert_eq!(object["workflow_template_id"], "wf-review");
        assert_eq!(object["current_step_key"], "draft");
        assert_eq!(object["current_run_started_at"], 1_350);
        assert_eq!(
            object["age"],
            json!({
                "created_age_seconds": 1_000,
                "started_age_seconds": 900,
                "time_to_complete_seconds": 300,
            })
        );

        let preview = task_json(&card(Some(String::new())), 2_000, true);
        assert_eq!(preview["latest_summary"], Value::Null);
        assert_eq!(preview["link_counts"], json!({"parents": 2, "children": 3}));
        assert_eq!(preview["comment_count"], 5);
        assert_eq!(preview["progress"], json!({"done": 1, "total": 3}));

        let mut unstarted = card(None);
        unstarted.task.started_at = None;
        unstarted.task.completed_at = Some(1_250);
        unstarted.children = 0;
        unstarted.children_done = 0;
        let leaf = task_json(&unstarted, 2_000, true);
        assert_eq!(leaf["latest_summary"], Value::Null);
        assert_eq!(leaf["progress"], Value::Null);
        assert_eq!(leaf["age"]["started_age_seconds"], Value::Null);
        assert_eq!(leaf["age"]["time_to_complete_seconds"], 250);
        unstarted.task.completed_at = None;
        let open = task_json(&unstarted, 2_000, false);
        assert_eq!(open["age"]["time_to_complete_seconds"], Value::Null);

        let mut run = TaskRun {
            id: 7,
            task_id: "t_0000beef".into(),
            profile: Some("worker".into()),
            step_key: Some("draft".into()),
            status: "done".into(),
            claim_lock: None,
            claim_expires: None,
            worker_pid: Some(42),
            worker_started_at: Some(1_350),
            max_runtime_seconds: None,
            last_heartbeat_at: Some(1_390),
            started_at: 1_350,
            ended_at: Some(1_400),
            outcome: Some("completed".into()),
            summary: Some("shipped".into()),
            metadata: Some(r#"{"changed_files":["a.rs"],"tests":3}"#.into()),
            error: None,
        };
        let run_value = run_json(&run);
        assert!(
            !run_value
                .as_object()
                .expect("run")
                .contains_key("worker_started_at")
        );
        assert_eq!(
            run_value["metadata"],
            json!({"changed_files": ["a.rs"], "tests": 3})
        );
        assert_eq!(run_value["outcome"], "completed");
        assert_eq!(run_value["ended_at"], 1_400);
        run.metadata = Some("{not json".into());
        assert_eq!(run_json(&run)["metadata"], Value::Null);
        run.metadata = Some("[1,2]".into());
        assert_eq!(run_json(&run)["metadata"], Value::Null);

        let mut event = TaskEvent {
            id: 11,
            task_id: "t_0000beef".into(),
            run_id: Some(7),
            kind: "completed".into(),
            payload: Some("{\"summary\": tru".into()),
            created_at: 1_400,
        };
        assert_eq!(
            event_json(&event),
            json!({
                "id": 11,
                "task_id": "t_0000beef",
                "run_id": 7,
                "kind": "completed",
                "payload": null,
                "created_at": 1_400,
            })
        );
        event.payload = Some(r#"{"summary":"shipped"}"#.into());
        event.run_id = None;
        let decoded = event_json(&event);
        assert_eq!(decoded["payload"], json!({"summary": "shipped"}));
        assert_eq!(decoded["run_id"], Value::Null);

        let attachment = TaskAttachment {
            id: 3,
            task_id: "t_0000beef".into(),
            filename: "log.txt".into(),
            stored_path: "/boards/default/attachments/t_0000beef/log.txt".into(),
            content_type: Some("text/plain".into()),
            size: 512,
            uploaded_by: None,
            created_at: 1_420,
        };
        assert_eq!(
            attachment_json(&attachment),
            json!({
                "id": 3,
                "task_id": "t_0000beef",
                "filename": "log.txt",
                "content_type": "text/plain",
                "size": 512,
                "uploaded_by": null,
                "stored_path": "/boards/default/attachments/t_0000beef/log.txt",
                "created_at": 1_420,
            })
        );
    }
}
