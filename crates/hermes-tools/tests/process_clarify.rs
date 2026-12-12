//! Wave-11 W5 tests: `terminal(background=true)` +
//! `process_manage` against real subprocesses, and `clarify`
//! through scripted / headless prompt surfaces. All state is
//! registry-local with TempDir cwds; no profile databases.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use hermes_contracts::{ToolCall, ToolRegistry};
use hermes_tools::{ClarifyPrompt, ClarifyQuestion, ClarifyReply, HermesToolRegistry};
use serde_json::{Map, Value, json};
use tempfile::TempDir;

fn call(name: &str, arguments: Value) -> ToolCall {
    ToolCall {
        name: name.to_string(),
        arguments,
    }
}

/// The payload object inside the registry envelope.
fn content(out: &Value) -> Value {
    out["content"].clone()
}

#[tokio::test]
async fn background_echo_roundtrip_poll_log_wait() {
    let dir = TempDir::new().unwrap();
    let registry = HermesToolRegistry::with_base_dir(dir.path());
    registry.register_terminal().unwrap();

    let started = registry
        .dispatch(call(
            "terminal",
            json!({"command": "echo hello-bg", "background": true}),
        ))
        .await
        .unwrap();
    assert_eq!(started["is_error"], json!(false), "{started}");
    let started = content(&started);
    assert_eq!(started["status"], json!("running"), "{started}");
    assert_eq!(started["background"], json!(true), "{started}");
    let session_id = started["session_id"].as_str().unwrap().to_string();
    assert!(session_id.starts_with("proc_"), "{session_id}");
    assert!(started["pid"].as_u64().unwrap() > 0, "{started}");

    // Prefix addressing works (upstream: any unique prefix).
    let prefix = session_id.trim_start_matches("proc_")[..4].to_string();
    let waited = registry
        .dispatch(call(
            "process_manage",
            json!({"action": "wait", "session_id": prefix, "timeout": 10}),
        ))
        .await
        .unwrap();
    let waited = content(&waited);
    assert_eq!(waited["status"], json!("exited"), "{waited}");
    assert_eq!(waited["session_id"], json!(session_id), "{waited}");
    assert_eq!(waited["exit_code"], json!(0), "{waited}");
    assert!(
        waited["output"].as_str().unwrap().contains("hello-bg"),
        "{waited}"
    );

    // Poll after exit reports exited (reaped), never running.
    let polled = registry
        .dispatch(call(
            "process_manage",
            json!({"action": "poll", "session_id": session_id}),
        ))
        .await
        .unwrap();
    let polled = content(&polled);
    assert_eq!(polled["status"], json!("exited"), "{polled}");
    assert_eq!(polled["exit_code"], json!(0), "{polled}");

    let logged = registry
        .dispatch(call(
            "process_manage",
            json!({"action": "log", "session_id": session_id, "offset": 0, "limit": 10}),
        ))
        .await
        .unwrap();
    let logged = content(&logged);
    assert_eq!(logged["status"], json!("exited"), "{logged}");
    assert_eq!(logged["output"], json!("hello-bg"), "{logged}");
    assert_eq!(logged["total_lines"], json!(1), "{logged}");
}

#[tokio::test]
async fn background_sleep_wait_timeout_then_kill_reaps() {
    let dir = TempDir::new().unwrap();
    let registry = HermesToolRegistry::with_base_dir(dir.path());
    registry.register_terminal().unwrap();

    let started = registry
        .dispatch(call(
            "terminal",
            json!({"command": "sleep 30", "background": true}),
        ))
        .await
        .unwrap();
    let session_id = content(&started)["session_id"]
        .as_str()
        .unwrap()
        .to_string();

    let polled = registry
        .dispatch(call(
            "process_manage",
            json!({"action": "poll", "session_id": session_id}),
        ))
        .await
        .unwrap();
    assert_eq!(content(&polled)["status"], json!("running"), "{polled}");

    // Short wait window: honest timeout, process still running.
    let waited = registry
        .dispatch(call(
            "process_manage",
            json!({"action": "wait", "session_id": session_id, "timeout": 1}),
        ))
        .await
        .unwrap();
    let waited = content(&waited);
    assert_eq!(waited["status"], json!("timeout"), "{waited}");
    assert_eq!(waited["process_running"], json!(true), "{waited}");

    let listed = registry
        .dispatch(call("process_manage", json!({"action": "list"})))
        .await
        .unwrap();
    let processes = content(&listed)["processes"].as_array().unwrap().clone();
    assert_eq!(processes.len(), 1, "{listed}");
    assert_eq!(processes[0]["status"], json!("running"), "{listed}");

    let killed = registry
        .dispatch(call(
            "process_manage",
            json!({"action": "kill", "session_id": session_id}),
        ))
        .await
        .unwrap();
    let killed = content(&killed);
    assert_eq!(killed["status"], json!("killed"), "{killed}");
    assert!(killed["exit_code"].as_i64().is_some(), "{killed}");

    // After kill, poll must reap: exited, never running again.
    let polled = registry
        .dispatch(call(
            "process_manage",
            json!({"action": "poll", "session_id": session_id}),
        ))
        .await
        .unwrap();
    assert_eq!(content(&polled)["status"], json!("exited"), "{polled}");

    // Second kill reports already_exited with the real code.
    let again = registry
        .dispatch(call(
            "process_manage",
            json!({"action": "kill", "session_id": session_id}),
        ))
        .await
        .unwrap();
    assert_eq!(
        content(&again)["status"],
        json!("already_exited"),
        "{again}"
    );
}

#[tokio::test]
async fn background_cat_submit_close_roundtrip() {
    let dir = TempDir::new().unwrap();
    let registry = HermesToolRegistry::with_base_dir(dir.path());
    registry.register_terminal().unwrap();

    let started = registry
        .dispatch(call(
            "terminal",
            json!({"command": "cat", "background": true}),
        ))
        .await
        .unwrap();
    let session_id = content(&started)["session_id"]
        .as_str()
        .unwrap()
        .to_string();

    let submitted = registry
        .dispatch(call(
            "process_manage",
            json!({"action": "submit", "session_id": session_id, "data": "hello-stdin"}),
        ))
        .await
        .unwrap();
    assert_eq!(submitted["is_error"], json!(false), "{submitted}");

    // The echoed line lands in the rolling output.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    let mut seen = String::new();
    while std::time::Instant::now() < deadline {
        let logged = registry
            .dispatch(call(
                "process_manage",
                json!({"action": "log", "session_id": session_id}),
            ))
            .await
            .unwrap();
        seen = content(&logged)["output"]
            .as_str()
            .unwrap_or("")
            .to_string();
        if seen.contains("hello-stdin") {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(seen.contains("hello-stdin"), "log output: {seen}");

    let closed = registry
        .dispatch(call(
            "process_manage",
            json!({"action": "close", "session_id": session_id}),
        ))
        .await
        .unwrap();
    assert_eq!(closed["is_error"], json!(false), "{closed}");

    let waited = registry
        .dispatch(call(
            "process_manage",
            json!({"action": "wait", "session_id": session_id, "timeout": 10}),
        ))
        .await
        .unwrap();
    assert_eq!(content(&waited)["status"], json!("exited"), "{waited}");
}

#[tokio::test]
async fn process_manage_not_found_and_validation_errors() {
    let dir = TempDir::new().unwrap();
    let registry = HermesToolRegistry::with_base_dir(dir.path());
    registry.register_terminal().unwrap();

    let missing = registry
        .dispatch(call(
            "process_manage",
            json!({"action": "poll", "session_id": "proc_doesnotexist"}),
        ))
        .await
        .unwrap();
    // Error payloads hoist their keys to the envelope top level.
    let missing = &missing;
    assert_eq!(missing["status"], json!("not_found"), "{missing}");
    assert!(
        missing["error"]
            .as_str()
            .unwrap()
            .contains("No process with ID"),
        "{missing}"
    );

    let no_id = registry
        .dispatch(call("process_manage", json!({"action": "poll"})))
        .await
        .unwrap();
    assert_eq!(no_id["is_error"], json!(true), "{no_id}");
    assert!(
        no_id["error"]
            .as_str()
            .unwrap()
            .contains("session_id is required for poll"),
        "{no_id}"
    );

    let bad_action = registry
        .dispatch(call("process_manage", json!({"action": "handoff"})))
        .await
        .unwrap();
    assert_eq!(bad_action["is_error"], json!(true), "{bad_action}");
    assert!(
        bad_action["error"]
            .as_str()
            .unwrap()
            .contains("Unknown process action: handoff"),
        "{bad_action}"
    );

    // pty and notify refuse before anything starts (no fake run).
    for args in [
        json!({"command": "echo x", "background": true, "pty": true}),
        json!({"command": "echo x", "background": true, "notify_on_complete": true}),
    ] {
        let refused = registry.dispatch(call("terminal", args)).await.unwrap();
        assert_eq!(refused["is_error"], json!(true), "{refused}");
    }
    let listed = registry
        .dispatch(call("process_manage", json!({"action": "list"})))
        .await
        .unwrap();
    assert_eq!(
        content(&listed)["processes"].as_array().unwrap().len(),
        0,
        "{listed}"
    );
}

/// Scripted prompt returning a fixed reply.
struct FixedPrompt(ClarifyReply);

#[async_trait]
impl ClarifyPrompt for FixedPrompt {
    async fn ask(&self, _questions: &[ClarifyQuestion]) -> ClarifyReply {
        self.0.clone()
    }
}

/// Prompt that never answers in time (sleeps far past the
/// handler timeout).
struct SlowPrompt;

#[async_trait]
impl ClarifyPrompt for SlowPrompt {
    async fn ask(&self, _questions: &[ClarifyQuestion]) -> ClarifyReply {
        tokio::time::sleep(Duration::from_secs(30)).await;
        ClarifyReply::submitted(Map::new())
    }
}

fn submitted_reply(pairs: &[(&str, Value)]) -> ClarifyReply {
    let mut answers = Map::new();
    for (qid, value) in pairs {
        answers.insert((*qid).to_string(), value.clone());
    }
    ClarifyReply::submitted(answers)
}

#[tokio::test]
async fn clarify_scripted_answer_shapes_responses() {
    let registry = HermesToolRegistry::new();
    registry
        .register_clarify(
            Some(Arc::new(FixedPrompt(submitted_reply(&[
                ("q0", json!("Fast (Recommended)")),
                ("q1", json!(["A", "C"])),
                ("q2", Value::Null),
            ])))),
            Duration::from_secs(5),
        )
        .unwrap();

    let out = registry
        .dispatch(call(
            "clarify",
            json!({"questions": [
                {"question": "Speed?", "choices": ["Fast", "Slow"]},
                {"question": "Pick letters", "choices": ["A", "B", "C"], "multi_select": true},
                {"question": "Anything else?"}
            ]}),
        ))
        .await
        .unwrap();
    assert_eq!(out["is_error"], json!(false), "{out}");
    let result = content(&out);
    assert_eq!(result["outcome"], json!("submitted"), "{result}");
    let responses = result["responses"].as_array().unwrap();
    assert_eq!(responses.len(), 3, "{result}");
    // Recommended label stripped from the picked display copy.
    assert_eq!(responses[0]["status"], json!("answered"), "{result}");
    assert_eq!(responses[0]["user_response"], json!("Fast"), "{result}");
    assert_eq!(
        responses[0]["choices_offered"],
        json!(["Fast", "Slow"]),
        "{result}"
    );
    // Multi-select keeps the picked set.
    assert_eq!(responses[1]["status"], json!("answered"), "{result}");
    assert_eq!(responses[1]["user_response"], json!(["A", "C"]), "{result}");
    // Explicit null records a skip; absent would be unanswered.
    assert_eq!(responses[2]["status"], json!("skipped"), "{result}");
    assert_eq!(responses[2]["user_response"], Value::Null, "{result}");
}

#[tokio::test]
async fn clarify_headless_is_undelivered_error_never_an_answer() {
    let registry = HermesToolRegistry::new();
    registry
        .register_clarify(None, Duration::from_secs(5))
        .unwrap();

    let out = registry
        .dispatch(call(
            "clarify",
            json!({"questions": [{"question": "Ship it?", "choices": ["Yes", "No"]}]}),
        ))
        .await
        .unwrap();
    assert_eq!(out["is_error"], json!(true), "{out}");
    // Error payloads hoist their keys to the envelope top level.
    let result = &out;
    assert_eq!(result["outcome"], json!("undelivered"), "{result}");
    assert!(
        result["error"]
            .as_str()
            .unwrap()
            .contains("not available in this execution context"),
        "{result}"
    );
    let responses = result["responses"].as_array().unwrap();
    assert_eq!(responses[0]["status"], json!("unanswered"), "{result}");
    assert_eq!(responses[0]["user_response"], Value::Null, "{result}");
}

#[tokio::test]
async fn clarify_timeout_reports_timed_out_without_answer() {
    let registry = HermesToolRegistry::new();
    registry
        .register_clarify(Some(Arc::new(SlowPrompt)), Duration::from_millis(60))
        .unwrap();

    let started = std::time::Instant::now();
    let out = registry
        .dispatch(call(
            "clarify",
            json!({"questions": [{"question": "Quick?"}]}),
        ))
        .await
        .unwrap();
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "clarify must not block past its timeout: {:?}",
        started.elapsed()
    );
    assert_eq!(out["is_error"], json!(false), "{out}");
    let result = content(&out);
    assert_eq!(result["outcome"], json!("timed_out"), "{result}");
    assert_eq!(
        result["responses"][0]["status"],
        json!("unanswered"),
        "{result}"
    );
}

#[tokio::test]
async fn clarify_validation_errors_are_honest() {
    let registry = HermesToolRegistry::new();
    registry
        .register_clarify(None, Duration::from_secs(5))
        .unwrap();

    for (args, needle) in [
        (json!({}), "missing required argument(s): questions"),
        (json!({"questions": []}), "non-empty array"),
        (
            json!({"questions": [{"question": "  "}]}),
            "must be non-empty text",
        ),
        (
            json!({"questions": [{"question": "Q?", "choices": ["", "  "]}]}),
            "all are blank",
        ),
        (
            json!({"questions": [{"question": "Q?", "choices": [1, 2]}]}),
            "list of strings",
        ),
    ] {
        let out = registry
            .dispatch(call("clarify", args.clone()))
            .await
            .unwrap();
        assert_eq!(out["is_error"], json!(true), "{args} -> {out}");
        assert!(
            out["error"].as_str().unwrap().contains(needle),
            "{args} -> {out}"
        );
    }

    // Over-long choice refuses at the source with its length.
    let long = "x".repeat(8001);
    let out = registry
        .dispatch(call(
            "clarify",
            json!({"questions": [{"question": "Q?", "choices": [long]}]}),
        ))
        .await
        .unwrap();
    assert_eq!(out["is_error"], json!(true), "{out}");
    assert!(
        out["error"].as_str().unwrap().contains("8001 characters"),
        "{out}"
    );
}
