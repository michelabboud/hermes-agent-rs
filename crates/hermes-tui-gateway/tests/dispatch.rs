//! Dispatch, session, replay, and SRQ behavior tests (no network).

use hermes_tui_gateway::dispatch::{dispatch_raw, dispatch_value};
use hermes_tui_gateway::inventory::{CANONICAL_METHODS, LEGACY_METHODS, METHOD_ALIASES};
use hermes_tui_gateway::state::{AppState, ClosureResponder, Config, EchoResponder};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

fn state() -> AppState {
    AppState::new(Arc::new(EchoResponder))
}

fn call(state: &AppState, id: Value, method: &str, params: Value) -> Value {
    let req = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
    dispatch_value(state, &req).expect("request with id gets a reply")
}

fn result_of(reply: &Value) -> &Value {
    reply
        .get("result")
        .unwrap_or_else(|| panic!("expected result, got {reply}"))
}

fn error_code(reply: &Value) -> i64 {
    reply["error"]["code"].as_i64().expect("error code")
}

fn create_session(state: &AppState) -> String {
    let reply = call(state, json!(1), "session.create", json!({}));
    result_of(&reply)["session_id"]
        .as_str()
        .expect("session_id")
        .to_owned()
}

#[test]
fn inventory_counts_match_upstream() {
    assert_eq!(CANONICAL_METHODS.len(), 59);
    assert_eq!(LEGACY_METHODS.len(), 268);
}

#[test]
fn every_inventoried_method_gets_a_well_formed_response() {
    let state = state();
    let methods: BTreeSet<&str> = CANONICAL_METHODS
        .iter()
        .chain(LEGACY_METHODS.iter())
        .copied()
        .collect();
    assert_eq!(methods.len(), 302);
    for method in &methods {
        let reply = call(&state, json!(7), method, json!({}));
        assert_eq!(reply["jsonrpc"], "2.0", "{method}");
        assert_eq!(reply["id"], json!(7), "{method}");
        let well_formed = reply.get("result").is_some()
            || (reply["error"]["code"].is_i64() && reply["error"]["message"].is_string());
        assert!(well_formed, "{method} malformed reply: {reply}");
    }
    for (alias, _) in METHOD_ALIASES {
        let reply = call(&state, json!(8), alias, json!({}));
        assert_eq!(reply["id"], json!(8), "alias {alias}");
        assert!(
            reply.get("result").is_some() || reply["error"]["code"].is_i64(),
            "alias {alias} malformed: {reply}"
        );
    }
}

#[test]
fn unknown_method_and_plugin_namespace_are_minus_32601() {
    let state = state();
    let reply = call(&state, json!(1), "no.such.method", json!({}));
    assert_eq!(error_code(&reply), -32601);
    let reply = call(&state, json!(2), "plugin.acme.do_thing", json!({}));
    assert_eq!(error_code(&reply), -32601);
    assert_eq!(reply["error"]["data"]["not_implemented"], true);
}

#[test]
fn malformed_frames_never_panic() {
    let state = state();
    let raws: Vec<Value> = vec![json!(42), json!("hello"), json!([1, 2])];
    for raw in raws {
        let reply = dispatch_value(&state, &json!(raw)).expect("reply");
        assert_eq!(error_code(&reply), -32600);
    }
    let reply = dispatch_value(&state, &json!({"id": 3, "method": ""})).expect("reply");
    assert_eq!(error_code(&reply), -32600);
    let reply = dispatch_value(&state, &json!({"id": 3, "method": 9})).expect("reply");
    assert_eq!(error_code(&reply), -32600);
    let req = json!({"id": 3, "method": "ping", "params": [1]});
    assert_eq!(
        error_code(&dispatch_value(&state, &req).expect("reply")),
        -32602
    );
    let parse = dispatch_raw(&state, "{not json").expect("parse reply");
    let parse: Value = serde_json::from_str(&parse).expect("parse reply is json");
    assert_eq!(error_code(&parse), -32700);
    assert_eq!(parse["id"], Value::Null);
}

#[test]
fn aliases_resolve_to_canonical_behavior() {
    let state = state();
    let reply = call(&state, json!(1), "initialize", json!({}));
    assert_eq!(result_of(&reply)["protocol"], "hermes-gateway-v1");
    let reply = call(&state, json!(2), "gateway.ping", json!({}));
    assert_eq!(result_of(&reply)["pong"], true);
    let session_id = create_session(&state);
    let reply = call(
        &state,
        json!(3),
        "session.cancel",
        json!({"session_id": session_id}),
    );
    assert_eq!(result_of(&reply)["status"], "cancelled");
    let reply = call(
        &state,
        json!(4),
        "prompt.interrupt",
        json!({"session_id": session_id}),
    );
    assert_eq!(result_of(&reply)["status"], "interrupted");
}

#[test]
fn session_create_list_idempotency_and_close() {
    let state = state();
    let first = call(
        &state,
        json!(1),
        "session.create",
        json!({"idempotency_key": "retry-1"}),
    );
    let session_id = result_of(&first)["session_id"].as_str().unwrap().to_owned();
    let retry = call(
        &state,
        json!(2),
        "session.create",
        json!({"idempotency_key": "retry-1"}),
    );
    assert_eq!(
        result_of(&retry)["session_id"].as_str().unwrap(),
        session_id
    );
    let list = call(&state, json!(3), "session.list", json!({}));
    assert_eq!(result_of(&list)["count"].as_u64().unwrap(), 1);
    let missing = call(
        &state,
        json!(4),
        "session.resume",
        json!({"session_id": "nope"}),
    );
    assert_eq!(error_code(&missing), 4001);
    let missing_id = call(&state, json!(5), "session.status", json!({}));
    assert_eq!(error_code(&missing_id), 4006);
    let closed = call(
        &state,
        json!(6),
        "session.close",
        json!({"session_id": session_id}),
    );
    assert_eq!(result_of(&closed)["closed"], true);
    let list = call(&state, json!(7), "session.list", json!({}));
    assert_eq!(result_of(&list)["count"].as_u64().unwrap(), 0);
}

#[test]
fn prompt_submit_echoes_and_records_transcript() {
    let state = state();
    let session_id = create_session(&state);
    let reply = call(
        &state,
        json!(1),
        "prompt.submit",
        json!({"session_id": session_id, "text": "hello there"}),
    );
    assert_eq!(result_of(&reply)["status"], "streaming");
    assert_eq!(result_of(&reply)["assistant_text"], "echo: hello there");
    let history = call(
        &state,
        json!(2),
        "session.history",
        json!({"session_id": session_id}),
    );
    let messages = result_of(&history)["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0]["content"], "hello there");
    assert_eq!(messages[1]["content"], "echo: hello there");
}

#[test]
fn prompt_submit_failure_paths() {
    let state = state();
    let session_id = create_session(&state);
    let reply = call(&state, json!(1), "prompt.submit", json!({"text": "x"}));
    assert_eq!(error_code(&reply), 4006);
    let reply = call(
        &state,
        json!(2),
        "prompt.submit",
        json!({"session_id": "ghost", "text": "x"}),
    );
    assert_eq!(error_code(&reply), 4001);
    let reply = call(
        &state,
        json!(3),
        "prompt.submit",
        json!({"session_id": session_id, "text": 42}),
    );
    assert_eq!(error_code(&reply), -32602);
    let reply = call(
        &state,
        json!(4),
        "prompt.submit",
        json!({"session_id": session_id, "text": "x", "truncate_before_row_id": 3}),
    );
    assert_eq!(error_code(&reply), 4029);
    let reply = call(
        &state,
        json!(5),
        "prompt.submit",
        json!({"session_id": session_id, "text": "x", "_turn_author": {"role": "user"}}),
    );
    assert_eq!(error_code(&reply), 4124);
    let reply = call(
        &state,
        json!(6),
        "prompt.submit",
        json!({"session_id": session_id, "text": "x", "bogus_key": 1}),
    );
    assert_eq!(error_code(&reply), 4000);
}

#[test]
fn cancel_reports_admission_and_unknown_session() {
    let state = state();
    let session_id = create_session(&state);
    let submit = call(
        &state,
        json!(1),
        "prompt.submit",
        json!({"session_id": session_id, "text": "hi"}),
    );
    let admission = result_of(&submit)["admission_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let cancel = call(
        &state,
        json!(2),
        "prompt.cancel",
        json!({"session_id": session_id, "admission_id": admission}),
    );
    assert_eq!(result_of(&cancel)["status"], "cancelled");
    assert_eq!(result_of(&cancel)["admission_id"], admission);
    let reply = call(
        &state,
        json!(3),
        "prompt.cancel",
        json!({"session_id": "ghost"}),
    );
    assert_eq!(error_code(&reply), 4001);
}

#[test]
fn replay_ring_order_and_eviction() {
    let state = AppState::with_config(
        Arc::new(EchoResponder),
        Config {
            replay_capacity: 3,
            replay_max_bytes: 4 * 1024 * 1024,
        },
    );
    let session_id = create_session(&state);
    for turn in 0..4 {
        call(
            &state,
            json!(turn),
            "prompt.submit",
            json!({"session_id": session_id, "text": format!("turn-{turn}")}),
        );
    }
    // 4 turns x 3 events (start/delta/complete) = seqs 1..=12;
    // cap 3.
    let page = call(
        &state,
        json!(50),
        "session.events.since",
        json!({"session_id": session_id, "last_seen": 0}),
    );
    let result = result_of(&page);
    assert_eq!(result["latest_seq"].as_u64().unwrap(), 12);
    assert_eq!(result["truncated"], true);
    let seqs: Vec<u64> = result["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["seq"].as_u64().unwrap())
        .collect();
    assert_eq!(seqs, vec![10, 11, 12]);
    let tail = call(
        &state,
        json!(51),
        "session.events.since",
        json!({"session_id": session_id, "last_seen": 7}),
    );
    let tail_seqs: Vec<u64> = result_of(&tail)["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["seq"].as_u64().unwrap())
        .collect();
    assert_eq!(tail_seqs, vec![10, 11, 12]);
    let reply = call(
        &state,
        json!(52),
        "session.events.since",
        json!({"session_id": "ghost", "last_seen": 0}),
    );
    assert_eq!(error_code(&reply), 4001);
}

#[test]
fn srq_response_frame_round_trip() {
    let state = state();
    let session_id = create_session(&state);
    let id = state
        .enqueue_srq(
            "approval",
            &session_id,
            json!({"command": "rm -rf /tmp/x"}),
            None,
        )
        .expect("enqueue approval");
    assert!(id.starts_with("srq-"));
    assert_eq!(state.open_requests(&session_id).len(), 1);
    let frame = json!({"jsonrpc": "2.0", "id": id, "result": {"choice": "deny", "all": false}});
    assert!(dispatch_value(&state, &frame).is_none());
    assert_eq!(state.open_requests(&session_id).len(), 0);
    assert_eq!(
        state.srq_result(&id).expect("settled result")["choice"],
        "deny"
    );
    // A late duplicate answer is dropped without a reply.
    assert!(dispatch_value(&state, &frame).is_none());
}

#[test]
fn srq_request_answer_and_alias_paths() {
    let state = state();
    let session_id = create_session(&state);
    let id = state
        .enqueue_srq("sudo", &session_id, json!({}), None)
        .expect("enqueue sudo");
    let reply = call(
        &state,
        json!(1),
        "request.answer",
        json!({"id": id, "result": {"value": "secret"}}),
    );
    assert_eq!(result_of(&reply)["status"], "answered");
    assert_eq!(state.srq_result(&id).unwrap()["value"], "secret");
    // Answering a settled/unknown request reports expired, not an error.
    let reply = call(
        &state,
        json!(2),
        "srq.respond",
        json!({"id": id, "result": {}}),
    );
    assert_eq!(result_of(&reply)["status"], "expired");
    let reply = call(&state, json!(3), "request.answer", json!({"result": {}}));
    assert_eq!(error_code(&reply), 4006);
}

#[test]
fn srq_unknown_method_is_rejected() {
    let state = state();
    let err = state
        .enqueue_srq("no.such.srq", "s1", json!({}), None)
        .unwrap_err();
    assert_eq!(err.code, -32601);
}

#[test]
fn clarify_lock_settles_on_last_answer() {
    let state = state();
    let session_id = create_session(&state);
    let id = state
        .enqueue_srq(
            "clarify",
            &session_id,
            json!({"questions": [{"id": "q1"}, {"id": "q2"}]}),
            Some(vec!["q1".to_owned(), "q2".to_owned()]),
        )
        .expect("enqueue clarify");
    let reply = call(
        &state,
        json!(1),
        "clarify.lock",
        json!({"request_id": id, "question_id": "q1", "answer": "one"}),
    );
    assert_eq!(result_of(&reply)["settled"], false);
    assert_eq!(result_of(&reply)["remaining"].as_u64().unwrap(), 1);
    assert_eq!(state.open_requests(&session_id).len(), 1);
    let reply = call(
        &state,
        json!(2),
        "clarify.lock",
        json!({"request_id": id, "question_id": "q2", "answer": "two"}),
    );
    assert_eq!(result_of(&reply)["settled"], true);
    let settled = state.srq_result(&id).expect("settled clarify");
    assert_eq!(settled["answers"]["q1"], "one");
    assert_eq!(settled["answers"]["q2"], "two");
    assert_eq!(settled["outcome"], "submitted");
    let reply = call(
        &state,
        json!(3),
        "clarify.lock",
        json!({"request_id": id, "question_id": "q1"}),
    );
    assert_eq!(result_of(&reply)["status"], "expired");
}

#[test]
fn approval_respond_settles_by_session() {
    let state = state();
    let session_id = create_session(&state);
    let id = state
        .enqueue_srq("approval", &session_id, json!({"command": "ls"}), None)
        .expect("enqueue approval");
    let reply = call(
        &state,
        json!(1),
        "approval.respond",
        json!({"session_id": session_id, "choice": "allow_session"}),
    );
    assert_eq!(result_of(&reply)["status"], "answered");
    assert_eq!(state.srq_result(&id).unwrap()["choice"], "allow_session");
    let reply = call(
        &state,
        json!(2),
        "approval.respond",
        json!({"session_id": "ghost", "choice": "deny"}),
    );
    assert_eq!(error_code(&reply), 4001);
}

/// Fake-transport responder: stands in for the real model transport
/// the binary wires in. Its fixed answer must come back verbatim —
/// submit never rewrites responder text.
#[test]
fn prompt_submit_completes_with_fake_transport_text_and_resume_replays_it() {
    let responder = ClosureResponder::new(|_session_id, prompt| {
        Ok(format!("fake-transport answer to: {prompt}"))
    });
    let state = AppState::new(Arc::new(responder));
    let session_id = create_session(&state);
    let reply = call(
        &state,
        json!(1),
        "prompt.submit",
        json!({"session_id": session_id, "text": "question one"}),
    );
    assert_eq!(
        result_of(&reply)["assistant_text"],
        "fake-transport answer to: question one"
    );
    let resumed = call(
        &state,
        json!(2),
        "session.resume",
        json!({"session_id": session_id}),
    );
    let messages = result_of(&resumed)["messages"].as_array().unwrap();
    assert_eq!(result_of(&resumed)["message_count"], 2);
    assert_eq!(messages[0]["content"], "question one");
    assert_eq!(
        messages[1]["content"],
        "fake-transport answer to: question one"
    );
    // Events are start + whole-text delta + terminal complete.
    let page = call(
        &state,
        json!(3),
        "session.events.since",
        json!({"session_id": session_id, "last_seen": 0}),
    );
    let events = result_of(&page)["events"].as_array().unwrap();
    let types: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
    assert_eq!(
        types,
        vec!["message.start", "message.delta", "message.complete"]
    );
    assert_eq!(events[2]["payload"]["status"], "ok");
}

/// A failing responder refuses the submit with an RPC error, stamps
/// an error completion, and writes no assistant row.
#[test]
fn prompt_submit_failure_is_an_error_not_fake_assistant_text() {
    let responder = ClosureResponder::new(|_session_id, _prompt| {
        Err("no usable model transport (test double)".to_owned())
    });
    let state = AppState::new(Arc::new(responder));
    let session_id = create_session(&state);
    let reply = call(
        &state,
        json!(1),
        "prompt.submit",
        json!({"session_id": session_id, "text": "hello"}),
    );
    assert_eq!(error_code(&reply), -32603);
    assert!(
        reply["error"]["message"]
            .as_str()
            .unwrap()
            .contains("no usable model transport")
    );
    let history = call(
        &state,
        json!(2),
        "session.history",
        json!({"session_id": session_id}),
    );
    let messages = result_of(&history)["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0]["role"], "user");
    let page = call(
        &state,
        json!(3),
        "session.events.since",
        json!({"session_id": session_id, "last_seen": 0}),
    );
    let events = result_of(&page)["events"].as_array().unwrap();
    assert_eq!(events.len(), 2);
    assert_eq!(events[1]["type"], "message.complete");
    assert_eq!(events[1]["payload"]["status"], "error");
    assert!(
        events[1]["payload"]["text"]
            .as_str()
            .unwrap()
            .starts_with("Error: ")
    );
}

/// Resume of a session this process never created replays the
/// durable history the responder supplies (the own-profile store
/// seam the binary wires); unknown ids still refuse.
#[test]
fn session_resume_materializes_durable_history() {
    let responder = ClosureResponder::new(|_session_id, _prompt| Ok("unused".to_owned()))
        .with_history(|session_id| {
            (session_id == "stored-123").then(|| {
                vec![
                    json!({"role": "user", "content": "earlier question"}),
                    json!({"role": "assistant", "content": "earlier answer"}),
                ]
            })
        });
    let state = AppState::new(Arc::new(responder));
    let resumed = call(
        &state,
        json!(1),
        "session.resume",
        json!({"session_id": "stored-123"}),
    );
    let result = result_of(&resumed);
    assert_eq!(result["message_count"], 2);
    assert_eq!(result["messages"][0]["content"], "earlier question");
    assert_eq!(result["messages"][1]["content"], "earlier answer");
    // Materialized once: later submits append to the same session.
    let reply = call(
        &state,
        json!(2),
        "prompt.submit",
        json!({"session_id": "stored-123", "text": "follow-up"}),
    );
    assert_eq!(result_of(&reply)["assistant_text"], "unused");
    let ghost = call(
        &state,
        json!(3),
        "session.resume",
        json!({"session_id": "never-stored"}),
    );
    assert_eq!(error_code(&ghost), 4001);
}

/// `prompt.cancel` reaches the responder's cancel hook, not just
/// gateway bookkeeping.
#[test]
fn prompt_cancel_reaches_responder_hook() {
    let cancelled = Arc::new(Mutex::new(Vec::<String>::new()));
    let seen = cancelled.clone();
    let responder = ClosureResponder::new(|_session_id, prompt| Ok(prompt.to_owned()))
        .with_cancel(move |session_id| seen.lock().unwrap().push(session_id.to_owned()));
    let state = AppState::new(Arc::new(responder));
    let session_id = create_session(&state);
    call(
        &state,
        json!(1),
        "prompt.cancel",
        json!({"session_id": session_id}),
    );
    assert_eq!(*cancelled.lock().unwrap(), vec![session_id]);
}
