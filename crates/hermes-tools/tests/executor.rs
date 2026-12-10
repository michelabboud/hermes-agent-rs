//! Wave 2 executor tests: concurrent order preservation, panic
//! containment, per-call deadlines, the ≤8 parallelism cap, and the
//! segment planner over mixed parallel-safe / barrier batches.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use hermes_contracts::{ToolCall, ToolRegistry, ToolSpec};
use hermes_tools::{
    ExecutorOptions, HermesToolRegistry, RegistrationOptions, Segment, execute_concurrent,
    execute_concurrent_with_limit, handler_fn, plan_segments,
};
use serde_json::{Value, json};

fn probe_spec(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        description: format!("probe tool {name}"),
        parameters: json!({
            "type": "object",
            "properties": {
                "id": {"type": "integer"},
                "sleep_ms": {"type": "integer"}
            },
            "required": []
        }),
    }
}

fn probe_handler() -> hermes_tools::ToolHandler {
    handler_fn(|args: Value| async move {
        let id = args.get("id").and_then(Value::as_i64).unwrap_or(-1);
        let sleep_ms = args.get("sleep_ms").and_then(Value::as_u64).unwrap_or(0);
        if sleep_ms > 0 {
            tokio::time::sleep(Duration::from_millis(sleep_ms)).await;
        }
        Ok(json!({"content": format!("id={id}"), "id": id}))
    })
}

fn call(name: &str, id: i64, sleep_ms: u64) -> ToolCall {
    ToolCall {
        name: name.to_string(),
        arguments: json!({"id": id, "sleep_ms": sleep_ms}),
    }
}

fn registry_with_probe() -> HermesToolRegistry {
    let registry = HermesToolRegistry::new();
    registry
        .register_with_handler(probe_spec("probe"), probe_handler())
        .unwrap();
    registry
}

#[tokio::test]
async fn concurrent_preserves_order_under_reversed_completion() {
    let registry = registry_with_probe();
    // Later calls finish first (shorter sleeps); results must still
    // come back in input order.
    let calls = vec![
        call("probe", 1, 60),
        call("probe", 2, 40),
        call("probe", 3, 20),
        call("probe", 4, 0),
    ];
    let results = execute_concurrent_with_limit(&registry, calls, 8).await;
    let ids: Vec<i64> = results.iter().map(|r| r["id"].as_i64().unwrap()).collect();
    assert_eq!(ids, [1, 2, 3, 4]);
    assert!(results.iter().all(|r| r["is_error"] == json!(false)));
}

#[tokio::test]
async fn registry_execute_concurrent_clamps_parallelism_to_eight() {
    let in_flight = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let (probe_in_flight, probe_peak) = (in_flight.clone(), peak.clone());
    let registry = HermesToolRegistry::new();
    registry
        .register_with_handler(
            probe_spec("probe"),
            handler_fn(move |_args: Value| {
                let in_flight = probe_in_flight.clone();
                let peak = probe_peak.clone();
                async move {
                    let current = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(current, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(60)).await;
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    Ok(json!({"content": "ok"}))
                }
            }),
        )
        .unwrap();

    // Requested 32 must clamp to the hard ceiling of 8.
    let calls: Vec<ToolCall> = (0..12).map(|i| call("probe", i, 0)).collect();
    let options = ExecutorOptions::default().with_max_parallel(32);
    assert_eq!(options.effective_max_parallel(), 8);
    let results = registry.execute_concurrent(calls, options).await;
    assert_eq!(results.len(), 12);
    let observed_peak = peak.load(Ordering::SeqCst);
    assert!(observed_peak <= 8, "peak {observed_peak} exceeded the cap");
    assert!(
        observed_peak >= 2,
        "expected real parallelism, peak {observed_peak}"
    );

    // A limit of 1 serializes.
    peak.store(0, Ordering::SeqCst);
    let calls: Vec<ToolCall> = (0..4).map(|i| call("probe", i, 0)).collect();
    let options = ExecutorOptions::default().with_max_parallel(1);
    registry.execute_concurrent(calls, options).await;
    assert_eq!(peak.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn panic_in_one_call_is_contained_and_ordered() {
    let registry = registry_with_probe();
    registry
        .register_with_handler(
            probe_spec("panicky"),
            handler_fn(|_args: Value| async move {
                panic!("boom-probe");
            }),
        )
        .unwrap();
    let calls = vec![
        call("probe", 1, 0),
        call("panicky", 2, 0),
        call("probe", 3, 0),
    ];
    let results = registry
        .execute_concurrent(calls, ExecutorOptions::default())
        .await;
    assert_eq!(results.len(), 3);
    assert_eq!(results[0]["id"], json!(1));
    assert_eq!(results[2]["id"], json!(3));
    assert_eq!(results[1]["is_error"], json!(true));
    let message = results[1]["error"].as_str().unwrap();
    assert!(message.contains("boom-probe"), "{message}");
}

#[tokio::test]
async fn per_call_deadline_times_out_only_the_slow_call() {
    let registry = registry_with_probe();
    let calls = vec![call("probe", 1, 300), call("probe", 2, 0)];
    let options = ExecutorOptions::default().with_timeout(Some(Duration::from_millis(40)));
    let results = registry.execute_concurrent(calls, options).await;
    assert_eq!(results[0]["is_error"], json!(true));
    assert!(
        results[0]["error"].as_str().unwrap().contains("timed out"),
        "{results:?}"
    );
    assert_eq!(results[1]["id"], json!(2));
    assert_eq!(results[1]["is_error"], json!(false));
}

#[tokio::test]
async fn unknown_tool_in_batch_is_error_slot_not_batch_failure() {
    let registry = registry_with_probe();
    let calls = vec![call("probe", 1, 0), call("does_not_exist", 2, 0)];
    let results = registry
        .execute_concurrent(calls, ExecutorOptions::default())
        .await;
    assert_eq!(results[0]["id"], json!(1));
    assert_eq!(results[1]["error"], json!("Unknown tool: does_not_exist"));
}

#[test]
fn planner_partitions_by_registration_flag() {
    let registry = HermesToolRegistry::new();
    registry
        .register_with_handler_opts(
            probe_spec("safe_probe"),
            probe_handler(),
            RegistrationOptions {
                parallel_safe: true,
            },
        )
        .unwrap();
    registry
        .register_with_handler(probe_spec("barrier_probe"), probe_handler())
        .unwrap();

    let calls = vec![
        call("safe_probe", 1, 0),
        call("safe_probe", 2, 0),
        call("barrier_probe", 3, 0),
        call("safe_probe", 4, 0),
        call("safe_probe", 5, 0),
        call("barrier_probe", 6, 0),
    ];
    let segments = registry.plan_segments(calls);
    let shapes: Vec<(&str, Vec<i64>)> = segments
        .iter()
        .map(|segment| {
            (
                if segment.is_parallel() {
                    "parallel"
                } else {
                    "sequential"
                },
                segment
                    .calls()
                    .iter()
                    .map(|c| c.arguments["id"].as_i64().unwrap())
                    .collect(),
            )
        })
        .collect();
    assert_eq!(
        shapes,
        [
            ("parallel", vec![1, 2]),
            ("sequential", vec![3]),
            ("parallel", vec![4, 5]),
            ("sequential", vec![6]),
        ]
    );

    // Free-function planner with a custom predicate, incl. demotion.
    let free = plan_segments(vec![call("a", 1, 0)], |name| name == "a");
    assert!(matches!(free[0], Segment::Sequential(_)));
}

#[tokio::test]
async fn segmented_execution_respects_barriers_and_order() {
    let completion_log: Arc<std::sync::Mutex<Vec<i64>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let logging_handler = |log: Arc<std::sync::Mutex<Vec<i64>>>| {
        handler_fn(move |args: Value| {
            let log = log.clone();
            async move {
                let id = args.get("id").and_then(Value::as_i64).unwrap_or(-1);
                let sleep_ms = args.get("sleep_ms").and_then(Value::as_u64).unwrap_or(0);
                if sleep_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(sleep_ms)).await;
                }
                log.lock().unwrap().push(id);
                Ok(json!({"content": format!("id={id}"), "id": id}))
            }
        })
    };
    let registry = HermesToolRegistry::new();
    registry
        .register_with_handler_opts(
            probe_spec("safe_probe"),
            logging_handler(completion_log.clone()),
            RegistrationOptions {
                parallel_safe: true,
            },
        )
        .unwrap();
    registry
        .register_with_handler(
            probe_spec("barrier_probe"),
            logging_handler(completion_log.clone()),
        )
        .unwrap();

    let calls = vec![
        call("safe_probe", 1, 30),
        call("safe_probe", 2, 10),
        call("barrier_probe", 3, 0),
        call("safe_probe", 4, 10),
        call("safe_probe", 5, 30),
    ];
    let results = registry
        .execute_segmented(calls, ExecutorOptions::default())
        .await;
    let ids: Vec<i64> = results.iter().map(|r| r["id"].as_i64().unwrap()).collect();
    assert_eq!(ids, [1, 2, 3, 4, 5], "results always in call order");

    let log = completion_log.lock().unwrap();
    let position = |id: i64| log.iter().position(|entry| *entry == id).unwrap();
    // The barrier completed only after both first-segment calls, and
    // the final segment started only after the barrier.
    assert!(
        position(3) > position(1) && position(3) > position(2),
        "{log:?}"
    );
    assert!(
        position(4) > position(3) && position(5) > position(3),
        "{log:?}"
    );
}

#[tokio::test]
async fn sequential_method_still_runs_in_order() {
    let registry = registry_with_probe();
    let calls = vec![call("probe", 1, 20), call("probe", 2, 0)];
    let results = registry.execute_sequential(calls).await;
    assert_eq!(results[0]["id"], json!(1));
    assert_eq!(results[1]["id"], json!(2));
}

#[tokio::test]
async fn execute_concurrent_via_trait_object() {
    let registry = registry_with_probe();
    let as_dyn: &dyn ToolRegistry = &registry;
    let calls = vec![call("probe", 7, 0)];
    let results = execute_concurrent(as_dyn, calls, ExecutorOptions::default()).await;
    assert_eq!(results[0]["id"], json!(7));
    assert_eq!(results[0]["is_error"], json!(false));
}
