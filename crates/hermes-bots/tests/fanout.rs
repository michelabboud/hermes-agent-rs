mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{Behavior, TrackedAdapter, outbound};
use hermes_bots::{FAN_OUT_MAX, FanoutOutcome, FanoutPolicy, fan_out};
use hermes_gateway::PlatformAdapter;

fn boxed(adapter: TrackedAdapter) -> Arc<dyn PlatformAdapter> {
    Arc::new(adapter)
}

/// Concurrency bound proof: with 20 adapters each holding `send` for a
/// while, the observed maximum number of simultaneous sends never
/// exceeds FAN_OUT_MAX — and exceeds 1, so the bound is a real
/// parallelism cap, not serial execution. Every adapter is attempted.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrency_bound_never_exceeds_eight_with_twenty_adapters() {
    let in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let max_in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    let mut adapters: Vec<Arc<dyn PlatformAdapter>> = Vec::new();
    for i in 0..20 {
        let mut adapter = TrackedAdapter::new(&format!("p{i}"), Duration::from_millis(60));
        adapter.in_flight = Arc::clone(&in_flight);
        adapter.max_in_flight = Arc::clone(&max_in_flight);
        adapters.push(boxed(adapter));
    }

    let policy = FanoutPolicy::new(FAN_OUT_MAX, Duration::from_secs(10));
    let report = fan_out(adapters, &outbound(), &policy).await;

    assert_eq!(report.len(), 20, "every adapter attempted");
    assert!(report.all_delivered(), "outcomes: {:?}", report.outcomes());
    // Input order preserved despite completion order.
    for (i, outcome) in report.outcomes().iter().enumerate() {
        assert_eq!(outcome.platform(), format!("p{i}"));
    }

    let observed_max = max_in_flight.load(std::sync::atomic::Ordering::SeqCst);
    assert!(
        observed_max <= FAN_OUT_MAX,
        "max in-flight {observed_max} exceeded bound {FAN_OUT_MAX}"
    );
    assert!(
        observed_max > 1,
        "dispatch was not concurrent (max in-flight {observed_max})"
    );
}

/// Timeout isolation: a slow adapter is cut off at its own timeout while
/// a fast one delivers normally, and the whole dispatch returns shortly
/// after the timeout instead of waiting for the slow adapter.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn timeout_isolation_slow_adapter_does_not_block_fast_one() {
    let adapters = vec![
        boxed(TrackedAdapter::new("slow", Duration::from_secs(60))),
        boxed(TrackedAdapter::new("fast", Duration::from_millis(5))),
    ];
    let policy = FanoutPolicy::new(8, Duration::from_millis(120));

    let started = Instant::now();
    let report = fan_out(adapters, &outbound(), &policy).await;
    let elapsed = started.elapsed();

    assert!(
        elapsed < Duration::from_secs(5),
        "dispatch waited {elapsed:?} for the slow adapter"
    );
    assert_eq!(report.len(), 2);
    assert_eq!(
        report.outcomes()[0],
        FanoutOutcome::TimedOut {
            platform: "slow".to_owned(),
            timeout: Duration::from_millis(120),
        }
    );
    assert!(report.outcomes()[1].is_delivered());
    assert_eq!(report.outcomes()[1].platform(), "fast");
    assert_eq!(report.delivered_count(), 1);
    assert_eq!(report.failed_count(), 1);
    assert!(report.any_delivered());
    assert!(!report.all_delivered());
}

/// Aggregation completeness: one adapter of each failure kind plus a
/// healthy one — every outcome is reported, in input order, with the
/// healthy receipt intact and classified failures preserved.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn aggregation_completeness_mixed_outcomes() {
    let adapters = vec![
        boxed(TrackedAdapter::new("ok", Duration::ZERO)),
        boxed(TrackedAdapter::with_behavior(
            "bad-platform",
            Behavior::PlatformError("NOT sent: provider refused".to_owned()),
        )),
        boxed(TrackedAdapter::with_behavior(
            "bad-unavailable",
            Behavior::Unavailable("gateway down".to_owned()),
        )),
        boxed(TrackedAdapter::with_behavior(
            "bad-malformed",
            Behavior::Malformed("no message id".to_owned()),
        )),
        boxed(TrackedAdapter::with_behavior("bad-panic", Behavior::Panic)),
        boxed(TrackedAdapter::new("bad-slow", Duration::from_secs(60))),
    ];
    let policy = FanoutPolicy::new(8, Duration::from_millis(150));

    let report = fan_out(adapters, &outbound(), &policy).await;

    assert_eq!(
        report.len(),
        6,
        "one outcome per adapter: {:?}",
        report.outcomes()
    );
    let tags: Vec<&str> = report.outcomes().iter().map(FanoutOutcome::tag).collect();
    assert_eq!(
        tags,
        [
            "delivered",
            "failed",
            "failed",
            "failed",
            "panicked",
            "timed_out"
        ]
    );
    let platforms: Vec<&str> = report
        .outcomes()
        .iter()
        .map(FanoutOutcome::platform)
        .collect();
    assert_eq!(
        platforms,
        [
            "ok",
            "bad-platform",
            "bad-unavailable",
            "bad-malformed",
            "bad-panic",
            "bad-slow"
        ]
    );
    assert_eq!(
        report.receipts(),
        [("ok", &"ok-receipt".to_owned())],
        "only the healthy adapter produced a receipt"
    );
}

/// A panicking adapter neither aborts the dispatch nor loses its own
/// slot in the report.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn panic_adapter_is_contained_and_attributed() {
    let adapters = vec![
        boxed(TrackedAdapter::with_behavior("panicky", Behavior::Panic)),
        boxed(TrackedAdapter::new("steady", Duration::ZERO)),
    ];
    let report = fan_out(adapters, &outbound(), &FanoutPolicy::default()).await;

    assert_eq!(report.len(), 2);
    match &report.outcomes()[0] {
        FanoutOutcome::Panicked { platform, message } => {
            assert_eq!(platform, "panicky");
            assert!(message.contains("panicked on purpose"), "{message}");
        }
        other => panic!("expected Panicked, got {other:?}"),
    }
    assert!(report.outcomes()[1].is_delivered());
}

/// No adapters: an empty report, no panic, no hang.
#[tokio::test]
async fn empty_adapter_list_gives_empty_report() {
    let report = fan_out(vec![], &outbound(), &FanoutPolicy::default()).await;
    assert!(report.is_empty());
    assert_eq!(report.len(), 0);
    assert!(!report.all_delivered());
    assert!(!report.any_delivered());
}

/// A policy asking for more than FAN_OUT_MAX concurrent sends is clamped
/// to the cap: bound proof still holds inside the adapters.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn oversized_policy_is_clamped_to_cap() {
    let in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let max_in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut adapters: Vec<Arc<dyn PlatformAdapter>> = Vec::new();
    for i in 0..12 {
        let mut adapter = TrackedAdapter::new(&format!("q{i}"), Duration::from_millis(40));
        adapter.in_flight = Arc::clone(&in_flight);
        adapter.max_in_flight = Arc::clone(&max_in_flight);
        adapters.push(boxed(adapter));
    }

    let policy = FanoutPolicy::new(64, Duration::from_secs(10));
    assert_eq!(policy.effective_concurrent(), FAN_OUT_MAX);
    let report = fan_out(adapters, &outbound(), &policy).await;

    assert!(report.all_delivered());
    let observed_max = max_in_flight.load(std::sync::atomic::Ordering::SeqCst);
    assert!(
        observed_max <= FAN_OUT_MAX,
        "max in-flight {observed_max} exceeded clamped bound"
    );
}
