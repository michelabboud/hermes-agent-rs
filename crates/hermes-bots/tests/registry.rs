mod common;

use std::sync::Arc;
use std::time::Duration;

use common::{Behavior, TrackedAdapter, outbound, wait_for_starts};
use hermes_bots::{BotRegistry, BotRegistryError, FanoutPolicy};
use tokio::sync::Notify;

/// Drain semantics: drain closes registration, waits for the in-flight
/// fan-out to finish on its own gate, then shuts the adapter down and
/// empties the registry. Dispatch after drain is refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn drain_waits_for_in_flight_then_shuts_down() {
    let gate = Arc::new(Notify::new());
    let adapter = TrackedAdapter::gated("telegram", Arc::clone(&gate));
    let starts = Arc::clone(&adapter.send_starts);
    let shutdowns = Arc::clone(&adapter.shutdowns);

    let registry = BotRegistry::new();
    registry
        .register("ops", Arc::new(adapter))
        .expect("register");

    // Start a fan-out that parks on the gate.
    let dispatch_registry = registry.clone();
    let dispatch = tokio::spawn(async move {
        dispatch_registry
            .fan_out(&outbound(), &FanoutPolicy::default())
            .await
    });
    wait_for_starts(&starts, 1).await;
    assert_eq!(registry.in_flight(), 1);

    // Begin draining concurrently: it must not complete while the
    // dispatch is parked, and new work must be refused meanwhile.
    let drain_registry = registry.clone();
    let mut drain = tokio::spawn(async move { drain_registry.drain().await });
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert!(
        !drain.is_finished(),
        "drain finished while dispatch in flight"
    );
    assert!(registry.is_closed());
    assert_eq!(
        registry.register(
            "late",
            Arc::new(TrackedAdapter::new("slack", Duration::ZERO))
        ),
        Err(BotRegistryError::Closed)
    );
    assert_eq!(
        registry
            .fan_out(&outbound(), &FanoutPolicy::default())
            .await,
        Err(BotRegistryError::Closed),
        "dispatch during drain must be refused, not raced"
    );

    // Release the gate: dispatch completes delivered, then drain shuts
    // the adapter down exactly once and reports the drained bot.
    gate.notify_waiters();
    let report = dispatch.await.expect("dispatch task").expect("dispatch ok");
    assert!(report.all_delivered(), "{:?}", report.outcomes());

    let drained = tokio::time::timeout(Duration::from_secs(5), &mut drain)
        .await
        .expect("drain timed out")
        .expect("drain task");
    assert_eq!(drained.len(), 1);
    assert_eq!(drained[0].bot_id(), "ops");
    assert_eq!(drained[0].platform(), "telegram");
    assert_eq!(shutdowns.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert!(registry.is_empty());
    assert_eq!(registry.in_flight(), 0);

    // Idempotent: a second drain shuts nothing down again.
    assert!(registry.drain().await.is_empty());
    assert_eq!(shutdowns.load(std::sync::atomic::Ordering::SeqCst), 1);
}

/// Unregistering a bot mid-dispatch does not disturb the in-flight
/// fan-out: the dispatch holds its snapshot and still delivers.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unregister_during_flight_keeps_dispatch_snapshot() {
    let gate = Arc::new(Notify::new());
    let adapter = TrackedAdapter::gated("discord", Arc::clone(&gate));
    let starts = Arc::clone(&adapter.send_starts);

    let registry = BotRegistry::new();
    registry
        .register("chatty", Arc::new(adapter))
        .expect("register");

    let dispatch_registry = registry.clone();
    let dispatch = tokio::spawn(async move {
        dispatch_registry
            .fan_out(&outbound(), &FanoutPolicy::default())
            .await
    });
    wait_for_starts(&starts, 1).await;

    let removed = registry.unregister("chatty").expect("unregister");
    assert_eq!(removed.platform(), "discord");
    assert!(registry.is_empty());
    assert_eq!(
        registry.unregister("chatty").map(|_| ()),
        Err(BotRegistryError::UnknownBot {
            bot_id: "chatty".to_owned()
        })
    );

    gate.notify_waiters();
    let report = tokio::time::timeout(Duration::from_secs(5), dispatch)
        .await
        .expect("dispatch timed out")
        .expect("dispatch task")
        .expect("dispatch ok");
    assert!(report.all_delivered(), "{:?}", report.outcomes());
}

/// Registry fan-out reaches every registered bot exactly once, and a
/// failing bot does not stop the others.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn registry_fan_out_attempts_every_bot() {
    let registry = BotRegistry::new();
    registry
        .register(
            "good",
            Arc::new(TrackedAdapter::new("telegram", Duration::ZERO)),
        )
        .expect("register good");
    registry
        .register(
            "bad",
            Arc::new(TrackedAdapter::with_behavior(
                "discord",
                Behavior::PlatformError("NOT sent: nope".to_owned()),
            )),
        )
        .expect("register bad");

    let report = registry
        .fan_out(&outbound(), &FanoutPolicy::default())
        .await
        .expect("fan out");

    assert_eq!(report.len(), 2);
    // Bot-id order: "bad" before "good".
    assert_eq!(report.outcomes()[0].platform(), "discord");
    assert_eq!(report.outcomes()[0].tag(), "failed");
    assert_eq!(report.outcomes()[1].platform(), "telegram");
    assert!(report.outcomes()[1].is_delivered());
    assert_eq!(registry.in_flight(), 0);
}
