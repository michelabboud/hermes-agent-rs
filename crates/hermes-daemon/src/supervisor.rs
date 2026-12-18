//! Tick-based supervision loop over a registry of frozen-contract
//! adapters (`hermes_gateway::PlatformAdapter`, F3a — signatures
//! owned by `hermes-gateway`, never redefined here).
//!
//! Model (mirrors the Python daemon's lifecycle at seam level):
//! - Watchdog ticks at `config.tick` cadence. Each tick polls every
//!   still-open adapter with `next_inbound` bounded by
//!   `config.poll_timeout`; a timeout is a counted non-event, never
//!   a panic and never a busy spin.
//! - An adapter yielding `None` is closed: it leaves the poll set
//!   and its platform state becomes `"closed"`.
//! - Each inbound message is handed to the [`InboundHandler`] in its
//!   own task tracked as in-flight. A panicking handler is counted
//!   and isolated; the loop survives.
//! - On shutdown (watch flag set): stop accepting immediately, wait
//!   for in-flight handlers up to `config.drain_deadline`, abandon
//!   (abort) any stragglers, then call `shutdown()` on every adapter
//!   (each bounded by `config.adapter_shutdown_timeout`) and return
//!   a [`DrainReport`]. In-flight completion therefore always
//!   precedes adapter close on the clean-drain path.
//!
//! - Kanban home delivery (K19b): every
//!   `config.kanban_notify_interval` the loop starts one bounded
//!   delivery pass (`kanban_notify_driver::deliver_kanban_home_events`)
//!   over the serving profile's boards, in its own task, using this
//!   supervisor's own adapter instances — only those still open. At
//!   most one pass runs at a time; a pass longer than
//!   [`KANBAN_NOTIFY_PASS_TIMEOUT_SECS`] is cancelled (cursors only move
//!   after a receipt, so a cancelled send is retried next pass). On
//!   shutdown a running pass gets `config.adapter_shutdown_timeout` to
//!   finish before it is aborted, and always before adapters close.
//!
//! The integrator connects real adapters and a `SessionPort`-backed
//! handler at merge time; this module only sees trait objects.
//!
//! Caveat: polling uses `tokio::time::timeout` around
//! `next_inbound`, so a timed-out poll drops that future. Adapters
//! whose receive future is not cancel-safe must be wrapped by the
//! integrator (e.g. an internal queue) — see crate unresolved notes.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use hermes_gateway::{InboundMessage, PlatformAdapter};
use tokio::sync::watch;
use tokio::task::{JoinHandle, JoinSet};
use tokio::time::Instant;

use crate::kanban_notify_driver::{
    HomeDeliveryReport, KANBAN_NOTIFY_INTERVAL_SECS, deliver_kanban_home_events,
};
use crate::state::{RuntimeState, STATE_DRAINING, STATE_RUNNING};

/// Upper bound on one kanban home delivery pass, in seconds. Each send
/// is bounded on its own; this caps a pass that meets many slow sends.
pub const KANBAN_NOTIFY_PASS_TIMEOUT_SECS: u64 = 120;

/// Local handler seam: consumes one normalised inbound message.
/// The production implementation (integrator-wired) persists via
/// `hermes-contracts` `SessionPort` before executing a turn; the
/// daemon's placeholder logs and drops. Implementations must not
/// panic on odd input, but a panic is contained by the supervisor.
#[async_trait]
pub trait InboundHandler: Send + Sync {
    /// Handle one inbound message to completion.
    async fn handle(&self, msg: InboundMessage);
}

/// Tunables for the supervision loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SupervisorConfig {
    /// Watchdog cadence between poll rounds.
    pub tick: Duration,
    /// Bound on one `next_inbound` poll per adapter per tick.
    pub poll_timeout: Duration,
    /// Max wait for in-flight handlers after shutdown is accepted.
    pub drain_deadline: Duration,
    /// Bound on each adapter's `shutdown()` call (and on the wait for a
    /// running kanban delivery pass at shutdown).
    pub adapter_shutdown_timeout: Duration,
    /// Cadence of kanban home delivery passes; `None` disables them.
    pub kanban_notify_interval: Option<Duration>,
}

impl Default for SupervisorConfig {
    fn default() -> Self {
        Self {
            tick: Duration::from_millis(200),
            poll_timeout: Duration::from_secs(2),
            drain_deadline: Duration::from_secs(10),
            adapter_shutdown_timeout: Duration::from_secs(5),
            kanban_notify_interval: Some(Duration::from_secs(KANBAN_NOTIFY_INTERVAL_SECS)),
        }
    }
}

/// Outcome of one `Supervisor::run` (always after drain + close).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrainReport {
    /// Messages accepted from adapters.
    pub received: usize,
    /// Handler invocations that finished cleanly.
    pub completed: usize,
    /// Handler invocations that panicked/failed.
    pub handler_failures: usize,
    /// In-flight handlers abandoned at the drain deadline.
    pub abandoned: usize,
    /// Watchdog ticks elapsed while running.
    pub ticks: u64,
    /// Polls that hit `poll_timeout` (adapter still open).
    pub poll_timeouts: u64,
    /// Platforms whose `next_inbound` returned `None`, in close order.
    pub closed_platforms: Vec<String>,
    /// Platforms still open when shutdown began (closed by drain).
    pub drained_platforms: Vec<String>,
    /// True when every in-flight handler finished before deadline.
    pub drained_clean: bool,
}

/// Shutdown signal shared with the binary's signal handlers.
pub type ShutdownSender = watch::Sender<bool>;
/// Receiver end handed to the supervisor loop.
pub type ShutdownReceiver = watch::Receiver<bool>;

/// Create a shutdown watch pair, initially `false` (running).
pub fn shutdown_pair() -> (ShutdownSender, ShutdownReceiver) {
    watch::channel(false)
}

/// Tick supervisor over `Box<dyn PlatformAdapter>` registries.
pub struct Supervisor {
    adapters: Vec<Box<dyn PlatformAdapter>>,
    handler: Arc<dyn InboundHandler>,
    config: SupervisorConfig,
}

impl Supervisor {
    /// New supervisor over an already-built adapter registry.
    pub fn new(
        adapters: Vec<Box<dyn PlatformAdapter>>,
        handler: Arc<dyn InboundHandler>,
        config: SupervisorConfig,
    ) -> Self {
        Self {
            adapters,
            handler,
            config,
        }
    }

    /// Run until `shutdown` flips true, then drain and close.
    /// Consumes the supervisor: adapters are closed exactly once,
    /// after in-flight handlers finish or the drain deadline hits.
    pub async fn run(
        self,
        state: Arc<RuntimeState>,
        mut shutdown: ShutdownReceiver,
    ) -> DrainReport {
        let Supervisor {
            adapters,
            handler,
            config,
        } = self;
        // Shared handles, so a delivery pass task can use the same
        // instances the poll loop owns (never a second initialization).
        let adapters: Vec<Arc<dyn PlatformAdapter>> = adapters.into_iter().map(Arc::from).collect();

        let mut open: Vec<bool> = adapters.iter().map(|_| true).collect();
        let mut closed_platforms: Vec<String> = Vec::new();
        for adapter in &adapters {
            state.set_platform_state(adapter.platform(), "running");
        }
        if *shutdown.borrow() {
            // Already shutting down before we start: accept nothing.
        } else {
            state.set_gateway_state(STATE_RUNNING);
        }

        let mut tasks: JoinSet<()> = JoinSet::new();
        let mut ticks: u64 = 0;
        let mut poll_timeouts: u64 = 0;
        let mut received: usize = 0;
        let mut completed: usize = 0;
        let mut handler_failures: usize = 0;
        let mut notify_pass: Option<JoinHandle<Option<HomeDeliveryReport>>> = None;
        let mut next_notify = Instant::now();
        let mut last_deferred: usize = 0;

        'outer: loop {
            if *shutdown.borrow() {
                break;
            }
            ticks += 1;
            #[cfg(all(target_os = "linux", feature = "systemd"))]
            {
                // Best-effort: a notify transport failure must never
                // kill the supervision loop.
                let _ = crate::systemd::notify_watchdog_tick();
            }

            // Reap finished handlers without blocking the tick.
            while let Some(outcome) = tasks.try_join_next() {
                match outcome {
                    Ok(()) => {
                        completed += 1;
                        state.note_completed();
                    }
                    Err(_join_error) => {
                        handler_failures += 1;
                        state.note_handler_failure();
                        state.note_completed();
                    }
                }
            }

            // Poll each still-open adapter once, bounded.
            for (index, adapter) in adapters.iter().enumerate() {
                if !open[index] {
                    continue;
                }
                match tokio::time::timeout(config.poll_timeout, adapter.next_inbound()).await {
                    Ok(Some(msg)) => {
                        received += 1;
                        state.note_received();
                        let handler = Arc::clone(&handler);
                        tasks.spawn(async move {
                            handler.handle(msg).await;
                        });
                    }
                    Ok(None) => {
                        open[index] = false;
                        let platform = adapter.platform().to_owned();
                        state.set_platform_state(&platform, "closed");
                        closed_platforms.push(platform);
                    }
                    Err(_elapsed) => {
                        poll_timeouts += 1;
                    }
                }
                if *shutdown.borrow() {
                    break 'outer;
                }
            }

            // Kanban home delivery: settle a finished pass, then start the
            // next one when due, over the adapters still open.
            if let Some(interval) = config.kanban_notify_interval {
                if notify_pass.as_ref().is_some_and(JoinHandle::is_finished)
                    && let Some(handle) = notify_pass.take()
                {
                    note_notify_outcome(handle.await, &mut last_deferred);
                }
                if notify_pass.is_none() && Instant::now() >= next_notify {
                    next_notify = Instant::now() + interval;
                    let serving: Vec<Arc<dyn PlatformAdapter>> = adapters
                        .iter()
                        .zip(open.iter())
                        .filter(|(_, is_open)| **is_open)
                        .map(|(adapter, _)| Arc::clone(adapter))
                        .collect();
                    if !serving.is_empty() {
                        let home = state.home().clone();
                        notify_pass = Some(tokio::spawn(async move {
                            let refs: Vec<&dyn PlatformAdapter> =
                                serving.iter().map(|adapter| adapter.as_ref()).collect();
                            tokio::time::timeout(
                                Duration::from_secs(KANBAN_NOTIFY_PASS_TIMEOUT_SECS),
                                deliver_kanban_home_events(&home, &refs),
                            )
                            .await
                            .ok()
                        }));
                    }
                }
            }

            // Sleep one tick, waking immediately on shutdown.
            tokio::select! {
                _ = tokio::time::sleep(config.tick) => {}
                changed = shutdown.changed() => {
                    if changed.is_err() || *shutdown.borrow() {
                        break 'outer;
                    }
                }
            }
        }

        // ---- Drain: stop accepting (loop already exited), finish
        // in-flight handlers up to the deadline, then close adapters.
        state.set_gateway_state(STATE_DRAINING);
        // A running delivery pass finishes (bounded) or is aborted
        // before any adapter closes; an aborted send is retried at the
        // next start because its cursor never moved.
        if let Some(mut handle) = notify_pass.take() {
            match tokio::time::timeout(config.adapter_shutdown_timeout, &mut handle).await {
                Ok(outcome) => note_notify_outcome(outcome, &mut last_deferred),
                Err(_elapsed) => {
                    handle.abort();
                    let _ = handle.await;
                    eprintln!(
                        "hermes-agent gateway: kanban notify: delivery pass cancelled at shutdown; \
                         undelivered events are retried at the next start"
                    );
                }
            }
        }
        let drained_platforms: Vec<String> = adapters
            .iter()
            .zip(open.iter())
            .filter(|(_, is_open)| **is_open)
            .map(|(adapter, _)| adapter.platform().to_owned())
            .collect();

        let deadline = Instant::now() + config.drain_deadline;
        let mut abandoned: usize = 0;
        while !tasks.is_empty() {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                abandoned = tasks.len();
                tasks.abort_all();
                break;
            }
            match tokio::time::timeout(remaining, tasks.join_next()).await {
                Ok(Some(Ok(()))) => {
                    completed += 1;
                    state.note_completed();
                }
                Ok(Some(Err(_join_error))) => {
                    handler_failures += 1;
                    state.note_handler_failure();
                    state.note_completed();
                }
                Ok(None) => break,
                Err(_elapsed) => {
                    abandoned = tasks.len();
                    tasks.abort_all();
                    break;
                }
            }
        }
        // Settle aborted tasks so counters reach zero before close.
        // Cancellations (our own abort_all) are not handler failures;
        // panics racing the deadline still count as failures.
        while let Some(outcome) = tasks.join_next().await {
            if let Err(join_error) = &outcome
                && !join_error.is_cancelled()
            {
                handler_failures += 1;
                state.note_handler_failure();
            }
            state.note_completed();
        }

        for adapter in &adapters {
            let _ = tokio::time::timeout(config.adapter_shutdown_timeout, adapter.shutdown()).await;
            state.set_platform_state(adapter.platform(), "closed");
        }

        DrainReport {
            received,
            completed,
            handler_failures,
            abandoned,
            ticks,
            poll_timeouts,
            closed_platforms,
            drained_platforms,
            drained_clean: abandoned == 0,
        }
    }
}

/// Log one finished delivery pass: deliveries and failures always,
/// pending (deferred) targets only when their count changes, so a
/// platform without an adapter is reported without flooding the log.
fn note_notify_outcome(
    outcome: Result<Option<HomeDeliveryReport>, tokio::task::JoinError>,
    last_deferred: &mut usize,
) {
    match outcome {
        Ok(Some(report)) => {
            if report.sent > 0 || report.failed > 0 || report.lost > 0 {
                eprintln!(
                    "hermes-agent gateway: kanban notify: {} sent, {} failed, {} changed \
                     subscription(s), {} ignored event(s)",
                    report.sent, report.failed, report.lost, report.ignored
                );
            }
            if report.deferred != *last_deferred {
                eprintln!(
                    "hermes-agent gateway: kanban notify: {} subscription(s) pending \
                     (no open adapter, not the configured home, or a thread the adapter \
                     cannot address)",
                    report.deferred
                );
                *last_deferred = report.deferred;
            }
        }
        Ok(None) => eprintln!(
            "hermes-agent gateway: kanban notify: delivery pass exceeded \
             {KANBAN_NOTIFY_PASS_TIMEOUT_SECS}s and was cancelled; retried next pass"
        ),
        Err(error) => {
            eprintln!("hermes-agent gateway: kanban notify: delivery pass failed: {error}")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_gateway::{AdapterError, OutboundMessage, ReceiptId};
    use std::collections::VecDeque;
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::time::Duration as StdDuration;

    type OrderLog = Arc<Mutex<Vec<String>>>;

    fn order_log() -> OrderLog {
        Arc::new(Mutex::new(Vec::new()))
    }

    fn inbound(text: &str) -> InboundMessage {
        InboundMessage {
            platform: "fake".to_owned(),
            chat_id: "c1".to_owned(),
            user_id: "u1".to_owned(),
            text: text.to_owned(),
            message_id: None,
            timestamp: 1.0,
        }
    }

    enum EmptyBehavior {
        /// next_inbound stays pending forever (long-poll adapter).
        Pending,
        /// next_inbound returns None (adapter closed itself).
        Closed,
    }

    struct FakeAdapter {
        platform: String,
        inbox: Mutex<VecDeque<InboundMessage>>,
        empty: EmptyBehavior,
        log: OrderLog,
    }

    impl FakeAdapter {
        fn new(
            platform: &str,
            msgs: Vec<InboundMessage>,
            empty: EmptyBehavior,
            log: OrderLog,
        ) -> Self {
            Self {
                platform: platform.to_owned(),
                inbox: Mutex::new(msgs.into()),
                empty,
                log,
            }
        }
    }

    #[async_trait]
    impl PlatformAdapter for FakeAdapter {
        fn platform(&self) -> &str {
            &self.platform
        }
        async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            self.log
                .lock()
                .expect("order lock")
                .push(format!("send:{}:{}", self.platform, msg.chat_id));
            Ok("receipt-1".to_owned())
        }
        async fn next_inbound(&self) -> Option<InboundMessage> {
            if let Some(msg) = self.inbox.lock().expect("inbox lock").pop_front() {
                return Some(msg);
            }
            match self.empty {
                EmptyBehavior::Pending => std::future::pending().await,
                EmptyBehavior::Closed => None,
            }
        }
        async fn shutdown(&self) {
            self.log
                .lock()
                .expect("order lock")
                .push(format!("adapter-shutdown:{}", self.platform));
        }
    }

    struct RecordingHandler {
        log: OrderLog,
        delay: StdDuration,
        panic_on: Option<String>,
        hang_on: Option<String>,
    }

    #[async_trait]
    impl InboundHandler for RecordingHandler {
        async fn handle(&self, msg: InboundMessage) {
            if self.panic_on.as_deref() == Some(msg.text.as_str()) {
                panic!("handler boom on {}", msg.text);
            }
            if self.hang_on.as_deref() == Some(msg.text.as_str()) {
                std::future::pending::<()>().await;
            }
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            self.log
                .lock()
                .expect("order lock")
                .push(format!("handled:{}", msg.text));
        }
    }

    fn test_config() -> SupervisorConfig {
        SupervisorConfig {
            tick: StdDuration::from_millis(5),
            poll_timeout: StdDuration::from_millis(20),
            drain_deadline: StdDuration::from_secs(2),
            adapter_shutdown_timeout: StdDuration::from_millis(200),
            kanban_notify_interval: None,
        }
    }

    async fn wait_until(mut check: impl FnMut() -> bool, what: &str) {
        for _ in 0..400 {
            if check() {
                return;
            }
            tokio::time::sleep(StdDuration::from_millis(5)).await;
        }
        panic!("timed out waiting for {what}");
    }

    #[tokio::test]
    async fn drain_waits_for_inflight_before_closing_adapters() {
        let log = order_log();
        let adapter: Box<dyn PlatformAdapter> = Box::new(FakeAdapter::new(
            "fake",
            vec![inbound("hello")],
            EmptyBehavior::Pending,
            Arc::clone(&log),
        ));
        let handler: Arc<dyn InboundHandler> = Arc::new(RecordingHandler {
            log: Arc::clone(&log),
            delay: StdDuration::from_millis(150),
            panic_on: None,
            hang_on: None,
        });
        let state = Arc::new(RuntimeState::new(
            777,
            PathBuf::from("/tmp/hermes-sup-test"),
        ));
        let (shutdown_tx, shutdown_rx) = shutdown_pair();
        let supervisor = Supervisor::new(vec![adapter], handler, test_config());
        let run = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown_rx));

        wait_until(|| state.inflight() == 1, "handler in flight").await;
        let _ = shutdown_tx.send(true);
        let report = run.await.expect("supervisor finished");

        assert!(report.drained_clean, "clean drain expected: {report:?}");
        assert_eq!(report.received, 1);
        assert_eq!(report.completed, 1);
        assert_eq!(report.handler_failures, 0);
        assert_eq!(report.drained_platforms, vec!["fake".to_owned()]);
        let entries = log.lock().expect("order lock").clone();
        assert_eq!(
            entries,
            vec![
                "handled:hello".to_owned(),
                "adapter-shutdown:fake".to_owned()
            ],
            "in-flight must complete before adapter shutdown"
        );
        assert_eq!(state.inflight(), 0);
    }

    #[tokio::test]
    async fn closed_adapter_leaves_poll_set_and_is_reported() {
        let log = order_log();
        let adapter: Box<dyn PlatformAdapter> = Box::new(FakeAdapter::new(
            "gone",
            Vec::new(),
            EmptyBehavior::Closed,
            Arc::clone(&log),
        ));
        let handler: Arc<dyn InboundHandler> = Arc::new(RecordingHandler {
            log: Arc::clone(&log),
            delay: StdDuration::ZERO,
            panic_on: None,
            hang_on: None,
        });
        let state = Arc::new(RuntimeState::new(
            778,
            PathBuf::from("/tmp/hermes-sup-test"),
        ));
        let (shutdown_tx, shutdown_rx) = shutdown_pair();
        let supervisor = Supervisor::new(vec![adapter], handler, test_config());
        let run = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown_rx));

        wait_until(
            || state.platforms().get("gone").map(String::as_str) == Some("closed"),
            "adapter marked closed",
        )
        .await;
        let _ = shutdown_tx.send(true);
        let report = run.await.expect("supervisor finished");
        assert_eq!(report.closed_platforms, vec!["gone".to_owned()]);
        assert!(report.drained_platforms.is_empty());
        assert!(report.drained_clean);
    }

    #[tokio::test]
    async fn handler_panic_is_contained_and_counted() {
        let log = order_log();
        let adapter: Box<dyn PlatformAdapter> = Box::new(FakeAdapter::new(
            "fake",
            vec![inbound("boom"), inbound("fine")],
            EmptyBehavior::Pending,
            Arc::clone(&log),
        ));
        let handler: Arc<dyn InboundHandler> = Arc::new(RecordingHandler {
            log: Arc::clone(&log),
            delay: StdDuration::ZERO,
            panic_on: Some("boom".to_owned()),
            hang_on: None,
        });
        let state = Arc::new(RuntimeState::new(
            779,
            PathBuf::from("/tmp/hermes-sup-test"),
        ));
        let (shutdown_tx, shutdown_rx) = shutdown_pair();
        let supervisor = Supervisor::new(vec![adapter], handler, test_config());
        let run = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown_rx));

        wait_until(
            || state.completed() >= 1 && state.handler_failures() >= 1,
            "both handled",
        )
        .await;
        let _ = shutdown_tx.send(true);
        let report = run.await.expect("supervisor finished");
        assert_eq!(report.handler_failures, 1);
        assert_eq!(report.completed, 1);
        assert_eq!(report.received, 2);
    }

    #[tokio::test]
    async fn drain_deadline_abandons_stragglers_then_closes() {
        let log = order_log();
        let adapter: Box<dyn PlatformAdapter> = Box::new(FakeAdapter::new(
            "fake",
            vec![inbound("hang")],
            EmptyBehavior::Pending,
            Arc::clone(&log),
        ));
        let handler: Arc<dyn InboundHandler> = Arc::new(RecordingHandler {
            log: Arc::clone(&log),
            delay: StdDuration::ZERO,
            panic_on: None,
            hang_on: Some("hang".to_owned()),
        });
        let mut config = test_config();
        config.drain_deadline = StdDuration::from_millis(100);
        let state = Arc::new(RuntimeState::new(
            780,
            PathBuf::from("/tmp/hermes-sup-test"),
        ));
        let (shutdown_tx, shutdown_rx) = shutdown_pair();
        let supervisor = Supervisor::new(vec![adapter], handler, config);
        let run = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown_rx));

        wait_until(|| state.inflight() == 1, "hanging handler in flight").await;
        let started = Instant::now();
        let _ = shutdown_tx.send(true);
        let report = tokio::time::timeout(StdDuration::from_secs(5), run)
            .await
            .expect("run bounded by drain deadline")
            .expect("supervisor finished");
        assert!(started.elapsed() < StdDuration::from_secs(2));
        assert!(!report.drained_clean);
        assert_eq!(report.abandoned, 1);
        assert_eq!(report.completed, 0);
        let entries = log.lock().expect("order lock").clone();
        assert!(
            entries.iter().any(|e| e == "adapter-shutdown:fake"),
            "adapter still closed after abandon: {entries:?}"
        );
    }

    #[tokio::test]
    async fn poll_timeouts_are_counted_not_fatal() {
        let log = order_log();
        let adapter: Box<dyn PlatformAdapter> = Box::new(FakeAdapter::new(
            "quiet",
            Vec::new(),
            EmptyBehavior::Pending,
            Arc::clone(&log),
        ));
        let handler: Arc<dyn InboundHandler> = Arc::new(RecordingHandler {
            log: Arc::clone(&log),
            delay: StdDuration::ZERO,
            panic_on: None,
            hang_on: None,
        });
        let state = Arc::new(RuntimeState::new(
            781,
            PathBuf::from("/tmp/hermes-sup-test"),
        ));
        let (shutdown_tx, shutdown_rx) = shutdown_pair();
        let supervisor = Supervisor::new(vec![adapter], handler, test_config());
        let run = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown_rx));

        tokio::time::sleep(StdDuration::from_millis(120)).await;
        let _ = shutdown_tx.send(true);
        let report = run.await.expect("supervisor finished");
        assert!(report.poll_timeouts >= 1, "expected timeouts: {report:?}");
        assert!(report.ticks >= 1);
        assert_eq!(report.received, 0);
    }

    #[tokio::test]
    async fn supervisor_delivers_kanban_home_events_through_open_adapters() {
        use hermes_kanban::{CreateTask, KanbanDb};

        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join("config.yaml"),
            "platforms:\n  live:\n    home_channel:\n      chat_id: \"111\"\n  \
             gone:\n    home_channel:\n      chat_id: \"222\"\n",
        )
        .expect("write config");
        let db = KanbanDb::open(&home.join("kanban.db")).expect("open board");
        let task = db
            .create_task(
                &CreateTask {
                    title: "Wire it".to_owned(),
                    ..CreateTask::default()
                },
                1_700_000_000,
            )
            .expect("task")
            .id;
        for (platform, chat) in [("live", "111"), ("gone", "222")] {
            assert!(
                db.subscribe_home(&task, platform, chat, "", "default", 1_700_000_000)
                    .expect("subscribe")
            );
        }
        let start = db.list_notify_subs(Some(&task)).expect("subs")[0].last_event_id;
        let event = db
            .with_connection(|conn| {
                conn.execute(
                    "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) \
                     VALUES (?1, NULL, 'completed', '{\"summary\":\"ok\"}', 1700000001)",
                    [task.as_str()],
                )?;
                Ok(conn.last_insert_rowid())
            })
            .expect("event");
        let cursor_of = |platform: &str| {
            db.list_notify_subs(Some(&task))
                .expect("subs")
                .into_iter()
                .find(|s| s.platform == platform)
                .expect("row")
                .last_event_id
        };

        let log = order_log();
        let live: Box<dyn PlatformAdapter> = Box::new(FakeAdapter::new(
            "live",
            Vec::new(),
            EmptyBehavior::Pending,
            Arc::clone(&log),
        ));
        let gone: Box<dyn PlatformAdapter> = Box::new(FakeAdapter::new(
            "gone",
            Vec::new(),
            EmptyBehavior::Closed,
            Arc::clone(&log),
        ));
        let handler: Arc<dyn InboundHandler> = Arc::new(RecordingHandler {
            log: Arc::clone(&log),
            delay: StdDuration::ZERO,
            panic_on: None,
            hang_on: None,
        });
        let mut config = test_config();
        config.kanban_notify_interval = Some(StdDuration::from_millis(10));
        let state = Arc::new(RuntimeState::new(782, home.to_path_buf()));
        let (shutdown_tx, shutdown_rx) = shutdown_pair();
        let supervisor = Supervisor::new(vec![live, gone], handler, config);
        let run = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown_rx));

        wait_until(|| cursor_of("live") == event, "live home delivered").await;
        // Several more passes run; none may resend or touch the closed one.
        tokio::time::sleep(StdDuration::from_millis(100)).await;
        let _ = shutdown_tx.send(true);
        let report = run.await.expect("supervisor finished");
        assert_eq!(report.closed_platforms, vec!["gone".to_owned()]);

        let entries = log.lock().expect("order lock").clone();
        let sends: Vec<&String> = entries.iter().filter(|e| e.starts_with("send:")).collect();
        assert_eq!(sends, vec!["send:live:111"], "{entries:?}");
        assert_eq!(cursor_of("gone"), start, "closed adapter never used");
        let last_send = entries
            .iter()
            .position(|e| e.starts_with("send:"))
            .expect("send");
        let first_close = entries
            .iter()
            .position(|e| e.starts_with("adapter-shutdown:"))
            .expect("close");
        assert!(last_send < first_close, "delivery precedes adapter close");
    }
}
