//! Supervision loop over a registry of frozen-contract adapters
//! (`hermes_gateway::PlatformAdapter`, F3a — signatures owned by
//! `hermes-gateway`, never redefined here), with ordered admission.
//!
//! Model:
//! - **Recovery** comes first: [`InboundHandler::recover`] runs in its own
//!   task and hands over the Work a previous process left, and no adapter
//!   is polled before it returned. That Work counts like the Work of an
//!   event and never takes a slot reserved for control events; what does
//!   not fit waits for a free slot.
//! - **One receive loop per adapter**, owned in a `JoinSet`. Each loop
//!   polls `next_event`, bounded by `config.poll_timeout` (a timeout is
//!   a counted non-event: the platform is still open). It hands one
//!   event plus a completion signal to the admission loop and does not
//!   poll that adapter again until the event is settled, so an idle
//!   adapter never delays a ready one and no adapter races ahead of its
//!   own acknowledgment. `None` closes only that platform.
//! - **One admission loop** (this task) takes events in arrival order
//!   and, for each one: rejects an event whose platform or route does
//!   not match the adapter that produced it; refuses it with retryable
//!   backpressure when work capacity is full (before any durable
//!   acceptance); otherwise runs [`InboundHandler::accept`] in its own
//!   task and awaits it before admitting anything else. The adapter's
//!   `settled` is then called exactly once with whether acceptance
//!   succeeded, and only after that is any returned [`Work`] spawned.
//!   Acceptance is serial; only Work runs concurrently.
//! - **Work** runs in a tracked task set, capped at
//!   `config.work_cap` (default [`MAX_CONCURRENT_WORK`]) per supervisor,
//!   which serves one profile. The top `config.control_reserve` slots
//!   are kept for control events (callbacks and slash commands), so an
//!   approval or `/stop` still gets through when ordinary work is full.
//!   A panicking Work or acceptance is counted and contained.
//! - The watchdog tick (`config.tick`) and the shutdown watch work as
//!   before; kanban home delivery passes (K19b) start on the tick, over
//!   the adapters still open, at most one at a time, each bounded by
//!   [`KANBAN_NOTIFY_PASS_TIMEOUT_SECS`].
//! - **Shutdown** (watch flag set): receive loops stop polling; a
//!   running acceptance gets until the drain deadline and is aborted
//!   (settled false, outcome logged as uncertain) past it; every event
//!   still waiting unaccepted is settled false; open adapters are
//!   quiesced (each bounded by `config.adapter_shutdown_timeout`);
//!   receive loops are joined; a running delivery pass finishes or is
//!   aborted; Work drains until `config.drain_deadline` (measured from
//!   the start of shutdown) and stragglers are aborted and joined; then
//!   `shutdown()` is called on every adapter, each bounded by
//!   `config.adapter_shutdown_timeout`. A [`DrainReport`] is returned.
//! - **Supervised** ([`Supervisor::run_supervised`]) is the same loop for
//!   one profile of a daemon that serves several. The daemon's coordinator
//!   owns what they share: it moves the gateway state, it closes every
//!   adapter once, after the last send of any kind, and one drain deadline
//!   holds for all. The supervisor reports platform states under its own
//!   profile and says when recovery and intake are over.
//!
//! Settlement is negative for every event that was not durably
//! accepted, so a platform with acknowledgments (a webhook ack barrier,
//! a polling offset) redelivers it. Work aborted at the drain deadline
//! may hold a committed claim; the claim's durable record is left in
//! place for recovery at the next start and the abort is logged.
//!
//! Caveat: `next_event` must be cancel safe (adapter contract): a
//! timed-out or shutdown-cancelled poll drops that future.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use hermes_gateway::messaging::LiveState;
use hermes_gateway::{Event, InboundMessage, PlatformAdapter};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::{JoinError, JoinHandle, JoinSet};
use tokio::time::{Instant, MissedTickBehavior};

use crate::kanban_notify_driver::{
    HomeDeliveryReport, KANBAN_NOTIFY_INTERVAL_SECS, deliver_kanban_home_events,
};
use crate::state::{RuntimeState, STATE_DRAINING, STATE_RUNNING};

/// Upper bound on one kanban home delivery pass, in seconds. Each send
/// is bounded on its own; this caps a pass that meets many slow sends.
pub const KANBAN_NOTIFY_PASS_TIMEOUT_SECS: u64 = 120;

/// Default cap on concurrently running [`Work`] per supervisor (one
/// supervisor serves one profile).
pub const MAX_CONCURRENT_WORK: usize = 256;

/// Default number of Work slots, out of the cap, that only control
/// events (callbacks and slash commands) may use, so approvals and
/// stops are still acknowledged when ordinary work is full.
pub const CONTROL_WORK_RESERVE: usize = 16;

/// Work admitted for one inbound event; runs concurrently with other
/// Work, after the event was settled.
pub type Work = std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'static>>;

/// Local handler seam: consumes one normalised inbound event.
/// Implementations must not panic on odd input, but a panic in either
/// method is contained by the supervisor.
#[async_trait]
pub trait InboundHandler: Send + Sync + 'static {
    /// Handle one inbound message to completion.
    async fn handle(&self, msg: InboundMessage);

    /// Durably accept one event, in arrival order, before any of its
    /// work runs. `Ok(Some(work))` is accepted with work to run,
    /// `Ok(None)` is accepted and already complete (for example a
    /// duplicate), and `Err` is a refusal with a fixed, nonsecret
    /// diagnostic. The adapter is settled with `result.is_ok()`.
    /// Default: accept everything and run [`Self::handle`] as Work.
    async fn accept(self: Arc<Self>, event: Event) -> Result<Option<Work>, &'static str> {
        Ok(Some(Box::pin(async move { self.handle(event.msg).await })))
    }

    /// The Work a previous process left behind. Called once, before any
    /// adapter is polled. It returns only when what was left is safe to
    /// build on, so it may try again for as long as that takes; a shutdown
    /// drops it. Default: nothing was left.
    async fn recover(self: Arc<Self>) -> Vec<Work> {
        Vec::new()
    }

    /// Work a refused acceptance made necessary without accepting
    /// anything, such as draining the backlog the event did not fit
    /// behind. Called after each refusal; what it returns is not returned
    /// again. Default: none.
    fn owed(self: Arc<Self>) -> Vec<Work> {
        Vec::new()
    }
}

/// Tunables for the supervision loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SupervisorConfig {
    /// Watchdog cadence (watchdog notify, kanban scheduling).
    pub tick: Duration,
    /// Bound on one `next_event` poll per adapter.
    pub poll_timeout: Duration,
    /// Max wait, from the start of shutdown, for a running acceptance
    /// and in-flight Work.
    pub drain_deadline: Duration,
    /// Bound on each adapter's `quiesce()` and `shutdown()` call, on
    /// the wait for receive loops to stop, and on the wait for a
    /// running kanban delivery pass at shutdown.
    pub adapter_shutdown_timeout: Duration,
    /// Cadence of kanban home delivery passes; `None` disables them.
    pub kanban_notify_interval: Option<Duration>,
    /// Max concurrently running Work.
    pub work_cap: usize,
    /// Work slots, out of `work_cap`, reserved for control events.
    pub control_reserve: usize,
}

impl Default for SupervisorConfig {
    fn default() -> Self {
        Self {
            tick: Duration::from_millis(200),
            poll_timeout: Duration::from_secs(2),
            drain_deadline: Duration::from_secs(10),
            adapter_shutdown_timeout: Duration::from_secs(5),
            kanban_notify_interval: Some(Duration::from_secs(KANBAN_NOTIFY_INTERVAL_SECS)),
            work_cap: MAX_CONCURRENT_WORK,
            control_reserve: CONTROL_WORK_RESERVE,
        }
    }
}

/// Outcome of one `Supervisor::run` (always after drain + close), or of
/// several, merged by [`DrainReport::absorb`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrainReport {
    /// Events taken from adapters (accepted or not).
    pub received: usize,
    /// Inputs finished cleanly: Work that completed, recovered Work
    /// included, plus inputs whose acceptance returned no Work.
    pub completed: usize,
    /// Work or acceptance tasks that panicked.
    pub handler_failures: usize,
    /// In-flight Work abandoned at the drain deadline.
    pub abandoned: usize,
    /// Watchdog ticks elapsed while running.
    pub ticks: u64,
    /// Polls that hit `poll_timeout` (adapter still open).
    pub poll_timeouts: u64,
    /// Platforms whose `next_event` returned `None` (or whose receive
    /// loop failed), in close order.
    pub closed_platforms: Vec<String>,
    /// Platforms still open when shutdown began (closed by drain).
    pub drained_platforms: Vec<String>,
    /// True when every in-flight Work finished before the deadline.
    pub drained_clean: bool,
}

impl Default for DrainReport {
    /// Nothing ran, so nothing was left behind.
    fn default() -> Self {
        Self {
            received: 0,
            completed: 0,
            handler_failures: 0,
            abandoned: 0,
            ticks: 0,
            poll_timeouts: 0,
            closed_platforms: Vec::new(),
            drained_platforms: Vec::new(),
            drained_clean: true,
        }
    }
}

impl DrainReport {
    /// Add the report of the supervisor of `profile`. Counters add up and
    /// the whole is clean only when every part is. The platforms of a named
    /// profile are listed as `<profile>/<platform>`, so that two bots of one
    /// platform stay apart; those of the default profile keep their id.
    pub fn absorb(&mut self, profile: &str, part: DrainReport) {
        let qualified = |platforms: Vec<String>| {
            platforms.into_iter().map(move |platform| {
                if profile == hermes_home::DEFAULT_PROFILE {
                    platform
                } else {
                    format!("{profile}/{platform}")
                }
            })
        };
        self.received += part.received;
        self.completed += part.completed;
        self.handler_failures += part.handler_failures;
        self.abandoned += part.abandoned;
        self.ticks += part.ticks;
        self.poll_timeouts += part.poll_timeouts;
        self.closed_platforms
            .extend(qualified(part.closed_platforms));
        self.drained_platforms
            .extend(qualified(part.drained_platforms));
        self.drained_clean &= part.drained_clean;
    }
}

/// Shutdown signal shared with the binary's signal handlers.
pub type ShutdownSender = watch::Sender<bool>;
/// Receiver end handed to the supervisor loop.
pub type ShutdownReceiver = watch::Receiver<bool>;

/// Create a shutdown watch pair, initially `false` (running).
pub fn shutdown_pair() -> (ShutdownSender, ShutdownReceiver) {
    watch::channel(false)
}

/// What ties a supervisor to the coordinator of a daemon that runs one for
/// each profile. Both notices are also over when the supervisor drops them
/// unsent, because it stopped before it came that far.
pub struct Supervised {
    /// The profile's home; its platform states are recorded there.
    pub home: PathBuf,
    /// When draining ends, for every supervisor of the daemon and for the
    /// coordinator: whoever sees the shutdown first sets it.
    pub deadline: Arc<OnceLock<Instant>>,
    /// Sent once what a previous process left is in hand, so that new sends
    /// may start.
    pub recovered: oneshot::Sender<()>,
    /// Sent during the shutdown once nothing more is taken in.
    pub quiesced: oneshot::Sender<()>,
}

/// Supervisor over one profile's adapters and handler.
pub struct Supervisor {
    adapters: Vec<Arc<dyn PlatformAdapter>>,
    handler: Arc<dyn InboundHandler>,
    config: SupervisorConfig,
}

impl Supervisor {
    /// New supervisor over an already-built, owned adapter registry.
    pub fn new(
        adapters: Vec<Box<dyn PlatformAdapter>>,
        handler: Arc<dyn InboundHandler>,
        config: SupervisorConfig,
    ) -> Self {
        Self::shared(
            adapters.into_iter().map(Arc::from).collect(),
            handler,
            config,
        )
    }

    /// New supervisor over shared adapter instances (the same live
    /// instances also used for replies and cron delivery).
    pub fn shared(
        adapters: Vec<Arc<dyn PlatformAdapter>>,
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
    /// after in-flight Work finishes or the drain deadline hits.
    pub async fn run(self, state: Arc<RuntimeState>, shutdown: ShutdownReceiver) -> DrainReport {
        for adapter in &self.adapters {
            state.set_platform_state(adapter.platform(), "running");
        }
        if !*shutdown.borrow() {
            state.set_gateway_state(STATE_RUNNING);
        }
        let closing = self.adapters.clone();
        let config = self.config;
        let report = self.supervise(Arc::clone(&state), shutdown, None).await;
        for adapter in &closing {
            if tokio::time::timeout(config.adapter_shutdown_timeout, adapter.shutdown())
                .await
                .is_err()
            {
                eprintln!(
                    "hermes-agent gateway: {}: adapter shutdown exceeded its bound",
                    adapter.platform()
                );
            }
            let failed = state
                .platforms()
                .get(adapter.platform())
                .is_some_and(|word| word == "failed");
            if !failed {
                state.set_platform_state(adapter.platform(), "closed");
            }
        }
        report
    }

    /// Run over adapters that the coordinator behind `link` has started and
    /// will close: until `shutdown` flips true, then drain. The adapters
    /// still send when this returns, and the gateway state is untouched.
    pub async fn run_supervised(
        self,
        state: Arc<RuntimeState>,
        shutdown: ShutdownReceiver,
        link: Supervised,
    ) -> DrainReport {
        self.supervise(state, shutdown, Some(link)).await
    }

    /// The loop and the drain, up to the point where adapters may close.
    async fn supervise(
        self,
        state: Arc<RuntimeState>,
        mut shutdown: ShutdownReceiver,
        link: Option<Supervised>,
    ) -> DrainReport {
        let Supervisor {
            adapters,
            handler,
            config,
        } = self;
        let coordinated = link.is_some();
        let (home, shared_deadline, recovered, quiesced) = match link {
            Some(link) => (
                Some(link.home),
                link.deadline,
                Some(link.recovered),
                Some(link.quiesced),
            ),
            None => (None, Arc::default(), None, None),
        };
        // Already shutting down before we start: receive nothing.
        let stopping_at_start = *shutdown.borrow();

        let counters = Arc::new(ReceiveCounters::default());
        // Each receive loop has at most one event outstanding plus its
        // final `Ended` notice, so sends never wait on capacity.
        let (inbound_tx, inbound_rx) = mpsc::channel(adapters.len().saturating_mul(2).max(1));
        let mut admission = Admission::new(
            adapters.clone(),
            handler,
            config,
            Arc::clone(&state),
            home,
            inbound_rx,
        );
        let mut tick = tokio::time::interval(config.tick);
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        let mut ticks: u64 = 0;

        // Nothing new is received before what was left is in hand.
        let mut stopping = stopping_at_start;
        if !stopping {
            let mut recovery = tokio::spawn(Arc::clone(&admission.handler).recover());
            loop {
                tokio::select! {
                    biased;
                    changed = shutdown.changed() => {
                        if changed.is_err() || *shutdown.borrow() {
                            // It leaves nothing half done: what it did not
                            // hand over is found again at the next start.
                            recovery.abort();
                            stopping = true;
                            break;
                        }
                    }
                    _ = tick.tick() => {
                        ticks += 1;
                        watchdog_tick();
                        admission.report_live();
                    }
                    outcome = &mut recovery => {
                        admission.take_recovered(outcome);
                        break;
                    }
                }
            }
        }
        if !stopping {
            if let Some(recovered) = recovered {
                // Nobody waits for it when the coordinator is stopping.
                let _ = recovered.send(());
            }
            for (index, adapter) in adapters.iter().enumerate() {
                let receiver = Receiver {
                    index,
                    adapter: Arc::clone(adapter),
                    inbound: inbound_tx.clone(),
                    shutdown: shutdown.clone(),
                    state: Arc::clone(&state),
                    counters: Arc::clone(&counters),
                    poll_timeout: config.poll_timeout,
                    backoff: config.tick,
                };
                let handle = admission.receivers.spawn(receive_loop(receiver));
                admission.receiver_ids.insert(handle.id(), index);
                admission.ended[index] = false;
            }
        }
        drop(inbound_tx);

        let mut notify_pass: Option<JoinHandle<Option<HomeDeliveryReport>>> = None;
        // The first pass waits one poll window so every receive loop
        // can report an adapter that closed at once before it is used.
        let mut next_notify = Instant::now() + config.poll_timeout;
        let mut last_deferred: usize = 0;
        let mut inbound_open = !stopping;

        if !stopping {
            loop {
                tokio::select! {
                    biased;
                    changed = shutdown.changed() => {
                        if changed.is_err() || *shutdown.borrow() {
                            break;
                        }
                    }
                    _ = tick.tick() => {
                        ticks += 1;
                        watchdog_tick();
                        admission.report_live();
                        if let Some(interval) = config.kanban_notify_interval {
                            if notify_pass.as_ref().is_some_and(JoinHandle::is_finished)
                                && let Some(handle) = notify_pass.take()
                            {
                                note_notify_outcome(handle.await, &mut last_deferred);
                            }
                            if notify_pass.is_none() && Instant::now() >= next_notify {
                                next_notify = Instant::now() + interval;
                                let serving = admission.open_adapters();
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
                    }
                    outcome = join_pending(&mut admission.pending), if admission.pending.is_some() => {
                        if let Some(pending) = admission.pending.take() {
                            admission.finish_accept(pending, outcome).await;
                        }
                    }
                    finished = admission.work.join_next(), if !admission.work.is_empty() => {
                        if let Some(outcome) = finished {
                            admission.note_work_exit(outcome);
                            admission.start_held();
                        }
                    }
                    joined = admission.receivers.join_next_with_id(), if !admission.receivers.is_empty() => {
                        if let Some(joined) = joined {
                            admission.note_receiver_exit(joined);
                        }
                    }
                    message = admission.inbound.recv(), if inbound_open && admission.pending.is_none() => {
                        match message {
                            Some(message) => admission.on_inbound(message).await,
                            None => inbound_open = false,
                        }
                    }
                }
            }
        }

        // ---- Shutdown: stop receiving, settle what was not accepted,
        // quiesce, join receives, then drain Work.
        if coordinated {
            for adapter in admission.open_adapters() {
                admission.report(adapter.platform(), STATE_DRAINING);
            }
        } else {
            state.set_gateway_state(STATE_DRAINING);
        }
        let drain_deadline =
            *shared_deadline.get_or_init(|| Instant::now() + config.drain_deadline);

        // A running acceptance may be committing a durable claim: give
        // it the drain window rather than cutting it mid-write.
        if let Some(mut pending) = admission.pending.take() {
            let outcome = match tokio::time::timeout_at(drain_deadline, &mut pending.handle).await {
                Ok(outcome) => outcome,
                Err(_elapsed) => {
                    pending.handle.abort();
                    (&mut pending.handle).await
                }
            };
            admission.finish_accept(pending, outcome).await;
        }
        admission.refuse_unaccepted().await;
        admission.quiesce_open().await;
        admission.join_receivers().await;
        if let Some(quiesced) = quiesced {
            // Nobody waits for it when the coordinator gave up waiting.
            let _ = quiesced.send(());
        }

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
        let drained_platforms: Vec<String> = admission
            .open_adapters()
            .iter()
            .map(|adapter| adapter.platform().to_owned())
            .collect();

        let abandoned = admission.drain_work(drain_deadline).await;

        DrainReport {
            received: counters.received.load(Ordering::SeqCst),
            completed: admission.completed,
            handler_failures: admission.handler_failures,
            abandoned,
            ticks,
            poll_timeouts: counters.poll_timeouts.load(Ordering::SeqCst),
            closed_platforms: admission.closed_platforms,
            drained_platforms,
            drained_clean: abandoned == 0,
        }
    }
}

/// Tell the service manager that the loop is alive. Best-effort: a notify
/// transport failure must never kill the supervision loop.
pub(crate) fn watchdog_tick() {
    #[cfg(all(target_os = "linux", feature = "systemd"))]
    let _ = crate::systemd::notify_watchdog_tick();
}

/// Counters the receive loops update directly.
#[derive(Default)]
struct ReceiveCounters {
    received: AtomicUsize,
    poll_timeouts: AtomicU64,
}

/// What a receive loop hands to the admission loop.
enum Inbound {
    /// One event and the signal that releases its receive loop.
    Event {
        index: usize,
        event: Box<Event>,
        done: oneshot::Sender<Admitted>,
    },
    /// The receive loop's last message: it stopped (`closed: false`)
    /// or its adapter returned `None` (`closed: true`).
    Ended { index: usize, closed: bool },
}

/// How the admission loop released a receive loop. In both cases the
/// event was already settled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Admitted {
    /// Settled (accepted or refused): poll again.
    Settled,
    /// Refused for capacity: wait one tick before polling again, so a
    /// platform that redelivers at once does not spin.
    Backpressure,
}

type AcceptOutcome = Result<Result<Option<Work>, &'static str>, JoinError>;

/// One acceptance running in its own task.
struct PendingAccept {
    index: usize,
    event_id: String,
    done: oneshot::Sender<Admitted>,
    handle: JoinHandle<Result<Option<Work>, &'static str>>,
}

/// Await the running acceptance; pending forever when there is none
/// (the select guard never polls it then).
async fn join_pending(pending: &mut Option<PendingAccept>) -> AcceptOutcome {
    match pending {
        Some(pending) => (&mut pending.handle).await,
        None => std::future::pending().await,
    }
}

/// Whether an event is a control acknowledgment that may use the
/// reserved Work slots: an inline callback, or a slash command (stop,
/// approve, deny and the other text controls).
fn is_control(event: &Event) -> bool {
    event.callback.is_some() || event.msg.text.trim_start().starts_with('/')
}

/// The single admission loop's state.
struct Admission {
    adapters: Vec<Arc<dyn PlatformAdapter>>,
    handler: Arc<dyn InboundHandler>,
    config: SupervisorConfig,
    state: Arc<RuntimeState>,
    /// The profile whose platform states these are; `None` is the daemon's
    /// own.
    home: Option<PathBuf>,
    inbound: mpsc::Receiver<Inbound>,
    receivers: JoinSet<()>,
    receiver_ids: HashMap<tokio::task::Id, usize>,
    /// Receive loop finished (stopped, closed or failed).
    ended: Vec<bool>,
    /// Platform still open (its adapter has not returned `None`).
    open: Vec<bool>,
    closed_platforms: Vec<String>,
    pending: Option<PendingAccept>,
    work: JoinSet<()>,
    /// Recovered or owed Work that waits for a slot. Never locked: the
    /// mutex only lets `&Admission` be held across an await, which Work
    /// alone, not being `Sync`, would forbid.
    held: Mutex<VecDeque<Work>>,
    completed: usize,
    handler_failures: usize,
    /// A capacity refusal was logged and no event was admitted since.
    backpressure_logged: bool,
}

/// Fixed status word for a live connection state. Only these
/// words ever reach status: no diagnostics, ids, or URLs.
fn live_word(state: LiveState) -> &'static str {
    match state {
        LiveState::Starting => "starting",
        LiveState::Running => "running",
        LiveState::Reconnecting => "reconnecting",
        LiveState::Failed => "failed",
        LiveState::Closed => "closed",
    }
}

impl Admission {
    fn new(
        adapters: Vec<Arc<dyn PlatformAdapter>>,
        handler: Arc<dyn InboundHandler>,
        config: SupervisorConfig,
        state: Arc<RuntimeState>,
        home: Option<PathBuf>,
        inbound: mpsc::Receiver<Inbound>,
    ) -> Self {
        let count = adapters.len();
        Self {
            adapters,
            handler,
            config,
            state,
            home,
            inbound,
            receivers: JoinSet::new(),
            receiver_ids: HashMap::new(),
            ended: vec![true; count],
            open: vec![true; count],
            closed_platforms: Vec::new(),
            pending: None,
            work: JoinSet::new(),
            held: Mutex::default(),
            completed: 0,
            handler_failures: 0,
            backpressure_logged: false,
        }
    }

    fn platform(&self, index: usize) -> &str {
        self.adapters[index].platform()
    }

    /// Record the state of one of the profile's platforms.
    fn report(&self, platform: &str, platform_state: &str) {
        match &self.home {
            Some(home) => self
                .state
                .set_profile_platform(home, platform, platform_state),
            None => self.state.set_platform_state(platform, platform_state),
        }
    }

    /// Record one platform's word, except that a recorded `failed`
    /// is never overwritten by `closed`: a permanent intake exit
    /// must not hide the failure it closed with.
    fn report_word(&self, platform: &str, word: &str) {
        if word == "closed" {
            let current = match &self.home {
                Some(home) => self.state.profile_platforms(home).get(platform).cloned(),
                None => self.state.platforms().get(platform).cloned(),
            };
            if current.as_deref() == Some("failed") {
                return;
            }
        }
        self.report(platform, word);
    }

    /// Project every adapter's live word, if it reports one.
    /// Legacy adapters (`None`) keep whatever earlier reporting
    /// wrote.
    fn report_live(&self) {
        for adapter in &self.adapters {
            if let Some(live) = adapter.live_state() {
                self.report_word(adapter.platform(), live_word(live));
            }
        }
    }

    /// How much Work that is not for a control event may run.
    fn ordinary_limit(&self) -> usize {
        let config = &self.config;
        config.work_cap.saturating_sub(config.control_reserve)
    }

    /// Take over what [`InboundHandler::recover`] found.
    fn take_recovered(&mut self, outcome: Result<Vec<Work>, JoinError>) {
        match outcome {
            Ok(work) => self.hold(work),
            Err(_panicked) => {
                self.handler_failures += 1;
                self.state.note_handler_failure();
                eprintln!(
                    "hermes-agent gateway: recovery panicked; what a previous process left is \
                     not resumed"
                );
            }
        }
    }

    /// Run Work no event of this process brought, as slots allow.
    fn hold(&mut self, work: Vec<Work>) {
        self.held_mut().extend(work);
        self.start_held();
    }

    fn held_mut(&mut self) -> &mut VecDeque<Work> {
        self.held.get_mut().unwrap_or_else(PoisonError::into_inner)
    }

    fn start_held(&mut self) {
        while self.work.len() < self.ordinary_limit() {
            let Some(work) = self.held_mut().pop_front() else {
                return;
            };
            // Balanced by `note_work_exit`, like an event's.
            self.state.note_received();
            self.work.spawn(work);
        }
    }

    fn open_adapters(&self) -> Vec<Arc<dyn PlatformAdapter>> {
        self.adapters
            .iter()
            .zip(self.open.iter())
            .filter(|(_, is_open)| **is_open)
            .map(|(adapter, _)| Arc::clone(adapter))
            .collect()
    }

    /// The single settlement point for events that reached admission.
    async fn settle(&self, index: usize, event_id: &str, accepted: bool) {
        self.adapters[index].settled(event_id, accepted).await;
    }

    /// Settle false, count the rejection and release the receive loop.
    async fn refuse(&self, index: usize, event_id: &str, done: oneshot::Sender<Admitted>) {
        self.settle(index, event_id, false).await;
        self.state.note_rejected();
        // A receive loop that already ended needs no release.
        let _ = done.send(Admitted::Settled);
    }

    async fn on_inbound(&mut self, message: Inbound) {
        match message {
            Inbound::Event { index, event, done } => self.admit(index, *event, done).await,
            Inbound::Ended { index, closed } => self.note_ended(index, closed),
        }
    }

    async fn admit(&mut self, index: usize, event: Event, done: oneshot::Sender<Admitted>) {
        let platform = self.platform(index).to_owned();
        if event.msg.platform != platform || event.route.chat != event.msg.chat_id {
            eprintln!(
                "hermes-agent gateway: admission: {platform}: refused an event whose source \
                 does not match its adapter"
            );
            self.refuse(index, &event.event_id, done).await;
            return;
        }
        self.reap_finished_work();
        let cap = self.config.work_cap;
        let limit = if is_control(&event) {
            cap
        } else {
            self.ordinary_limit()
        };
        if self.work.len() >= limit {
            if !self.backpressure_logged {
                eprintln!(
                    "hermes-agent gateway: admission: {platform}: work capacity full ({} running, \
                     cap {cap}); refusing new events for redelivery",
                    self.work.len()
                );
                self.backpressure_logged = true;
            }
            self.settle(index, &event.event_id, false).await;
            self.state.note_backpressure();
            let _ = done.send(Admitted::Backpressure);
            return;
        }
        self.backpressure_logged = false;
        let event_id = event.event_id.clone();
        let handle = tokio::spawn(Arc::clone(&self.handler).accept(event));
        self.pending = Some(PendingAccept {
            index,
            event_id,
            done,
            handle,
        });
    }

    /// Settle one finished acceptance exactly once, then release its
    /// receive loop, then (only when accepted with Work) spawn the Work.
    async fn finish_accept(&mut self, pending: PendingAccept, outcome: AcceptOutcome) {
        let PendingAccept {
            index,
            event_id,
            done,
            handle: _,
        } = pending;
        match outcome {
            Ok(Ok(work)) => {
                self.settle(index, &event_id, true).await;
                let _ = done.send(Admitted::Settled);
                match work {
                    Some(work) => {
                        self.work.spawn(work);
                    }
                    None => {
                        self.completed += 1;
                        self.state.note_completed();
                    }
                }
            }
            Ok(Err(reason)) => {
                eprintln!(
                    "hermes-agent gateway: admission: {}: event refused: {reason}",
                    self.platform(index)
                );
                self.refuse(index, &event_id, done).await;
                let owed = Arc::clone(&self.handler).owed();
                self.hold(owed);
            }
            Err(join_error) => {
                if join_error.is_panic() {
                    self.handler_failures += 1;
                    self.state.note_handler_failure();
                    eprintln!(
                        "hermes-agent gateway: admission: {}: acceptance panicked; event refused \
                         for redelivery",
                        self.platform(index)
                    );
                } else {
                    eprintln!(
                        "hermes-agent gateway: admission: {}: acceptance cancelled at the drain \
                         deadline; outcome uncertain, any committed claim is left for recovery \
                         and the event is refused for redelivery",
                        self.platform(index)
                    );
                }
                self.refuse(index, &event_id, done).await;
            }
        }
    }

    fn note_ended(&mut self, index: usize, closed: bool) {
        self.ended[index] = true;
        if closed {
            self.mark_closed(index);
        }
    }

    fn mark_closed(&mut self, index: usize) {
        if self.open[index] {
            self.open[index] = false;
            let platform = self.platform(index).to_owned();
            self.report_word(&platform, "closed");
            self.closed_platforms.push(platform);
        }
    }

    /// A receive loop's task ended. A clean end was already reported by
    /// its `Ended` message; a panic closes that platform here.
    fn note_receiver_exit(&mut self, joined: Result<(tokio::task::Id, ()), JoinError>) {
        match joined {
            Ok((id, ())) => {
                self.receiver_ids.remove(&id);
            }
            Err(join_error) => {
                let Some(index) = self.receiver_ids.remove(&join_error.id()) else {
                    return;
                };
                self.ended[index] = true;
                if join_error.is_panic() {
                    eprintln!(
                        "hermes-agent gateway: {}: receive loop panicked; platform closed",
                        self.platform(index)
                    );
                    self.mark_closed(index);
                }
            }
        }
    }

    fn note_work_exit(&mut self, outcome: Result<(), JoinError>) {
        match outcome {
            Ok(()) => self.completed += 1,
            Err(join_error) if join_error.is_panic() => {
                self.handler_failures += 1;
                self.state.note_handler_failure();
            }
            // Only our own drain abort cancels Work; counted there.
            Err(_cancelled) => {}
        }
        self.state.note_completed();
    }

    fn reap_finished_work(&mut self) {
        while let Some(outcome) = self.work.try_join_next() {
            self.note_work_exit(outcome);
        }
        self.start_held();
    }

    /// Shutdown step: settle every event still waiting unaccepted
    /// false until every receive loop has ended (bounded), then close
    /// the channel and settle anything left in it. A receive loop that
    /// sends after the close settles its own event false.
    async fn refuse_unaccepted(&mut self) {
        let deadline = Instant::now() + self.config.adapter_shutdown_timeout;
        while self.ended.iter().any(|ended| !ended) {
            tokio::select! {
                message = self.inbound.recv() => match message {
                    Some(Inbound::Event { index, event, done }) => {
                        self.refuse(index, &event.event_id, done).await;
                    }
                    Some(Inbound::Ended { index, closed }) => self.note_ended(index, closed),
                    None => break,
                },
                joined = self.receivers.join_next_with_id(), if !self.receivers.is_empty() => {
                    if let Some(joined) = joined {
                        self.note_receiver_exit(joined);
                    }
                }
                _ = tokio::time::sleep_until(deadline) => {
                    eprintln!(
                        "hermes-agent gateway: receive loop(s) did not stop within the shutdown \
                         bound; late events are settled false by their loops"
                    );
                    break;
                }
            }
        }
        self.inbound.close();
        while let Ok(message) = self.inbound.try_recv() {
            match message {
                Inbound::Event { index, event, done } => {
                    self.refuse(index, &event.event_id, done).await;
                }
                Inbound::Ended { index, closed } => self.note_ended(index, closed),
            }
        }
    }

    /// Shutdown step: quiesce every adapter still open, each bounded.
    async fn quiesce_open(&self) {
        for adapter in self.open_adapters() {
            match tokio::time::timeout(self.config.adapter_shutdown_timeout, adapter.quiesce())
                .await
            {
                Ok(Ok(())) => {}
                // The error may carry provider text: log the fact only.
                Ok(Err(_error)) => eprintln!(
                    "hermes-agent gateway: {}: quiesce failed",
                    adapter.platform()
                ),
                Err(_elapsed) => eprintln!(
                    "hermes-agent gateway: {}: quiesce exceeded its bound",
                    adapter.platform()
                ),
            }
        }
    }

    /// Shutdown step: join the receive loops, bounded; abort and join
    /// any straggler.
    async fn join_receivers(&mut self) {
        let deadline = Instant::now() + self.config.adapter_shutdown_timeout;
        while !self.receivers.is_empty() {
            match tokio::time::timeout_at(deadline, self.receivers.join_next_with_id()).await {
                Ok(Some(joined)) => self.note_receiver_exit(joined),
                Ok(None) => break,
                Err(_elapsed) => {
                    self.receivers.abort_all();
                    while let Some(joined) = self.receivers.join_next_with_id().await {
                        self.note_receiver_exit(joined);
                    }
                    break;
                }
            }
        }
    }

    /// Shutdown step: wait for Work until `deadline`, then abort and
    /// join stragglers so counters reconcile. Returns the number
    /// abandoned.
    async fn drain_work(&mut self, deadline: Instant) -> usize {
        let mut abandoned: usize = 0;
        while !self.work.is_empty() {
            match tokio::time::timeout_at(deadline, self.work.join_next()).await {
                Ok(Some(outcome)) => self.note_work_exit(outcome),
                Ok(None) => break,
                Err(_elapsed) => {
                    abandoned = self.work.len();
                    self.work.abort_all();
                    break;
                }
            }
        }
        // Settle aborted tasks so counters reach zero before close.
        // Cancellations (our own abort_all) are not failures; panics
        // racing the deadline still count.
        while let Some(outcome) = self.work.join_next().await {
            self.note_work_exit(outcome);
        }
        if abandoned > 0 {
            eprintln!(
                "hermes-agent gateway: {abandoned} in-flight task(s) abandoned at the drain \
                 deadline; their outcome is uncertain and any committed claim is left for \
                 recovery at the next start"
            );
        }
        abandoned
    }
}

/// One adapter's receive loop configuration.
struct Receiver {
    index: usize,
    adapter: Arc<dyn PlatformAdapter>,
    inbound: mpsc::Sender<Inbound>,
    shutdown: ShutdownReceiver,
    state: Arc<RuntimeState>,
    counters: Arc<ReceiveCounters>,
    poll_timeout: Duration,
    backoff: Duration,
}

/// Poll one adapter until shutdown or close, one event at a time.
async fn receive_loop(mut receiver: Receiver) {
    let closed = loop {
        if *receiver.shutdown.borrow() {
            break false;
        }
        let polled = tokio::select! {
            biased;
            changed = receiver.shutdown.changed() => {
                if changed.is_err() || *receiver.shutdown.borrow() {
                    break false;
                }
                continue;
            }
            polled = tokio::time::timeout(receiver.poll_timeout, receiver.adapter.next_event()) => polled,
        };
        let event = match polled {
            Err(_elapsed) => {
                receiver
                    .counters
                    .poll_timeouts
                    .fetch_add(1, Ordering::SeqCst);
                continue;
            }
            Ok(None) => break true,
            Ok(Some(event)) => event,
        };
        receiver.counters.received.fetch_add(1, Ordering::SeqCst);
        receiver.state.note_received();
        let (done_tx, done_rx) = oneshot::channel();
        let message = Inbound::Event {
            index: receiver.index,
            event: Box::new(event),
            done: done_tx,
        };
        if let Err(mpsc::error::SendError(message)) = receiver.inbound.send(message).await {
            // Admission stopped receiving (shutdown): this event never
            // reached it, so it is settled here, exactly once.
            if let Inbound::Event { event, .. } = message {
                receiver.adapter.settled(&event.event_id, false).await;
                receiver.state.note_rejected();
            }
            return;
        }
        match done_rx.await {
            Ok(Admitted::Settled) => {}
            Ok(Admitted::Backpressure) => {
                tokio::select! {
                    biased;
                    _ = receiver.shutdown.changed() => {}
                    _ = tokio::time::sleep(receiver.backoff) => {}
                }
            }
            // The admission loop is gone (its run was dropped).
            Err(_closed) => return,
        }
    };
    let _ = receiver
        .inbound
        .send(Inbound::Ended {
            index: receiver.index,
            closed,
        })
        .await;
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
    use hermes_gateway::messaging::LiveState;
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

    /// Inbound message with a stable provider id, so its legacy event
    /// id (and therefore its settlement entry) is predictable.
    fn inbound_id(platform: &str, text: &str, id: &str) -> InboundMessage {
        InboundMessage {
            platform: platform.to_owned(),
            message_id: Some(id.to_owned()),
            ..inbound(text)
        }
    }

    fn entries(log: &OrderLog) -> Vec<String> {
        log.lock().expect("order lock").clone()
    }

    /// Only the admission entries (accepts, settlements and quiesce),
    /// in the order they happened.
    fn admission_entries(log: &OrderLog) -> Vec<String> {
        entries(log)
            .into_iter()
            .filter(|e| {
                e.starts_with("accept:") || e.starts_with("settled:") || e.starts_with("quiesce:")
            })
            .collect()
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
        /// Settlements and quiesce calls. Separate from `log` by
        /// default so the existing exact-order assertions stay
        /// untouched; ordering tests share one log on purpose.
        settles: OrderLog,
        /// Controllable [`LiveState`] seam: `None` is a legacy
        /// adapter with no health word of its own.
        live: Mutex<Option<LiveState>>,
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
                settles: order_log(),
                live: Mutex::new(None),
            }
        }

        /// Drive the word [`PlatformAdapter::live_state`] reports.
        fn set_live(&self, live: Option<LiveState>) {
            *self.live.lock().expect("live lock") = live;
        }

        fn with_settle_log(mut self, settles: OrderLog) -> Self {
            self.settles = settles;
            self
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
        async fn quiesce(&self) -> Result<(), AdapterError> {
            self.settles
                .lock()
                .expect("settle lock")
                .push(format!("quiesce:{}", self.platform));
            Ok(())
        }
        async fn settled(&self, event_id: &str, accepted: bool) {
            self.settles
                .lock()
                .expect("settle lock")
                .push(format!("settled:{event_id}:{accepted}"));
        }

        fn live_state(&self) -> Option<LiveState> {
            *self.live.lock().expect("live lock")
        }
    }

    /// Wraps [`RecordingHandler`] with scripted acceptance: every
    /// accept is logged as `accept:<text>` before its outcome.
    struct AcceptingHandler {
        inner: RecordingHandler,
        /// Accept, but the returned Work never finishes.
        hold_work_on: Option<String>,
        /// Acceptance itself never finishes.
        hold_accept_on: Option<String>,
        /// Acceptance refuses with a fixed reason.
        refuse_on: Option<String>,
        /// Acceptance completes the input with no Work.
        none_on: Option<String>,
        /// Acceptance panics.
        panic_accept_on: Option<String>,
    }

    impl AcceptingHandler {
        fn new(log: &OrderLog) -> Self {
            Self {
                inner: RecordingHandler {
                    log: Arc::clone(log),
                    delay: StdDuration::ZERO,
                    panic_on: None,
                    hang_on: None,
                },
                hold_work_on: None,
                hold_accept_on: None,
                refuse_on: None,
                none_on: None,
                panic_accept_on: None,
            }
        }
    }

    #[async_trait]
    impl InboundHandler for AcceptingHandler {
        async fn handle(&self, msg: InboundMessage) {
            self.inner.handle(msg).await;
        }

        async fn accept(
            self: Arc<Self>,
            event: hermes_gateway::Event,
        ) -> Result<Option<Work>, &'static str> {
            let text = event.msg.text.clone();
            self.inner
                .log
                .lock()
                .expect("order lock")
                .push(format!("accept:{text}"));
            let is = |slot: &Option<String>| slot.as_deref() == Some(text.as_str());
            if is(&self.panic_accept_on) {
                panic!("accept boom");
            }
            if is(&self.hold_accept_on) {
                std::future::pending::<()>().await;
            }
            if is(&self.refuse_on) {
                return Err("refused by test");
            }
            if is(&self.none_on) {
                return Ok(None);
            }
            if is(&self.hold_work_on) {
                return Ok(Some(Box::pin(std::future::pending::<()>())));
            }
            Ok(Some(Box::pin(async move { self.handle(event.msg).await })))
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
            work_cap: MAX_CONCURRENT_WORK,
            control_reserve: CONTROL_WORK_RESERVE,
        }
    }

    fn shared_adapter(adapter: FakeAdapter) -> Arc<dyn PlatformAdapter> {
        Arc::new(adapter)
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

    #[test]
    fn reports_merge_into_one() {
        let part = |clean: bool, platform: &str| DrainReport {
            received: 3,
            completed: 2,
            handler_failures: 1,
            abandoned: usize::from(!clean),
            ticks: 5,
            poll_timeouts: 7,
            closed_platforms: vec![format!("{platform}-closed")],
            drained_platforms: vec![platform.to_owned()],
            drained_clean: clean,
        };
        let mut whole = DrainReport::default();
        assert!(whole.drained_clean, "nothing is left of nothing");
        whole.absorb("default", part(true, "telegram"));
        assert!(whole.drained_clean);
        whole.absorb("work", part(false, "telegram"));
        whole.absorb("ops", part(true, "telegram"));
        assert_eq!(
            whole,
            DrainReport {
                received: 9,
                completed: 6,
                handler_failures: 3,
                abandoned: 1,
                ticks: 15,
                poll_timeouts: 21,
                closed_platforms: ["", "work/", "ops/"]
                    .map(|profile| format!("{profile}telegram-closed"))
                    .to_vec(),
                drained_platforms: ["telegram", "work/telegram", "ops/telegram"]
                    .map(str::to_owned)
                    .to_vec(),
                drained_clean: false,
            }
        );
    }

    #[tokio::test]
    async fn supervised_run_leaves_gateway_and_adapters_to_the_coordinator() {
        let log = order_log();
        let adapter = shared_adapter(
            FakeAdapter::new(
                "fake",
                vec![inbound_id("fake", "stuck", "m1")],
                EmptyBehavior::Pending,
                Arc::clone(&log),
            )
            .with_settle_log(Arc::clone(&log)),
        );
        let handler = AcceptingHandler {
            hold_work_on: Some("stuck".to_owned()),
            ..AcceptingHandler::new(&log)
        };
        let root = tempfile::tempdir().expect("root");
        let work = root.path().join("work");
        std::fs::create_dir(&work).expect("profile home");
        let state = Arc::new(RuntimeState::new(1, root.path().to_path_buf()));
        state.set_profile_platform(&work, "fake", "running");
        let before = state.gateway_state();
        let (stop, shutdown) = shutdown_pair();
        let (recovered, is_recovered) = oneshot::channel();
        let (quiesced, is_quiesced) = oneshot::channel();
        // Another supervisor saw the shutdown first: its deadline holds.
        let deadline = Arc::new(OnceLock::new());
        let common = Instant::now() + StdDuration::from_millis(400);
        deadline.set(common).expect("set once");
        let supervisor =
            Supervisor::shared(vec![Arc::clone(&adapter)], Arc::new(handler), test_config());
        let link = Supervised {
            home: work.clone(),
            deadline,
            recovered,
            quiesced,
        };
        let run = tokio::spawn(supervisor.run_supervised(Arc::clone(&state), shutdown, link));
        is_recovered.await.expect("recovery is over");
        wait_until(|| entries(&log).contains(&"settled:m1:true".into()), "m1").await;
        stop.send_replace(true);
        is_quiesced.await.expect("intake is over");
        assert!(entries(&log).contains(&"quiesce:fake".to_owned()));
        assert_eq!(state.profile_platforms(&work)["fake"], STATE_DRAINING);

        let report = run.await.expect("no panic");
        assert!(Instant::now() >= common);
        assert_eq!((report.abandoned, report.drained_clean), (1, false));
        assert_eq!(report.drained_platforms, ["fake"]);
        assert!(!entries(&log).contains(&"adapter-shutdown:fake".to_owned()));
        assert_eq!(state.gateway_state(), before);
        assert!(state.platforms().is_empty(), "the own profile has no bot");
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
    async fn provider_health_tracks_reconnect_even_without_events() {
        let log = order_log();
        let fake = Arc::new(FakeAdapter::new(
            "fake",
            Vec::new(),
            EmptyBehavior::Pending,
            Arc::clone(&log),
        ));
        fake.set_live(Some(LiveState::Running));
        let adapter: Arc<dyn PlatformAdapter> = fake.clone();
        let handler: Arc<dyn InboundHandler> = Arc::new(AcceptingHandler::new(&log));
        let state = Arc::new(RuntimeState::new(
            7,
            PathBuf::from("/tmp/hermes-sup-health-test"),
        ));
        let supervisor = Supervisor::shared(vec![adapter], handler, test_config());
        let (stop, shutdown) = shutdown_pair();
        let run = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown));

        // No event ever arrives: the boot word still marks the open adapter.
        wait_until(
            || {
                state
                    .platforms()
                    .get("fake")
                    .is_some_and(|word| word == "running")
            },
            "boot running",
        )
        .await;
        assert_eq!(crate::state::platform_counts(&state.platforms()), (1, 1));

        fake.set_live(Some(LiveState::Reconnecting));
        wait_until(
            || {
                state
                    .platforms()
                    .get("fake")
                    .is_some_and(|word| word == "reconnecting")
            },
            "reconnecting",
        )
        .await;
        assert_eq!(crate::state::platform_counts(&state.platforms()), (1, 0));

        fake.set_live(Some(LiveState::Failed));
        wait_until(
            || {
                state
                    .platforms()
                    .get("fake")
                    .is_some_and(|word| word == "failed")
            },
            "failed",
        )
        .await;
        assert_eq!(crate::state::platform_counts(&state.platforms()), (1, 0));

        let _ = stop.send_replace(true);
        run.await.expect("supervisor finished");
        assert_eq!(
            state.platforms()["fake"],
            "failed",
            "Failed is sticky: shutdown must not reword it to closed"
        );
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

    #[tokio::test]
    async fn ordered_accept() {
        let log = order_log();
        let adapter = FakeAdapter::new(
            "fake",
            vec![inbound_id("fake", "1", "1"), inbound_id("fake", "2", "2")],
            EmptyBehavior::Pending,
            Arc::clone(&log),
        )
        .with_settle_log(Arc::clone(&log));
        let mut handler = AcceptingHandler::new(&log);
        handler.hold_work_on = Some("1".to_owned());
        let mut config = test_config();
        config.drain_deadline = StdDuration::from_millis(100);
        let state = Arc::new(RuntimeState::new(
            783,
            PathBuf::from("/tmp/hermes-sup-test"),
        ));
        let (shutdown_tx, shutdown_rx) = shutdown_pair();
        let supervisor =
            Supervisor::shared(vec![shared_adapter(adapter)], Arc::new(handler), config);
        let run = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown_rx));

        // The first Work never finishes, yet the second event is still
        // accepted, settled and handled: only Work runs concurrently.
        wait_until(
            || entries(&log).iter().any(|e| e == "handled:2"),
            "second event handled while the first Work blocks",
        )
        .await;
        assert_eq!(
            admission_entries(&log),
            vec![
                "accept:1".to_owned(),
                "settled:1:true".to_owned(),
                "accept:2".to_owned(),
                "settled:2:true".to_owned(),
            ],
            "acceptance and settlement follow arrival order"
        );
        assert!(!entries(&log).iter().any(|e| e == "handled:1"));
        wait_until(|| state.inflight() == 1, "only the blocked Work in flight").await;

        let _ = shutdown_tx.send(true);
        let report = run.await.expect("supervisor finished");
        assert_eq!(report.received, 2);
        assert_eq!(report.completed, 1);
        assert_eq!(report.abandoned, 1);
        assert_eq!(state.inflight(), 0, "abandoned Work is reconciled");
    }

    #[tokio::test]
    async fn poll_independent() {
        let log = order_log();
        let idle = FakeAdapter::new("idle", Vec::new(), EmptyBehavior::Pending, Arc::clone(&log));
        let ready = FakeAdapter::new(
            "ready",
            vec![inbound_id("ready", "go", "r1")],
            EmptyBehavior::Pending,
            Arc::clone(&log),
        );
        let handler: Arc<dyn InboundHandler> = Arc::new(RecordingHandler {
            log: Arc::clone(&log),
            delay: StdDuration::ZERO,
            panic_on: None,
            hang_on: None,
        });
        let mut config = test_config();
        // A serial poller would sit on the idle adapter this long.
        config.poll_timeout = StdDuration::from_secs(30);
        let state = Arc::new(RuntimeState::new(
            784,
            PathBuf::from("/tmp/hermes-sup-test"),
        ));
        let (shutdown_tx, shutdown_rx) = shutdown_pair();
        let supervisor = Supervisor::new(vec![Box::new(idle), Box::new(ready)], handler, config);
        let started = Instant::now();
        let run = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown_rx));

        wait_until(
            || entries(&log).iter().any(|e| e == "handled:go"),
            "ready adapter dispatched despite an idle one ahead of it",
        )
        .await;
        assert!(started.elapsed() < config.poll_timeout);

        let _ = shutdown_tx.send(true);
        let report = tokio::time::timeout(StdDuration::from_secs(5), run)
            .await
            .expect("shutdown cancels idle polls")
            .expect("supervisor finished");
        assert_eq!(report.received, 1);
        assert_eq!(report.completed, 1);
        assert_eq!(report.poll_timeouts, 0);
        assert_eq!(
            report.drained_platforms,
            vec!["idle".to_owned(), "ready".to_owned()]
        );
    }

    #[tokio::test]
    async fn admission_rejected() {
        let log = order_log();
        let adapter = FakeAdapter::new(
            "fake",
            vec![
                inbound_id("fake", "bad", "b1"),
                inbound_id("fake", "ok", "o1"),
            ],
            EmptyBehavior::Pending,
            Arc::clone(&log),
        )
        .with_settle_log(Arc::clone(&log));
        let mut handler = AcceptingHandler::new(&log);
        handler.refuse_on = Some("bad".to_owned());
        let state = Arc::new(RuntimeState::new(
            785,
            PathBuf::from("/tmp/hermes-sup-test"),
        ));
        let (shutdown_tx, shutdown_rx) = shutdown_pair();
        let supervisor = Supervisor::shared(
            vec![shared_adapter(adapter)],
            Arc::new(handler),
            test_config(),
        );
        let run = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown_rx));

        wait_until(
            || state.completed() == 1 && state.inflight() == 0,
            "accepted event completed and rejected one released",
        )
        .await;
        assert_eq!(
            admission_entries(&log),
            vec![
                "accept:bad".to_owned(),
                "settled:b1:false".to_owned(),
                "accept:ok".to_owned(),
                "settled:o1:true".to_owned(),
            ]
        );
        assert!(!entries(&log).iter().any(|e| e == "handled:bad"));
        assert_eq!(state.rejected(), 1);

        let _ = shutdown_tx.send(true);
        let report = run.await.expect("supervisor finished");
        assert_eq!(report.received, 2);
        assert_eq!(report.completed, 1);
        assert_eq!(report.handler_failures, 0);
        assert!(report.drained_clean);
        assert_eq!(state.inflight(), 0, "no leaked in-flight count");
    }

    #[tokio::test]
    async fn admission_rejects_mismatched_adapter_id() {
        let log = order_log();
        // The adapter is "fake" but the event claims another platform.
        let adapter = FakeAdapter::new(
            "fake",
            vec![
                inbound_id("other", "spoof", "s1"),
                inbound_id("fake", "real", "r1"),
            ],
            EmptyBehavior::Pending,
            Arc::clone(&log),
        )
        .with_settle_log(Arc::clone(&log));
        let handler = AcceptingHandler::new(&log);
        let state = Arc::new(RuntimeState::new(
            786,
            PathBuf::from("/tmp/hermes-sup-test"),
        ));
        let (shutdown_tx, shutdown_rx) = shutdown_pair();
        let supervisor = Supervisor::shared(
            vec![shared_adapter(adapter)],
            Arc::new(handler),
            test_config(),
        );
        let run = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown_rx));

        wait_until(
            || state.completed() == 1 && state.inflight() == 0,
            "genuine event handled",
        )
        .await;
        assert_eq!(
            admission_entries(&log),
            vec![
                "settled:s1:false".to_owned(),
                "accept:real".to_owned(),
                "settled:r1:true".to_owned(),
            ],
            "a mismatched platform never reaches acceptance"
        );
        assert_eq!(state.rejected(), 1);
        let _ = shutdown_tx.send(true);
        let report = run.await.expect("supervisor finished");
        assert_eq!(report.received, 2);
        assert_eq!(state.inflight(), 0);
    }

    #[tokio::test]
    async fn accept_none_completes_input_immediately() {
        let log = order_log();
        let adapter = FakeAdapter::new(
            "fake",
            vec![inbound_id("fake", "dup", "d1")],
            EmptyBehavior::Pending,
            Arc::clone(&log),
        )
        .with_settle_log(Arc::clone(&log));
        let mut handler = AcceptingHandler::new(&log);
        handler.none_on = Some("dup".to_owned());
        let state = Arc::new(RuntimeState::new(
            787,
            PathBuf::from("/tmp/hermes-sup-test"),
        ));
        let (shutdown_tx, shutdown_rx) = shutdown_pair();
        let supervisor = Supervisor::shared(
            vec![shared_adapter(adapter)],
            Arc::new(handler),
            test_config(),
        );
        let run = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown_rx));

        wait_until(|| state.completed() == 1, "input completed without Work").await;
        assert_eq!(state.inflight(), 0);
        assert_eq!(
            admission_entries(&log),
            vec!["accept:dup".to_owned(), "settled:d1:true".to_owned()]
        );
        let _ = shutdown_tx.send(true);
        let report = run.await.expect("supervisor finished");
        assert_eq!(report.completed, 1);
        assert!(!entries(&log).iter().any(|e| e.starts_with("handled:")));
    }

    #[tokio::test]
    async fn accept_panic_settles_false_before_next_admission() {
        let log = order_log();
        let adapter = FakeAdapter::new(
            "fake",
            vec![
                inbound_id("fake", "boom", "p1"),
                inbound_id("fake", "fine", "f1"),
            ],
            EmptyBehavior::Pending,
            Arc::clone(&log),
        )
        .with_settle_log(Arc::clone(&log));
        let mut handler = AcceptingHandler::new(&log);
        handler.panic_accept_on = Some("boom".to_owned());
        let state = Arc::new(RuntimeState::new(
            788,
            PathBuf::from("/tmp/hermes-sup-test"),
        ));
        let (shutdown_tx, shutdown_rx) = shutdown_pair();
        let supervisor = Supervisor::shared(
            vec![shared_adapter(adapter)],
            Arc::new(handler),
            test_config(),
        );
        let run = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown_rx));

        wait_until(
            || state.completed() == 1 && state.inflight() == 0,
            "next event handled after the panicked acceptance",
        )
        .await;
        assert_eq!(
            admission_entries(&log),
            vec![
                "accept:boom".to_owned(),
                "settled:p1:false".to_owned(),
                "accept:fine".to_owned(),
                "settled:f1:true".to_owned(),
            ]
        );
        assert_eq!(state.handler_failures(), 1);
        let _ = shutdown_tx.send(true);
        let report = run.await.expect("supervisor finished");
        assert_eq!(report.handler_failures, 1);
        assert_eq!(report.completed, 1);
        assert_eq!(state.inflight(), 0);
    }

    #[tokio::test]
    async fn backpressure_is_retryable_and_reserves_control_capacity() {
        let log = order_log();
        let adapter = FakeAdapter::new(
            "fake",
            vec![
                inbound_id("fake", "1", "1"),
                inbound_id("fake", "2", "2"),
                inbound_id("fake", "/stop", "3"),
            ],
            EmptyBehavior::Pending,
            Arc::clone(&log),
        )
        .with_settle_log(Arc::clone(&log));
        let mut handler = AcceptingHandler::new(&log);
        handler.hold_work_on = Some("1".to_owned());
        let mut config = test_config();
        config.work_cap = 2;
        config.control_reserve = 1;
        config.drain_deadline = StdDuration::from_millis(100);
        let state = Arc::new(RuntimeState::new(
            789,
            PathBuf::from("/tmp/hermes-sup-test"),
        ));
        let (shutdown_tx, shutdown_rx) = shutdown_pair();
        let supervisor =
            Supervisor::shared(vec![shared_adapter(adapter)], Arc::new(handler), config);
        let run = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown_rx));

        wait_until(
            || entries(&log).iter().any(|e| e == "handled:/stop"),
            "control event admitted from the reserve",
        )
        .await;
        assert_eq!(
            admission_entries(&log),
            vec![
                "accept:1".to_owned(),
                "settled:1:true".to_owned(),
                // Ordinary capacity is full: refused before acceptance.
                "settled:2:false".to_owned(),
                "accept:/stop".to_owned(),
                "settled:3:true".to_owned(),
            ]
        );
        assert_eq!(state.backpressured(), 1);
        assert_eq!(state.rejected(), 1);

        let _ = shutdown_tx.send(true);
        let report = run.await.expect("supervisor finished");
        assert_eq!(report.received, 3);
        assert_eq!(report.abandoned, 1);
        assert_eq!(state.inflight(), 0);
    }

    #[tokio::test]
    async fn shutdown_settles_unaccepted_false_before_quiesce() {
        let log = order_log();
        let slow = FakeAdapter::new(
            "slow",
            vec![inbound_id("slow", "stuck", "k1")],
            EmptyBehavior::Pending,
            Arc::clone(&log),
        )
        .with_settle_log(Arc::clone(&log));
        let mut handler = AcceptingHandler::new(&log);
        handler.hold_accept_on = Some("stuck".to_owned());
        let mut config = test_config();
        config.drain_deadline = StdDuration::from_millis(100);
        let state = Arc::new(RuntimeState::new(
            790,
            PathBuf::from("/tmp/hermes-sup-test"),
        ));
        let (shutdown_tx, shutdown_rx) = shutdown_pair();
        let queued = Arc::new(
            FakeAdapter::new(
                "queued",
                Vec::new(),
                EmptyBehavior::Pending,
                Arc::clone(&log),
            )
            .with_settle_log(Arc::clone(&log)),
        );
        let queued_dyn: Arc<dyn PlatformAdapter> = Arc::clone(&queued) as Arc<dyn PlatformAdapter>;
        let supervisor = Supervisor::shared(
            vec![shared_adapter(slow), queued_dyn],
            Arc::new(handler),
            config,
        );
        let run = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown_rx));

        wait_until(
            || entries(&log).iter().any(|e| e == "accept:stuck"),
            "first acceptance running",
        )
        .await;
        // The second adapter's event arrives (on its next bounded poll)
        // while the first acceptance still runs, so it waits unaccepted.
        queued
            .inbox
            .lock()
            .expect("inbox lock")
            .push_back(inbound_id("queued", "later", "q1"));
        wait_until(|| state.received() == 2, "second event waiting").await;
        let _ = shutdown_tx.send(true);
        let report = tokio::time::timeout(StdDuration::from_secs(5), run)
            .await
            .expect("shutdown bounded")
            .expect("supervisor finished");

        let admission = admission_entries(&log);
        assert!(
            !admission.iter().any(|e| e == "accept:later"),
            "{admission:?}"
        );
        let settled_stuck = admission
            .iter()
            .position(|e| e == "settled:k1:false")
            .expect("cancelled acceptance settled false");
        let settled_later = admission
            .iter()
            .position(|e| e == "settled:q1:false")
            .expect("unaccepted event settled false");
        let first_quiesce = admission
            .iter()
            .position(|e| e.starts_with("quiesce:"))
            .expect("adapters quiesced");
        assert!(settled_stuck < first_quiesce && settled_later < first_quiesce);
        assert_eq!(
            admission
                .iter()
                .filter(|e| e.starts_with("settled:"))
                .count(),
            2,
            "each event settled exactly once: {admission:?}"
        );
        assert_eq!(report.received, 2);
        assert_eq!(state.rejected(), 2);
        assert_eq!(state.inflight(), 0);
    }

    /// Has Work from before this process, and some after each refusal.
    struct RecoveringHandler {
        inner: AcceptingHandler,
        work: Mutex<Vec<Work>>,
        owed: Mutex<Vec<Work>>,
        panics: bool,
        never_ends: bool,
    }

    impl RecoveringHandler {
        fn new(log: &OrderLog) -> Self {
            Self {
                inner: AcceptingHandler::new(log),
                work: Mutex::default(),
                owed: Mutex::default(),
                panics: false,
                never_ends: false,
            }
        }

        fn note(&self, what: &str) {
            let log = &self.inner.inner.log;
            log.lock().expect("order lock").push(what.to_owned());
        }
    }

    #[async_trait]
    impl InboundHandler for RecoveringHandler {
        async fn handle(&self, msg: InboundMessage) {
            self.inner.handle(msg).await;
        }

        async fn accept(
            self: Arc<Self>,
            event: hermes_gateway::Event,
        ) -> Result<Option<Work>, &'static str> {
            self.note(&format!("accept:{}", event.msg.text));
            if self.inner.refuse_on.as_deref() == Some(event.msg.text.as_str()) {
                return Err("refused by test");
            }
            Ok(None)
        }

        async fn recover(self: Arc<Self>) -> Vec<Work> {
            // Long enough for an adapter that is polled too early.
            tokio::time::sleep(StdDuration::from_millis(50)).await;
            assert!(!self.panics, "recovery boom");
            if self.never_ends {
                std::future::pending::<()>().await;
            }
            self.note("recovered");
            std::mem::take(&mut self.work.lock().expect("work lock"))
        }

        fn owed(self: Arc<Self>) -> Vec<Work> {
            std::mem::take(&mut self.owed.lock().expect("owed lock"))
        }
    }

    fn recovering(
        handler: RecoveringHandler,
        log: &OrderLog,
        config: SupervisorConfig,
    ) -> (
        Arc<RuntimeState>,
        ShutdownSender,
        tokio::task::JoinHandle<DrainReport>,
    ) {
        let message = inbound_id("fake", "new", "m1");
        let adapter = FakeAdapter::new(
            "fake",
            vec![message],
            EmptyBehavior::Pending,
            Arc::clone(log),
        )
        .with_settle_log(Arc::clone(log));
        let state = Arc::new(RuntimeState::new(
            790,
            PathBuf::from("/tmp/hermes-sup-test"),
        ));
        let (stop, shutdown) = shutdown_pair();
        let supervisor =
            Supervisor::shared(vec![shared_adapter(adapter)], Arc::new(handler), config);
        let run = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown));
        (state, stop, run)
    }

    #[tokio::test]
    async fn recovery_comes_before_the_first_poll_and_its_work_is_tracked() {
        let log = order_log();
        let running = Arc::new(tokio::sync::Semaphore::new(0));
        let handler = RecoveringHandler::new(&log);
        for _ in 0..3 {
            let running = Arc::clone(&running);
            let work: Work = Box::pin(async move {
                running.acquire().await.expect("open").forget();
            });
            handler.work.lock().unwrap().push(work);
        }
        // One slot is for ordinary Work, one for controls.
        let config = SupervisorConfig {
            work_cap: 2,
            control_reserve: 1,
            ..test_config()
        };
        let (state, stop, run) = recovering(handler, &log, config);
        wait_until(|| !entries(&log).is_empty(), "recovery").await;
        assert_eq!(entries(&log)[0], "recovered");
        wait_until(|| state.inflight() == 1, "recovered work").await;
        // Nothing is left for an ordinary event; it can come again.
        let refused = || entries(&log).contains(&"settled:m1:false".to_owned());
        wait_until(refused, "the event").await;
        running.add_permits(3);
        wait_until(
            || state.inflight() == 0 && state.completed() == 3,
            "the rest",
        )
        .await;
        let _ = stop.send(true);
        let report = run.await.expect("supervisor finished");
        assert!(report.drained_clean, "{report:?}");
        assert_eq!(report.completed, 3, "{report:?}");
    }

    #[tokio::test]
    async fn a_panicked_recovery_is_counted_and_the_gateway_starts() {
        let log = order_log();
        let handler = RecoveringHandler {
            panics: true,
            ..RecoveringHandler::new(&log)
        };
        let (state, stop, run) = recovering(handler, &log, test_config());
        wait_until(
            || entries(&log).contains(&"accept:new".to_owned()),
            "the event",
        )
        .await;
        let _ = stop.send(true);
        let report = run.await.expect("supervisor finished");
        assert_eq!((report.handler_failures, state.handler_failures()), (1, 1));
    }

    #[tokio::test]
    async fn a_shutdown_ends_a_recovery_that_does_not() {
        let log = order_log();
        let handler = RecoveringHandler {
            never_ends: true,
            ..RecoveringHandler::new(&log)
        };
        let (_state, stop, run) = recovering(handler, &log, test_config());
        tokio::time::sleep(StdDuration::from_millis(80)).await;
        let _ = stop.send(true);
        let report = tokio::time::timeout(StdDuration::from_secs(5), run).await;
        let report = report.expect("it ends").expect("supervisor finished");
        assert_eq!(report.received, 0, "nothing was polled");
        assert!(
            !entries(&log)
                .iter()
                .any(|entry| entry.starts_with("accept:"))
        );
    }

    #[tokio::test]
    async fn a_refusal_runs_the_work_it_owes() {
        let log = order_log();
        let mut handler = RecoveringHandler::new(&log);
        handler.inner.refuse_on = Some("new".to_owned());
        let done = Arc::clone(&log);
        let work: Work = Box::pin(async move { done.lock().unwrap().push("owed".to_owned()) });
        handler.owed.lock().unwrap().push(work);
        let (state, stop, run) = recovering(handler, &log, test_config());
        wait_until(
            || entries(&log).contains(&"owed".to_owned()),
            "the owed work",
        )
        .await;
        wait_until(|| state.inflight() == 0, "its end").await;
        let _ = stop.send(true);
        let report = run.await.expect("supervisor finished");
        assert!(entries(&log).contains(&"settled:m1:false".to_owned()));
        assert_eq!((report.completed, state.rejected()), (1, 1), "{report:?}");
    }
}
