//! Who owns a chat right now, and what a message does when it arrives
//! while a turn is already running.
//!
//! [`Live`] keeps one [`Slot`] per route key K behind its own async lock.
//! An arrival on an idle K reserves a worker before [`Live::accept`]
//! returns, so two messages can never start two turns. An arrival on a
//! busy K is committed to the mailbox first and then, by [`Mode`], waits
//! its turn, is steered into the running turn, or interrupts it.
//!
//! The mailbox decides, the slot only remembers. A duplicate or a full
//! queue is refused by the mailbox transaction before anything live is
//! touched, so neither can cancel or steer a turn. The key lock is held
//! across that one short transaction and never across a turn; lock and
//! transaction move into the blocking task together, so a caller that is
//! dropped half-way cannot leave the two disagreeing.
//!
//! A worker owns its K through a [`Lease`]. Each turn it runs has its own
//! generation, cancellation token and steer inbox, and every completion
//! names the generation it is for, so a late result can neither settle nor
//! release a newer turn. Generations are unique across the whole [`Live`],
//! also after a slot was evicted. A lease dropped without a completion (a
//! panicked or aborted worker) frees the K by itself: the next arrival or
//! [`Live::reserve`] settles the abandoned turn as failed, never reruns
//! it, and carries on with the queue.
//!
//! Steered rows are settled with the turn. What the agent loop drained
//! shares the turn's fate; what it never drained goes back to waiting in
//! its original place. After a process crash the mailbox marks them
//! uncertain instead ([`Mailbox::recover`]).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use hermes_agent::turn_factory::{ProfileSecrets, TELEGRAM_FOLLOWUP_GRACE_KEY};
use hermes_agent::{CancellationToken, STEER_QUEUE_CAPACITY, SteerInbox};
use hermes_contracts::ContractsError;
use hermes_gateway::{Event, FileKind};
use hermes_store::messaging::{Claim, Mailbox};
use hermes_store::{StoreError, StoreResult};
use serde::{Deserialize, Serialize};

/// Follow-up grace when [`TELEGRAM_FOLLOWUP_GRACE_KEY`] is unset or
/// unusable, in seconds.
pub const DEFAULT_FOLLOWUP_GRACE_SECONDS: f64 = 3.0;
/// How far before the turn's start a send time may lie and still count as
/// a follow-up: Telegram reports whole seconds.
const GRACE_CLOCK_SKEW_SECONDS: f64 = 1.0;
/// The one platform with a follow-up grace window.
const GRACE_PLATFORM: &str = "telegram";

/// The follow-up grace window from the profile's captured settings:
/// [`DEFAULT_FOLLOWUP_GRACE_SECONDS`] when missing, not a number or not
/// finite. Zero or less disables the window. Read it once, for
/// [`Live::new`].
pub fn followup_grace(secrets: &ProfileSecrets) -> f64 {
    secrets
        .get(TELEGRAM_FOLLOWUP_GRACE_KEY)
        .and_then(|raw| raw.trim().parse::<f64>().ok())
        .filter(|seconds| seconds.is_finite())
        .unwrap_or(DEFAULT_FOLLOWUP_GRACE_SECONDS)
}

/// One accepted input, stored as the waiting row's body and never changed
/// afterwards.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Queued {
    /// The accepted event.
    pub event: Event,
    /// A model for this one turn only.
    pub model: Option<String>,
    /// The parent session, when this input runs as a child.
    pub parent: Option<String>,
    /// Whether the child starts from a copy of the parent's context.
    pub fork: bool,
}

impl Queued {
    /// The stored form. A callback is refused: its action must never be
    /// written to the mailbox.
    fn encode(&self) -> Result<Vec<u8>, String> {
        if self.event.callback.is_some() {
            return Err("a callback is not a chat turn and is never queued".to_owned());
        }
        serde_json::to_vec(self).map_err(|_| "the event could not be encoded".to_owned())
    }

    /// The text to steer with: plain, nonblank text that asks for nothing
    /// only a turn of its own can give it.
    fn steer_text(&self) -> Option<&str> {
        let text = self.event.msg.text.trim();
        let plain = self.event.files.is_empty()
            && self.model.is_none()
            && self.parent.is_none()
            && !self.fork;
        (plain && !text.is_empty()).then_some(text)
    }

    /// Whether the event carries a photo. Album photos arrive as a burst of
    /// events, so one never interrupts the turn the first one started.
    fn has_photo(&self) -> bool {
        self.event.files.iter().any(|f| f.kind == FileKind::Image)
    }
}

/// What a message does while a turn is running.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Wait for the next turn.
    Queue,
    /// Join the running turn.
    Steer,
    /// Stop the running turn and run next.
    Interrupt,
}

/// What [`Live::accept`] did with an arrival.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// The chat was idle; the caller now owns its worker.
    Start,
    /// Waiting for a later turn.
    Queued,
    /// Handed to the running turn.
    Steered,
    /// Waiting, and the running turn was cancelled for it.
    Interrupted,
    /// This event was accepted before; nothing happened.
    Duplicate,
    /// The queue is full; nothing was stored or touched.
    Full,
}

/// Where the worker of a busy chat is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Reserved, or preparing a turn the agent has not started.
    Starting,
    /// The agent is running: it can be steered and interrupted.
    Running,
    /// The agent is running work an interrupt would destroy (subagents or
    /// compression): only a stop may cancel it.
    Protected,
    /// The agent has returned; its answer is being delivered and settled.
    Finishing,
}

/// How a turn ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// It completed.
    Done,
    /// It failed.
    Failed,
    /// It was interrupted or stopped.
    Cancelled,
}

impl Outcome {
    /// The mailbox state the turn's rows end in.
    fn state(self) -> &'static str {
        match self {
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

/// One message offered to [`Live::accept`].
#[derive(Debug, Clone)]
pub struct Arrival {
    /// Canonical route key K.
    pub k: String,
    /// Canonical event id I.
    pub id: String,
    /// The chat's busy mode.
    pub mode: Mode,
    /// The accepted input.
    pub queued: Queued,
    /// Arrival time, UTC seconds.
    pub now: f64,
}

/// The result of [`Live::accept`].
#[derive(Debug)]
pub struct Admitted {
    /// What happened to the arrival.
    pub action: Action,
    /// The worker reservation the caller must drive. Always present with
    /// [`Action::Start`]; also with [`Action::Full`] when the chat was idle
    /// behind a full backlog, which needs a worker to drain.
    pub lease: Option<Lease>,
}

/// Exclusive ownership of one chat's worker. Dropping it gives the chat
/// up, whatever state the worker was in.
#[must_use = "dropping the lease releases the chat"]
#[derive(Debug)]
pub struct Lease {
    k: String,
    alive: Arc<()>,
}

impl Lease {
    /// The route key this lease owns.
    pub fn k(&self) -> &str {
        &self.k
    }
}

/// One turn a worker must run and then pass to [`Live::complete`].
#[derive(Debug)]
pub struct Turn {
    /// Canonical route key K.
    pub k: String,
    /// The turn's generation.
    pub generation: u64,
    /// The mailbox row the turn answers.
    pub seq: i64,
    /// The stored input.
    pub queued: Queued,
    /// Fires on an interrupt or a stop. Already fired when the chat was
    /// stopped before the turn began.
    pub cancel: CancellationToken,
    /// The inbox the agent loop drains. Only [`Live`] pushes into it.
    pub steer: Arc<SteerInbox>,
    /// Guards work an interrupt must not destroy.
    pub shield: Shield,
}

/// What follows a completed turn.
#[derive(Debug)]
pub enum Next {
    /// The same worker runs this turn now.
    Turn(Box<Turn>),
    /// Nothing is waiting; the chat is idle and the lease is spent.
    Released,
    /// The completion was for a turn that no longer owns the chat. It
    /// changed nothing, and its answer must not be delivered.
    Stale,
}

/// Result of [`Live::stop`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stop {
    /// This stop was already carried out.
    Duplicate,
    /// Nothing was running.
    Idle,
    /// The turn was cancelled.
    Stopped {
        /// The cancelled generation.
        generation: u64,
        /// Where it was when the stop arrived.
        phase: Phase,
        /// Its approval requests still waiting, for the caller to deny.
        approvals: Vec<String>,
    },
}

/// A read-only view of a busy chat.
#[derive(Debug, Clone, PartialEq)]
pub struct View {
    /// The current generation.
    pub generation: u64,
    /// The user whose message the turn answers.
    pub actor: String,
    /// The session, once the agent is running.
    pub sid: Option<String>,
    /// When the turn started, UTC seconds.
    pub started: f64,
    /// Where the worker is.
    pub phase: Phase,
    /// Approval requests the turn is waiting on.
    pub approvals: Vec<String>,
}

/// Marks a turn as protected while any [`Protection`] is held. It needs no
/// key lock, so a synchronous turn observer can use it.
#[derive(Debug, Clone, Default)]
pub struct Shield(Arc<AtomicUsize>);

impl Shield {
    /// Protect the turn until the returned guard is dropped.
    pub fn protect(&self) -> Protection {
        self.0.fetch_add(1, Ordering::SeqCst);
        Protection(Arc::clone(&self.0))
    }

    fn held(&self) -> bool {
        self.0.load(Ordering::SeqCst) > 0
    }
}

/// Keeps a turn protected from interrupts while it exists.
#[must_use = "dropping the guard ends the protection"]
#[derive(Debug)]
pub struct Protection(Arc<AtomicUsize>);

impl Drop for Protection {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The live state of one chat, guarded by its key lock.
#[derive(Default)]
pub struct Slot {
    generation: u64,
    actor: String,
    sid: Option<String>,
    started: f64,
    /// The worker flag: set while the worker's [`Lease`] exists.
    worker: Weak<()>,
    cancel: CancellationToken,
    steer: Arc<SteerInbox>,
    approvals: Vec<String>,
    /// `None` while idle. [`Phase::Protected`] is derived, never stored.
    phase: Option<Phase>,
    shield: Shield,
    /// A stop was carried out on this generation.
    stopped: bool,
    /// The running row, until it is settled.
    row: Option<i64>,
    /// Rows pushed into `steer`, in push order.
    steering: Vec<i64>,
    /// Steered rows the agent loop never drained, waiting to be deferred.
    leftover: VecDeque<i64>,
}

impl Slot {
    fn busy(&self) -> bool {
        self.worker.strong_count() > 0
    }

    /// Whether rows are still to be settled.
    fn unsettled(&self) -> bool {
        self.row.is_some() || !self.steering.is_empty() || !self.leftover.is_empty()
    }

    fn current_phase(&self) -> Option<Phase> {
        match self.phase? {
            Phase::Running if self.shield.held() => Some(Phase::Protected),
            phase => Some(phase),
        }
    }

    /// Whether the turn may still be steered or interrupted: the agent is
    /// running, unprotected, and nobody has cancelled it yet. An explicit
    /// stop cancels, so it always wins over a later steer or interrupt.
    fn reachable(&self) -> bool {
        self.current_phase() == Some(Phase::Running) && !self.cancel.is_cancelled()
    }

    /// Fresh live state for a new generation. Every row of the previous one
    /// must already be settled.
    fn renew(&mut self, generation: u64, worker: Weak<()>, now: f64) {
        *self = Self {
            generation,
            worker,
            started: now,
            phase: Some(Phase::Starting),
            ..Self::default()
        };
    }

    fn reserve(&mut self, k: &str, actor: &str, now: f64, generations: &AtomicU64) -> Lease {
        let alive = Arc::new(());
        self.renew(next(generations), Arc::downgrade(&alive), now);
        self.actor = actor.to_owned();
        Lease {
            k: k.to_owned(),
            alive,
        }
    }

    /// Whether the chat is idle, after settling what a vanished worker left
    /// behind: its turn is failed and never rerun. Callers decide on this
    /// one answer, because a lease can be dropped at any moment; a worker
    /// that vanishes later is settled by the next call.
    fn idle(&mut self, mailbox: &Mailbox) -> StoreResult<bool> {
        if self.busy() {
            return Ok(false);
        }
        self.cancel.cancel();
        if self.unsettled() {
            eprintln!(
                "hermes-daemon messaging: a chat worker ended without settling generation {}; \
                 its turn is marked failed",
                self.generation
            );
            self.settle(mailbox, Outcome::Failed)?;
        }
        *self = Self::default();
        Ok(true)
    }

    /// Settle every row of the current turn. Each row is forgotten only
    /// once the mailbox has moved it, so a failed call can be repeated.
    fn settle(&mut self, mailbox: &Mailbox, outcome: Outcome) -> StoreResult<()> {
        self.phase = Some(Phase::Finishing);
        let mut steered_state = outcome.state();
        if let Some(sid) = &self.sid {
            // Draining here, not counting, so that an agent loop that is
            // somehow still alive cannot also consume what is deferred.
            // The loop drains in push order: what is left is the tail.
            let left = self.steer.drain(sid).len();
            match self.steering.len().checked_sub(left) {
                Some(consumed) => self.leftover.extend(self.steering.split_off(consumed)),
                None => {
                    eprintln!(
                        "hermes-daemon messaging: generation {} holds {left} unread steers but \
                         registered {}; none is replayed",
                        self.generation,
                        self.steering.len()
                    );
                    steered_state = Outcome::Failed.state();
                }
            }
        }
        if let Some(seq) = self.row {
            settled(mailbox.finish(seq, outcome.state()))?;
            self.row = None;
        }
        while let Some(&seq) = self.steering.first() {
            settled(mailbox.finish(seq, steered_state))?;
            self.steering.remove(0);
        }
        while let Some(&seq) = self.leftover.front() {
            // A stop covers what was steered into the stopped turn.
            settled(if self.stopped {
                mailbox.finish(seq, Outcome::Cancelled.state())
            } else {
                mailbox.defer(seq)
            })?;
            self.leftover.pop_front();
        }
        Ok(())
    }

    /// Move the oldest waiting row to running. A row that cannot be read is
    /// failed and skipped.
    fn pull(&mut self, mailbox: &Mailbox, k: &str) -> StoreResult<Option<(i64, Queued)>> {
        while let Some((seq, body)) = mailbox.take(k)? {
            self.row = Some(seq);
            if let Ok(queued) = serde_json::from_slice(&body) {
                return Ok(Some((seq, queued)));
            }
            eprintln!(
                "hermes-daemon messaging: mailbox row {seq} is not a readable event; \
                 it is marked failed"
            );
            settled(mailbox.finish(seq, Outcome::Failed.state()))?;
            self.row = None;
        }
        Ok(None)
    }

    /// Make the pulled row this generation's turn.
    fn arm(&mut self, k: &str, seq: i64, queued: Queued) -> Turn {
        self.row = Some(seq);
        self.actor.clone_from(&queued.event.msg.user_id);
        Turn {
            k: k.to_owned(),
            generation: self.generation,
            seq,
            queued,
            cancel: self.cancel.clone(),
            steer: Arc::clone(&self.steer),
            shield: self.shield.clone(),
        }
    }

    /// Hand the waiting row `seq` to the running turn, or leave it waiting
    /// when it cannot be steered or the inbox is full.
    fn inject(&mut self, mailbox: &Mailbox, seq: i64, queued: &Queued) -> StoreResult<Action> {
        let (Some(sid), Some(text)) = (self.sid.as_deref(), queued.steer_text()) else {
            return Ok(Action::Queued);
        };
        if self.steer.pending(sid) >= STEER_QUEUE_CAPACITY {
            return Ok(Action::Queued);
        }
        mailbox.mark_steering(seq)?;
        if let Err(error) = self.steer.push(sid, text) {
            eprintln!("hermes-daemon messaging: a steer was refused ({error}); it waits instead");
            mailbox.defer(seq)?;
            return Ok(Action::Queued);
        }
        self.steering.push(seq);
        Ok(Action::Steered)
    }
}

/// The live chats of one profile.
pub struct Live {
    grace: f64,
    generations: Arc<AtomicU64>,
    slots: Mutex<HashMap<String, Arc<tokio::sync::Mutex<Slot>>>>,
}

impl Live {
    /// No live chats. `grace` is [`followup_grace`], resolved once.
    pub fn new(grace: f64) -> Self {
        Self {
            grace,
            generations: Arc::default(),
            slots: Mutex::default(),
        }
    }

    /// Admit one arrival.
    ///
    /// The event is committed to the mailbox before anything live changes,
    /// and [`Action::Duplicate`] and [`Action::Full`] change nothing. On an
    /// idle chat the worker is reserved before this returns. An error means
    /// the caller must not acknowledge the event; delivering it again is
    /// safe.
    pub async fn accept(&self, mailbox: &Mailbox, arrival: Arrival) -> Result<Admitted, String> {
        let body = arrival.queued.encode()?;
        let seconds = whole_seconds(arrival.now)?;
        let (grace, generations) = (self.grace, Arc::clone(&self.generations));
        let k = arrival.k.clone();
        self.locked(&k, mailbox, move |slot, mailbox| {
            let Arrival {
                k,
                id,
                mode,
                queued,
                now,
            } = arrival;
            let idle = slot.idle(mailbox)?;
            let claim = mailbox.enqueue(&k, &id, &body, seconds)?;
            if idle {
                let actor = queued.event.msg.user_id.as_str();
                let action = match claim {
                    Claim::Duplicate => {
                        return Ok(Admitted {
                            action: Action::Duplicate,
                            lease: None,
                        });
                    }
                    Claim::New(_) => Action::Start,
                    Claim::Full => Action::Full,
                };
                return Ok(Admitted {
                    action,
                    lease: Some(slot.reserve(&k, actor, now, &generations)),
                });
            }
            let action = match (claim, mode) {
                (Claim::Duplicate, _) => Action::Duplicate,
                (Claim::Full, _) => Action::Full,
                (Claim::New(_), _)
                    if !slot.reachable() || in_grace(&queued.event, slot.started, grace, now) =>
                {
                    Action::Queued
                }
                (Claim::New(seq), Mode::Steer) => slot.inject(mailbox, seq, &queued)?,
                (Claim::New(_), Mode::Interrupt) if !queued.has_photo() => {
                    slot.cancel.cancel();
                    Action::Interrupted
                }
                (Claim::New(_), Mode::Queue | Mode::Interrupt) => Action::Queued,
            };
            Ok(Admitted {
                action,
                lease: None,
            })
        })
        .await
    }

    /// Reserve a worker for a chat that has waiting rows but no arrival to
    /// start one: after a restart ([`Mailbox::recover`]) or a panicked
    /// worker. `None` when it already has a worker.
    pub async fn reserve(
        &self,
        mailbox: &Mailbox,
        k: &str,
        now: f64,
    ) -> Result<Option<Lease>, String> {
        whole_seconds(now)?;
        let (key, generations) = (k.to_owned(), Arc::clone(&self.generations));
        self.locked(k, mailbox, move |slot, mailbox| {
            Ok(slot
                .idle(mailbox)?
                .then(|| slot.reserve(&key, "", now, &generations)))
        })
        .await
    }

    /// The first turn of a new reservation: the oldest waiting row. `None`
    /// when nothing is waiting, which releases the chat, or when this lease
    /// does not own it or already began.
    pub async fn begin(&self, mailbox: &Mailbox, lease: &Lease) -> Result<Option<Turn>, String> {
        let (k, alive) = (lease.k.clone(), Arc::downgrade(&lease.alive));
        self.locked(&lease.k, mailbox, move |slot, mailbox| {
            if !Weak::ptr_eq(&slot.worker, &alive) || slot.unsettled() {
                return Ok(None);
            }
            let next = slot.pull(mailbox, &k)?;
            if next.is_none() {
                *slot = Slot::default();
            }
            Ok(next.map(|(seq, queued)| slot.arm(&k, seq, queued)))
        })
        .await
    }

    /// Record that the agent is about to run `turn` in session `sid`. From
    /// here it can be steered and interrupted. `false` when the turn no
    /// longer owns the chat and must not run.
    pub async fn running(&self, turn: &Turn, sid: &str) -> bool {
        self.current(&turn.k, turn.generation, |slot| {
            slot.sid = Some(sid.to_owned());
            slot.phase = Some(Phase::Running);
        })
        .await
        .is_some()
    }

    /// Record that the agent returned. Later arrivals wait for the next
    /// turn. `false` when the turn no longer owns the chat, and its answer
    /// must not be delivered.
    pub async fn finishing(&self, turn: &Turn) -> bool {
        self.current(&turn.k, turn.generation, |slot| {
            slot.phase = Some(Phase::Finishing);
        })
        .await
        .is_some()
    }

    /// Settle `turn` and, under the same key lock, take the next waiting
    /// row or release the chat.
    ///
    /// The worker and the generation must both still be current; otherwise
    /// nothing changes and the result is [`Next::Stale`]. After an error the
    /// turn is still owned and the call can be repeated.
    pub async fn complete(
        &self,
        mailbox: &Mailbox,
        lease: &Lease,
        turn: &Turn,
        outcome: Outcome,
        now: f64,
    ) -> Result<Next, String> {
        whole_seconds(now)?;
        if turn.k != lease.k {
            return Ok(Next::Stale);
        }
        let generations = Arc::clone(&self.generations);
        let (k, alive, generation) = (
            lease.k.clone(),
            Arc::downgrade(&lease.alive),
            turn.generation,
        );
        self.locked(&lease.k, mailbox, move |slot, mailbox| {
            if slot.generation != generation || !Weak::ptr_eq(&slot.worker, &alive) {
                return Ok(Next::Stale);
            }
            slot.settle(mailbox, outcome)?;
            // The generation advances only once the next row is in hand, so
            // a failure up to here leaves this completion repeatable.
            let Some((seq, queued)) = slot.pull(mailbox, &k)? else {
                *slot = Slot::default();
                return Ok(Next::Released);
            };
            slot.renew(next(&generations), alive, now);
            Ok(Next::Turn(Box::new(slot.arm(&k, seq, queued))))
        })
        .await
    }

    /// Carry out the stop command with event id `id` on K, once.
    ///
    /// A stop cancels the turn in every phase, also a protected one, and
    /// from then on nothing can be steered into it. What was steered but
    /// not read is cancelled with it. Waiting rows are left alone.
    pub async fn stop(
        &self,
        mailbox: &Mailbox,
        k: &str,
        id: &str,
        now: f64,
    ) -> Result<Stop, String> {
        let seconds = whole_seconds(now)?;
        let (key, id) = (k.to_owned(), id.to_owned());
        self.locked(k, mailbox, move |slot, mailbox| {
            slot.idle(mailbox)?;
            if !mailbox.claim_control(&key, &id, seconds)? {
                return Ok(Stop::Duplicate);
            }
            let Some(phase) = slot.current_phase() else {
                return Ok(Stop::Idle);
            };
            slot.stopped = true;
            slot.cancel.cancel();
            Ok(Stop::Stopped {
                generation: slot.generation,
                phase,
                approvals: std::mem::take(&mut slot.approvals),
            })
        })
        .await
    }

    /// Remember approval request `request` on the turn that asked. `false`
    /// when that turn is over or cancelled: nobody is waiting any more.
    pub async fn approval_opened(&self, k: &str, generation: u64, request: &str) -> bool {
        self.current(k, generation, |slot| {
            let open = !slot.cancel.is_cancelled();
            if open && !slot.approvals.iter().any(|id| id == request) {
                slot.approvals.push(request.to_owned());
            }
            open
        })
        .await
        .unwrap_or(false)
    }

    /// Forget an approval request that was answered or given up.
    pub async fn approval_closed(&self, k: &str, generation: u64, request: &str) {
        self.current(k, generation, |slot| {
            slot.approvals.retain(|id| id != request);
        })
        .await;
    }

    /// What K is doing, `None` when idle.
    pub async fn view(&self, k: &str) -> Option<View> {
        let slot = self.existing(k)?.lock_owned().await;
        if !slot.busy() {
            return None;
        }
        Some(View {
            generation: slot.generation,
            actor: slot.actor.clone(),
            sid: slot.sid.clone(),
            started: slot.started,
            phase: slot.current_phase()?,
            approvals: slot.approvals.clone(),
        })
    }

    /// Run `f` on K's slot when `generation` still owns it.
    async fn current<T>(
        &self,
        k: &str,
        generation: u64,
        f: impl FnOnce(&mut Slot) -> T,
    ) -> Option<T> {
        let mut slot = self.existing(k)?.lock_owned().await;
        (slot.busy() && slot.generation == generation).then(|| f(&mut slot))
    }

    /// Run one short mailbox transaction under K's lock, on a blocking
    /// thread that owns the lock until it is done.
    async fn locked<T: Send + 'static>(
        &self,
        k: &str,
        mailbox: &Mailbox,
        f: impl FnOnce(&mut Slot, &Mailbox) -> StoreResult<T> + Send + 'static,
    ) -> Result<T, String> {
        let slot = Arc::clone(self.map().entry(k.to_owned()).or_default());
        let mut slot = slot.lock_owned().await;
        let mailbox = mailbox.clone();
        let result = tokio::task::spawn_blocking(move || f(&mut slot, &mailbox)).await;
        self.evict(k);
        result
            .map_err(|_| "mailbox task failed".to_owned())?
            .map_err(|error| error.to_string())
    }

    fn existing(&self, k: &str) -> Option<Arc<tokio::sync::Mutex<Slot>>> {
        self.map().get(k).map(Arc::clone)
    }

    /// Drop K's slot when it is idle, settled and referenced by nobody but
    /// the map. The map lock keeps a new reference from appearing here.
    fn evict(&self, k: &str) {
        let mut slots = self.map();
        let idle = slots.get(k).is_some_and(|slot| {
            Arc::strong_count(slot) == 1
                && slot
                    .try_lock()
                    .is_ok_and(|slot| !slot.busy() && !slot.unsettled())
        });
        if idle {
            slots.remove(k);
        }
    }

    /// The slot map. Every edit is one map call, so a poisoned lock is
    /// recovered rather than stopping every chat.
    fn map(&self) -> MutexGuard<'_, HashMap<String, Arc<tokio::sync::Mutex<Slot>>>> {
        self.slots.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The next generation, never reused and never zero.
fn next(generations: &AtomicU64) -> u64 {
    generations.fetch_add(1, Ordering::SeqCst) + 1
}

/// Whether `event` is a Telegram text or voice message sent within the
/// grace window of a turn that started at `started`. It continues the
/// message that started the turn, so it waits whatever the mode.
fn in_grace(event: &Event, started: f64, grace: f64, now: f64) -> bool {
    let text_or_voice = event.files.iter().all(|f| f.kind == FileKind::Voice);
    if event.msg.platform != GRACE_PLATFORM || !text_or_voice || grace <= 0.0 {
        return false;
    }
    let sent = event.msg.timestamp;
    // The adapter reports zero when the platform sent no date.
    let sent = if sent.is_finite() && sent > 0.0 {
        sent
    } else {
        now
    };
    (-GRACE_CLOCK_SKEW_SECONDS..=grace).contains(&(sent - started))
}

/// `now` as the mailbox's whole UTC seconds.
fn whole_seconds(now: f64) -> Result<i64, String> {
    if !now.is_finite() || now < 0.0 {
        return Err("the arrival time is not a valid UTC time".to_owned());
    }
    Ok(now as i64)
}

/// A row the mailbox says is no longer ours has been settled by someone
/// else. Report it and move on: retrying could never succeed and would
/// hold the chat for good.
fn settled(result: StoreResult<()>) -> StoreResult<()> {
    match result {
        Err(StoreError::Contracts(ContractsError::Conflict(detail))) => {
            eprintln!("hermes-daemon messaging: a turn's row was already settled: {detail}");
            Ok(())
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use hermes_agent::turn_factory::ProcessEnvSnapshot;
    use hermes_gateway::{InboundMessage, RemoteFile};
    use hermes_store::messaging::MAILBOX_CAPACITY;
    use serde_json::json;

    const T: f64 = 1_000.0;
    const SID: &str = "s1";

    struct Rig {
        _home: tempfile::TempDir,
        mailbox: Mailbox,
        live: Live,
    }

    fn rig() -> Rig {
        let home = tempfile::tempdir().unwrap();
        Rig {
            mailbox: Mailbox::open(home.path()).unwrap(),
            live: Live::new(DEFAULT_FOLLOWUP_GRACE_SECONDS),
            _home: home,
        }
    }

    fn key(chat: &str) -> String {
        json!(["telegram", "main", chat, "dm", null, null]).to_string()
    }

    fn id(event: &str) -> String {
        json!(["telegram", "main", "42", event]).to_string()
    }

    /// A Telegram text sent `offset` seconds after [`T`]; `text` doubles as
    /// the event id.
    fn message(text: &str, offset: f64) -> Queued {
        Queued {
            event: Event::legacy(InboundMessage {
                platform: "telegram".to_owned(),
                chat_id: "42".to_owned(),
                user_id: "u1".to_owned(),
                text: text.to_owned(),
                message_id: Some(text.to_owned()),
                timestamp: T + offset,
            }),
            model: None,
            parent: None,
            fork: false,
        }
    }

    fn with_file(text: &str, offset: f64, kind: FileKind) -> Queued {
        let mut queued = message(text, offset);
        queued.event.files.push(RemoteFile {
            id: "f".to_owned(),
            kind,
            name: None,
            mime: None,
            size: None,
        });
        queued
    }

    impl Rig {
        /// Offer `queued` at its own send time.
        async fn offer(&self, chat: &str, mode: Mode, queued: Queued) -> Admitted {
            let now = queued.event.msg.timestamp;
            let event = queued.event.event_id.clone();
            let arrival = Arrival {
                k: key(chat),
                id: id(&event),
                mode,
                queued,
                now,
            };
            self.live.accept(&self.mailbox, arrival).await.unwrap()
        }

        async fn action(&self, mode: Mode, queued: Queued) -> Action {
            let admitted = self.offer("A", mode, queued).await;
            assert!(admitted.lease.is_none(), "a busy chat has one owner");
            admitted.action
        }

        /// Start chat A at [`T`] with event `first` and run its agent.
        async fn started(&self) -> (Lease, Turn) {
            let admitted = self.offer("A", Mode::Queue, message("first", 0.0)).await;
            assert_eq!(admitted.action, Action::Start);
            let lease = admitted.lease.unwrap();
            let turn = self.begin(&lease).await.unwrap();
            assert_eq!(text(&turn), "first");
            assert!(self.live.running(&turn, SID).await);
            (lease, turn)
        }

        async fn begin(&self, lease: &Lease) -> Option<Turn> {
            self.live.begin(&self.mailbox, lease).await.unwrap()
        }

        async fn complete(&self, lease: &Lease, turn: &Turn, outcome: Outcome) -> Next {
            self.live
                .complete(&self.mailbox, lease, turn, outcome, T + 100.0)
                .await
                .unwrap()
        }

        async fn stop(&self, event: &str) -> Stop {
            self.live
                .stop(&self.mailbox, &key("A"), &id(event), T + 50.0)
                .await
                .unwrap()
        }

        /// Run every remaining turn of `lease`, returning their texts.
        async fn drain(&self, lease: &Lease, turn: Turn, outcome: Outcome) -> Vec<String> {
            let mut texts = Vec::new();
            let mut next = self.complete(lease, &turn, outcome).await;
            while let Next::Turn(turn) = next {
                texts.push(text(&turn).to_owned());
                next = self.complete(lease, &turn, Outcome::Done).await;
            }
            assert!(matches!(next, Next::Released));
            texts
        }

        /// Whether `event` was accepted before, without storing anything new
        /// on chat A.
        fn known(&self, event: &str) -> bool {
            !self
                .mailbox
                .claim_control(&key("probe"), &id(event), 1)
                .unwrap()
        }

        fn slots(&self) -> usize {
            self.live.map().len()
        }
    }

    fn text(turn: &Turn) -> &str {
        &turn.queued.event.msg.text
    }

    #[tokio::test]
    async fn busy_interleave() {
        let rig = rig();
        let a1 = rig.offer("A", Mode::Queue, message("a1", 0.0)).await;
        let a2 = rig.offer("A", Mode::Queue, message("a2", 1.0)).await;
        let b1 = rig.offer("B", Mode::Queue, message("b1", 1.0)).await;
        assert_eq!(
            [a1.action, a2.action, b1.action],
            [Action::Start, Action::Queued, Action::Start]
        );
        assert!(a2.lease.is_none(), "one worker for A");
        let (a, b) = (a1.lease.unwrap(), b1.lease.unwrap());
        assert_eq!((a.k(), b.k()), (key("A").as_str(), key("B").as_str()));

        let turn_a = rig.begin(&a).await.unwrap();
        let turn_b = rig.begin(&b).await.unwrap();
        assert_ne!(turn_a.generation, turn_b.generation);
        assert!(rig.begin(&a).await.is_none(), "a lease begins once");
        // B finishes while A still runs.
        assert!(rig.drain(&b, turn_b, Outcome::Done).await.is_empty());
        assert_eq!(rig.slots(), 1, "the idle chat is evicted");
        assert_eq!(text(&turn_a), "a1");
        assert_eq!(rig.drain(&a, turn_a, Outcome::Done).await, ["a2"]);
        assert_eq!(rig.slots(), 0);
        assert_eq!(rig.live.view(&key("A")).await, None);
    }

    #[tokio::test]
    async fn busy_start_race_has_one_owner() {
        for round in 0..5 {
            let rig = rig();
            let offers = (0..8).map(|n| {
                let queued = message(&format!("m{round}-{n}"), 0.0);
                rig.offer("A", Mode::Interrupt, queued)
            });
            let admitted = futures::future::join_all(offers).await;
            let starts = admitted.iter().filter(|a| a.action == Action::Start);
            assert_eq!(starts.count(), 1);
            assert_eq!(admitted.iter().filter(|a| a.lease.is_some()).count(), 1);
        }
    }

    #[tokio::test]
    async fn busy_grace() {
        for mode in [Mode::Steer, Mode::Interrupt] {
            for (offset, waits) in [(-1.01, false), (-1.0, true), (3.0, true), (3.01, false)] {
                let rig = rig();
                let (lease, turn) = rig.started().await;
                let action = rig.action(mode, message("next", offset)).await;
                let acted = match mode {
                    Mode::Steer => Action::Steered,
                    _ => Action::Interrupted,
                };
                let expected = if waits { Action::Queued } else { acted };
                assert_eq!(action, expected, "{mode:?} at {offset}");
                assert_eq!(turn.cancel.is_cancelled(), action == Action::Interrupted);
                drop(lease);
            }
        }
    }

    #[tokio::test]
    async fn busy_grace_covers_telegram_text_and_voice_only() {
        let rig = rig();
        let (_lease, turn) = rig.started().await;
        let voice = with_file("voice", 1.0, FileKind::Voice);
        assert_eq!(rig.action(Mode::Interrupt, voice).await, Action::Queued);
        // Fast texts stay separate rows.
        for text in ["t1", "t2"] {
            let action = rig.action(Mode::Interrupt, message(text, 1.0)).await;
            assert_eq!(action, Action::Queued);
        }
        // A message without a send time counts from its arrival.
        let mut undated = message("undated", 0.0);
        undated.event.msg.timestamp = 0.0;
        let arrival = Arrival {
            k: key("A"),
            id: id("undated"),
            mode: Mode::Interrupt,
            queued: undated,
            now: T + 2.0,
        };
        let admitted = rig.live.accept(&rig.mailbox, arrival).await.unwrap();
        assert_eq!(admitted.action, Action::Queued);
        assert!(!turn.cancel.is_cancelled());

        let document = with_file("doc", 1.0, FileKind::Document);
        assert_eq!(
            rig.action(Mode::Interrupt, document).await,
            Action::Interrupted
        );
    }

    #[tokio::test]
    async fn busy_grace_is_for_telegram_and_can_be_disabled() {
        let mut slack = message("slack", 1.0);
        slack.event.msg.platform = "slack".to_owned();
        let rig_default = rig();
        let (_lease, _turn) = rig_default.started().await;
        let action = rig_default.action(Mode::Interrupt, slack).await;
        assert_eq!(action, Action::Interrupted);

        for grace in [0.0, -5.0] {
            let mut rig = rig();
            rig.live = Live::new(grace);
            let (_lease, _turn) = rig.started().await;
            let action = rig.action(Mode::Interrupt, message("now", 0.0)).await;
            assert_eq!(action, Action::Interrupted, "grace {grace}");
        }
    }

    #[test]
    fn busy_grace_setting_defaults_when_unusable() {
        let home = tempfile::tempdir().unwrap();
        let grace = |value: Option<&str>| {
            let env = ProcessEnvSnapshot::from_vars(
                value.map(|value| (TELEGRAM_FOLLOWUP_GRACE_KEY, value)),
            );
            followup_grace(&ProfileSecrets::load(&env, home.path(), None))
        };
        for unusable in [None, Some(""), Some("soon"), Some("NaN"), Some("inf")] {
            assert_eq!(
                grace(unusable),
                DEFAULT_FOLLOWUP_GRACE_SECONDS,
                "{unusable:?}"
            );
        }
        assert_eq!(grace(Some(" 2.5 ")), 2.5);
        assert_eq!(grace(Some("0")), 0.0);
        assert_eq!(grace(Some("-1")), -1.0);
    }

    #[tokio::test]
    async fn busy_steer_full() {
        let rig = rig();
        let (lease, turn) = rig.started().await;
        for n in 0..STEER_QUEUE_CAPACITY {
            let action = rig
                .action(Mode::Steer, message(&format!(" s{n} "), 10.0))
                .await;
            assert_eq!(action, Action::Steered, "{n}");
        }
        let action = rig.action(Mode::Steer, message("s16", 10.0)).await;
        assert_eq!(action, Action::Queued, "the 17th waits");
        assert_eq!(turn.steer.pending(SID), STEER_QUEUE_CAPACITY);
        assert!(!turn.cancel.is_cancelled());

        let read = turn.steer.drain(SID);
        assert_eq!(read.len(), STEER_QUEUE_CAPACITY);
        assert_eq!(read[0], "s0", "trimmed and in order");
        // Read steers are consumed; only the 17th becomes a turn.
        assert_eq!(rig.drain(&lease, turn, Outcome::Done).await, ["s16"]);
    }

    #[tokio::test]
    async fn busy_steer_leftovers_run_next_in_order() {
        let rig = rig();
        let (lease, turn) = rig.started().await;
        for text in ["s1", "s2"] {
            rig.action(Mode::Steer, message(text, 10.0)).await;
        }
        assert_eq!(turn.steer.drain(SID), ["s1", "s2"]);
        rig.action(Mode::Steer, message("s3", 11.0)).await;
        rig.action(Mode::Queue, message("q", 12.0)).await;
        // The same words twice are two inputs.
        rig.action(Mode::Steer, message("s4", 13.0)).await;
        // Its agent returned without reading the last two.
        assert!(rig.live.finishing(&turn).await);
        let action = rig.action(Mode::Steer, message("late", 14.0)).await;
        assert_eq!(action, Action::Queued, "nothing joins a finished turn");
        let order = rig.drain(&lease, turn, Outcome::Done).await;
        assert_eq!(order, ["s3", "q", "s4", "late"]);
    }

    #[tokio::test]
    async fn busy_steer_falls_back_to_the_queue() {
        let rig = rig();
        let admitted = rig.offer("A", Mode::Steer, message("first", 0.0)).await;
        let lease = admitted.lease.unwrap();
        let early = rig.action(Mode::Steer, message("early", 10.0)).await;
        assert_eq!(early, Action::Queued, "the agent is not running yet");
        let turn = rig.begin(&lease).await.unwrap();
        let early = rig.action(Mode::Interrupt, message("early2", 10.0)).await;
        assert_eq!(early, Action::Queued);
        assert!(!turn.cancel.is_cancelled());
        assert!(rig.live.running(&turn, SID).await);

        let one_shot = Queued {
            model: Some("m".to_owned()),
            ..message("model", 10.0)
        };
        for queued in [
            with_file("photo", 10.0, FileKind::Image),
            with_file("voice", 10.0, FileKind::Voice),
            message("  ", 10.0),
            one_shot,
        ] {
            assert_eq!(rig.action(Mode::Steer, queued).await, Action::Queued);
        }
        assert_eq!(turn.steer.pending(SID), 0);
        assert_eq!(rig.drain(&lease, turn, Outcome::Done).await.len(), 6);
    }

    #[tokio::test]
    async fn busy_interrupt_duplicate() {
        let rig = rig();
        let (lease, turn) = rig.started().await;
        let correction = message("correction", 10.0);
        let first = rig.action(Mode::Interrupt, correction.clone()).await;
        assert_eq!(first, Action::Interrupted);
        assert!(turn.cancel.is_cancelled());
        let again = rig.action(Mode::Interrupt, correction.clone()).await;
        assert_eq!(again, Action::Duplicate);

        let Next::Turn(replacement) = rig.complete(&lease, &turn, Outcome::Cancelled).await else {
            panic!("the correction runs next");
        };
        assert_eq!(text(&replacement), "correction");
        assert!(rig.live.running(&replacement, SID).await);
        // Redelivered once more, it must not cancel its own turn.
        let late = rig.action(Mode::Interrupt, correction.clone()).await;
        assert_eq!(late, Action::Duplicate);
        assert!(!replacement.cancel.is_cancelled());
        assert!(
            rig.drain(&lease, *replacement, Outcome::Done)
                .await
                .is_empty()
        );
        // Nor start a turn once the chat is idle.
        let idle = rig.offer("A", Mode::Interrupt, correction).await;
        assert_eq!(idle.action, Action::Duplicate);
        assert!(idle.lease.is_none());
        assert_eq!(rig.slots(), 0);
    }

    #[tokio::test]
    async fn busy_second_interrupt_only_queues() {
        let rig = rig();
        let (lease, turn) = rig.started().await;
        let photo = with_file("photo", 10.0, FileKind::Image);
        assert_eq!(rig.action(Mode::Interrupt, photo).await, Action::Queued);
        assert!(!turn.cancel.is_cancelled(), "an album does not interrupt");
        let first = rig.action(Mode::Interrupt, message("c1", 11.0)).await;
        let second = rig.action(Mode::Interrupt, message("c2", 12.0)).await;
        let steer = rig.action(Mode::Steer, message("c3", 13.0)).await;
        assert_eq!(
            [first, second, steer],
            [Action::Interrupted, Action::Queued, Action::Queued]
        );
        let order = rig.drain(&lease, turn, Outcome::Cancelled).await;
        assert_eq!(order, ["photo", "c1", "c2", "c3"]);
    }

    #[tokio::test]
    async fn busy_protected_turn_is_not_interrupted_or_steered() {
        let rig = rig();
        let (_lease, turn) = rig.started().await;
        let (outer, inner) = (turn.shield.protect(), turn.shield.protect());
        let phase = async || rig.live.view(&key("A")).await.unwrap().phase;
        assert_eq!(phase().await, Phase::Protected);
        for (mode, text) in [(Mode::Interrupt, "i1"), (Mode::Steer, "s1")] {
            assert_eq!(rig.action(mode, message(text, 10.0)).await, Action::Queued);
        }
        drop(inner);
        assert_eq!(phase().await, Phase::Protected, "one guard is still held");
        assert!(!turn.cancel.is_cancelled());
        drop(outer);
        assert_eq!(phase().await, Phase::Running);
        let action = rig.action(Mode::Interrupt, message("i2", 11.0)).await;
        assert_eq!(action, Action::Interrupted);
    }

    #[tokio::test]
    async fn busy_full_refuses_before_acting() {
        let rig = rig();
        let (lease, turn) = rig.started().await;
        for n in 0..MAILBOX_CAPACITY {
            let action = rig
                .action(Mode::Queue, message(&format!("q{n}"), 10.0))
                .await;
            assert_eq!(action, Action::Queued);
        }
        for mode in [Mode::Queue, Mode::Steer, Mode::Interrupt] {
            let action = rig.action(mode, message("over", 11.0)).await;
            assert_eq!(action, Action::Full, "{mode:?}");
        }
        assert!(!turn.cancel.is_cancelled());
        assert_eq!(turn.steer.pending(SID), 0);
        assert!(!rig.known("over"), "a refused event can be sent again");
        let expected: Vec<String> = (0..MAILBOX_CAPACITY).map(|n| format!("q{n}")).collect();
        assert_eq!(rig.drain(&lease, turn, Outcome::Done).await, expected);
    }

    #[tokio::test]
    async fn busy_full_backlog_without_worker_gets_one() {
        let rig = rig();
        let (lease, turn) = rig.started().await;
        for n in 0..MAILBOX_CAPACITY {
            rig.action(Mode::Queue, message(&format!("q{n}"), 10.0))
                .await;
        }
        drop((lease, turn));
        let admitted = rig.offer("A", Mode::Queue, message("over", 11.0)).await;
        assert_eq!(admitted.action, Action::Full);
        let lease = admitted.lease.expect("someone must drain the backlog");
        assert_eq!(text(&rig.begin(&lease).await.unwrap()), "q0");
    }

    #[tokio::test]
    async fn busy_finish_race() {
        const ROUNDS: usize = 10;
        let (mut continued, mut restarted) = (0, 0);
        for round in 0..ROUNDS {
            let rig = rig();
            let (lease, turn) = rig.started().await;
            // Both are in flight at once; who is polled first gets the key
            // lock, so the rounds cover both orders.
            let complete = rig.complete(&lease, &turn, Outcome::Done);
            let offer = rig.offer("A", Mode::Queue, message("late", 50.0));
            let (next, late) = if round % 2 == 0 {
                tokio::join!(complete, offer)
            } else {
                let (late, next) = tokio::join!(offer, complete);
                (next, late)
            };
            // Either the old worker takes it or a new one starts, never
            // both and never neither.
            let (lease, turn) = match next {
                Next::Turn(turn) => {
                    assert_eq!(late.action, Action::Queued);
                    assert!(late.lease.is_none());
                    continued += 1;
                    (lease, *turn)
                }
                Next::Released => {
                    assert_eq!(late.action, Action::Start);
                    restarted += 1;
                    let lease = late.lease.unwrap();
                    let turn = rig.begin(&lease).await.unwrap();
                    (lease, turn)
                }
                Next::Stale => panic!("the first completion is current"),
            };
            assert_eq!(text(&turn), "late");
            assert!(rig.drain(&lease, turn, Outcome::Done).await.is_empty());
            assert_eq!(rig.slots(), 0);
        }
        assert!(continued > 0 && restarted > 0, "{continued}/{restarted}");
    }

    #[tokio::test]
    async fn busy_stale_completion_changes_nothing() {
        let rig = rig();
        let (lease, old) = rig.started().await;
        rig.action(Mode::Queue, message("second", 10.0)).await;
        let Next::Turn(current) = rig.complete(&lease, &old, Outcome::Done).await else {
            panic!("the second message runs next");
        };
        assert!(current.generation > old.generation);
        assert!(rig.live.running(&current, SID).await);
        // The old turn again: right worker, wrong generation.
        let again = rig.complete(&lease, &old, Outcome::Failed).await;
        assert!(matches!(again, Next::Stale));
        // The right generation from something that is not the worker.
        let impostor = Lease {
            k: key("A"),
            alive: Arc::new(()),
        };
        let forged = rig.complete(&impostor, &current, Outcome::Failed).await;
        assert!(matches!(forged, Next::Stale));
        assert!(!rig.live.running(&old, "other").await);
        assert!(!rig.live.finishing(&old).await);
        assert!(
            !rig.live
                .approval_opened(&key("A"), old.generation, "r")
                .await
        );

        let view = rig.live.view(&key("A")).await.unwrap();
        assert_eq!(view.generation, current.generation);
        assert_eq!(
            (view.sid.as_deref(), view.phase),
            (Some(SID), Phase::Running)
        );
        assert_eq!((view.actor.as_str(), view.started), ("u1", T + 100.0));
        assert!(rig.drain(&lease, *current, Outcome::Done).await.is_empty());

        // After the slot was evicted a new one never repeats a generation.
        let restarted = rig.offer("A", Mode::Queue, message("third", 200.0)).await;
        let lease = restarted.lease.unwrap();
        let turn = rig.begin(&lease).await.unwrap();
        let late = rig.complete(&lease, &old, Outcome::Done).await;
        assert!(matches!(late, Next::Stale));
        assert!(rig.drain(&lease, turn, Outcome::Done).await.is_empty());
    }

    #[tokio::test]
    async fn busy_stop_wins() {
        let rig = rig();
        let (lease, turn) = rig.started().await;
        assert!(
            rig.live
                .approval_opened(&key("A"), turn.generation, "r1")
                .await
        );
        assert!(
            rig.live
                .approval_opened(&key("A"), turn.generation, "r2")
                .await
        );
        rig.live
            .approval_closed(&key("A"), turn.generation, "r1")
            .await;
        rig.action(Mode::Steer, message("unread", 10.0)).await;
        let _guard = turn.shield.protect();
        assert_eq!(
            rig.stop("stop1").await,
            Stop::Stopped {
                generation: turn.generation,
                phase: Phase::Protected,
                approvals: vec!["r2".to_owned()],
            }
        );
        assert!(
            turn.cancel.is_cancelled(),
            "protection does not hold a stop"
        );
        drop(_guard);
        for (mode, text) in [(Mode::Steer, "s"), (Mode::Interrupt, "i")] {
            assert_eq!(rig.action(mode, message(text, 20.0)).await, Action::Queued);
        }
        assert!(
            !rig.live
                .approval_opened(&key("A"), turn.generation, "r3")
                .await
        );

        let Next::Turn(next) = rig.complete(&lease, &turn, Outcome::Cancelled).await else {
            panic!("messages sent after the stop still run");
        };
        assert_eq!(text(&next), "s", "the unread steer was stopped too");
        // The redelivered stop does not hit the new turn.
        assert_eq!(rig.stop("stop1").await, Stop::Duplicate);
        assert!(!next.cancel.is_cancelled());
        assert_eq!(rig.drain(&lease, *next, Outcome::Done).await, ["i"]);
        assert_eq!(rig.stop("stop2").await, Stop::Idle);
        assert_eq!(rig.stop("stop2").await, Stop::Duplicate);
        assert_eq!(rig.slots(), 0);
    }

    #[tokio::test]
    async fn busy_stop_reaches_a_starting_turn() {
        let rig = rig();
        let admitted = rig.offer("A", Mode::Queue, message("first", 0.0)).await;
        let lease = admitted.lease.unwrap();
        assert!(matches!(
            rig.stop("stop").await,
            Stop::Stopped {
                phase: Phase::Starting,
                ..
            }
        ));
        let turn = rig.begin(&lease).await.unwrap();
        assert!(turn.cancel.is_cancelled(), "it begins already cancelled");
        rig.action(Mode::Queue, message("after", 60.0)).await;
        let Next::Turn(next) = rig.complete(&lease, &turn, Outcome::Cancelled).await else {
            panic!("the next message runs");
        };
        assert!(!next.cancel.is_cancelled(), "a stop covers one generation");
    }

    #[tokio::test]
    async fn busy_abandoned_worker_frees_the_chat() {
        let rig = rig();
        let (lease, turn) = rig.started().await;
        rig.action(Mode::Steer, message("read", 10.0)).await;
        assert_eq!(turn.steer.drain(SID), ["read"]);
        rig.action(Mode::Steer, message("unread", 11.0)).await;
        rig.action(Mode::Queue, message("waiting", 12.0)).await;
        let cancel = turn.cancel.clone();
        let panicked = tokio::spawn(async move {
            let _owned = (lease, turn);
            panic!("worker bug");
        })
        .await;
        assert!(panicked.is_err());
        assert_eq!(rig.live.view(&key("A")).await, None);

        // A redelivery frees it without rerunning anything.
        let again = rig.offer("A", Mode::Queue, message("first", 0.0)).await;
        assert_eq!(again.action, Action::Duplicate);
        assert!(cancel.is_cancelled(), "whatever still runs is told to end");

        let lease = rig
            .live
            .reserve(&rig.mailbox, &key("A"), T + 60.0)
            .await
            .unwrap()
            .expect("the chat is free");
        let second = rig.live.reserve(&rig.mailbox, &key("A"), T + 60.0).await;
        assert!(second.unwrap().is_none(), "and has one owner again");
        let turn = rig.begin(&lease).await.unwrap();
        assert_eq!(text(&turn), "unread");
        assert_eq!(rig.drain(&lease, turn, Outcome::Done).await, ["waiting"]);
    }

    #[tokio::test]
    async fn busy_recovery_never_replays_a_steer() {
        let rig = rig();
        let (_lease, _turn) = rig.started().await;
        rig.action(Mode::Steer, message("steered", 10.0)).await;
        rig.action(Mode::Queue, message("waiting", 11.0)).await;
        // A new process: new live state on the same mailbox.
        let fresh = Live::new(DEFAULT_FOLLOWUP_GRACE_SECONDS);
        assert_eq!(rig.mailbox.recover().unwrap(), [key("A")]);
        let lease = fresh
            .reserve(&rig.mailbox, &key("A"), T + 60.0)
            .await
            .unwrap()
            .unwrap();
        let turn = fresh.begin(&rig.mailbox, &lease).await.unwrap().unwrap();
        assert_eq!(text(&turn), "waiting");
        let next = fresh
            .complete(&rig.mailbox, &lease, &turn, Outcome::Done, T + 61.0)
            .await
            .unwrap();
        assert!(matches!(next, Next::Released));
    }

    #[tokio::test]
    async fn busy_completion_survives_a_store_error() {
        let rig = rig();
        let (lease, turn) = rig.started().await;
        rig.action(Mode::Steer, message("unread", 10.0)).await;
        let (db, away) = (
            rig.mailbox.path().to_owned(),
            rig.mailbox.path().with_extension("away"),
        );
        std::fs::rename(&db, &away).unwrap();
        let failed = rig
            .live
            .complete(&rig.mailbox, &lease, &turn, Outcome::Done, T + 20.0)
            .await;
        assert!(failed.is_err());
        std::fs::rename(&away, &db).unwrap();
        let order = rig.drain(&lease, turn, Outcome::Done).await;
        assert_eq!(order, ["unread"], "the same completion can be repeated");
    }

    #[tokio::test]
    async fn busy_unreadable_row_is_failed_and_skipped() {
        let rig = rig();
        let (lease, turn) = rig.started().await;
        rig.mailbox
            .enqueue(&key("A"), &id("junk"), b"not json", 1_001)
            .unwrap();
        rig.action(Mode::Queue, message("good", 10.0)).await;
        assert_eq!(rig.drain(&lease, turn, Outcome::Done).await, ["good"]);
        assert!(rig.known("junk"));
    }

    #[tokio::test]
    async fn busy_refuses_callbacks_and_bad_times() {
        let rig = rig();
        let mut callback = message("press", 0.0);
        callback.event.callback = Some(("q".to_owned(), "ea:once:secret".to_owned()));
        let arrival = |queued: Queued, now: f64| Arrival {
            k: key("A"),
            id: id("press"),
            mode: Mode::Queue,
            queued,
            now,
        };
        let refused = rig.live.accept(&rig.mailbox, arrival(callback, T)).await;
        assert!(!refused.unwrap_err().contains("secret"));
        for now in [-1.0, f64::NAN, f64::INFINITY] {
            let refused = arrival(message("press", 0.0), now);
            assert!(rig.live.accept(&rig.mailbox, refused).await.is_err());
        }
        assert!(!rig.known("press"), "nothing was stored");
        assert_eq!(rig.slots(), 0);
    }

    #[test]
    fn busy_envelope_round_trips_and_debug_hides_text() {
        let queued = Queued {
            model: Some("m".to_owned()),
            parent: Some("p".to_owned()),
            fork: true,
            ..with_file("private words", 0.0, FileKind::Voice)
        };
        let body = queued.encode().unwrap();
        assert_eq!(serde_json::from_slice::<Queued>(&body).unwrap(), queued);
        assert!(!format!("{queued:?}").contains("private words"));
    }
}
