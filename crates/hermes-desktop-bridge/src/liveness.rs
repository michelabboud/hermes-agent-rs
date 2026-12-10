//! Heartbeat liveness tracking over an injected clock, plus the pure
//! force-close policy ported from upstream
//! `apps/shared/src/gateway-liveness-policy.ts`.
//!
//! Timing constants mirror upstream desktop/web behavior:
//! `json-rpc-channel.ts` sends heartbeat pings every 15 s with a 45 s
//! acknowledgement deadline; `gateway-liveness-policy.ts` uses a 5 s
//! probe budget, tolerates a failure streak of 2 while work is in
//! flight, and re-probes after 3 s.

use crate::clock::Clock;

/// Heartbeat ping interval (upstream `json-rpc-channel.ts`: 15 s).
pub const HEARTBEAT_INTERVAL_SECS: i64 = 15;
/// Heartbeat acknowledgement deadline (upstream: 45 s).
pub const HEARTBEAT_DEADLINE_SECS: i64 = 45;
/// Liveness probe budget (upstream `LIVENESS_PROBE_TIMEOUT_MS` = 5 s).
pub const LIVENESS_PROBE_TIMEOUT_SECS: i64 = 5;
/// Unanswered probes tolerated while work is in flight (upstream
/// `LIVENESS_PROBE_FAILURE_STREAK`).
pub const LIVENESS_PROBE_FAILURE_STREAK: i64 = 2;
/// Delay before a deferred re-probe (upstream
/// `LIVENESS_REPROBE_DELAY_MS` = 3 s).
pub const LIVENESS_REPROBE_DELAY_SECS: i64 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LivenessState {
    Alive,
    Degraded,
    Dead,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LivenessTransition {
    pub from: LivenessState,
    pub to: LivenessState,
    pub at: i64,
}

#[derive(Debug, thiserror::Error)]
pub enum LivenessError {
    #[error(
        "invalid liveness thresholds: degraded_after_secs={degraded} must be > 0 and dead_after_secs={dead} must be greater"
    )]
    InvalidThresholds { degraded: i64, dead: i64 },
}

/// Pure timing tracker: call [`HeartbeatTracker::record_seen`] on any
/// inbound sign of life and [`HeartbeatTracker::poll`] to evaluate
/// thresholds against the injected clock. State transitions are
/// recorded as events for the caller to drain.
#[derive(Debug)]
pub struct HeartbeatTracker<C: Clock> {
    clock: C,
    degraded_after_secs: i64,
    dead_after_secs: i64,
    last_seen: i64,
    state: LivenessState,
    events: Vec<LivenessTransition>,
}

impl<C: Clock> HeartbeatTracker<C> {
    pub fn new(
        clock: C,
        degraded_after_secs: i64,
        dead_after_secs: i64,
    ) -> Result<Self, LivenessError> {
        if degraded_after_secs <= 0 || dead_after_secs <= degraded_after_secs {
            return Err(LivenessError::InvalidThresholds {
                degraded: degraded_after_secs,
                dead: dead_after_secs,
            });
        }
        let last_seen = clock.now_unix_secs();
        Ok(Self {
            clock,
            degraded_after_secs,
            dead_after_secs,
            last_seen,
            state: LivenessState::Alive,
            events: Vec::new(),
        })
    }

    /// Upstream defaults: degraded after one missed 15 s heartbeat
    /// interval, dead at the 45 s acknowledgement deadline.
    pub fn with_defaults(clock: C) -> Result<Self, LivenessError> {
        Self::new(clock, HEARTBEAT_INTERVAL_SECS, HEARTBEAT_DEADLINE_SECS)
    }

    /// State that would hold at `now` given the last sign of life.
    /// A clock reading before `last_seen` counts as zero elapsed.
    pub fn state_at(&self, now: i64) -> LivenessState {
        let elapsed = now.saturating_sub(self.last_seen).max(0);
        if elapsed >= self.dead_after_secs {
            LivenessState::Dead
        } else if elapsed >= self.degraded_after_secs {
            LivenessState::Degraded
        } else {
            LivenessState::Alive
        }
    }

    /// Evaluate thresholds now; records a transition event if the
    /// state changed. Returns the current state.
    pub fn poll(&mut self) -> LivenessState {
        let now = self.clock.now_unix_secs();
        self.poll_at(now)
    }

    pub fn poll_at(&mut self, now: i64) -> LivenessState {
        let next = self.state_at(now);
        if next != self.state {
            self.events.push(LivenessTransition {
                from: self.state,
                to: next,
                at: now,
            });
            self.state = next;
        }
        self.state
    }

    /// Record a sign of life at the current clock reading. Returns
    /// the resulting state (always `Alive`; a transition event is
    /// recorded if the tracker was degraded or dead).
    pub fn record_seen(&mut self) -> LivenessState {
        let now = self.clock.now_unix_secs();
        self.record_seen_at(now)
    }

    pub fn record_seen_at(&mut self, now: i64) -> LivenessState {
        self.last_seen = now;
        self.poll_at(now)
    }

    pub fn state(&self) -> LivenessState {
        self.state
    }

    pub fn last_seen(&self) -> i64 {
        self.last_seen
    }

    pub fn drain_events(&mut self) -> Vec<LivenessTransition> {
        std::mem::take(&mut self.events)
    }
}

/// Input to the ported force-close decision, mirroring
/// `LivenessForceCloseInput` in `gateway-liveness-policy.ts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LivenessForceCloseInput {
    pub working_session_count: i64,
    pub consecutive_failures: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForceCloseReason {
    InFlightWorkDeferred,
    FailureStreakExhausted,
    NoInFlightWork,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForceCloseDecision {
    pub close: bool,
    pub reason: ForceCloseReason,
}

/// Port of `decideLivenessForceClose`: with work in flight, the first
/// probe failure defers (keep the socket, re-probe); once the streak
/// reaches [`LIVENESS_PROBE_FAILURE_STREAK`] the socket is closed.
/// With no work in flight, close immediately.
pub fn decide_liveness_force_close(input: LivenessForceCloseInput) -> ForceCloseDecision {
    let working = input.working_session_count.max(0);
    let failures = input.consecutive_failures.max(1);
    if working > 0 && failures < LIVENESS_PROBE_FAILURE_STREAK {
        return ForceCloseDecision {
            close: false,
            reason: ForceCloseReason::InFlightWorkDeferred,
        };
    }
    if working > 0 {
        ForceCloseDecision {
            close: true,
            reason: ForceCloseReason::FailureStreakExhausted,
        }
    } else {
        ForceCloseDecision {
            close: true,
            reason: ForceCloseReason::NoInFlightWork,
        }
    }
}
