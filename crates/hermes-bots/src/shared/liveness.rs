//! Liveness-probe force-close policy for the gateway socket.
//!
//! Pure port of TypeScript `apps/shared/src/gateway-liveness-policy.ts`.
//!
//! A ping timeout proves a dead *transport*, but it also fires for a
//! live, busy backend: a long silent tool call can starve the gateway's
//! event loop past the probe budget. Tearing the socket down then
//! interrupts the running turn. So while any session still reports
//! working, the first probe timeout is deferred (keep the socket,
//! schedule one bounded re-probe); only when the failure streak reaches
//! [`LIVENESS_PROBE_FAILURE_STREAK`] — or no turn is in flight at all —
//! is the socket treated as genuinely dead. Worst case this adds one
//! re-probe interval to dead detection; it removes the mid-turn
//! teardown entirely for busy-but-healthy backends.

/// Ping budget for a liveness probe, in milliseconds.
pub const LIVENESS_PROBE_TIMEOUT_MS: u64 = 5_000;
/// Consecutive unanswered probes tolerated while work is in flight.
pub const LIVENESS_PROBE_FAILURE_STREAK: u32 = 2;
/// How long after a deferred probe to try again, in milliseconds.
pub const LIVENESS_REPROBE_DELAY_MS: u64 = 3_000;
/// The probe's RPC method. The backend's socket reader answers
/// `gateway.ping` itself, bypassing the serial control lane a slow RPC
/// would stall behind; an older backend's `-32601` reply counts as alive
/// at every probe site.
pub const LIVENESS_PROBE_METHOD: &str = "gateway.ping";

/// Why a liveness decision came out the way it did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LivenessForceCloseReason {
    /// Work is in flight and the streak is short: keep the socket and
    /// schedule a bounded re-probe.
    InFlightWorkDeferred,
    /// Work is in flight but the streak is exhausted: close anyway —
    /// a persistently unresponsive socket must still be rebuilt.
    FailureStreakExhausted,
    /// No work in flight: close immediately (a dead idle socket buys
    /// nothing by waiting).
    NoInFlightWork,
}

impl LivenessForceCloseReason {
    /// TypeScript spelling of the reason.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::InFlightWorkDeferred => "in-flight-work-deferred",
            Self::FailureStreakExhausted => "failure-streak-exhausted",
            Self::NoInFlightWork => "no-in-flight-work",
        }
    }
}

/// The force-close verdict for one probe failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LivenessForceCloseDecision {
    /// Whether the socket should be force-closed.
    pub close: bool,
    /// Why.
    pub reason: LivenessForceCloseReason,
}

/// Decide whether one liveness-probe failure should force the socket
/// down. `consecutive_failures` is the length of the current unanswered
/// streak *including* the failure being decided (first failure = 1);
/// values below 1 are clamped to 1, matching TypeScript's
/// `Math.max(1, Math.floor(...))`.
pub fn decide_liveness_force_close(
    working_session_count: usize,
    consecutive_failures: u32,
) -> LivenessForceCloseDecision {
    let consecutive_failures = consecutive_failures.max(1);
    if working_session_count > 0 && consecutive_failures < LIVENESS_PROBE_FAILURE_STREAK {
        return LivenessForceCloseDecision {
            close: false,
            reason: LivenessForceCloseReason::InFlightWorkDeferred,
        };
    }
    if working_session_count > 0 {
        LivenessForceCloseDecision {
            close: true,
            reason: LivenessForceCloseReason::FailureStreakExhausted,
        }
    } else {
        LivenessForceCloseDecision {
            close: true,
            reason: LivenessForceCloseReason::NoInFlightWork,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_work_in_flight_closes_immediately() {
        let d = decide_liveness_force_close(0, 1);
        assert!(d.close);
        assert_eq!(d.reason, LivenessForceCloseReason::NoInFlightWork);
        assert_eq!(d.reason.as_str(), "no-in-flight-work");
    }

    #[test]
    fn busy_backend_defers_first_failure_only() {
        let d = decide_liveness_force_close(2, 1);
        assert!(!d.close);
        assert_eq!(d.reason, LivenessForceCloseReason::InFlightWorkDeferred);

        let d = decide_liveness_force_close(2, LIVENESS_PROBE_FAILURE_STREAK);
        assert!(d.close);
        assert_eq!(d.reason, LivenessForceCloseReason::FailureStreakExhausted);

        let d = decide_liveness_force_close(1, 9);
        assert!(d.close);
        assert_eq!(d.reason, LivenessForceCloseReason::FailureStreakExhausted);
    }

    #[test]
    fn zero_failure_count_clamps_to_one() {
        // Clamped to the first-failure streak: deferred while busy.
        let d = decide_liveness_force_close(1, 0);
        assert!(!d.close);
        let d = decide_liveness_force_close(0, 0);
        assert!(d.close);
        assert_eq!(d.reason, LivenessForceCloseReason::NoInFlightWork);
    }

    #[test]
    fn budgets_match_typescript_constants() {
        assert_eq!(LIVENESS_PROBE_TIMEOUT_MS, 5_000);
        assert_eq!(LIVENESS_REPROBE_DELAY_MS, 3_000);
        assert_eq!(LIVENESS_PROBE_METHOD, "gateway.ping");
    }
}
