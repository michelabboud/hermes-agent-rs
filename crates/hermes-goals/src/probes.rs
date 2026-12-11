//! Session-wait probe seam (upstream `is_session_waiting` over the
//! process registry).
//!
//! Upstream parks a goal on a background PROCESS session: the
//! barrier holds while that process runs and lifts on exit or a
//! watch-pattern hit. This crate has no process registry (the
//! terminal layer is foreground-only), so the TUI supplies an
//! honest substitute over chat-session state: its own session
//! reads as waiting only while a turn is in flight; another
//! session reads as waiting only while it is still open, its
//! activity is recent ([`SESSION_WAIT_RECENCY_THRESHOLD_S`]), and
//! its message count has grown since the park snapshot. Unknown,
//! ended, stale, or unobservable sessions read as NOT waiting —
//! the barrier lifts and the judge re-evaluates, exactly like
//! upstream's fail-safe on probe exceptions. The 1800s barrier
//! age cap ([`crate::goal_store::MAX_BARRIER_WAIT_SECONDS`])
//! backstops every case.

/// Recency window for other-session activity, in seconds. Below
/// the 1800s barrier age cap (which still backstops) and above
/// the driver's idle poll cadence, so a live peer session lifts
/// within a few polls of going quiet.
pub const SESSION_WAIT_RECENCY_THRESHOLD_S: f64 = 300.0;

/// Stateful session probe injected into barrier checks.
pub trait SessionProbe: Send + Sync {
    /// Whether `session_id` is still actively running and gated
    /// on. Unknown ids must read `false` (lift, never wedge).
    fn session_waiting(&self, session_id: &str) -> bool;
    /// Record the park-time message count for `session_id` so
    /// later growth is observable. Unknown sessions record 0.
    fn note_parked(&self, session_id: &str, message_count: u64);
}

/// Probe that never waits (barriers lift immediately). Used by
/// tests and any host without session observability.
pub struct NeverWaitingProbe;

impl SessionProbe for NeverWaitingProbe {
    fn session_waiting(&self, _session_id: &str) -> bool {
        false
    }
    fn note_parked(&self, _session_id: &str, _message_count: u64) {}
}

/// Host pid liveness for wait barriers (mirrors the TUI's
/// `pid_alive`): Linux uses `/proc/<pid>` existence (never
/// `kill(pid, 0)`); other hosts cannot observe pids here, so
/// every positive pid reads alive — fail closed, with the
/// [`crate::goal_store::MAX_BARRIER_WAIT_SECONDS`] age cap
/// lifting the barrier.
pub fn pid_alive_probe(pid: i64) -> bool {
    if pid <= 0 {
        return false;
    }
    if cfg!(target_os = "linux") {
        std::path::Path::new(&format!("/proc/{pid}")).exists()
    } else {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn never_waiting_lifts() {
        let probe = NeverWaitingProbe;
        probe.note_parked("s", 7);
        assert!(!probe.session_waiting("s"));
        assert!(!probe.session_waiting("unknown"));
    }
}
