//! Per-attempt recovery bookkeeping for one iteration of the turn loop.
//!
//! Rust port of the `TurnRetryState` restart subset from Python
//! `agent/turn_retry_state.py`. Python carries ~20 one-shot recovery guards
//! (per-provider OAuth refreshes, format repairs, …) plus four restart
//! signals read by the outer loop after an attempt:
//!
//! | Rust field | Python field |
//! |---|---|
//! | `redirected` | `restart_with_redirected_messages` |
//! | `compressed` | `restart_with_compressed_messages` |
//! | `rebuilt` | `restart_with_rebuilt_messages` |
//! | `length_continuation` | `restart_with_length_continuation` |
//!
//! Wave 1 wires only `retry_count` / `max_retries` (transport-error retries).
//! The restart flags are armed and taken here as data; the recovery paths
//! that arm them (redirect checkpoints, compression, fallback rebuilds,
//! length continuation) land with Wave 2 recovery work. Each flag is
//! one-shot: a `take_*` consumes it and returns `true` exactly once.

/// One-shot restart signals plus retry counter for a single API attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnRetryState {
    /// A user correction cancelled the in-flight request; rebuild + retry.
    pub redirected: bool,
    /// Messages were compressed; restart the attempt with the smaller set.
    pub compressed: bool,
    /// Messages were rebuilt (e.g. fallback activation); re-issue the call.
    pub rebuilt: bool,
    /// Length-truncated response; continue with a continuation request.
    pub length_continuation: bool,
    /// Transport retries already spent on this attempt.
    pub retry_count: usize,
    /// Retry cap for this attempt (retries after the first try).
    pub max_retries: usize,
}

/// Python `agent._api_max_retries` default: 1 original + up to 3 retries.
pub const DEFAULT_MAX_RETRIES: usize = 3;

impl Default for TurnRetryState {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_RETRIES)
    }
}

impl TurnRetryState {
    /// Fresh state for one attempt with the given retry cap.
    pub fn new(max_retries: usize) -> Self {
        Self {
            redirected: false,
            compressed: false,
            rebuilt: false,
            length_continuation: false,
            retry_count: 0,
            max_retries,
        }
    }

    /// Whether another retry fits under the cap.
    pub fn should_retry(&self) -> bool {
        self.retry_count < self.max_retries
    }

    /// Record one spent retry.
    pub fn record_retry(&mut self) {
        self.retry_count += 1;
    }

    /// Arm the redirect restart signal.
    pub fn arm_redirected(&mut self) {
        self.redirected = true;
    }

    /// Arm the compression restart signal.
    pub fn arm_compressed(&mut self) {
        self.compressed = true;
    }

    /// Arm the rebuild restart signal.
    pub fn arm_rebuilt(&mut self) {
        self.rebuilt = true;
    }

    /// Arm the length-continuation restart signal.
    pub fn arm_length_continuation(&mut self) {
        self.length_continuation = true;
    }

    /// Take (consume) the redirect signal; `true` exactly once per arming.
    pub fn take_redirected(&mut self) -> bool {
        let armed = self.redirected;
        self.redirected = false;
        armed
    }

    /// Take (consume) the compression signal; `true` exactly once per arming.
    pub fn take_compressed(&mut self) -> bool {
        let armed = self.compressed;
        self.compressed = false;
        armed
    }

    /// Take (consume) the rebuild signal; `true` exactly once per arming.
    pub fn take_rebuilt(&mut self) -> bool {
        let armed = self.rebuilt;
        self.rebuilt = false;
        armed
    }

    /// Take (consume) the length signal; `true` exactly once per arming.
    pub fn take_length_continuation(&mut self) -> bool {
        let armed = self.length_continuation;
        self.length_continuation = false;
        armed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restart_flags_are_one_shot() {
        let mut state = TurnRetryState::new(3);
        assert!(!state.take_redirected());
        state.arm_redirected();
        state.arm_compressed();
        state.arm_rebuilt();
        state.arm_length_continuation();
        assert!(state.take_redirected());
        assert!(!state.take_redirected());
        assert!(state.take_compressed());
        assert!(!state.take_compressed());
        assert!(state.take_rebuilt());
        assert!(!state.take_rebuilt());
        assert!(state.take_length_continuation());
        assert!(!state.take_length_continuation());
    }

    #[test]
    fn retry_count_gates_at_max_retries() {
        let mut state = TurnRetryState::default();
        assert_eq!(state.max_retries, 3);
        assert_eq!(state.retry_count, 0);
        assert!(state.should_retry());
        state.record_retry();
        state.record_retry();
        state.record_retry();
        assert_eq!(state.retry_count, 3);
        assert!(!state.should_retry());
    }

    #[test]
    fn zero_max_retries_means_no_retry() {
        let mut state = TurnRetryState::new(0);
        assert!(!state.should_retry());
        state.record_retry();
        assert!(!state.should_retry());
    }
}
