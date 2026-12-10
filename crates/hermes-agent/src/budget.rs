//! Per-agent iteration budget: thread-safe consume/refund counter.
//!
//! Rust port of Python `agent/iteration_budget.py` (`IterationBudget`), plus
//! the one-shot grace-call flag Python keeps on the agent as
//! `_budget_grace_call` (armed on truncation fallback so exactly one extra
//! iteration may run past an exhausted budget). The grace flag lives here so
//! the loop's budget gate is a single object:
//!
//! - [`IterationBudget::consume`] returns `false` once `used >= max_total`.
//! - [`IterationBudget::refund`] gives one iteration back (never below 0).
//! - [`IterationBudget::arm_grace`] / [`IterationBudget::take_grace`] manage
//!   the one-shot bypass: [`take_grace`](IterationBudget::take_grace) returns
//!   `true` exactly once per arming and clears the flag.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Thread-safe iteration counter shared across the turns of one agent.
#[derive(Debug)]
pub struct IterationBudget {
    max_total: usize,
    used: AtomicUsize,
    grace_armed: AtomicBool,
}

impl IterationBudget {
    /// Budget allowing at most `max_total` consumed iterations.
    pub fn new(max_total: usize) -> Self {
        Self {
            max_total,
            used: AtomicUsize::new(0),
            grace_armed: AtomicBool::new(false),
        }
    }

    /// Effectively unlimited budget (Python's default for parent/subagent caps).
    pub fn unlimited() -> Self {
        Self::new(usize::MAX)
    }

    /// Try to consume one iteration. Returns `true` when allowed.
    pub fn consume(&self) -> bool {
        let mut used = self.used.load(Ordering::SeqCst);
        loop {
            if used >= self.max_total {
                return false;
            }
            match self.used.compare_exchange_weak(
                used,
                used + 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return true,
                Err(actual) => used = actual,
            }
        }
    }

    /// Give back one iteration (floor 0), e.g. for refunded restarts.
    pub fn refund(&self) {
        let mut used = self.used.load(Ordering::SeqCst);
        loop {
            if used == 0 {
                return;
            }
            match self.used.compare_exchange_weak(
                used,
                used - 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return,
                Err(actual) => used = actual,
            }
        }
    }

    /// Iterations consumed so far.
    pub fn used(&self) -> usize {
        self.used.load(Ordering::SeqCst)
    }

    /// Iterations still available before [`consume`](Self::consume) refuses.
    pub fn remaining(&self) -> usize {
        self.max_total.saturating_sub(self.used())
    }

    /// Configured cap passed to [`new`](Self::new).
    pub fn max_total(&self) -> usize {
        self.max_total
    }

    /// Arm the one-shot grace call: the next over-budget iteration may run.
    pub fn arm_grace(&self) {
        self.grace_armed.store(true, Ordering::SeqCst);
    }

    /// Whether a grace call is currently armed (without consuming it).
    pub fn grace_armed(&self) -> bool {
        self.grace_armed.load(Ordering::SeqCst)
    }

    /// Spend the grace call if armed. Returns `true` exactly once per arming.
    pub fn take_grace(&self) -> bool {
        self.grace_armed.swap(false, Ordering::SeqCst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consume_refund_remaining() {
        let budget = IterationBudget::new(2);
        assert_eq!(budget.max_total(), 2);
        assert_eq!(budget.used(), 0);
        assert_eq!(budget.remaining(), 2);
        assert!(budget.consume());
        assert!(budget.consume());
        assert!(!budget.consume());
        assert_eq!(budget.used(), 2);
        assert_eq!(budget.remaining(), 0);
        budget.refund();
        assert_eq!(budget.used(), 1);
        assert_eq!(budget.remaining(), 1);
        assert!(budget.consume());
        budget.refund();
        budget.refund();
        budget.refund();
        assert_eq!(budget.used(), 0, "refund floors at zero");
    }

    #[test]
    fn grace_is_one_shot() {
        let budget = IterationBudget::new(0);
        assert!(!budget.consume());
        assert!(!budget.take_grace(), "unarmed grace spends nothing");
        budget.arm_grace();
        assert!(budget.grace_armed());
        assert!(budget.take_grace());
        assert!(!budget.grace_armed());
        assert!(!budget.take_grace(), "second take without re-arm is false");
        budget.arm_grace();
        assert!(budget.take_grace(), "re-arming allows one more grace call");
    }

    #[test]
    fn unlimited_never_exhausts() {
        let budget = IterationBudget::unlimited();
        for _ in 0..1000 {
            assert!(budget.consume());
        }
        assert_eq!(budget.remaining(), usize::MAX - 1000);
    }
}
