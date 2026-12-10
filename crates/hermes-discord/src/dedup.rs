//! Bounded inbound deduplication by provider message id.
//!
//! The Python adapter claims a message id in its deduplicator before
//! dispatch so a gateway RESUME replay or a thread-starter echo cannot
//! double-dispatch (slice 33, workflows 2/5). This set mirrors that:
//! ids are remembered in FIFO order and the oldest id is evicted once
//! the bound is exceeded, so memory stays flat on long-lived bots.

use std::collections::{HashSet, VecDeque};

/// Default bound on remembered inbound message ids.
pub const DEFAULT_DEDUP_CAPACITY: usize = 10_000;

/// FIFO-bounded set of seen message ids.
#[derive(Debug)]
pub struct DedupSet {
    capacity: usize,
    order: VecDeque<String>,
    present: HashSet<String>,
}

impl Default for DedupSet {
    fn default() -> Self {
        Self::new(DEFAULT_DEDUP_CAPACITY)
    }
}

impl DedupSet {
    /// Create a set remembering at most `capacity` ids (minimum 1).
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            order: VecDeque::new(),
            present: HashSet::new(),
        }
    }

    /// Record `id`; returns `true` when it was already present (a replay
    /// the caller should drop), `false` when newly claimed.
    pub fn claim(&mut self, id: &str) -> bool {
        if self.present.contains(id) {
            return true;
        }
        self.present.insert(id.to_owned());
        self.order.push_back(id.to_owned());
        while self.order.len() > self.capacity {
            if let Some(oldest) = self.order.pop_front() {
                self.present.remove(&oldest);
            }
        }
        false
    }

    /// Whether `id` has been claimed and not yet evicted.
    pub fn contains(&self, id: &str) -> bool {
        self.present.contains(id)
    }

    /// Number of ids currently remembered.
    pub fn len(&self) -> usize {
        self.present.len()
    }

    /// Whether no ids are remembered.
    pub fn is_empty(&self) -> bool {
        self.present.is_empty()
    }

    /// Forget every remembered id (e.g. after a full resync).
    pub fn clear(&mut self) {
        self.order.clear();
        self.present.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_claim_is_new_second_is_duplicate() {
        let mut set = DedupSet::new(10);
        assert!(!set.claim("m1"));
        assert!(set.claim("m1"));
        assert!(!set.claim("m2"));
        assert_eq!(set.len(), 2);
    }

    #[test]
    fn eviction_forgets_oldest_first() {
        let mut set = DedupSet::new(3);
        for id in ["a", "b", "c", "d"] {
            assert!(!set.claim(id));
        }
        assert_eq!(set.len(), 3);
        assert!(!set.contains("a"), "oldest evicted");
        assert!(set.contains("d"));
        // An evicted id may be claimed again as new.
        assert!(!set.claim("a"));
        assert!(!set.contains("b"), "next oldest evicted in turn");
    }

    #[test]
    fn capacity_zero_still_remembers_one() {
        let mut set = DedupSet::new(0);
        assert!(!set.claim("x"));
        assert!(set.claim("x"));
    }

    #[test]
    fn clear_forgets_everything() {
        let mut set = DedupSet::new(10);
        set.claim("m1");
        set.clear();
        assert!(set.is_empty());
        assert!(!set.claim("m1"));
    }
}
