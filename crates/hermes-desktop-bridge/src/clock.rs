//! Injected clock seam. All time-based logic in this crate (ticket
//! expiry, replay eviction, heartbeat liveness) reads time only through
//! [`Clock`], so tests drive a [`FakeClock`] and production code injects
//! [`SystemClock`]. No logic here calls the system clock directly.

use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

/// A source of "now" in Unix seconds.
pub trait Clock: Send + Sync {
    fn now_unix_secs(&self) -> i64;
}

impl<T: Clock + ?Sized> Clock for std::sync::Arc<T> {
    fn now_unix_secs(&self) -> i64 {
        (**self).now_unix_secs()
    }
}

impl<T: Clock + ?Sized> Clock for Box<T> {
    fn now_unix_secs(&self) -> i64 {
        (**self).now_unix_secs()
    }
}

/// Wall clock from the operating system.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_unix_secs(&self) -> i64 {
        match SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(d) => i64::try_from(d.as_secs()).unwrap_or(i64::MAX),
            // Before the Unix epoch: report a negative value rather
            // than panicking; ticket checks simply see "long ago".
            Err(e) => -(i64::try_from(e.duration().as_secs()).unwrap_or(i64::MAX)),
        }
    }
}

/// Manually advanced clock for tests and simulations.
#[derive(Debug)]
pub struct FakeClock {
    now: Mutex<i64>,
}

impl FakeClock {
    pub fn new(start_unix_secs: i64) -> Self {
        Self {
            now: Mutex::new(start_unix_secs),
        }
    }

    pub fn set(&self, unix_secs: i64) {
        if let Ok(mut guard) = self.now.lock() {
            *guard = unix_secs;
        }
    }

    /// Move the clock by `delta_secs` (may be negative) and return the
    /// new reading.
    pub fn advance(&self, delta_secs: i64) -> i64 {
        match self.now.lock() {
            Ok(mut guard) => {
                *guard = guard.saturating_add(delta_secs);
                *guard
            }
            Err(_) => self.now_unix_secs(),
        }
    }
}

impl Default for FakeClock {
    fn default() -> Self {
        Self::new(0)
    }
}

impl Clock for FakeClock {
    fn now_unix_secs(&self) -> i64 {
        match self.now.lock() {
            Ok(guard) => *guard,
            Err(poisoned) => *poisoned.into_inner(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fake_clock_sets_and_advances() {
        let clock = FakeClock::new(100);
        assert_eq!(clock.now_unix_secs(), 100);
        assert_eq!(clock.advance(15), 115);
        clock.set(7);
        assert_eq!(clock.now_unix_secs(), 7);
        assert_eq!(clock.advance(-3), 4);
    }

    #[test]
    fn system_clock_is_plausible() {
        assert!(SystemClock.now_unix_secs() > 1_000_000_000);
    }
}
