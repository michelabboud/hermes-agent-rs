//! Bot-desktop idle-stop arithmetic.
//!
//! Pure port of the decision half of Python `bots/desktop/runtime.py`
//! (`idle_stop_seconds` / `_idle_due`). Python reads the config value and
//! the activity stamp from disk; here both arrive as values, so the
//! arithmetic — including the off-switches and the abandoned-human-lease
//! floor — is directly testable:
//!
//! - `idle_stop_minutes` defaults to 30. Non-finite (inf/nan, i.e.
//!   "never"), zero, negative, or too-large-to-convert windows are OFF
//!   (limit 0.0): none of them can ever be due.
//! - A screen is due only once idle seconds reach the limit.
//! - While a human holds the lease the screen is exempt until the lease
//!   counts as abandoned: at least [`HUMAN_LEASE_ABANDONED_WINDOWS`]
//!   idle windows, and never less than [`HUMAN_LEASE_ABANDONED_MIN_S`].
//!
//! The launcher-identity fence in Python `_idle_due` (a replacement
//! screen is never due under the old launcher's judgement) needs process
//! state, so it stays with the runtime caller; [`idle_due`] takes the
//! running/identity verdicts as its `running` input instead.

use super::lease::Lease;

/// `bot_desktop.idle_stop_minutes` default.
pub const DEFAULT_IDLE_STOP_MINUTES: f64 = 30.0;
/// Idle windows after which a human-held lease counts as abandoned.
pub const HUMAN_LEASE_ABANDONED_WINDOWS: f64 = 4.0;
/// Minimum seconds before a human-held lease counts as abandoned.
pub const HUMAN_LEASE_ABANDONED_MIN_S: f64 = 600.0;

/// Convert a configured `idle_stop_minutes` value to a stop limit in
/// seconds. `None` (unset) means the default. Unparseable input (the
/// caller passes only what config gave it) and any non-finite,
/// non-positive, or overflowing result mean OFF (0.0), matching Python.
pub fn idle_stop_seconds(minutes: Option<f64>) -> f64 {
    let minutes = minutes.unwrap_or(DEFAULT_IDLE_STOP_MINUTES);
    let seconds = minutes * 60.0;
    if seconds.is_finite() && seconds > 0.0 {
        seconds
    } else {
        0.0
    }
}

/// Seconds after which a human-held lease counts as abandoned for the
/// given idle limit: `max(4 * limit, 600)`.
pub fn abandoned_after_s(limit_s: f64) -> f64 {
    (limit_s * HUMAN_LEASE_ABANDONED_WINDOWS).max(HUMAN_LEASE_ABANDONED_MIN_S)
}

/// Whether the screen is due for the idle stop now, and if so the idle
/// seconds that judged it. `idle_s` is `None` when the screen never
/// recorded a use (Python falls back to the env file's publish time;
/// with no stamp at all there is nothing to judge). `running` is the
/// caller's up-to-date "screen is running" verdict.
pub fn idle_due(limit_s: f64, idle_s: Option<f64>, lease: &Lease, running: bool) -> Option<f64> {
    if limit_s <= 0.0 || !running {
        return None;
    }
    let idle = idle_s?;
    if idle < limit_s {
        return None;
    }
    if lease.human_holds() && idle < abandoned_after_s(limit_s) {
        return None;
    }
    Some(idle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::desktop::lease::{AGENT, HUMAN};

    fn agent_lease() -> Lease {
        Lease {
            holder: AGENT.to_owned(),
            viewer_id: None,
            since: 0.0,
            reason: String::new(),
            epoch: 0,
        }
    }

    fn human_lease() -> Lease {
        Lease {
            holder: HUMAN.to_owned(),
            viewer_id: Some("v1".to_owned()),
            since: 0.0,
            reason: String::new(),
            epoch: 1,
        }
    }

    #[test]
    fn default_window_is_thirty_minutes() {
        assert_eq!(idle_stop_seconds(None), 1800.0);
        assert_eq!(idle_stop_seconds(Some(30.0)), 1800.0);
        assert_eq!(idle_stop_seconds(Some(0.5)), 30.0);
    }

    #[test]
    fn off_switches_yield_zero_limit() {
        for off in [0.0, -5.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 1e308] {
            assert_eq!(idle_stop_seconds(Some(off)), 0.0, "minutes={off}");
        }
    }

    #[test]
    fn due_only_at_or_past_limit_and_only_when_running() {
        let limit = idle_stop_seconds(Some(30.0));
        assert_eq!(idle_due(limit, Some(1799.0), &agent_lease(), true), None);
        assert_eq!(
            idle_due(limit, Some(1800.0), &agent_lease(), true),
            Some(1800.0)
        );
        assert_eq!(idle_due(limit, Some(7200.0), &agent_lease(), false), None);
        assert_eq!(idle_due(limit, None, &agent_lease(), true), None);
        assert_eq!(idle_due(0.0, Some(7200.0), &agent_lease(), true), None);
    }

    #[test]
    fn human_lease_exempts_until_abandoned_floor() {
        // limit 1800 -> abandoned_after = max(4*1800, 600) = 7200.
        let limit = 1800.0;
        assert_eq!(idle_due(limit, Some(3600.0), &human_lease(), true), None);
        assert_eq!(idle_due(limit, Some(7199.0), &human_lease(), true), None);
        assert_eq!(
            idle_due(limit, Some(7200.0), &human_lease(), true),
            Some(7200.0)
        );

        // Short windows hit the 600s floor: max(4*60, 600) = 600.
        assert_eq!(abandoned_after_s(60.0), 600.0);
        assert_eq!(idle_due(60.0, Some(300.0), &human_lease(), true), None);
        assert_eq!(
            idle_due(60.0, Some(600.0), &human_lease(), true),
            Some(600.0)
        );
    }
}
