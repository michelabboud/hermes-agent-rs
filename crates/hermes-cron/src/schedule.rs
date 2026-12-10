//! Schedule core: pure time math over (kind, expr | minutes | run_at, zone).
//!
//! Ports the Python `cron/jobs.py` `compute_next_run` + `cron/jobs_time.py`
//! knob rules onto `croner` 5.0.1 over `jiff` 1.1.1 zoned arithmetic:
//!
//! - Cron expressions match the job zone's WALL CLOCK (Python renders the
//!   base as the configured zone's naive wall clock for croniter, then
//!   re-attaches the zone). We do the same through jiff civil datetimes.
//! - Fall-back (repeated hour): both folds of a candidate wall clock are
//!   tried and the earliest instant strictly after the base wins (Python's
//!   fold loop, qwen-code#11723 class).
//! - Spring-forward GAP — our documented policy is SKIP-AND-ADVANCE: a wall
//!   clock that never occurs (e.g. 02:30 on the spring-forward day) is
//!   skipped entirely and the search advances to the next pattern
//!   occurrence on a later wall clock. (croner's native gap-carried
//!   post-gap run is deliberately not used; see [`cron_next_after`].)
//! - Intervals add elapsed minutes in UTC (Python: "an interval keeps its
//!   duration when the profile's UTC offset changes"), so an hourly job
//!   fires every elapsed hour across DST, never drifting wall-clock.
//! - Grace (Python `_compute_grace_seconds`): a per-job `grace_minutes`
//!   override wins, floored at 120 s; otherwise half the cadence clamped to
//!   [120 s, 7200 s]; unknown cadence falls back to 120 s.

use std::str::FromStr as _;

use croner::Cron;
use jiff::{Timestamp, ZonedDateTime as Zoned, tz::TimeZone};

use crate::{CronError, CronResult};

/// One-shot grace from Python `ONESHOT_GRACE_SECONDS`: a one-shot more than
/// this many seconds past its slot is retired as missed unless it opted in
/// to catch-up.
pub const ONESHOT_GRACE_SECONDS: i64 = 120;
/// Grace floor/cap from Python `_MIN_GRACE_SECONDS` / `_MAX_GRACE_SECONDS`.
pub const MIN_GRACE_SECONDS: i64 = 120;
pub const MAX_GRACE_SECONDS: i64 = 7200;
/// Missed-slot counting cap from Python `missed_runs._MAX_COUNTED_SLOTS`.
pub const MAX_COUNTED_SLOTS: u32 = 1000;
/// Gap-skip iterations before giving up on a pathological pattern.
const MAX_GAP_SKIPS: u32 = 1000;

/// A job schedule. Mirrors the Python `schedule{kind, expr|minutes|run_at}` dict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Schedule {
    /// Five/six-field cron expression in the job zone's wall clock.
    Cron { expr: String },
    /// Recurring elapsed-time interval (Python `parse_duration` minutes).
    Interval { minutes: i64 },
    /// One-shot at an absolute instant (unix seconds).
    Once { run_at_ts: i64 },
}

impl Schedule {
    /// Validate a cron expression now (fail before storage, Python parity).
    pub fn cron(expr: impl Into<String>) -> CronResult<Self> {
        let expr = expr.into();
        let trimmed = expr.trim();
        if trimmed.split_whitespace().count() < 5 {
            return Err(CronError::InvalidSchedule(format!(
                "cron expression needs 5-6 fields, got {expr:?}"
            )));
        }
        Cron::from_str(trimmed)
            .map_err(|e| CronError::InvalidSchedule(format!("{expr:?}: {e}")))?;
        Ok(Self::Cron {
            expr: trimmed.to_string(),
        })
    }

    /// Recurring interval; Python rejects non-positive durations.
    pub fn interval(minutes: i64) -> CronResult<Self> {
        if minutes <= 0 {
            return Err(CronError::InvalidSchedule(format!(
                "interval minutes must be positive, got {minutes}"
            )));
        }
        Ok(Self::Interval { minutes })
    }

    /// One-shot at `run_at` (any zone; only the instant matters).
    pub fn once(run_at: &Zoned) -> Self {
        Self::Once {
            run_at_ts: run_at.timestamp().as_second(),
        }
    }

    /// True for cron/interval kinds (Python `is_recurring`).
    pub fn is_recurring(&self) -> bool {
        matches!(self, Self::Cron { .. } | Self::Interval { .. })
    }

    /// Discriminant stored in the `jobs.kind` column.
    pub fn kind_str(&self) -> &'static str {
        match self {
            Self::Cron { .. } => "cron",
            Self::Interval { .. } => "interval",
            Self::Once { .. } => "once",
        }
    }

    /// Next occurrence strictly after `from`, expressed in `tz` (the job zone).
    ///
    /// `Once` returns the run instant only when it is still in the future.
    /// `None` means no further occurrence (or an uncomputable cron pattern).
    pub fn next_after(&self, from: &Zoned, tz: &TimeZone) -> CronResult<Option<Zoned>> {
        match self {
            Self::Cron { expr } => {
                let cron = Cron::from_str(expr)
                    .map_err(|e| CronError::InvalidSchedule(format!("{expr:?}: {e}")))?;
                Ok(cron_next_after(&cron, from, tz))
            }
            Self::Interval { minutes } => {
                // Elapsed arithmetic: add in UTC, re-express in the job zone.
                let base = from.timestamp().as_second() + minutes * 60;
                let ts = Timestamp::new(base, 0)
                    .map_err(|e| CronError::InvalidSchedule(e.to_string()))?;
                Ok(Some(ts.to_zoned_datetime(tz.clone())))
            }
            Self::Once { run_at_ts } => {
                let ts = Timestamp::new(*run_at_ts, 0)
                    .map_err(|e| CronError::InvalidSchedule(e.to_string()))?;
                let zoned = ts.to_zoned_datetime(tz.clone());
                Ok((zoned.timestamp() > from.timestamp()).then_some(zoned))
            }
        }
    }

    /// Approximate period in seconds (Python `_schedule_cadence_seconds`):
    /// the interval length, or the gap between the next two cron occurrences.
    pub fn cadence_seconds(&self, from: &Zoned, tz: &TimeZone) -> Option<i64> {
        match self {
            Self::Interval { minutes } => Some(minutes * 60),
            Self::Cron { expr } => {
                let cron = Cron::from_str(expr).ok()?;
                let first = cron_next_after(&cron, from, tz)?;
                let second = cron_next_after(&cron, &first, tz)?;
                let gap = second.timestamp().as_second() - first.timestamp().as_second();
                (gap > 0).then_some(gap)
            }
            Self::Once { .. } => None,
        }
    }

    /// Catch-up window in seconds (Python `_compute_grace_seconds`):
    /// explicit override floored at 120 s, else half cadence clamped.
    pub fn grace_seconds(&self, grace_minutes: Option<i64>, from: &Zoned, tz: &TimeZone) -> i64 {
        if let Some(minutes) = grace_minutes {
            return (minutes * 60).max(MIN_GRACE_SECONDS);
        }
        match self.cadence_seconds(from, tz) {
            Some(period) => (period / 2).clamp(MIN_GRACE_SECONDS, MAX_GRACE_SECONDS),
            None => MIN_GRACE_SECONDS,
        }
    }
}

/// Next cron occurrence strictly after `from` under SKIP-AND-ADVANCE gap policy.
///
/// The search runs on the job zone's naive wall clock (Python's croniter
/// rendering), then each candidate wall clock is resolved through jiff's
/// ambiguity view:
///
/// - Single: that instant, if strictly after `from`.
/// - Fold (fall-back repeated hour): earlier then later fold, first instant
///   strictly after `from` wins (Python's two-fold loop).
/// - Gap (spring-forward nonexistent wall clock): SKIPPED. Detection: the
///   "earlier" disambiguation of a gap time lands on a different wall clock
///   than the candidate, so the candidate never existed. The search base
///   advances one minute past the candidate wall clock and retries, which
///   yields the next pattern occurrence (for a daily 02:30 job: tomorrow
///   02:30). This differs from croner's native post-gap carry, by design.
fn cron_next_after(cron: &Cron, from: &Zoned, tz: &TimeZone) -> Option<Zoned> {
    let from_ts = from.timestamp();
    let mut base_wall = from.with_time_zone(tz.clone()).datetime();
    for _ in 0..MAX_GAP_SKIPS {
        let candidate = cron.find_next_occurrence(&base_wall, false).ok()?;
        let ambiguous = tz.to_ambiguous_zoned_datetime(candidate);
        let earlier = ambiguous.clone().earlier().ok()?;
        if earlier.datetime() != candidate {
            // Gap: the candidate wall clock never occurs. Skip-and-advance.
            base_wall = candidate + jiff::Span::new().minutes(1);
            continue;
        }
        if earlier.timestamp() > from_ts {
            return Some(earlier);
        }
        let later = ambiguous.later().ok()?;
        if later.timestamp() > from_ts {
            return Some(later);
        }
        // Both folds at/before the base instant (base sits in the second
        // occurrence): continue from the candidate wall clock itself.
        base_wall = candidate;
    }
    None
}

/// Resolve an IANA zone name; `Err` mirrors Python `normalize_timezone`
/// rejecting unknown zones before storage.
pub fn resolve_zone(name: &str) -> CronResult<TimeZone> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(CronError::InvalidTimezone(
            "timezone must be an IANA name such as 'Asia/Hong_Kong'".into(),
        ));
    }
    TimeZone::get(trimmed)
        .map_err(|e| CronError::InvalidTimezone(format!("unknown timezone {trimmed:?}: {e}")))
}

/// Zoned view of a unix-second instant in `tz` (stored `next_due` comparison form).
pub fn zoned_at(ts_seconds: i64, tz: &TimeZone) -> CronResult<Zoned> {
    let ts =
        Timestamp::new(ts_seconds, 0).map_err(|e| CronError::InvalidSchedule(e.to_string()))?;
    Ok(ts.to_zoned_datetime(tz.clone()))
}

/// Whether a recurring job catches up past grace (Python
/// `missed_runs.job_catches_up`): the job's own `catch_up` wins; one-shots
/// default to skip; an explicit `grace_minutes` means past-grace misses
/// skip even under a catch-up-friendly global; otherwise the global
/// `catch_up_missed` config (default true) decides.
pub fn job_catches_up(
    catch_up: Option<bool>,
    kind: &str,
    grace_minutes: Option<i64>,
    global_catch_up_missed: bool,
) -> bool {
    if let Some(value) = catch_up {
        return value;
    }
    if kind == "once" {
        return false;
    }
    if grace_minutes.is_some() {
        return false;
    }
    global_catch_up_missed
}
