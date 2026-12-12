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

/// Accepted schedule forms, listed in the error for anything else
/// (upstream `parse_schedule` help text, jobs.py).
const ACCEPTED_SCHEDULE_FORMS: &str = "use a 5-field cron expression \
('0 9 * * *'), a recurring interval ('30m', 'every 30m', 'every 2h'), \
a one-shot delay ('in 30m'), a weekday/time phrase ('every monday 9am', \
'weekdays at 9am'), or an ISO timestamp ('2026-02-03T14:00:00')";

/// Weekday name -> cron day-of-week field (upstream
/// `_WEEKDAY_TO_CRON_DOW`, jobs.py; cron numbering 0=Sunday).
fn weekday_to_cron_dow(token: &str) -> Option<&'static str> {
    Some(match token {
        "sunday" | "sun" => "0",
        "monday" | "mon" => "1",
        "tuesday" | "tue" | "tues" => "2",
        "wednesday" | "wed" | "weds" => "3",
        "thursday" | "thu" | "thur" | "thurs" => "4",
        "friday" | "fri" => "5",
        "saturday" | "sat" => "6",
        _ => return None,
    })
}

/// Keyword day-specs (upstream `_DAYSPEC_TO_CRON_DOW`, jobs.py).
fn dayspec_to_cron_dow(token: &str) -> Option<&'static str> {
    Some(match token {
        "day" | "daily" | "everyday" => "*",
        "weekday" | "weekdays" => "1-5",
        "weekend" | "weekends" => "0,6",
        _ => return None,
    })
}

/// Parse ``9am``/``9:30am``/``14:00``/``7`` (bare 24h hour)/``noon``/
/// ``midnight`` into a 24-hour `(hour, minute)` (upstream
/// `_parse_clock_time`, jobs.py). Returns `None` when unrecognized.
fn parse_clock_time(text: &str) -> Option<(u32, u32)> {
    let t: String = text
        .trim()
        .to_lowercase()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if t.is_empty() {
        return None;
    }
    if t == "noon" || t == "midday" {
        return Some((12, 0));
    }
    if t == "midnight" {
        return Some((0, 0));
    }
    let (digits, meridiem) = if let Some(stripped) = t.strip_suffix("am") {
        (stripped, Some(false))
    } else if let Some(stripped) = t.strip_suffix("pm") {
        (stripped, Some(true))
    } else {
        (t.as_str(), None)
    };
    let (hour_text, minute_text) = match digits.split_once(':') {
        Some((h, m)) => (h, Some(m)),
        None => (digits, None),
    };
    if hour_text.is_empty() || hour_text.len() > 2 || !hour_text.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let minute: u32 = match minute_text {
        Some(m) if m.len() == 2 && m.bytes().all(|b| b.is_ascii_digit()) => m.parse().ok()?,
        Some(_) => return None,
        None => 0,
    };
    let mut hour: u32 = hour_text.parse().ok()?;
    if let Some(pm) = meridiem {
        if !(1..=12).contains(&hour) {
            return None;
        }
        hour = hour % 12 + u32::from(pm) * 12;
    }
    if hour > 23 || minute > 59 {
        return None;
    }
    Some((hour, minute))
}

/// Convert ``<when> [at] <time>`` ("monday 9am", "weekday at 9am",
/// "monday, wednesday at 9am") to a 5-field cron expr, or `None` so
/// the caller falls back to the interval path (upstream
/// `_natural_every_to_cron`, jobs.py).
fn natural_every_to_cron(rest: &str) -> Option<String> {
    let tokens: Vec<String> = rest
        .to_lowercase()
        .replace(',', " ")
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    if tokens.is_empty() {
        return None;
    }
    let (dow, idx) = match dayspec_to_cron_dow(&tokens[0]) {
        Some(dow) => (dow.to_owned(), 1),
        None => {
            let mut days: Vec<&'static str> = Vec::new();
            let mut idx = tokens.len();
            for (i, tok) in tokens.iter().enumerate() {
                if tok == "and" {
                    continue;
                }
                match weekday_to_cron_dow(tok) {
                    Some(mapped) => {
                        if !days.contains(&mapped) {
                            days.push(mapped);
                        }
                    }
                    None => {
                        idx = i;
                        break;
                    }
                }
            }
            if days.is_empty() {
                return None;
            }
            (days.join(","), idx)
        }
    };
    let mut time_tokens = &tokens[idx..];
    if time_tokens.first().is_some_and(|t| t == "at") {
        time_tokens = &time_tokens[1..];
    }
    if time_tokens.is_empty() {
        return None;
    }
    let (hour, minute) = parse_clock_time(&time_tokens.join(" "))?;
    Some(format!("{minute} {hour} * * {dow}"))
}

/// Parse a duration into minutes (upstream `parse_duration`, jobs.py):
/// `30m` -> 30, `2h` -> 120, `1d` -> 1440, bare `hour` -> 60.
/// Returns `None` when the shape is not `<digits?><unit>`.
pub fn parse_duration_minutes(s: &str) -> Option<i64> {
    let lower = s.trim().to_lowercase();
    let digits_end = lower
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(lower.len());
    let (num, unit) = lower.split_at(digits_end);
    let unit = unit.trim();
    let multiplier: i64 = match unit {
        "m" | "min" | "mins" | "minute" | "minutes" => 1,
        "h" | "hr" | "hrs" | "hour" | "hours" => 60,
        "d" | "day" | "days" => 1440,
        _ => return None,
    };
    let value: i64 = if num.is_empty() { 1 } else { num.parse().ok()? };
    value.checked_mul(multiplier)
}

/// Parse a schedule string into a [`Schedule`] (upstream `parse_schedule`,
/// jobs.py): 5-6 field cron, `every <duration>`, bare duration (recurring
/// interval), `in <duration>` (one-shot at `now + duration`, elapsed),
/// an ISO timestamp (one-shot; offset-aware is the instant, naive is
/// wall clock in `tz`), or a natural weekday/time phrase
/// (`every monday 9am`, `weekdays at 9am`) converted to cron.
pub fn parse_schedule_str(s: &str, tz: &TimeZone, now: &Zoned) -> CronResult<Schedule> {
    let schedule = s.trim();
    if schedule.is_empty() {
        return Err(CronError::InvalidSchedule(format!(
            "empty schedule: {ACCEPTED_SCHEDULE_FORMS}"
        )));
    }
    let lower = schedule.to_lowercase();
    if let Some(rest) = lower.strip_prefix("every ") {
        let rest = rest.trim();
        // Natural day/time phrase first (upstream `parse_schedule`):
        // "every monday 9am" is cron, any other "every X" is an interval.
        if let Some(expr) = natural_every_to_cron(rest) {
            return Schedule::cron(expr);
        }
        return parse_duration_minutes(rest)
            .and_then(|m| Schedule::interval(m).ok())
            .ok_or_else(|| {
                CronError::InvalidSchedule(format!(
                    "invalid schedule {schedule:?}: {ACCEPTED_SCHEDULE_FORMS}"
                ))
            });
    }
    // Cron expression (5-6 fields of [A-Za-z0-9*,-/]).
    let parts: Vec<&str> = schedule.split_whitespace().collect();
    if parts.len() >= 5
        && parts[..5].iter().all(|p| {
            p.chars()
                .all(|c| c.is_ascii_alphanumeric() || "*,-/".contains(c))
        })
    {
        return Schedule::cron(schedule);
    }
    // Bare natural day/time phrase ("weekdays at 9am"), same helper as
    // the `every ` form (upstream `parse_schedule` reuses it).
    if let Some(expr) = natural_every_to_cron(&lower) {
        return Schedule::cron(expr);
    }
    // ISO timestamp: contains 'T' or starts with a date.
    let is_iso = schedule.contains('T')
        || schedule
            .get(..4)
            .is_some_and(|y| y.chars().all(|c| c.is_ascii_digit()))
            && schedule.get(4..5) == Some("-");
    if is_iso {
        return parse_iso_once(schedule, tz).ok_or_else(|| {
            CronError::InvalidSchedule(format!(
                "invalid timestamp {schedule:?}: {ACCEPTED_SCHEDULE_FORMS}"
            ))
        });
    }
    if let Some(rest) = lower.strip_prefix("in ") {
        let minutes = parse_duration_minutes(rest.trim()).ok_or_else(|| {
            CronError::InvalidSchedule(format!(
                "invalid duration {rest:?} after 'in ': {ACCEPTED_SCHEDULE_FORMS}"
            ))
        })?;
        if minutes <= 0 {
            return Err(CronError::InvalidSchedule(format!(
                "invalid schedule {schedule:?}: {ACCEPTED_SCHEDULE_FORMS}"
            )));
        }
        let ts = now.timestamp().as_second() + minutes * 60;
        let zoned = zoned_at(ts, tz)?;
        return Ok(Schedule::once(&zoned));
    }
    if let Some(minutes) = parse_duration_minutes(schedule) {
        return Schedule::interval(minutes);
    }
    Err(CronError::InvalidSchedule(format!(
        "invalid schedule {schedule:?}: {ACCEPTED_SCHEDULE_FORMS}"
    )))
}

/// Parse an ISO timestamp to a one-shot. Offset-aware forms parse as
/// [`Zoned`]; naive forms are wall clock in `tz` (zone appended);
/// date-only means midnight in `tz`; a space separator is normalized.
fn parse_iso_once(s: &str, tz: &TimeZone) -> Option<Schedule> {
    let normalized = s.replacen(' ', "T", 1);
    // Offset-aware (Z or ±HH:MM): jiff parses it as a Timestamp (a bare
    // Zoned parse requires a `[Zone]` annotation, which ISO-with-offset
    // form lacks), so take the instant directly.
    if let Ok(ts) = normalized.parse::<Timestamp>() {
        return Some(Schedule::once(&ts.to_zoned_datetime(tz.clone())));
    }
    if let Ok(zoned) = normalized.parse::<Zoned>() {
        return Some(Schedule::once(&zoned));
    }
    let zone = tz.iana_name()?;
    let candidate = if normalized.contains('T') {
        format!("{normalized}[{zone}]")
    } else {
        format!("{normalized}T00:00:00[{zone}]")
    };
    let zoned: Zoned = candidate.parse().ok()?;
    Some(Schedule::once(&zoned))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utc() -> TimeZone {
        TimeZone::UTC
    }

    fn fixed_now() -> Zoned {
        "2026-01-01T00:00:00+00:00[UTC]"
            .parse()
            .expect("now parses")
    }

    #[test]
    fn parse_schedule_str_table() {
        let now = fixed_now();
        assert_eq!(
            parse_schedule_str("0 8 * * *", &utc(), &now).expect("cron"),
            Schedule::Cron {
                expr: "0 8 * * *".into()
            }
        );
        for (input, minutes) in [
            ("every 30m", 30),
            ("30m", 30),
            ("2h", 120),
            ("1d", 1440),
            ("hour", 60),
            ("90min", 90),
        ] {
            assert_eq!(
                parse_schedule_str(input, &utc(), &now).expect(input),
                Schedule::Interval { minutes },
                "{input}"
            );
        }
        assert_eq!(
            parse_schedule_str("in 30m", &utc(), &now).expect("in 30m"),
            Schedule::Once {
                run_at_ts: now.timestamp().as_second() + 1800
            }
        );
        // ISO aware, naive (UTC zone), naive in a named zone, date-only.
        assert_eq!(
            parse_schedule_str("2026-02-03T14:00:00Z", &utc(), &now).expect("aware"),
            Schedule::Once {
                run_at_ts: 1770127200
            }
        );
        assert_eq!(
            parse_schedule_str("2026-02-03T14:00:00", &utc(), &now).expect("naive utc"),
            Schedule::Once {
                run_at_ts: 1770127200
            }
        );
        let ny = TimeZone::get("America/New_York").expect("zone");
        assert_eq!(
            parse_schedule_str("2026-02-03T14:00:00", &ny, &now).expect("naive ny"),
            // 14:00 EST = 19:00 UTC.
            Schedule::Once {
                run_at_ts: 1770127200 + 5 * 3600
            }
        );
        assert_eq!(
            parse_schedule_str("2026-02-03", &utc(), &now).expect("date only"),
            Schedule::Once {
                run_at_ts: 1770076800
            }
        );
    }

    #[test]
    fn parse_schedule_str_rejects_garbage_and_natural_phrases() {
        let now = fixed_now();
        for input in ["", "30x", "0 minutes", "2026-13-40T99:99:99Z", "in 0m"] {
            assert!(
                parse_schedule_str(input, &utc(), &now).is_err(),
                "{input:?} must be rejected"
            );
        }
    }

    #[test]
    fn parse_schedule_str_natural_phrases() {
        let now = fixed_now();
        for (input, expr) in [
            ("every monday 9am", "0 9 * * 1"),
            ("monday 9am", "0 9 * * 1"),
            ("weekdays at 9am", "0 9 * * 1-5"),
            ("every day at 9:30am", "30 9 * * *"),
            ("every monday, wednesday at 9am", "0 9 * * 1,3"),
            ("every monday and friday at noon", "0 12 * * 1,5"),
            ("weekends at midnight", "0 0 * * 0,6"),
            ("every tue 14:00", "0 14 * * 2"),
        ] {
            assert_eq!(
                parse_schedule_str(input, &utc(), &now).expect(input),
                Schedule::Cron {
                    expr: expr.to_owned()
                },
                "{input}"
            );
        }
        // Unparseable clock / out-of-range hours stay rejected.
        for input in ["every monday 25am", "every monday 9:99", "every funday 9am"] {
            assert!(
                parse_schedule_str(input, &utc(), &now).is_err(),
                "{input:?} must be rejected"
            );
        }
    }

    #[test]
    fn parse_duration_minutes_table() {
        assert_eq!(parse_duration_minutes("30m"), Some(30));
        assert_eq!(parse_duration_minutes("2h"), Some(120));
        assert_eq!(parse_duration_minutes("1d"), Some(1440));
        assert_eq!(parse_duration_minutes("hour"), Some(60));
        assert_eq!(parse_duration_minutes("minutes"), Some(1));
        assert_eq!(parse_duration_minutes("30 x"), None);
        assert_eq!(parse_duration_minutes("abc"), None);
        assert_eq!(parse_duration_minutes(""), None);
    }
}
