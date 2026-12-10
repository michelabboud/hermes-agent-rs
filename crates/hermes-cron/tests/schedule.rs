//! Schedule math: daily/weekly wall-clock, DST gap skip-and-advance,
//! fall-back strictly-after, elapsed intervals, grace windows.
//! All instants are injected — no real clock reads.

use hermes_cron::Schedule;
use jiff::{ZonedDateTime, civil::date, tz::TimeZone};

fn tz(name: &str) -> TimeZone {
    TimeZone::get(name).expect("known zone")
}

/// Wall clock in `tz`, earlier fold when ambiguous (never used for gap times).
fn zoned(tz: &TimeZone, y: i16, mo: i8, d: i8, h: i8, mi: i8) -> ZonedDateTime {
    tz.to_ambiguous_zoned_datetime(date(y, mo, d).at(h, mi, 0, 0))
        .earlier()
        .expect("valid wall clock")
}

fn wall(z: &ZonedDateTime) -> (i16, i8, i8, i8, i8) {
    let dt = z.datetime();
    let date = dt.date();
    let time = dt.time();
    (
        date.year(),
        date.month(),
        date.day(),
        time.hour(),
        time.minute(),
    )
}

#[test]
fn daily_9am_holds_wall_clock_across_dst() {
    let ny = tz("America/New_York");
    let daily = Schedule::cron("0 9 * * *").unwrap();
    // Spring forward 2026-03-08: day before (EST) -> transition day (EDT), still 09:00.
    let next = daily
        .next_after(&zoned(&ny, 2026, 3, 7, 9, 0), &ny)
        .unwrap()
        .unwrap();
    assert_eq!(wall(&next), (2026, 3, 8, 9, 0));
    assert_eq!(next.offset().seconds(), -4 * 3600, "EDT offset on Mar 8");
    // Fall back 2026-11-01: day before (EDT) -> transition day (EST), still 09:00.
    let next = daily
        .next_after(&zoned(&ny, 2026, 10, 31, 9, 0), &ny)
        .unwrap()
        .unwrap();
    assert_eq!(wall(&next), (2026, 11, 1, 9, 0));
    assert_eq!(next.offset().seconds(), -5 * 3600, "EST offset on Nov 1");
}

#[test]
fn weekly_monday_9am() {
    let utc = tz("UTC");
    let weekly = Schedule::cron("0 9 * * MON").unwrap();
    // 2026-01-07 is a Wednesday; next Monday is 2026-01-12.
    let next = weekly
        .next_after(&zoned(&utc, 2026, 1, 7, 12, 0), &utc)
        .unwrap()
        .unwrap();
    assert_eq!(wall(&next), (2026, 1, 12, 9, 0));
}

#[test]
fn dst_gap_skips_and_advances() {
    // Documented policy: a job at 02:30 does NOT run at the post-gap instant
    // (03:00) on spring-forward day; the occurrence is skipped entirely and
    // the next run is the following day 02:30.
    let ny = tz("America/New_York");
    let job = Schedule::cron("30 2 * * *").unwrap();
    let next = job
        .next_after(&zoned(&ny, 2026, 3, 7, 12, 0), &ny)
        .unwrap()
        .unwrap();
    assert_eq!(
        wall(&next),
        (2026, 3, 9, 2, 30),
        "Mar 8 02:30 never occurs (gap); skip-and-advance to Mar 9"
    );
    assert_ne!(wall(&next), (2026, 3, 8, 3, 0), "no post-gap carry run");
}

#[test]
fn fall_back_never_returns_past_instant() {
    let ny = tz("America/New_York");
    // 2026-11-01 01:15 occurs twice; take the SECOND (EST, fold=1) instant.
    let second = ny
        .to_ambiguous_zoned_datetime(date(2026, 11, 1).at(1, 15, 0, 0))
        .later()
        .unwrap();
    assert_eq!(second.offset().seconds(), -5 * 3600, "later fold is EST");
    let job = Schedule::cron("30 1 * * *").unwrap();
    let next = job.next_after(&second, &ny).unwrap().unwrap();
    assert!(
        next.timestamp() > second.timestamp(),
        "strictly after base, never in the past"
    );
    assert_eq!(wall(&next), (2026, 11, 1, 1, 30));
    assert_eq!(
        next.offset().seconds(),
        -5 * 3600,
        "the EST 01:30 occurrence"
    );
    // Every-minute from the first 01:59 (EDT) also stays strictly after.
    let first = ny
        .to_ambiguous_zoned_datetime(date(2026, 11, 1).at(1, 59, 0, 0))
        .earlier()
        .unwrap();
    let every = Schedule::cron("* * * * *").unwrap();
    let next = every.next_after(&first, &ny).unwrap().unwrap();
    assert!(next.timestamp() > first.timestamp());
}

#[test]
fn interval_is_elapsed_across_dst_gap() {
    let ny = tz("America/New_York");
    let hourly = Schedule::interval(60).unwrap();
    let base = zoned(&ny, 2026, 3, 8, 0, 30); // EST, 30 min before the gap
    let next = hourly.next_after(&base, &ny).unwrap().unwrap();
    assert_eq!(
        next.timestamp().as_second() - base.timestamp().as_second(),
        3600,
        "elapsed hour, not wall-clock hour"
    );
    assert_eq!(wall(&next), (2026, 3, 8, 1, 30));
    let following = hourly.next_after(&next, &ny).unwrap().unwrap();
    assert_eq!(
        following.timestamp().as_second() - next.timestamp().as_second(),
        3600
    );
    assert_eq!(
        wall(&following),
        (2026, 3, 8, 3, 30),
        "wall clock jumps the gap; elapsed time does not"
    );
}

#[test]
fn grace_windows_match_python_rule() {
    let utc = tz("UTC");
    let at = zoned(&utc, 2026, 1, 1, 12, 0);
    let hourly = Schedule::interval(60).unwrap();
    // Half cadence: 3600/2 = 1800.
    assert_eq!(hourly.grace_seconds(None, &at, &utc), 1800);
    // Override 0 floored at the 120 s tick tolerance (Python max(override, 120)).
    assert_eq!(hourly.grace_seconds(Some(0), &at, &utc), 120);
    // Override 30 min = 1800 s.
    assert_eq!(hourly.grace_seconds(Some(30), &at, &utc), 1800);
    // Daily cron: half of 86400 clamped to the 7200 s cap.
    let daily = Schedule::cron("0 9 * * *").unwrap();
    assert_eq!(daily.grace_seconds(None, &at, &utc), 7200);
}

#[test]
fn once_only_in_future() {
    let utc = tz("UTC");
    let at = zoned(&utc, 2026, 1, 1, 12, 0);
    let target = zoned(&utc, 2026, 1, 1, 13, 0);
    let once = Schedule::once(&target);
    assert_eq!(
        once.next_after(&at, &utc).unwrap().unwrap().timestamp(),
        target.timestamp()
    );
    assert!(
        once.next_after(&target, &utc).unwrap().is_none(),
        "at/after the instant there is no next occurrence"
    );
}
