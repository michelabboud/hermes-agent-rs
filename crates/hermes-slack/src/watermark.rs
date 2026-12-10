//! Per-thread watermark tracker.
//!
//! Slack message ids (`ts`) look like `"1700000000.000123"`: seconds and
//! microseconds joined by a dot. Watermarks are monotonic per
//! `(channel, thread)` — an older or equal `ts` never moves one backwards,
//! mirroring the Python adapter's persisted
//! `slack_thread_watermark:{channel}:{thread}` session metadata.
//!
//! This crate never persists anything itself. The gateway persists
//! snapshots through `hermes-contracts` `SessionPort` (hard constraint 1);
//! [`ThreadWatermarks::snapshot`] / [`ThreadWatermarks::restore`] are the
//! export/import seam for that.

use std::collections::HashMap;
use std::sync::Mutex;

/// Parse a Slack `ts` (`"<seconds>.<microseconds>"`) into an ordered pair.
///
/// Accepts a bare integer-seconds form too. Returns `None` for empty,
/// negative, or non-numeric input so callers can reject instead of
/// comparing garbage. Fractional digits beyond six are truncated, shorter
/// forms are right-padded (`"1.5"` == `"1.500000"`).
pub fn parse_slack_ts(ts: &str) -> Option<(i64, i64)> {
    let ts = ts.trim();
    if ts.is_empty() {
        return None;
    }
    let (secs, frac) = match ts.split_once('.') {
        Some((s, f)) => (s, f),
        None => (ts, ""),
    };
    if secs.is_empty() || !secs.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if !frac.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let secs: i64 = secs.parse().ok()?;
    let mut micros: i64 = 0;
    for (i, b) in frac.bytes().take(6).enumerate() {
        let place = 10_i64.pow(5 - i as u32);
        micros += i64::from(b - b'0') * place;
    }
    Some((secs, micros))
}

/// Compare two Slack timestamps. `None` (unparseable) sorts below everything.
fn ts_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    match (parse_slack_ts(a), parse_slack_ts(b)) {
        (Some(x), Some(y)) => x.cmp(&y),
        (Some(_), None) => std::cmp::Ordering::Greater,
        (None, Some(_)) => std::cmp::Ordering::Less,
        (None, None) => a.cmp(b),
    }
}

/// Thread-safe map of `(channel, thread_ts) -> last-seen message ts`.
#[derive(Debug, Default)]
pub struct ThreadWatermarks {
    inner: Mutex<HashMap<(String, String), String>>,
}

impl ThreadWatermarks {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record `ts` for the thread. Returns `true` when the watermark
    /// advanced (stored), `false` when `ts` is older/equal or unparseable.
    pub fn observe(&self, channel: &str, thread_ts: &str, ts: &str) -> bool {
        if parse_slack_ts(ts).is_none() || channel.is_empty() || thread_ts.is_empty() {
            return false;
        }
        let mut guard = self.inner.lock().expect("watermark lock poisoned");
        let key = (channel.to_owned(), thread_ts.to_owned());
        match guard.get(&key) {
            Some(current) if ts_cmp(ts, current) != std::cmp::Ordering::Greater => false,
            _ => {
                guard.insert(key, ts.to_owned());
                true
            }
        }
    }

    /// Last-seen `ts` for the thread, if any.
    pub fn watermark(&self, channel: &str, thread_ts: &str) -> Option<String> {
        let guard = self.inner.lock().expect("watermark lock poisoned");
        guard
            .get(&(channel.to_owned(), thread_ts.to_owned()))
            .cloned()
    }

    /// Whether `ts` is newer than the stored watermark (or no watermark yet
    /// and `ts` parses). Invalid `ts` is never newer.
    pub fn is_newer(&self, channel: &str, thread_ts: &str, ts: &str) -> bool {
        if parse_slack_ts(ts).is_none() {
            return false;
        }
        match self.watermark(channel, thread_ts) {
            None => true,
            Some(current) => ts_cmp(ts, &current) == std::cmp::Ordering::Greater,
        }
    }

    /// Deterministic `(channel, thread, ts)` snapshot for persistence via
    /// `SessionPort` by the gateway. Sorted so tests and diffs are stable.
    pub fn snapshot(&self) -> Vec<(String, String, String)> {
        let guard = self.inner.lock().expect("watermark lock poisoned");
        let mut out: Vec<(String, String, String)> = guard
            .iter()
            .map(|((c, t), ts)| (c.clone(), t.clone(), ts.clone()))
            .collect();
        out.sort();
        out
    }

    /// Merge persisted entries back in. Monotonic: a restored older `ts`
    /// never moves an existing watermark backwards; unparseable rows are
    /// skipped. Returns how many entries were applied.
    pub fn restore(&self, entries: &[(String, String, String)]) -> usize {
        let mut applied = 0;
        for (channel, thread, ts) in entries {
            if self.observe(channel, thread, ts) {
                applied += 1;
            }
        }
        applied
    }

    pub fn len(&self) -> usize {
        self.inner.lock().expect("watermark lock poisoned").len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cmp::Ordering;

    #[test]
    fn parse_ts_orders_by_seconds_then_micros() {
        assert_eq!(parse_slack_ts("1700000000.000123"), Some((1700000000, 123)));
        assert_eq!(parse_slack_ts("1.5"), Some((1, 500000)));
        assert_eq!(parse_slack_ts("42"), Some((42, 0)));
        assert_eq!(parse_slack_ts("1.1234567"), Some((1, 123456)));
        assert!(parse_slack_ts("").is_none());
        assert!(parse_slack_ts("-1.0").is_none());
        assert!(parse_slack_ts("1.x").is_none());
        assert!(parse_slack_ts("abc").is_none());
        assert_eq!(ts_cmp("2.0", "1.999999"), Ordering::Greater);
        assert_eq!(ts_cmp("1.500000", "1.5"), Ordering::Equal);
    }

    #[test]
    fn observe_is_monotonic() {
        let w = ThreadWatermarks::new();
        assert!(w.observe("C1", "100.0", "100.1"));
        assert!(w.observe("C1", "100.0", "100.2"));
        assert!(!w.observe("C1", "100.0", "100.1")); // replay: no rewind
        assert!(!w.observe("C1", "100.0", "100.2")); // equal: no advance
        assert!(!w.observe("C1", "100.0", "garbage"));
        assert_eq!(w.watermark("C1", "100.0").as_deref(), Some("100.2"));
        assert!(w.is_newer("C1", "100.0", "100.3"));
        assert!(!w.is_newer("C1", "100.0", "100.2"));
        // Threads and channels are independent keys.
        assert!(w.observe("C1", "200.0", "200.1"));
        assert!(w.observe("C2", "100.0", "100.1"));
        assert_eq!(w.len(), 3);
    }

    #[test]
    fn restore_never_rewinds() {
        let w = ThreadWatermarks::new();
        assert!(w.observe("C1", "T", "10.5"));
        let applied = w.restore(&[
            ("C1".into(), "T".into(), "10.1".into()), // older: ignored
            ("C1".into(), "T".into(), "10.9".into()), // newer: applied
            ("C9".into(), "T".into(), "bad".into()),  // invalid: skipped
        ]);
        assert_eq!(applied, 1);
        assert_eq!(w.watermark("C1", "T").as_deref(), Some("10.9"));
        assert_eq!(w.snapshot().len(), 1);
    }
}
