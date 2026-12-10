//! Paced REST sending: bucket waits and bounded 429 retries.
//!
//! Port of the Python standalone sender's pacing semantics
//! (`standalone_rest.py`: bucket wait on `X-RateLimit-Remaining: 0`,
//! 429 retry up to 5 times, `retry_after` from the JSON body else the
//! `Retry-After` header, every wait clamped to 0..=60 seconds). The
//! live Python adapter leans on discord.py buckets; out-of-process /
//! cron sends must honour limits themselves, and this adapter always
//! sends over plain REST (reqwest), so pacing lives here.
//!
//! All delay math is pure and clock-injected so tests never sleep.

use std::collections::HashMap;
use std::time::Duration;

/// Maximum 429 retries for one request (Python `_MAX_RATE_LIMIT_RETRIES`).
pub const MAX_RATE_LIMIT_RETRIES: u32 = 5;
/// Upper clamp applied to any single server-provided wait, in seconds.
pub const MAX_WAIT_SECONDS: f64 = 60.0;
/// Wait used when the server gives no usable hint, in seconds.
pub const FALLBACK_WAIT_SECONDS: f64 = 1.0;

/// Clamp a server-provided wait hint the way Python `_seconds` does:
/// unparseable or non-finite input falls back to one second, and the
/// result is clamped into `0..=60`.
pub fn clamp_wait_seconds(value: Option<f64>) -> f64 {
    match value {
        Some(v) if v.is_finite() => v.clamp(0.0, MAX_WAIT_SECONDS),
        _ => FALLBACK_WAIT_SECONDS,
    }
}

/// Parse a `Retry-After` / `X-RateLimit-Reset-After` header value
/// (delta-seconds form) into clamped seconds. HTTP-date forms and
/// garbage yield the fallback rather than panicking.
pub fn parse_header_wait(raw: Option<&str>) -> f64 {
    let parsed = raw.and_then(|s| s.trim().parse::<f64>().ok());
    clamp_wait_seconds(parsed)
}

/// Extract `retry_after` (seconds) from a 429 JSON body, if present
/// and numeric. Malformed bodies yield `None` so the caller can fall
/// back to the header, matching Python `_retry_after`.
pub fn retry_after_from_body(body: &[u8]) -> Option<f64> {
    let value: serde_json::Value = serde_json::from_slice(body).ok()?;
    value.get("retry_after")?.as_f64()
}

/// Decide the wait before retrying a 429: body `retry_after` wins,
/// then the `Retry-After` header, then the fallback. Result is the
/// clamped wait as a [`Duration`].
pub fn wait_for_429(body: &[u8], retry_after_header: Option<&str>) -> Duration {
    let seconds = match retry_after_from_body(body) {
        Some(v) => clamp_wait_seconds(Some(v)),
        None => parse_header_wait(retry_after_header),
    };
    Duration::from_secs_f64(seconds)
}

/// Per-bucket open times, keyed by an opaque bucket key (the request
/// URL in Python; here the channel-scoped route key). A bucket whose
/// `X-RateLimit-Remaining` hit zero stays closed until
/// `X-RateLimit-Reset-After` elapses.
#[derive(Debug, Default)]
pub struct BucketPacer {
    open_at: HashMap<String, f64>,
}

impl BucketPacer {
    /// Create an empty pacer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Seconds until `key`'s bucket opens relative to `now` (epoch
    /// seconds semantics are caller's choice; only differences are
    /// used). Zero when open or unknown.
    pub fn wait_seconds(&self, key: &str, now: f64) -> f64 {
        match self.open_at.get(key) {
            Some(open) => (open - now).max(0.0),
            None => 0.0,
        }
    }

    /// Mark `key` closed until `now + wait`, where `wait` is already
    /// clamped by the caller (see [`clamp_wait_seconds`]).
    pub fn close_until(&mut self, key: &str, now: f64, wait: f64) {
        self.open_at.insert(key.to_owned(), now + wait.max(0.0));
    }

    /// Record a response's rate-limit headers for `key`: when
    /// `X-RateLimit-Remaining` is `"0"`, close the bucket for the
    /// clamped `X-RateLimit-Reset-After` wait.
    pub fn observe_headers(
        &mut self,
        key: &str,
        now: f64,
        remaining: Option<&str>,
        reset_after: Option<&str>,
    ) {
        if remaining == Some("0") {
            let wait = parse_header_wait(reset_after);
            self.close_until(key, now, wait);
        }
    }

    /// Drop stale entries whose open time has passed, keeping the map
    /// bounded on long-lived processes.
    pub fn prune(&mut self, now: f64) {
        self.open_at.retain(|_, open| *open > now);
    }

    /// Number of buckets currently tracked.
    pub fn len(&self) -> usize {
        self.open_at.len()
    }

    /// Whether no buckets are tracked.
    pub fn is_empty(&self) -> bool {
        self.open_at.is_empty()
    }
}

/// Outcome of asking whether a 429 should be retried.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RetryDecision {
    /// Retry after this delay.
    Retry(Duration),
    /// Budget exhausted; surface the 429 to the caller.
    Exhausted,
}

/// Pure 429 retry policy: retry while `attempt < MAX_RATE_LIMIT_RETRIES`,
/// waiting [`wait_for_429`]. `attempt` is the zero-based index of the
/// request that just returned 429.
pub fn retry_decision(
    attempt: u32,
    body: &[u8],
    retry_after_header: Option<&str>,
) -> RetryDecision {
    if attempt < MAX_RATE_LIMIT_RETRIES {
        RetryDecision::Retry(wait_for_429(body, retry_after_header))
    } else {
        RetryDecision::Exhausted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_matches_python_seconds() {
        assert_eq!(clamp_wait_seconds(Some(2.5)), 2.5);
        assert_eq!(clamp_wait_seconds(Some(-3.0)), 0.0);
        assert_eq!(clamp_wait_seconds(Some(600.0)), 60.0);
        assert_eq!(clamp_wait_seconds(Some(f64::NAN)), 1.0);
        assert_eq!(clamp_wait_seconds(Some(f64::INFINITY)), 1.0);
        assert_eq!(clamp_wait_seconds(None), 1.0);
    }

    #[test]
    fn header_parsing_never_panics_on_garbage() {
        assert_eq!(parse_header_wait(Some("3")), 3.0);
        assert_eq!(parse_header_wait(Some(" 2.5 ")), 2.5);
        assert_eq!(parse_header_wait(Some("garbage")), 1.0);
        assert_eq!(
            parse_header_wait(Some("Wed, 21 Oct 2015 07:28:00 GMT")),
            1.0
        );
        assert_eq!(parse_header_wait(None), 1.0);
        assert_eq!(parse_header_wait(Some("")), 1.0);
    }

    #[test]
    fn body_retry_after_wins_over_header() {
        let wait = wait_for_429(br#"{"retry_after":4.25,"global":true}"#, Some("9"));
        assert_eq!(wait, Duration::from_secs_f64(4.25));
    }

    #[test]
    fn malformed_body_falls_back_to_header() {
        assert_eq!(wait_for_429(b"not json", Some("7")), Duration::from_secs(7));
        assert_eq!(wait_for_429(b"{}", Some("7")), Duration::from_secs(7));
        assert_eq!(wait_for_429(b"[]", None), Duration::from_secs(1));
        assert_eq!(retry_after_from_body(br#"{"retry_after":"soon"}"#), None);
    }

    #[test]
    fn retry_budget_allows_five_retries_then_exhausts() {
        for attempt in 0..MAX_RATE_LIMIT_RETRIES {
            assert!(matches!(
                retry_decision(attempt, b"{}", Some("0")),
                RetryDecision::Retry(_)
            ));
        }
        assert_eq!(
            retry_decision(MAX_RATE_LIMIT_RETRIES, b"{}", Some("0")),
            RetryDecision::Exhausted
        );
    }

    #[test]
    fn bucket_closes_only_when_remaining_is_zero() {
        let mut pacer = BucketPacer::new();
        pacer.observe_headers("chan:1", 100.0, Some("3"), Some("10"));
        assert_eq!(pacer.wait_seconds("chan:1", 100.0), 0.0);
        pacer.observe_headers("chan:1", 100.0, Some("0"), Some("10"));
        assert_eq!(pacer.wait_seconds("chan:1", 100.0), 10.0);
        assert_eq!(pacer.wait_seconds("chan:1", 104.0), 6.0);
        assert_eq!(pacer.wait_seconds("chan:1", 111.0), 0.0);
        assert_eq!(pacer.wait_seconds("unknown", 100.0), 0.0);
    }

    #[test]
    fn bucket_prune_drops_open_buckets() {
        let mut pacer = BucketPacer::new();
        pacer.close_until("a", 0.0, 5.0);
        pacer.close_until("b", 0.0, 50.0);
        pacer.prune(10.0);
        assert_eq!(pacer.len(), 1);
        assert_eq!(pacer.wait_seconds("b", 10.0), 40.0);
    }
}
