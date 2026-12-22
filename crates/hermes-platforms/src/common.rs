//! Shared helpers: config resolution, encoding, chunking, inbox queue.
//!
//! Config resolution order everywhere in this crate: an explicit config
//! field wins, then the environment variable, then the documented
//! default. No port number is ever hardcoded: a URL or port that comes
//! from config/env is passed through verbatim.

use base64::Engine as _;
use hermes_gateway::{AdapterError, InboundMessage};
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

pub mod intake;

/// Value from the environment, trimmed; `None` when unset or blank.
pub fn env_value(name: &str) -> Option<String> {
    match std::env::var(name) {
        Ok(v) => {
            let trimmed = v.trim().to_owned();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            }
        }
        Err(_) => None,
    }
}

/// Resolve a setting: an explicit config value wins, else the env
/// var, else the default. An explicit `Some("")` (or blank) IS the
/// passed default: it never consults the process environment, so a
/// config field a factory resolved explicitly cannot be overridden
/// by an env var the factory never scoped. Only `None` permits the
/// legacy env fallback. Legacy `from_env` constructors pass `None`.
pub fn resolve_setting(config_value: Option<&str>, env_name: &str, default: &str) -> String {
    match config_value {
        Some(v) => {
            let trimmed = v.trim();
            if trimmed.is_empty() {
                default.to_owned()
            } else {
                trimmed.to_owned()
            }
        }
        None => env_value(env_name).unwrap_or_else(|| default.to_owned()),
    }
}

/// Strip trailing slashes from a base URL so paths join with one `/`.
pub fn trim_base_url(url: &str) -> String {
    url.trim().trim_end_matches('/').to_owned()
}

/// `Authorization: Bearer <token>` header value.
pub fn bearer_header(token: &str) -> String {
    format!("Bearer {}", token.trim())
}

/// `Authorization: Basic <base64(user:password)>` header value.
pub fn basic_auth_header(user: &str, password: &str) -> String {
    let raw = format!("{user}:{password}");
    format!(
        "Basic {}",
        base64::engine::general_purpose::STANDARD.encode(raw.as_bytes())
    )
}

const UNRESERVED: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~";

/// Percent-encode one URL component (query/path segment), RFC 3986.
pub fn percent_encode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for &b in value.as_bytes() {
        if UNRESERVED.contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Encode ordered form fields as `application/x-www-form-urlencoded`.
pub fn form_encode(fields: &[(String, String)]) -> String {
    fields
        .iter()
        .map(|(k, v)| format!("{}={}", percent_encode(k), percent_encode(v)))
        .collect::<Vec<_>>()
        .join("&")
}

/// Decode an `application/x-www-form-urlencoded` body into ordered fields.
/// `+` decodes to space; malformed `%` escapes pass through literally.
pub fn parse_form_urlencoded(body: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for pair in body.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = match pair.split_once('=') {
            Some((k, v)) => (k, v),
            None => (pair, ""),
        };
        out.push((percent_decode(k), percent_decode(v)));
    }
    out
}

fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                match u8::from_str_radix(hex, 16) {
                    Ok(b) => {
                        out.push(b);
                        i += 3;
                    }
                    Err(_) => {
                        out.push(b'%');
                        i += 1;
                    }
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// First form value for `key`, if present.
pub fn form_value<'a>(fields: &'a [(String, String)], key: &str) -> Option<&'a str> {
    fields
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

/// Split `text` into chunks of at most `max_chars` Unicode scalar values,
/// preferring to break at the last whitespace inside each chunk (mirrors
/// the Python splitters' word-boundary preference). Always returns at
/// least one chunk, even for empty input.
pub fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    if text.is_empty() || max_chars == 0 {
        return vec![text.to_owned()];
    }
    let mut chunks = Vec::new();
    let mut rest = text;
    while rest.chars().count() > max_chars {
        let cut_char_idx = char_boundary_at(rest, max_chars);
        let head = &rest[..byte_index_at(rest, cut_char_idx)];
        let split_at = head
            .rfind(char::is_whitespace)
            .filter(|&pos| pos > head.len() / 3);
        let (chunk, remainder) = match split_at {
            Some(pos) => (head[..pos].trim_end().to_owned(), rest[pos..].trim_start()),
            None => (head.to_owned(), &rest[byte_index_at(rest, cut_char_idx)..]),
        };
        if chunk.is_empty() {
            // Whitespace-only head: hard-split to guarantee progress.
            let idx = byte_index_at(rest, cut_char_idx);
            chunks.push(rest[..idx].to_owned());
            rest = &rest[idx..];
        } else {
            chunks.push(chunk);
            rest = remainder;
        }
    }
    chunks.push(rest.to_owned());
    chunks
}

fn byte_index_at(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map(|(i, _)| i)
        .unwrap_or(s.len())
}

fn char_boundary_at(s: &str, char_idx: usize) -> usize {
    s.chars().count().min(char_idx)
}

/// Seconds since the Unix epoch as `f64` (matches `InboundMessage.timestamp`).
pub fn now_unix_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Millisecond timestamp as a decimal string (receipt ids in Python adapters).
pub fn now_millis_string() -> String {
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    ms.to_string()
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// Monotonic per-process counter (receipt/corr-id uniqueness).
pub fn next_counter() -> u64 {
    COUNTER.fetch_add(1, Ordering::Relaxed) + 1
}

/// Deterministic 12-hex-char pseudo id from time + counter (ntfy fallback
/// receipt shape mirrors Python's 12-hex `uuid4().hex[:12]`).
pub fn pseudo_hex12() -> String {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut x = t ^ (next_counter().wrapping_mul(0x9E37_79B9_7F4A_7C15));
    // xorshift64*
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    format!("{v:016x}").chars().take(12).collect()
}

/// Random-looking 16-hex-char id (A2A task/context ids, Python
/// `uuid4().hex[:16]` shape) from time + counter mixing.
pub fn pseudo_hex16() -> String {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut x = t ^ (next_counter().wrapping_mul(0x9E37_79B9_7F4A_7C15));
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    format!("{:016x}", x.wrapping_mul(0x2545_F491_4F6C_DD1D))
}

/// Length-checked constant-time-ish string equality (no early exit on the
/// first differing byte for equal-length inputs).
pub fn constant_time_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for i in 0..a.len() {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Build a platform error.
pub fn platform_error(platform: &str, message: impl Into<String>) -> AdapterError {
    AdapterError::Platform {
        platform: platform.to_owned(),
        message: message.into(),
    }
}

/// Build a malformed-payload error.
pub fn malformed(platform: &str, detail: impl Into<String>) -> AdapterError {
    AdapterError::Malformed {
        platform: platform.to_owned(),
        detail: detail.into(),
    }
}

/// String field of a JSON object; empty string when absent or not a string.
pub fn json_str<'a>(value: &'a Value, key: &str) -> &'a str {
    value.get(key).and_then(Value::as_str).unwrap_or("")
}

/// String field of a JSON object, `None` when absent/not a string/empty-trimmed.
pub fn json_str_nonempty(value: &Value, key: &str) -> Option<String> {
    let s = value.get(key).and_then(Value::as_str)?;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

/// Object field of a JSON value; empty object when absent/not an object.
pub fn json_obj<'a>(value: &'a Value, key: &str) -> &'a Value {
    static EMPTY: std::sync::LazyLock<Value> =
        std::sync::LazyLock::new(|| Value::Object(serde_json::Map::new()));
    value.get(key).filter(|v| v.is_object()).unwrap_or(&EMPTY)
}

/// Days-from-civil (Howard Hinnant's algorithm): (year, month, day) to
/// days since 1970-01-01. Used for ISO-8601 timestamps without a date dep.
pub fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y_adj = if m <= 2 { y - 1 } else { y };
    let era = if y_adj >= 0 { y_adj } else { y_adj - 399 } / 400;
    let yoe = y_adj - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 } as i64;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Civil-from-days (inverse of [`days_from_civil`]): days since
/// 1970-01-01 to (year, month, day).
pub fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Current UTC time formatted as ISO-8601 with millisecond precision
/// and a `Z` suffix (A2A `now_iso` shape).
pub fn now_iso8601() -> String {
    format_iso8601_secs(now_unix_secs())
}

/// Format epoch seconds as `YYYY-MM-DDTHH:MM:SS.mmmZ` (UTC).
pub fn format_iso8601_secs(epoch_secs: f64) -> String {
    let total_ms = (epoch_secs * 1000.0).round() as i64;
    let days = total_ms.div_euclid(86_400_000);
    let rem = total_ms.rem_euclid(86_400_000);
    let (year, month, day) = civil_from_days(days);
    let hour = rem / 3_600_000;
    let min = (rem % 3_600_000) / 60_000;
    let sec = (rem % 60_000) / 1000;
    let ms = rem % 1000;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}.{ms:03}Z")
}

/// Parse an ISO-8601 timestamp (`YYYY-MM-DDTHH:MM:SS[.fff][Z|±HH:MM]`) to
/// epoch seconds. Returns `None` for anything else — callers fall back to
/// "now" or 0.0 exactly like the Python adapters do.
pub fn parse_iso8601_secs(value: &str) -> Option<f64> {
    let s = value.trim();
    let bytes = s.as_bytes();
    if bytes.len() < 19 {
        return None;
    }
    let num = |range: std::ops::Range<usize>| -> Option<i64> { s[range].parse::<i64>().ok() };
    if bytes.get(4) != Some(&b'-') || bytes.get(7) != Some(&b'-') || bytes.get(13) != Some(&b':') {
        return None;
    }
    let (year, month, day) = (num(0..4)?, num(5..7)? as u32, num(8..10)? as u32);
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let (hour, min, sec) = if bytes.get(10) == Some(&b'T') || bytes.get(10) == Some(&b' ') {
        (num(11..13)?, num(14..16)?, num(17..19)?)
    } else {
        return None;
    };
    let mut secs = days_from_civil(year, month, day) as f64 * 86400.0
        + hour as f64 * 3600.0
        + min as f64 * 60.0
        + sec as f64;
    // Fractional seconds.
    let mut idx = 19;
    if bytes.get(idx) == Some(&b'.') {
        let start = idx + 1;
        let mut end = start;
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
        }
        if end > start {
            let frac: f64 = format!("0.{}", &s[start..end]).parse().ok()?;
            secs += frac;
        }
        idx = end;
    }
    // UTC offset.
    match bytes.get(idx) {
        None | Some(b'Z') | Some(b'z') => {}
        Some(b'+') | Some(b'-') => {
            let sign = if bytes[idx] == b'+' { 1.0 } else { -1.0 };
            let off_h: i64 = s.get(idx + 1..idx + 3)?.parse().ok()?;
            let mut off_m: i64 = 0;
            if bytes.get(idx + 3) == Some(&b':') {
                off_m = s.get(idx + 4..idx + 6)?.parse().ok()?;
            }
            secs -= sign * (off_h as f64 * 3600.0 + off_m as f64 * 60.0);
        }
        _ => return None,
    }
    Some(secs)
}

/// Bounded FIFO inbound queue shared by adapters that receive through an
/// injected seam (parsers, sidecar loops, test fakes).
///
/// [`Inbox::push`]/[`Inbox::pop`] keep their legacy non-blocking
/// semantics; [`Inbox::next`] waits for the next message (or for
/// close+drain) so a `next_inbound` implementation can park instead
/// of polling. The closed flag lives under the queue mutex: a push
/// racing close either lands before it (and drains) or is refused,
/// never both lost and accepted.
pub struct Inbox {
    state: Mutex<InboxState>,
    capacity: usize,
    changed: tokio::sync::Notify,
}

struct InboxState {
    queue: VecDeque<InboundMessage>,
    closed: bool,
}

impl Inbox {
    /// Queue with a defensive capacity (oldest dropped beyond it).
    pub fn new(capacity: usize) -> Self {
        Self {
            state: Mutex::new(InboxState {
                queue: VecDeque::new(),
                closed: false,
            }),
            capacity: capacity.max(1),
            changed: tokio::sync::Notify::new(),
        }
    }

    /// Enqueue one inbound message. Returns false when closed.
    pub fn push(&self, msg: InboundMessage) -> bool {
        {
            let mut state = self.state.lock().expect("inbox lock");
            if state.closed {
                return false;
            }
            while state.queue.len() >= self.capacity {
                state.queue.pop_front();
            }
            state.queue.push_back(msg);
        }
        self.changed.notify_one();
        true
    }

    /// Pop the oldest queued message, if any.
    pub fn pop(&self) -> Option<InboundMessage> {
        self.state.lock().expect("inbox lock").queue.pop_front()
    }

    /// Wait for the oldest queued message, parking until a push or
    /// close. After [`Inbox::close`] the queue still drains first;
    /// `None` means closed and empty.
    ///
    /// The waiter is registered before queue/closed state is read,
    /// and the blocking mutex guard is dropped before awaiting, so a
    /// push or close racing the check cannot be missed and no lock
    /// is held across the wait.
    pub async fn next(&self) -> Option<InboundMessage> {
        loop {
            let notified = self.changed.notified();
            tokio::pin!(notified);
            let _ = notified.as_mut().enable();
            {
                let mut state = self.state.lock().expect("inbox lock");
                if let Some(msg) = state.queue.pop_front() {
                    return Some(msg);
                }
                if state.closed {
                    return None;
                }
            }
            notified.await;
        }
    }

    /// Number of messages available without waiting.
    pub fn available(&self) -> usize {
        self.state.lock().expect("inbox lock").queue.len()
    }

    /// Drop all queued messages.
    pub fn clear(&self) {
        self.state.lock().expect("inbox lock").queue.clear();
    }

    /// Mark closed: further pushes are refused, queued messages
    /// still drain, and every parked [`Inbox::next`] wakes.
    pub fn close(&self) {
        {
            let mut state = self.state.lock().expect("inbox lock");
            state.closed = true;
        }
        self.changed.notify_waiters();
    }

    /// Whether [`Inbox::close`] was called.
    pub fn is_closed(&self) -> bool {
        self.state.lock().expect("inbox lock").closed
    }

    /// Number of queued messages.
    pub fn len(&self) -> usize {
        self.available()
    }

    /// Whether the queue is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for Inbox {
    fn default() -> Self {
        Self::new(1000)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percent_encode_and_form_roundtrip() {
        assert_eq!(percent_encode("a b&c=d"), "a%20b%26c%3Dd");
        assert_eq!(percent_encode("plain-._~"), "plain-._~");
        let fields = vec![
            ("From".to_owned(), "+1 555".to_owned()),
            ("Body".to_owned(), "hi there".to_owned()),
        ];
        let encoded = form_encode(&fields);
        assert_eq!(encoded, "From=%2B1%20555&Body=hi%20there");
        let decoded = parse_form_urlencoded(&encoded);
        assert_eq!(decoded, fields);
    }

    #[test]
    fn parse_form_tolerates_malformed_escapes() {
        let fields = parse_form_urlencoded("a=%zz&b=%&c");
        assert_eq!(form_value(&fields, "a"), Some("%zz"));
        assert_eq!(form_value(&fields, "b"), Some("%"));
        assert_eq!(form_value(&fields, "c"), Some(""));
    }

    #[test]
    fn chunk_text_respects_char_limit_and_unicode() {
        let text = "héllo wörld this is a long sentence";
        let chunks = chunk_text(text, 10);
        assert!(chunks.iter().all(|c| c.chars().count() <= 10));
        assert_eq!(chunks.concat().replace(' ', ""), text.replace(' ', ""));
        assert_eq!(chunk_text("", 5), vec![String::new()]);
        assert_eq!(chunk_text("short", 5), vec!["short".to_owned()]);
    }

    #[test]
    fn iso8601_format_roundtrips_parse() {
        assert_eq!(
            format_iso8601_secs(1_767_323_045.0),
            "2026-01-02T03:04:05.000Z"
        );
        assert_eq!(format_iso8601_secs(0.0), "1970-01-01T00:00:00.000Z");
        assert_eq!(
            parse_iso8601_secs(&format_iso8601_secs(1_767_323_045.25)),
            Some(1_767_323_045.25)
        );
        assert!(now_iso8601().ends_with('Z'));
    }

    #[test]
    fn iso8601_parses_offsets_and_fractions() {
        // 2026-01-02T03:04:05Z == 1767323045
        assert_eq!(
            parse_iso8601_secs("2026-01-02T03:04:05Z"),
            Some(1_767_323_045.0)
        );
        assert_eq!(
            parse_iso8601_secs("2026-01-02T05:04:05+02:00"),
            Some(1_767_323_045.0)
        );
        assert_eq!(
            parse_iso8601_secs("2026-01-02T03:04:05.5Z"),
            Some(1_767_323_045.5)
        );
        assert_eq!(parse_iso8601_secs("not a date"), None);
        assert_eq!(parse_iso8601_secs("2026-13-02T03:04:05Z"), None);
    }

    #[test]
    fn inbox_is_bounded_fifo() {
        let inbox = Inbox::new(2);
        let mk = |t: &str| InboundMessage {
            platform: "demo".to_owned(),
            chat_id: "c".to_owned(),
            user_id: "u".to_owned(),
            text: t.to_owned(),
            message_id: None,
            timestamp: 0.0,
        };
        assert!(inbox.push(mk("one")));
        assert!(inbox.push(mk("two")));
        assert!(inbox.push(mk("three"))); // evicts "one"
        assert_eq!(inbox.pop().expect("msg").text, "two");
        inbox.close();
        assert!(!inbox.push(mk("four")));
        assert_eq!(inbox.pop().expect("msg").text, "three");
        assert!(inbox.pop().is_none());
    }

    #[tokio::test]
    async fn inbox_waits_drains_and_closes() {
        use std::sync::Arc;
        use std::time::Duration;

        let mk = |text: &str| InboundMessage {
            platform: "demo".to_owned(),
            chat_id: "c".to_owned(),
            user_id: "u".to_owned(),
            text: text.to_owned(),
            message_id: None,
            timestamp: 0.0,
        };
        let inbox = Arc::new(Inbox::new(4));
        let reading = Arc::clone(&inbox);
        let pending = tokio::spawn(async move { reading.next().await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!pending.is_finished(), "next waits on an empty open inbox");
        assert_eq!(inbox.available(), 0);
        assert!(inbox.push(mk("one")));
        let got = tokio::time::timeout(Duration::from_secs(5), pending)
            .await
            .expect("push wakes the pending read")
            .expect("reader task joins")
            .expect("the pushed message");
        assert_eq!(got.text, "one");

        inbox.close();
        assert!(inbox.next().await.is_none(), "closed and drained: None");

        // An item queued before close drains first, then None.
        let queued = Inbox::new(4);
        assert!(queued.push(mk("queued")));
        assert_eq!(queued.available(), 1);
        queued.close();
        assert_eq!(
            queued.next().await.expect("queued item drains").text,
            "queued"
        );
        assert_eq!(queued.available(), 0);
        assert!(queued.next().await.is_none());
    }

    #[test]
    fn resolve_setting_explicit_empty_uses_default_without_env() {
        // PATH is set in any test environment; an explicit Some("")
        // must yield the passed default, never the env value. Only
        // None permits the legacy env fallback.
        let path = std::env::var("PATH").unwrap_or_default();
        assert!(!path.trim().is_empty(), "test environment carries PATH");
        assert_eq!(resolve_setting(Some(""), "PATH", "fallback"), "fallback");
        assert_eq!(resolve_setting(Some("   "), "PATH", "fallback"), "fallback");
        assert_eq!(resolve_setting(Some(" x "), "PATH", "fallback"), "x");
        assert_eq!(
            resolve_setting(None, "PATH", "fallback"),
            path.trim().to_owned()
        );
        assert_eq!(
            resolve_setting(None, "HERMES_TEST_UNSET_9F3KQ", "fallback"),
            "fallback"
        );
    }

    #[test]
    fn constant_time_eq_basics() {
        assert!(constant_time_eq("abc", "abc"));
        assert!(!constant_time_eq("abc", "abd"));
        assert!(!constant_time_eq("abc", "abcd"));
    }
}
