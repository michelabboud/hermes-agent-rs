//! Webhook helpers: HMAC-SHA256 signature verification and an
//! idempotency guard.
//!
//! Verification mirrors the Python webhook adapter's generic families
//! (`gateway/platforms/webhook.py`): hex HMAC-SHA256 of the raw body
//! (GitHub-style `sha256=` prefix tolerated) and the "V2" form binding a
//! timestamp (`HMAC("<timestamp>.<body>")`) with a replay window. All
//! comparisons are constant-time and fail closed on malformed input —
//! nothing here panics on bad signatures, timestamps, or hex.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use hmac::{Hmac, KeyInit, Mac};
use sha2::Sha256;
use subtle::ConstantTimeEq;

type HmacSha256 = Hmac<Sha256>;

/// Lowercase hex encoding (shared with the router's id derivation).
pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

fn hex_decode(text: &str) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    let nibble = |b: u8| -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        out.push((nibble(pair[0])? << 4) | nibble(pair[1])?);
    }
    Some(out)
}

fn hmac_sha256(secret: &[u8], data: &[u8]) -> Vec<u8> {
    // Hmac::new_from_slice accepts any key length (short keys are
    // zero-padded per RFC 2104); the caller fails closed on empty keys.
    let Ok(mac) = HmacSha256::new_from_slice(secret) else {
        return Vec::new();
    };
    let mut mac = mac;
    mac.update(data);
    mac.finalize().into_bytes().to_vec()
}

/// Sign `body` with HMAC-SHA256 under `secret`; returns lowercase hex.
///
/// Provided for tests and for adapters that must *produce* signatures;
/// verification is [`verify_hmac_sha256_hex`].
pub fn sign_hmac_sha256_hex(secret: &[u8], body: &[u8]) -> String {
    hex_encode(&hmac_sha256(secret, body))
}

/// Constant-time check of a hex HMAC-SHA256 signature over `body`.
///
/// Tolerates a `sha256=` prefix (GitHub shape) and upper/lowercase hex.
/// Returns `false` for an empty secret (fail closed, as Python refuses
/// blank route secrets), malformed hex, or any mismatch.
pub fn verify_hmac_sha256_hex(secret: &[u8], body: &[u8], provided: &str) -> bool {
    if secret.is_empty() {
        return false;
    }
    let provided = provided.trim();
    let provided = provided.strip_prefix("sha256=").unwrap_or(provided);
    let Some(provided_bytes) = hex_decode(provided) else {
        return false;
    };
    let expected = hmac_sha256(secret, body);
    // Lengths differing is itself the (non-secret) verdict; the digest
    // comparison below is constant-time for equal-length inputs.
    expected.len() == provided_bytes.len() && expected.ct_eq(&provided_bytes).into()
}

/// Whether `timestamp` (epoch seconds) is within `tolerance_secs` of
/// `now_epoch`. Non-finite inputs and negative tolerances fail closed.
pub fn timestamp_fresh(timestamp: f64, now_epoch: f64, tolerance_secs: f64) -> bool {
    if !timestamp.is_finite() || !now_epoch.is_finite() || !tolerance_secs.is_finite() {
        return false;
    }
    if tolerance_secs < 0.0 {
        return false;
    }
    (now_epoch - timestamp).abs() <= tolerance_secs
}

/// Verify a Python "generic V2" webhook signature:
/// hex HMAC-SHA256 of `"<timestamp>.<body>"` plus a freshness window on
/// the timestamp (Python default replay window: 300 s).
///
/// The timestamp string is bound verbatim into the HMAC, as Python does
/// with the header value; it must also parse as epoch seconds and be
/// fresh relative to `now_epoch`.
pub fn verify_webhook_v2(
    secret: &[u8],
    timestamp: &str,
    body: &[u8],
    provided_signature: &str,
    now_epoch: f64,
    tolerance_secs: f64,
) -> bool {
    if secret.is_empty() {
        return false;
    }
    let Ok(ts) = timestamp.trim().parse::<f64>() else {
        return false;
    };
    if !timestamp_fresh(ts, now_epoch, tolerance_secs) {
        return false;
    }
    let mut signed: Vec<u8> = Vec::with_capacity(timestamp.len() + 1 + body.len());
    signed.extend_from_slice(timestamp.as_bytes());
    signed.push(b'.');
    signed.extend_from_slice(body);
    verify_hmac_sha256_hex(secret, &signed, provided_signature)
}

/// Seen-key idempotency guard with TTL expiry (Python webhook delivery
/// dedupe, TTL 3600 s there; the TTL here is the caller's choice).
///
/// Keys are caller-scoped strings (Python composes
/// `profile + route + delivery-id`); this guard only owns the
/// seen/expiry bookkeeping. Expired entries are pruned lazily.
pub struct IdempotencyGuard {
    ttl: Duration,
    seen: Mutex<HashMap<String, Instant>>,
}

impl IdempotencyGuard {
    /// Guard whose keys expire `ttl` after first sight.
    pub fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            seen: Mutex::new(HashMap::new()),
        }
    }

    /// Record `key` as seen now. Returns `true` when the key is new (or
    /// its previous sighting expired) — the caller should process the
    /// delivery; `false` for a duplicate inside the TTL.
    pub fn check_and_insert(&self, key: &str) -> bool {
        self.check_and_insert_at(key, Instant::now())
    }

    /// [`Self::check_and_insert`] at an explicit instant (tests).
    pub fn check_and_insert_at(&self, key: &str, now: Instant) -> bool {
        let mut seen = self.seen.lock().expect("lock");
        if let Some(first_seen) = seen.get(key)
            && now.saturating_duration_since(*first_seen) < self.ttl
        {
            return false;
        }
        seen.insert(key.to_owned(), now);
        true
    }

    /// Whether `key` was seen within the TTL as of `now` (no mutation).
    pub fn is_seen_at(&self, key: &str, now: Instant) -> bool {
        let seen = self.seen.lock().expect("lock");
        match seen.get(key) {
            Some(first_seen) => now.saturating_duration_since(*first_seen) < self.ttl,
            None => false,
        }
    }

    /// Drop every expired entry as of `now`; returns how many dropped.
    pub fn prune_at(&self, now: Instant) -> usize {
        let mut seen = self.seen.lock().expect("lock");
        let before = seen.len();
        seen.retain(|_, first_seen| now.saturating_duration_since(*first_seen) < self.ttl);
        before - seen.len()
    }

    /// Number of live (unexpired, as of now) keys.
    pub fn len(&self) -> usize {
        self.prune_at(Instant::now());
        self.seen.lock().expect("lock").len()
    }

    /// Whether the guard holds no live keys.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECRET: &[u8] = b"webhook-test-secret";

    #[test]
    fn sign_then_verify_roundtrips() {
        let body = br#"{"event":"push","id":1}"#;
        let signature = sign_hmac_sha256_hex(SECRET, body);
        assert_eq!(signature.len(), 64);
        assert!(verify_hmac_sha256_hex(SECRET, body, &signature));
        // GitHub-style prefix and uppercase hex are tolerated.
        assert!(verify_hmac_sha256_hex(
            SECRET,
            body,
            &format!("sha256={}", signature.to_uppercase())
        ));
    }

    #[test]
    fn verify_rejects_wrong_body_wrong_secret_and_tampering() {
        let body = b"payload";
        let signature = sign_hmac_sha256_hex(SECRET, body);
        assert!(!verify_hmac_sha256_hex(SECRET, b"other", &signature));
        assert!(!verify_hmac_sha256_hex(b"wrong-secret", body, &signature));
        let mut tampered = signature.clone();
        tampered.replace_range(..1, if tampered.starts_with('0') { "1" } else { "0" });
        assert!(!verify_hmac_sha256_hex(SECRET, body, &tampered));
    }

    #[test]
    fn verify_fails_closed_on_malformed_input_without_panicking() {
        let body = b"payload";
        // Empty secret never verifies (fail closed).
        assert!(!verify_hmac_sha256_hex(
            b"",
            body,
            &sign_hmac_sha256_hex(b"", body)
        ));
        // Non-hex, odd-length hex, empty, and wrong-length signatures.
        assert!(!verify_hmac_sha256_hex(SECRET, body, "not-hex!"));
        assert!(!verify_hmac_sha256_hex(SECRET, body, "abc"));
        assert!(!verify_hmac_sha256_hex(SECRET, body, ""));
        assert!(!verify_hmac_sha256_hex(SECRET, body, "abcd"));
        // Arbitrary binary-ish garbage in the signature slot.
        assert!(!verify_hmac_sha256_hex(SECRET, body, "\u{2603} snowman"));
    }

    #[test]
    fn webhook_v2_binds_timestamp_and_enforces_freshness() {
        let body = b"payload";
        let now = 1_700_000_100.0;
        let timestamp = "1700000100";
        let mut signed = timestamp.as_bytes().to_vec();
        signed.push(b'.');
        signed.extend_from_slice(body);
        let signature = sign_hmac_sha256_hex(SECRET, &signed);

        assert!(verify_webhook_v2(
            SECRET, timestamp, body, &signature, now, 300.0
        ));
        // Same signature under a different timestamp string fails.
        assert!(!verify_webhook_v2(
            SECRET,
            "1700000101",
            body,
            &signature,
            now,
            300.0
        ));
        // Stale timestamp fails even with a valid signature for it.
        let mut stale_signed = b"1699999000.".to_vec();
        stale_signed.extend_from_slice(body);
        let stale_sig = sign_hmac_sha256_hex(SECRET, &stale_signed);
        assert!(!verify_webhook_v2(
            SECRET,
            "1699999000",
            body,
            &stale_sig,
            now,
            300.0
        ));
        // Unparseable timestamp fails closed.
        assert!(!verify_webhook_v2(
            SECRET, "soon", body, &signature, now, 300.0
        ));
    }

    #[test]
    fn timestamp_fresh_window_edges() {
        assert!(timestamp_fresh(100.0, 100.0, 300.0));
        assert!(timestamp_fresh(100.0, 400.0, 300.0)); // exactly at edge
        assert!(timestamp_fresh(400.0, 100.0, 300.0)); // future edge
        assert!(!timestamp_fresh(100.0, 401.0, 300.0));
        assert!(!timestamp_fresh(f64::NAN, 100.0, 300.0));
        assert!(!timestamp_fresh(100.0, f64::INFINITY, 300.0));
        assert!(!timestamp_fresh(100.0, 100.0, -1.0));
    }

    #[test]
    fn idempotency_guard_dedupes_within_ttl_and_readmits_after_expiry() {
        let guard = IdempotencyGuard::new(Duration::from_secs(60));
        let t0 = Instant::now();
        assert!(guard.check_and_insert_at("route:delivery-1", t0));
        assert!(!guard.check_and_insert_at("route:delivery-1", t0 + Duration::from_secs(59)));
        assert!(guard.is_seen_at("route:delivery-1", t0 + Duration::from_secs(59)));
        // A different key is independent.
        assert!(guard.check_and_insert_at("route:delivery-2", t0 + Duration::from_secs(59)));
        // At the TTL edge the first key expires and is admitted again.
        let t_expired = t0 + Duration::from_secs(60);
        assert!(!guard.is_seen_at("route:delivery-1", t_expired));
        assert!(guard.check_and_insert_at("route:delivery-1", t_expired));
    }

    #[test]
    fn idempotency_guard_prunes_expired_keys() {
        let guard = IdempotencyGuard::new(Duration::from_secs(10));
        let t0 = Instant::now();
        assert!(guard.check_and_insert_at("a", t0));
        assert!(guard.check_and_insert_at("b", t0));
        assert_eq!(guard.prune_at(t0 + Duration::from_secs(5)), 0);
        assert_eq!(guard.prune_at(t0 + Duration::from_secs(20)), 2);
        assert!(guard.is_empty());
    }
}
