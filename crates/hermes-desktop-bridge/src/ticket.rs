//! HMAC-SHA256 tickets: issue and verify short-lived, one-use tokens.
//!
//! Wire format: `base64url_nopad(payload_json) "." base64url_nopad(mac)`
//! where `mac` is HMAC-SHA256 over the ASCII payload segment (the JWT
//! signing-input shape, without a header segment). Verification computes
//! the expected MAC and compares it in constant time via `subtle`
//! before the payload is parsed or trusted.
//!
//! Upstream note: the Python/Electron desktop path mints one-use
//! session tickets over the local control socket
//! (`apps/desktop/electron/local-gateway.ts`, `mintLocalGatewayTicket`,
//! 25 s expiry in `createLocalGatewayDials`). This crate mirrors that
//! contract shape (short-lived, one-use) with a self-contained signed
//! token; it is NOT wire-compatible with the Python control socket.

use std::collections::HashMap;
use std::sync::Mutex;

use base64ct::{Base64UrlUnpadded, Encoding};
use hmac::{Hmac, KeyInit, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use subtle::ConstantTimeEq;

use crate::clock::Clock;

type HmacSha256 = Hmac<Sha256>;

/// Signed ticket contents.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketClaims {
    pub subject: String,
    pub issued_at: i64,
    pub expires_at: i64,
    #[serde(default)]
    pub scopes: Vec<String>,
    /// Unique ticket id; the replay guard keys on it when non-empty.
    #[serde(default)]
    pub jti: String,
}

impl TicketClaims {
    pub fn has_scope(&self, scope: &str) -> bool {
        self.scopes.iter().any(|s| s == scope)
    }

    fn validate(&self) -> Result<(), TicketError> {
        if self.subject.trim().is_empty() {
            return Err(TicketError::InvalidClaims(
                "subject must be non-empty".to_string(),
            ));
        }
        if self.expires_at <= self.issued_at {
            return Err(TicketError::InvalidClaims(
                "expires_at must be after issued_at".to_string(),
            ));
        }
        if self.scopes.iter().any(|s| s.trim().is_empty()) {
            return Err(TicketError::InvalidClaims(
                "scopes must be non-empty strings".to_string(),
            ));
        }
        Ok(())
    }
}

/// Typed ticket failures. Malformed input always lands here; nothing in
/// this module panics on attacker-controlled bytes.
#[derive(Debug, thiserror::Error)]
pub enum TicketError {
    #[error("ticket signing key must be non-empty")]
    EmptyKey,
    #[error("invalid ticket claims: {0}")]
    InvalidClaims(String),
    #[error("malformed ticket: {0}")]
    MalformedToken(String),
    #[error("ticket signature mismatch")]
    BadSignature,
    #[error("ticket expired at {expires_at} (now {now})")]
    Expired { expires_at: i64, now: i64 },
    #[error("ticket not yet valid: issued at {issued_at} (now {now})")]
    NotYetValid { issued_at: i64, now: i64 },
    #[error("ticket replay rejected (already seen): {jti}")]
    Replay { jti: String },
    #[error("ticket missing required scope: {scope}")]
    MissingScope { scope: String },
}

/// Issues tickets under a shared HMAC key.
#[derive(Debug)]
pub struct TicketIssuer<C: Clock> {
    key: Vec<u8>,
    clock: C,
}

impl<C: Clock> TicketIssuer<C> {
    pub fn new(key: Vec<u8>, clock: C) -> Result<Self, TicketError> {
        if key.is_empty() {
            return Err(TicketError::EmptyKey);
        }
        Ok(Self { key, clock })
    }

    /// Issue a ticket valid for `ttl_secs` from now.
    pub fn issue(
        &self,
        subject: &str,
        scopes: &[&str],
        ttl_secs: i64,
        jti: &str,
    ) -> Result<String, TicketError> {
        if ttl_secs <= 0 {
            return Err(TicketError::InvalidClaims(
                "ttl_secs must be positive".to_string(),
            ));
        }
        let now = self.clock.now_unix_secs();
        let expires_at = now
            .checked_add(ttl_secs)
            .ok_or_else(|| TicketError::InvalidClaims("expiry overflow".to_string()))?;
        let claims = TicketClaims {
            subject: subject.to_string(),
            issued_at: now,
            expires_at,
            scopes: scopes.iter().map(|s| (*s).to_string()).collect(),
            jti: jti.to_string(),
        };
        self.issue_claims(&claims)
    }

    /// Sign explicit claims (validated first).
    pub fn issue_claims(&self, claims: &TicketClaims) -> Result<String, TicketError> {
        claims.validate()?;
        sign_claims(&self.key, claims)
    }
}

/// Verifies tickets under the same HMAC key, with an injected clock and
/// optional clock-skew leeway (seconds applied to both boundaries).
#[derive(Debug)]
pub struct TicketVerifier<C: Clock> {
    key: Vec<u8>,
    clock: C,
    leeway_secs: i64,
    replay: std::sync::Arc<ReplayGuard>,
}

impl<C: Clock> TicketVerifier<C> {
    pub fn new(key: Vec<u8>, clock: C) -> Result<Self, TicketError> {
        Self::with_leeway(key, clock, 0)
    }

    pub fn with_leeway(key: Vec<u8>, clock: C, leeway_secs: i64) -> Result<Self, TicketError> {
        if key.is_empty() {
            return Err(TicketError::EmptyKey);
        }
        if leeway_secs < 0 {
            return Err(TicketError::InvalidClaims(
                "leeway_secs must be >= 0".to_string(),
            ));
        }
        Ok(Self {
            key,
            clock,
            leeway_secs,
            replay: std::sync::Arc::new(ReplayGuard::new()),
        })
    }

    pub fn replay_guard(&self) -> std::sync::Arc<ReplayGuard> {
        self.replay.clone()
    }

    /// Verify signature and time bounds. Does not consume the ticket.
    pub fn verify(&self, token: &str) -> Result<TicketClaims, TicketError> {
        let claims = verify_signature(&self.key, token)?;
        claims.validate()?;
        let now = self.clock.now_unix_secs();
        let not_before = claims.issued_at.saturating_sub(self.leeway_secs);
        if now < not_before {
            return Err(TicketError::NotYetValid {
                issued_at: claims.issued_at,
                now,
            });
        }
        let expires = claims.expires_at.saturating_add(self.leeway_secs);
        if now >= expires {
            return Err(TicketError::Expired {
                expires_at: claims.expires_at,
                now,
            });
        }
        Ok(claims)
    }

    /// Verify, then consume the ticket in the replay guard: the second
    /// presentation of the same ticket is rejected until it expires.
    pub fn verify_with_replay(&self, token: &str) -> Result<TicketClaims, TicketError> {
        let claims = self.verify(token)?;
        let now = self.clock.now_unix_secs();
        let replay_key = if claims.jti.is_empty() {
            token.to_string()
        } else {
            claims.jti.clone()
        };
        self.replay
            .check_and_record(&replay_key, claims.expires_at, now)?;
        Ok(claims)
    }

    pub fn require_scope(claims: &TicketClaims, scope: &str) -> Result<(), TicketError> {
        if claims.has_scope(scope) {
            Ok(())
        } else {
            Err(TicketError::MissingScope {
                scope: scope.to_string(),
            })
        }
    }
}

fn sign_claims(key: &[u8], claims: &TicketClaims) -> Result<String, TicketError> {
    let payload = serde_json::to_vec(claims)
        .map_err(|e| TicketError::InvalidClaims(format!("claims not serializable: {e}")))?;
    let payload_b64 = Base64UrlUnpadded::encode_string(&payload);
    let mac_bytes = compute_mac(key, payload_b64.as_bytes())?;
    let sig_b64 = Base64UrlUnpadded::encode_string(&mac_bytes);
    Ok(format!("{payload_b64}.{sig_b64}"))
}

fn compute_mac(key: &[u8], data: &[u8]) -> Result<Vec<u8>, TicketError> {
    let mut mac = HmacSha256::new_from_slice(key).map_err(|_| TicketError::EmptyKey)?;
    mac.update(data);
    Ok(mac.finalize().into_bytes().to_vec())
}

fn verify_signature(key: &[u8], token: &str) -> Result<TicketClaims, TicketError> {
    let malformed = |why: &str| TicketError::MalformedToken(why.to_string());
    let (payload_b64, sig_b64) = token
        .split_once('.')
        .ok_or_else(|| malformed("missing separator"))?;
    if payload_b64.is_empty() || sig_b64.is_empty() {
        return Err(malformed("empty segment"));
    }
    if sig_b64.contains('.') {
        return Err(malformed("too many segments"));
    }
    let sig_bytes = Base64UrlUnpadded::decode_vec(sig_b64)
        .map_err(|_| malformed("signature is not base64url"))?;
    let expected = compute_mac(key, payload_b64.as_bytes())?;
    // Constant-time compare over the MAC bytes (length itself is not
    // secret: every valid HMAC-SHA256 tag is 32 bytes).
    if !bool::from(sig_bytes.ct_eq(expected.as_slice())) {
        return Err(TicketError::BadSignature);
    }
    let payload = Base64UrlUnpadded::decode_vec(payload_b64)
        .map_err(|_| malformed("payload is not base64url"))?;
    serde_json::from_slice::<TicketClaims>(&payload)
        .map_err(|e| malformed(&format!("payload is not ticket claims: {e}")))
}

/// In-memory seen-ticket set with TTL eviction.
///
/// Entries live until their ticket's `expires_at`; every
/// [`ReplayGuard::check_and_record`] first evicts expired entries, so
/// memory stays bounded by live tickets. This is per-process state by
/// design (documented): a restart forgets consumed tickets, which is
/// acceptable because tickets are short-lived.
#[derive(Debug, Default)]
pub struct ReplayGuard {
    seen: Mutex<HashMap<String, i64>>,
}

impl ReplayGuard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Evict expired entries as of `now`; returns how many were evicted.
    pub fn evict_expired(&self, now: i64) -> usize {
        let Ok(mut seen) = self.seen.lock() else {
            return 0;
        };
        let before = seen.len();
        seen.retain(|_, expires_at| *expires_at > now);
        before - seen.len()
    }

    /// Reject if `key` was already recorded and has not expired;
    /// otherwise record it until `expires_at` (evicting first).
    pub fn check_and_record(
        &self,
        key: &str,
        expires_at: i64,
        now: i64,
    ) -> Result<(), TicketError> {
        if key.is_empty() {
            return Err(TicketError::InvalidClaims(
                "replay key must be non-empty".to_string(),
            ));
        }
        let mut seen = self
            .seen
            .lock()
            .map_err(|_| TicketError::InvalidClaims("replay guard poisoned".to_string()))?;
        seen.retain(|_, exp| *exp > now);
        if seen.contains_key(key) {
            return Err(TicketError::Replay {
                jti: key.to_string(),
            });
        }
        seen.insert(key.to_string(), expires_at);
        Ok(())
    }

    pub fn seen_count(&self) -> usize {
        self.seen.lock().map(|g| g.len()).unwrap_or(0)
    }
}
