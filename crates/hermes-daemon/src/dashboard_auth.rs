//! Dashboard password verification and opaque credential
//! primitives (06-D1): Python-format scrypt verifier, fail-closed
//! nonces, token digests, and the shared [`AuthError`].

// Sessions and routes that use these primitives land in D2+;
// until then the module is exercised by its tests.
#![allow(dead_code)]

use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD as BASE64_STANDARD, URL_SAFE_NO_PAD as BASE64_URL};
use ring::{
    digest, hmac,
    rand::{SecureRandom, SystemRandom},
};

/// Dashboard auth failure. Fixed messages only — never values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AuthError {
    Invalid,
    Expired,
    Capacity,
    Unavailable,
}

impl std::fmt::Display for AuthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            AuthError::Invalid => "invalid credentials",
            AuthError::Expired => "credentials expired",
            AuthError::Capacity => "server at capacity",
            AuthError::Unavailable => "authentication unavailable",
        })
    }
}

impl std::error::Error for AuthError {}

/// 32 CSPRNG bytes as 43 unpadded base64url characters. Fails
/// closed when the platform RNG fails.
pub(crate) fn nonce() -> Result<String, AuthError> {
    let random = SystemRandom::new();
    let mut bytes = [0u8; 32];
    random
        .fill(&mut bytes)
        .map_err(|_| AuthError::Unavailable)?;
    Ok(BASE64_URL.encode(bytes))
}

/// SHA-256 digest for token indexes. Raw opaque tokens stay out
/// of indexes and logs; only digests are stored or compared.
pub(crate) fn token_digest(value: &str) -> [u8; 32] {
    let digest = digest::digest(&digest::SHA256, value.as_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(digest.as_ref());
    out
}

/// Password verifier over the canonical Python scrypt hash. The
/// KDF input is the full `username:password` credential, so every
/// attempt — including a wrong username — runs exactly one KDF
/// with no early exit, and the digest comparison covers both parts.
struct PasswordVerifier {
    salt: [u8; 16],
    digest: [u8; 32],
}

/// Canonical cost profile: log2(N)=14 (N=16384), r=8, p=1.
/// The only profile accepted; anything else refuses at startup.
const SCRYPT_LOG_N: u8 = 14;
const SCRYPT_R: u32 = 8;
const SCRYPT_P: u32 = 1;
const SCRYPT_SALT_LEN: usize = 16;
const SCRYPT_DIGEST_LEN: usize = 32;

impl PasswordVerifier {
    /// Select a configured hash first, else hash a configured
    /// plaintext in memory with a fresh salt and drop it. Both
    /// empty is unavailable; a malformed or noncanonical hash is
    /// invalid.
    fn from_config(hash: &str, plaintext: &str) -> Result<Self, AuthError> {
        if !hash.trim().is_empty() {
            return parse_python_hash(hash.trim());
        }
        if plaintext.is_empty() {
            return Err(AuthError::Unavailable);
        }
        let mut salt = [0u8; SCRYPT_SALT_LEN];
        SystemRandom::new()
            .fill(&mut salt)
            .map_err(|_| AuthError::Unavailable)?;
        Ok(PasswordVerifier {
            salt,
            digest: scrypt_digest(plaintext.as_bytes(), &salt),
        })
    }

    /// Verify one supplied `username:password` credential. Always
    /// runs exactly one KDF, then a constant-time comparison.
    fn verify(&self, supplied: &str) -> bool {
        let candidate = scrypt_digest(supplied.as_bytes(), &self.salt);
        ct_equal(&candidate, &self.digest)
    }
}

/// Parse canonical Python
/// `scrypt$16384$8$1$<standard-base64 16-byte salt>$<standard-base64
/// 32-byte digest>`. Cost, shape, alphabet, and lengths are all
/// exact; anything else refuses.
fn parse_python_hash(hash: &str) -> Result<PasswordVerifier, AuthError> {
    let parts: Vec<&str> = hash.split('$').collect();
    let ["scrypt", cost_n, cost_r, cost_p, salt_b64, digest_b64] = parts.as_slice() else {
        return Err(AuthError::Invalid);
    };
    if *cost_n != "16384" || *cost_r != "8" || *cost_p != "1" {
        return Err(AuthError::Invalid);
    }
    let salt = BASE64_STANDARD
        .decode(salt_b64)
        .map_err(|_| AuthError::Invalid)?;
    let digest = BASE64_STANDARD
        .decode(digest_b64)
        .map_err(|_| AuthError::Invalid)?;
    if salt.len() != SCRYPT_SALT_LEN || digest.len() != SCRYPT_DIGEST_LEN {
        return Err(AuthError::Invalid);
    }
    let mut salt_fixed = [0u8; SCRYPT_SALT_LEN];
    let mut digest_fixed = [0u8; SCRYPT_DIGEST_LEN];
    salt_fixed.copy_from_slice(&salt);
    digest_fixed.copy_from_slice(&digest);
    Ok(PasswordVerifier {
        salt: salt_fixed,
        digest: digest_fixed,
    })
}

/// Canonical scrypt over password and salt. The parameters and
/// output length are fixed, so construction cannot fail.
fn scrypt_digest(password: &[u8], salt: &[u8]) -> [u8; SCRYPT_DIGEST_LEN] {
    let params =
        scrypt::Params::new(SCRYPT_LOG_N, SCRYPT_R, SCRYPT_P).expect("canonical scrypt params");
    let mut out = [0u8; SCRYPT_DIGEST_LEN];
    scrypt::scrypt(password, salt, &params, &mut out).expect("32-byte scrypt output");
    out
}

/// Constant-time equality through ring HMAC verification: the tag
/// of a fixed context under one side verifies only under the
/// identical other side.
fn ct_equal(first: &[u8], second: &[u8]) -> bool {
    const CONTEXT: &[u8] = b"hermes-dashboard-compare-v1";
    let tag = hmac::sign(&hmac::Key::new(hmac::HMAC_SHA256, first), CONTEXT);
    hmac::verify(
        &hmac::Key::new(hmac::HMAC_SHA256, second),
        CONTEXT,
        tag.as_ref(),
    )
    .is_ok()
}

/// Session channel: browser cookie flows and native loopback
/// flows never redeem each other's tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Channel {
    Browser,
    Native,
}

/// Verified login identity. Owned strings; no `Debug` — identity
/// material stays out of logs like any auth record.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct Identity {
    pub user_id: String,
    pub email: String,
    pub display_name: String,
    pub org_id: String,
    pub provider: String,
}

/// One session's tokens and lifetimes. No `Debug`: raw tokens
/// must never leak through logs.
#[derive(Clone)]
pub(crate) struct SessionGrant {
    pub access_token: String,
    pub refresh_token: String,
    pub expires_at: u64,
    pub refresh_expires_at: u64,
    pub family: String,
    pub identity: Identity,
}

/// Immutable session policy. No `Debug`: part of the auth record.
struct SessionPolicy {
    access_ttl_secs: u64,
    refresh_ttl_secs: u64,
}

type Clock = Arc<dyn Fn() -> u64 + Send + Sync>;

/// One login family: current digests plus lifetimes. Raw tokens
/// never rest here — only their digests. No `Debug`.
struct Family {
    identity: Identity,
    channel: Channel,
    access_digest: [u8; 32],
    refresh_digest: [u8; 32],
    access_expires_at: u64,
    refresh_expires_at: u64,
    provider: Option<String>,
}

/// Session ledger: families by random ID, token digests indexed
/// by kind and channel. No `Debug`.
struct Ledger {
    families: std::collections::HashMap<String, Family>,
    by_access: std::collections::HashMap<(Channel, [u8; 32]), String>,
    by_refresh: std::collections::HashMap<(Channel, [u8; 32]), String>,
}

/// Listener session ledger with immutable policy. One mutex owns
/// indexes and transitions. No `Debug`: holds auth records.
pub(crate) struct DashboardAuth {
    policy: SessionPolicy,
    clock: Clock,
    ledger: std::sync::Mutex<Ledger>,
    enabled: bool,
}

fn system_clock() -> Clock {
    Arc::new(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.as_secs())
            .unwrap_or(0)
    })
}

fn clamp_access_ttl(ttl_secs: u64) -> u64 {
    if ttl_secs == 0 {
        return DEFAULT_ACCESS_TTL_SECS;
    }
    ttl_secs.clamp(ACCESS_TTL_MIN_SECS, ACCESS_TTL_MAX_SECS)
}

fn lock_ledger(ledger: &std::sync::Mutex<Ledger>) -> std::sync::MutexGuard<'_, Ledger> {
    ledger.lock().unwrap_or_else(|poison| poison.into_inner())
}

impl DashboardAuth {
    fn new(policy: SessionPolicy, clock: Clock, enabled: bool) -> Self {
        DashboardAuth {
            policy,
            clock,
            ledger: std::sync::Mutex::new(Ledger {
                families: std::collections::HashMap::new(),
                by_access: std::collections::HashMap::new(),
                by_refresh: std::collections::HashMap::new(),
            }),
            enabled,
        }
    }

    /// Auth off: minting is unavailable and nothing verifies.
    /// Startup installs the configured ledger explicitly.
    pub(crate) fn disabled() -> Self {
        Self::new(
            SessionPolicy {
                access_ttl_secs: DEFAULT_ACCESS_TTL_SECS,
                refresh_ttl_secs: BASIC_REFRESH_TTL_SECS,
            },
            system_clock(),
            false,
        )
    }

    /// Mint one session family: fresh random family ID and token
    /// pair. Purges expired families first, then refuses past
    /// capacity without evicting live sessions. An upstream hard
    /// expiry caps both the access and the refresh lifetime.
    pub(crate) fn mint(
        &self,
        identity: Identity,
        channel: Channel,
        hard_expiry: Option<u64>,
    ) -> Result<SessionGrant, AuthError> {
        if !self.enabled {
            return Err(AuthError::Unavailable);
        }
        let now = (self.clock)();
        let mut ledger = lock_ledger(&self.ledger);
        purge_expired(&mut ledger, now);
        if ledger.families.len() >= MAX_FAMILIES {
            return Err(AuthError::Capacity);
        }
        let family = nonce()?;
        let access_token = nonce()?;
        let refresh_token = nonce()?;
        let expires_at = cap(hard_expiry, now.saturating_add(self.policy.access_ttl_secs));
        let refresh_expires_at = cap(
            hard_expiry,
            now.saturating_add(self.policy.refresh_ttl_secs),
        );
        ledger
            .by_access
            .insert((channel, token_digest(&access_token)), family.clone());
        ledger
            .by_refresh
            .insert((channel, token_digest(&refresh_token)), family.clone());
        ledger.families.insert(
            family.clone(),
            Family {
                identity: identity.clone(),
                channel,
                access_digest: token_digest(&access_token),
                refresh_digest: token_digest(&refresh_token),
                access_expires_at: expires_at,
                refresh_expires_at,
                provider: None,
            },
        );
        Ok(SessionGrant {
            access_token,
            refresh_token,
            expires_at,
            refresh_expires_at,
            family,
            identity,
        })
    }

    /// Verify a live access token on its own channel. Returns an
    /// identity view with both token fields empty. Unknown
    /// tokens, channel mismatches, and expired sessions yield
    /// `None` without mutating the ledger.
    pub(crate) fn verify(&self, token: &str, channel: Channel) -> Option<SessionGrant> {
        let now = (self.clock)();
        let ledger = lock_ledger(&self.ledger);
        let family_id = ledger.by_access.get(&(channel, token_digest(token)))?;
        let family = ledger.families.get(family_id)?;
        if family.channel != channel
            || family.access_expires_at <= now
            || family.refresh_expires_at <= now
        {
            return None;
        }
        Some(SessionGrant {
            access_token: String::new(),
            refresh_token: String::new(),
            expires_at: family.access_expires_at,
            refresh_expires_at: family.refresh_expires_at,
            family: family_id.clone(),
            identity: family.identity.clone(),
        })
    }

    /// Rotate one live refresh token on its own channel into a
    /// fresh pair, atomically invalidating the prior tokens. The
    /// family lifetime never extends. The access token may
    /// already be expired; the refresh must be live.
    pub(crate) fn rotate(
        &self,
        token: &str,
        channel: Channel,
        provider: Option<&str>,
    ) -> Result<SessionGrant, AuthError> {
        if !self.enabled {
            return Err(AuthError::Unavailable);
        }
        let now = (self.clock)();
        let mut ledger = lock_ledger(&self.ledger);
        let family_id = ledger
            .by_refresh
            .get(&(channel, token_digest(token)))
            .cloned()
            .ok_or(AuthError::Invalid)?;
        let family = ledger
            .families
            .get(&family_id)
            .filter(|family| family.channel == channel)
            .ok_or(AuthError::Invalid)?;
        if family.refresh_expires_at <= now {
            return Err(AuthError::Expired);
        }
        let access_token = nonce()?;
        let refresh_token = nonce()?;
        let old_access = family.access_digest;
        let old_refresh = family.refresh_digest;
        let refresh_expires_at = family.refresh_expires_at;
        let identity = family.identity.clone();
        let expires_at = refresh_expires_at.min(now.saturating_add(self.policy.access_ttl_secs));
        ledger.by_access.remove(&(channel, old_access));
        ledger.by_refresh.remove(&(channel, old_refresh));
        ledger
            .by_access
            .insert((channel, token_digest(&access_token)), family_id.clone());
        ledger
            .by_refresh
            .insert((channel, token_digest(&refresh_token)), family_id.clone());
        let family = ledger.families.get_mut(&family_id).expect("family held");
        family.access_digest = token_digest(&access_token);
        family.refresh_digest = token_digest(&refresh_token);
        family.access_expires_at = expires_at;
        family.provider = provider.map(str::to_owned);
        Ok(SessionGrant {
            access_token,
            refresh_token,
            expires_at,
            refresh_expires_at,
            family: family_id,
            identity,
        })
    }

    /// Drop the family behind either presented token on its
    /// channel. Unknown tokens are a no-op.
    pub(crate) fn revoke(&self, access: Option<&str>, refresh: Option<&str>, channel: Channel) {
        let mut ledger = lock_ledger(&self.ledger);
        let family_id = access
            .and_then(|token| ledger.by_access.get(&(channel, token_digest(token))))
            .or_else(|| {
                refresh.and_then(|token| ledger.by_refresh.get(&(channel, token_digest(token))))
            })
            .cloned();
        if let Some(family_id) = family_id {
            drop_family(&mut ledger, &family_id);
        }
    }

    /// Whether the family exists with a live refresh.
    pub(crate) fn family_active(&self, id: &str) -> bool {
        let now = (self.clock)();
        lock_ledger(&self.ledger)
            .families
            .get(id)
            .is_some_and(|family| family.refresh_expires_at > now)
    }
}

fn cap(hard_expiry: Option<u64>, computed: u64) -> u64 {
    hard_expiry.map_or(computed, |hard| hard.min(computed))
}

/// Drop families whose refresh lifetime passed, with both
/// indexes. Access-only expiry never purges: the refresh stays
/// redeemable until the family ends.
fn purge_expired(ledger: &mut Ledger, now: u64) {
    let dead: Vec<String> = ledger
        .families
        .iter()
        .filter(|(_, family)| family.refresh_expires_at <= now)
        .map(|(id, _)| id.clone())
        .collect();
    for id in dead {
        drop_family(ledger, &id);
    }
}

fn drop_family(ledger: &mut Ledger, family_id: &str) {
    if let Some(family) = ledger.families.remove(family_id) {
        ledger
            .by_access
            .remove(&(family.channel, family.access_digest));
        ledger
            .by_refresh
            .remove(&(family.channel, family.refresh_digest));
    }
}

#[cfg(test)]
impl DashboardAuth {
    pub(crate) fn for_tests(
        now: Arc<std::sync::atomic::AtomicU64>,
        access_ttl_secs: u64,
        refresh_ttl_secs: u64,
    ) -> Self {
        let clock: Clock = Arc::new(move || now.load(std::sync::atomic::Ordering::SeqCst));
        Self::new(
            SessionPolicy {
                access_ttl_secs: clamp_access_ttl(access_ttl_secs),
                refresh_ttl_secs,
            },
            clock,
            true,
        )
    }
}

/// Default access-token lifetime, seconds.
const DEFAULT_ACCESS_TTL_SECS: u64 = 43200;
/// Configured access lifetimes clamp into this range.
const ACCESS_TTL_MIN_SECS: u64 = 60;
const ACCESS_TTL_MAX_SECS: u64 = 43200;
/// Basic refresh-family lifetime from initial sign-in (30 days).
const BASIC_REFRESH_TTL_SECS: u64 = 2592000;
/// Live families before mint reports capacity.
const MAX_FAMILIES: usize = 256;

#[cfg(test)]
mod tests {
    use super::*;

    /// Python `hashlib.scrypt` vector for `alice:correct-horse`,
    /// salt `0123456789abcdef`, N=16384 r=8 p=1, 32-byte digest.
    const PYTHON_HASH: &str =
        "scrypt$16384$8$1$MDEyMzQ1Njc4OWFiY2RlZg==$gB6M/DWZ4jeym9h08lHPz8kUnyFXSWg7Az9oYuBmdwg=";

    #[test]
    fn basic_password_accepts_python_scrypt() {
        let verifier =
            PasswordVerifier::from_config(PYTHON_HASH, "").expect("canonical hash parses");
        assert!(verifier.verify("alice:correct-horse"));
        assert!(!verifier.verify("alice:wrong-password"));
        assert!(!verifier.verify("mallory:correct-horse"));
        assert!(!verifier.verify(""));

        // Noncanonical cost profiles refuse at startup, high or low.
        for hash in [
            "scrypt$32768$8$1$MDEyMzQ1Njc4OWFiY2RlZg==$gB6M/DWZ4jeym9h08lHPz8kUnyFXSWg7Az9oYuBmdwg=",
            "scrypt$8192$8$1$MDEyMzQ1Njc4OWFiY2RlZg==$gB6M/DWZ4jeym9h08lHPz8kUnyFXSWg7Az9oYuBmdwg=",
            "scrypt$16384$16$1$MDEyMzQ1Njc4OWFiY2RlZg==$gB6M/DWZ4jeym9h08lHPz8kUnyFXSWg7Az9oYuBmdwg=",
        ] {
            assert!(
                matches!(
                    PasswordVerifier::from_config(hash, ""),
                    Err(AuthError::Invalid)
                ),
                "cost {hash}"
            );
        }

        // Malformed digests refuse.
        for hash in [
            "scrypt$16384$8$1",
            "scrypt$abc$8$1$MDEyMzQ1Njc4OWFiY2RlZg==$gB6M/DWZ4jeym9h08lHPz8kUnyFXSWg7Az9oYuBmdwg=",
            "scrypt$16384$8$1$!!!not-base64!!!$gB6M/DWZ4jeym9h08lHPz8kUnyFXSWg7Az9oYuBmdwg=",
            "scrypt$16384$8$1$MDEyMw==$gB6M/DWZ4jeym9h08lHPz8kUnyFXSWg7Az9oYuBmdwg=",
            "scrypt$16384$8$1$MDEyMzQ1Njc4OWFiY2RlZg==$Zg==",
            "md5$anything",
            "scrypt$16384$8$1$MDEyMzQ1Njc4OWFiY2RlZg==$gB6M/DWZ4jeym9h08lHPz8kUnyFXSWg7Az9oYuBmdwg=$extra",
        ] {
            assert!(
                matches!(
                    PasswordVerifier::from_config(hash, ""),
                    Err(AuthError::Invalid)
                ),
                "malformed {hash:?}"
            );
        }

        // Plaintext selection salts and hashes in memory.
        let verifier =
            PasswordVerifier::from_config("", "bob:hunter2").expect("plaintext selected");
        assert!(verifier.verify("bob:hunter2"));
        assert!(!verifier.verify("bob:hunter3"));
        assert!(!verifier.verify("alice:hunter2"));

        // Nothing configured is unavailable, not a blank login.
        assert!(matches!(
            PasswordVerifier::from_config("", ""),
            Err(AuthError::Unavailable)
        ));
    }

    #[test]
    fn dashboard_nonce_is_urlsafe() {
        for _ in 0..8 {
            let nonce = nonce().expect("nonce");
            assert_eq!(nonce.len(), 43);
            assert!(
                nonce
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_'),
                "urlsafe {nonce}"
            );
        }
        assert_ne!(nonce().expect("a"), nonce().expect("b"));
    }

    #[test]
    fn dashboard_token_digest_is_sha256() {
        assert_eq!(
            token_digest("abc")
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_ne!(token_digest("a"), token_digest("b"));
    }

    fn test_identity(user: &str) -> Identity {
        Identity {
            user_id: user.to_owned(),
            email: format!("{user}@example.com"),
            display_name: user.to_owned(),
            org_id: String::new(),
            provider: "basic".to_owned(),
        }
    }

    fn test_auth(now: Arc<std::sync::atomic::AtomicU64>) -> DashboardAuth {
        DashboardAuth::for_tests(now, 3600, 2592000)
    }

    fn test_auth_user(auth: &DashboardAuth, index: usize) {
        auth.mint(test_identity(&format!("u{index}")), Channel::Browser, None)
            .expect("fill");
    }

    #[test]
    fn dashboard_session_separates_browser_native_and_replay() {
        let now = Arc::new(std::sync::atomic::AtomicU64::new(1_700_000_000));
        let auth = test_auth(Arc::clone(&now));

        // Browser mint verifies on its own channel only.
        let browser = auth
            .mint(test_identity("u1"), Channel::Browser, None)
            .expect("mint browser");
        assert_eq!(browser.expires_at, 1_700_000_000 + 3600);
        assert_eq!(browser.refresh_expires_at, 1_700_000_000 + 2592000);
        let view = auth
            .verify(&browser.access_token, Channel::Browser)
            .expect("verify browser");
        assert!(view.access_token.is_empty() && view.refresh_token.is_empty());
        assert_eq!(view.family, browser.family);
        assert_eq!(view.identity.user_id, "u1");
        assert_eq!(view.identity.email, "u1@example.com");
        assert_eq!(view.identity.display_name, "u1");
        assert!(view.identity.org_id.is_empty());
        assert_eq!(view.identity.provider, "basic");
        assert!(
            auth.verify(&browser.access_token, Channel::Native)
                .is_none()
        );

        // Native refresh rotates once; the old pair is dead.
        let native = auth
            .mint(test_identity("u1"), Channel::Native, None)
            .expect("mint native");
        let rotated = auth
            .rotate(&native.refresh_token, Channel::Native, None)
            .expect("rotate");
        assert_eq!(rotated.family, native.family);
        assert_ne!(rotated.access_token, native.access_token);
        assert_ne!(rotated.refresh_token, native.refresh_token);
        assert!(auth.verify(&native.access_token, Channel::Native).is_none());
        assert!(matches!(
            auth.rotate(&native.refresh_token, Channel::Native, None),
            Err(AuthError::Invalid)
        ));
        assert!(
            auth.verify(&rotated.access_token, Channel::Native)
                .is_some()
        );

        // A browser refresh cannot be redeemed as native.
        assert!(matches!(
            auth.rotate(&browser.refresh_token, Channel::Native, None),
            Err(AuthError::Invalid)
        ));

        // Logout drops the family.
        auth.revoke(Some(&browser.access_token), None, Channel::Browser);
        assert!(!auth.family_active(&browser.family));
        assert!(
            auth.verify(&browser.access_token, Channel::Browser)
                .is_none()
        );
        assert!(
            auth.rotate(&browser.refresh_token, Channel::Browser, None)
                .is_err()
        );
    }

    #[test]
    fn dashboard_session_bounds_expiry_and_capacity() {
        use std::sync::atomic::Ordering;

        let now = Arc::new(std::sync::atomic::AtomicU64::new(1_700_000_000));
        let auth = test_auth(Arc::clone(&now));
        let grant = auth
            .mint(test_identity("u1"), Channel::Browser, None)
            .expect("mint");

        // Past access expiry the token stops verifying, but the
        // live refresh still rotates.
        now.store(1_700_000_000 + 3601, Ordering::SeqCst);
        assert!(auth.verify(&grant.access_token, Channel::Browser).is_none());
        let rotated = auth
            .rotate(&grant.refresh_token, Channel::Browser, None)
            .expect("rotate on live refresh");
        assert!(
            auth.verify(&rotated.access_token, Channel::Browser)
                .is_some()
        );

        // Past family expiry rotation reports expiry and the
        // family dies.
        now.store(1_700_000_000 + 2592001, Ordering::SeqCst);
        assert!(matches!(
            auth.rotate(&rotated.refresh_token, Channel::Browser, None),
            Err(AuthError::Expired)
        ));
        assert!(!auth.family_active(&grant.family));

        // 256 live families fill the ledger; the next mint waits
        // for expiry to purge.
        now.store(2_000_000_000, Ordering::SeqCst);
        for index in 0..256 {
            test_auth_user(&auth, index);
        }
        assert!(matches!(
            auth.mint(test_identity("overflow"), Channel::Browser, None),
            Err(AuthError::Capacity)
        ));
        now.store(2_000_000_000 + 2592001, Ordering::SeqCst);
        auth.mint(test_identity("after-purge"), Channel::Browser, None)
            .expect("purge frees capacity");
    }
}
