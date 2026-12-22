//! Dashboard password verification and opaque credential
//! primitives (06-D1): Python-format scrypt verifier, fail-closed
//! nonces, token digests, and the shared [`AuthError`].

// Sessions and routes that use these primitives land in D2+;
// until then the module is exercised by its tests.
#![allow(dead_code)]

use std::net::IpAddr;
use std::sync::Arc;

use crate::dashboard_auth_oidc::{Endpoints, LoginProof, UpstreamGrant};
use crate::dashboard_auth_routes::native::NativeBroker;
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

/// S256 PKCE challenge: SHA-256 over the verifier, unpadded
/// base64url like every D1 nonce.
pub(crate) fn pkce_challenge(verifier: &str) -> String {
    let digest = ring::digest::digest(&ring::digest::SHA256, verifier.as_bytes());
    BASE64_URL.encode(digest.as_ref())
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
#[derive(Clone)]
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
pub(crate) fn ct_equal(first: &[u8], second: &[u8]) -> bool {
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

pub(crate) type Clock = Arc<dyn Fn() -> u64 + Send + Sync>;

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
    /// Upstream IdP grant for provider-backed renewal.
    upstream: Option<UpstreamGrant>,
}

/// Session ledger: families by random ID, token digests indexed
/// by kind and channel, plus recently renewed refresh digests so
/// concurrent waiters share one renewal. The renewal commit and
/// the recent insert land under one lock hold, so a waiter never
/// sees a committed rotation without its linger entry. Live
/// dashboard sockets also hold `watch` receivers off
/// `family_watchers` (one channel per family, `true` = live);
/// `drop_family` flips the channel to `false` under this same
/// lock, so a socket either subscribes to a live family or is
/// refused — never silently orphaned. No `Debug`.
struct Ledger {
    families: std::collections::HashMap<String, Family>,
    by_access: std::collections::HashMap<(Channel, [u8; 32]), String>,
    by_refresh: std::collections::HashMap<(Channel, [u8; 32]), String>,
    recent: std::collections::HashMap<(Channel, [u8; 32]), (SessionGrant, std::time::Instant)>,
    family_watchers: std::collections::HashMap<String, tokio::sync::watch::Sender<bool>>,
}

/// One renewal outcome, shared with every waiter on the flight.
type RenewOutcome = Result<SessionGrant, AuthError>;

/// One in-flight renewal: the presented refresh digest plus the
/// worker's once-set outcome. Waiters join the pending outcome;
/// a waiter that finds a completed outcome follows the linger
/// rules instead. No `Debug`: holds live session grants.
struct RenewFlight {
    ready: tokio::sync::Notify,
    outcome: std::sync::Mutex<Option<RenewOutcome>>,
    digest: (Channel, [u8; 32]),
}

/// Read one flight's outcome without waiting.
fn flight_outcome(flight: &RenewFlight) -> Option<RenewOutcome> {
    flight
        .outcome
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .clone()
}

/// Await one flight's outcome. The notified future registers
/// before the outcome check, so no completion is ever missed.
async fn join_flight(flight: &RenewFlight) -> RenewOutcome {
    loop {
        let wait = flight.ready.notified();
        if let Some(outcome) = flight_outcome(flight) {
            return outcome;
        }
        wait.await;
    }
}

/// In-flight renewals by family ID. The worker retires its
/// flight when it completes, so entries are almost always
/// pending; a waiter that finds a completed entry replaces it.
type RenewFlights = std::collections::HashMap<String, std::sync::Arc<RenewFlight>>;

/// Family state snapshotted for one renewal attempt. The leader
/// re-resolves before exchanging and verifies again at commit.
/// No `Debug`.
struct RenewSnapshot {
    family: String,
    identity: Identity,
    provider: Option<String>,
    grant: Option<UpstreamGrant>,
}

/// Owned inputs for one renewal leader. No `Debug`.
struct RenewLead<E> {
    snapshot: RenewSnapshot,
    channel: Channel,
    digest: [u8; 32],
    token: String,
    provider: Option<String>,
    exchanger: E,
    flight: std::sync::Arc<RenewFlight>,
}

/// Owned inputs for one provider renewal worker: an `Arc` to the
/// session store plus everything the exchange and commit need.
/// The spawned worker outlives waiter cancellation. No `Debug`.
struct RenewWorker {
    ledger: std::sync::Arc<std::sync::Mutex<Ledger>>,
    flights: std::sync::Arc<std::sync::Mutex<RenewFlights>>,
    clock: Clock,
    access_ttl: u64,
    cfg: OAuthSettings,
    grant: UpstreamGrant,
    family: String,
    expected: Identity,
    presented: (Channel, [u8; 32]),
    flight: std::sync::Arc<RenewFlight>,
}

impl RenewWorker {
    /// Exchange then commit. No lock is ever held over HTTP.
    async fn run<E>(self, exchanger: E)
    where
        E: GrantExchanger + Send + 'static,
    {
        // Re-resolve under the presented digest: a concurrent
        // commit or logout aborts before any exchange.
        enum Gate {
            Live,
            Expired,
            Gone,
        }
        let gate = {
            let ledger = lock_ledger(&self.ledger);
            match ledger.by_refresh.get(&self.presented) {
                Some(family_id) if *family_id == self.family => {
                    match ledger.families.get(&self.family) {
                        Some(family)
                            if family.refresh_expires_at > (self.clock)()
                                && same_subject(&family.identity, &self.expected) =>
                        {
                            Gate::Live
                        }
                        Some(family) if family.refresh_expires_at <= (self.clock)() => {
                            Gate::Expired
                        }
                        _ => Gate::Gone,
                    }
                }
                _ => Gate::Gone,
            }
        };
        match gate {
            Gate::Gone => {
                self.finish(Err(AuthError::Invalid));
                return;
            }
            Gate::Expired => {
                self.finish(Err(AuthError::Expired));
                return;
            }
            Gate::Live => {}
        }
        let exchanged = exchanger.refresh(&self.cfg, &self.grant).await;
        let (identity, expiry, fresh) = match exchanged {
            Ok(proof) => proof,
            Err(AuthError::Expired) => {
                // The IdP rejected the grant: expire the family.
                drop_family(&mut lock_ledger(&self.ledger), &self.family);
                self.finish(Err(AuthError::Expired));
                return;
            }
            Err(other) => {
                // Throttles, outages, and malformed answers keep
                // the family for a later retry.
                self.finish(Err(other));
                return;
            }
        };
        let access_token = match nonce() {
            Ok(token) => token,
            Err(error) => {
                self.finish(Err(error));
                return;
            }
        };
        let refresh_token = match nonce() {
            Ok(token) => token,
            Err(error) => {
                self.finish(Err(error));
                return;
            }
        };
        // Commit: the presented refresh must still win the
        // family, with the same subject and provider. A logout
        // or a changed subject discards the new grant instead.
        let outcome = {
            let mut ledger = lock_ledger(&self.ledger);
            let now = (self.clock)();
            let live = ledger
                .by_refresh
                .get(&self.presented)
                .is_some_and(|id| *id == self.family);
            let matched = ledger
                .families
                .get(&self.family)
                .is_some_and(|family| same_subject(&family.identity, &identity));
            if !live {
                Err(AuthError::Invalid)
            } else if !matched {
                drop_family(&mut ledger, &self.family);
                Err(AuthError::Invalid)
            } else {
                let (channel, _) = self.presented;
                let (old_access, old_refresh, old_max) = {
                    let family = ledger.families.get(&self.family).expect("family checked");
                    (
                        family.access_digest,
                        family.refresh_digest,
                        family.refresh_expires_at,
                    )
                };
                let refresh_expires_at = old_max.min(now.saturating_add(refresh_window(&identity)));
                let expires_at = expiry
                    .min(now.saturating_add(self.access_ttl))
                    .min(refresh_expires_at);
                ledger.by_access.remove(&(channel, old_access));
                ledger.by_refresh.remove(&(channel, old_refresh));
                ledger
                    .by_access
                    .insert((channel, token_digest(&access_token)), self.family.clone());
                ledger
                    .by_refresh
                    .insert((channel, token_digest(&refresh_token)), self.family.clone());
                {
                    let family = ledger
                        .families
                        .get_mut(&self.family)
                        .expect("family checked");
                    family.access_digest = token_digest(&access_token);
                    family.refresh_digest = token_digest(&refresh_token);
                    family.access_expires_at = expires_at;
                    family.refresh_expires_at = refresh_expires_at;
                    family.provider = Some(identity.provider.clone());
                    family.upstream = Some(fresh);
                }
                let grant = SessionGrant {
                    access_token,
                    refresh_token,
                    expires_at,
                    refresh_expires_at,
                    family: self.family.clone(),
                    identity: ledger
                        .families
                        .get(&self.family)
                        .expect("family checked")
                        .identity
                        .clone(),
                };
                if channel == Channel::Browser {
                    insert_recent(&mut ledger, self.presented, &grant);
                }
                Ok(grant)
            }
        };
        self.finish(outcome);
    }

    /// Publish the worker's outcome and retire the flight.
    fn finish(self, outcome: RenewOutcome) {
        publish_renewal(&self.flight, &self.flights, &self.family, outcome);
    }
}

/// Publish one renewal outcome to its waiters and retire the
/// flight. The linger entry (if any) was recorded under the
/// ledger lock before this runs.
fn publish_renewal(
    flight: &RenewFlight,
    flights: &std::sync::Mutex<RenewFlights>,
    family: &str,
    outcome: RenewOutcome,
) {
    {
        let mut slot = flight
            .outcome
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if slot.is_none() {
            *slot = Some(outcome);
        }
    }
    flight.ready.notify_waiters();
    flights
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .remove(family);
}

/// Claim outcome for one family: lead a fresh flight, or join
/// the one already there.
enum FlightClaim {
    Lead(std::sync::Arc<RenewFlight>),
    Joined(std::sync::Arc<RenewFlight>),
}

/// Claim one family's flight, inserting when absent. Sync-only:
/// no lock held here can ever cross an await.
fn claim_flight(
    flights: &std::sync::Mutex<RenewFlights>,
    family: &str,
    channel: Channel,
    digest: [u8; 32],
) -> FlightClaim {
    let mut flights = flights.lock().unwrap_or_else(|poison| poison.into_inner());
    if let Some(flight) = flights.get(family).cloned() {
        return FlightClaim::Joined(flight);
    }
    let flight = std::sync::Arc::new(RenewFlight {
        ready: tokio::sync::Notify::new(),
        outcome: std::sync::Mutex::new(None),
        digest: (channel, digest),
    });
    flights.insert(family.to_owned(), flight.clone());
    FlightClaim::Lead(flight)
}

/// Replace one completed flight with a fresh one, but only when
/// it is still the family's current entry. `None` lost a
/// replace race: the caller joins the winner instead.
fn replace_flight(
    flights: &std::sync::Mutex<RenewFlights>,
    family: &str,
    channel: Channel,
    digest: [u8; 32],
    current: &std::sync::Arc<RenewFlight>,
) -> Option<std::sync::Arc<RenewFlight>> {
    let mut flights = flights.lock().unwrap_or_else(|poison| poison.into_inner());
    match flights.get(family) {
        Some(entry) if std::sync::Arc::ptr_eq(entry, current) => {
            let fresh = std::sync::Arc::new(RenewFlight {
                ready: tokio::sync::Notify::new(),
                outcome: std::sync::Mutex::new(None),
                digest: (channel, digest),
            });
            flights.insert(family.to_owned(), fresh.clone());
            Some(fresh)
        }
        _ => None,
    }
}

/// Boxed grant-exchange future. The `Send` bound lets the
/// renewal worker spawn across threads.
type RefreshFuture<'a> = std::pin::Pin<
    Box<
        dyn std::future::Future<Output = Result<(Identity, u64, UpstreamGrant), AuthError>>
            + Send
            + 'a,
    >,
>;

/// Provider grant exchange: production runs D7c's `refresh_oauth`
/// over HTTPS; tests inject a fake proof.
pub(crate) trait GrantExchanger: Send + Sync {
    fn refresh<'a>(&'a self, cfg: &'a OAuthSettings, grant: &'a UpstreamGrant)
    -> RefreshFuture<'a>;
}

/// Production grant exchange over the real IdP transport.
struct IdpRefresher;

impl GrantExchanger for IdpRefresher {
    fn refresh<'a>(
        &'a self,
        cfg: &'a OAuthSettings,
        grant: &'a UpstreamGrant,
    ) -> RefreshFuture<'a> {
        Box::pin(async move { crate::dashboard_auth_oidc::refresh_oauth(cfg, grant).await })
    }
}

/// Configured basic login: expected username plus verifier. The
/// verifier's KDF input is the combined `username:password`
/// credential. No `Debug`.
struct BasicSettings {
    username: String,
    verifier: PasswordVerifier,
}

/// One pending browser OAuth round trip: server-side PKCE and
/// OIDC state keyed by the cookie handle. No `Debug`: holds
/// verifiers and internal URLs.
pub(crate) struct OAuthPending {
    pub(crate) state: String,
    pub(crate) verifier: String,
    pub(crate) nonce: String,
    pub(crate) provider: String,
    pub(crate) next: String,
    pub(crate) callback_url: String,
    pub(crate) endpoints: Endpoints,
    /// Native-loopback handle for the D8b handoff: the callback
    /// completes it to a loopback code instead of a session.
    pub(crate) native: Option<String>,
    expires_at: u64,
}

/// Window-handoff binding: the browser session family that minted
/// the ticket, or the loopback credential digest it was minted
/// under. No `Debug`: auth material.
#[derive(Clone, PartialEq, Eq)]
pub(crate) enum WindowBinding {
    Family(String),
    Credential([u8; 32]),
}

/// One redemption attempt's outcome. Only `Accepted` consumes
/// the ticket; every other outcome leaves the store untouched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WindowRedeem {
    Accepted,
    WrongOrigin,
    Rejected,
}

/// One outstanding window ticket: the bound origin plus the
/// owner binding. No `Debug`: auth material.
struct WindowEntry {
    origin: String,
    binding: WindowBinding,
    issued_at: u64,
    expires_at: u64,
}

/// Per-listener window-ticket store: digest-indexed one-use
/// handoff grants sharing the listener clock. No `Debug`.
pub(crate) struct WindowTickets {
    clock: Clock,
    entries: std::sync::Mutex<std::collections::HashMap<[u8; 32], WindowEntry>>,
}

impl WindowTickets {
    /// New store sharing its listener's clock.
    pub(crate) fn new(clock: Clock) -> Self {
        WindowTickets {
            clock,
            entries: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    /// Issue one ticket bound to `origin` plus `binding`. Prunes
    /// expired rows first, then evicts the oldest live row past
    /// the cap. `None` only when the platform RNG fails (fail
    /// closed, never a panic: `nonce` exists to avoid them).
    pub(crate) fn issue(&self, origin: String, binding: WindowBinding) -> Option<String> {
        let now = (self.clock)();
        let mut entries = self
            .entries
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        entries.retain(|_, entry| entry.expires_at > now);
        if entries.len() >= WINDOW_TICKET_CAP {
            let oldest = entries
                .iter()
                .min_by_key(|(_, entry)| entry.issued_at)
                .map(|(digest, _)| *digest);
            if let Some(oldest) = oldest {
                entries.remove(&oldest);
            }
        }
        let ticket = nonce().ok()?;
        entries.insert(
            token_digest(&ticket),
            WindowEntry {
                origin,
                binding,
                issued_at: now,
                expires_at: now.saturating_add(WINDOW_TICKET_TTL_SECS),
            },
        );
        Some(ticket)
    }

    /// Validate-then-remove: unknown, expired, wrong-origin, and
    /// wrong-binding tickets all refuse WITHOUT consuming; only a
    /// fully valid ticket pops. Family-bound tickets additionally
    /// need a live family through `family_live` (logout and revoke
    /// invalidate the family's remaining tickets). Origin equality
    /// is the webapp module's normalized compare, mirroring the
    /// existing routes-module dependency for the native broker.
    pub(crate) fn redeem(
        &self,
        ticket: &str,
        presented_origin: &str,
        presented: &WindowBinding,
        family_live: &dyn Fn(&str) -> bool,
    ) -> WindowRedeem {
        let now = (self.clock)();
        let mut entries = self
            .entries
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let digest = token_digest(ticket);
        {
            let Some(entry) = entries.get(&digest) else {
                return WindowRedeem::Rejected;
            };
            if entry.expires_at <= now {
                return WindowRedeem::Rejected;
            }
            if !crate::dashboard_auth_routes::webapp::origins_match(&entry.origin, presented_origin)
            {
                return WindowRedeem::WrongOrigin;
            }
            let bound_ok = match (&entry.binding, presented) {
                (WindowBinding::Family(bound), WindowBinding::Family(got)) => {
                    bound == got && family_live(bound)
                }
                (WindowBinding::Credential(bound), WindowBinding::Credential(got)) => {
                    ct_equal(bound, got)
                }
                _ => false,
            };
            if !bound_ok {
                return WindowRedeem::Rejected;
            }
        }
        entries.remove(&digest);
        WindowRedeem::Accepted
    }

    /// Outstanding rows, tests only.
    #[cfg(test)]
    pub(crate) fn len_for_tests(&self) -> usize {
        self.entries
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .len()
    }
}

impl OAuthPending {
    /// New row; `insert_oauth_pending` stamps the 600 s expiry.
    pub(crate) fn new(
        state: String,
        verifier: String,
        nonce: String,
        provider: String,
        next: String,
        callback_url: String,
        endpoints: Endpoints,
    ) -> Self {
        OAuthPending {
            state,
            verifier,
            nonce,
            provider,
            next,
            callback_url,
            endpoints,
            native: None,
            expires_at: 0,
        }
    }
}

/// Listener session ledger with immutable policy. One mutex owns
/// indexes and transitions. No `Debug`: holds auth records.
pub(crate) struct DashboardAuth {
    policy: SessionPolicy,
    clock: Clock,
    ledger: std::sync::Arc<std::sync::Mutex<Ledger>>,
    flights: std::sync::Arc<std::sync::Mutex<RenewFlights>>,
    oauth_pending: std::sync::Mutex<std::collections::HashMap<String, OAuthPending>>,
    native: NativeBroker,
    window_tickets: WindowTickets,
    enabled: bool,
    basic: Option<BasicSettings>,
    session_token_digest: Option<[u8; 32]>,
    oauth: Option<OAuthSettings>,
    origin: Option<reqwest::Url>,
    password_limits:
        std::sync::Mutex<std::collections::HashMap<IpAddr, std::collections::VecDeque<u64>>>,
    kdf_permits: Arc<tokio::sync::Semaphore>,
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

/// Same login subject: user ID plus provider.
fn same_subject(first: &Identity, second: &Identity) -> bool {
    first.user_id == second.user_id && first.provider == second.provider
}

/// Whether this identity belongs to an interactive OAuth
/// provider. The marker is set at mint and never mutates, so it
/// routes renewals even after local rotations.
fn is_oauth_identity(identity: &Identity) -> bool {
    matches!(identity.provider.as_str(), "nous" | "self-hosted")
}

/// Local refresh handle bound for one identity's provider.
fn refresh_window(identity: &Identity) -> u64 {
    if identity.provider == "nous" {
        NOUS_REFRESH_WINDOW_SECS
    } else {
        HOSTED_REFRESH_WINDOW_SECS
    }
}

/// Record a fresh renewal under its consumed refresh digest,
/// sweeping linger entries past the window first.
fn insert_recent(ledger: &mut Ledger, consumed: (Channel, [u8; 32]), grant: &SessionGrant) {
    ledger
        .recent
        .retain(|_, (_, at)| at.elapsed().as_secs() < RENEW_LINGER_SECS);
    ledger
        .recent
        .insert(consumed, (grant.clone(), std::time::Instant::now()));
}

/// Linger fallback for a refresh that resolves to no family:
/// browser waiters inside the window share the identical grant,
/// everyone else refuses.
fn linger_or_invalid(
    ledger: &Ledger,
    channel: Channel,
    digest: [u8; 32],
) -> Result<SessionGrant, AuthError> {
    if channel != Channel::Browser {
        return Err(AuthError::Invalid);
    }
    ledger
        .recent
        .get(&(channel, digest))
        .filter(|(_, at)| at.elapsed().as_secs() < RENEW_LINGER_SECS)
        .map(|(grant, _)| grant.clone())
        .ok_or(AuthError::Invalid)
}

/// Local rotation under an already-held ledger lock: the old
/// `rotate` body, shared by `rotate` and the renewal leader so
/// the leader can record its linger entry atomically.
fn rotate_inner(
    ledger: &mut Ledger,
    access_ttl_secs: u64,
    now: u64,
    token: &str,
    channel: Channel,
    provider: Option<&str>,
) -> Result<SessionGrant, AuthError> {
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
    let expires_at = refresh_expires_at.min(now.saturating_add(access_ttl_secs));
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

impl DashboardAuth {
    fn new(policy: SessionPolicy, clock: Clock, enabled: bool) -> Self {
        DashboardAuth {
            policy,
            clock: clock.clone(),
            ledger: std::sync::Arc::new(std::sync::Mutex::new(Ledger {
                families: std::collections::HashMap::new(),
                by_access: std::collections::HashMap::new(),
                by_refresh: std::collections::HashMap::new(),
                recent: std::collections::HashMap::new(),
                family_watchers: std::collections::HashMap::new(),
            })),
            flights: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            oauth_pending: std::sync::Mutex::new(std::collections::HashMap::new()),
            native: NativeBroker::new(clock.clone()),
            window_tickets: WindowTickets::new(clock),
            enabled,
            basic: None,
            session_token_digest: None,
            oauth: None,
            origin: None,
            password_limits: std::sync::Mutex::new(std::collections::HashMap::new()),
            kdf_permits: Arc::new(tokio::sync::Semaphore::new(KDF_PERMITS)),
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
                upstream: None,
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
        rotate_inner(
            &mut ledger,
            self.policy.access_ttl_secs,
            now,
            token,
            channel,
            provider,
        )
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

    /// Subscribe a live dashboard socket to one family's
    /// lifetime: `None` unless the family exists with a live
    /// refresh (the same liveness predicate as
    /// [`Self::family_active`]). The check and the subscription
    /// land under the one ledger lock, so revocation
    /// ([`drop_family`]) can neither slip between them nor
    /// strand a new receiver: a family dropped first refuses
    /// here, and a subscribed receiver always observes the
    /// drop. Concurrent sockets on one family share its
    /// channel; a receiverless (stale) sender is replaced with
    /// a fresh channel. Rotation never touches the channel, so
    /// live families keep their watchers across rotation.
    pub(crate) fn subscribe_family(&self, id: &str) -> Option<tokio::sync::watch::Receiver<bool>> {
        let mut ledger = lock_ledger(&self.ledger);
        let now = (self.clock)();
        if !ledger
            .families
            .get(id)
            .is_some_and(|family| family.refresh_expires_at > now)
        {
            return None;
        }
        if ledger
            .family_watchers
            .get(id)
            .is_none_or(|sender| sender.is_closed())
        {
            let (sender, _) = tokio::sync::watch::channel(true);
            ledger.family_watchers.insert(id.to_owned(), sender);
        }
        ledger
            .family_watchers
            .get(id)
            .map(|sender| sender.subscribe())
    }

    /// Drop one family by ID. Unknown IDs are a no-op. The logout
    /// route uses this for a verified family; cookie logout goes
    /// through [`Self::revoke`].
    pub(crate) fn revoke_family(&self, id: &str) {
        drop_family(&mut lock_ledger(&self.ledger), id);
    }

    /// Store one pending OAuth round trip under its cookie
    /// handle, stamped with the 600 s TTL. Sweeps expired rows
    /// first, then refuses past 256 live rows.
    pub(crate) fn insert_oauth_pending(
        &self,
        handle: &str,
        mut pending: OAuthPending,
    ) -> Result<(), AuthError> {
        let now = (self.clock)();
        let mut store = self
            .oauth_pending
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        store.retain(|_, row| row.expires_at > now);
        if store.len() >= OAUTH_PENDING_CAP {
            return Err(AuthError::Capacity);
        }
        pending.expires_at = now.saturating_add(OAUTH_PENDING_TTL_SECS);
        store.insert(handle.to_owned(), pending);
        Ok(())
    }

    /// Atomically consume one pending row: unknown or expired
    /// handles yield nothing, and the row is gone either way.
    pub(crate) fn take_oauth_pending(&self, handle: &str) -> Option<OAuthPending> {
        let now = (self.clock)();
        let mut store = self
            .oauth_pending
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let row = store.remove(handle)?;
        (row.expires_at > now).then_some(row)
    }

    /// Mint one OAuth session family from a verified login proof:
    /// access capped at the proof expiry, the optional upstream
    /// grant stored for D7c renewal. Without a grant the proof
    /// expiry caps the refresh too.
    pub(crate) fn mint_oauth(
        &self,
        proof: LoginProof,
        channel: Channel,
    ) -> Result<SessionGrant, AuthError> {
        if !self.enabled {
            return Err(AuthError::Unavailable);
        }
        let now = (self.clock)();
        if proof.expiry <= now {
            return Err(AuthError::Expired);
        }
        let mut ledger = lock_ledger(&self.ledger);
        purge_expired(&mut ledger, now);
        if ledger.families.len() >= MAX_FAMILIES {
            return Err(AuthError::Capacity);
        }
        let family = nonce()?;
        let access_token = nonce()?;
        let refresh_token = nonce()?;
        let expires_at = proof
            .expiry
            .min(now.saturating_add(self.policy.access_ttl_secs));
        let refresh_expires_at = match proof.upstream {
            Some(_) => now
                .saturating_add(self.policy.refresh_ttl_secs)
                .min(now.saturating_add(refresh_window(&proof.identity))),
            None => proof
                .expiry
                .min(now.saturating_add(self.policy.refresh_ttl_secs)),
        };
        ledger
            .by_access
            .insert((channel, token_digest(&access_token)), family.clone());
        ledger
            .by_refresh
            .insert((channel, token_digest(&refresh_token)), family.clone());
        let identity = proof.identity.clone();
        ledger.families.insert(
            family.clone(),
            Family {
                provider: Some(identity.provider.clone()),
                upstream: proof.upstream,
                identity: identity.clone(),
                channel,
                access_digest: token_digest(&access_token),
                refresh_digest: token_digest(&refresh_token),
                access_expires_at: expires_at,
                refresh_expires_at,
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

    /// Whether this refresh belongs to the renewal path: an OAuth
    /// family (live), or a recently renewed browser refresh inside
    /// the linger window. Basic families stay on plain rotation.
    pub(crate) fn is_oauth_refresh(&self, token: &str, channel: Channel) -> bool {
        let digest = token_digest(token);
        let ledger = lock_ledger(&self.ledger);
        if ledger
            .by_refresh
            .get(&(channel, digest))
            .and_then(|id| ledger.families.get(id))
            .is_some_and(|family| family.channel == channel && is_oauth_identity(&family.identity))
        {
            return true;
        }
        channel == Channel::Browser
            && ledger
                .recent
                .get(&(channel, digest))
                .is_some_and(|(_, at)| at.elapsed().as_secs() < RENEW_LINGER_SECS)
    }

    /// Renew one live refresh token on its own channel: provider
    /// exchange for grant-backed families, local rotation for the
    /// rest. Production exchange over HTTPS.
    pub(crate) async fn renew(
        &self,
        token: &str,
        channel: Channel,
        provider: Option<&str>,
    ) -> Result<SessionGrant, AuthError> {
        self.renew_with(token, channel, provider, IdpRefresher)
            .await
    }

    /// Renewal with an injected grant exchange. Tests drive the
    /// singleflight, commit, and linger rules through this seam.
    /// One flight per family: the leader runs the renewal while
    /// concurrent waiters share its outcome. Browser waiters
    /// presenting a just-consumed refresh share the identical
    /// grant inside the linger window; native replays refuse.
    pub(crate) async fn renew_with<E>(
        &self,
        token: &str,
        channel: Channel,
        provider: Option<&str>,
        exchanger: E,
    ) -> Result<SessionGrant, AuthError>
    where
        E: GrantExchanger + Send + 'static,
    {
        if !self.enabled {
            return Err(AuthError::Unavailable);
        }
        let digest = token_digest(token);
        // One critical section: snapshot the live family, else
        // fall back to the linger window.
        let snapshot = {
            let ledger = lock_ledger(&self.ledger);
            let resolved = ledger
                .by_refresh
                .get(&(channel, digest))
                .cloned()
                .and_then(|family| {
                    ledger
                        .families
                        .get(&family)
                        .filter(|member| member.channel == channel)
                        .map(|member| (family, member))
                });
            match resolved {
                Some((family, member)) => {
                    if member.refresh_expires_at <= (self.clock)() {
                        return Err(AuthError::Expired);
                    }
                    RenewSnapshot {
                        family,
                        identity: member.identity.clone(),
                        provider: member.provider.clone(),
                        grant: member.upstream.clone(),
                    }
                }
                None => return linger_or_invalid(&ledger, channel, digest),
            }
        };
        let mut exchanger = Some(exchanger);
        let lead_flight = loop {
            match claim_flight(&self.flights, &snapshot.family, channel, digest) {
                FlightClaim::Lead(flight) => break flight,
                FlightClaim::Joined(flight) => match flight_outcome(&flight) {
                    // Genuinely concurrent: share the outcome.
                    None => return join_flight(&flight).await,
                    Some(outcome) => {
                        // Our own digest, renewed: the browser
                        // shares it, native refuses the replay.
                        if flight.digest == (channel, digest) && outcome.is_ok() {
                            if channel == Channel::Browser {
                                return outcome.clone();
                            }
                            return Err(AuthError::Invalid);
                        }
                        // Failed or foreign flight: replace it
                        // with ours, or join the race winner.
                        match replace_flight(
                            &self.flights,
                            &snapshot.family,
                            channel,
                            digest,
                            &flight,
                        ) {
                            Some(fresh) => break fresh,
                            None => continue,
                        }
                    }
                },
            }
        };
        let lead = RenewLead {
            snapshot,
            channel,
            digest,
            token: token.to_owned(),
            provider: provider.map(str::to_owned),
            exchanger: exchanger.take().expect("lead once"),
            flight: lead_flight,
        };
        self.lead_renewal(lead).await
    }

    /// Lead one renewal: grant-backed families exchange through
    /// a cancellation-safe spawned worker, the rest rotate
    /// locally inline. Both publish through the flight.
    async fn lead_renewal<E>(&self, lead: RenewLead<E>) -> Result<SessionGrant, AuthError>
    where
        E: GrantExchanger + Send + 'static,
    {
        if let Some(grant) = lead.snapshot.grant.clone() {
            let cfg = match self.oauth.clone() {
                Some(cfg) => cfg,
                None => {
                    let outcome = Err(AuthError::Unavailable);
                    publish_renewal(
                        &lead.flight,
                        &self.flights,
                        &lead.snapshot.family,
                        outcome.clone(),
                    );
                    return outcome;
                }
            };
            let worker = RenewWorker {
                ledger: self.ledger.clone(),
                flights: self.flights.clone(),
                clock: self.clock.clone(),
                access_ttl: self.policy.access_ttl_secs,
                cfg,
                grant,
                family: lead.snapshot.family.clone(),
                expected: lead.snapshot.identity.clone(),
                presented: (lead.channel, lead.digest),
                flight: lead.flight.clone(),
            };
            tokio::spawn(async move { worker.run(lead.exchanger).await });
            return join_flight(&lead.flight).await;
        }
        // Local rotation, atomic with its linger entry.
        let outcome = {
            let mut ledger = lock_ledger(&self.ledger);
            let outcome = rotate_inner(
                &mut ledger,
                self.policy.access_ttl_secs,
                (self.clock)(),
                &lead.token,
                lead.channel,
                lead.provider
                    .as_deref()
                    .or(lead.snapshot.provider.as_deref()),
            );
            if let Ok(grant) = &outcome
                && lead.channel == Channel::Browser
            {
                insert_recent(&mut ledger, (lead.channel, lead.digest), grant);
            }
            outcome
        };
        publish_renewal(
            &lead.flight,
            &self.flights,
            &lead.snapshot.family,
            outcome.clone(),
        );
        outcome
    }

    /// Record one password attempt for the proxy peer: `Ok` inside
    /// the 10-per-60 s sliding window, `Capacity` past it. Buckets
    /// decay by time only; idle peers sweep past the peer cap.
    fn check_password_limit(&self, peer: IpAddr) -> Result<(), AuthError> {
        let now = (self.clock)();
        let mut limits = self
            .password_limits
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if limits.len() >= PASSWORD_PEER_CAP {
            limits.retain(|_, attempts: &mut std::collections::VecDeque<u64>| {
                attempts.retain(|at| now.saturating_sub(*at) < PASSWORD_WINDOW_SECS);
                !attempts.is_empty()
            });
        }
        let attempts = limits.entry(peer).or_default();
        while attempts
            .front()
            .is_some_and(|at| now.saturating_sub(*at) >= PASSWORD_WINDOW_SECS)
        {
            attempts.pop_front();
        }
        if attempts.len() >= PASSWORD_WINDOW_ATTEMPTS {
            return Err(AuthError::Capacity);
        }
        attempts.push_back(now);
        Ok(())
    }

    /// Verify one basic credential after the limiter: the KDF input
    /// is the full supplied `username:password`, so a wrong
    /// username still runs exactly one KDF and fails the digest
    /// comparison. The semaphore permit rides inside the blocking
    /// job, releasing only when the KDF finishes.
    pub(crate) async fn password_login(
        &self,
        username: &str,
        password: &str,
        peer: IpAddr,
    ) -> Result<Identity, AuthError> {
        self.check_password_limit(peer)?;
        let basic = self.basic.as_ref().ok_or(AuthError::Unavailable)?;
        let permit = self
            .kdf_permits
            .clone()
            .try_acquire_owned()
            .map_err(|_| AuthError::Unavailable)?;
        let verifier = basic.verifier.clone();
        let credential = format!("{username}:{password}");
        let matched = tokio::task::spawn_blocking(move || {
            let _held = permit;
            verifier.verify(&credential)
        })
        .await
        .map_err(|_| AuthError::Unavailable)?;
        if !matched {
            return Err(AuthError::Invalid);
        }
        Ok(Identity {
            user_id: basic.username.clone(),
            email: String::new(),
            display_name: basic.username.clone(),
            org_id: String::new(),
            provider: "basic".to_owned(),
        })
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
    // The single revocation funnel (logout, terminal refresh
    // failure, expiry purge): live sockets subscribed via
    // `subscribe_family` observe `false` and close. Send errors
    // (no receivers) are ignored; the sender is removed either way.
    if let Some(sender) = ledger.family_watchers.remove(family_id) {
        let _ = sender.send(false);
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

    /// Attach OAuth settings to a fake-clock ledger for renewal
    /// tests. Production settings arrive through the loader.
    pub(crate) fn with_oauth_for_tests(mut self, oauth: OAuthSettings) -> Self {
        self.oauth = Some(oauth);
        self
    }
}

/// Resolved basic credential: hash wins over YAML plaintext, but
/// a nonblank env password overrides even a configured hash.
enum BasicCredential {
    Hash(String),
    Plaintext(String),
}

struct BasicConfig {
    username: String,
    credential: BasicCredential,
    ttl_secs: u64,
}

/// Provisioned bearer spec: validated literal or absolute file path.
enum TokenSpec {
    Literal(String),
    File(std::path::PathBuf),
}

/// One interactive OAuth provider. No `Debug`: may carry a client secret.
#[derive(Clone)]
pub(crate) enum OAuthSettings {
    Nous {
        client_id: String,
        portal_url: reqwest::Url,
    },
    SelfHosted {
        issuer: String,
        client_id: String,
        scopes: String,
        client_secret: String,
        id_token_leeway_secs: u64,
        subject: String,
    },
}

struct AuthSettings {
    basic: Option<BasicConfig>,
    session_token: Option<TokenSpec>,
    oauth: Option<OAuthSettings>,
    public_url: Option<reqwest::Url>,
}

const ENV_BASIC_USERNAME: &str = "HERMES_DASHBOARD_BASIC_AUTH_USERNAME";
const ENV_BASIC_HASH: &str = "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD_HASH";
const ENV_BASIC_PASSWORD: &str = "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD";
const ENV_BASIC_TTL: &str = "HERMES_DASHBOARD_BASIC_AUTH_TTL_SECONDS";
const ENV_SESSION_TOKEN: &str = "HERMES_DASHBOARD_SESSION_TOKEN";
const ENV_PUBLIC_URL: &str = "HERMES_DASHBOARD_PUBLIC_URL";
const ENV_OAUTH_CLIENT_ID: &str = "HERMES_DASHBOARD_OAUTH_CLIENT_ID";
const ENV_PORTAL_URL: &str = "HERMES_DASHBOARD_PORTAL_URL";
const ENV_OIDC_ISSUER: &str = "HERMES_DASHBOARD_OIDC_ISSUER";
const ENV_OIDC_CLIENT_ID: &str = "HERMES_DASHBOARD_OIDC_CLIENT_ID";
const ENV_OIDC_SCOPES: &str = "HERMES_DASHBOARD_OIDC_SCOPES";
const ENV_OIDC_SECRET: &str = "HERMES_DASHBOARD_OIDC_CLIENT_SECRET";
const ENV_OIDC_SUBJECT: &str = "HERMES_DASHBOARD_OIDC_SUBJECT";

const DEFAULT_PORTAL_URL: &str = "https://portal.nousresearch.com";
const DEFAULT_OIDC_SCOPES: &str = "openid profile email";
const DEFAULT_ID_TOKEN_LEEWAY_SECS: u64 = 60;
const MAX_ID_TOKEN_LEEWAY_SECS: u64 = 60;
const MIN_TOKEN_BYTES: usize = 32;
const MAX_TOKEN_BYTES: u64 = 4096;

/// YAML text at a section path: missing/null is absent,
/// present-but-not-a-string is invalid.
fn yaml_text(section: &serde_json::Value, key: &str) -> Result<Option<String>, AuthError> {
    match section.get(key) {
        None => Ok(None),
        Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(AuthError::Invalid),
    }
}

/// Nonblank env wins, then nonblank YAML. Identifiers trim
/// surrounding whitespace; secrets keep everything but line endings.
fn resolve_text(
    yaml: Result<Option<String>, AuthError>,
    env: Option<String>,
    secret: bool,
) -> Result<Option<String>, AuthError> {
    let scrub = |value: String| {
        if secret {
            value.trim_end_matches(['\r', '\n']).to_owned()
        } else {
            value.trim().to_owned()
        }
    };
    if let Some(value) = env.map(scrub).filter(|value| !value.is_empty()) {
        return Ok(Some(value));
    }
    Ok(yaml?.map(scrub).filter(|value| !value.is_empty()))
}

fn resolve_ttl(section: &serde_json::Value, env: Option<String>) -> Result<u64, AuthError> {
    if let Some(raw) = env
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
    {
        return raw.parse::<u64>().map_err(|_| AuthError::Invalid);
    }
    match section.get("session_ttl_seconds") {
        None => Ok(DEFAULT_ACCESS_TTL_SECS),
        Some(serde_json::Value::Null) => Ok(DEFAULT_ACCESS_TTL_SECS),
        Some(serde_json::Value::Number(number)) => number.as_u64().ok_or(AuthError::Invalid),
        Some(serde_json::Value::String(text)) if text.trim().is_empty() => {
            Ok(DEFAULT_ACCESS_TTL_SECS)
        }
        Some(serde_json::Value::String(text)) => {
            text.trim().parse::<u64>().map_err(|_| AuthError::Invalid)
        }
        _ => Err(AuthError::Invalid),
    }
}

/// Strict boolean flag with a default; present-but-not-a-bool refuses.
fn resolve_flag(section: &serde_json::Value, key: &str, default: bool) -> Result<bool, AuthError> {
    match section.get(key) {
        None => Ok(default),
        Some(serde_json::Value::Null) => Ok(default),
        Some(serde_json::Value::Bool(flag)) => Ok(*flag),
        Some(_) => Err(AuthError::Invalid),
    }
}

fn section<'a>(
    parent: &'a serde_json::Value,
    key: &str,
) -> Result<Option<&'a serde_json::Value>, AuthError> {
    match parent.get(key) {
        None => Ok(None),
        Some(serde_json::Value::Null) => Ok(None),
        Some(section) if section.is_object() => Ok(Some(section)),
        Some(_) => Err(AuthError::Invalid),
    }
}

/// One exact HTTPS origin: DNS name or IP with optional port,
/// empty path or slash only, no query, fragment, userinfo,
/// backslash, or whitespace. Explicit default ports normalize away.
fn parse_public_origin(raw: &str) -> Result<reqwest::Url, AuthError> {
    if raw.bytes().any(|byte| byte == b'\\')
        || raw.chars().any(char::is_whitespace)
        || raw.trim().is_empty()
    {
        return Err(AuthError::Invalid);
    }
    let mut url = reqwest::Url::parse(raw.trim()).map_err(|_| AuthError::Invalid)?;
    if url.scheme() != "https"
        || url.host_str().is_none_or(str::is_empty)
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || !matches!(url.path(), "" | "/")
    {
        return Err(AuthError::Invalid);
    }
    if url.port() == Some(443) {
        url.set_port(None).map_err(|_| AuthError::Invalid)?;
    }
    Ok(url)
}

/// Trusted Nous Portal origin: same-origin HTTPS on the canonical
/// host, default port, no userinfo, query, or fragment.
fn parse_portal_url(raw: &str) -> Result<reqwest::Url, AuthError> {
    if raw.bytes().any(|byte| byte == b'\\')
        || raw.chars().any(char::is_whitespace)
        || raw.trim().is_empty()
    {
        return Err(AuthError::Invalid);
    }
    let mut url = reqwest::Url::parse(raw.trim()).map_err(|_| AuthError::Invalid)?;
    if url.scheme() != "https"
        || url
            .host_str()
            .is_none_or(|host| !host.eq_ignore_ascii_case("portal.nousresearch.com"))
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(AuthError::Invalid);
    }
    if url.port() == Some(443) {
        url.set_port(None).map_err(|_| AuthError::Invalid)?;
    }
    Ok(url)
}

/// Self-hosted issuer: HTTPS with a host, no userinfo, query, or
/// fragment. Paths stay (issuer roots may carry them).
fn parse_issuer(raw: &str) -> Result<String, AuthError> {
    if raw.bytes().any(|byte| byte == b'\\')
        || raw.chars().any(char::is_whitespace)
        || raw.trim().is_empty()
    {
        return Err(AuthError::Invalid);
    }
    let mut url = reqwest::Url::parse(raw.trim()).map_err(|_| AuthError::Invalid)?;
    if url.scheme() != "https"
        || url.host_str().is_none_or(str::is_empty)
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(AuthError::Invalid);
    }
    if url.port() == Some(443) {
        url.set_port(None).map_err(|_| AuthError::Invalid)?;
    }
    Ok(url.as_str().to_owned())
}

fn validate_token_value(trimmed: &str) -> Result<(), AuthError> {
    if trimmed.len() < MIN_TOKEN_BYTES || trimmed.len() as u64 > MAX_TOKEN_BYTES {
        return Err(AuthError::Invalid);
    }
    Ok(())
}

fn scrub_token_value(raw: &str) -> String {
    raw.trim_start_matches('\u{FEFF}').trim().to_owned()
}

/// Resolve dashboard auth intent from merged config plus env:
/// nonblank env, then YAML, then default. Pure string logic —
/// file reads and verifier construction happen at load. Never
/// logs values; every failure is a fixed `AuthError`.
fn settings(
    cfg: &serde_json::Value,
    env: impl Fn(&str) -> Option<String>,
) -> Result<AuthSettings, AuthError> {
    let dashboard = match cfg.get("dashboard") {
        None => &serde_json::Value::Null,
        Some(section) if section.is_null() || section.is_object() => section,
        Some(_) => return Err(AuthError::Invalid),
    };
    let null_section = serde_json::Value::Null;
    let basic_section = section(dashboard, "basic_auth")?.unwrap_or(&null_section);

    // Basic: username plus one credential. Env password beats a
    // configured hash; otherwise hash beats YAML plaintext.
    let username = resolve_text(
        yaml_text(basic_section, "username"),
        env(ENV_BASIC_USERNAME),
        false,
    )?;
    let env_password = resolve_text(Ok(None), env(ENV_BASIC_PASSWORD), true)?;
    let configured_hash = resolve_text(
        yaml_text(basic_section, "password_hash"),
        env(ENV_BASIC_HASH),
        false,
    )?;
    let yaml_password = resolve_text(yaml_text(basic_section, "password"), None, true)?;
    let credential = if let Some(password) = env_password {
        Some(BasicCredential::Plaintext(password))
    } else if let Some(hash) = configured_hash {
        Some(BasicCredential::Hash(hash))
    } else {
        yaml_password.map(BasicCredential::Plaintext)
    };
    let basic = match (username, credential) {
        (None, None) => None,
        (Some(username), Some(credential)) => Some(BasicConfig {
            username,
            credential,
            ttl_secs: resolve_ttl(basic_section, env(ENV_BASIC_TTL))?,
        }),
        _ => return Err(AuthError::Invalid),
    };

    // Provisioned bearer: env literal or file path, YAML on/off.
    let token_section = section(dashboard, "session_token_auth")?.unwrap_or(&null_section);
    let token_enabled = resolve_flag(token_section, "enabled", true)?;
    let session_token = match (
        token_enabled,
        env(ENV_SESSION_TOKEN)
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty()),
    ) {
        (false, _) | (_, None) => None,
        (true, Some(raw)) => Some(if let Some(path) = raw.strip_prefix("file:") {
            let path = path.trim();
            if path.is_empty() || !std::path::Path::new(path).is_absolute() {
                return Err(AuthError::Invalid);
            }
            TokenSpec::File(std::path::PathBuf::from(path))
        } else {
            let literal = scrub_token_value(&raw);
            validate_token_value(&literal)?;
            TokenSpec::Literal(literal)
        }),
    };

    // OAuth: at most one interactive provider. Portal/scopes carry
    // defaults, so they never signal intent on their own.
    let oauth_section = section(dashboard, "oauth")?.unwrap_or(&null_section);
    let nous_id = resolve_text(
        yaml_text(oauth_section, "client_id"),
        env(ENV_OAUTH_CLIENT_ID),
        false,
    )?;
    let nous = if let Some(client_id) = nous_id {
        if client_id
            .strip_prefix("agent:")
            .is_none_or(|rest| rest.trim().is_empty())
        {
            return Err(AuthError::Invalid);
        }
        let portal = resolve_text(
            yaml_text(oauth_section, "portal_url"),
            env(ENV_PORTAL_URL),
            false,
        )?
        .unwrap_or_else(|| DEFAULT_PORTAL_URL.to_owned());
        Some(OAuthSettings::Nous {
            client_id,
            portal_url: parse_portal_url(&portal)?,
        })
    } else {
        None
    };
    let hosted_section = section(oauth_section, "self_hosted")?.unwrap_or(&null_section);
    let issuer = resolve_text(
        yaml_text(hosted_section, "issuer"),
        env(ENV_OIDC_ISSUER),
        false,
    )?;
    let hosted_id = resolve_text(
        yaml_text(hosted_section, "client_id"),
        env(ENV_OIDC_CLIENT_ID),
        false,
    )?;
    let hosted_secret = resolve_text(
        yaml_text(hosted_section, "client_secret"),
        env(ENV_OIDC_SECRET),
        true,
    )?;
    let subject = resolve_text(
        yaml_text(hosted_section, "subject"),
        env(ENV_OIDC_SUBJECT),
        false,
    )?;
    let hosted = if issuer.is_none()
        && hosted_id.is_none()
        && hosted_secret.is_none()
        && subject.is_none()
    {
        None
    } else {
        let (Some(issuer), Some(client_id), Some(subject)) = (issuer, hosted_id, subject) else {
            return Err(AuthError::Invalid);
        };
        let scopes = resolve_text(
            yaml_text(hosted_section, "scopes"),
            env(ENV_OIDC_SCOPES),
            false,
        )?
        .unwrap_or_else(|| DEFAULT_OIDC_SCOPES.to_owned());
        if !scopes.split_whitespace().any(|scope| scope == "openid") {
            return Err(AuthError::Invalid);
        }
        let leeway = match hosted_section.get("id_token_leeway") {
            None => DEFAULT_ID_TOKEN_LEEWAY_SECS,
            Some(serde_json::Value::Null) => DEFAULT_ID_TOKEN_LEEWAY_SECS,
            Some(serde_json::Value::Number(number)) => number.as_u64().ok_or(AuthError::Invalid)?,
            Some(serde_json::Value::String(text)) if text.trim().is_empty() => {
                DEFAULT_ID_TOKEN_LEEWAY_SECS
            }
            Some(serde_json::Value::String(text)) => {
                text.trim().parse::<u64>().map_err(|_| AuthError::Invalid)?
            }
            _ => return Err(AuthError::Invalid),
        };
        if leeway > MAX_ID_TOKEN_LEEWAY_SECS {
            return Err(AuthError::Invalid);
        }
        Some(OAuthSettings::SelfHosted {
            issuer: parse_issuer(&issuer)?,
            client_id,
            scopes,
            client_secret: hosted_secret.unwrap_or_default(),
            id_token_leeway_secs: leeway,
            subject,
        })
    };
    if [basic.is_some(), nous.is_some(), hosted.is_some()]
        .iter()
        .filter(|present| **present)
        .count()
        > 1
    {
        return Err(AuthError::Invalid);
    }
    let oauth = nous.or(hosted);

    // Gated mode pins one exact origin. Interactive providers
    // require it; a URL without any provider refuses; token-only
    // (no browser form) needs none.
    let public_url = resolve_text(
        yaml_text(dashboard, "public_url"),
        env(ENV_PUBLIC_URL),
        false,
    )?
    .map(|raw| parse_public_origin(&raw))
    .transpose()?;
    let providers = basic.is_some() || oauth.is_some();
    match (providers, session_token.is_some(), public_url.is_some()) {
        (false, false, false) => {}
        (false, true, _) => {}
        (true, _, true) => {}
        (true, _, false) | (false, false, true) => return Err(AuthError::Invalid),
    }
    Ok(AuthSettings {
        basic,
        session_token,
        oauth,
        public_url,
    })
}

impl DashboardAuth {
    /// Whether any authorization is configured: any provider,
    /// provisioned token, or public URL is intent to gate.
    pub(crate) fn required(&self) -> bool {
        self.basic.is_some()
            || self.oauth.is_some()
            || self.session_token_digest.is_some()
            || self.origin.is_some()
    }

    /// Pinned public origin in gated mode.
    pub(crate) fn origin(&self) -> Option<&reqwest::Url> {
        self.origin.as_ref()
    }

    /// The single interactive provider, if any: id, label, and
    /// whether it renders a password form. Token-only and off
    /// give no browser form.
    pub(crate) fn interactive(&self) -> Option<(&'static str, &'static str, bool)> {
        if self.basic.is_some() {
            return Some(("basic", "Username & Password", true));
        }
        match self.oauth {
            Some(OAuthSettings::Nous { .. }) => Some(("nous", "Nous Research", false)),
            Some(OAuthSettings::SelfHosted { .. }) => {
                Some(("self-hosted", "Self-Hosted OIDC", false))
            }
            None => None,
        }
    }

    /// Configured OAuth provider, if any.
    pub(crate) fn oauth(&self) -> Option<&OAuthSettings> {
        self.oauth.as_ref()
    }

    /// The per-listener native broker: one-use loopback codes.
    pub(crate) fn native_broker(&self) -> &NativeBroker {
        &self.native
    }

    /// The per-listener window-ticket store: one-use handoff grants.
    pub(crate) fn window_tickets(&self) -> &WindowTickets {
        &self.window_tickets
    }

    /// Whether a provisioned bearer is configured. The D5 guard
    /// lists `session-token` and verifies native bearers against it.
    pub(crate) fn has_session_token(&self) -> bool {
        self.session_token_digest.is_some()
    }

    /// Verify a provisioned bearer by constant-time digest
    /// comparison. Never true when no token is provisioned.
    pub(crate) fn verify_session_token(&self, token: &str) -> bool {
        self.session_token_digest
            .is_some_and(|digest| ct_equal(&token_digest(token), &digest))
    }
}

impl OAuthSettings {
    /// True for the Nous Portal provider.
    pub(crate) fn is_nous(&self) -> bool {
        matches!(self, OAuthSettings::Nous { .. })
    }

    /// Client ID for both providers.
    pub(crate) fn client_id(&self) -> &str {
        match self {
            OAuthSettings::Nous { client_id, .. } => client_id,
            OAuthSettings::SelfHosted { client_id, .. } => client_id,
        }
    }

    /// Self-hosted issuer (normalized HTTPS URL string).
    pub(crate) fn issuer(&self) -> Option<&str> {
        match self {
            OAuthSettings::Nous { .. } => None,
            OAuthSettings::SelfHosted { issuer, .. } => Some(issuer),
        }
    }

    /// Nous Portal base URL.
    pub(crate) fn portal_url(&self) -> Option<&reqwest::Url> {
        match self {
            OAuthSettings::Nous { portal_url, .. } => Some(portal_url),
            OAuthSettings::SelfHosted { .. } => None,
        }
    }

    /// Configured self-hosted scopes; empty for Nous (whose
    /// scope is fixed by the exchange).
    pub(crate) fn scopes(&self) -> &str {
        match self {
            OAuthSettings::Nous { .. } => "",
            OAuthSettings::SelfHosted { scopes, .. } => scopes,
        }
    }

    /// Self-hosted client secret; empty for public clients and Nous.
    pub(crate) fn client_secret(&self) -> &str {
        match self {
            OAuthSettings::Nous { .. } => "",
            OAuthSettings::SelfHosted { client_secret, .. } => client_secret,
        }
    }

    /// ID-token clock leeway: configured for self-hosted, the
    /// default for Nous.
    pub(crate) fn leeway(&self) -> u64 {
        match self {
            OAuthSettings::Nous { .. } => DEFAULT_ID_TOKEN_LEEWAY_SECS,
            OAuthSettings::SelfHosted {
                id_token_leeway_secs,
                ..
            } => *id_token_leeway_secs,
        }
    }

    /// Expected subject: always configured for self-hosted,
    /// absent for Nous.
    pub(crate) fn subject(&self) -> Option<&str> {
        match self {
            OAuthSettings::Nous { .. } => None,
            OAuthSettings::SelfHosted { subject, .. } => Some(subject),
        }
    }
}

/// Load dashboard auth from the profile config and the process
/// environment (read once). Missing files and absent settings
/// mean auth off; invalid or incomplete configured auth refuses
/// with a value-free error.
pub(crate) fn load_dashboard_auth(
    home: &std::path::Path,
) -> Result<DashboardAuth, crate::DaemonError> {
    let snapshot: std::collections::HashMap<String, String> = std::env::vars().collect();
    load_with_env(home, &snapshot)
}

/// [`load_dashboard_auth`] over an explicit env snapshot, so
/// tests stay hermetic without touching the process env.
pub(crate) fn load_with_env(
    home: &std::path::Path,
    env: &std::collections::HashMap<String, String>,
) -> Result<DashboardAuth, crate::DaemonError> {
    use hermes_config::ConfigStore as _;

    let store =
        hermes_config::FileConfigStore::new(serde_json::json!({}), home.join("config.yaml"));
    let cfg = store.load_merged().map_err(|_| {
        crate::DaemonError::DashboardAuthConfig("cannot load dashboard auth config")
    })?;
    let resolved = settings(&cfg, |name| env.get(name).cloned())
        .map_err(|error| crate::DaemonError::DashboardAuthConfig(auth_config_static(error)))?;
    let AuthSettings {
        basic,
        session_token,
        oauth,
        public_url,
    } = resolved;
    let access_ttl_secs = basic
        .as_ref()
        .map(|basic| basic.ttl_secs)
        .unwrap_or(DEFAULT_ACCESS_TTL_SECS);
    let basic = basic
        .map(|basic| {
            let verifier = match basic.credential {
                BasicCredential::Hash(hash) => PasswordVerifier::from_config(&hash, ""),
                BasicCredential::Plaintext(password) => {
                    PasswordVerifier::from_config("", &format!("{}:{password}", basic.username))
                }
            }
            .map_err(|error| crate::DaemonError::DashboardAuthConfig(auth_config_static(error)))?;
            Ok::<_, crate::DaemonError>(BasicSettings {
                username: basic.username,
                verifier,
            })
        })
        .transpose()?;
    let session_token_digest = session_token
        .map(|spec| {
            let value = match spec {
                TokenSpec::Literal(value) => value,
                TokenSpec::File(path) => read_token_file(&path)?,
            };
            Ok::<_, crate::DaemonError>(token_digest(&value))
        })
        .transpose()?;
    let enabled = basic.is_some()
        || oauth.is_some()
        || session_token_digest.is_some()
        || public_url.is_some();
    let clock = system_clock();
    Ok(DashboardAuth {
        policy: SessionPolicy {
            access_ttl_secs: clamp_access_ttl(access_ttl_secs),
            refresh_ttl_secs: BASIC_REFRESH_TTL_SECS,
        },
        clock: clock.clone(),
        ledger: std::sync::Arc::new(std::sync::Mutex::new(Ledger {
            families: std::collections::HashMap::new(),
            by_access: std::collections::HashMap::new(),
            by_refresh: std::collections::HashMap::new(),
            recent: std::collections::HashMap::new(),
            family_watchers: std::collections::HashMap::new(),
        })),
        flights: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
        oauth_pending: std::sync::Mutex::new(std::collections::HashMap::new()),
        native: NativeBroker::new(clock.clone()),
        window_tickets: WindowTickets::new(clock),
        enabled,
        basic,
        session_token_digest,
        oauth,
        origin: public_url,
        password_limits: std::sync::Mutex::new(std::collections::HashMap::new()),
        kdf_permits: Arc::new(tokio::sync::Semaphore::new(KDF_PERMITS)),
    })
}

fn auth_config_static(error: AuthError) -> &'static str {
    match error {
        AuthError::Invalid => "invalid dashboard auth settings",
        AuthError::Expired => "dashboard auth settings expired",
        AuthError::Capacity => "dashboard auth at capacity",
        AuthError::Unavailable => "dashboard auth unavailable",
    }
}

/// Read a `file:` provisioned bearer: bounded 4 KiB, UTF-8,
/// BOM-trimmed, at least 32 bytes. Value-free fixed errors.
fn read_token_file(path: &std::path::Path) -> Result<String, crate::DaemonError> {
    use std::io::Read as _;

    const TOO_LARGE: &str = "dashboard session token file too large";
    const UNREADABLE: &str = "cannot read dashboard session token file";
    let mut file = std::fs::File::open(path)
        .map_err(|_| crate::DaemonError::DashboardAuthConfig(UNREADABLE))?;
    let mut buf = Vec::new();
    file.by_ref()
        .take(MAX_TOKEN_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|_| crate::DaemonError::DashboardAuthConfig(UNREADABLE))?;
    if buf.len() as u64 > MAX_TOKEN_BYTES {
        return Err(crate::DaemonError::DashboardAuthConfig(TOO_LARGE));
    }
    let text = String::from_utf8(buf).map_err(|_| {
        crate::DaemonError::DashboardAuthConfig("dashboard session token file is not valid UTF-8")
    })?;
    let trimmed = scrub_token_value(&text);
    validate_token_value(&trimmed).map_err(|_| {
        crate::DaemonError::DashboardAuthConfig("dashboard session token too short")
    })?;
    Ok(trimmed)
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
/// Live pending OAuth round trips before start reports
/// capacity, and their TTL in seconds.
const OAUTH_PENDING_CAP: usize = 256;
const OAUTH_PENDING_TTL_SECS: u64 = 600;
/// Window-ticket lifetime, seconds, and live rows before issue
/// evicts the oldest.
const WINDOW_TICKET_TTL_SECS: u64 = 30;
const WINDOW_TICKET_CAP: usize = 128;
/// Linger window, seconds: concurrent browser waiters presenting
/// a just-consumed refresh receive the identical renewal.
/// Native replays are refused immediately instead.
const RENEW_LINGER_SECS: u64 = 2;
/// Local refresh handle bound per provider, seconds: a renewal
/// never retains the handle past the earlier of the family max
/// and this window.
const NOUS_REFRESH_WINDOW_SECS: u64 = 86400;
const HOSTED_REFRESH_WINDOW_SECS: u64 = 2592000;
/// Password-login budget: 10 attempts per 60 s sliding window
/// per proxy peer. Denials report capacity — the route maps that
/// to 429 — and never run the KDF.
const PASSWORD_WINDOW_SECS: u64 = 60;
const PASSWORD_WINDOW_ATTEMPTS: usize = 10;
/// Peer buckets retained before an idle sweep. Bounds memory
/// when peers churn behind a shared proxy.
const PASSWORD_PEER_CAP: usize = 4096;
/// Concurrent password KDF jobs. Saturation sheds load with
/// unavailability instead of queueing scrypt without bound.
const KDF_PERMITS: usize = 2;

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

    fn nous_oauth_settings() -> OAuthSettings {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "dashboard:\n  public_url: https://dash.example.com\n  oauth:\n    client_id: agent:inst-7\n",
        )
        .expect("write config");
        load_with_env(dir.path(), &std::collections::HashMap::new())
            .expect("auth loads")
            .oauth()
            .cloned()
            .expect("oauth configured")
    }

    async fn pending_row(cfg: &OAuthSettings, tag: &str) -> OAuthPending {
        let endpoints = crate::dashboard_auth_oidc::endpoints(cfg)
            .await
            .expect("nous endpoints are static");
        OAuthPending::new(
            format!("state-{tag}"),
            format!("verifier-{tag}"),
            format!("nonce-{tag}"),
            "nous".to_owned(),
            "/".to_owned(),
            "https://dash.example.com/auth/callback".to_owned(),
            endpoints,
        )
    }

    #[tokio::test]
    async fn oauth_pending_store_caps_and_expires() {
        let now = Arc::new(std::sync::atomic::AtomicU64::new(1_700_000_000));
        let auth = test_auth(now.clone());
        let cfg = nous_oauth_settings();

        for i in 0..256 {
            let row = pending_row(&cfg, &format!("live-{i}")).await;
            assert!(
                auth.insert_oauth_pending(&format!("handle-{i}"), row)
                    .is_ok(),
                "row {i} stores"
            );
        }
        let overflow = pending_row(&cfg, "overflow").await;
        assert_eq!(
            auth.insert_oauth_pending("handle-overflow", overflow),
            Err(AuthError::Capacity)
        );

        assert!(auth.take_oauth_pending("handle-unknown").is_none());
        let taken = auth
            .take_oauth_pending("handle-0")
            .expect("live row consumes");
        assert_eq!(taken.state, "state-live-0");
        assert!(auth.take_oauth_pending("handle-0").is_none());

        now.fetch_add(601, std::sync::atomic::Ordering::SeqCst);
        assert!(auth.take_oauth_pending("handle-1").is_none());
        // The sweep on insert reclaims the expired rows.
        let fresh = pending_row(&cfg, "fresh").await;
        assert!(auth.insert_oauth_pending("handle-fresh", fresh).is_ok());
    }

    fn oauth_identity(user_id: &str, provider: &str) -> Identity {
        Identity {
            user_id: user_id.to_owned(),
            email: format!("{user_id}@example.com"),
            display_name: user_id.to_owned(),
            org_id: String::new(),
            provider: provider.to_owned(),
        }
    }

    fn oauth_proof(
        user_id: &str,
        provider: &str,
        expiry: u64,
        grant: Option<UpstreamGrant>,
    ) -> LoginProof {
        LoginProof {
            identity: oauth_identity(user_id, provider),
            expiry,
            upstream: grant,
        }
    }

    fn renew_auth(now: Arc<std::sync::atomic::AtomicU64>) -> DashboardAuth {
        DashboardAuth::for_tests(now, 3600, 2592000).with_oauth_for_tests(nous_oauth_settings())
    }

    /// Canned proof exchanger: records received grants, returns
    /// the staged proof. Cloned per waiter over shared state.
    #[derive(Clone)]
    struct FakeRefresher {
        calls: Arc<std::sync::Mutex<usize>>,
        seen: Arc<std::sync::Mutex<Vec<UpstreamGrant>>>,
        identity: Identity,
        expiry: u64,
        grant: UpstreamGrant,
    }

    impl FakeRefresher {
        fn new(identity: Identity, expiry: u64, grant: UpstreamGrant) -> Self {
            FakeRefresher {
                calls: Arc::new(std::sync::Mutex::new(0)),
                seen: Arc::new(std::sync::Mutex::new(Vec::new())),
                identity,
                expiry,
                grant,
            }
        }

        fn call_count(&self) -> usize {
            *self.calls.lock().expect("calls")
        }

        fn seen_grants(&self) -> Vec<UpstreamGrant> {
            self.seen.lock().expect("seen").clone()
        }
    }

    impl GrantExchanger for FakeRefresher {
        fn refresh<'a>(
            &'a self,
            _cfg: &'a OAuthSettings,
            grant: &'a UpstreamGrant,
        ) -> RefreshFuture<'a> {
            Box::pin(async move {
                *self.calls.lock().expect("calls") += 1;
                self.seen.lock().expect("seen").push(grant.clone());
                Ok((self.identity.clone(), self.expiry, self.grant.clone()))
            })
        }
    }

    /// Gate-held exchanger: the first call blocks until released.
    /// Cloned per waiter over shared state.
    #[derive(Clone)]
    struct HeldRefresher {
        entered: Arc<std::sync::atomic::AtomicUsize>,
        gate: Arc<tokio::sync::Notify>,
        identity: Identity,
        expiry: u64,
        grant: UpstreamGrant,
    }

    impl HeldRefresher {
        fn new(identity: Identity, expiry: u64, grant: UpstreamGrant) -> Self {
            HeldRefresher {
                entered: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                gate: Arc::new(tokio::sync::Notify::new()),
                identity,
                expiry,
                grant,
            }
        }

        fn entered(&self) -> usize {
            self.entered.load(std::sync::atomic::Ordering::SeqCst)
        }

        fn release(&self) {
            self.gate.notify_one();
        }
    }

    impl GrantExchanger for HeldRefresher {
        fn refresh<'a>(
            &'a self,
            _cfg: &'a OAuthSettings,
            _grant: &'a UpstreamGrant,
        ) -> RefreshFuture<'a> {
            Box::pin(async move {
                self.entered
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                self.gate.notified().await;
                Ok((self.identity.clone(), self.expiry, self.grant.clone()))
            })
        }
    }

    #[tokio::test]
    async fn oidc_refresh_singleflight_does_not_revive_logged_out_family() {
        let now = Arc::new(std::sync::atomic::AtomicU64::new(1_700_000_000));
        let auth = Arc::new(renew_auth(now));
        let first = auth
            .mint_oauth(
                oauth_proof(
                    "user-9",
                    "nous",
                    1_700_003_600,
                    Some(UpstreamGrant::for_tests("nous", "nous-r-1")),
                ),
                Channel::Browser,
            )
            .expect("mint");
        let refresh = first.refresh_token.clone();
        let family = first.family.clone();

        let held = HeldRefresher::new(
            oauth_identity("user-9", "nous"),
            1_700_007_200,
            UpstreamGrant::for_tests("nous", "nous-r-2"),
        );
        let waiter = |auth: Arc<DashboardAuth>, held: HeldRefresher, refresh: String| {
            tokio::spawn(async move {
                auth.renew_with(&refresh, Channel::Browser, None, held)
                    .await
            })
        };
        let first_waiter = waiter(auth.clone(), held.clone(), refresh.clone());
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while held.entered() == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("exchange entered");
        let second_waiter = waiter(auth.clone(), held.clone(), refresh.clone());
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        assert_eq!(held.entered(), 1, "one grant exchange");
        auth.revoke_family(&family);
        held.release();
        let (one, two) = tokio::join!(first_waiter, second_waiter);
        assert!(one.expect("waiter 1").is_err(), "no session installed");
        assert!(two.expect("waiter 2").is_err(), "no session installed");
        assert_eq!(held.entered(), 1, "still one exchange");
        assert!(auth.verify(&first.access_token, Channel::Browser).is_none());
        assert!(!auth.family_active(&family));

        // A replay after logout attempts no exchange and mints nothing.
        let replay_fake = FakeRefresher::new(
            oauth_identity("user-9", "nous"),
            1_700_007_200,
            UpstreamGrant::for_tests("nous", "nous-r-9"),
        );
        assert!(
            auth.renew_with(&refresh, Channel::Browser, None, replay_fake.clone())
                .await
                .is_err(),
            "replay refused"
        );
        assert_eq!(replay_fake.call_count(), 0, "no exchange for a dead family");
    }

    #[tokio::test]
    async fn oidc_refresh_keeps_unrotated_grant_and_subject() {
        let now = Arc::new(std::sync::atomic::AtomicU64::new(1_700_000_000));
        let auth = renew_auth(now);
        let first = auth
            .mint_oauth(
                oauth_proof(
                    "user-9",
                    "nous",
                    1_700_003_600,
                    Some(UpstreamGrant::for_tests("nous", "nous-r-1")),
                ),
                Channel::Browser,
            )
            .expect("mint");
        // A Nous local handle is capped at 24 h from mint.
        assert_eq!(first.refresh_expires_at, 1_700_000_000 + 86400);

        // Same subject, unrotated grant: renews with fresh tokens.
        let fake = FakeRefresher::new(
            oauth_identity("user-9", "nous"),
            1_700_007_200,
            UpstreamGrant::for_tests("nous", "nous-r-1"),
        );
        let renewed = auth
            .renew_with(&first.refresh_token, Channel::Browser, None, fake.clone())
            .await
            .expect("renews");
        assert_eq!(renewed.family, first.family);
        assert_ne!(renewed.access_token, first.access_token);
        assert_ne!(renewed.refresh_token, first.refresh_token);
        assert_eq!(
            renewed.expires_at,
            1_700_000_000 + 3600,
            "access capped at policy under provider exp"
        );
        assert_eq!(fake.call_count(), 1);

        // The kept grant serves the next renewal too.
        let again = FakeRefresher::new(
            oauth_identity("user-9", "nous"),
            1_700_010_800,
            UpstreamGrant::for_tests("nous", "nous-r-1"),
        );
        let renewed2 = auth
            .renew_with(
                &renewed.refresh_token,
                Channel::Browser,
                None,
                again.clone(),
            )
            .await
            .expect("renews again");
        assert!(
            again.seen_grants() == vec![UpstreamGrant::for_tests("nous", "nous-r-1")],
            "unrotated grant kept"
        );
        assert_eq!(renewed2.family, first.family);

        // A changed subject rejects and drops the family.
        let hostile = FakeRefresher::new(
            oauth_identity("intruder", "nous"),
            1_700_010_800,
            UpstreamGrant::for_tests("nous", "nous-r-x"),
        );
        assert_eq!(
            auth.renew_with(&renewed2.refresh_token, Channel::Browser, None, hostile)
                .await
                .map(|_| ()),
            Err(AuthError::Invalid),
            "changed identity refused"
        );
        assert!(
            auth.verify(&renewed2.access_token, Channel::Browser)
                .is_none()
        );
        assert!(!auth.family_active(&first.family));
    }

    #[tokio::test]
    async fn oidc_refresh_without_grant_stays_local() {
        let now = Arc::new(std::sync::atomic::AtomicU64::new(1_700_000_000));
        let auth = renew_auth(now);
        let first = auth
            .mint_oauth(
                oauth_proof("user-9", "nous", 1_700_003_600, None),
                Channel::Browser,
            )
            .expect("mint");
        let fake = FakeRefresher::new(
            oauth_identity("user-9", "nous"),
            1_700_007_200,
            UpstreamGrant::for_tests("nous", "nous-r-9"),
        );
        let renewed = auth
            .renew_with(&first.refresh_token, Channel::Browser, None, fake.clone())
            .await
            .expect("local renew");
        assert_eq!(fake.call_count(), 0, "no provider exchange");
        assert_eq!(renewed.family, first.family);
        assert_ne!(renewed.access_token, first.access_token);
        assert_eq!(
            renewed.refresh_expires_at, first.refresh_expires_at,
            "family max never extends"
        );
        assert!(
            auth.verify(&renewed.access_token, Channel::Browser)
                .is_some()
        );
    }

    #[tokio::test]
    async fn oidc_refresh_browser_linger_shares_native_replays_refuse() {
        let now = Arc::new(std::sync::atomic::AtomicU64::new(1_700_000_000));
        let auth = renew_auth(now);
        // Browser: a replay inside the linger window shares the
        // identical grant without a second exchange.
        let first = auth
            .mint_oauth(
                oauth_proof(
                    "user-9",
                    "nous",
                    1_700_003_600,
                    Some(UpstreamGrant::for_tests("nous", "nous-r-1")),
                ),
                Channel::Browser,
            )
            .expect("mint");
        let fake = FakeRefresher::new(
            oauth_identity("user-9", "nous"),
            1_700_007_200,
            UpstreamGrant::for_tests("nous", "nous-r-2"),
        );
        let renewed = auth
            .renew_with(&first.refresh_token, Channel::Browser, None, fake.clone())
            .await
            .expect("renews");
        assert!(
            auth.is_oauth_refresh(&first.refresh_token, Channel::Browser),
            "consumed refresh still routes"
        );
        let quiet = FakeRefresher::new(
            oauth_identity("user-9", "nous"),
            1_700_007_200,
            UpstreamGrant::for_tests("nous", "nous-r-3"),
        );
        let replay = auth
            .renew_with(&first.refresh_token, Channel::Browser, None, quiet.clone())
            .await
            .expect("linger shares");
        assert_eq!(replay.access_token, renewed.access_token);
        assert_eq!(replay.refresh_token, renewed.refresh_token);
        assert_eq!(replay.family, renewed.family);
        assert_eq!(quiet.call_count(), 0, "no second exchange");

        // Native: a replay after the one rotation refuses.
        let native = auth
            .mint_oauth(
                oauth_proof(
                    "user-9",
                    "nous",
                    1_700_003_600,
                    Some(UpstreamGrant::for_tests("nous", "nous-r-1")),
                ),
                Channel::Native,
            )
            .expect("mint native");
        let native_fake = FakeRefresher::new(
            oauth_identity("user-9", "nous"),
            1_700_007_200,
            UpstreamGrant::for_tests("nous", "nous-r-2"),
        );
        auth.renew_with(&native.refresh_token, Channel::Native, None, native_fake)
            .await
            .expect("native renews");
        let replay_fake = FakeRefresher::new(
            oauth_identity("user-9", "nous"),
            1_700_007_200,
            UpstreamGrant::for_tests("nous", "nous-r-3"),
        );
        assert_eq!(
            auth.renew_with(
                &native.refresh_token,
                Channel::Native,
                None,
                replay_fake.clone()
            )
            .await
            .map(|_| ()),
            Err(AuthError::Invalid),
            "native replay refused"
        );
        assert_eq!(replay_fake.call_count(), 0);
    }

    #[test]
    fn oidc_refresh_routes_oauth_families() {
        let now = Arc::new(std::sync::atomic::AtomicU64::new(1_700_000_000));
        let auth = renew_auth(now);
        let basic = auth
            .mint(oauth_identity("op", "basic"), Channel::Browser, None)
            .expect("mint basic");
        let oauth = auth
            .mint_oauth(
                oauth_proof(
                    "user-9",
                    "nous",
                    1_700_003_600,
                    Some(UpstreamGrant::for_tests("nous", "nous-r-1")),
                ),
                Channel::Browser,
            )
            .expect("mint oauth");
        assert!(!auth.is_oauth_refresh(&basic.refresh_token, Channel::Browser));
        assert!(auth.is_oauth_refresh(&oauth.refresh_token, Channel::Browser));
        assert!(
            !auth.is_oauth_refresh(&oauth.refresh_token, Channel::Native),
            "channel pinned"
        );
        assert!(!auth.is_oauth_refresh("unknown-refresh", Channel::Browser));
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

    fn fake_env(vars: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: std::collections::HashMap<String, String> = vars
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect();
        move |name: &str| map.get(name).cloned()
    }

    fn no_env() -> impl Fn(&str) -> Option<String> {
        |_: &str| None
    }

    fn basic_yaml(username: &str, password: &str) -> serde_json::Value {
        serde_json::json!({
            "dashboard": {
                "public_url": "https://dash.example.com",
                "basic_auth": {"username": username, "password": password},
            },
        })
    }

    #[test]
    fn dashboard_auth_settings_default_and_fail_closed() {
        // Empty settings: auth off.
        let off = settings(&serde_json::json!({}), no_env()).expect("empty is off");
        assert!(off.basic.is_none());
        assert!(off.session_token.is_none());
        assert!(off.oauth.is_none());
        assert!(off.public_url.is_none());

        // A public URL without any provider refuses.
        assert!(
            settings(
                &serde_json::json!({"dashboard": {"public_url": "https://dash.example.com"}}),
                no_env()
            )
            .is_err(),
            "url alone refuses"
        );

        // Malformed URLs refuse.
        for url in [
            "http://dash.example.com",
            "https://user@dash.example.com",
            "https://dash.example.com/app",
            "https://dash.example.com:8443/x?y=1#z",
            "https://dash.example.com\\@evil.example.com",
            "not a url",
        ] {
            assert!(
                settings(
                    &serde_json::json!({"dashboard": {
                        "public_url": url,
                        "basic_auth": {"username": "op", "password": "pw"},
                    }}),
                    no_env()
                )
                .is_err(),
                "malformed url {url:?} refuses"
            );
        }

        // Partial basic data refuses either way.
        assert!(
            settings(
                &serde_json::json!({"dashboard": {
                    "public_url": "https://dash.example.com",
                    "basic_auth": {"username": "op"},
                }}),
                no_env()
            )
            .is_err(),
            "username without credential refuses"
        );
        assert!(
            settings(
                &serde_json::json!({"dashboard": {
                    "public_url": "https://dash.example.com",
                    "basic_auth": {"password": "pw"},
                }}),
                no_env()
            )
            .is_err(),
            "credential without username refuses"
        );

        // Partial OIDC data refuses.
        assert!(
            settings(
                &serde_json::json!({"dashboard": {
                    "public_url": "https://dash.example.com",
                    "oauth": {"self_hosted": {
                        "issuer": "https://id.example.com",
                        "client_id": "dash",
                    }},
                }}),
                no_env()
            )
            .is_err(),
            "self-hosted without subject refuses"
        );
        assert!(
            settings(
                &serde_json::json!({"dashboard": {
                    "public_url": "https://dash.example.com",
                    "oauth": {"client_id": "no-prefix"},
                }}),
                no_env()
            )
            .is_err(),
            "nous client id without agent: refuses"
        );

        // A provider without the pinned origin refuses.
        assert!(
            settings(
                &serde_json::json!({"dashboard": {
                    "basic_auth": {"username": "op", "password": "pw"},
                }}),
                no_env()
            )
            .is_err(),
            "provider without origin refuses"
        );

        // Two interactive providers refuse.
        assert!(
            settings(
                &serde_json::json!({"dashboard": {
                    "public_url": "https://dash.example.com",
                    "basic_auth": {"username": "op", "password": "pw"},
                    "oauth": {"client_id": "agent:one"},
                }}),
                no_env()
            )
            .is_err(),
            "two interactive providers refuse"
        );

        // Positive controls: basic and self-hosted with an origin.
        let basic = settings(&basic_yaml("op", "pw"), no_env()).expect("basic resolves");
        assert_eq!(basic.basic.expect("basic").username, "op");
        assert_eq!(
            basic.public_url.expect("origin").as_str(),
            "https://dash.example.com/"
        );
        let oidc = settings(
            &serde_json::json!({"dashboard": {
                "public_url": "https://dash.example.com",
                "oauth": {"self_hosted": {
                    "issuer": "https://id.example.com",
                    "client_id": "dash",
                    "subject": "op-owner",
                }},
            }}),
            no_env(),
        )
        .expect("self-hosted resolves");
        assert!(matches!(oidc.oauth, Some(OAuthSettings::SelfHosted { .. })));

        // Token-only needs no origin and offers no browser form.
        let tokened = settings(
            &serde_json::json!({}),
            fake_env(&[(
                "HERMES_DASHBOARD_SESSION_TOKEN",
                "0123456789abcdef0123456789abcdef",
            )]),
        )
        .expect("token-only resolves");
        assert!(matches!(tokened.session_token, Some(TokenSpec::Literal(_))));
        assert!(tokened.public_url.is_none());
    }

    #[test]
    fn dashboard_auth_settings_env_wins() {
        let cfg = serde_json::json!({"dashboard": {
            "public_url": "https://yaml.example.com",
            "basic_auth": {
                "username": "yaml-op",
                "password_hash": "scrypt$16384$8$1$MDEyMzQ1Njc4OWFiY2RlZg==$gB6M/DWZ4jeym9h08lHPz8kUnyFXSWg7Az9oYuBmdwg=",
                "password": "yaml-pw",
                "session_ttl_seconds": 100,
            },
            "oauth": {"self_hosted": {"scopes": "openid"}},
        }});
        let resolved = settings(
            &cfg,
            fake_env(&[
                ("HERMES_DASHBOARD_BASIC_AUTH_USERNAME", "env-op"),
                ("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD", "env-pw"),
                ("HERMES_DASHBOARD_BASIC_AUTH_TTL_SECONDS", "200"),
                ("HERMES_DASHBOARD_PUBLIC_URL", "https://env.example.com"),
            ]),
        )
        .expect("env overrides resolve");
        let basic = resolved.basic.expect("basic");
        assert_eq!(basic.username, "env-op");
        // Env password overrides even the configured hash.
        assert!(
            matches!(basic.credential, BasicCredential::Plaintext(password) if password == "env-pw")
        );
        assert_eq!(basic.ttl_secs, 200);
        assert_eq!(
            resolved.public_url.expect("origin").as_str(),
            "https://env.example.com/"
        );

        // Without env, YAML hash wins over YAML plaintext.
        let resolved = settings(&cfg, no_env()).expect("yaml resolves");
        let basic = resolved.basic.expect("basic");
        assert_eq!(basic.username, "yaml-op");
        assert!(matches!(basic.credential, BasicCredential::Hash(_)));
        assert_eq!(basic.ttl_secs, 100);
    }

    #[test]
    fn dashboard_auth_load_resolves_token_file_and_verifier() {
        use std::collections::HashMap;

        // Full basic build from YAML plus a pinned origin.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "dashboard:\n  public_url: https://dash.example.com\n  basic_auth:\n    username: op\n    password: s3cret!\n",
        )
        .expect("write config");
        let auth = load_with_env(dir.path(), &HashMap::new()).expect("basic loads");
        assert!(auth.required());
        assert_eq!(
            auth.interactive(),
            Some(("basic", "Username & Password", true))
        );
        assert_eq!(
            auth.origin().expect("origin").as_str(),
            "https://dash.example.com/"
        );

        // Token-only from a file: required, but no browser form.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.yaml"), "{}\n").expect("write config");
        let token_path = dir.path().join("token.txt");
        std::fs::write(&token_path, "f".repeat(40)).expect("write token");
        let env: HashMap<String, String> = [(
            "HERMES_DASHBOARD_SESSION_TOKEN".to_owned(),
            format!("file:{}", token_path.display()),
        )]
        .into_iter()
        .collect();
        let auth = load_with_env(dir.path(), &env).expect("file token loads");
        assert!(auth.required());
        assert_eq!(auth.interactive(), None);

        // Short file tokens and malformed hashes refuse.
        std::fs::write(&token_path, "short").expect("shorten token");
        assert!(
            load_with_env(dir.path(), &env).is_err(),
            "short token refuses"
        );
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "dashboard:\n  public_url: https://dash.example.com\n  basic_auth:\n    username: op\n    password_hash: bogus\n",
        )
        .expect("write config");
        assert!(
            load_with_env(dir.path(), &HashMap::new()).is_err(),
            "malformed hash refuses"
        );

        // Empty home with empty env stays off.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.yaml"), "{}\n").expect("write config");
        let auth = load_with_env(dir.path(), &HashMap::new()).expect("empty loads");
        assert!(!auth.required());
        assert_eq!(auth.interactive(), None);
        assert!(auth.origin().is_none());
        assert!(auth.oauth().is_none());
    }
}
