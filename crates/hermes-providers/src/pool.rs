//! Ordered fallback pool transport.
//!
//! [`PoolTransport`] implements the frozen
//! [`Transport`](hermes_llm::Transport) trait over a ladder of rungs
//! (primary first, then fallbacks). Each rung carries its own
//! transport, provider slug, optional model override, and optional
//! credential label. The pool tries rungs in order; on error it
//! classifies the failure ([`crate::classify`]) and advances when
//! [`pool_advances`](crate::classify::pool_advances) says so
//! (provider/auth/billing/rate-limit/transient verdicts), otherwise
//! it stops and returns the original error so the caller can run its
//! own recovery (compression, thinking-strip, ...). Every attempt is
//! recorded in an in-memory log ([`AttemptRecord`]).
//!
//! Python scope note: this is the cross-provider ladder subset of
//! the Python turn loop (`_try_activate_fallback`). Same-provider
//! credential-pool rotation, init-time chain walking over unresolvable
//! credentials, cooldowns, and Nous rate guards stay with the
//! integrator/agent layers until those crates land; rung transports
//! are constructed by the caller with credentials already resolved.
//! Failure records carry the derived error signals
//! ([`AttemptRecord::provider_error_code`] et al.) marking consumes,
//! and a call may start at a caller-chosen rung
//! ([`PoolTransport::set_preferred_start`]) so the owner can
//! re-pick per call from live availability.

use std::sync::{Arc, Mutex};

use hermes_llm::{
    EventObserver, NormalizedEvent, NormalizedRequest, NormalizedResponse, Transport,
    TransportError,
};
use serde::{Deserialize, Serialize};

use crate::classify::{ClassifiedError, FailoverReason, classify_transport_error, pool_advances};

/// Pool construction errors.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PoolError {
    /// A pool needs at least one rung.
    #[error("pool transport requires at least one rung")]
    EmptyPool,
}

/// One rung of the fallback ladder.
pub struct PoolEntry {
    /// Provider slug for classification and the attempt log.
    pub provider: String,
    /// Model override for this rung; `None` passes the request model
    /// through unchanged.
    pub model: Option<String>,
    /// Opaque credential label (never the secret itself) recorded in
    /// the attempt log so auth advances can be attributed.
    pub credential_label: Option<String>,
    /// Rung transport.
    pub transport: Arc<dyn Transport>,
}

impl PoolEntry {
    /// Rung with no model override and no credential label.
    pub fn new(provider: impl Into<String>, transport: Arc<dyn Transport>) -> Self {
        PoolEntry {
            provider: provider.into(),
            model: None,
            credential_label: None,
            transport,
        }
    }

    /// Rung with a model override.
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Rung with a credential label for the attempt log.
    pub fn with_credential_label(mut self, label: impl Into<String>) -> Self {
        self.credential_label = Some(label.into());
        self
    }

    fn request_for(&self, req: &NormalizedRequest) -> NormalizedRequest {
        match &self.model {
            Some(model) => {
                let mut rewritten = req.clone();
                rewritten.model = model.clone();
                rewritten
            }
            None => req.clone(),
        }
    }
}

/// Outcome of one rung attempt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttemptOutcome {
    /// Rung returned a response.
    Success,
    /// Rung failed and the pool advanced to the next rung.
    Advanced {
        /// Classification reason.
        reason: FailoverReason,
        /// HTTP status when the provider sent one.
        status_code: Option<u16>,
    },
    /// Rung failed and the pool stopped (no fallback rung or a
    /// no-fallback verdict); the error was returned to the caller.
    Stopped {
        /// Classification reason.
        reason: FailoverReason,
        /// HTTP status when the provider sent one.
        status_code: Option<u16>,
    },
}

/// One recorded rung attempt.
///
/// The signal fields (`provider_error_code`, `error_message`,
/// `reset_at_unix`, `account_window_*`) are derived by the pool
/// from the rung's error text at the boundary Python's
/// `extract_api_error_context` + `_normalize_error_context` read
/// (`agent_runtime_helpers.py:3061`, `credential_pool_errors.py:52`):
/// a validated provider error-code token, a sanitized message
/// excerpt, and a parsed reset epoch. They carry no raw body and
/// no credential material (messages pass the same sanitizer as
/// returned errors), so the credential-pool marking in
/// `hermes-agent` can consume them directly: a terminal code on
/// 401 marks DEAD, a reset sizes the bench, and an anthropic
/// account-window signal scopes a 429 credential-wide instead of
/// per-model. HTTP response headers do not cross the
/// `hermes-llm` boundary today (transports keep only status +
/// truncated body), so header-only signals (direct `Retry-After`,
/// anthropic unified headers) arrive only when a gateway echoes
/// them into the body (`error.metadata.headers`, read here) —
/// absent that, the fields stay `None`/`false` and marking keeps
/// its Batch2 defaults.
///
/// `reset_at_unix` is an epoch-seconds float, so this record is
/// `PartialEq` but not `Eq`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttemptRecord {
    /// Pool call id grouping all rung attempts of one request.
    pub call_id: String,
    /// Zero-based rung index.
    pub rung_index: usize,
    /// Provider slug of the rung.
    pub provider: String,
    /// Model actually sent to the rung (after override).
    pub model: String,
    /// Credential label of the rung, when set.
    pub credential_label: Option<String>,
    /// Whether the call was `complete` (true) or `stream` (false).
    pub complete: bool,
    /// Attempt outcome.
    pub outcome: AttemptOutcome,
    /// Provider error code/reason token (Python normalized
    /// `reason`: parsed-JSON body `code`/`type`/`error` only — a
    /// terminal-auth token in free prose never counts), validated
    /// and sanitized; `None` when the error named none. Never raw
    /// body text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_error_code: Option<String>,
    /// Sanitized provider message excerpt (Python normalized
    /// `message`, capped), or `None` when the error carried none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
    /// Provider-named reset epoch (from a body reset field, a
    /// `retry_after` value, echoed rate-limit headers, or the
    /// message reset grammar), when one was named.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_at_unix: Option<f64>,
    /// Provider says the anthropic unified account window stands
    /// open (Python `account_window_open`): a transient throttle
    /// whatever else was named.
    #[serde(default)]
    pub account_window_open: bool,
    /// Provider names a spent account-wide anthropic plan window
    /// (`five_hour`/`seven_day` representative claim on a rejected
    /// unified status): the 429 benches the whole credential, not
    /// one model (Python `account_window_spent`).
    #[serde(default)]
    pub account_window_spent: bool,
}

/// Same-provider credential-pool selection strategy (Python
/// `credential_pool.py:120` `SUPPORTED_POOL_STRATEGIES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PoolStrategy {
    /// First available entry in priority order (Python default).
    #[default]
    FillFirst,
    /// Priority order; [`record_pick`] moves the picked entry to the end.
    RoundRobin,
    /// Uniform pick among available entries.
    Random,
    /// Lowest `request_count`, tie-break priority (not time-LRU).
    LeastUsed,
}

impl PoolStrategy {
    /// Python-exact parse (`credential_pool.py:532` `get_pool_strategy`):
    /// trim + lowercase; absent, empty, or unsupported values fall back
    /// to [`PoolStrategy::FillFirst`].
    pub fn parse(value: Option<&str>) -> Self {
        match value.unwrap_or("").trim().to_ascii_lowercase().as_str() {
            "round_robin" => PoolStrategy::RoundRobin,
            "random" => PoolStrategy::Random,
            "least_used" => PoolStrategy::LeastUsed,
            _ => PoolStrategy::FillFirst,
        }
    }

    /// Python stored string (`fill_first` / `round_robin` / `random` /
    /// `least_used`).
    pub fn as_str(self) -> &'static str {
        match self {
            PoolStrategy::FillFirst => "fill_first",
            PoolStrategy::RoundRobin => "round_robin",
            PoolStrategy::Random => "random",
            PoolStrategy::LeastUsed => "least_used",
        }
    }
}

/// Credential status (Python `STATUS_OK` / `STATUS_EXHAUSTED` /
/// `STATUS_DEAD`, `credential_pool.py:83`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CredentialStatus {
    /// Healthy; available for selection.
    #[default]
    Ok,
    /// Benched until its cooldown expires.
    Exhausted,
    /// Terminally invalid; never re-enters by TTL expiry.
    Dead,
}

impl CredentialStatus {
    /// Python stored string (`ok` / `exhausted` / `dead`).
    pub fn as_str(self) -> &'static str {
        match self {
            CredentialStatus::Ok => "ok",
            CredentialStatus::Exhausted => "exhausted",
            CredentialStatus::Dead => "dead",
        }
    }
}

/// Cooldown kind recorded beside a bench (Python
/// `credential_pool_errors.py:17`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CooldownKind {
    /// Provider named when the limit resets.
    Window,
    /// Allowance spent with no reset named (long bench).
    Quota,
    /// Throttle naming no reset (short repeat backoff).
    Transient,
    /// Plan lacks the model (per-model benches only).
    Entitlement,
}

impl CooldownKind {
    /// Python stored string (`window` / `quota` / `transient` /
    /// `entitlement`).
    pub fn as_str(self) -> &'static str {
        match self {
            CooldownKind::Window => "window",
            CooldownKind::Quota => "quota",
            CooldownKind::Transient => "transient",
            CooldownKind::Entitlement => "entitlement",
        }
    }

    /// Parse a stored kind; unknown values read as absent (`None`),
    /// matching Python's kindless-row fallback in `is_entitlement_bench`.
    pub fn parse(value: Option<&str>) -> Option<Self> {
        match value.unwrap_or("").trim().to_ascii_lowercase().as_str() {
            "window" => Some(CooldownKind::Window),
            "quota" => Some(CooldownKind::Quota),
            "transient" => Some(CooldownKind::Transient),
            "entitlement" => Some(CooldownKind::Entitlement),
            _ => None,
        }
    }
}

/// Cooldown seconds before retrying a 401-exhausted credential.
pub const EXHAUSTED_TTL_401_SECONDS: f64 = 300.0;
/// Cooldown seconds before retrying a 429-exhausted credential.
pub const EXHAUSTED_TTL_429_SECONDS: f64 = 3600.0;
/// Cooldown seconds for other exhausted credentials (403/5xx/unknown).
pub const EXHAUSTED_TTL_DEFAULT_SECONDS: f64 = 3600.0;
/// Sole-credential cap: with nothing to rotate to, non-billing benches
/// cool down briefly instead of for the full TTL.
pub const EXHAUSTED_TTL_SOLE_CREDENTIAL_SECONDS: f64 = 60.0;
/// Transient throttle backoff by repeat strike: 30s, 2min, 5min.
pub const TRANSIENT_BACKOFF_SECONDS: [f64; 3] = [30.0, 120.0, 300.0];
/// Quiet window after which a transient strike streak restarts.
pub const TRANSIENT_STREAK_RESET_SECONDS: f64 = 900.0;
/// Per-model entitlement bench (a plan property until explicit reset).
pub const MODEL_ENTITLEMENT_BENCH_SECONDS: f64 = 365.0 * 24.0 * 60.0 * 60.0;
/// Longest provider rate window (a week) plus a day of slack.
pub const MODEL_WINDOW_COOLDOWN_CAP_SECONDS: f64 = 8.0 * 24.0 * 60.0 * 60.0;
/// Longest monthly usage allowance; further out reads as entitlement.
pub const MODEL_USAGE_WINDOW_CAP_SECONDS: f64 = 32.0 * 24.0 * 60.0 * 60.0;

/// Classifier verdict string: confirmed billing exhaustion.
pub const FAILURE_REASON_BILLING: &str = "billing";
/// Classifier verdict string: billing resting on an ambiguous body.
pub const FAILURE_REASON_BILLING_UNVERIFIED: &str = "billing_unverified";
/// Classifier verdict string: a usage allowance window refused the model.
pub const FAILURE_REASON_USAGE_WINDOW: &str = "usage_window";
/// Failure reason for a model entitlement rejection (per-model bench).
pub const FAILURE_REASON_MODEL_ENTITLEMENT: &str = "model_entitlement";

/// OAuth error reasons that mean the credential is permanently invalid
/// server-side (Python `_TERMINAL_AUTH_REASONS`, `credential_pool.py:93`).
pub const TERMINAL_AUTH_REASONS: [&str; 6] = [
    "token_invalidated",
    "token_revoked",
    "invalid_token",
    "invalid_grant",
    "unauthorized_client",
    "refresh_token_reused",
];

/// Locally generated terminal reason with no HTTP status: a rotated
/// single-use pair never became durable (Python
/// `CREDENTIAL_PERSIST_FAILED_REASON`).
pub const CREDENTIAL_PERSIST_FAILED_REASON: &str = "credential_persist_failed";

/// Pure credential-pool entry state (Python `PooledCredential` fields
/// that drive selection/cooldowns). Carries no credential material:
/// entries attach to caller-held credentials by slice index, and
/// `secret_fingerprint` is a caller-computed opaque key (never the
/// secret itself) used only to find same-secret siblings. Times are
/// epoch seconds supplied by the caller (injected clock); no pure
/// function here reads a wall clock. `last_error_reason` /
/// `last_error_message` must already be redacted by the caller, as in
/// Python's `_normalize_error_context`.
#[derive(Debug, Clone, PartialEq)]
pub struct PoolEntryState {
    /// Caller-stable entry id.
    pub id: String,
    /// Caller-computed same-secret key (e.g. a secret fingerprint);
    /// `None` marks only the entry itself on failure.
    pub secret_fingerprint: Option<String>,
    /// Priority order (lower first). Renumbered `0..n-1` by round-robin.
    pub priority: i64,
    /// Selections recorded for this entry (every strategy counts).
    pub request_count: u64,
    /// Current status.
    pub status: CredentialStatus,
    /// Epoch of the last status change / exhaustion.
    pub last_status_at: Option<f64>,
    /// HTTP status that caused the last exhaustion.
    pub last_error_code: Option<u16>,
    /// Provider error reason (caller-redacted).
    pub last_error_reason: Option<String>,
    /// Provider error message (caller-redacted).
    pub last_error_message: Option<String>,
    /// Provider-named reset epoch, when one survived bench sizing.
    pub last_error_reset_at: Option<f64>,
    /// Classified failure reason string (`billing`, `usage_window`, …).
    pub failure_reason: Option<String>,
    /// Cooldown kind recorded beside the credential-wide bench.
    pub cooldown_kind: Option<CooldownKind>,
    /// Repeat count of consecutive transient benches on this entry.
    pub transient_strikes: Option<u32>,
    /// Epoch of the last transient bench.
    pub transient_at: Option<f64>,
    /// Per-model cooldown expiries (epoch seconds).
    pub model_cooldowns: std::collections::BTreeMap<String, f64>,
    /// Per-model cooldown kinds, beside `model_cooldowns`.
    pub model_cooldown_kinds: std::collections::BTreeMap<String, CooldownKind>,
}

impl PoolEntryState {
    /// Healthy entry state with no error history.
    pub fn new(id: impl Into<String>, priority: i64) -> Self {
        PoolEntryState {
            id: id.into(),
            secret_fingerprint: None,
            priority,
            request_count: 0,
            status: CredentialStatus::Ok,
            last_status_at: None,
            last_error_code: None,
            last_error_reason: None,
            last_error_message: None,
            last_error_reset_at: None,
            failure_reason: None,
            cooldown_kind: None,
            transient_strikes: None,
            transient_at: None,
            model_cooldowns: std::collections::BTreeMap::new(),
            model_cooldown_kinds: std::collections::BTreeMap::new(),
        }
    }

    /// Entry state with a caller-computed same-secret fingerprint key.
    pub fn with_fingerprint(mut self, fingerprint: impl Into<String>) -> Self {
        self.secret_fingerprint = Some(fingerprint.into());
        self
    }

    /// Bench expiry epoch (Python `_exhausted_until`,
    /// `credential_pool.py:413`): `None` unless exhausted; a recorded
    /// provider `reset_at` wins verbatim, otherwise
    /// `last_status_at + TTL`. `sole_credential` is the pool-wide sole
    /// flag ([`is_sole_credential`]).
    pub fn exhausted_until(&self, sole_credential: bool) -> Option<f64> {
        if self.status != CredentialStatus::Exhausted {
            return None;
        }
        if let Some(reset_at) = self.last_error_reset_at {
            return Some(reset_at);
        }
        self.last_status_at.map(|at| {
            at + exhausted_ttl(
                self.last_error_code,
                sole_credential,
                self.failure_reason.as_deref(),
                self.cooldown_kind,
                self.transient_strikes,
            )
        })
    }

    /// Whether this cooldown says the plan lacks `model` (Python
    /// `is_entitlement_bench`): the recorded kind answers when known;
    /// a kindless row falls back to "further out than any rate window".
    pub fn is_entitlement_bench(&self, model: &str, until: f64, now: f64) -> bool {
        match self.model_cooldown_kinds.get(model) {
            Some(kind) => *kind == CooldownKind::Entitlement,
            None => until - now > MODEL_USAGE_WINDOW_CAP_SECONDS,
        }
    }

    /// Active per-model cooldown blocking this entry (Python
    /// `model_cooldown_until`): with `model`, only that model's bench;
    /// without, any active non-entitlement bench blocks.
    pub fn model_cooldown_until(&self, model: Option<&str>, now: f64) -> Option<f64> {
        let active = |until: f64| until > now;
        match model {
            Some(model) => self
                .model_cooldowns
                .get(model)
                .copied()
                .filter(|until| active(*until)),
            None => self
                .model_cooldowns
                .iter()
                .filter(|(scoped, until)| {
                    active(**until) && !self.is_entitlement_bench(scoped, **until, now)
                })
                .map(|(_, until)| *until)
                .fold(None, |best: Option<f64>, until| {
                    Some(best.map_or(until, |b| b.max(until)))
                }),
        }
    }

    /// Whether this entry may serve `model` at `now` (Python
    /// `_available_entries` availability, minus refresh concerns):
    /// DEAD never serves; an active model cooldown or an unexpired
    /// credential-wide bench blocks; an expired bench reads available
    /// (call [`clear_if_expired`](Self::clear_if_expired) to reset it).
    pub fn is_available_at(&self, now: f64, sole_credential: bool, model: Option<&str>) -> bool {
        if self.status == CredentialStatus::Dead {
            return false;
        }
        if self.model_cooldown_until(model, now).is_some() {
            return false;
        }
        match self.exhausted_until(sole_credential) {
            Some(until) => now >= until,
            None => true,
        }
    }

    /// Clear an expired credential-wide bench to healthy (Python
    /// `_MARK_OK` on expired cooldowns): resets status and the
    /// `last_*` error fields, leaving recorded failure semantics and
    /// model cooldowns untouched. Returns whether anything cleared.
    pub fn clear_if_expired(&mut self, now: f64, sole_credential: bool) -> bool {
        if self.status != CredentialStatus::Exhausted {
            return false;
        }
        let expired = match self.exhausted_until(sole_credential) {
            Some(until) => now >= until,
            None => true,
        };
        if !expired {
            return false;
        }
        self.status = CredentialStatus::Ok;
        self.last_status_at = None;
        self.last_error_code = None;
        self.last_error_reason = None;
        self.last_error_message = None;
        self.last_error_reset_at = None;
        true
    }
}

/// Whether the pool has nothing to rotate to: at most one non-DEAD
/// entry (Python `_is_sole_credential`, `credential_pool.py:1038`).
pub fn is_sole_credential(entries: &[PoolEntryState]) -> bool {
    entries
        .iter()
        .filter(|entry| entry.status != CredentialStatus::Dead)
        .count()
        <= 1
}

/// Bench length of the `strikes`-th transient throttle in a row
/// (Python `transient_bench_seconds`): a kindless count reads as the
/// first (30s), then 120s, then the 300s cap.
pub fn transient_bench_seconds(strikes: Option<u32>) -> f64 {
    let step = strikes.filter(|s| *s > 0).unwrap_or(1);
    TRANSIENT_BACKOFF_SECONDS[(step.min(3) - 1) as usize]
}

/// The 1-based repeat count of a transient bench (Python
/// `next_transient_strike`): one more than the last, unless the entry
/// was quiet longer than [`TRANSIENT_STREAK_RESET_SECONDS`].
pub fn next_transient_strike(last_at: Option<f64>, strikes: Option<u32>, now: f64) -> u32 {
    match (last_at, strikes) {
        (Some(at), Some(count)) if now - at <= TRANSIENT_STREAK_RESET_SECONDS => count + 1,
        _ => 1,
    }
}

/// Cooldown seconds for an exhausted credential (Python
/// `_exhausted_ttl`, `credential_pool.py:374`), by HTTP status,
/// classifier failure reason, and recorded cooldown kind.
pub fn exhausted_ttl(
    error_code: Option<u16>,
    sole_credential: bool,
    failure_reason: Option<&str>,
    cooldown_kind: Option<CooldownKind>,
    transient_strikes: Option<u32>,
) -> f64 {
    if error_code == Some(401) {
        return EXHAUSTED_TTL_401_SECONDS;
    }
    if cooldown_kind == Some(CooldownKind::Transient) {
        let brief = transient_bench_seconds(transient_strikes);
        return if sole_credential {
            brief.min(EXHAUSTED_TTL_SOLE_CREDENTIAL_SECONDS)
        } else {
            brief
        };
    }
    let base = if error_code == Some(429) {
        EXHAUSTED_TTL_429_SECONDS
    } else {
        EXHAUSTED_TTL_DEFAULT_SECONDS
    };
    if failure_reason == Some(FAILURE_REASON_BILLING_UNVERIFIED) && error_code != Some(402) {
        return base.min(EXHAUSTED_TTL_SOLE_CREDENTIAL_SECONDS);
    }
    let is_billing = error_code == Some(402) || failure_reason == Some(FAILURE_REASON_BILLING);
    if sole_credential && !is_billing {
        return base.min(EXHAUSTED_TTL_SOLE_CREDENTIAL_SECONDS);
    }
    base
}

/// Whether a failure is terminally invalid for the credential
/// (Python `_is_terminal_auth_failure`, `credential_pool.py:1143`):
/// the persist-failed reason on any status, or a terminal OAuth
/// reason ([`TERMINAL_AUTH_REASONS`]) on a 401. Reason is compared
/// trimmed and lowercased.
pub fn is_terminal_auth_failure(status_code: Option<u16>, reason: Option<&str>) -> bool {
    let reason = reason.unwrap_or("").trim().to_ascii_lowercase();
    if reason == CREDENTIAL_PERSIST_FAILED_REASON {
        return true;
    }
    status_code == Some(401) && TERMINAL_AUTH_REASONS.contains(&reason.as_str())
}

/// Normalized failure context a caller hands to the pure marking
/// functions (already redacted; `reset_at` already parsed to epoch
/// seconds, if any). Mirrors Python's normalized error dict plus the
/// classifier's `failure_reason` verdict string.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FailureOutcome {
    /// HTTP status, when the provider sent one.
    pub status_code: Option<u16>,
    /// Provider error reason (trimmed on store; empty reads absent).
    pub reason: Option<String>,
    /// Provider error message (trimmed on store; empty reads absent).
    pub message: Option<String>,
    /// Provider-named reset epoch, when known.
    pub reset_at: Option<f64>,
    /// Provider says an account-wide plan window is open.
    pub account_window_open: bool,
    /// Classifier verdict (`billing`, `rate_limit`, …), when classified.
    pub failure_reason: Option<String>,
}

/// Result of sizing one bench (Python `bench_fields` return).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenchFields {
    /// Cooldown kind the failure earns, when rate-limit-shaped.
    pub kind: Option<CooldownKind>,
    /// Reset epoch to record (a transient bench drops a reset further
    /// out than its own backoff).
    pub reset_at: Option<f64>,
    /// New transient repeat count, when `kind` is transient.
    pub transient_strikes: Option<u32>,
    /// `now`, recorded when `kind` is transient.
    pub transient_at: Option<f64>,
}

/// The cooldown kind a benching failure earns (Python `bench_kind`,
/// `credential_pool_errors.py:84`): an open account window is a
/// transient throttle whatever else was named; a named reset is a
/// window; unverified billing keeps no kind (its own short cooldown);
/// 402/billing/usage-window is quota; other non-throttles earn no
/// kind; a plain 429 is a quota only when its wording names a spent
/// allowance ([`names_quota_exhaustion`]), else transient.
pub fn bench_kind(outcome: &FailureOutcome) -> Option<CooldownKind> {
    if outcome.account_window_open {
        return Some(CooldownKind::Transient);
    }
    if outcome.reset_at.is_some() {
        return Some(CooldownKind::Window);
    }
    let failure_reason = outcome.failure_reason.as_deref();
    if failure_reason == Some(FAILURE_REASON_BILLING_UNVERIFIED) {
        return None;
    }
    if outcome.status_code == Some(402)
        || matches!(
            failure_reason,
            Some(FAILURE_REASON_BILLING) | Some(FAILURE_REASON_USAGE_WINDOW)
        )
    {
        return Some(CooldownKind::Quota);
    }
    let is_throttle_reason = matches!(failure_reason, Some("rate_limit") | Some("overloaded"));
    if outcome.status_code != Some(429) && !is_throttle_reason {
        return None;
    }
    let text = format!(
        "{} {}",
        outcome.reason.as_deref().unwrap_or(""),
        outcome.message.as_deref().unwrap_or("")
    );
    if names_quota_exhaustion(&text) {
        Some(CooldownKind::Quota)
    } else {
        Some(CooldownKind::Transient)
    }
}

/// Size one bench from the entry's previous transient state (Python
/// `bench_fields`, `credential_pool_errors.py:121`) at `now`.
pub fn bench_fields(
    prev_transient_at: Option<f64>,
    prev_strikes: Option<u32>,
    outcome: &FailureOutcome,
    now: f64,
) -> BenchFields {
    let kind = bench_kind(outcome);
    let mut reset_at = outcome.reset_at;
    let (mut transient_strikes, mut transient_at) = (None, None);
    if kind == Some(CooldownKind::Transient) {
        let strikes = next_transient_strike(prev_transient_at, prev_strikes, now);
        transient_strikes = Some(strikes);
        transient_at = Some(now);
        if let Some(reset) = reset_at
            && reset > now + transient_bench_seconds(Some(strikes))
        {
            reset_at = None;
        }
    }
    BenchFields {
        kind,
        reset_at,
        transient_strikes,
        transient_at,
    }
}

const BILLING_PATTERNS: &[&str] = &[
    "insufficient credits",
    "insufficient_quota",
    "insufficient balance",
    "credit balance",
    "credits exhausted",
    "credits have been exhausted",
    "requires available credits",
    "account balance is too low",
    "no usable credits",
    "top up your credits",
    "payment required",
    "billing hard limit",
    "exceeded your current quota",
    "account is deactivated",
    "plan does not include",
    "out of extra usage",
    "out of funds",
    "run out of funds",
    "balance_depleted",
    "insufficient funds",
    "can only afford",
    "budget limit exceeded",
    "model_not_supported_on_free_tier",
    "not available on the free tier",
    "isn't available on the free tier",
    "hard billing limit",
];
const QUOTA_WINDOW_PATTERNS: &[&str] = &[
    "tokens per day",
    "daily limit",
    "daily quota",
    "weekly usage limit",
    "weekly limit",
    "reached your session usage limit",
    "quota exceeded",
    "quota_exceeded",
    "upgrade for higher limits",
];
const ACCOUNT_WALL_PATTERNS_EXTRA: &[&str] = &[
    "key limit exceeded",
    "spending limit",
    "budget limit",
    "requires a subscription",
    "upgrade for access",
];
const RATE_LIMIT_PATTERNS: &[&str] = &[
    "rate limit",
    "rate_limit",
    "too many requests",
    "throttled",
    "requests per minute",
    "tokens per minute",
    "requests per day",
    "try again in",
    "please retry after",
    "resource exhausted",
    "resource_exhausted",
    "resource-exhausted",
    "resourceexhausted",
    "rate increased too quickly",
    "throttlingexception",
    "too many concurrent requests",
    "servicequotaexceededexception",
    "throttling",
];
const OVERLOADED_PATTERNS: &[&str] = &[
    "overloaded",
    "temporarily overloaded",
    "service is temporarily overloaded",
    "service may be temporarily overloaded",
    "server is overloaded",
    "server overloaded",
    "server overload",
    "server_overload",
    "service overloaded",
    "service is overloaded",
    "upstream overloaded",
    "currently overloaded",
    "upstream model provider is temporarily unavailable. please try again in a moment.",
    "at capacity",
    "over capacity",
];
const USAGE_LIMIT_PATTERNS: &[&str] = &[
    "usage limit",
    "quota",
    "limit exceeded",
    "key limit exceeded",
];

fn contains_any(text: &str, patterns: &[&str]) -> bool {
    patterns.iter().any(|pattern| text.contains(pattern))
}

/// Whether provider error text says an allowance is spent, as opposed
/// to a momentary throttle (Python `names_quota_exhaustion`,
/// `error_classifier.py:1713`): overload wording never does; an
/// account-wall phrase always does; otherwise a usage-limit phrase
/// counts only without rate-limit wording.
pub fn names_quota_exhaustion(text: &str) -> bool {
    let msg = text.to_ascii_lowercase();
    if msg.is_empty() || contains_any(&msg, OVERLOADED_PATTERNS) {
        return false;
    }
    if msg.contains("usage_limit_reached")
        || contains_any(&msg, BILLING_PATTERNS)
        || contains_any(&msg, QUOTA_WINDOW_PATTERNS)
        || contains_any(&msg, ACCOUNT_WALL_PATTERNS_EXTRA)
    {
        return true;
    }
    contains_any(&msg, USAGE_LIMIT_PATTERNS) && !contains_any(&msg, RATE_LIMIT_PATTERNS)
}

fn trimmed_non_empty(value: Option<&str>) -> Option<String> {
    value.and_then(|v| {
        let trimmed = v.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        }
    })
}

/// Indices of the target plus every entry sharing its non-empty
/// caller fingerprint (same-secret siblings). A target without a
/// fingerprint marks only itself — never every fingerprint-less entry.
fn sibling_indices(entries: &[PoolEntryState], target: usize) -> Vec<usize> {
    let Some(fingerprint) = entries[target].secret_fingerprint.as_deref() else {
        return vec![target];
    };
    if fingerprint.is_empty() {
        return vec![target];
    }
    entries
        .iter()
        .enumerate()
        .filter(|(_, entry)| entry.secret_fingerprint.as_deref() == Some(fingerprint))
        .map(|(index, _)| index)
        .collect()
}

fn apply_failure(entry: &mut PoolEntryState, outcome: &FailureOutcome, now: f64, terminal: bool) {
    let bench = bench_fields(entry.transient_at, entry.transient_strikes, outcome, now);
    entry.status = if entry.status == CredentialStatus::Dead || terminal {
        CredentialStatus::Dead
    } else {
        CredentialStatus::Exhausted
    };
    entry.last_status_at = Some(now);
    entry.last_error_code = outcome.status_code;
    entry.last_error_reason = trimmed_non_empty(outcome.reason.as_deref());
    entry.last_error_message = trimmed_non_empty(outcome.message.as_deref());
    entry.last_error_reset_at = bench.reset_at;
    entry.failure_reason = trimmed_non_empty(outcome.failure_reason.as_deref());
    entry.cooldown_kind = bench.kind;
    if bench.kind == Some(CooldownKind::Transient) {
        entry.transient_strikes = bench.transient_strikes;
        entry.transient_at = bench.transient_at;
    }
}

/// Mark the entry at `target` credential-wide exhausted (or DEAD for
/// terminal auth failures) at `now`, plus every same-fingerprint
/// sibling (Python `_mark_exhausted` + sibling marking in
/// `_mark_failed_entry`). Returns how many entries were marked; an
/// out-of-range `target` marks nothing and returns 0.
pub fn mark_failure(
    entries: &mut [PoolEntryState],
    target: usize,
    outcome: &FailureOutcome,
    now: f64,
) -> usize {
    if target >= entries.len() {
        return 0;
    }
    let terminal = is_terminal_auth_failure(outcome.status_code, outcome.reason.as_deref());
    let siblings = sibling_indices(entries, target);
    for index in &siblings {
        apply_failure(&mut entries[*index], outcome, now, terminal);
    }
    siblings.len()
}

/// Bench only `model` on the entry at `target` and its
/// same-fingerprint siblings (Python `_cool_down_model`): provider
/// reset wins, capped at the longest real window (8d, or 32d for a
/// usage-window failure); a throttle naming no reset backs off per
/// repeat on the key; `model_entitlement` benches for a year. The
/// credential-wide status is untouched. Returns the applied expiry;
/// an out-of-range `target` changes nothing and returns `None`.
pub fn mark_model_cooldown(
    entries: &mut [PoolEntryState],
    target: usize,
    model: &str,
    outcome: &FailureOutcome,
    now: f64,
) -> Option<f64> {
    if target >= entries.len() {
        return None;
    }
    let failure_reason = outcome.failure_reason.as_deref();
    let sole = is_sole_credential(entries);
    let (kind, until, strike) = if failure_reason == Some(FAILURE_REASON_MODEL_ENTITLEMENT) {
        (
            CooldownKind::Entitlement,
            now + MODEL_ENTITLEMENT_BENCH_SECONDS,
            None,
        )
    } else {
        let target_entry = &entries[target];
        let bench = bench_fields(
            target_entry.transient_at,
            target_entry.transient_strikes,
            outcome,
            now,
        );
        let kind = bench.kind.unwrap_or(CooldownKind::Window);
        let strike = if kind == CooldownKind::Transient {
            bench.transient_strikes
        } else {
            None
        };
        let cap = if failure_reason == Some(FAILURE_REASON_USAGE_WINDOW) {
            MODEL_USAGE_WINDOW_CAP_SECONDS
        } else {
            MODEL_WINDOW_COOLDOWN_CAP_SECONDS
        };
        let uncapped = bench.reset_at.unwrap_or_else(|| {
            now + exhausted_ttl(Some(429), sole, failure_reason, Some(kind), strike)
        });
        (kind, (now + cap).min(uncapped), strike)
    };
    for index in sibling_indices(entries, target) {
        let entry = &mut entries[index];
        if entry
            .model_cooldowns
            .get(model)
            .is_none_or(|existing| until > *existing)
        {
            entry.model_cooldowns.insert(model.to_owned(), until);
            entry.model_cooldown_kinds.insert(model.to_owned(), kind);
        }
        if let Some(strikes) = strike {
            entry.transient_strikes = Some(strikes);
            entry.transient_at = Some(now);
        }
    }
    Some(until)
}

/// Indices of entries available at `now` for `model`, in priority
/// order (stable by slice position on priority ties). Read-only.
pub fn available_indices(entries: &[PoolEntryState], now: f64, model: Option<&str>) -> Vec<usize> {
    let sole = is_sole_credential(entries);
    let mut indices: Vec<usize> = entries
        .iter()
        .enumerate()
        .filter(|(_, entry)| entry.is_available_at(now, sole, model))
        .map(|(index, _)| index)
        .collect();
    indices.sort_by_key(|&index| entries[index].priority);
    indices
}

fn random_index_bound(len: usize) -> usize {
    use rand::Rng;
    rand::rng().random_range(0..len)
}

/// Entry indices in the order `strategy` would try them, over the
/// entries available at `now` for `model`: fill-first and round-robin
/// are priority order, least-used is request-count then priority,
/// random is a uniform shuffle. Read-only; never mutates counts.
pub fn ordered_indices(
    entries: &[PoolEntryState],
    now: f64,
    model: Option<&str>,
    strategy: PoolStrategy,
) -> Vec<usize> {
    let mut indices = available_indices(entries, now, model);
    match strategy {
        PoolStrategy::FillFirst | PoolStrategy::RoundRobin => {}
        PoolStrategy::LeastUsed => {
            indices.sort_by_key(|&index| (entries[index].request_count, entries[index].priority));
        }
        PoolStrategy::Random => {
            use rand::Rng;
            let mut rng = rand::rng();
            for i in (1..indices.len()).rev() {
                let j: usize = rng.random_range(0..=i);
                indices.swap(i, j);
            }
        }
    }
    indices
}

/// The index `strategy` picks among entries available at `now` for
/// `model` (Python `_strategy_pick`): first by priority for
/// fill-first/round-robin, minimum request count (priority
/// tie-break) for least-used, uniform among available for random.
/// `None` when nothing is available. Read-only peek: counts and
/// priorities are never mutated here.
pub fn strategy_pick(
    entries: &[PoolEntryState],
    now: f64,
    model: Option<&str>,
    strategy: PoolStrategy,
) -> Option<usize> {
    let indices = available_indices(entries, now, model);
    match strategy {
        PoolStrategy::Random => indices
            .get(random_index_bound(indices.len().max(1)))
            .copied()
            .filter(|_| !indices.is_empty()),
        _ => ordered_indices(entries, now, model, strategy)
            .first()
            .copied(),
    }
}

/// Record a pick of the entry at `picked` (Python `_record_pick`):
/// increments `request_count` under every strategy when `count` is
/// set; under round-robin with more than one available entry
/// (`available_len > 1`), moves the picked entry to the end of the
/// pool order and renumbers priorities `0..n-1`. Returns whether
/// persistence is needed (rotating, or the count changed); an
/// out-of-range `picked` changes nothing and returns `false`.
pub fn record_pick(
    entries: &mut Vec<PoolEntryState>,
    picked: usize,
    available_len: usize,
    strategy: PoolStrategy,
    count: bool,
) -> bool {
    if picked >= entries.len() {
        return false;
    }
    let mut needs_persistence = false;
    if count {
        entries[picked].request_count = entries[picked].request_count.saturating_add(1);
        needs_persistence = true;
    }
    if strategy == PoolStrategy::RoundRobin && available_len > 1 {
        let picked_entry = entries.remove(picked);
        entries.push(picked_entry);
        for (priority, entry) in entries.iter_mut().enumerate() {
            entry.priority = priority as i64;
        }
        needs_persistence = true;
    }
    needs_persistence
}

/// Fallback pool transport; see module docs.
///
/// The standard [`Transport`] methods snapshot the configured rung
/// order when called. Callers selecting rungs from live credential
/// state can supply an order and receive attempt records for that
/// request through [`Self::complete_in_order`] or
/// [`Self::stream_observed_in_order`].
pub struct PoolTransport {
    fallback_on_usage_window: bool,
    entries: Vec<PoolEntry>,
    attempts: Arc<Mutex<Vec<AttemptRecord>>>,
    preferred_start: Mutex<Option<usize>>,
    /// Default explicit order for the standard transport methods.
    call_order: Mutex<Option<Vec<usize>>>,
}

impl std::fmt::Debug for PoolTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolTransport")
            .field("rungs", &self.entries.len())
            .finish_non_exhaustive()
    }
}

/// Credential-bearing substrings are stripped from errors crossing
/// the pool boundary: the returned (exhaustion or stopped) error is
/// the one callers print and persist, and a rung transport's raw
/// error can embed a credential-bearing URL (userinfo, query keys)
/// or a token. Whole URLs are replaced first (they carry userinfo
/// and query secrets together), then `Bearer`/keyword-assigned
/// values, then well-known token shapes. Benign messages (status
/// lines, plain provider text) pass through byte-identical so
/// caller-side classification still sees the status and kind.
fn sanitize_transport_error(error: TransportError) -> TransportError {
    fn sanitized(message: &str) -> String {
        let body = message
            .split_once("__rate_headers__")
            .map_or(message, |(body, _)| body.trim_end());
        sanitize_error_text(body)
    }
    match error {
        TransportError::Provider(message) => TransportError::Provider(sanitized(&message)),
        TransportError::Transport(message) => TransportError::Transport(sanitized(&message)),
        TransportError::InvalidResponse(message) => {
            TransportError::InvalidResponse(sanitized(&message))
        }
    }
}

fn is_url_token_end(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b'"' | b'\'' | b'<' | b'>' | b'`' | b')' | b']' | b'}')
}

fn sanitize_error_text(message: &str) -> String {
    let bytes = message.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"://") {
            // Walk back over the scheme in what we already emitted.
            let mut scheme_start = out.len();
            while scheme_start > 0 {
                let b = out[scheme_start - 1];
                if b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.') {
                    scheme_start -= 1;
                } else {
                    break;
                }
            }
            if scheme_start < out.len() {
                out.truncate(scheme_start);
                out.extend_from_slice(b"[redacted-url]");
                // Skip the remainder of the URL token.
                i += 3;
                while i < bytes.len() && !is_url_token_end(bytes[i]) {
                    i += 1;
                }
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    let text = String::from_utf8_lossy(&out).into_owned();
    redact_keyed_values(&redact_bearer_token(&text))
}

/// Replace the token following a case-insensitive `bearer` keyword.
fn redact_bearer_token(text: &str) -> String {
    let lower = text.to_ascii_lowercase();
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    let mut search = 0;
    while let Some(rel) = lower[search..].find("bearer") {
        let start = search + rel;
        let after = start + "bearer".len();
        let rest = &text[after..];
        let trimmed = rest.trim_start_matches([' ', '\t']);
        if trimmed.len() == rest.len() || trimmed.is_empty() {
            search = after;
            continue;
        }
        let value_start = text.len() - trimmed.len();
        let value_end = trimmed
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | ';' | ')' | ']'))
            .map(|off| value_start + off)
            .unwrap_or(text.len());
        out.push_str(&text[cursor..value_start]);
        out.push_str("[redacted]");
        cursor = value_end;
        search = value_end;
    }
    out.push_str(&text[cursor..]);
    out
}

/// Replace values assigned to credential-shaped keywords
/// (`api_key=…`, `token: …`, `Authorization: …`, …) and strip
/// well-known token shapes (`sk-…`, `ghp_…`, `AKIA…`).
fn redact_keyed_values(text: &str) -> String {
    const KEYWORDS: &[&str] = &[
        "api_key",
        "apikey",
        "api-key",
        "access_token",
        "access-token",
        "x-api-key",
        "authorization",
        "password",
        "passwd",
        "secret",
        "token",
    ];
    let lower = text.to_ascii_lowercase();
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    let mut search = 0;
    while search < text.len() {
        let next = KEYWORDS
            .iter()
            .filter_map(|kw| lower[search..].find(kw).map(|rel| (search + rel, *kw)))
            .min_by_key(|(start, _)| *start);
        let Some((start, kw)) = next else { break };
        let after = start + kw.len();
        let rest = &text[after..];
        let sep_len = rest.len() - rest.trim_start().len();
        let rest2 = &rest[sep_len..];
        if !rest2.starts_with('=') && !rest2.starts_with(':') {
            search = after;
            continue;
        }
        let value_part = &rest2[1..];
        let value_trimmed_len = value_part.len() - value_part.trim_start().len();
        let value = &value_part[value_trimmed_len..];
        if value.is_empty() {
            search = after;
            continue;
        }
        let value_start = after + sep_len + 1 + value_trimmed_len;
        let value_end = value
            .find(|c: char| {
                c.is_whitespace() || matches!(c, '&' | '"' | '\'' | ',' | ';' | ')' | ']')
            })
            .map(|off| value_start + off)
            .unwrap_or(text.len());
        out.push_str(&text[cursor..value_start]);
        out.push_str("[redacted]");
        cursor = value_end;
        search = value_end;
    }
    out.push_str(&text[cursor..]);
    redact_token_shapes(&out)
}

fn redact_token_shapes(text: &str) -> String {
    const PREFIXES: &[&str] = &["sk-", "rk-", "pk-", "ghp_", "gho_", "AKIA"];
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    let mut search = 0;
    while search < text.len() {
        let next = PREFIXES
            .iter()
            .filter_map(|pfx| text[search..].find(pfx).map(|rel| (search + rel, *pfx)))
            .min_by_key(|(start, _)| *start);
        let Some((start, pfx)) = next else { break };
        let run_start = start + pfx.len();
        let run_end = text[run_start..]
            .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-')))
            .map(|off| run_start + off)
            .unwrap_or(text.len());
        if run_end - run_start < 8 {
            search = run_start;
            continue;
        }
        out.push_str(&text[cursor..start]);
        out.push_str("[redacted]");
        cursor = run_end;
        search = run_end;
    }
    out.push_str(&text[cursor..]);
    out
}

/// Signals derived from one rung error for [`AttemptRecord`]
/// (see its docs). Built by [`attempt_signals`] at the recording
/// site from the same error text classification already read.
#[derive(Debug, Clone, Default, PartialEq)]
struct AttemptSignals {
    provider_error_code: Option<String>,
    error_message: Option<String>,
    reset_at_unix: Option<f64>,
    account_window_open: bool,
    account_window_spent: bool,
}

/// Epoch seconds now (the pool's only wall-clock read; signal
/// parsing itself takes `now` explicitly so tests inject it).
fn now_unix_f64() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn error_inner_text(error: &TransportError) -> &str {
    match error {
        TransportError::Provider(message)
        | TransportError::Transport(message)
        | TransportError::InvalidResponse(message) => message,
    }
}

/// Error body after a leading `HTTP NNN: ` status prefix (the
/// transports' format), else the whole text.
fn status_body_text(message: &str) -> &str {
    let Some(rest) = message.trim_start().strip_prefix("HTTP ") else {
        return message;
    };
    let digits: usize = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits == 0 {
        return message;
    }
    let after = &rest[digits..];
    after.strip_prefix(": ").unwrap_or(after)
}

/// Days-from-civil (Howard Hinnant), inverse of the civil-from-days
/// arithmetic the timestamp parsers below share.
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let yoe = year - era * 400;
    let mp = if month > 2 { month - 3 } else { month + 9 } as i64;
    let doy = (153 * mp + 2) / 5 + day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn month_from_name(name: &str) -> Option<u32> {
    match name.to_ascii_lowercase().as_str() {
        "jan" => Some(1),
        "feb" => Some(2),
        "mar" => Some(3),
        "apr" => Some(4),
        "may" => Some(5),
        "jun" => Some(6),
        "jul" => Some(7),
        "aug" => Some(8),
        "sep" => Some(9),
        "oct" => Some(10),
        "nov" => Some(11),
        "dec" => Some(12),
        _ => None,
    }
}

/// Parse an ISO-8601 instant prefix (`YYYY-MM-DD[T ]HH:MM[:SS[.frac]]
/// [Z|±HH[:MM]]`), returning the epoch and bytes consumed. A naive
/// instant reads as UTC (Python reads the host-local zone for the
/// message grammar; the pool has no zone source — documented
/// subset).
fn parse_iso_prefix(text: &str) -> Option<(f64, usize)> {
    let b = text.as_bytes();
    if b.len() < 16
        || b.get(4) != Some(&b'-')
        || b.get(7) != Some(&b'-')
        || !(b.get(10) == Some(&b'T') || b.get(10) == Some(&b't') || b.get(10) == Some(&b' '))
        || b.get(13) != Some(&b':')
    {
        return None;
    }
    let num = |range: std::ops::Range<usize>| -> Option<i64> { text.get(range)?.parse().ok() };
    let year = num(0..4)?;
    let month = num(5..7)? as u32;
    let day = num(8..10)? as u32;
    let hour = num(11..13)?;
    let minute = num(14..16)?;
    if !(1..=12).contains(&month) || day == 0 || day > 31 || hour > 23 || minute > 59 {
        return None;
    }
    let mut pos = 16;
    let mut second = 0i64;
    if b.get(pos) == Some(&b':') {
        second = num(pos + 1..pos + 3)?;
        if second > 60 {
            return None;
        }
        pos += 3;
    }
    let mut fraction = 0.0f64;
    if b.get(pos) == Some(&b'.') {
        let start = pos + 1;
        let mut end = start;
        while b.get(end).is_some_and(|c| c.is_ascii_digit()) {
            end += 1;
        }
        if end == start {
            return None;
        }
        fraction = text[start..end].parse::<f64>().ok()? / 10f64.powi((end - start) as i32);
        pos = end;
    }
    let mut offset_secs = 0i64;
    if matches!(b.get(pos), Some(&b'Z') | Some(&b'z')) {
        pos += 1;
    } else if matches!(b.get(pos), Some(&b'+') | Some(&b'-')) {
        let sign: i64 = if b.get(pos) == Some(&b'-') { -1 } else { 1 };
        let off_hour = num(pos + 1..pos + 3)?;
        let mut adv = 3;
        let off_min = if b.get(pos + 3) == Some(&b':') {
            num(pos + 4..pos + 6)?
        } else if b.len() >= pos + 5
            && b.get(pos + 3).is_some_and(|c| c.is_ascii_digit())
            && b.get(pos + 4).is_some_and(|c| c.is_ascii_digit())
        {
            num(pos + 3..pos + 5)?
        } else {
            0
        };
        if b.get(pos + 3) == Some(&b':') {
            adv = 6;
        } else if off_min != 0
            || (b.len() >= pos + 5 && b.get(pos + 4).is_some_and(|c| c.is_ascii_digit()))
        {
            adv = 5;
        }
        if off_hour > 23 || off_min > 59 {
            return None;
        }
        offset_secs = sign * (off_hour * 3600 + off_min * 60);
        pos += adv;
    }
    let days = days_from_civil(year, month, day);
    let epoch =
        (days * 86_400 + hour * 3600 + minute * 60 + second - offset_secs) as f64 + fraction;
    Some((epoch, pos))
}

/// Parse an HTTP-date (IMF-fixdate, RFC 850, or asctime — the forms
/// Python's `parsedate_to_datetime` accepts) to epoch seconds.
fn parse_http_date(text: &str) -> Option<f64> {
    let trimmed = text.trim();
    let epoch =
        |year: i64, month: u32, day: u32, hour: i64, minute: i64, second: i64| -> Option<f64> {
            if !(1..=12).contains(&month)
                || day == 0
                || day > 31
                || hour > 23
                || minute > 59
                || second > 60
            {
                return None;
            }
            Some(
                (days_from_civil(year, month, day) * 86_400 + hour * 3600 + minute * 60 + second)
                    as f64,
            )
        };
    let clock = |s: &str| -> Option<(i64, i64, i64)> {
        let mut parts = s.split(':');
        Some((
            parts.next()?.parse().ok()?,
            parts.next()?.parse().ok()?,
            parts.next()?.parse().ok()?,
        ))
    };
    // IMF-fixdate: Wed, 21 Oct 2015 07:28:00 GMT
    let toks: Vec<&str> = trimmed.split_whitespace().collect();
    if toks.len() == 6 && toks[0].ends_with(',') {
        let day: u32 = toks[1].parse().ok()?;
        let month = month_from_name(toks[2])?;
        let year: i64 = toks[3].parse().ok()?;
        let (h, m, s) = clock(toks[4])?;
        return epoch(year, month, day, h, m, s);
    }
    // RFC 850: Wednesday, 21-Oct-15 07:28:00 GMT
    if toks.len() == 4 && toks[0].ends_with(',') {
        let mut date = toks[1].split('-');
        let day: u32 = date.next()?.parse().ok()?;
        let month = month_from_name(date.next()?)?;
        let yy: i64 = date.next()?.parse().ok()?;
        if date.next().is_some() {
            return None;
        }
        let year = if yy < 70 { 2000 + yy } else { 1900 + yy };
        let (h, m, s) = clock(toks[2])?;
        return epoch(year, month, day, h, m, s);
    }
    // asctime: Wed Oct 21 07:28:00 2015
    if toks.len() == 5 {
        let month = month_from_name(toks[1])?;
        let day: u32 = toks[2].parse().ok()?;
        let (h, m, s) = clock(toks[3])?;
        let year: i64 = toks[4].parse().ok()?;
        return epoch(year, month, day, h, m, s);
    }
    None
}

/// Absolute-timestamp parse (Python `_parse_absolute_timestamp`):
/// epoch seconds, epoch milliseconds (`> 1e12`), numeric strings,
/// ISO instants; HTTP-dates are a superset courtesy of the
/// `Retry-After` path that shares this helper.
fn parse_absolute_text(text: &str) -> Option<f64> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(numeric) = trimmed.parse::<f64>() {
        if numeric <= 0.0 || !numeric.is_finite() {
            return None;
        }
        return Some(if numeric > 1_000_000_000_000.0 {
            numeric / 1000.0
        } else {
            numeric
        });
    }
    if let Some((epoch, consumed)) = parse_iso_prefix(trimmed)
        && consumed == trimmed.len()
    {
        return Some(epoch);
    }
    parse_http_date(trimmed)
}

fn parse_absolute_value(value: &serde_json::Value) -> Option<f64> {
    match value {
        serde_json::Value::Number(number) => {
            let numeric = number.as_f64()?;
            if numeric <= 0.0 || !numeric.is_finite() {
                return None;
            }
            Some(if numeric > 1_000_000_000_000.0 {
                numeric / 1000.0
            } else {
                numeric
            })
        }
        serde_json::Value::String(text) => parse_absolute_text(text),
        _ => None,
    }
}

/// `Retry-After` value to seconds-until (Python
/// `parse_retry_after_seconds`): a number or numeric string of
/// seconds, or an HTTP-date, clamped at 0.
fn parse_retry_after_text(text: &str, now: f64) -> Option<f64> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(secs) = trimmed.parse::<f64>() {
        return Some(secs.max(0.0));
    }
    parse_http_date(trimmed).map(|epoch| (epoch - now).max(0.0))
}

fn parse_number_at(bytes: &[u8], mut pos: usize) -> Option<(f64, usize)> {
    let start = pos;
    while bytes.get(pos).is_some_and(|b| b.is_ascii_digit()) {
        pos += 1;
    }
    if pos == start {
        return None;
    }
    if bytes.get(pos) == Some(&b'.') && bytes.get(pos + 1).is_some_and(|b| b.is_ascii_digit()) {
        pos += 1;
        while bytes.get(pos).is_some_and(|b| b.is_ascii_digit()) {
            pos += 1;
        }
    }
    std::str::from_utf8(&bytes[start..pos])
        .ok()?
        .parse()
        .ok()
        .map(|n| (n, pos))
}

/// Duration components at `pos` in lowercased text (Python
/// `_RESETS_IN_RE` units): returns (seconds, end) for one
/// `number+unit` pair, unit not run into a letter.
fn duration_component_at(lower: &[u8], pos: usize) -> Option<(f64, usize)> {
    let (value, after) = parse_number_at(lower, pos)?;
    let mut p = after;
    while lower.get(p) == Some(&b' ') || lower.get(p) == Some(&b'\t') {
        p += 1;
    }
    let rest = &lower[p..];
    let starts = |unit: &[u8]| rest.starts_with(unit);
    let unit_end = |len: usize| lower.get(p + len).is_none_or(|b| !b.is_ascii_alphabetic());
    for (unit, secs) in [
        ("milliseconds", 0.001),
        ("msec", 0.001),
        ("ms", 0.001),
        ("seconds", 1.0),
        ("second", 1.0),
        ("secs", 1.0),
        ("sec", 1.0),
        ("minutes", 60.0),
        ("minute", 60.0),
        ("mins", 60.0),
        ("min", 60.0),
        ("hours", 3600.0),
        ("hour", 3600.0),
        ("hrs", 3600.0),
        ("hr", 3600.0),
        ("days", 86_400.0),
        ("day", 86_400.0),
    ] {
        if starts(unit.as_bytes()) && unit_end(unit.len()) {
            return Some((value * secs, p + unit.len()));
        }
    }
    for (unit, secs) in [("d", 86_400.0), ("h", 3600.0), ("m", 60.0), ("s", 1.0)] {
        if starts(unit.as_bytes()) && unit_end(1) {
            return Some((value * secs, p + 1));
        }
    }
    None
}

/// Strict duration string (`6m0s`, `1.5s`, `20ms`, bare seconds —
/// Python `_duration_string_seconds`): the whole trimmed text must
/// be components of `ms|h|m|s` (or one bare number).
fn duration_string_seconds(text: &str) -> Option<f64> {
    let raw = text.trim().to_ascii_lowercase();
    if raw.is_empty() {
        return None;
    }
    if let Ok(value) = raw.parse::<f64>() {
        return Some(value);
    }
    let bytes = raw.as_bytes();
    let (mut pos, mut total, mut components) = (0usize, 0.0f64, 0usize);
    while pos < bytes.len() {
        let (value, after_num) = parse_number_at(bytes, pos)?;
        let unit = if bytes[after_num..].starts_with(b"ms") {
            (0.001, after_num + 2)
        } else {
            match bytes.get(after_num) {
                Some(&b'h') => (3600.0, after_num + 1),
                Some(&b'm') => (60.0, after_num + 1),
                Some(&b's') => (1.0, after_num + 1),
                _ => return None,
            }
        };
        total += value * unit.0;
        pos = unit.1;
        components += 1;
    }
    (components > 0).then_some(total)
}

/// Vendor reset-header value to seconds-until (Python
/// `_header_reset_seconds`): a duration string, or an absolute
/// instant still in the future.
fn header_reset_seconds(value: &str, now: f64) -> Option<f64> {
    if let Some(secs) = duration_string_seconds(value) {
        return (secs > 0.0).then_some(secs);
    }
    parse_absolute_text(value).and_then(|epoch| {
        let secs = epoch - now;
        (secs > 0.0).then_some(secs)
    })
}

fn find_bytes(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    haystack[from.min(haystack.len())..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|off| from + off)
}

/// Seconds-until-reset from one `resets in ...` match starting at
/// `pos` (just past the verb phrase).
fn resets_in_delay_at(lower: &[u8], mut pos: usize) -> Option<f64> {
    let mut total = 0.0f64;
    let mut found = false;
    for _ in 0..5 {
        while matches!(lower.get(pos), Some(&b' ') | Some(&b'\t') | Some(&b',')) {
            pos += 1;
        }
        let Some((secs, end)) = duration_component_at(lower, pos) else {
            break;
        };
        total += secs;
        found = true;
        pos = end;
    }
    found.then_some(total)
}

/// Epoch of a `resets at ...` match (Python `_resets_at_seconds`):
/// an ISO instant, or a bare clock time's next UTC occurrence
/// (naive-zone subset — see [`parse_iso_prefix`]). A bare hour with
/// no minutes and no meridiem is a number, not a time.
fn resets_at_epoch_at(text: &str, lower: &[u8], mut pos: usize, now: f64) -> Option<f64> {
    while matches!(lower.get(pos), Some(&b' ') | Some(&b'\t')) {
        pos += 1;
    }
    let rest = text.get(pos..)?;
    if rest.len() >= 8
        && rest.as_bytes().get(4) == Some(&b'-')
        && rest.as_bytes().get(7) == Some(&b'-')
    {
        let window = &rest[..rest.len().min(32)];
        for len in (16..=window.len()).rev() {
            if let Some((epoch, consumed)) = parse_iso_prefix(&window[..len])
                && consumed == len
            {
                return Some(epoch);
            }
        }
        return None;
    }
    let (hour, after_hour) = parse_number_at(lower, pos)?;
    let mut p = after_hour;
    let mut minute: Option<i64> = None;
    if lower.get(p) == Some(&b':') {
        minute = Some(parse_number_at(lower, p + 1)?.0 as i64);
        p = parse_number_at(lower, p + 1)?.1;
    }
    while lower.get(p) == Some(&b' ') {
        p += 1;
    }
    let mut meridiem_pm = false;
    let mut has_meridiem = false;
    for (token, pm) in [("p.m.", true), ("a.m.", false), ("pm", true), ("am", false)] {
        if lower[p..].starts_with(token.as_bytes()) {
            let after = p + token.len();
            if lower.get(after).is_none_or(|b| !b.is_ascii_alphabetic()) {
                has_meridiem = true;
                meridiem_pm = pm;
                break;
            }
        }
    }
    if minute.is_none() && !has_meridiem {
        return None;
    }
    let mut hour_value = hour as i64;
    if has_meridiem {
        if !(1..=12).contains(&hour_value) {
            return None;
        }
        hour_value %= 12;
        if meridiem_pm {
            hour_value += 12;
        }
    }
    let minute_value = minute.unwrap_or(0);
    if hour_value > 23 || minute_value > 59 {
        return None;
    }
    // Optional zone word (`utc|gmt|z`, parenthesized or bare) —
    // accepted and ignored: bare clocks read as UTC in this subset.
    let day_start = (now.div_euclid(86_400.0) * 86_400.0) as i64;
    let mut candidate = day_start + hour_value * 3600 + minute_value * 60;
    if candidate <= now as i64 {
        candidate += 86_400;
    }
    Some(candidate as f64)
}

/// Reset epoch named in free-text provider messages (Python
/// `reset_delay_from_message`, `agent/retry_utils.py:154`):
/// `quotaResetDelay`, explicit `retry after Ns`,
/// `resets_in_seconds` fields, `resets in <duration>`, then
/// `resets at <instant>` — first pattern with a match wins.
fn reset_epoch_from_message(message: &str, now: f64) -> Option<f64> {
    if message.is_empty() {
        return None;
    }
    let lower = message.to_ascii_lowercase();
    let b = lower.as_bytes();
    // quotaResetDelay[:\s"]+<n><ms|s>
    let mut search = 0;
    while let Some(at) = find_bytes(b, b"quotaresetdelay", search) {
        let mut p = at + "quotaresetdelay".len();
        while matches!(
            b.get(p),
            Some(&b':') | Some(&b' ') | Some(&b'\t') | Some(&b'"')
        ) {
            p += 1;
        }
        if let Some((value, end)) = parse_number_at(b, p) {
            if b[end..].starts_with(b"ms") {
                return Some(now + value / 1000.0);
            }
            if b.get(end) == Some(&b's') {
                return Some(now + value);
            }
        }
        search = at + 1;
    }
    // retry\s+(?:after\s+)?<n>\s*(sec|secs|seconds|s)
    let mut search = 0;
    while let Some(at) = find_bytes(b, b"retry", search) {
        let mut p = at + 5;
        let ws = p;
        while matches!(b.get(p), Some(&b' ') | Some(&b'\t')) {
            p += 1;
        }
        if p > ws && b[p..].starts_with(b"after") {
            let after_kw = p + 5;
            let mut q = after_kw;
            while matches!(b.get(q), Some(&b' ') | Some(&b'\t')) {
                q += 1;
            }
            if q > after_kw {
                p = q;
            }
        }
        if p > at + 5
            && let Some((value, num_end)) = parse_number_at(b, p)
        {
            let mut u = num_end;
            while matches!(b.get(u), Some(&b' ') | Some(&b'\t')) {
                u += 1;
            }
            let rest = &b[u..];
            for unit in ["seconds", "secs", "sec"] {
                if rest.starts_with(unit.as_bytes()) {
                    return Some(now + value);
                }
            }
            if rest.first() == Some(&b's') && b.get(u + 1).is_none_or(|c| !c.is_ascii_alphabetic())
            {
                return Some(now + value);
            }
        }
        search = at + 5;
    }
    // resets_in_seconds\W{1,4}<n>
    let mut search = 0;
    while let Some(at) = find_bytes(b, b"resets_in_seconds", search) {
        let mut p = at + "resets_in_seconds".len();
        let mut skipped = 0;
        while skipped < 4
            && b.get(p)
                .is_some_and(|c| !(c.is_ascii_alphanumeric() || *c == b'.'))
        {
            p += 1;
            skipped += 1;
        }
        if skipped >= 1
            && let Some((value, _)) = parse_number_at(b, p)
        {
            return Some(now + value);
        }
        search = at + 1;
    }
    // (resets?|try again|retry|available(again)?)\s+(in|after)\s+<duration>
    for verb in [
        "resets in",
        "reset in",
        "resets after",
        "reset after",
        "try again in",
        "try again after",
        "retry in",
        "available again in",
        "available again after",
        "available in",
        "available after",
    ] {
        let mut search = 0;
        while let Some(at) = find_bytes(b, verb.as_bytes(), search) {
            if let Some(secs) = resets_in_delay_at(b, at + verb.len()) {
                return Some(now + secs);
            }
            search = at + verb.len();
        }
    }
    // (resets?|try again|retry|available(again)?)\s+(at|on)\s+<instant>
    for verb in [
        "resets at",
        "reset at",
        "resets on",
        "reset on",
        "try again at",
        "try again on",
        "retry at",
        "available again at",
        "available again on",
        "available at",
        "available on",
    ] {
        let mut search = 0;
        while let Some(at) = find_bytes(b, verb.as_bytes(), search) {
            if let Some(epoch) = resets_at_epoch_at(message, b, at + verb.len(), now) {
                return Some(epoch);
            }
            search = at + verb.len();
        }
    }
    None
}

/// Validated provider error-code token: sanitized, 1..=64 chars of
/// `[A-Za-z0-9_\-.]` (a code, never free text or a secret-bearing
/// shape — a sanitizer hit introduces `[]` and fails here).
fn validated_error_code(raw: &str) -> Option<String> {
    let cleaned = sanitize_error_text(raw.trim());
    let cleaned = cleaned.trim();
    if cleaned.is_empty() || cleaned.chars().count() > 64 {
        return None;
    }
    cleaned
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        .then(|| cleaned.to_owned())
}

/// Sanitized message excerpt capped for persistence (Python's
/// normalized `message`): sanitize, trim, 256 chars.
fn sanitized_message_excerpt(raw: &str) -> Option<String> {
    // The echoed rate-header block is signal input, never message
    // text: it must not reach a persisted `last_error_message`.
    let raw = match raw.find("__rate_headers__") {
        Some(at) => &raw[..at],
        None => raw,
    };
    let cleaned = sanitize_error_text(raw);
    let cleaned = cleaned.trim();
    if cleaned.is_empty() {
        return None;
    }
    Some(cleaned.chars().take(256).collect())
}

/// Header echoes a gateway copied into the error body
/// (`error.metadata.headers`, plus any top-level unified-header
/// keys), keyed by lowercased header name.
fn echoed_headers(body: &serde_json::Value) -> std::collections::BTreeMap<String, String> {
    let mut out = std::collections::BTreeMap::new();
    let error_obj = body.get("error").filter(|v| v.is_object());
    for base in [error_obj, Some(body)] {
        let Some(base) = base else { continue };
        if let Some(headers) = base
            .get("metadata")
            .and_then(|m| m.get("headers"))
            .and_then(serde_json::Value::as_object)
        {
            for (name, value) in headers {
                let text = match value {
                    serde_json::Value::String(s) => s.clone(),
                    serde_json::Value::Number(n) => n.to_string(),
                    _ => continue,
                };
                out.entry(name.to_ascii_lowercase()).or_insert(text);
            }
        }
        if let Some(obj) = base.as_object() {
            for (name, value) in obj {
                let lower_name = name.to_ascii_lowercase();
                if lower_name.starts_with("anthropic-ratelimit-unified-") {
                    let text = match value {
                        serde_json::Value::String(s) => s.clone(),
                        serde_json::Value::Number(n) => n.to_string(),
                        _ => continue,
                    };
                    out.entry(lower_name).or_insert(text);
                }
            }
        }
    }
    out
}

/// Merge `__rate_headers__` text lines (echoed by hermes-llm
/// `error_body` from real response headers) into the header map:
/// `name: value` lines after the marker, names restricted to
/// header-token shape. JSON-echoed values win (insert-if-absent).
fn text_echoed_headers(body_text: &str, out: &mut std::collections::BTreeMap<String, String>) {
    let Some(at) = body_text.find("__rate_headers__") else {
        return;
    };
    for line in body_text[at..].lines().skip(1) {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let name = name.trim().to_ascii_lowercase();
        if name.is_empty()
            || !name
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        {
            continue;
        }
        let value = value.trim();
        if !value.is_empty() {
            out.entry(name).or_insert_with(|| value.to_owned());
        }
    }
}

/// Unified-window status/claim from echoed headers, else a text
/// scan for stringified header pairs (aggregators echo both).
fn unified_window_signals(
    headers: &std::collections::BTreeMap<String, String>,
    body_text: &str,
) -> (bool, bool) {
    let status = headers
        .get("anthropic-ratelimit-unified-status")
        .map(|s| s.trim().to_ascii_lowercase());
    let claim = headers
        .get("anthropic-ratelimit-unified-representative-claim")
        .map(|s| s.trim().to_ascii_lowercase());
    let scan_value = |needle: &str| -> Option<String> {
        let lower = body_text.to_ascii_lowercase();
        let at = lower.find(needle)?;
        let rest = &body_text[at + needle.len()..];
        let rest = rest
            .trim_start_matches(|c: char| c.is_whitespace() || matches!(c, ':' | '=' | '"' | '\''));
        let token: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
            .collect();
        (!token.is_empty()).then(|| token.to_ascii_lowercase())
    };
    let status = status.or_else(|| scan_value("anthropic-ratelimit-unified-status"));
    let claim = claim.or_else(|| scan_value("anthropic-ratelimit-unified-representative-claim"));
    let open = status.as_deref() == Some("allowed");
    let spent = status.as_deref() == Some("rejected")
        && matches!(claim.as_deref(), Some("five_hour") | Some("seven_day"));
    (open, spent)
}

/// Derive the [`AttemptRecord`] signals from a rung error at
/// `now` (Python `extract_api_error_context` +
/// `_normalize_error_context`, over the text the `hermes-llm`
/// boundary preserved): body code/message/reset fields first,
/// then echoed rate-limit headers, then the message reset
/// grammar. Pure apart from the injected `now`.
fn attempt_signals(error: &TransportError, now: f64) -> AttemptSignals {
    let text = error_inner_text(error);
    let body_text = status_body_text(text);
    // `hermes-llm` `error_body` appends a `__rate_headers__` text
    // block after the provider body. Parse the JSON from the text
    // BEFORE the marker (a whole-body parse fails on the suffix and
    // silently drops the structured error code); the header block
    // is merged separately by `text_echoed_headers`.
    let json_text = match body_text.find("__rate_headers__") {
        Some(at) => &body_text[..at],
        None => body_text,
    };
    let parsed: Option<serde_json::Value> = serde_json::from_str(json_text.trim()).ok();
    let payloads: Vec<&serde_json::Value> = match &parsed {
        Some(body) => {
            let mut v = Vec::new();
            if let Some(err) = body.get("error").filter(|e| e.is_object()) {
                v.push(err);
            }
            v.push(body);
            v
        }
        None => Vec::new(),
    };
    let field_str = |keys: &[&str]| -> Option<String> {
        payloads.iter().find_map(|payload| {
            keys.iter().find_map(|key| {
                payload
                    .get(*key)
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned)
            })
        })
    };
    // Code: body code/type/error (Python order) from PARSED JSON
    // only. A terminal-auth token named in free prose never
    // promotes a failure to DEAD — only a structured provider code
    // does (a prose-only terminal word benches EXHAUSTED instead).
    let provider_error_code =
        field_str(&["code", "type", "error"]).and_then(|raw| validated_error_code(&raw));
    // Message: body message fields (string `error` only stands in
    // when no message field exists, as in Python), else the
    // sanitized body text.
    let mut error_message = field_str(&["message", "error_description"]);
    if error_message.is_none() {
        error_message = field_str(&["error"]);
    }
    let error_message = match error_message {
        Some(raw) => sanitized_message_excerpt(&raw),
        None => sanitized_message_excerpt(json_text),
    };
    // Reset, in Python's source order over the available inputs.
    let mut headers = parsed.as_ref().map(echoed_headers).unwrap_or_default();
    text_echoed_headers(body_text, &mut headers);
    let mut reset_at_unix: Option<f64> = None;
    for payload in &payloads {
        for key in ["resets_at", "reset_at"] {
            if let Some(value) = payload.get(key) {
                reset_at_unix = parse_absolute_value(value);
                if reset_at_unix.is_some() {
                    break;
                }
            }
        }
        if reset_at_unix.is_some() {
            break;
        }
    }
    if reset_at_unix.is_none() {
        for payload in &payloads {
            if let Some(secs) = payload
                .get("resets_in_seconds")
                .and_then(serde_json::Value::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0)
            {
                reset_at_unix = Some(now + secs);
                break;
            }
        }
    }
    if reset_at_unix.is_none()
        && let Some(raw) = headers.get("retry-after")
    {
        reset_at_unix = parse_retry_after_text(raw, now).map(|secs| now + secs);
    }
    if reset_at_unix.is_none() {
        for payload in &payloads {
            let secs = match payload.get("retry_after") {
                Some(serde_json::Value::Number(n)) => {
                    n.as_f64().filter(|v| v.is_finite()).map(|v| v.max(0.0))
                }
                Some(serde_json::Value::String(s)) => parse_retry_after_text(s, now),
                _ => None,
            };
            if let Some(secs) = secs {
                reset_at_unix = Some(now + secs);
                break;
            }
        }
    }
    if reset_at_unix.is_none()
        && let Some(raw) = headers.get("x-ratelimit-reset")
    {
        reset_at_unix = parse_absolute_text(raw);
    }
    let (account_window_open, account_window_spent) = unified_window_signals(&headers, json_text);
    let unified_status = headers
        .get("anthropic-ratelimit-unified-status")
        .map(|s| s.trim().to_ascii_lowercase());
    let unified_blocking = matches!(
        unified_status.as_deref(),
        Some("rejected") | Some("blocked")
    );
    if reset_at_unix.is_none()
        && unified_blocking
        && let Some(raw) = headers.get("anthropic-ratelimit-unified-reset")
    {
        reset_at_unix = parse_absolute_text(raw);
    }
    if reset_at_unix.is_none() {
        for name in [
            "x-ratelimit-reset-requests",
            "x-ratelimit-reset-tokens",
            "anthropic-ratelimit-requests-reset",
            "anthropic-ratelimit-tokens-reset",
        ] {
            if let Some(raw) = headers.get(name)
                && let Some(secs) = header_reset_seconds(raw, now)
            {
                reset_at_unix = Some(now + secs);
                break;
            }
        }
    }
    if reset_at_unix.is_none() && unified_blocking {
        let mut earliest: Option<f64> = None;
        for name in [
            "anthropic-ratelimit-unified-5h-reset",
            "anthropic-ratelimit-unified-7d-reset",
        ] {
            if let Some(raw) = headers.get(name)
                && let Some(epoch) = parse_absolute_text(raw)
                && epoch > now
            {
                earliest = Some(earliest.map_or(epoch, |b| b.min(epoch)));
            }
        }
        reset_at_unix = earliest;
    }
    if reset_at_unix.is_none() {
        reset_at_unix = reset_epoch_from_message(json_text, now);
    }
    AttemptSignals {
        provider_error_code,
        error_message,
        reset_at_unix,
        account_window_open,
        account_window_spent,
    }
}

impl PoolTransport {
    /// Build a pool from ordered rungs (primary first).
    pub fn new(entries: Vec<PoolEntry>) -> Result<Self, PoolError> {
        if entries.is_empty() {
            return Err(PoolError::EmptyPool);
        }
        Ok(PoolTransport {
            fallback_on_usage_window: false,
            entries,
            attempts: Arc::new(Mutex::new(Vec::new())),
            preferred_start: Mutex::new(None),
            call_order: Mutex::new(None),
        })
    }

    /// Explicit permission to advance after a Nous usage window is exhausted.
    pub fn with_usage_window_fallback(mut self, enabled: bool) -> Self {
        self.fallback_on_usage_window = enabled;
        self
    }

    /// Number of rungs.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the pool has no rungs (unreachable after `new`, kept
    /// for slice-style callers).
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Every recorded attempt, in order, across all calls.
    pub fn attempts(&self) -> Vec<AttemptRecord> {
        self.attempts
            .lock()
            .expect("pool attempt log poisoned")
            .clone()
    }

    /// Attempts for one pool call id.
    pub fn attempts_for_call(&self, call_id: &str) -> Vec<AttemptRecord> {
        self.attempts()
            .into_iter()
            .filter(|record| record.call_id == call_id)
            .collect()
    }

    /// Clear the attempt log.
    pub fn clear_attempts(&self) {
        self.attempts
            .lock()
            .expect("pool attempt log poisoned")
            .clear();
    }

    fn record(&self, record: AttemptRecord, local: &mut Option<&mut Vec<AttemptRecord>>) {
        if let Some(attempts) = local {
            attempts.push(record.clone());
        }
        self.attempts
            .lock()
            .expect("pool attempt log poisoned")
            .push(record);
    }

    /// Record the rung the next call should start at (`None` =
    /// rung 0). Out-of-range values clamp to rung 0 at call time.
    pub fn set_preferred_start(&self, start: Option<usize>) {
        *self
            .preferred_start
            .lock()
            .expect("pool preferred start poisoned") = start;
    }

    /// The recorded starting rung for the next call, when set.
    pub fn preferred_start(&self) -> Option<usize> {
        *self
            .preferred_start
            .lock()
            .expect("pool preferred start poisoned")
    }

    /// Set the explicit rung order for subsequent calls:
    /// `Some(indices)` tries exactly those rungs, in that order
    /// (out-of-range and duplicate indices dropped; an empty
    /// order fails every call with a named no-eligible-rung
    /// error and tries nothing). `None` restores the
    /// preferred-start walk. This sets the pool-wide default.
    pub fn set_call_order(&self, order: Option<Vec<usize>>) {
        *self
            .call_order
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = order;
    }

    /// The recorded explicit call order, when set.
    pub fn call_order(&self) -> Option<Vec<usize>> {
        self.call_order
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone()
    }

    /// Rung indices in the order the next call tries them: the
    /// explicit call order when set, else preferred start
    /// forward, then the skipped prefix (wrap).
    fn rung_order(&self) -> Vec<usize> {
        if let Some(order) = self.call_order() {
            return self.valid_rung_order(&order);
        }
        let start = self
            .preferred_start()
            .filter(|index| *index < self.entries.len())
            .unwrap_or(0);
        (start..self.entries.len()).chain(0..start).collect()
    }

    fn valid_rung_order(&self, order: &[usize]) -> Vec<usize> {
        let mut seen = std::collections::HashSet::new();
        order
            .iter()
            .copied()
            .filter(|index| *index < self.entries.len() && seen.insert(*index))
            .collect()
    }

    /// Complete using this request's eligible rungs and append its
    /// attempts to `attempts` as they finish. The default order
    /// and the attempt records of other requests are independent.
    pub async fn complete_in_order(
        &self,
        req: &NormalizedRequest,
        order: &[usize],
        attempts: &mut Vec<AttemptRecord>,
    ) -> Result<NormalizedResponse, TransportError> {
        self.complete_observed_in_order(req, None, order, attempts)
            .await
    }

    /// Complete using this request's eligible rungs and relay the
    /// serving provider's response metadata to the observer.
    pub async fn complete_observed_in_order(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn EventObserver>,
        order: &[usize],
        attempts: &mut Vec<AttemptRecord>,
    ) -> Result<NormalizedResponse, TransportError> {
        self.complete_ordered(req, observer, &self.valid_rung_order(order), Some(attempts))
            .await
    }

    /// Stream using this request's eligible rungs and append its
    /// attempts to `attempts` as they finish. Events are forwarded
    /// incrementally and failover is possible only before the
    /// serving rung emits an event.
    pub async fn stream_observed_in_order(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn EventObserver>,
        order: &[usize],
        attempts: &mut Vec<AttemptRecord>,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        self.stream_ordered(req, observer, &self.valid_rung_order(order), Some(attempts))
            .await
    }

    fn signals_for(error: &TransportError) -> AttemptSignals {
        attempt_signals(error, now_unix_f64())
    }

    fn outcome_for(&self, classified: &ClassifiedError, has_next_rung: bool) -> AttemptOutcome {
        let reason = classified.reason;
        let status_code = classified.status_code;
        if has_next_rung
            && (pool_advances(classified)
                || (reason == FailoverReason::UsageWindow && self.fallback_on_usage_window))
        {
            AttemptOutcome::Advanced {
                reason,
                status_code,
            }
        } else {
            AttemptOutcome::Stopped {
                reason,
                status_code,
            }
        }
    }
}

/// Counting relay for rung stream events: forwards each event to
/// the caller's observer as it arrives. Count events even without
/// a downstream observer so a partially served request never
/// starts again on another rung.
struct CountingObserver<'a> {
    inner: Option<&'a dyn EventObserver>,
    started: std::sync::atomic::AtomicBool,
}

impl EventObserver for CountingObserver<'_> {
    fn on_event(&self, event: &NormalizedEvent) {
        self.started
            .store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(observe) = self.inner {
            observe.on_event(event);
        }
    }

    fn on_response_metadata(
        &self,
        usage: Option<&serde_json::Value>,
        reasoning: &[serde_json::Value],
    ) {
        if let Some(observe) = self.inner {
            observe.on_response_metadata(usage, reasoning);
        }
    }
}

#[async_trait::async_trait]
impl Transport for PoolTransport {
    async fn complete(
        &self,
        req: &NormalizedRequest,
    ) -> Result<NormalizedResponse, TransportError> {
        self.complete_observed(req, None).await
    }

    async fn complete_observed(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn EventObserver>,
    ) -> Result<NormalizedResponse, TransportError> {
        self.complete_ordered(req, observer, &self.rung_order(), None)
            .await
    }

    async fn stream(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        self.stream_observed(req, None).await
    }

    async fn stream_observed(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn EventObserver>,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        self.stream_ordered(req, observer, &self.rung_order(), None)
            .await
    }
}

impl PoolTransport {
    async fn complete_ordered(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn EventObserver>,
        order: &[usize],
        mut attempts: Option<&mut Vec<AttemptRecord>>,
    ) -> Result<NormalizedResponse, TransportError> {
        let call_id = hermes_contracts::Uuid::new_v4().to_string();
        if order.is_empty() {
            return Err(TransportError::Provider(
                "credential pool: no eligible rung available \
                 (every credential is dead or cooling down)"
                    .to_owned(),
            ));
        }
        let last_position = order.len() - 1;
        for (position, &index) in order.iter().enumerate() {
            let entry = &self.entries[index];
            let rung_request = entry.request_for(req);
            let model_sent = rung_request.model.clone();
            match entry
                .transport
                .complete_observed(&rung_request, observer)
                .await
            {
                Ok(response) => {
                    self.record(
                        AttemptRecord {
                            call_id: call_id.clone(),
                            rung_index: index,
                            provider: entry.provider.clone(),
                            model: model_sent,
                            credential_label: entry.credential_label.clone(),
                            complete: true,
                            outcome: AttemptOutcome::Success,
                            provider_error_code: None,
                            error_message: None,
                            reset_at_unix: None,
                            account_window_open: false,
                            account_window_spent: false,
                        },
                        &mut attempts,
                    );
                    return Ok(response);
                }
                Err(error) => {
                    let classified = classify_transport_error(&error, &entry.provider);
                    let outcome = self.outcome_for(&classified, position < last_position);
                    let advanced = matches!(outcome, AttemptOutcome::Advanced { .. });
                    let signals = Self::signals_for(&error);
                    self.record(
                        AttemptRecord {
                            call_id: call_id.clone(),
                            rung_index: index,
                            provider: entry.provider.clone(),
                            model: model_sent,
                            credential_label: entry.credential_label.clone(),
                            complete: true,
                            outcome,
                            provider_error_code: signals.provider_error_code,
                            error_message: signals.error_message,
                            reset_at_unix: signals.reset_at_unix,
                            account_window_open: signals.account_window_open,
                            account_window_spent: signals.account_window_spent,
                        },
                        &mut attempts,
                    );
                    if advanced {
                        continue;
                    }
                    return Err(sanitize_transport_error(error));
                }
            }
        }
        unreachable!("pool has at least one rung and every path returns")
    }

    async fn stream_ordered(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn EventObserver>,
        order: &[usize],
        mut attempts: Option<&mut Vec<AttemptRecord>>,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        let call_id = hermes_contracts::Uuid::new_v4().to_string();
        if order.is_empty() {
            return Err(TransportError::Provider(
                "credential pool: no eligible rung available \
                 (every credential is dead or cooling down)"
                    .to_owned(),
            ));
        }
        let last_position = order.len() - 1;
        for (position, &index) in order.iter().enumerate() {
            let entry = &self.entries[index];
            let rung_request = entry.request_for(req);
            let model_sent = rung_request.model.clone();
            let counting = CountingObserver {
                inner: observer,
                started: std::sync::atomic::AtomicBool::new(false),
            };
            let rung_observed: &dyn EventObserver = &counting;
            match entry
                .transport
                .stream_observed(&rung_request, Some(rung_observed))
                .await
            {
                Ok(events) => {
                    self.record(
                        AttemptRecord {
                            call_id: call_id.clone(),
                            rung_index: index,
                            provider: entry.provider.clone(),
                            model: model_sent,
                            credential_label: entry.credential_label.clone(),
                            complete: false,
                            outcome: AttemptOutcome::Success,
                            provider_error_code: None,
                            error_message: None,
                            reset_at_unix: None,
                            account_window_open: false,
                            account_window_spent: false,
                        },
                        &mut attempts,
                    );
                    return Ok(events);
                }
                Err(error) => {
                    let classified = classify_transport_error(&error, &entry.provider);
                    let output_started =
                        counting.started.load(std::sync::atomic::Ordering::Relaxed);
                    let outcome = if output_started {
                        AttemptOutcome::Stopped {
                            reason: classified.reason,
                            status_code: classified.status_code,
                        }
                    } else {
                        self.outcome_for(&classified, position < last_position)
                    };
                    let advanced = matches!(outcome, AttemptOutcome::Advanced { .. });
                    let signals = Self::signals_for(&error);
                    self.record(
                        AttemptRecord {
                            call_id: call_id.clone(),
                            rung_index: index,
                            provider: entry.provider.clone(),
                            model: model_sent,
                            credential_label: entry.credential_label.clone(),
                            complete: false,
                            outcome,
                            provider_error_code: signals.provider_error_code,
                            error_message: signals.error_message,
                            reset_at_unix: signals.reset_at_unix,
                            account_window_open: signals.account_window_open,
                            account_window_spent: signals.account_window_spent,
                        },
                        &mut attempts,
                    );
                    if advanced {
                        continue;
                    }
                    return Err(sanitize_transport_error(error));
                }
            }
        }
        unreachable!("pool has at least one rung and every path returns")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_llm::{FakeStep, FakeTransport};

    fn req(model: &str) -> NormalizedRequest {
        NormalizedRequest::new(
            model,
            vec![serde_json::json!({"role": "user", "content": "hi"})],
        )
    }

    fn fake_with_error(error: TransportError) -> (FakeTransport, Arc<dyn Transport>) {
        let fake = FakeTransport::from_steps(vec![FakeStep::Error(error)]);
        let transport: Arc<dyn Transport> = Arc::new(fake.clone());
        (fake, transport)
    }

    #[test]
    fn empty_pool_rejected() {
        assert_eq!(
            PoolTransport::new(Vec::new()).unwrap_err(),
            PoolError::EmptyPool
        );
    }

    #[tokio::test]
    async fn usage_window_stops_before_a_paid_fallback_by_default() {
        for stream in [false, true] {
            for body in [
                r#"{"code":"usage_window_and_credits_exhausted","message":"usage limit, try again in 5 minutes"}"#,
                r#"{"error":{"code":"usage_window_and_credits_exhausted","message":"rate limit"}} __rate_headers__ x-reset=30"#,
            ] {
                let error = TransportError::Provider(format!("HTTP 402: {body}"));
                let verdict = classify_transport_error(&error, "nous");
                assert!(!pool_advances(&verdict));
                assert!(!verdict.retryable);
                assert_eq!(verdict.reason.as_str(), "usage_window");
                let (_, primary) = fake_with_error(error);
                let fallback =
                    FakeTransport::from_responses(vec![NormalizedResponse::text("charged")]);
                let pool = PoolTransport::new(vec![
                    PoolEntry::new("nous", primary),
                    PoolEntry::new("openai", Arc::new(fallback.clone())),
                ])
                .unwrap();
                let request = req("m");
                if stream {
                    pool.stream(&request).await.unwrap_err();
                } else {
                    pool.complete(&request).await.unwrap_err();
                }
                assert_eq!(fallback.request_count(), 0);
                assert_eq!(pool.attempts().len(), 1);
            }
        }
        let (_, primary) = fake_with_error(TransportError::Provider(
            r#"HTTP 402 Payment Required: {"code":"usage_window_and_credits_exhausted"}"#
                .to_owned(),
        ));
        let fallback = FakeTransport::new();
        fallback.script_stream([Ok(vec![])]);
        let pool = PoolTransport::new(vec![
            PoolEntry::new("nous", primary),
            PoolEntry::new("openai", Arc::new(fallback.clone())),
        ])
        .unwrap()
        .with_usage_window_fallback(true);
        pool.stream(&req("m")).await.expect("explicit opt-in");
        assert_eq!(fallback.request_count(), 1);
        assert_eq!(pool.attempts().len(), 2);
        for body in [
            r#"HTTP 402: {"message":"usage_window_and_credits_exhausted"}"#,
            r#"HTTP 402: {"code":"different"}"#,
            r#"HTTP 429: {"code":"usage_window_and_credits_exhausted"}"#,
        ] {
            assert!(pool_advances(&classify_transport_error(
                &TransportError::Provider(body.to_owned()),
                "nous"
            )));
        }
    }

    #[tokio::test]
    async fn advances_on_provider_error_in_ladder_order() {
        let (primary, primary_t) =
            fake_with_error(TransportError::Provider("HTTP 500: boom".to_owned()));
        let (secondary, secondary_t) =
            fake_with_error(TransportError::Provider("HTTP 429: rate limit".to_owned()));
        let fallback = FakeTransport::from_responses(vec![NormalizedResponse::text("ok")]);
        let fallback_t: Arc<dyn Transport> = Arc::new(fallback.clone());
        let pool = PoolTransport::new(vec![
            PoolEntry::new("openai", primary_t).with_model("primary-model"),
            PoolEntry::new("anthropic", secondary_t).with_model("secondary-model"),
            PoolEntry::new("google", fallback_t),
        ])
        .unwrap();

        let response = pool.complete(&req("requested")).await.unwrap();
        assert_eq!(response.text, "ok");
        // Each rung saw its own model override; primary rung of the
        // last entry passes the request model through.
        assert_eq!(primary.requests()[0].model, "primary-model");
        assert_eq!(secondary.requests()[0].model, "secondary-model");
        assert_eq!(fallback.requests()[0].model, "requested");

        let attempts = pool.attempts();
        assert_eq!(attempts.len(), 3);
        assert_eq!(attempts[0].provider, "openai");
        assert_eq!(attempts[0].model, "primary-model");
        assert_eq!(
            attempts[0].outcome,
            AttemptOutcome::Advanced {
                reason: FailoverReason::ServerError,
                status_code: Some(500)
            }
        );
        assert_eq!(
            attempts[1].outcome,
            AttemptOutcome::Advanced {
                reason: FailoverReason::RateLimit,
                status_code: Some(429)
            }
        );
        assert_eq!(attempts[2].outcome, AttemptOutcome::Success);
        assert!(attempts.iter().all(|a| a.call_id == attempts[0].call_id));
        assert_eq!(pool.attempts_for_call(&attempts[0].call_id).len(), 3);
    }

    #[tokio::test]
    async fn auth_error_advances_to_next_credential_rung() {
        let (first, first_t) =
            fake_with_error(TransportError::Provider("HTTP 401: bad key".to_owned()));
        let second = FakeTransport::from_responses(vec![NormalizedResponse::text("second key")]);
        let second_t: Arc<dyn Transport> = Arc::new(second.clone());
        let pool = PoolTransport::new(vec![
            PoolEntry::new("openai", first_t).with_credential_label("key-a"),
            PoolEntry::new("openai", second_t).with_credential_label("key-b"),
        ])
        .unwrap();

        let response = pool.complete(&req("m")).await.unwrap();
        assert_eq!(response.text, "second key");
        assert_eq!(first.request_count(), 1);
        let attempts = pool.attempts();
        assert_eq!(attempts[0].credential_label.as_deref(), Some("key-a"));
        assert_eq!(
            attempts[0].outcome,
            AttemptOutcome::Advanced {
                reason: FailoverReason::Auth,
                status_code: Some(401)
            }
        );
        assert_eq!(attempts[1].credential_label.as_deref(), Some("key-b"));
    }

    #[tokio::test]
    async fn stops_on_compress_verdict_without_touching_next_rung() {
        let (primary, primary_t) = fake_with_error(TransportError::Provider(
            "HTTP 413: request entity too large".to_owned(),
        ));
        let (secondary, secondary_t) =
            fake_with_error(TransportError::Provider("HTTP 500: boom".to_owned()));
        let pool = PoolTransport::new(vec![
            PoolEntry::new("openai", primary_t),
            PoolEntry::new("anthropic", secondary_t),
        ])
        .unwrap();

        let error = pool.complete(&req("m")).await.unwrap_err();
        assert_eq!(
            error,
            TransportError::Provider("HTTP 413: request entity too large".to_owned())
        );
        assert_eq!(primary.request_count(), 1);
        assert_eq!(secondary.request_count(), 0, "pool must stop, not advance");
        let attempts = pool.attempts();
        assert_eq!(attempts.len(), 1);
        assert_eq!(
            attempts[0].outcome,
            AttemptOutcome::Stopped {
                reason: FailoverReason::PayloadTooLarge,
                status_code: Some(413)
            }
        );
    }

    #[tokio::test]
    async fn exhaustion_returns_last_error_after_trying_every_rung() {
        let mut entries = Vec::new();
        let mut fakes = Vec::new();
        for (provider, code) in [("openai", 500), ("anthropic", 503), ("google", 429)] {
            let body = if code == 429 { "rate limit" } else { "boom" };
            let (fake, transport) =
                fake_with_error(TransportError::Provider(format!("HTTP {code}: {body}")));
            fakes.push(fake);
            entries.push(PoolEntry::new(provider, transport));
        }
        let pool = PoolTransport::new(entries).unwrap();
        let error = pool.complete(&req("m")).await.unwrap_err();
        assert_eq!(error.to_string(), "provider error: HTTP 429: rate limit");
        assert!(fakes.iter().all(|f| f.request_count() == 1));
        let attempts = pool.attempts();
        assert_eq!(attempts.len(), 3);
        assert!(matches!(
            attempts[2].outcome,
            AttemptOutcome::Stopped { .. }
        ));
    }

    #[tokio::test]
    async fn stream_walks_the_same_ladder() {
        let (primary, primary_t) =
            fake_with_error(TransportError::Transport("connection reset".to_owned()));
        let events = vec![
            NormalizedEvent::TextDelta("hi".to_owned()),
            NormalizedEvent::Finish {
                reason: Some("stop".to_owned()),
            },
        ];
        let secondary = FakeTransport::from_steps(vec![FakeStep::Stream(events.clone())]);
        let secondary_t: Arc<dyn Transport> = Arc::new(secondary.clone());
        let pool = PoolTransport::new(vec![
            PoolEntry::new("openai", primary_t),
            PoolEntry::new("anthropic", secondary_t),
        ])
        .unwrap();

        let got = pool.stream(&req("m")).await.unwrap();
        assert_eq!(got, events);
        assert_eq!(primary.request_count(), 1);
        let attempts = pool.attempts();
        assert_eq!(attempts.len(), 2);
        assert!(!attempts[0].complete);
        assert_eq!(
            attempts[0].outcome,
            AttemptOutcome::Advanced {
                reason: FailoverReason::Timeout,
                status_code: None
            }
        );
    }

    #[tokio::test]
    async fn exhaustion_error_is_sanitized_at_the_pool_boundary() {
        // The last rung's raw error embeds a credential-bearing URL
        // (userinfo + query key), a bearer token, and an sk- token.
        // None of those substrings may cross the pool boundary.
        let (_primary, primary_t) =
            fake_with_error(TransportError::Provider("HTTP 500: boom".to_owned()));
        let (_last, last_t) = fake_with_error(TransportError::Transport(
            "error sending request for url (https://user:p4ssw0rd@api.example.com/v1/chat?api_key=TOPSECRET111) \
             Authorization: Bearer TOPSECRET222 sk-liveTOPSECRET333"
                .to_owned(),
        ));
        let pool = PoolTransport::new(vec![
            PoolEntry::new("openai", primary_t),
            PoolEntry::new("anthropic", last_t),
        ])
        .unwrap();

        let error = pool.complete(&req("m")).await.unwrap_err();
        let text = error.to_string();
        for secret in [
            "p4ssw0rd",
            "TOPSECRET111",
            "TOPSECRET222",
            "TOPSECRET333",
            "user:",
            "api.example.com",
        ] {
            assert!(!text.contains(secret), "secret {secret:?} leaked: {text}");
        }
        assert!(text.contains("[redacted-url]"), "{text}");
        assert!(text.contains("[redacted]"), "{text}");
    }

    #[tokio::test]
    async fn stopped_error_is_sanitized_without_advancing() {
        // A no-fallback verdict stops the ladder; its returned
        // error is sanitized too, and the next rung stays untouched.
        let (_primary, primary_t) = fake_with_error(TransportError::Provider(
            "HTTP 413: payload at https://user:p4ssw0rd@api.example.com/x?token=TOPSECRET999 too large"
                .to_owned(),
        ));
        let (secondary, secondary_t) =
            fake_with_error(TransportError::Provider("HTTP 500: boom".to_owned()));
        let pool = PoolTransport::new(vec![
            PoolEntry::new("openai", primary_t),
            PoolEntry::new("anthropic", secondary_t),
        ])
        .unwrap();

        let error = pool.complete(&req("m")).await.unwrap_err();
        let text = error.to_string();
        assert!(!text.contains("p4ssw0rd"), "{text}");
        assert!(!text.contains("TOPSECRET999"), "{text}");
        assert!(text.starts_with("provider error: HTTP 413:"), "{text}");
        assert_eq!(secondary.request_count(), 0, "pool must stop, not advance");
    }

    fn outcome(status_code: Option<u16>) -> FailureOutcome {
        FailureOutcome {
            status_code,
            ..Default::default()
        }
    }

    fn state(id: &str, priority: i64) -> PoolEntryState {
        PoolEntryState::new(id, priority)
    }

    #[test]
    fn strategy_parse_table() {
        assert_eq!(PoolStrategy::parse(None), PoolStrategy::FillFirst);
        assert_eq!(PoolStrategy::parse(Some("")), PoolStrategy::FillFirst);
        assert_eq!(PoolStrategy::parse(Some("  ")), PoolStrategy::FillFirst);
        assert_eq!(PoolStrategy::parse(Some("bogus")), PoolStrategy::FillFirst);
        assert_eq!(
            PoolStrategy::parse(Some("fill_first")),
            PoolStrategy::FillFirst
        );
        assert_eq!(
            PoolStrategy::parse(Some(" ROUND_ROBIN ")),
            PoolStrategy::RoundRobin
        );
        assert_eq!(PoolStrategy::parse(Some("Random")), PoolStrategy::Random);
        assert_eq!(
            PoolStrategy::parse(Some("least_used")),
            PoolStrategy::LeastUsed
        );
        assert_eq!(PoolStrategy::FillFirst.as_str(), "fill_first");
        assert_eq!(PoolStrategy::RoundRobin.as_str(), "round_robin");
        assert_eq!(PoolStrategy::Random.as_str(), "random");
        assert_eq!(PoolStrategy::LeastUsed.as_str(), "least_used");
        assert_eq!(PoolStrategy::default(), PoolStrategy::FillFirst);
    }

    #[test]
    fn fill_first_pick_is_priority_order_not_slice_order() {
        let entries = vec![state("b", 1), state("a", 0), state("c", 2)];
        assert_eq!(
            ordered_indices(&entries, 100.0, None, PoolStrategy::FillFirst),
            vec![1, 0, 2]
        );
        assert_eq!(
            strategy_pick(&entries, 100.0, None, PoolStrategy::FillFirst),
            Some(1)
        );
        assert_eq!(
            strategy_pick(&entries, 100.0, None, PoolStrategy::RoundRobin),
            Some(1)
        );
    }

    #[test]
    fn least_used_picks_lowest_count_then_priority() {
        // Mirror of test_credential_pool.py:1221: key-b (count 10) beats
        // priority-0 key-a (count 100).
        let mut a = state("key-a", 0);
        a.request_count = 100;
        let mut b = state("key-b", 1);
        b.request_count = 10;
        let entries = vec![a, b];
        assert_eq!(
            strategy_pick(&entries, 0.0, None, PoolStrategy::LeastUsed),
            Some(1)
        );
        // Tie-break is priority, not recency.
        let mut tied = entries.clone();
        tied[1].request_count = 100;
        assert_eq!(
            strategy_pick(&tied, 0.0, None, PoolStrategy::LeastUsed),
            Some(0)
        );
    }

    #[test]
    fn random_pick_only_among_available() {
        let mut entries = vec![state("a", 0), state("b", 1), state("c", 2)];
        entries[2].status = CredentialStatus::Dead;
        let marked = mark_failure(
            &mut entries,
            0,
            &FailureOutcome {
                status_code: Some(429),
                reset_at: Some(10_000.0),
                ..Default::default()
            },
            100.0,
        );
        assert_eq!(marked, 1);
        assert_eq!(available_indices(&entries, 100.0, None), vec![1]);
        for _ in 0..32 {
            assert_eq!(
                strategy_pick(&entries, 100.0, None, PoolStrategy::Random),
                Some(1)
            );
        }
        // With two available, every pick is an available index.
        entries[0].status = CredentialStatus::Ok;
        entries[0].last_error_reset_at = None;
        for _ in 0..32 {
            let picked = strategy_pick(&entries, 100.0, None, PoolStrategy::Random).unwrap();
            assert!(picked == 0 || picked == 1, "picked unavailable {picked}");
        }
        assert_eq!(strategy_pick(&[], 0.0, None, PoolStrategy::Random), None);
    }

    #[test]
    fn round_robin_record_pick_renumbers_and_cycles() {
        let mut entries = vec![state("A", 0), state("B", 1)];
        assert!(record_pick(
            &mut entries,
            0,
            2,
            PoolStrategy::RoundRobin,
            true
        ));
        assert_eq!(entries[0].id, "B");
        assert_eq!(entries[0].priority, 0);
        assert_eq!(entries[1].id, "A");
        assert_eq!(entries[1].priority, 1);
        assert_eq!(entries[1].request_count, 1);
        assert!(record_pick(
            &mut entries,
            0,
            2,
            PoolStrategy::RoundRobin,
            true
        ));
        assert_eq!(entries[0].id, "A");
        assert_eq!(entries[0].priority, 0);
        assert_eq!(entries[1].id, "B");
        assert_eq!(entries[1].priority, 1);
        assert_eq!(entries[0].request_count, 1);
        assert_eq!(entries[1].request_count, 1);
    }

    #[test]
    fn record_pick_counts_every_strategy_and_reports_persistence() {
        for strategy in [
            PoolStrategy::FillFirst,
            PoolStrategy::Random,
            PoolStrategy::LeastUsed,
        ] {
            let mut entries = vec![state("a", 0), state("b", 1)];
            assert!(
                record_pick(&mut entries, 1, 2, strategy, true),
                "{strategy:?}"
            );
            assert_eq!(entries[1].request_count, 1, "{strategy:?}");
            assert_eq!(entries[1].priority, 1, "no renumber off round-robin");
        }
        // count=false off round-robin: nothing changed, no persistence.
        let mut entries = vec![state("a", 0), state("b", 1)];
        assert!(!record_pick(
            &mut entries,
            0,
            2,
            PoolStrategy::FillFirst,
            false
        ));
        assert_eq!(entries[0].request_count, 0);
        // count=false round-robin still rotates and needs persistence.
        assert!(record_pick(
            &mut entries,
            0,
            2,
            PoolStrategy::RoundRobin,
            false
        ));
        assert_eq!(entries[0].id, "b");
        assert_eq!(entries[0].request_count, 0);
        // Out-of-range pick changes nothing.
        let before = entries.clone();
        assert!(!record_pick(
            &mut entries,
            99,
            2,
            PoolStrategy::RoundRobin,
            true
        ));
        assert_eq!(entries, before);
    }

    #[test]
    fn ttl_table_rows() {
        let t =
            |code, sole, reason, kind, strikes| exhausted_ttl(code, sole, reason, kind, strikes);
        assert_eq!(t(Some(401), false, None, None, None), 300.0);
        assert_eq!(t(Some(401), true, None, None, None), 300.0);
        assert_eq!(t(Some(429), false, None, None, None), 3600.0);
        assert_eq!(t(Some(500), false, None, None, None), 3600.0);
        assert_eq!(t(None, false, None, None, None), 3600.0);
        // Sole non-billing caps to 60s; billing keeps the full bench.
        assert_eq!(t(Some(429), true, None, None, None), 60.0);
        assert_eq!(t(Some(403), true, None, None, None), 60.0);
        assert_eq!(t(Some(402), true, None, None, None), 3600.0);
        assert_eq!(t(Some(403), true, Some("billing"), None, None), 3600.0);
        // Unverified billing is short even with siblings, except true 402.
        assert_eq!(
            t(Some(400), false, Some("billing_unverified"), None, None),
            60.0
        );
        assert_eq!(
            t(Some(402), false, Some("billing_unverified"), None, None),
            3600.0
        );
        assert_eq!(t(Some(400), false, Some("billing"), None, None), 3600.0);
    }

    #[test]
    fn reset_at_wins_over_ttl() {
        let mut entries = vec![state("a", 0), state("b", 1)];
        mark_failure(
            &mut entries,
            0,
            &FailureOutcome {
                status_code: Some(429),
                reset_at: Some(9_000.0),
                ..Default::default()
            },
            1_000.0,
        );
        assert_eq!(entries[0].last_error_reset_at, Some(9_000.0));
        assert_eq!(entries[0].exhausted_until(false), Some(9_000.0));
        assert_eq!(entries[0].cooldown_kind, Some(CooldownKind::Window));
    }

    #[test]
    fn transient_strikes_back_off_30_120_300_and_reset_after_quiet() {
        assert_eq!(transient_bench_seconds(None), 30.0);
        assert_eq!(transient_bench_seconds(Some(0)), 30.0);
        assert_eq!(transient_bench_seconds(Some(1)), 30.0);
        assert_eq!(transient_bench_seconds(Some(2)), 120.0);
        assert_eq!(transient_bench_seconds(Some(3)), 300.0);
        assert_eq!(transient_bench_seconds(Some(99)), 300.0);
        assert_eq!(next_transient_strike(Some(0.0), Some(2), 900.0), 3);
        assert_eq!(next_transient_strike(Some(0.0), Some(2), 901.0), 1);
        assert_eq!(next_transient_strike(None, Some(2), 100.0), 1);
        assert_eq!(
            exhausted_ttl(
                Some(429),
                true,
                None,
                Some(CooldownKind::Transient),
                Some(2)
            ),
            60.0
        );
        // End to end through marking: strikes 1, 2, 3 size the bench.
        let mut entries = vec![state("a", 0), state("b", 1)];
        let plain = FailureOutcome {
            status_code: Some(429),
            reason: Some("rate limit exceeded".to_owned()),
            ..Default::default()
        };
        for (now, strikes, bench) in [(1_000.0, 1, 30.0), (1_100.0, 2, 120.0), (1_200.0, 3, 300.0)]
        {
            mark_failure(&mut entries, 0, &plain, now);
            assert_eq!(entries[0].transient_strikes, Some(strikes));
            assert_eq!(entries[0].cooldown_kind, Some(CooldownKind::Transient));
            assert_eq!(entries[0].exhausted_until(false), Some(now + bench));
        }
        // A reset further out than the transient bench is dropped.
        let mut entries = vec![state("a", 0), state("b", 1)];
        mark_failure(
            &mut entries,
            0,
            &FailureOutcome {
                account_window_open: true,
                reset_at: Some(100_000.0),
                ..plain.clone()
            },
            1_000.0,
        );
        assert_eq!(entries[0].last_error_reset_at, None);
        assert_eq!(entries[0].exhausted_until(false), Some(1_030.0));
    }

    #[test]
    fn terminal_reasons_on_401_mark_dead_generic_401_stays_exhausted() {
        for reason in TERMINAL_AUTH_REASONS {
            let mut entries = vec![state("a", 0), state("b", 1)];
            mark_failure(
                &mut entries,
                0,
                &FailureOutcome {
                    status_code: Some(401),
                    reason: Some(reason.to_owned()),
                    ..Default::default()
                },
                500.0,
            );
            assert_eq!(
                entries[0].status,
                CredentialStatus::Dead,
                "{reason} must be DEAD"
            );
            assert_eq!(entries[0].exhausted_until(false), None);
            assert!(!entries[0].is_available_at(1_000_000_000.0, false, None));
        }
        // Generic 401 stays EXHAUSTED on the 300s TTL.
        let mut entries = vec![state("a", 0), state("b", 1)];
        mark_failure(
            &mut entries,
            0,
            &FailureOutcome {
                status_code: Some(401),
                reason: Some("bad key".to_owned()),
                ..Default::default()
            },
            500.0,
        );
        assert_eq!(entries[0].status, CredentialStatus::Exhausted);
        assert_eq!(entries[0].exhausted_until(false), Some(800.0));
        // A terminal reason off 401 is not terminal.
        assert!(!is_terminal_auth_failure(Some(403), Some("invalid_token")));
        assert!(is_terminal_auth_failure(Some(401), Some(" Token_Revoked ")));
        // Persist-failed is terminal on any status.
        let mut entries = vec![state("a", 0), state("b", 1)];
        mark_failure(
            &mut entries,
            0,
            &FailureOutcome {
                reason: Some(CREDENTIAL_PERSIST_FAILED_REASON.to_owned()),
                ..Default::default()
            },
            0.0,
        );
        assert_eq!(entries[0].status, CredentialStatus::Dead);
    }

    #[test]
    fn exhausted_until_expiry_clears_to_available() {
        let mut entries = vec![state("a", 0), state("b", 1)];
        mark_failure(&mut entries, 0, &outcome(Some(500)), 1_000.0);
        assert!(!entries[0].is_available_at(1_000.0 + 3_599.0, false, None));
        assert!(entries[0].is_available_at(1_000.0 + 3_600.0, false, None));
        assert!(entries[0].clear_if_expired(1_000.0 + 3_600.0, false));
        assert_eq!(entries[0].status, CredentialStatus::Ok);
        assert_eq!(entries[0].last_error_code, None);
        assert_eq!(entries[0].last_status_at, None);
        // Sole credential: kindless bench is the 60s cap.
        let mut solo = vec![state("only", 0)];
        mark_failure(&mut solo, 0, &outcome(Some(403)), 0.0);
        assert!(is_sole_credential(&solo));
        assert_eq!(solo[0].exhausted_until(true), Some(60.0));
        // One DEAD sibling still reads sole (<= 1 non-DEAD).
        let mut mixed = vec![state("a", 0), state("b", 1)];
        mixed[1].status = CredentialStatus::Dead;
        assert!(is_sole_credential(&mixed));
        mixed[1].status = CredentialStatus::Ok;
        assert!(!is_sole_credential(&mixed));
    }

    #[test]
    fn bench_kind_classification() {
        let kind = |o: &FailureOutcome| bench_kind(o);
        assert_eq!(
            kind(&FailureOutcome {
                status_code: Some(429),
                account_window_open: true,
                reset_at: Some(9.0),
                ..Default::default()
            }),
            Some(CooldownKind::Transient)
        );
        assert_eq!(
            kind(&FailureOutcome {
                status_code: Some(429),
                reset_at: Some(9.0),
                ..Default::default()
            }),
            Some(CooldownKind::Window)
        );
        assert_eq!(kind(&outcome(Some(402))), Some(CooldownKind::Quota));
        assert_eq!(
            kind(&FailureOutcome {
                status_code: Some(403),
                failure_reason: Some("billing".to_owned()),
                ..Default::default()
            }),
            Some(CooldownKind::Quota)
        );
        assert_eq!(
            kind(&FailureOutcome {
                status_code: Some(402),
                failure_reason: Some("usage_window".to_owned()),
                ..Default::default()
            }),
            Some(CooldownKind::Quota)
        );
        assert_eq!(
            kind(&FailureOutcome {
                status_code: Some(400),
                failure_reason: Some("billing_unverified".to_owned()),
                ..Default::default()
            }),
            None
        );
        assert_eq!(kind(&outcome(Some(500))), None);
        assert_eq!(
            kind(&FailureOutcome {
                status_code: Some(429),
                reason: Some("quota exceeded".to_owned()),
                ..Default::default()
            }),
            Some(CooldownKind::Quota)
        );
        assert_eq!(
            kind(&FailureOutcome {
                status_code: Some(429),
                reason: Some("Too many requests".to_owned()),
                ..Default::default()
            }),
            Some(CooldownKind::Transient)
        );
        assert_eq!(
            kind(&FailureOutcome {
                status_code: Some(429),
                reason: Some("server overloaded".to_owned()),
                ..Default::default()
            }),
            Some(CooldownKind::Transient)
        );
        assert!(!names_quota_exhaustion(""));
        assert!(names_quota_exhaustion("insufficient credits"));
        assert!(!names_quota_exhaustion("rate limit exceeded"));
    }

    #[test]
    fn shorter_model_cooldown_preserves_the_kind_of_the_later_expiry() {
        let mut entries = vec![state("a", 0), state("b", 1)];
        let model = "claude-x";
        let long_expiry = mark_model_cooldown(
            &mut entries,
            0,
            model,
            &FailureOutcome {
                status_code: Some(429),
                reset_at: Some(5_000.0),
                ..Default::default()
            },
            1_000.0,
        )
        .unwrap();
        let short_expiry = mark_model_cooldown(
            &mut entries,
            0,
            model,
            &FailureOutcome {
                status_code: Some(429),
                reason: Some("rate limit exceeded".to_owned()),
                ..Default::default()
            },
            1_001.0,
        )
        .unwrap();
        assert!(short_expiry < long_expiry);
        assert_eq!(entries[0].model_cooldowns[model], long_expiry);
        assert_eq!(entries[0].model_cooldown_kinds[model], CooldownKind::Window);
    }

    #[test]
    fn model_cooldown_kinds_and_caps() {
        // Window cap 8d over a far-out reset; credential stays healthy.
        let mut entries = vec![state("a", 0), state("b", 1)];
        let until = mark_model_cooldown(
            &mut entries,
            0,
            "claude-x",
            &FailureOutcome {
                status_code: Some(429),
                reset_at: Some(100_000_000.0),
                ..Default::default()
            },
            1_000.0,
        )
        .unwrap();
        assert_eq!(until, 1_000.0 + MODEL_WINDOW_COOLDOWN_CAP_SECONDS);
        assert_eq!(entries[0].status, CredentialStatus::Ok);
        assert_eq!(
            entries[0].model_cooldown_kinds["claude-x"],
            CooldownKind::Window
        );
        assert!(!entries[0].is_available_at(2_000.0, false, Some("claude-x")));
        assert!(entries[0].is_available_at(2_000.0, false, Some("other")));
        assert!(!entries[0].is_available_at(2_000.0, false, None));
        // Usage-window cap 32d, quota kind.
        let mut entries = vec![state("a", 0), state("b", 1)];
        let until = mark_model_cooldown(
            &mut entries,
            0,
            "m1",
            &FailureOutcome {
                status_code: Some(402),
                reset_at: Some(100_000_000.0),
                failure_reason: Some("usage_window".to_owned()),
                ..Default::default()
            },
            1_000.0,
        )
        .unwrap();
        assert_eq!(until, 1_000.0 + MODEL_USAGE_WINDOW_CAP_SECONDS);
        // A named reset sizes the kind as Window (bench_kind order);
        // the 32d cap follows the usage-window failure reason.
        assert_eq!(entries[0].model_cooldown_kinds["m1"], CooldownKind::Window);
        // Without a reset, usage_window is a Quota bench.
        let mut entries = vec![state("a", 0), state("b", 1)];
        let until = mark_model_cooldown(
            &mut entries,
            0,
            "m1",
            &FailureOutcome {
                status_code: Some(402),
                failure_reason: Some("usage_window".to_owned()),
                ..Default::default()
            },
            1_000.0,
        )
        .unwrap();
        assert_eq!(until, 1_000.0 + 3600.0);
        assert_eq!(entries[0].model_cooldown_kinds["m1"], CooldownKind::Quota);
        // Entitlement: 365d, never blocks a model-less caller.
        let mut entries = vec![state("a", 0), state("b", 1)];
        let until = mark_model_cooldown(
            &mut entries,
            0,
            "paid-only",
            &FailureOutcome {
                status_code: Some(400),
                failure_reason: Some("model_entitlement".to_owned()),
                ..Default::default()
            },
            1_000.0,
        )
        .unwrap();
        assert_eq!(until, 1_000.0 + MODEL_ENTITLEMENT_BENCH_SECONDS);
        assert_eq!(
            entries[0].model_cooldown_kinds["paid-only"],
            CooldownKind::Entitlement
        );
        assert!(entries[0].is_entitlement_bench("paid-only", until, 2_000.0));
        assert!(entries[0].is_available_at(2_000.0, false, None));
        assert!(!entries[0].is_available_at(2_000.0, false, Some("paid-only")));
        // Transient model bench: short backoff with a strike recorded.
        let mut entries = vec![state("a", 0), state("b", 1)];
        let until = mark_model_cooldown(
            &mut entries,
            0,
            "m1",
            &FailureOutcome {
                status_code: Some(429),
                reason: Some("rate limit exceeded".to_owned()),
                ..Default::default()
            },
            1_000.0,
        )
        .unwrap();
        assert_eq!(until, 1_030.0);
        assert_eq!(
            entries[0].model_cooldown_kinds["m1"],
            CooldownKind::Transient
        );
        assert_eq!(entries[0].transient_strikes, Some(1));
        // Out-of-range target changes nothing.
        assert_eq!(
            mark_model_cooldown(&mut entries, 99, "m1", &outcome(Some(429)), 0.0),
            None
        );
    }

    #[test]
    fn same_fingerprint_siblings_marked_together() {
        let mut entries = vec![
            state("a", 0).with_fingerprint("fp-shared"),
            state("b", 1).with_fingerprint("fp-shared"),
            state("c", 2).with_fingerprint("fp-other"),
            state("d", 3),
        ];
        assert_eq!(mark_failure(&mut entries, 0, &outcome(Some(429)), 100.0), 2);
        assert_eq!(entries[0].status, CredentialStatus::Exhausted);
        assert_eq!(entries[1].status, CredentialStatus::Exhausted);
        assert_eq!(entries[2].status, CredentialStatus::Ok);
        assert_eq!(entries[3].status, CredentialStatus::Ok);
        // A fingerprint-less target marks only itself.
        assert_eq!(mark_failure(&mut entries, 3, &outcome(Some(429)), 100.0), 1);
        assert_eq!(entries[2].status, CredentialStatus::Ok);
        // Out-of-range target marks nothing.
        let before = entries.clone();
        assert_eq!(mark_failure(&mut entries, 99, &outcome(Some(429)), 0.0), 0);
        assert_eq!(entries, before);
        // Model cooldowns follow the same sibling rule.
        let mut entries = vec![
            state("a", 0).with_fingerprint("fp-shared"),
            state("b", 1).with_fingerprint("fp-shared"),
            state("c", 2),
        ];
        mark_model_cooldown(&mut entries, 1, "m1", &outcome(Some(429)), 100.0);
        assert!(entries[0].model_cooldowns.contains_key("m1"));
        assert!(entries[1].model_cooldowns.contains_key("m1"));
        assert!(!entries[2].model_cooldowns.contains_key("m1"));
    }

    #[test]
    fn ordering_and_pick_do_not_mutate_counts_peek_invariant() {
        let mut entries = vec![state("a", 0), state("b", 1), state("c", 2)];
        entries[0].request_count = 5;
        entries[1].request_count = 1;
        let before = entries.clone();
        for strategy in [
            PoolStrategy::FillFirst,
            PoolStrategy::RoundRobin,
            PoolStrategy::LeastUsed,
            PoolStrategy::Random,
        ] {
            let _ = ordered_indices(&entries, 0.0, None, strategy);
            let _ = strategy_pick(&entries, 0.0, None, strategy);
            let _ = available_indices(&entries, 0.0, None);
        }
        assert_eq!(entries, before);
    }

    #[test]
    fn cooldown_kind_round_trips_through_parse() {
        for kind in [
            CooldownKind::Window,
            CooldownKind::Quota,
            CooldownKind::Transient,
            CooldownKind::Entitlement,
        ] {
            assert_eq!(CooldownKind::parse(Some(kind.as_str())), Some(kind));
        }
        assert_eq!(CooldownKind::parse(Some("bogus")), None);
        assert_eq!(CooldownKind::parse(None), None);
        assert_eq!(CredentialStatus::Dead.as_str(), "dead");
        assert_eq!(CredentialStatus::Exhausted.as_str(), "exhausted");
        assert_eq!(CredentialStatus::Ok.as_str(), "ok");
    }

    #[test]
    fn sanitize_preserves_benign_status_lines() {
        for benign in [
            "HTTP 429: rate limit",
            "HTTP 413: request entity too large",
            "HTTP 401: bad key",
            "connection reset by peer",
        ] {
            assert_eq!(sanitize_error_text(benign), benign);
        }
    }

    fn signals(message: &str, now: f64) -> AttemptSignals {
        attempt_signals(&TransportError::Provider(message.to_owned()), now)
    }

    #[test]
    fn signals_parse_rate_headers_text_block() {
        // Real response headers echoed by hermes-llm error_body:
        // Retry-After seconds land in reset_at_unix, the JSON code
        // still parses (text before the marker), and the header
        // block never reaches the message excerpt.
        let s = signals(
            "HTTP 429: {\"error\":{\"code\":\"rate_limit_exceeded\"}}\n__rate_headers__\nretry-after: 45\nx-ratelimit-reset: 2000",
            1_000.0,
        );
        assert_eq!(
            s.provider_error_code.as_deref(),
            Some("rate_limit_exceeded")
        );
        let message = s.error_message.expect("message excerpt present");
        assert!(!message.contains("__rate_headers__"), "{message}");
        assert!(!message.contains("retry-after"), "{message}");
        assert_eq!(s.reset_at_unix, Some(1_045.0));
        // HTTP-date Retry-After in the echoed block.
        let s = signals(
            "HTTP 429: slow down\n__rate_headers__\nretry-after: Thu, 01 Jan 1970 00:33:20 GMT",
            1_000.0,
        );
        assert_eq!(s.reset_at_unix, Some(2_000.0));
    }

    #[test]
    fn signals_extract_json_terminal_code_and_message() {
        let s = signals(
            r#"HTTP 401: {"error":{"code":"token_revoked","message":"Token revoked for this account"}}"#,
            1_000.0,
        );
        assert_eq!(s.provider_error_code.as_deref(), Some("token_revoked"));
        assert_eq!(
            s.error_message.as_deref(),
            Some("Token revoked for this account")
        );
        assert_eq!(s.reset_at_unix, None);
        assert!(!s.account_window_open && !s.account_window_spent);
        // Structured-only terminal codes: a terminal token in free
        // prose never promotes to a provider code (the failure
        // benches EXHAUSTED, never DEAD, on prose alone).
        let s = signals("HTTP 401: invalid_token", 1_000.0);
        assert_eq!(s.provider_error_code, None);
        let s = signals("HTTP 401: bad key", 1_000.0);
        assert_eq!(s.provider_error_code, None);
        // Structured JSON code + header suffix: the code parses
        // from the text before the marker and is terminal-eligible.
        let s = signals(
            "HTTP 401: {\"error\":{\"code\":\"token_revoked\",\"message\":\"revoked\"}}\n__rate_headers__\nretry-after: 45",
            1_000.0,
        );
        assert_eq!(s.provider_error_code.as_deref(), Some("token_revoked"));
        assert!(is_terminal_auth_failure(
            Some(401),
            s.provider_error_code.as_deref()
        ));
        let message = s.error_message.expect("message excerpt present");
        assert!(!message.contains("__rate_headers__"), "{message}");
    }

    #[test]
    fn signals_parse_reset_sources_in_order() {
        // Body retry_after seconds.
        let s = signals(
            r#"HTTP 429: {"error":{"code":"rate_limit_exceeded","retry_after":900}}"#,
            1_000.0,
        );
        assert_eq!(s.reset_at_unix, Some(1_900.0));
        // Body resets_in_seconds.
        let s = signals(
            r#"HTTP 429: {"error":{"resets_in_seconds":30995}}"#,
            1_000.0,
        );
        assert_eq!(s.reset_at_unix, Some(31_995.0));
        // Absolute reset_at wins over relative fields and grammar.
        let s = signals(
            r#"HTTP 429: {"error":{"reset_at":5000,"retry_after":900,"message":"resets in 2 hours"}}"#,
            1_000.0,
        );
        assert_eq!(s.reset_at_unix, Some(5_000.0));
        // Echoed Retry-After HTTP-date (2015-10-21T07:28:00Z = 1445412480).
        let s = signals(
            r#"HTTP 429: {"error":{"message":"slow down","metadata":{"headers":{"retry-after":"Wed, 21 Oct 2015 07:28:00 GMT"}}}}"#,
            1_445_412_000.0,
        );
        assert_eq!(s.reset_at_unix, Some(1_445_412_480.0));
        // Echoed x-ratelimit-reset epoch.
        let s = signals(
            r#"HTTP 429: {"error":{"metadata":{"headers":{"x-ratelimit-reset":"1700000000"}}}}"#,
            1_000.0,
        );
        assert_eq!(s.reset_at_unix, Some(1_700_000_000.0));
        // Message grammar: duration, explicit retry-after, ISO instant.
        let s = signals("HTTP 429: usage limit reached, resets in 2 hours", 1_000.0);
        assert_eq!(s.reset_at_unix, Some(1_000.0 + 7_200.0));
        let s = signals("HTTP 429: Please try again in 6m0s", 1_000.0);
        assert_eq!(s.reset_at_unix, Some(1_360.0));
        let s = signals("HTTP 429: retry after 30 seconds", 1_000.0);
        assert_eq!(s.reset_at_unix, Some(1_030.0));
        let s = signals("HTTP 429: resets at 2023-11-14T22:13:20Z", 1_000.0);
        assert_eq!(s.reset_at_unix, Some(1_700_000_000.0));
        // No reset named anywhere.
        let s = signals("HTTP 429: rate limit exceeded", 1_000.0);
        assert_eq!(s.reset_at_unix, None);
    }

    #[test]
    fn signals_read_anthropic_unified_echoes() {
        let spent = signals(
            r#"HTTP 429: {"error":{"message":"usage limit","metadata":{"headers":{"anthropic-ratelimit-unified-status":"rejected","anthropic-ratelimit-unified-representative-claim":"five_hour","anthropic-ratelimit-unified-5h-reset":"1700003600"}}}}"#,
            1_700_000_000.0,
        );
        assert!(spent.account_window_spent, "{spent:?}");
        assert!(!spent.account_window_open);
        assert_eq!(spent.reset_at_unix, Some(1_700_003_600.0), "{spent:?}");
        let open = signals(
            r#"HTTP 429: {"error":{"message":"slow down","metadata":{"headers":{"anthropic-ratelimit-unified-status":"allowed"}}}}"#,
            1_000.0,
        );
        assert!(open.account_window_open, "{open:?}");
        assert!(!open.account_window_spent);
        // A family claim rejected is not account-wide spent.
        let family = signals(
            r#"HTTP 429: {"error":{"metadata":{"headers":{"anthropic-ratelimit-unified-status":"rejected","anthropic-ratelimit-unified-representative-claim":"seven_day_opus"}}}}"#,
            1_000.0,
        );
        assert!(!family.account_window_spent, "{family:?}");
    }

    #[test]
    fn signals_never_carry_secrets() {
        // Echoed-key shapes (sk- token run, bearer value) in the
        // provider message must not survive into the excerpt.
        let sk_secret = ["s", "k", "-"].concat() + "livingsample9876543210";
        let bearer_secret = format!("bearervalue{}", "1357924680");
        let raw = format!(
            "HTTP 401: {{\"error\":{{\"code\":\"token_revoked\",\"message\":\"Invalid API key {sk_secret} echoed for Bearer {bearer_secret}\"}}}}"
        );
        let s = signals(&raw, 1_000.0);
        assert_eq!(s.provider_error_code.as_deref(), Some("token_revoked"));
        let message = s.error_message.expect("message excerpt present");
        assert!(!message.contains(&sk_secret), "{message}");
        assert!(!message.contains(&bearer_secret), "{message}");
        assert!(message.contains("[redacted]"), "{message}");
    }

    #[test]
    fn attempt_record_signals_flow_to_records_and_old_json_reads() {
        // Old payloads without the signal fields deserialize to defaults.
        let legacy: AttemptRecord = serde_json::from_str(
            r#"{"call_id":"c","rung_index":0,"provider":"openai","model":"m","credential_label":null,"complete":true,"outcome":"Success"}"#,
        )
        .expect("legacy record parses");
        assert_eq!(legacy.provider_error_code, None);
        assert_eq!(legacy.error_message, None);
        assert_eq!(legacy.reset_at_unix, None);
        assert!(!legacy.account_window_open && !legacy.account_window_spent);
    }

    #[tokio::test]
    async fn pool_records_derived_signals_on_failure() {
        let (primary, primary_t) = fake_with_error(TransportError::Provider(
            r#"HTTP 401: {"error":{"code":"token_revoked","message":"revoked"}}"#.to_owned(),
        ));
        let second = FakeTransport::from_responses(vec![NormalizedResponse::text("ok")]);
        let second_t: Arc<dyn Transport> = Arc::new(second.clone());
        let pool = PoolTransport::new(vec![
            PoolEntry::new("openai", primary_t),
            PoolEntry::new("openai", second_t),
        ])
        .unwrap();
        pool.complete(&req("m")).await.expect("second rung answers");
        let attempts = pool.attempts();
        assert_eq!(primary.request_count(), 1);
        assert_eq!(
            attempts[0].provider_error_code.as_deref(),
            Some("token_revoked")
        );
        assert_eq!(attempts[0].error_message.as_deref(), Some("revoked"));
        assert!(attempts[1].provider_error_code.is_none());
    }

    #[tokio::test]
    async fn preferred_start_repicks_per_call_and_wraps() {
        let primary = FakeTransport::from_steps(vec![
            FakeStep::Error(TransportError::Provider("HTTP 500: boom".to_owned())),
            FakeStep::Error(TransportError::Provider("HTTP 500: boom".to_owned())),
        ]);
        let primary_t: Arc<dyn Transport> = Arc::new(primary.clone());
        let (secondary, secondary_t) =
            fake_with_error(TransportError::Provider("HTTP 500: boom".to_owned()));
        let pool = PoolTransport::new(vec![
            PoolEntry::new("openai", primary_t),
            PoolEntry::new("anthropic", secondary_t),
        ])
        .unwrap();
        assert_eq!(pool.preferred_start(), None);
        // Start at the second rung: it is tried first, then wrap to rung 0.
        pool.set_preferred_start(Some(1));
        assert_eq!(pool.preferred_start(), Some(1));
        let error = pool.complete(&req("m")).await.unwrap_err();
        assert!(error.to_string().contains("500"), "{error}");
        let attempts = pool.attempts();
        assert_eq!(attempts.len(), 2);
        assert_eq!(attempts[0].rung_index, 1, "call starts at preferred rung");
        assert_eq!(attempts[1].rung_index, 0, "skipped prefix wraps last");
        assert_eq!(secondary.request_count(), 1);
        assert_eq!(primary.request_count(), 1);
        // Out-of-range start clamps to rung 0.
        pool.set_preferred_start(Some(99));
        pool.complete(&req("m")).await.expect_err("both rungs fail");
        let attempts = pool.attempts();
        assert_eq!(attempts[2].rung_index, 0);
        assert_eq!(attempts[3].rung_index, 1);
    }

    #[tokio::test]
    async fn empty_call_order_names_error_and_tries_nothing() {
        let (fake, transport) =
            fake_with_error(TransportError::Provider("HTTP 500: boom".to_owned()));
        let pool = PoolTransport::new(vec![PoolEntry::new("openai", transport)]).unwrap();
        pool.set_call_order(Some(Vec::new()));
        let error = pool.complete(&req("m")).await.unwrap_err();
        assert!(error.to_string().contains("no eligible rung"), "{error}");
        assert_eq!(fake.request_count(), 0, "no rung tried on empty order");
        // Clearing the order restores the preferred-start walk.
        pool.set_call_order(None);
        pool.complete(&req("m"))
            .await
            .expect_err("rung still fails");
        assert_eq!(fake.request_count(), 1);
    }

    #[tokio::test]
    async fn request_order_and_attempt_records_are_isolated() {
        let first = Arc::new(FakeTransport::from_responses(vec![
            NormalizedResponse::text("first"),
        ]));
        let second = Arc::new(FakeTransport::from_responses(vec![
            NormalizedResponse::text("second"),
            NormalizedResponse::text("default"),
        ]));
        let pool = PoolTransport::new(vec![
            PoolEntry::new("openai", first.clone()),
            PoolEntry::new("openai", second.clone()),
        ])
        .unwrap();
        pool.set_call_order(Some(vec![1]));
        let mut first_attempts = Vec::new();
        let mut second_attempts = Vec::new();
        let first_request = req("first-request");
        let second_request = req("second-request");
        let (a, b) = tokio::join!(
            pool.complete_in_order(&first_request, &[0], &mut first_attempts),
            pool.complete_in_order(&second_request, &[1], &mut second_attempts)
        );
        assert_eq!(a.unwrap().text, "first");
        assert_eq!(b.unwrap().text, "second");
        assert_eq!(first_attempts.len(), 1);
        assert_eq!(second_attempts.len(), 1);
        assert_eq!(first_attempts[0].model, "first-request");
        assert_eq!(second_attempts[0].model, "second-request");
        assert_ne!(first_attempts[0].call_id, second_attempts[0].call_id);
        assert_eq!(
            pool.complete(&req("default")).await.unwrap().text,
            "default"
        );
        assert_eq!(first.request_count(), 1);
        assert_eq!(second.request_count(), 2);
    }

    #[tokio::test]
    async fn exhausted_pool_keeps_reset_signal_and_strips_internal_header_block() {
        let raw = TransportError::Provider(
            "HTTP 429: slow down\n__rate_headers__\nretry-after: 60\nx-private: fixture".to_owned(),
        );
        for complete in [true, false] {
            let (_, transport) = fake_with_error(raw.clone());
            let pool = PoolTransport::new(vec![PoolEntry::new("openai", transport)]).unwrap();
            let request = req("m");
            let error = if complete {
                pool.complete(&request).await.unwrap_err()
            } else {
                pool.stream(&request).await.unwrap_err()
            };
            let TransportError::Provider(body) = error else {
                panic!("provider error expected")
            };
            assert!(body.contains("429"));
            assert!(!body.contains("retry-after"));
            assert!(!body.contains("x-private"));
            let [attempt] = &pool.attempts()[..] else {
                panic!("expected one attempt")
            };
            assert!(
                attempt
                    .reset_at_unix
                    .is_some_and(|reset| reset > now_unix_f64())
            );
        }
    }

    #[test]
    fn serving_a_saturated_credential_count_does_not_wrap() {
        let mut entry = PoolEntryState::new("row", 0);
        entry.request_count = u64::MAX;
        let mut states = vec![entry];
        record_pick(&mut states, 0, 1, PoolStrategy::FillFirst, true);
        assert_eq!(states[0].request_count, u64::MAX);
    }

    /// Transport that delivers scripted events to the observer one
    /// at a time (incrementally, inside `stream_observed`), then
    /// either finishes or errors mid-stream.
    struct IncrementalTransport {
        events: Vec<NormalizedEvent>,
        fail_after: Option<TransportError>,
        calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl Transport for IncrementalTransport {
        async fn complete(
            &self,
            _req: &NormalizedRequest,
        ) -> Result<NormalizedResponse, TransportError> {
            Err(TransportError::InvalidResponse("not scripted".into()))
        }

        async fn stream(
            &self,
            req: &NormalizedRequest,
        ) -> Result<Vec<NormalizedEvent>, TransportError> {
            self.stream_observed(req, None).await
        }

        async fn stream_observed(
            &self,
            _req: &NormalizedRequest,
            observer: Option<&dyn EventObserver>,
        ) -> Result<Vec<NormalizedEvent>, TransportError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut delivered = Vec::new();
            for event in &self.events {
                if let Some(observe) = observer {
                    observe.on_event(event);
                }
                delivered.push(event.clone());
            }
            if let Some(error) = &self.fail_after {
                return Err(error.clone());
            }
            Ok(delivered)
        }
    }

    struct EventRecorder {
        events: Arc<Mutex<Vec<NormalizedEvent>>>,
    }

    impl EventObserver for EventRecorder {
        fn on_event(&self, event: &NormalizedEvent) {
            self.events
                .lock()
                .expect("recorder poisoned")
                .push(event.clone());
        }
    }

    fn incremental(
        events: Vec<NormalizedEvent>,
        fail_after: Option<TransportError>,
    ) -> (Arc<std::sync::atomic::AtomicUsize>, Arc<dyn Transport>) {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let transport = IncrementalTransport {
            events,
            fail_after,
            calls: calls.clone(),
        };
        (calls, Arc::new(transport) as Arc<dyn Transport>)
    }

    #[tokio::test]
    async fn buffered_stream_never_restarts_after_a_rung_emits() {
        let primary = IncrementalTransport {
            events: vec![NormalizedEvent::TextDelta("first chunk".into())],
            fail_after: Some(TransportError::Provider("HTTP 500: interrupted".into())),
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        };
        let calls = primary.calls.clone();
        let fallback = Arc::new(FakeTransport::from_steps(Vec::new()));
        let pool = PoolTransport::new(vec![
            PoolEntry::new("openai", Arc::new(primary)),
            PoolEntry::new("openai", fallback.clone()),
        ])
        .unwrap();
        assert!(pool.stream(&req("m")).await.is_err());
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(fallback.request_count(), 0);
        assert!(matches!(
            pool.attempts()[0].outcome,
            AttemptOutcome::Stopped { .. }
        ));
    }

    #[tokio::test]
    async fn stream_observed_failover_before_output_and_stop_after_output() {
        // Rung 1 fails before any event: failover to rung 2, whose
        // events reach the observer in order.
        let (first_calls, first) = incremental(
            Vec::new(),
            Some(TransportError::Provider("HTTP 500: boom".to_owned())),
        );
        let (second_calls, second) = incremental(
            vec![
                NormalizedEvent::TextDelta("a".into()),
                NormalizedEvent::TextDelta("b".into()),
                NormalizedEvent::Finish {
                    reason: Some("stop".into()),
                },
            ],
            None,
        );
        let pool = PoolTransport::new(vec![
            PoolEntry::new("openai", first),
            PoolEntry::new("openai", second),
        ])
        .unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let recorder = EventRecorder {
            events: seen.clone(),
        };
        let got = pool
            .stream_observed(&req("m"), Some(&recorder))
            .await
            .expect("second rung streams after pre-output failure");
        assert_eq!(first_calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(second_calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(got.len(), 3);
        assert_eq!(
            seen.lock().expect("recorder poisoned").clone(),
            got,
            "observer saw the surviving rung's events in order"
        );
        let attempts = pool.attempts();
        assert!(matches!(
            attempts[0].outcome,
            AttemptOutcome::Advanced { .. }
        ));
        assert!(matches!(attempts[1].outcome, AttemptOutcome::Success));

        // Rung 1 delivers output, then fails mid-stream: the error
        // surfaces and rung 2 is never restarted.
        let (_calls, first) = incremental(
            vec![NormalizedEvent::TextDelta("partial".into())],
            Some(TransportError::Provider("HTTP 500: mid-stream".to_owned())),
        );
        let (second_calls, second) = incremental(
            vec![NormalizedEvent::Finish {
                reason: Some("stop".into()),
            }],
            None,
        );
        let pool = PoolTransport::new(vec![
            PoolEntry::new("openai", first),
            PoolEntry::new("openai", second),
        ])
        .unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let recorder = EventRecorder {
            events: seen.clone(),
        };
        let error = pool
            .stream_observed(&req("m"), Some(&recorder))
            .await
            .expect_err("mid-stream failure after output surfaces");
        assert!(error.to_string().contains("mid-stream"), "{error}");
        assert_eq!(
            second_calls.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "no restart after visible output"
        );
        assert_eq!(seen.lock().expect("recorder poisoned").len(), 1);
        let attempts = pool.attempts();
        assert_eq!(attempts.len(), 1);
        assert!(
            matches!(attempts[0].outcome, AttemptOutcome::Stopped { .. }),
            "{:?}",
            attempts[0].outcome
        );
    }
}
