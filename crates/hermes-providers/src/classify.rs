//! Error classification subset for the fallback pool.
//!
//! Ports the status-code handlers and the highest-value message
//! patterns of Python `agent/error_classifier.py` to the
//! [`TransportError`](hermes_llm::TransportError) surface: the Rust
//! transport carries only a status-prefixed provider string
//! (`"HTTP 401: ..."`), a transport string, or an invalid-response
//! string, so structured-body rules (error codes, headers, Nous
//! welcome-tier bodies, plugin/profile hooks) cannot be ported here
//! and are documented omissions, not silent gaps.
//!
//! Verdict hint defaults mirror Python `_v(...)`:
//! - billing / auth-rotate / model-entitlement: `retryable=false`,
//!   `should_rotate_credential=true`, `should_fallback=true`;
//! - rate-limit: retryable, rotate + fallback;
//! - abort-and-fallback family (model-not-found, upstream/region
//!   blocked, content/guardrail blocked, format error, policy
//!   blocked, SSL cert): `retryable=false`, `should_fallback=true`;
//! - context-overflow / payload-too-large: `should_compress=true`;
//! - overloaded / server-error / timeout / unknown: retryable with
//!   no hints (same-route backoff in Python).

use hermes_llm::TransportError;
use serde::{Deserialize, Serialize};

/// Why a provider call failed (Python `FailoverReason` subset).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FailoverReason {
    /// Transient auth (401/403) — refresh/rotate credential.
    #[serde(rename = "auth")]
    Auth,
    /// Auth failed after refresh — abort this route.
    #[serde(rename = "auth_permanent")]
    AuthPermanent,
    /// 402 or credit exhaustion — rotate immediately.
    #[serde(rename = "billing")]
    Billing,
    /// Included usage and paid credits both exhausted until the window resets.
    #[serde(rename = "usage_window")]
    UsageWindow,
    /// 429 quota throttling — backoff then rotate.
    #[serde(rename = "rate_limit")]
    RateLimit,
    /// Aggregator's upstream model 429 — key healthy, fall back.
    #[serde(rename = "upstream_rate_limit")]
    UpstreamRateLimit,
    /// 403 from a WAF/CDN/proxy in front of the provider.
    #[serde(rename = "upstream_blocked")]
    UpstreamBlocked,
    /// 403 by provider region policy.
    #[serde(rename = "region_blocked")]
    RegionBlocked,
    /// 503/529 provider overloaded.
    #[serde(rename = "overloaded")]
    Overloaded,
    /// 500/502 internal server error.
    #[serde(rename = "server_error")]
    ServerError,
    /// Connection/read timeout.
    #[serde(rename = "timeout")]
    Timeout,
    /// Deterministic TLS chain failure.
    #[serde(rename = "ssl_cert_verification")]
    SslCertVerification,
    /// Context too large — compress, not failover.
    #[serde(rename = "context_overflow")]
    ContextOverflow,
    /// 413 payload too large — compress payload.
    #[serde(rename = "payload_too_large")]
    PayloadTooLarge,
    /// 404 / invalid model — fallback to a different model.
    #[serde(rename = "model_not_found")]
    ModelNotFound,
    /// Aggregator policy excluded the only endpoint.
    #[serde(rename = "provider_policy_blocked")]
    ProviderPolicyBlocked,
    /// Safety filter rejected this prompt.
    #[serde(rename = "content_policy_blocked")]
    ContentPolicyBlocked,
    /// Prompt-injection guardrail rejected the payload.
    #[serde(rename = "guardrail_blocked")]
    GuardrailBlocked,
    /// Account cannot use this model — rotate (model-scoped) or fall back.
    #[serde(rename = "model_entitlement")]
    ModelEntitlement,
    /// 400 bad request.
    #[serde(rename = "format_error")]
    FormatError,
    /// Connector result needs a no-training model; none serves it.
    /// Deterministic for this context: never fall back.
    #[serde(rename = "data_policy_denied")]
    DataPolicyDenied,
    /// Route rejects reasoning configuration; needs a config change.
    #[serde(rename = "reasoning_configuration")]
    ReasoningConfiguration,
    /// Anthropic thinking-block signature invalid on this route.
    #[serde(rename = "thinking_signature")]
    ThinkingSignature,
    /// Unclassifiable — retryable with backoff.
    #[serde(rename = "unknown")]
    Unknown,
}

impl FailoverReason {
    /// Python `FailoverReason` value string.
    pub fn as_str(&self) -> &'static str {
        use FailoverReason::*;
        match self {
            Auth => "auth",
            AuthPermanent => "auth_permanent",
            Billing => "billing",
            UsageWindow => "usage_window",
            RateLimit => "rate_limit",
            UpstreamRateLimit => "upstream_rate_limit",
            UpstreamBlocked => "upstream_blocked",
            RegionBlocked => "region_blocked",
            Overloaded => "overloaded",
            ServerError => "server_error",
            Timeout => "timeout",
            SslCertVerification => "ssl_cert_verification",
            ContextOverflow => "context_overflow",
            PayloadTooLarge => "payload_too_large",
            ModelNotFound => "model_not_found",
            ProviderPolicyBlocked => "provider_policy_blocked",
            ContentPolicyBlocked => "content_policy_blocked",
            GuardrailBlocked => "guardrail_blocked",
            ModelEntitlement => "model_entitlement",
            FormatError => "format_error",
            DataPolicyDenied => "data_policy_denied",
            ReasoningConfiguration => "reasoning_configuration",
            ThinkingSignature => "thinking_signature",
            Unknown => "unknown",
        }
    }

    /// Transient same-route verdicts (Python `TRANSIENT_REASONS` plus
    /// `unknown`): the provider is expected back; the pool advances
    /// past them instead of Python's backoff-then-fallback budget.
    pub fn is_transient(&self) -> bool {
        matches!(
            self,
            FailoverReason::Overloaded
                | FailoverReason::ServerError
                | FailoverReason::Timeout
                | FailoverReason::Unknown
        )
    }
}

/// Structured classification with recovery hints (Python
/// `ClassifiedError` subset; `error_context` extras such as reset
/// times are not carried at this layer).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassifiedError {
    /// Failover reason.
    pub reason: FailoverReason,
    /// HTTP status when the provider sent one.
    pub status_code: Option<u16>,
    /// Provider slug that produced the error (pool rung label).
    pub provider: String,
    /// Human-readable error text (never credentials).
    pub message: String,
    /// Whether same-route retry could succeed.
    pub retryable: bool,
    /// Whether the request should shrink (compress) instead.
    pub should_compress: bool,
    /// Whether another credential on this provider may work.
    pub should_rotate_credential: bool,
    /// Whether the cross-provider fallback ladder should advance.
    pub should_fallback: bool,
}

impl ClassifiedError {
    fn new(reason: FailoverReason, provider: &str, message: String) -> Self {
        ClassifiedError {
            reason,
            status_code: None,
            provider: provider.to_owned(),
            message,
            retryable: true,
            should_compress: false,
            should_rotate_credential: false,
            should_fallback: false,
        }
    }

    fn rotate_fallback(mut self) -> Self {
        self.should_rotate_credential = true;
        self.should_fallback = true;
        self
    }

    fn abort_fallback(mut self) -> Self {
        self.retryable = false;
        self.should_fallback = true;
        self
    }
}

// Message pattern subsets (lowercased substring match, first-hit
// order matters; mirrors the Python tables' most load-bearing rows).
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
    "hard billing limit",
    "model_not_supported_on_free_tier",
    "not available on the free tier",
    "insufficient_credits_for_paid_model",
    "terminal_quota_exhausted",
    "spending limit",
];
const OVERLOADED_PATTERNS: &[&str] = &[
    "overloaded",
    "temporarily overloaded",
    "service is temporarily overloaded",
    "server is overloaded",
    "server overloaded",
    "server overload",
    "at capacity",
    "over capacity",
    "currently overloaded",
    "upstream overloaded",
];
const USAGE_LIMIT_PATTERNS: &[&str] = &[
    "usage limit",
    "quota",
    "limit exceeded",
    "key limit exceeded",
];
const TRANSIENT_SIGNAL_PATTERNS: &[&str] = &[
    "try again",
    "retry",
    "resets at",
    "reset in",
    "resets in",
    "reset after",
    "available in",
    "wait",
    "requests remaining",
    "periodic",
    "window",
    "per minute",
    "per second",
    "please retry after",
];
const LONG_QUOTA_WINDOW_PATTERNS: &[&str] = &[
    "tokens per day",
    "daily limit",
    "daily quota",
    "weekly usage limit",
    "weekly limit",
    "reached your session usage limit",
];
const RATE_LIMIT_PATTERNS: &[&str] = &[
    "rate limit",
    "rate_limit",
    "too many requests",
    "throttled",
    "requests per minute",
    "tokens per minute",
    "resource exhausted",
    "resource_exhausted",
    "throttling",
    "too many concurrent requests",
];
const CONTEXT_OVERFLOW_PATTERNS: &[&str] = &[
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "max_tokens_exceeded",
    "too many tokens",
    "input is too long",
    "prompt is too long",
    "exceeds the maximum",
    "context length exceeded",
];
const PAYLOAD_TOO_LARGE_PATTERNS: &[&str] = &[
    "request entity too large",
    "payload too large",
    "error code: 413",
    "request_too_large",
    "request exceeds the maximum size",
    "request body too large",
];
const CONTENT_POLICY_PATTERNS: &[&str] = &[
    "content policy",
    "content_policy_violation",
    "blocked by safety",
    "safety filter",
    "prompt blocked",
    "request blocked",
    "violates our usage policy",
    "disallowed content",
    "harmful content",
];
const REGION_BLOCKED_PATTERNS: &[&str] = &[
    "not available in your country",
    "not available in your region",
    "not supported in your region",
    "user location is not supported",
    "region is not supported",
    "unsupported country",
    "territory",
];
const UPSTREAM_BLOCKED_PATTERNS: &[&str] = &[
    "cloudflare",
    "access denied by upstream",
    "bot detection",
    "captcha",
    "upstream blocked",
    "ddos protection",
];
const MODEL_NOT_FOUND_PATTERNS: &[&str] = &[
    "model_not_found",
    "model not found",
    "no such model",
    "unknown model",
    "invalid model",
    "model does not exist",
    "model_not_available",
];
const FORMAT_VALIDATION_PATTERNS: &[&str] = &[
    "invalid request",
    "validation error",
    "invalid parameter",
    "unsupported parameter",
];
const SSL_CERT_PATTERNS: &[&str] = &[
    "certificate verify failed",
    "cert_verify_failed",
    "unable to verify the first certificate",
    "certificate has expired",
    "self-signed certificate",
    "ssl certificate",
];
const BILLING_CODES: &[&str] = &[
    "insufficient_quota",
    "billing_not_active",
    "payment_required",
    "insufficient_credits",
    "no_usable_credits",
    "balance_depleted",
    "terminal_quota_exhausted",
    "credit_balance_exhausted",
    "insufficient_credits_for_paid_model",
];

fn contains_any(message: &str, patterns: &[&str]) -> bool {
    patterns.iter().any(|pattern| message.contains(pattern))
}

/// Extract the HTTP status from a hermes-llm provider error string
/// (`"HTTP 401: ..."`; the OpenAI-chat wire's format).
fn parse_status(message: &str) -> Option<u16> {
    let rest = message.trim().strip_prefix("HTTP ")?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

/// Classify a [`TransportError`] for provider `provider` (the pool
/// rung's slug; used only where Python branches on the provider,
/// e.g. Nous 403s).
pub fn classify_transport_error(error: &TransportError, provider: &str) -> ClassifiedError {
    let provider_slug = provider.trim().to_ascii_lowercase();
    match error {
        TransportError::InvalidResponse(message) => {
            // Python `_V_FORMAT_ERROR` (abort + fallback). The
            // no-fallback malformed-tool-args variant is produced by
            // the model, not the wire, and cannot occur here.
            let mut classified =
                ClassifiedError::new(FailoverReason::FormatError, provider, message.clone())
                    .abort_fallback();
            classified.status_code = None;
            classified
        }
        TransportError::Transport(message) => classify_transport_message(message, provider),
        TransportError::Provider(message) => classify_provider_message(message, &provider_slug),
    }
}

fn classify_transport_message(message: &str, provider: &str) -> ClassifiedError {
    let lower = message.to_ascii_lowercase();
    if contains_any(&lower, SSL_CERT_PATTERNS) {
        return ClassifiedError::new(
            FailoverReason::SslCertVerification,
            provider,
            message.to_owned(),
        )
        .abort_fallback();
    }
    // Python `_by_transport`: disconnects/timeouts are retryable
    // timeouts at this layer. Its large-session overflow heuristic
    // needs transcript size, which the pool does not carry.
    ClassifiedError::new(FailoverReason::Timeout, provider, message.to_owned())
}

fn billing_verdict(provider: &str, message: &str, status: Option<u16>) -> ClassifiedError {
    let mut classified =
        ClassifiedError::new(FailoverReason::Billing, provider, message.to_owned())
            .rotate_fallback();
    classified.retryable = false;
    classified.status_code = status;
    classified
}

fn rate_limit_verdict(provider: &str, message: &str, status: Option<u16>) -> ClassifiedError {
    let mut classified =
        ClassifiedError::new(FailoverReason::RateLimit, provider, message.to_owned())
            .rotate_fallback();
    classified.status_code = status;
    classified
}

fn has_transient_signal(lower: &str) -> bool {
    contains_any(lower, TRANSIENT_SIGNAL_PATTERNS)
}

/// Only the structured provider code on a 402 identifies the Nous quota
/// window. Reset wording alone is ambiguous and must not select this policy.
pub fn usage_window_exhausted(error: &TransportError) -> bool {
    matches!(error, TransportError::Provider(message) if is_usage_window_message(message))
}

fn is_usage_window_message(message: &str) -> bool {
    let Some((status, body)) = message.trim().split_once(':') else {
        return false;
    };
    matches!(status, "HTTP 402" | "HTTP 402 Payment Required")
        && hermes_llm::is_usage_window_body(body)
}

fn classify_provider_message(message: &str, provider_slug: &str) -> ClassifiedError {
    let lower = message.to_ascii_lowercase();
    let status = parse_status(message);
    let base = |reason: FailoverReason| {
        let mut classified = ClassifiedError::new(reason, provider_slug, message.to_owned());
        classified.status_code = status;
        classified
    };

    if is_usage_window_message(message) {
        let mut classified = base(FailoverReason::UsageWindow);
        classified.retryable = false;
        return classified;
    }
    // Deterministic-for-this-context refusals first (Python
    // `_provider_special_cases` subset).
    if lower.contains("data_policy_denied") {
        let mut classified = base(FailoverReason::DataPolicyDenied);
        classified.retryable = false;
        return classified;
    }
    if contains_any(&lower, CONTENT_POLICY_PATTERNS) {
        return base(FailoverReason::ContentPolicyBlocked).abort_fallback();
    }
    if lower.contains("request blocked") && lower.contains("guardrail") {
        return base(FailoverReason::GuardrailBlocked).abort_fallback();
    }
    if lower.contains("reasoning is mandatory") {
        let mut classified = base(FailoverReason::ReasoningConfiguration);
        classified.retryable = false;
        return classified;
    }
    if status == Some(400) && lower.contains("thinking") && lower.contains("signature") {
        return base(FailoverReason::ThinkingSignature);
    }

    match status {
        Some(401) => {
            let mut classified = base(FailoverReason::Auth).rotate_fallback();
            classified.retryable = false;
            classified
        }
        Some(402) => {
            let transient =
                contains_any(&lower, USAGE_LIMIT_PATTERNS) && has_transient_signal(&lower);
            if transient {
                rate_limit_verdict(provider_slug, message, status)
            } else {
                billing_verdict(provider_slug, message, status)
            }
        }
        Some(403) => {
            if contains_any(&lower, BILLING_PATTERNS)
                || BILLING_CODES.iter().any(|c| lower.contains(c))
            {
                return billing_verdict(provider_slug, message, status);
            }
            if contains_any(&lower, REGION_BLOCKED_PATTERNS) {
                return base(FailoverReason::RegionBlocked).abort_fallback();
            }
            if contains_any(&lower, UPSTREAM_BLOCKED_PATTERNS) {
                return base(FailoverReason::UpstreamBlocked).abort_fallback();
            }
            if provider_slug == "nous"
                || provider_slug == "nous-portal"
                || provider_slug == "nousresearch"
            {
                return base(FailoverReason::ProviderPolicyBlocked).abort_fallback();
            }
            base(FailoverReason::Auth).abort_fallback()
        }
        Some(404) => {
            if BILLING_CODES.iter().any(|c| lower.contains(c)) {
                return billing_verdict(provider_slug, message, status);
            }
            if contains_any(&lower, MODEL_NOT_FOUND_PATTERNS) {
                return base(FailoverReason::ModelNotFound).abort_fallback();
            }
            // Bare 404: Python keeps `unknown` retryable without
            // catalog evidence that the model id is malformed.
            base(FailoverReason::Unknown)
        }
        Some(408) => base(FailoverReason::Timeout),
        Some(413) => {
            let mut classified = base(FailoverReason::PayloadTooLarge);
            classified.should_compress = true;
            classified
        }
        Some(429) => {
            if BILLING_CODES.iter().any(|c| lower.contains(c)) {
                return billing_verdict(provider_slug, message, status);
            }
            if contains_any(&lower, OVERLOADED_PATTERNS) {
                return base(FailoverReason::Overloaded);
            }
            let transient = has_transient_signal(&lower);
            if !transient && contains_any(&lower, LONG_QUOTA_WINDOW_PATTERNS) {
                return billing_verdict(provider_slug, message, status);
            }
            let explicit_rate_limit = contains_any(&lower, RATE_LIMIT_PATTERNS);
            let quota_wall = lower.contains("usage_limit_reached")
                || (contains_any(&lower, USAGE_LIMIT_PATTERNS)
                    && !explicit_rate_limit
                    && !transient);
            if quota_wall {
                return billing_verdict(provider_slug, message, status);
            }
            rate_limit_verdict(provider_slug, message, status)
        }
        Some(400) => {
            if contains_any(&lower, PAYLOAD_TOO_LARGE_PATTERNS) {
                let mut classified = base(FailoverReason::PayloadTooLarge);
                classified.should_compress = true;
                return classified;
            }
            if contains_any(&lower, CONTEXT_OVERFLOW_PATTERNS) {
                let mut classified = base(FailoverReason::ContextOverflow);
                classified.should_compress = true;
                return classified;
            }
            if contains_any(&lower, BILLING_PATTERNS) {
                return billing_verdict(provider_slug, message, status);
            }
            base(FailoverReason::FormatError).abort_fallback()
        }
        Some(code) if (500..600).contains(&code) => {
            if contains_any(&lower, FORMAT_VALIDATION_PATTERNS)
                && !contains_any(&lower, CONTEXT_OVERFLOW_PATTERNS)
            {
                // Request-validation failures reported as 5xx fail
                // fast in Python (no retry flood on the same route).
                if lower.contains("invalid") && lower.contains("parameter") {
                    return base(FailoverReason::FormatError).abort_fallback();
                }
            }
            if contains_any(&lower, CONTEXT_OVERFLOW_PATTERNS) {
                let mut classified = base(FailoverReason::ContextOverflow);
                classified.should_compress = true;
                return classified;
            }
            base(FailoverReason::ServerError)
        }
        Some(code) if (400..500).contains(&code) => {
            if contains_any(&lower, CONTEXT_OVERFLOW_PATTERNS) {
                let mut classified = base(FailoverReason::ContextOverflow);
                classified.should_compress = true;
                return classified;
            }
            base(FailoverReason::FormatError).abort_fallback()
        }
        _ => {
            // Status-less provider payload: message patterns only.
            if contains_any(&lower, PAYLOAD_TOO_LARGE_PATTERNS) {
                let mut classified = base(FailoverReason::PayloadTooLarge);
                classified.should_compress = true;
                return classified;
            }
            if contains_any(&lower, CONTEXT_OVERFLOW_PATTERNS) {
                let mut classified = base(FailoverReason::ContextOverflow);
                classified.should_compress = true;
                return classified;
            }
            if contains_any(&lower, OVERLOADED_PATTERNS) {
                return base(FailoverReason::Overloaded);
            }
            if contains_any(&lower, RATE_LIMIT_PATTERNS) {
                return rate_limit_verdict(provider_slug, message, status);
            }
            if contains_any(&lower, BILLING_PATTERNS) {
                return billing_verdict(provider_slug, message, status);
            }
            base(FailoverReason::Unknown)
        }
    }
}

/// Whether the pool should advance to the next rung after this
/// verdict (Python ladder subset, pool-level):
///
/// - compress verdicts stop (the agent must shrink the request; a
///   different provider would reject the same payload);
/// - deterministic no-fallback verdicts stop (data-policy denial,
///   reasoning configuration);
/// - `should_fallback` / `should_rotate_credential` verdicts advance
///   (auth and billing rotate to the next credential/provider rung);
/// - transient verdicts (overloaded, server error, timeout, unknown)
///   advance — deviation from Python, where they first burn the
///   same-route backoff budget and only then fall back. The pool has
///   no backoff budget; the agent's retry budget still applies above
///   it, and the attempt log records every advance.
pub fn pool_advances(classified: &ClassifiedError) -> bool {
    if classified.should_compress {
        return false;
    }
    match classified.reason {
        FailoverReason::DataPolicyDenied | FailoverReason::ReasoningConfiguration => false,
        _ => {
            classified.should_fallback
                || classified.should_rotate_credential
                || classified.reason.is_transient()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn classified(message: &str) -> ClassifiedError {
        classify_transport_error(&TransportError::Provider(message.to_owned()), "openai")
    }

    #[test]
    fn status_table_reasons_and_hints() {
        // (message, reason, retryable, compress, rotate, fallback, advances)
        let cases: &[(&str, FailoverReason, bool, bool, bool, bool, bool)] = &[
            (
                "HTTP 401: unauthorized",
                FailoverReason::Auth,
                false,
                false,
                true,
                true,
                true,
            ),
            (
                "HTTP 402: payment required, insufficient credits",
                FailoverReason::Billing,
                false,
                false,
                true,
                true,
                true,
            ),
            (
                "HTTP 402: usage limit, try again in 5 minutes",
                FailoverReason::RateLimit,
                true,
                false,
                true,
                true,
                true,
            ),
            (
                "HTTP 403: forbidden",
                FailoverReason::Auth,
                false,
                false,
                false,
                true,
                true,
            ),
            (
                "HTTP 403: insufficient balance",
                FailoverReason::Billing,
                false,
                false,
                true,
                true,
                true,
            ),
            (
                "HTTP 403: not available in your region",
                FailoverReason::RegionBlocked,
                false,
                false,
                false,
                true,
                true,
            ),
            (
                "HTTP 404: model_not_found",
                FailoverReason::ModelNotFound,
                false,
                false,
                false,
                true,
                true,
            ),
            (
                "HTTP 404: Not Found",
                FailoverReason::Unknown,
                true,
                false,
                false,
                false,
                true,
            ),
            (
                "HTTP 408: request timeout",
                FailoverReason::Timeout,
                true,
                false,
                false,
                false,
                true,
            ),
            (
                "HTTP 413: request entity too large",
                FailoverReason::PayloadTooLarge,
                true,
                true,
                false,
                false,
                false,
            ),
            (
                "HTTP 429: rate limit exceeded",
                FailoverReason::RateLimit,
                true,
                false,
                true,
                true,
                true,
            ),
            (
                "HTTP 429: server overloaded",
                FailoverReason::Overloaded,
                true,
                false,
                false,
                false,
                true,
            ),
            (
                "HTTP 429: daily quota reached",
                FailoverReason::Billing,
                false,
                false,
                true,
                true,
                true,
            ),
            (
                "HTTP 400: invalid request",
                FailoverReason::FormatError,
                false,
                false,
                false,
                true,
                true,
            ),
            (
                "HTTP 400: maximum context length is 128000 tokens",
                FailoverReason::ContextOverflow,
                true,
                true,
                false,
                false,
                false,
            ),
            (
                "HTTP 400: thinking block signature is invalid",
                FailoverReason::ThinkingSignature,
                true,
                false,
                false,
                false,
                false,
            ),
            (
                "HTTP 500: internal error",
                FailoverReason::ServerError,
                true,
                false,
                false,
                false,
                true,
            ),
            (
                "HTTP 503: service unavailable",
                FailoverReason::ServerError,
                true,
                false,
                false,
                false,
                true,
            ),
        ];
        for (message, reason, retryable, compress, rotate, fallback, advances) in cases {
            let c = classified(message);
            assert_eq!(c.reason, *reason, "{message}");
            assert_eq!(c.retryable, *retryable, "{message}");
            assert_eq!(c.should_compress, *compress, "{message}");
            assert_eq!(c.should_rotate_credential, *rotate, "{message}");
            assert_eq!(c.should_fallback, *fallback, "{message}");
            assert_eq!(pool_advances(&c), *advances, "{message}");
        }
    }

    #[test]
    fn nous_403_is_policy_blocked_not_auth() {
        let c = classify_transport_error(
            &TransportError::Provider("HTTP 403: forbidden".to_owned()),
            "nous",
        );
        assert_eq!(c.reason, FailoverReason::ProviderPolicyBlocked);
        assert!(pool_advances(&c));
    }

    #[test]
    fn transport_and_invalid_response_classification() {
        let timeout = classify_transport_error(
            &TransportError::Transport("connection timed out".to_owned()),
            "openai",
        );
        assert_eq!(timeout.reason, FailoverReason::Timeout);
        assert!(timeout.retryable);
        assert!(pool_advances(&timeout));

        let ssl = classify_transport_error(
            &TransportError::Transport(
                "certificate verify failed: self-signed certificate".to_owned(),
            ),
            "openai",
        );
        assert_eq!(ssl.reason, FailoverReason::SslCertVerification);
        assert!(ssl.should_fallback);
        assert!(!ssl.retryable);
        assert!(pool_advances(&ssl));

        let invalid = classify_transport_error(
            &TransportError::InvalidResponse("response has no choices[0]".to_owned()),
            "openai",
        );
        assert_eq!(invalid.reason, FailoverReason::FormatError);
        assert!(!invalid.retryable);
        assert!(invalid.should_fallback);
        assert!(pool_advances(&invalid));
    }

    #[test]
    fn deterministic_refusals_stop_the_pool() {
        let denied = classified("HTTP 400: data_policy_denied");
        assert_eq!(denied.reason, FailoverReason::DataPolicyDenied);
        assert!(!pool_advances(&denied));

        let reasoning = classified("HTTP 400: reasoning is mandatory for this route");
        assert_eq!(reasoning.reason, FailoverReason::ReasoningConfiguration);
        assert!(!pool_advances(&reasoning));

        let content = classified("HTTP 400: content policy violation");
        assert_eq!(content.reason, FailoverReason::ContentPolicyBlocked);
        assert!(content.should_fallback);
        assert!(pool_advances(&content), "another provider may not block");
    }

    #[test]
    fn status_parsing() {
        assert_eq!(parse_status("HTTP 401: unauthorized"), Some(401));
        assert_eq!(parse_status("HTTP 500: boom"), Some(500));
        assert_eq!(parse_status("no status here"), None);
        assert_eq!(parse_status("HTTP : broken"), None);
    }
}
