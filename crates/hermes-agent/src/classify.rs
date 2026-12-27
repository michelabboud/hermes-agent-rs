//! Transport-error classification as data (Wave 2 recovery subset).
//!
//! Rust port of the pattern-table verdicts in Python
//! `agent/error_classifier.py` (`FailoverReason`) collapsed to the six
//! classes the turn loop acts on:
//!
//! | Class | Python reasons (subset) | Loop action |
//! |---|---|---|
//! | [`FailoverClass::Overflow`] | `context_overflow`, `payload_too_large` | byte-scored compaction restart |
//! | [`FailoverClass::ContentPolicy`] | `content_policy_blocked`, `guardrail_blocked` | fail fast, never retry unchanged |
//! | [`FailoverClass::Billing`] | `billing` | fail fast (credential pool is W2-A2) |
//! | [`FailoverClass::Auth`] | `auth`, `auth_permanent` | fail fast (credential refresh is W2-A2) |
//! | [`FailoverClass::Retryable`] | `rate_limit`, `overloaded`, `server_error`, `timeout`, `unknown` | retry within `max_retries` |
//! | [`FailoverClass::NonRetryable`] | `format_error`, `model_not_found` subset | fail fast |
//!
//! After explicit usage-window and authentication refusals, check content-policy phrases
//! first (deterministic per request), then throttle wording (a throttling
//! error that mentions tokens is rate limiting, not overflow — Python
//! matches rate-limit before overflow), then empty-provider advisories
//! (they often mention `max_tokens`), then overflow patterns/codes, then
//! billing phrases, then auth phrases, then the HTTP status parsed from
//! the `HTTP <status>:` prefix `hermes-llm` stamps on provider errors,
//! then the [`TransportError`] variant fallback.
//!
//! Patterns are lowercased substrings, kept as data tables below so the
//! integrator can widen them per provider without touching control flow.

use hermes_llm::TransportError;

/// Recovery class for one transport failure (see module table).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailoverClass {
    /// Back off and retry on the same transport within the retry cap.
    Retryable,
    /// Context/payload too large: compact the working transcript (byte-scored)
    /// and restart the call within the compression-attempt cap.
    Overflow,
    /// Authentication rejected: fail fast this wave (pool rotation lands in W2-A2).
    Auth,
    /// Billing/credit wall: fail fast this wave (pool rotation lands in W2-A2).
    Billing,
    /// Deterministic request rejection (bad shape, unknown model): fail fast.
    NonRetryable,
    /// Provider safety filter rejected this prompt: fail fast, never resend
    /// unchanged. The Python "refuse to persist/erasure" semantics are
    /// deferred — this subset fails the turn and persists no assistant row.
    ContentPolicy,
}

/// Content-policy phrases (Python `_CONTENT_POLICY_BLOCKED_PATTERNS` +
/// guardrail subset, verbatim provider wordings).
const CONTENT_POLICY_PATTERNS: &[&str] = &[
    "content_filter",
    "prompt was flagged by our safety",
    "your request was flagged by",
    "violates our usage policies",
    "violates openai's usage policies",
    "responses cannot be generated due to safety",
    "flagged for possible cybersecurity risk",
    "responsibleaipolicyviolation",
    "data_inspection_failed",
    "prompt injection patterns detected",
    "no endpoints available matching your guardrail",
    "no endpoints available matching your data policy",
];

/// Throttle wording wins over overflow wording (Python rate-limit-first note).
const THROTTLE_PATTERNS: &[&str] = &[
    "throttl",
    "rate limit",
    "rate_limit",
    "too many requests",
    "requests per minute",
    "tokens per minute",
];

/// Empty-provider advisories, checked before overflow: the body often
/// mentions `max_tokens` (Python `_EMPTY_PROVIDER_RESPONSE_PATTERNS`).
const EMPTY_PROVIDER_PATTERNS: &[&str] = &[
    "returned an empty response",
    "empty response despite retries",
    "provider returned an empty response",
    "model returning empty responses",
    "empty response stream",
];

/// Context-overflow + payload-too-large markers (Python
/// `_CONTEXT_OVERFLOW_PATTERNS`, `_CONTEXT_OVERFLOW_ERROR_CODES`,
/// `_PAYLOAD_TOO_LARGE_PATTERNS` subset). Bare `max_tokens` is load-bearing
/// in Python (the output-cap path keys off it); kept here.
const OVERFLOW_PATTERNS: &[&str] = &[
    "context_length_exceeded",
    "context_window_exceeded",
    "max_tokens_exceeded",
    "context length exceeded",
    "context length",
    "context size",
    "maximum context",
    "context window",
    "prompt is too long",
    "prompt exceeds max length",
    "max_tokens",
    "maximum number of tokens",
    "maximum number of input tokens",
    "exceeds the max_model_len",
    "max_model_len",
    "prompt length",
    "input is too long",
    "maximum model length",
    "maximum allowed input length",
    "exceeds maximum input length",
    "max input token",
    "input token",
    "token limit",
    "too many tokens",
    "reduce the length",
    "exceeds the limit",
    "slot context",
    "n_ctx_slot",
    "range of input length should be",
    "must be less than max_seq_len",
    "payload too large",
    "request entity too large",
    "request_too_large",
    "error code: 413",
    "request exceeds the maximum size",
];

/// Billing phrases (Python `_BILLING_PATTERNS` subset).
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
    "hard billing limit",
    "billing_not_active",
    "exceeded your current quota",
    "out of extra usage",
    "out of funds",
    "balance_depleted",
    "insufficient funds",
    "budget limit exceeded",
    "spending limit",
    "model_not_supported_on_free_tier",
    "not available on the free tier",
    "insufficient_credits_for_paid_model",
];

/// Auth phrases (Python `_AUTH_PATTERNS` subset).
const AUTH_PATTERNS: &[&str] = &[
    "invalid api key",
    "invalid_api_key",
    "incorrect api key provided",
    "api key not valid",
    "api_key_invalid",
    "authentication",
    "unauthorized",
    "error code: 401",
    "invalid token",
    "token expired",
    "token has been revoked",
    "token revoked",
    "access denied",
    "forbidden",
];

/// Classify one transport error into its recovery class (see module docs
/// for the load-bearing check order).
pub fn classify(error: &TransportError) -> FailoverClass {
    if hermes_providers::usage_window_exhausted(error) {
        return FailoverClass::Billing;
    }
    let message = error_message(error).to_ascii_lowercase();
    // Provider prose can mention throttling even when the wire rejected the
    // login. Retrying could select a different account on the next preflight.
    if matches!(error, TransportError::Provider(_))
        && message.starts_with("http ")
        && matches!(http_status(&message), Some(401 | 403))
    {
        return FailoverClass::Auth;
    }
    if contains_any(&message, CONTENT_POLICY_PATTERNS) {
        return FailoverClass::ContentPolicy;
    }
    if contains_any(&message, THROTTLE_PATTERNS) {
        return FailoverClass::Retryable;
    }
    if contains_any(&message, EMPTY_PROVIDER_PATTERNS) {
        return FailoverClass::Retryable;
    }
    if contains_any(&message, OVERFLOW_PATTERNS) {
        return FailoverClass::Overflow;
    }
    if contains_any(&message, BILLING_PATTERNS) {
        return FailoverClass::Billing;
    }
    if contains_any(&message, AUTH_PATTERNS) {
        return FailoverClass::Auth;
    }
    if let Some(status) = http_status(&message) {
        return match status {
            413 => FailoverClass::Overflow,
            402 => FailoverClass::Billing,
            401 | 403 => FailoverClass::Auth,
            408 | 429 => FailoverClass::Retryable,
            500..=599 => FailoverClass::Retryable,
            _ => FailoverClass::NonRetryable,
        };
    }
    match error {
        TransportError::Provider(_) | TransportError::Transport(_) => FailoverClass::Retryable,
        TransportError::InvalidResponse(_) => FailoverClass::NonRetryable,
    }
}

fn error_message(error: &TransportError) -> &str {
    match error {
        TransportError::Provider(text)
        | TransportError::Transport(text)
        | TransportError::InvalidResponse(text) => text,
    }
}

fn contains_any(message: &str, patterns: &[&str]) -> bool {
    patterns.iter().any(|pattern| message.contains(pattern))
}

/// Parse the `HTTP <status>` prefix `hermes-llm` stamps on provider errors
/// (`Provider(format!("HTTP {status}: {detail}"))`).
fn http_status(message: &str) -> Option<u16> {
    let start = message.find("http ")? + "http ".len();
    let digits: String = message[start..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn provider(text: &str) -> TransportError {
        TransportError::Provider(text.to_owned())
    }

    #[test]
    fn classifier_table_cases() {
        let cases: &[(TransportError, FailoverClass)] = &[
            // Overflow: codes, bare markers, payload-too-large.
            (
                provider("HTTP 400: context_length_exceeded"),
                FailoverClass::Overflow,
            ),
            (
                provider("prompt is too long (max_tokens=8192)"),
                FailoverClass::Overflow,
            ),
            (
                provider("input is too long: too many tokens"),
                FailoverClass::Overflow,
            ),
            (
                provider("HTTP 413: payload too large"),
                FailoverClass::Overflow,
            ),
            (
                provider("request_too_large: request entity too large"),
                FailoverClass::Overflow,
            ),
            // Throttle wording beats overflow wording.
            (
                provider("ThrottlingException: too many tokens per minute"),
                FailoverClass::Retryable,
            ),
            (
                provider("HTTP 429: rate limit exceeded"),
                FailoverClass::Retryable,
            ),
            // Empty-provider advisory beats the max_tokens overflow marker.
            (
                provider("provider returned an empty response (max_tokens=0)"),
                FailoverClass::Retryable,
            ),
            // Billing phrases and status-only 402.
            (
                provider("HTTP 402: insufficient credits"),
                FailoverClass::Billing,
            ),
            (
                provider("HTTP 402: payment required"),
                FailoverClass::Billing,
            ),
            (provider("HTTP 402"), FailoverClass::Billing),
            // Auth phrases and status-only 401/403.
            (provider("HTTP 401: invalid api key"), FailoverClass::Auth),
            (provider("HTTP 401"), FailoverClass::Auth),
            (provider("HTTP 403"), FailoverClass::Auth),
            // Content policy beats generic 400 handling.
            (
                provider("HTTP 400: content_filter violation"),
                FailoverClass::ContentPolicy,
            ),
            (
                provider("your request was flagged by our safety system"),
                FailoverClass::ContentPolicy,
            ),
            // Status fallbacks.
            (
                provider("HTTP 500: internal error"),
                FailoverClass::Retryable,
            ),
            (provider("HTTP 503: unavailable"), FailoverClass::Retryable),
            (
                provider("HTTP 404: model not found"),
                FailoverClass::NonRetryable,
            ),
            (
                provider("HTTP 400: bad temperature parameter"),
                FailoverClass::NonRetryable,
            ),
            // Variant fallbacks with no markers at all.
            (provider("down"), FailoverClass::Retryable),
            (
                TransportError::Transport("connection reset".into()),
                FailoverClass::Retryable,
            ),
            (
                TransportError::InvalidResponse("no choices".into()),
                FailoverClass::NonRetryable,
            ),
        ];
        for (error, expected) in cases {
            assert_eq!(classify(error), *expected, "classify({error:?})");
        }
    }

    #[test]
    fn http_status_parses_llm_prefix() {
        assert_eq!(http_status("http 413: payload too large"), Some(413));
        assert_eq!(http_status("http 429: slow down"), Some(429));
        assert_eq!(http_status("no status here"), None);
    }
}
