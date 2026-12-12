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

use std::sync::{Arc, Mutex};

use hermes_llm::{
    NormalizedEvent, NormalizedRequest, NormalizedResponse, Transport, TransportError,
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
}

/// Fallback pool transport; see module docs.
pub struct PoolTransport {
    entries: Vec<PoolEntry>,
    attempts: Arc<Mutex<Vec<AttemptRecord>>>,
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
    match error {
        TransportError::Provider(message) => {
            TransportError::Provider(sanitize_error_text(&message))
        }
        TransportError::Transport(message) => {
            TransportError::Transport(sanitize_error_text(&message))
        }
        TransportError::InvalidResponse(message) => {
            TransportError::InvalidResponse(sanitize_error_text(&message))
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

impl PoolTransport {
    /// Build a pool from ordered rungs (primary first).
    pub fn new(entries: Vec<PoolEntry>) -> Result<Self, PoolError> {
        if entries.is_empty() {
            return Err(PoolError::EmptyPool);
        }
        Ok(PoolTransport {
            entries,
            attempts: Arc::new(Mutex::new(Vec::new())),
        })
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

    fn record(&self, record: AttemptRecord) {
        self.attempts
            .lock()
            .expect("pool attempt log poisoned")
            .push(record);
    }

    fn outcome_for(classified: &ClassifiedError, has_next_rung: bool) -> AttemptOutcome {
        let reason = classified.reason;
        let status_code = classified.status_code;
        if has_next_rung && pool_advances(classified) {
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

#[async_trait::async_trait]
impl Transport for PoolTransport {
    async fn complete(
        &self,
        req: &NormalizedRequest,
    ) -> Result<NormalizedResponse, TransportError> {
        let call_id = hermes_contracts::Uuid::new_v4().to_string();
        let last_index = self.entries.len() - 1;
        for (index, entry) in self.entries.iter().enumerate() {
            let rung_request = entry.request_for(req);
            let model_sent = rung_request.model.clone();
            match entry.transport.complete(&rung_request).await {
                Ok(response) => {
                    self.record(AttemptRecord {
                        call_id: call_id.clone(),
                        rung_index: index,
                        provider: entry.provider.clone(),
                        model: model_sent,
                        credential_label: entry.credential_label.clone(),
                        complete: true,
                        outcome: AttemptOutcome::Success,
                    });
                    return Ok(response);
                }
                Err(error) => {
                    let classified = classify_transport_error(&error, &entry.provider);
                    let outcome = Self::outcome_for(&classified, index < last_index);
                    let advanced = matches!(outcome, AttemptOutcome::Advanced { .. });
                    self.record(AttemptRecord {
                        call_id: call_id.clone(),
                        rung_index: index,
                        provider: entry.provider.clone(),
                        model: model_sent,
                        credential_label: entry.credential_label.clone(),
                        complete: true,
                        outcome,
                    });
                    if advanced {
                        continue;
                    }
                    return Err(sanitize_transport_error(error));
                }
            }
        }
        unreachable!("pool has at least one rung and every path returns")
    }

    async fn stream(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        let call_id = hermes_contracts::Uuid::new_v4().to_string();
        let last_index = self.entries.len() - 1;
        for (index, entry) in self.entries.iter().enumerate() {
            let rung_request = entry.request_for(req);
            let model_sent = rung_request.model.clone();
            match entry.transport.stream(&rung_request).await {
                Ok(events) => {
                    self.record(AttemptRecord {
                        call_id: call_id.clone(),
                        rung_index: index,
                        provider: entry.provider.clone(),
                        model: model_sent,
                        credential_label: entry.credential_label.clone(),
                        complete: false,
                        outcome: AttemptOutcome::Success,
                    });
                    return Ok(events);
                }
                Err(error) => {
                    let classified = classify_transport_error(&error, &entry.provider);
                    let outcome = Self::outcome_for(&classified, index < last_index);
                    let advanced = matches!(outcome, AttemptOutcome::Advanced { .. });
                    self.record(AttemptRecord {
                        call_id: call_id.clone(),
                        rung_index: index,
                        provider: entry.provider.clone(),
                        model: model_sent,
                        credential_label: entry.credential_label.clone(),
                        complete: false,
                        outcome,
                    });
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
}
