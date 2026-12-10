//! Elicitation policy: server-initiated requests for human input during a
//! tool call (Python `tools/mcp/elicitation.py`).
//!
//! House rule for this port: elicitation DECLINES by default and never
//! blocks waiting for a human. The default policy declines everything with
//! a recorded reason; a wrapping policy adds a hard timeout after which the
//! request also declines (recorded as timed out) instead of hanging a tool
//! call forever. A future interactive surface may supply its own policy
//! behind the same trait; nothing here can block indefinitely because the
//! timeout wrapper is applied by [`HermesClientHandler`](super::HermesClientHandler)
//! around whatever policy is configured.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::Value;

/// One field the server asked the user to fill in (form elicitation).
#[derive(Debug, Clone, PartialEq)]
pub struct ElicitationField {
    /// Field name in the requested form.
    pub name: String,
    /// Human-readable label.
    pub label: String,
    /// Whether a value is required.
    pub required: bool,
}

/// A distilled elicitation request, independent of rmcp wire types so tests
/// and alternate policies do not need a live session.
#[derive(Debug, Clone, PartialEq)]
pub struct ElicitationRequest {
    /// Server name that sent the request, when known.
    pub server: Option<String>,
    /// Message shown to the user.
    pub message: String,
    /// Requested form fields (empty for URL elicitation).
    pub fields: Vec<ElicitationField>,
    /// URL for URL-mode elicitation (`None` in form mode).
    pub url: Option<String>,
}

/// The policy's answer to one elicitation request.
#[derive(Debug, Clone, PartialEq)]
pub enum ElicitationDecision {
    /// Accept with these form values.
    Accept(Value),
    /// Decline with a recorded reason (the default outcome).
    Decline {
        /// Why the request was declined; always recorded.
        reason: String,
    },
    /// Cancel (user explicitly cancelled; distinct from decline on the wire).
    Cancel {
        /// Why the request was cancelled.
        reason: String,
    },
}

/// What ultimately happened to one elicitation request, for the record log.
#[derive(Debug, Clone, PartialEq)]
pub enum ElicitationOutcome {
    /// Policy accepted.
    Accepted,
    /// Policy declined (reason recorded in the log entry).
    Declined,
    /// Policy cancelled.
    Cancelled,
    /// The timeout wrapper fired before the policy answered.
    TimedOut,
}

/// One append-only record of a handled elicitation request.
#[derive(Debug, Clone, PartialEq)]
pub struct ElicitationRecord {
    /// Server that asked, when known.
    pub server: Option<String>,
    /// Message the server sent.
    pub message: String,
    /// Final outcome.
    pub outcome: ElicitationOutcome,
    /// Recorded reason (decline message, timeout note, ...).
    pub reason: String,
}

/// Thread-safe append-only log of elicitation outcomes.
#[derive(Debug, Default, Clone)]
pub struct ElicitationRecorder {
    records: Arc<Mutex<Vec<ElicitationRecord>>>,
}

impl ElicitationRecorder {
    /// Create an empty recorder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append one record.
    pub fn record(&self, record: ElicitationRecord) {
        if let Ok(mut guard) = self.records.lock() {
            guard.push(record);
        }
    }

    /// Snapshot of all records in arrival order.
    pub fn records(&self) -> Vec<ElicitationRecord> {
        self.records
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }
}

/// Pluggable elicitation behaviour. Implementations must return promptly;
/// the handler additionally enforces a timeout around `decide`.
#[async_trait::async_trait]
pub trait ElicitationPolicy: Send + Sync {
    /// Decide one request. Default implementations decline.
    async fn decide(&self, request: &ElicitationRequest) -> ElicitationDecision;
}

/// The shipped default: decline everything, immediately, with a reason.
/// Mirrors Python non-interactive surfaces (gateway/cron never prompt) and
/// rmcp's own default handler, but with the reason recorded.
#[derive(Debug, Default, Clone, Copy)]
pub struct DeclineAllPolicy;

#[async_trait::async_trait]
impl ElicitationPolicy for DeclineAllPolicy {
    async fn decide(&self, _request: &ElicitationRequest) -> ElicitationDecision {
        ElicitationDecision::Decline {
            reason: "declined-by-default-policy".to_string(),
        }
    }
}

/// Wraps a policy with a hard timeout: if the inner policy does not answer
/// within `timeout`, the outcome is a decline recorded as timed out. This
/// is the "never block waiting for a human" guarantee.
pub struct TimeoutPolicy<P: ElicitationPolicy> {
    /// Inner policy (often [`DeclineAllPolicy`], which answers instantly).
    pub inner: Arc<P>,
    /// Maximum time to wait for the inner policy.
    pub timeout: Duration,
}

impl<P: ElicitationPolicy> TimeoutPolicy<P> {
    /// Wrap `inner` with `timeout`.
    pub fn new(inner: P, timeout: Duration) -> Self {
        Self {
            inner: Arc::new(inner),
            timeout,
        }
    }
}

#[async_trait::async_trait]
impl<P: ElicitationPolicy> ElicitationPolicy for TimeoutPolicy<P> {
    async fn decide(&self, request: &ElicitationRequest) -> ElicitationDecision {
        match tokio::time::timeout(self.timeout, self.inner.decide(request)).await {
            Ok(decision) => decision,
            Err(_elapsed) => ElicitationDecision::Decline {
                reason: "elicitation-timeout".to_string(),
            },
        }
    }
}

/// Convert a policy decision into an outcome + recorded reason.
pub fn outcome_of(decision: &ElicitationDecision) -> (ElicitationOutcome, String) {
    match decision {
        ElicitationDecision::Accept(_) => (ElicitationOutcome::Accepted, String::new()),
        ElicitationDecision::Decline { reason } => (ElicitationOutcome::Declined, reason.clone()),
        ElicitationDecision::Cancel { reason } => (ElicitationOutcome::Cancelled, reason.clone()),
    }
}
