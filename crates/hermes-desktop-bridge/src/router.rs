//! Incoming-message router tying together the channel registry, the
//! mutation guard, heartbeat liveness, and (optionally) ticket auth.
//!
//! `handle_message` pipeline: validate channel name → look up the
//! channel → liveness gate (a dead peer is rejected; any other live
//! inbound frame counts as a sign of life) → ticket verification when
//! configured → mutation guard → payload validator → handler.

use std::sync::{Arc, Mutex};

use serde_json::Value;

use crate::channel::{ChannelKind, ChannelName, ChannelNameError, ChannelRegistry};
use crate::clock::Clock;
use crate::liveness::{HeartbeatTracker, LivenessError, LivenessState};
use crate::ticket::{TicketError, TicketVerifier};

/// Typed bridge failures. Malformed envelopes and payloads land here;
/// the router never panics on untrusted input.
#[derive(Debug, thiserror::Error)]
pub enum BridgeError {
    #[error("malformed envelope: {0}")]
    MalformedEnvelope(String),
    #[error("invalid channel name: {0}")]
    InvalidChannelName(#[from] ChannelNameError),
    #[error("unknown channel: {channel}")]
    UnknownChannel { channel: String },
    #[error("mutation rejected on channel {channel}: {reason}")]
    MutationRejected { channel: String, reason: String },
    #[error("payload validation failed on channel {channel}: {message}")]
    ValidationFailed { channel: String, message: String },
    #[error("handler failed on channel {channel}: {message}")]
    HandlerFailed { channel: String, message: String },
    #[error("ticket authentication failed: {0}")]
    Ticket(#[from] TicketError),
    #[error("ticket required but envelope carries none (channel {channel})")]
    MissingTicket { channel: String },
    #[error("peer liveness is dead; refusing message on channel {channel}")]
    PeerDead { channel: String },
}

/// One incoming bridge message.
#[derive(Debug, Clone, PartialEq)]
pub struct Envelope {
    pub channel: String,
    pub payload: Value,
    pub request_id: Option<String>,
    /// Caller-declared mutation intent. The guard rejects mutating
    /// intent (or a mutation handler) on a read-only channel.
    pub mutating: bool,
    pub ticket: Option<String>,
    pub required_scope: Option<String>,
}

impl Envelope {
    pub fn new(channel: impl Into<String>, payload: Value) -> Self {
        Self {
            channel: channel.into(),
            payload,
            request_id: None,
            mutating: false,
            ticket: None,
            required_scope: None,
        }
    }

    pub fn with_request_id(mut self, request_id: impl Into<String>) -> Self {
        self.request_id = Some(request_id.into());
        self
    }

    pub fn with_mutating(mut self, mutating: bool) -> Self {
        self.mutating = mutating;
        self
    }

    pub fn with_ticket(mut self, ticket: impl Into<String>) -> Self {
        self.ticket = Some(ticket.into());
        self
    }

    pub fn with_required_scope(mut self, scope: impl Into<String>) -> Self {
        self.required_scope = Some(scope.into());
        self
    }

    /// Parse an envelope from a decoded JSON value. `channel` must be
    /// a string; `payload` defaults to `null` when absent; optional
    /// fields must have their declared types when present.
    pub fn from_value(value: &Value) -> Result<Self, BridgeError> {
        let malformed = |why: String| BridgeError::MalformedEnvelope(why);
        let obj = value
            .as_object()
            .ok_or_else(|| malformed("envelope must be a JSON object".to_string()))?;
        let channel = obj
            .get("channel")
            .and_then(Value::as_str)
            .ok_or_else(|| malformed("envelope channel must be a string".to_string()))?
            .to_string();
        let payload = obj.get("payload").cloned().unwrap_or(Value::Null);
        let request_id = match obj.get("request_id") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => {
                return Err(malformed(
                    "envelope request_id must be a string".to_string(),
                ));
            }
        };
        let mutating = match obj.get("mutating") {
            None => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err(malformed("envelope mutating must be a boolean".to_string())),
        };
        let ticket = match obj.get("ticket") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => return Err(malformed("envelope ticket must be a string".to_string())),
        };
        let required_scope = match obj.get("required_scope") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => {
                return Err(malformed(
                    "envelope required_scope must be a string".to_string(),
                ));
            }
        };
        Ok(Self {
            channel,
            payload,
            request_id,
            mutating,
            ticket,
            required_scope,
        })
    }

    pub fn to_value(&self) -> Value {
        let mut obj = serde_json::Map::new();
        obj.insert("channel".to_string(), Value::String(self.channel.clone()));
        obj.insert("payload".to_string(), self.payload.clone());
        if let Some(id) = &self.request_id {
            obj.insert("request_id".to_string(), Value::String(id.clone()));
        }
        obj.insert("mutating".to_string(), Value::Bool(self.mutating));
        if let Some(ticket) = &self.ticket {
            obj.insert("ticket".to_string(), Value::String(ticket.clone()));
        }
        if let Some(scope) = &self.required_scope {
            obj.insert("required_scope".to_string(), Value::String(scope.clone()));
        }
        Value::Object(obj)
    }
}

/// A successful routing outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct Reply {
    pub channel: String,
    pub request_id: Option<String>,
    pub payload: Value,
}

/// Channel allowlist guard: only channels flagged [`ChannelKind::Mutating`]
/// may carry mutation intent or invoke mutation handlers.
#[derive(Debug, Clone, Copy, Default)]
pub struct MutationGuard;

impl MutationGuard {
    pub fn check(
        channel: &str,
        kind: ChannelKind,
        envelope_mutating: bool,
        handler_is_mutation: bool,
    ) -> Result<(), BridgeError> {
        if kind == ChannelKind::ReadOnly && (envelope_mutating || handler_is_mutation) {
            let reason = if handler_is_mutation && envelope_mutating {
                "channel is read-only but the envelope declares mutation and the handler is a mutation handler"
            } else if handler_is_mutation {
                "channel is read-only but the handler is a mutation handler"
            } else {
                "channel is read-only but the envelope declares mutation intent"
            };
            return Err(BridgeError::MutationRejected {
                channel: channel.to_string(),
                reason: reason.to_string(),
            });
        }
        Ok(())
    }
}

/// The bridge router. Owns the registry, a liveness tracker, and an
/// optional ticket verifier. Thread-safe: interior mutexes guard the
/// tracker; registry and verifier are fixed at construction.
pub struct BridgeRouter {
    registry: ChannelRegistry,
    liveness: Mutex<HeartbeatTracker<Arc<dyn Clock>>>,
    verifier: Option<TicketVerifier<Arc<dyn Clock>>>,
    require_ticket: bool,
}

impl BridgeRouter {
    pub fn new(registry: ChannelRegistry, tracker: HeartbeatTracker<Arc<dyn Clock>>) -> Self {
        Self {
            registry,
            liveness: Mutex::new(tracker),
            verifier: None,
            require_ticket: false,
        }
    }

    /// Build with a tracker derived from `clock` and the given
    /// liveness thresholds.
    pub fn with_clock(
        registry: ChannelRegistry,
        clock: Arc<dyn Clock>,
        degraded_after_secs: i64,
        dead_after_secs: i64,
    ) -> Result<Self, LivenessError> {
        let tracker = HeartbeatTracker::new(clock, degraded_after_secs, dead_after_secs)?;
        Ok(Self::new(registry, tracker))
    }

    /// Attach ticket verification. When `require_ticket` is set, an
    /// envelope without a ticket is rejected; when unset, a present
    /// ticket is still verified (and consumed via the replay guard).
    pub fn with_verifier(
        mut self,
        verifier: TicketVerifier<Arc<dyn Clock>>,
        require_ticket: bool,
    ) -> Self {
        self.verifier = Some(verifier);
        self.require_ticket = require_ticket;
        self
    }

    pub fn registry(&self) -> &ChannelRegistry {
        &self.registry
    }

    /// Current evaluated liveness state.
    pub fn liveness_state(&self) -> LivenessState {
        match self.liveness.lock() {
            Ok(mut tracker) => tracker.poll(),
            Err(poisoned) => poisoned.into_inner().poll(),
        }
    }

    /// Route one envelope end to end.
    pub fn handle_message(&self, envelope: Envelope) -> Result<Reply, BridgeError> {
        let name = ChannelName::new(&envelope.channel)?;
        let entry = self
            .registry
            .get(&name)
            .ok_or_else(|| BridgeError::UnknownChannel {
                channel: name.to_string(),
            })?;

        // Liveness gate: dead peers are refused before any work; any
        // other inbound frame is a sign of life (upstream desktop
        // "any-inbound" heartbeat semantics).
        {
            let mut tracker = self.liveness.lock().map_err(|_| {
                BridgeError::MalformedEnvelope("liveness tracker poisoned".to_string())
            })?;
            if tracker.poll() == LivenessState::Dead {
                return Err(BridgeError::PeerDead {
                    channel: name.to_string(),
                });
            }
            tracker.record_seen();
        }

        if let Some(verifier) = &self.verifier {
            match &envelope.ticket {
                Some(ticket) => {
                    let claims = verifier.verify_with_replay(ticket)?;
                    if let Some(scope) = &envelope.required_scope {
                        TicketVerifier::<Arc<dyn Clock>>::require_scope(&claims, scope)?;
                    }
                }
                None if self.require_ticket => {
                    return Err(BridgeError::MissingTicket {
                        channel: name.to_string(),
                    });
                }
                None => {}
            }
        }

        MutationGuard::check(
            name.as_str(),
            entry.kind,
            envelope.mutating,
            entry.handler.is_mutation(),
        )?;

        entry
            .validator
            .validate(&envelope.payload)
            .map_err(|e| BridgeError::ValidationFailed {
                channel: name.to_string(),
                message: e.message,
            })?;

        let payload =
            entry
                .handler
                .handle(&envelope.payload)
                .map_err(|e| BridgeError::HandlerFailed {
                    channel: name.to_string(),
                    message: e.message,
                })?;

        Ok(Reply {
            channel: name.to_string(),
            request_id: envelope.request_id.clone(),
            payload,
        })
    }

    /// Route a JSON-text frame. Malformed JSON is a typed envelope
    /// error, never a panic.
    pub fn handle_raw(&self, raw: &str) -> Result<Reply, BridgeError> {
        let value: Value = serde_json::from_str(raw)
            .map_err(|e| BridgeError::MalformedEnvelope(format!("invalid JSON frame: {e}")))?;
        self.handle_value(&value)
    }

    /// Route a decoded JSON value as an envelope.
    pub fn handle_value(&self, value: &Value) -> Result<Reply, BridgeError> {
        let envelope = Envelope::from_value(value)?;
        self.handle_message(envelope)
    }
}
