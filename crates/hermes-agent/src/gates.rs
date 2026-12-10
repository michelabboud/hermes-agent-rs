//! Stop gates: verification-hold consult before final-text acceptance.
//!
//! Subset of Python `agent/turn_stop_gates.py::apply_stop_gates`: when the
//! model stops with a text answer, a gate may keep the turn going by
//! holding the candidate (persisted as an interim row, kept as the
//! budget-exhaustion fallback) and appending a user-role nudge. Python's
//! four concrete gates (late LSP verdicts, verify-on-stop, `pre_verify`
//! hook, kanban terminal-tool guard) land with their owning crates; this
//! crate carries only the consult point they will plug into.
//!
//! The consult is available both as the object-safe [`StopGate`] trait and
//! as a plain function pointer ([`Agent::with_stop_gate_fn`]) for
//! trait-free callers. Default (no gate installed) is pass.

/// Verdict of one stop-gate consult over a candidate final answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateDecision {
    /// Accept the candidate as the turn's final text.
    Pass,
    /// Hold the candidate: persist it as an interim row, append `nudge` as
    /// a user-role row, and re-enter the loop for another model call.
    Hold {
        /// Synthetic user-role nudge shown to the model (not persisted as a
        /// durable row in this subset; Python flags it synthetic).
        nudge: String,
    },
}

impl GateDecision {
    /// Convenience constructor for a hold verdict.
    pub fn hold(nudge: impl Into<String>) -> Self {
        GateDecision::Hold {
            nudge: nudge.into(),
        }
    }
}

/// Verification-hold hook consulted before a final text is accepted.
/// Implementations must be cheap and non-blocking (consulted inline).
pub trait StopGate: Send + Sync {
    /// Decide whether `candidate` may end the turn. `messages` is the
    /// working transcript before the candidate row is appended (joined
    /// continuation fragments already applied).
    fn consult(&self, candidate: &str, messages: &[serde_json::Value]) -> GateDecision;
}

/// Gate that always passes — the default when no gate is installed.
#[derive(Debug, Default)]
pub struct PassGate;

impl StopGate for PassGate {
    fn consult(&self, _candidate: &str, _messages: &[serde_json::Value]) -> GateDecision {
        GateDecision::Pass
    }
}

/// Adapter wrapping a plain function pointer as a [`StopGate`].
pub struct FnGate(pub fn(&str, &[serde_json::Value]) -> GateDecision);

impl StopGate for FnGate {
    fn consult(&self, candidate: &str, messages: &[serde_json::Value]) -> GateDecision {
        (self.0)(candidate, messages)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_gate_always_passes() {
        assert_eq!(PassGate.consult("anything", &[]), GateDecision::Pass);
    }

    #[test]
    fn fn_gate_delegates_to_function() {
        fn hold_drafts(candidate: &str, _messages: &[serde_json::Value]) -> GateDecision {
            if candidate.contains("draft") {
                GateDecision::hold("verify first")
            } else {
                GateDecision::Pass
            }
        }
        let gate = FnGate(hold_drafts);
        assert_eq!(
            gate.consult("a draft answer", &[]),
            GateDecision::hold("verify first")
        );
        assert_eq!(gate.consult("final answer", &[]), GateDecision::Pass);
    }
}
