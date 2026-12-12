//! The single canonical goal schema.
//!
//! Python carries the goal JSON shape twice: `hermes_cli/goals.py`
//! (the runtime `GoalState`) and `session_rules/automation.py` (the
//! store-side codec copy). The two field lists are identical today;
//! the drift risk is historical rows written before subgoals,
//! contract, gates, or the wait barrier existed. This crate kills the
//! duality on the Rust side: one canonical [`GoalState`] with a typed
//! [`GoalStatus`], parsing **both** legacy shapes read-only (they
//! decode identically, including Python's falsy-coercion rules via the
//! shared `hermes-session-rules` codec) and writing canonical JSON
//! only.
//!
//! Unknown-field rule (documented deviation from Python, which drops
//! unknown keys on load): unknown **top-level** fields are preserved
//! in [`GoalState::extra`] and re-emitted on write, so a row written
//! by a newer producer survives a round-trip through this crate.
//! Unknown fields nested inside `contract`/`gates` follow Python and
//! are dropped by the shared codec. Known fields always win over
//! `extra` on write.
//!
//! Status vocabulary: Python rows use `active|paused|done|cleared`.
//! The canonical schema adds `failed` (terminal judge/config failure,
//! distinct from a recoverable `paused`) as required by the Wave 4
//! plan. Any other stored status string is corruption, surfaced as
//! [`GoalsError::Corrupt`] — never silently reset.

use hermes_session_rules::automation::{
    DEFAULT_MAX_TURNS, GoalContract, GoalGate, GoalState as RulesGoalState,
};
use hermes_session_rules::{ensure_finite, parse_json};
use serde_json::{Map, Value};

use crate::error::{GoalsError, Result};

pub use hermes_session_rules::automation::{
    DEFAULT_GATE_MAX_RETRIES, DEFAULT_GATE_TIMEOUT_SECONDS,
};

/// Top-level field names of the canonical goal schema (the union of
/// the two Python legacy shapes; they are field-identical).
pub const GOAL_FIELDS: [&str; 20] = [
    "goal",
    "status",
    "turns_used",
    "max_turns",
    "created_at",
    "last_turn_at",
    "last_verdict",
    "last_reason",
    "paused_reason",
    "consecutive_parse_failures",
    "consecutive_transport_failures",
    "subgoals",
    "waiting_on_pid",
    "waiting_on_session",
    "waiting_until",
    "waiting_on_delegations",
    "waiting_reason",
    "waiting_since",
    "contract",
    "gates",
];

/// Canonical goal status. Serializes to the Python spellings plus
/// `failed`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GoalStatus {
    Active,
    Paused,
    Done,
    Failed,
    Cleared,
}

impl GoalStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Paused => "paused",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Cleared => "cleared",
        }
    }

    /// Map a stored status string. Legacy Python values and the
    /// canonical `failed` are accepted; anything else is `None`
    /// (the caller surfaces corruption).
    pub fn from_legacy_str(raw: &str) -> Option<Self> {
        match raw {
            "active" => Some(Self::Active),
            "paused" => Some(Self::Paused),
            "done" => Some(Self::Done),
            "failed" => Some(Self::Failed),
            "cleared" => Some(Self::Cleared),
            _ => None,
        }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Done | Self::Failed | Self::Cleared)
    }

    /// Whether `has_goal` (active or paused) holds, as in Python
    /// `GoalManager.has_goal`. Subgoal ops require it.
    pub fn has_goal(&self) -> bool {
        matches!(self, Self::Active | Self::Paused)
    }

    /// Permitted status transitions. `set_goal` (a fresh goal write)
    /// bypasses this table — Python `set()` replaces any row. Every
    /// other mutation goes through it.
    pub fn can_transition_to(&self, next: Self) -> bool {
        use GoalStatus::*;
        if *self == next {
            // Idempotent re-assertions (pause a paused goal with a new
            // reason, resume an active goal) are permitted.
            return matches!(self, Active | Paused);
        }
        match self {
            Active => matches!(next, Paused | Done | Failed | Cleared),
            Paused => matches!(next, Active | Done | Failed | Cleared),
            Done | Failed => next == Cleared,
            Cleared => false,
        }
    }
}

impl std::fmt::Display for GoalStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Canonical goal state: the Python `GoalState` fields with a typed
/// status, plus preserved unknown top-level fields.
#[derive(Debug, Clone, PartialEq)]
pub struct GoalState {
    pub goal: String,
    pub status: GoalStatus,
    pub turns_used: i64,
    pub max_turns: i64,
    pub created_at: f64,
    pub last_turn_at: f64,
    pub last_verdict: Option<String>,
    pub last_reason: Option<String>,
    pub paused_reason: Option<String>,
    pub consecutive_parse_failures: i64,
    pub consecutive_transport_failures: i64,
    pub subgoals: Vec<String>,
    pub waiting_on_pid: Option<i64>,
    pub waiting_on_session: Option<String>,
    pub waiting_until: f64,
    pub waiting_on_delegations: i64,
    pub waiting_reason: Option<String>,
    pub waiting_since: f64,
    pub contract: GoalContract,
    pub gates: Vec<GoalGate>,
    /// Unknown top-level fields preserved across a round-trip.
    pub extra: Map<String, Value>,
}

/// Incarnation token for a stored goal: the `(created_at, goal
/// text)` pair read BEFORE a long-running turn/evaluation. A
/// goal cleared and re-created mid-turn carries a new generation
/// (new stamp and/or text), so fenced settles captured against
/// the old generation refuse instead of landing on the new goal.
#[derive(Debug, Clone, PartialEq)]
pub struct GoalGeneration {
    created_at_bits: u64,
    goal: String,
}

impl GoalState {
    /// This goal's incarnation token (see [`GoalGeneration`]).
    pub fn generation(&self) -> GoalGeneration {
        GoalGeneration {
            created_at_bits: self.created_at.to_bits(),
            goal: self.goal.clone(),
        }
    }

    /// A fresh active goal (Python `GoalManager.set` field defaults).
    /// `max_turns` falsy (0) falls back to the default, as in Python.
    pub fn new(goal: impl Into<String>, max_turns: i64, created_at: f64) -> Self {
        Self {
            goal: goal.into(),
            status: GoalStatus::Active,
            turns_used: 0,
            max_turns: if max_turns != 0 {
                max_turns
            } else {
                DEFAULT_MAX_TURNS
            },
            created_at,
            last_turn_at: 0.0,
            last_verdict: None,
            last_reason: None,
            paused_reason: None,
            consecutive_parse_failures: 0,
            consecutive_transport_failures: 0,
            subgoals: Vec::new(),
            waiting_on_pid: None,
            waiting_on_session: None,
            waiting_until: 0.0,
            waiting_on_delegations: 0,
            waiting_reason: None,
            waiting_since: 0.0,
            contract: GoalContract::default(),
            gates: Vec::new(),
            extra: Map::new(),
        }
    }

    pub fn has_contract(&self) -> bool {
        !self.contract.is_empty()
    }

    pub fn is_active(&self) -> bool {
        self.status == GoalStatus::Active
    }

    /// Clear the wait barrier (Python `GoalState.clear_wait`).
    pub fn clear_wait(&mut self) {
        self.waiting_on_pid = None;
        self.waiting_on_session = None;
        self.waiting_until = 0.0;
        self.waiting_on_delegations = 0;
        self.waiting_reason = None;
        self.waiting_since = 0.0;
    }

    /// Whether any wait barrier field is set (Python `stop_waiting`
    /// pre-check shape).
    pub fn has_wait_barrier(&self) -> bool {
        self.waiting_on_pid.is_some()
            || self.waiting_on_session.is_some()
            || self.waiting_until != 0.0
    }

    /// Guard a status change through the transition table.
    pub fn transition_to(&mut self, next: GoalStatus) -> Result<()> {
        if !self.status.can_transition_to(next) {
            return Err(GoalsError::InvalidTransition {
                from: self.status.to_string(),
                to: next.to_string(),
            });
        }
        self.status = next;
        Ok(())
    }

    /// Parse stored JSON (either legacy shape) into the canonical
    /// schema. Malformed JSON, a non-object document, or an unknown
    /// status is [`GoalsError::Corrupt`] with an empty key; the store
    /// layer re-keys it with the real `state_meta` key.
    pub fn from_json(raw: &str) -> Result<Self> {
        Self::from_json_with_key("", raw)
    }

    pub fn from_json_with_key(key: &str, raw: &str) -> Result<Self> {
        let value = parse_json(raw).map_err(|e| GoalsError::corrupt(key, e.to_string()))?;
        let map = value
            .as_object()
            .ok_or_else(|| GoalsError::corrupt(key, "goal state must be a JSON object"))?;
        // Known-field decode delegates to the shared codec, which
        // carries Python's falsy coercions and normalizations.
        let rules = RulesGoalState::from_value(&value)
            .map_err(|e| GoalsError::corrupt(key, e.to_string()))?;
        let status = GoalStatus::from_legacy_str(&rules.status).ok_or_else(|| {
            GoalsError::corrupt(key, format!("unknown goal status: {:?}", rules.status))
        })?;
        let extra: Map<String, Value> = map
            .iter()
            .filter(|(k, _)| !GOAL_FIELDS.contains(&k.as_str()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        Ok(Self {
            goal: rules.goal,
            status,
            turns_used: rules.turns_used,
            max_turns: rules.max_turns,
            created_at: rules.created_at,
            last_turn_at: rules.last_turn_at,
            last_verdict: rules.last_verdict,
            last_reason: rules.last_reason,
            paused_reason: rules.paused_reason,
            consecutive_parse_failures: rules.consecutive_parse_failures,
            consecutive_transport_failures: rules.consecutive_transport_failures,
            subgoals: rules.subgoals,
            waiting_on_pid: rules.waiting_on_pid,
            waiting_on_session: rules.waiting_on_session,
            waiting_until: rules.waiting_until,
            waiting_on_delegations: rules.waiting_on_delegations,
            waiting_reason: rules.waiting_reason,
            waiting_since: rules.waiting_since,
            contract: rules.contract,
            gates: rules.gates,
            extra,
        })
    }

    /// Convert to the store-side codec shape (`hermes-session-rules`),
    /// for compression moves that still speak the legacy codec.
    pub fn to_rules(&self) -> RulesGoalState {
        RulesGoalState {
            goal: self.goal.clone(),
            status: self.status.as_str().to_owned(),
            turns_used: self.turns_used,
            max_turns: self.max_turns,
            created_at: self.created_at,
            last_turn_at: self.last_turn_at,
            last_verdict: self.last_verdict.clone(),
            last_reason: self.last_reason.clone(),
            paused_reason: self.paused_reason.clone(),
            consecutive_parse_failures: self.consecutive_parse_failures,
            consecutive_transport_failures: self.consecutive_transport_failures,
            subgoals: self.subgoals.clone(),
            waiting_on_pid: self.waiting_on_pid,
            waiting_on_session: self.waiting_on_session.clone(),
            waiting_until: self.waiting_until,
            waiting_on_delegations: self.waiting_on_delegations,
            waiting_reason: self.waiting_reason.clone(),
            waiting_since: self.waiting_since,
            contract: self.contract.clone(),
            gates: self.gates.clone(),
        }
    }

    /// Build the canonical JSON value: shared-codec fields with the
    /// typed status, then preserved unknowns underneath (known
    /// fields win on collision).
    pub fn to_json_value(&self) -> Result<Value> {
        for (name, v) in [
            ("created_at", self.created_at),
            ("last_turn_at", self.last_turn_at),
            ("waiting_until", self.waiting_until),
            ("waiting_since", self.waiting_since),
        ] {
            if !v.is_finite() {
                return Err(GoalsError::InvalidInput(format!(
                    "goal {name} must be finite"
                )));
            }
        }
        let mut merged = self.extra.clone();
        let known = serde_json::to_value(self.to_rules())
            .map_err(|e| GoalsError::InvalidInput(format!("goal serialization: {e}")))?;
        if let Value::Object(known_map) = known {
            for (k, v) in known_map {
                merged.insert(k, v);
            }
        }
        let value = Value::Object(merged);
        ensure_finite(&value).map_err(GoalsError::from)?;
        Ok(value)
    }

    /// Canonical JSON text (the only form this crate writes).
    pub fn to_json(&self) -> Result<String> {
        let value = self.to_json_value()?;
        serde_json::to_string(&value)
            .map_err(|e| GoalsError::InvalidInput(format!("goal serialization: {e}")))
    }

    /// Validate counters/timestamps/gates for write. Status validity
    /// is structural (typed enum); gate shape reuses the codec rules.
    pub fn validate(&self) -> Result<()> {
        for gate in &self.gates {
            gate.validate().map_err(GoalsError::from)?;
        }
        if self.max_turns < 0 {
            return Err(GoalsError::InvalidInput(
                "goal max_turns must be non-negative".into(),
            ));
        }
        Ok(())
    }
}

/// Split user-typed goal text into a headline + contract from inline
/// `field: value` lines (Python `parse_contract`).
///
/// A headline without an explicit `outcome:` IS the outcome and is
/// not duplicated into the contract. Returns `(headline, contract)`.
pub fn parse_contract(text: &str) -> (String, GoalContract) {
    let mut headline_parts: Vec<String> = Vec::new();
    let mut fields: [Vec<String>; 5] = Default::default();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some((prefix, value)) = line.split_once(':')
            && let Some(idx) = contract_alias_index(prefix.trim())
        {
            let value = value.trim();
            if !value.is_empty() {
                fields[idx].push(value.to_owned());
                continue;
            }
        }
        headline_parts.push(line.to_owned());
    }
    let join = |v: &Vec<String>| v.join(" ").trim().to_owned();
    let contract = GoalContract {
        outcome: join(&fields[0]),
        verification: join(&fields[1]),
        constraints: join(&fields[2]),
        boundaries: join(&fields[3]),
        stop_when: join(&fields[4]),
    };
    (headline_parts.join(" ").trim().to_owned(), contract)
}

/// Alias → contract field index (0=outcome .. 4=stop_when), mirroring
/// `_CONTRACT_ALIASES` in goals.py.
fn contract_alias_index(prefix: &str) -> Option<usize> {
    match prefix.to_ascii_lowercase().as_str() {
        "outcome" | "goal" | "done" | "done when" => Some(0),
        "verification" | "verify" | "verified by" | "evidence" | "proof" => Some(1),
        "constraints" | "constraint" | "preserve" | "must not" | "do not change" => Some(2),
        "boundaries" | "boundary" | "scope" | "allowed" | "files" => Some(3),
        "stop when" | "stop_when" | "blocked" | "stop if blocked" | "give up when" => Some(4),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn transition_table() {
        use GoalStatus::*;
        assert!(Active.can_transition_to(Paused));
        assert!(Active.can_transition_to(Done));
        assert!(Active.can_transition_to(Failed));
        assert!(Paused.can_transition_to(Active));
        assert!(Paused.can_transition_to(Failed));
        assert!(Done.can_transition_to(Cleared));
        assert!(!Done.can_transition_to(Active));
        assert!(!Failed.can_transition_to(Paused));
        assert!(!Cleared.can_transition_to(Active));
        assert!(!Cleared.can_transition_to(Cleared));
        assert!(Active.can_transition_to(Active));
        assert!(!Done.can_transition_to(Done));
    }

    #[test]
    fn parse_contract_aliases_and_headline() {
        let (headline, contract) =
            parse_contract("Ship it\nVerify: pytest passes\nscope: src/\nfree text line");
        assert_eq!(headline, "Ship it free text line");
        assert_eq!(contract.verification, "pytest passes");
        assert_eq!(contract.boundaries, "src/");
        assert_eq!(contract.outcome, "");
        assert!(!contract.is_empty());
        assert_eq!(json!(null), Value::Null);
    }
}
