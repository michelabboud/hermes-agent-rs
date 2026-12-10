//! Automation-state codecs ported from `session_rules/automation.py`:
//! `GoalContract`, `GoalGate`, `GoalState`, `LoopState`, `HeartbeatState`,
//! plus the completion-folding descriptor helpers.
//!
//! Decode mirrors Python's falsy-coercion rules exactly (a stored `0`
//! for `max_turns` decodes to the default `20`, subgoals are stripped
//! and blanks dropped, gates without a command are dropped).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{
    Result, RulesError, ensure_finite, or_float, or_int, or_str, parse_json, py_bool, py_int,
    py_str, to_json_checked, truthy,
};

pub const DEFAULT_MAX_TURNS: i64 = 20;
pub const DEFAULT_GATE_TIMEOUT_SECONDS: i64 = 300;
pub const DEFAULT_GATE_MAX_RETRIES: i64 = 3;
pub const DEFAULT_MAX_TICKS: i64 = 100;
pub const FOLDED_COMPLETION_TEXT: &str = "[folded into a later completion batch]";

/// The five contract fields, in display order.
pub const CONTRACT_FIELDS: [&str; 5] = [
    "outcome",
    "verification",
    "constraints",
    "boundaries",
    "stop_when",
];

/// True when `value` is a lowercase SHA-256 hex digest — the shape
/// `/goal gate add --freeze` stores (see `freeze_digest` in goals.py).
pub fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .chars()
            .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c))
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GoalContract {
    pub outcome: String,
    pub verification: String,
    pub constraints: String,
    pub boundaries: String,
    pub stop_when: String,
}

impl GoalContract {
    pub fn is_empty(&self) -> bool {
        [
            &self.outcome,
            &self.verification,
            &self.constraints,
            &self.boundaries,
            &self.stop_when,
        ]
        .iter()
        .all(|f| f.trim().is_empty())
    }

    /// Python `to_dict()`: all five fields, untrimmed.
    pub fn to_dict(&self) -> Map<String, Value> {
        let mut map = Map::new();
        for f in CONTRACT_FIELDS {
            let v = match f {
                "outcome" => &self.outcome,
                "verification" => &self.verification,
                "constraints" => &self.constraints,
                "boundaries" => &self.boundaries,
                _ => &self.stop_when,
            };
            map.insert(f.to_owned(), Value::String(v.clone()));
        }
        map
    }

    /// Python `from_dict()`: non-object decodes to empty; values are
    /// `str(v or "").strip()`.
    pub fn from_value(data: Option<&Value>) -> Self {
        let Some(map) = data.and_then(Value::as_object) else {
            return Self::default();
        };
        let field = |name: &str| or_str(map.get(name)).trim().to_owned();
        Self {
            outcome: field("outcome"),
            verification: field("verification"),
            constraints: field("constraints"),
            boundaries: field("boundaries"),
            stop_when: field("stop_when"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoalGate {
    pub command: String,
    #[serde(default = "default_gate_timeout")]
    pub timeout_seconds: i64,
    #[serde(default = "default_gate_retries")]
    pub max_retries: i64,
    #[serde(default)]
    pub attempts: i64,
    #[serde(default)]
    pub last_exit_code: Option<i64>,
    #[serde(default)]
    pub last_output_tail: String,
    #[serde(default)]
    pub frozen: BTreeMap<String, String>,
}

fn default_gate_timeout() -> i64 {
    DEFAULT_GATE_TIMEOUT_SECONDS
}
fn default_gate_retries() -> i64 {
    DEFAULT_GATE_MAX_RETRIES
}

impl Default for GoalGate {
    fn default() -> Self {
        Self {
            command: String::new(),
            timeout_seconds: DEFAULT_GATE_TIMEOUT_SECONDS,
            max_retries: DEFAULT_GATE_MAX_RETRIES,
            attempts: 0,
            last_exit_code: None,
            last_output_tail: String::new(),
            frozen: BTreeMap::new(),
        }
    }
}

impl GoalGate {
    pub fn new(command: impl Into<String>) -> Self {
        Self {
            command: command.into(),
            ..Self::default()
        }
    }

    /// Python `from_dict()`: non-object decodes to a bare gate with an
    /// empty command; falsy numerics fall back to the defaults.
    pub fn from_value(data: Option<&Value>) -> Result<Self> {
        let Some(map) = data.and_then(Value::as_object) else {
            return Ok(Self::default());
        };
        let frozen = match map.get("frozen").and_then(Value::as_object) {
            Some(entries) => entries
                .iter()
                .map(|(k, v)| (py_str(&Value::String(k.clone())), py_str(v)))
                .collect(),
            None => BTreeMap::new(),
        };
        let last_exit_code = match map.get("last_exit_code") {
            None | Some(Value::Null) => None,
            Some(v) => Some(py_int(v)?),
        };
        Ok(Self {
            frozen,
            command: or_str(map.get("command")),
            timeout_seconds: or_int(map.get("timeout_seconds"), DEFAULT_GATE_TIMEOUT_SECONDS)?,
            max_retries: or_int(map.get("max_retries"), DEFAULT_GATE_MAX_RETRIES)?,
            attempts: or_int(map.get("attempts"), 0)?,
            last_exit_code,
            last_output_tail: or_str(map.get("last_output_tail")),
        })
    }

    /// Gate constraints from `/goal gate add`: the command must be
    /// non-blank, and every frozen path must carry a SHA-256 hex digest.
    pub fn validate(&self) -> Result<()> {
        if self.command.trim().is_empty() {
            return Err(RulesError::invalid("gate command is empty"));
        }
        if self.timeout_seconds <= 0 {
            return Err(RulesError::invalid("gate timeout_seconds must be positive"));
        }
        if self.max_retries < 0 {
            return Err(RulesError::invalid("gate max_retries must be non-negative"));
        }
        if self.attempts < 0 {
            return Err(RulesError::invalid("gate attempts must be non-negative"));
        }
        for (path, digest) in &self.frozen {
            if path.is_empty() || !is_sha256_hex(digest) {
                return Err(RulesError::invalid("frozen digest is invalid"));
            }
        }
        Ok(())
    }
}

/// Helper for Python's `data.get(k)` optional-string fields: missing or
/// explicit `null` decodes to `None`.
fn opt_string(map: &Map<String, Value>, key: &str) -> Option<String> {
    match map.get(key) {
        None | Some(Value::Null) => None,
        Some(v) => Some(py_str(v)),
    }
}

/// Helper for Python's `data.get(k, default)` string fields with a
/// non-empty default (`status`, `mode`): missing or explicit `null`
/// decodes to the default.
fn string_or_default(map: &Map<String, Value>, key: &str, default: &str) -> String {
    match map.get(key) {
        None | Some(Value::Null) => default.to_owned(),
        Some(v) => py_str(v),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoalState {
    pub goal: String,
    #[serde(default = "default_goal_status")]
    pub status: String,
    #[serde(default)]
    pub turns_used: i64,
    #[serde(default = "default_max_turns")]
    pub max_turns: i64,
    #[serde(default)]
    pub created_at: f64,
    #[serde(default)]
    pub last_turn_at: f64,
    #[serde(default)]
    pub last_verdict: Option<String>,
    #[serde(default)]
    pub last_reason: Option<String>,
    #[serde(default)]
    pub paused_reason: Option<String>,
    #[serde(default)]
    pub consecutive_parse_failures: i64,
    #[serde(default)]
    pub consecutive_transport_failures: i64,
    #[serde(default)]
    pub subgoals: Vec<String>,
    #[serde(default)]
    pub waiting_on_pid: Option<i64>,
    #[serde(default)]
    pub waiting_on_session: Option<String>,
    #[serde(default)]
    pub waiting_until: f64,
    #[serde(default)]
    pub waiting_on_delegations: i64,
    #[serde(default)]
    pub waiting_reason: Option<String>,
    #[serde(default)]
    pub waiting_since: f64,
    #[serde(default)]
    pub contract: GoalContract,
    #[serde(default)]
    pub gates: Vec<GoalGate>,
}

fn default_goal_status() -> String {
    "active".to_owned()
}
fn default_max_turns() -> i64 {
    DEFAULT_MAX_TURNS
}

impl GoalState {
    pub fn new(goal: impl Into<String>) -> Self {
        Self {
            goal: goal.into(),
            status: default_goal_status(),
            turns_used: 0,
            max_turns: DEFAULT_MAX_TURNS,
            created_at: 0.0,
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
        }
    }

    pub fn to_json(&self) -> Result<String> {
        // serde_json renders non-finite f64 as null; Python's
        // allow_nan=False rejects them, so check fields explicitly.
        for f in [
            self.created_at,
            self.last_turn_at,
            self.waiting_until,
            self.waiting_since,
        ] {
            if !f.is_finite() {
                return Err(RulesError::NonFinite);
            }
        }
        to_json_checked(self)
    }

    /// Python `from_json()`, including its normalizations: subgoals are
    /// stripped with blanks dropped, and gates whose command is blank
    /// are dropped.
    pub fn from_json(raw: &str) -> Result<Self> {
        let value = parse_json(raw)?;
        Self::from_value(&value)
    }

    pub fn from_value(data: &Value) -> Result<Self> {
        let map = data
            .as_object()
            .ok_or_else(|| RulesError::Parse("goal state must be a JSON object".into()))?;
        let subgoals = match map.get("subgoals") {
            Some(Value::Array(items)) => items
                .iter()
                .map(|s| py_str(s).trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect(),
            _ => Vec::new(),
        };
        let waiting_on_pid = match map.get("waiting_on_pid") {
            Some(v) if truthy(v) => Some(py_int(v)?),
            _ => None,
        };
        let waiting_on_session = match map.get("waiting_on_session") {
            Some(v) if truthy(v) => Some(py_str(v)),
            _ => None,
        };
        let mut gates = Vec::new();
        if let Some(Value::Array(items)) = map.get("gates").filter(|v| truthy(v)) {
            for g in items {
                if g.is_object() && !or_str(g.get("command")).trim().is_empty() {
                    gates.push(GoalGate::from_value(Some(g))?);
                }
            }
        }
        Ok(Self {
            goal: opt_string(map, "goal").unwrap_or_default(),
            status: string_or_default(map, "status", "active"),
            turns_used: or_int(map.get("turns_used"), 0)?,
            max_turns: or_int(map.get("max_turns"), DEFAULT_MAX_TURNS)?,
            created_at: or_float(map.get("created_at"), 0.0)?,
            last_turn_at: or_float(map.get("last_turn_at"), 0.0)?,
            last_verdict: opt_string(map, "last_verdict"),
            last_reason: opt_string(map, "last_reason"),
            paused_reason: opt_string(map, "paused_reason"),
            consecutive_parse_failures: or_int(map.get("consecutive_parse_failures"), 0)?,
            consecutive_transport_failures: or_int(map.get("consecutive_transport_failures"), 0)?,
            subgoals,
            waiting_on_pid,
            waiting_on_session,
            waiting_until: or_float(map.get("waiting_until"), 0.0)?,
            waiting_on_delegations: or_int(map.get("waiting_on_delegations"), 0)?,
            waiting_reason: opt_string(map, "waiting_reason"),
            waiting_since: or_float(map.get("waiting_since"), 0.0)?,
            contract: GoalContract::from_value(map.get("contract")),
            gates,
        })
    }

    pub fn validate(&self) -> Result<()> {
        if !matches!(
            self.status.as_str(),
            "active" | "paused" | "done" | "cleared"
        ) {
            return Err(RulesError::invalid(format!(
                "invalid goal status: {}",
                self.status
            )));
        }
        for (name, v) in [
            ("created_at", self.created_at),
            ("last_turn_at", self.last_turn_at),
            ("waiting_until", self.waiting_until),
            ("waiting_since", self.waiting_since),
        ] {
            if !v.is_finite() {
                return Err(RulesError::invalid(format!("goal {name} must be finite")));
            }
        }
        for gate in &self.gates {
            gate.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeartbeatState {
    pub prompt: String,
    pub interval_seconds: i64,
    #[serde(default = "default_goal_status")]
    pub status: String,
    #[serde(default)]
    pub created_at: f64,
    #[serde(default)]
    pub last_fired_at: f64,
    #[serde(default)]
    pub fire_count: i64,
}

impl HeartbeatState {
    pub fn new(prompt: impl Into<String>, interval_seconds: i64) -> Self {
        Self {
            prompt: prompt.into(),
            interval_seconds,
            status: default_goal_status(),
            created_at: 0.0,
            last_fired_at: 0.0,
            fire_count: 0,
        }
    }

    pub fn to_json(&self) -> Result<String> {
        if !self.created_at.is_finite() || !self.last_fired_at.is_finite() {
            return Err(RulesError::NonFinite);
        }
        to_json_checked(self)
    }

    /// Python `from_json()` over `_STATE_FIELDS`: every field is
    /// `data.get(name) or default`, coerced.
    pub fn from_json(raw: &str) -> Result<Self> {
        let value = parse_json(raw)?;
        let map = value
            .as_object()
            .ok_or_else(|| RulesError::Parse("heartbeat state must be a JSON object".into()))?;
        let status = match map.get("status") {
            Some(v) if truthy(v) => py_str(v),
            _ => default_goal_status(),
        };
        Ok(Self {
            prompt: or_str(map.get("prompt")),
            interval_seconds: or_int(map.get("interval_seconds"), 0)?,
            status,
            created_at: or_float(map.get("created_at"), 0.0)?,
            last_fired_at: or_float(map.get("last_fired_at"), 0.0)?,
            fire_count: or_int(map.get("fire_count"), 0)?,
        })
    }

    pub fn validate(&self) -> Result<()> {
        if !matches!(self.status.as_str(), "active" | "paused" | "cleared") {
            return Err(RulesError::invalid(format!(
                "invalid heartbeat status: {}",
                self.status
            )));
        }
        if !self.created_at.is_finite() || !self.last_fired_at.is_finite() {
            return Err(RulesError::invalid("heartbeat timestamps must be finite"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopState {
    pub prompt: String,
    #[serde(default = "default_goal_status")]
    pub status: String,
    #[serde(default = "default_loop_mode")]
    pub mode: String,
    #[serde(default)]
    pub interval_seconds: f64,
    #[serde(default)]
    pub current_delay: f64,
    #[serde(default)]
    pub times: i64,
    #[serde(default)]
    pub until: String,
    #[serde(default = "default_max_ticks")]
    pub max_ticks: i64,
    #[serde(default)]
    pub ticks_fired: i64,
    #[serde(default)]
    pub created_at: f64,
    #[serde(default)]
    pub last_fired_at: f64,
    #[serde(default)]
    pub next_due_at: f64,
    #[serde(default)]
    pub awaiting_response: bool,
    #[serde(default)]
    pub last_response_digest: String,
    #[serde(default)]
    pub paused_reason: Option<String>,
    #[serde(default)]
    pub last_stop_reason: Option<String>,
    #[serde(default)]
    pub route: Map<String, Value>,
    #[serde(default)]
    pub queued_turn: String,
    #[serde(default)]
    pub quiet: bool,
}

fn default_loop_mode() -> String {
    "interval".to_owned()
}
fn default_max_ticks() -> i64 {
    DEFAULT_MAX_TICKS
}

// Python LoopState.from_json scalar casts: missing key -> dataclass
// default; present-but-falsy -> type zero.
fn loop_int(map: &Map<String, Value>, key: &str, default: i64) -> Result<i64> {
    match map.get(key) {
        None => Ok(default),
        Some(v) if truthy(v) => py_int(v),
        Some(_) => Ok(0),
    }
}
fn loop_float(map: &Map<String, Value>, key: &str) -> Result<f64> {
    match map.get(key) {
        None => Ok(0.0),
        Some(v) if truthy(v) => crate::py_float(v),
        Some(_) => Ok(0.0),
    }
}
fn loop_string(map: &Map<String, Value>, key: &str, default: &str) -> String {
    match map.get(key) {
        None => default.to_owned(),
        Some(v) if truthy(v) => py_str(v),
        Some(_) => String::new(),
    }
}
fn loop_bool(map: &Map<String, Value>, key: &str) -> bool {
    match map.get(key) {
        None => false,
        Some(v) => py_bool(v),
    }
}

impl LoopState {
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            status: default_goal_status(),
            mode: default_loop_mode(),
            interval_seconds: 0.0,
            current_delay: 0.0,
            times: 0,
            until: String::new(),
            max_ticks: DEFAULT_MAX_TICKS,
            ticks_fired: 0,
            created_at: 0.0,
            last_fired_at: 0.0,
            next_due_at: 0.0,
            awaiting_response: false,
            last_response_digest: String::new(),
            paused_reason: None,
            last_stop_reason: None,
            route: Map::new(),
            queued_turn: String::new(),
            quiet: false,
        }
    }

    pub fn to_json(&self) -> Result<String> {
        for f in [
            self.interval_seconds,
            self.current_delay,
            self.created_at,
            self.last_fired_at,
            self.next_due_at,
        ] {
            if !f.is_finite() {
                return Err(RulesError::NonFinite);
            }
        }
        ensure_finite(&Value::Object(self.route.clone()))?;
        to_json_checked(self)
    }

    pub fn from_json(raw: &str) -> Result<Self> {
        let value = parse_json(raw)?;
        let map = value
            .as_object()
            .ok_or_else(|| RulesError::Parse("loop state must be a JSON object".into()))?;
        let route = match map.get("route") {
            Some(Value::Object(r)) => r.clone(),
            _ => Map::new(),
        };
        Ok(Self {
            prompt: opt_string(map, "prompt").unwrap_or_default(),
            status: string_or_default(map, "status", "active"),
            mode: string_or_default(map, "mode", "interval"),
            interval_seconds: loop_float(map, "interval_seconds")?,
            current_delay: loop_float(map, "current_delay")?,
            times: loop_int(map, "times", 0)?,
            until: loop_string(map, "until", ""),
            max_ticks: loop_int(map, "max_ticks", DEFAULT_MAX_TICKS)?,
            ticks_fired: loop_int(map, "ticks_fired", 0)?,
            created_at: loop_float(map, "created_at")?,
            last_fired_at: loop_float(map, "last_fired_at")?,
            next_due_at: loop_float(map, "next_due_at")?,
            awaiting_response: loop_bool(map, "awaiting_response"),
            last_response_digest: loop_string(map, "last_response_digest", ""),
            paused_reason: opt_string(map, "paused_reason"),
            last_stop_reason: opt_string(map, "last_stop_reason"),
            route,
            queued_turn: loop_string(map, "queued_turn", ""),
            quiet: loop_bool(map, "quiet"),
        })
    }

    pub fn validate(&self) -> Result<()> {
        if !matches!(
            self.status.as_str(),
            "active" | "paused" | "done" | "cleared"
        ) {
            return Err(RulesError::invalid(format!(
                "invalid loop status: {}",
                self.status
            )));
        }
        if !matches!(self.mode.as_str(), "interval" | "self_paced") {
            return Err(RulesError::invalid(format!(
                "invalid loop mode: {}",
                self.mode
            )));
        }
        for v in [
            self.interval_seconds,
            self.current_delay,
            self.created_at,
            self.last_fired_at,
            self.next_due_at,
        ] {
            if !v.is_finite() {
                return Err(RulesError::invalid("loop timestamps must be finite"));
            }
        }
        ensure_finite(&Value::Object(self.route.clone()))?;
        Ok(())
    }
}

/// The automation descriptor an admission payload carries (local or
/// native-text), `{}` for none. Python returns a reference into the
/// payload; Rust returns a clone. Falsy descriptors fall through, as
/// Python's `or` chain does.
pub fn automation_descriptor(payload: &Value) -> Value {
    if let Some(local) = payload.get("local_automation_v1")
        && truthy(local)
    {
        return local.clone();
    }
    if let Some(auto) = payload
        .get("native_text_v1")
        .and_then(|n| n.get("automation"))
        && truthy(auto)
    {
        return auto.clone();
    }
    Value::Object(Map::new())
}

/// `payload` (a clone) of a completion a later batch folds in: its text
/// becomes [`FOLDED_COMPLETION_TEXT`] and earlier identities riding the
/// batch are dropped from its automation descriptor.
pub fn folded_payload(payload: &Value) -> Value {
    let mut out = payload.clone();
    let Some(map) = out.as_object_mut() else {
        return out;
    };
    map.insert(
        "text".to_owned(),
        Value::String(FOLDED_COMPLETION_TEXT.to_owned()),
    );
    // Drop identities from whichever descriptor Python's `or` chain picks.
    let local_truthy = map.get("local_automation_v1").is_some_and(truthy);
    if local_truthy {
        if let Some(desc) = map
            .get_mut("local_automation_v1")
            .and_then(Value::as_object_mut)
        {
            desc.remove("identities");
        }
    } else if let Some(desc) = map
        .get_mut("native_text_v1")
        .and_then(|n| n.get_mut("automation"))
        .and_then(Value::as_object_mut)
    {
        desc.remove("identities");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // Golden produced by Python GoalState(...).to_json() for:
    // goal="ship it", turns_used=3, created_at=1700000000.5,
    // subgoals=[" a ","","b"], contract.outcome="done",
    // gates=[GoalGate("make test", attempts=1, last_exit_code=0,
    //   frozen={"tests/test_x.py": "a"*64})], waiting_on_pid=42.
    // Python emits ", " / ": " separators; Rust compacts. Values must
    // parse equal.
    const PYTHON_GOAL_JSON: &str = r#"{"goal": "ship it", "status": "active", "turns_used": 3, "max_turns": 20, "created_at": 1700000000.5, "last_turn_at": 0.0, "last_verdict": null, "last_reason": null, "paused_reason": null, "consecutive_parse_failures": 0, "consecutive_transport_failures": 0, "subgoals": [" a ", "", "b"], "waiting_on_pid": 42, "waiting_on_session": null, "waiting_until": 0.0, "waiting_on_delegations": 0, "waiting_reason": null, "waiting_since": 0.0, "contract": {"outcome": "done", "verification": "", "constraints": "", "boundaries": "", "stop_when": ""}, "gates": [{"command": "make test", "timeout_seconds": 300, "max_retries": 3, "attempts": 1, "last_exit_code": 0, "last_output_tail": "", "frozen": {"tests/test_x.py": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}]}"#;

    #[test]
    fn goal_state_python_golden_decodes_with_normalization() {
        let state = GoalState::from_json(PYTHON_GOAL_JSON).unwrap();
        assert_eq!(state.goal, "ship it");
        assert_eq!(state.turns_used, 3);
        assert_eq!(state.created_at, 1700000000.5);
        // Python strips subgoals and drops blanks on load.
        assert_eq!(state.subgoals, vec!["a".to_owned(), "b".to_owned()]);
        assert_eq!(state.waiting_on_pid, Some(42));
        assert_eq!(state.contract.outcome, "done");
        assert_eq!(state.gates.len(), 1);
        assert_eq!(state.gates[0].command, "make test");
        assert_eq!(state.gates[0].last_exit_code, Some(0));
        assert_eq!(state.gates[0].frozen["tests/test_x.py"], "a".repeat(64));
        state.validate().unwrap();
        // Round-trip through Rust encoding is stable.
        let again = GoalState::from_json(&state.to_json().unwrap()).unwrap();
        assert_eq!(again, state);
    }

    #[test]
    fn goal_state_rust_encoding_matches_python_values() {
        let mut state = GoalState::new("ship it");
        state.turns_used = 3;
        state.created_at = 1700000000.5;
        state.contract.outcome = "done".into();
        let mut gate = GoalGate::new("make test");
        gate.attempts = 1;
        gate.last_exit_code = Some(0);
        gate.frozen.insert("tests/test_x.py".into(), "a".repeat(64));
        state.gates.push(gate);
        state.waiting_on_pid = Some(42);
        let rust_value: Value = serde_json::from_str(&state.to_json().unwrap()).unwrap();
        let python_value: Value = serde_json::from_str(PYTHON_GOAL_JSON).unwrap();
        // Only subgoals differ: Python stored them raw pre-normalization.
        assert_eq!(rust_value["goal"], python_value["goal"]);
        assert_eq!(rust_value["gates"], python_value["gates"]);
        assert_eq!(rust_value["contract"], python_value["contract"]);
        assert_eq!(rust_value["created_at"], python_value["created_at"]);
    }

    #[test]
    fn goal_state_legacy_defaults() {
        let state = GoalState::from_json(r#"{"goal":"g"}"#).unwrap();
        assert_eq!(state.status, "active");
        assert_eq!(state.max_turns, DEFAULT_MAX_TURNS);
        assert_eq!(state.contract, GoalContract::default());
        assert!(state.gates.is_empty());
        // Stored 0 for max_turns decodes to the default (Python `or`).
        let state = GoalState::from_json(r#"{"goal":"g","max_turns":0}"#).unwrap();
        assert_eq!(state.max_turns, DEFAULT_MAX_TURNS);
        // waiting_on_pid 0 is falsy -> None.
        let state = GoalState::from_json(r#"{"goal":"g","waiting_on_pid":0}"#).unwrap();
        assert_eq!(state.waiting_on_pid, None);
    }

    #[test]
    fn contract_from_dict_non_object_and_strip() {
        assert_eq!(GoalContract::from_value(None), GoalContract::default());
        assert_eq!(
            GoalContract::from_value(Some(&json!(5))),
            GoalContract::default()
        );
        let c = GoalContract::from_value(Some(&json!({"outcome": "  o  ", "verification": null})));
        assert_eq!(c.outcome, "o");
        assert_eq!(c.verification, "");
        assert!(GoalContract::default().is_empty());
        assert!(!c.is_empty());
        let d = c.to_dict();
        assert_eq!(d["outcome"], json!("o"));
        assert_eq!(d.len(), 5);
    }

    #[test]
    fn gate_defaults_and_validate() {
        let g = GoalGate::from_value(Some(&json!({"command": "x"}))).unwrap();
        assert_eq!(g.timeout_seconds, 300);
        assert_eq!(g.max_retries, 3);
        assert_eq!(g.last_exit_code, None);
        g.validate().unwrap();
        assert!(GoalGate::new("  ").validate().is_err());
        let mut bad = GoalGate::new("make");
        bad.frozen.insert("f.py".into(), "not-a-digest".into());
        assert_eq!(
            bad.validate().unwrap_err().to_string(),
            "frozen digest is invalid"
        );
        bad.frozen.insert("f.py".into(), "a".repeat(64));
        bad.validate().unwrap();
        // Stored timeout 0 falls back to the default, like add_gate.
        let g = GoalGate::from_value(Some(&json!({"command": "x", "timeout_seconds": 0}))).unwrap();
        assert_eq!(g.timeout_seconds, 300);
    }

    #[test]
    fn heartbeat_round_trip_and_legacy() {
        let h = HeartbeatState::from_json(
            r#"{"prompt": "ping", "interval_seconds": 60, "status": "active", "created_at": 0.0, "last_fired_at": 1.25, "fire_count": 2}"#,
        )
        .unwrap();
        assert_eq!(HeartbeatState::from_json(&h.to_json().unwrap()).unwrap(), h);
        let legacy = HeartbeatState::from_json(r#"{"prompt":"p","interval_seconds":10}"#).unwrap();
        assert_eq!(legacy.status, "active");
        assert_eq!(legacy.fire_count, 0);
        let falsy =
            HeartbeatState::from_json(r#"{"prompt":"","interval_seconds":0,"status":""}"#).unwrap();
        assert_eq!(falsy.status, "active");
    }

    #[test]
    fn loop_round_trip_and_legacy() {
        let raw = r#"{"prompt": "tick", "status": "active", "mode": "interval", "interval_seconds": 30.0, "current_delay": 0.0, "times": 5, "until": "", "max_ticks": 100, "ticks_fired": 0, "created_at": 0.0, "last_fired_at": 0.0, "next_due_at": 0.0, "awaiting_response": true, "last_response_digest": "", "paused_reason": null, "last_stop_reason": null, "route": {"chat_id": "7"}, "queued_turn": "tok1", "quiet": false}"#;
        let l = LoopState::from_json(raw).unwrap();
        assert_eq!(l.times, 5);
        assert_eq!(l.max_ticks, 100);
        assert_eq!(l.route["chat_id"], json!("7"));
        assert_eq!(LoopState::from_json(&l.to_json().unwrap()).unwrap(), l);
        let legacy = LoopState::from_json(r#"{"prompt":"p"}"#).unwrap();
        assert_eq!(legacy.max_ticks, DEFAULT_MAX_TICKS);
        assert_eq!(legacy.mode, "interval");
        assert!(!legacy.awaiting_response);
        // Present-but-null max_ticks decodes to type zero, not default.
        let nulled = LoopState::from_json(r#"{"prompt":"p","max_ticks":null}"#).unwrap();
        assert_eq!(nulled.max_ticks, 0);
        legacy.validate().unwrap();
    }

    #[test]
    fn non_finite_floats_rejected() {
        let mut state = GoalState::new("g");
        state.created_at = f64::INFINITY;
        assert!(state.to_json().is_err());
        assert!(GoalState::from_json(r#"{"goal":"g","created_at":1e999}"#).is_err());
    }

    #[test]
    fn descriptor_and_folded_payload() {
        let payload = json!({"native_text_v1": {"automation": {"identities": [1]}}});
        assert_eq!(automation_descriptor(&payload), json!({"identities": [1]}));
        let p = json!({"text": "hi", "local_automation_v1": {"identities": ["x"], "k": 1}});
        assert_eq!(
            folded_payload(&p),
            json!({"text": "[folded into a later completion batch]", "local_automation_v1": {"k": 1}})
        );
        // Empty-object local descriptor is falsy: native wins.
        let p = json!({"local_automation_v1": {}, "native_text_v1": {"automation": {"a": 1}}});
        assert_eq!(automation_descriptor(&p), json!({"a": 1}));
        assert_eq!(automation_descriptor(&json!({})), json!({}));
    }
}
