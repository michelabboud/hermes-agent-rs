//! The single canonical loop schema.
//!
//! Python's `LoopState` already has one owner
//! (`session_rules/automation.py`); `hermes_cli/loops.py` subclasses
//! it only for labels. This crate keeps that single-schema property:
//! [`LoopState`] carries every automation field plus the Wave 4
//! runner's every-n-turns cadence fields, parses legacy automation
//! rows read-only (missing fields take the codec defaults), and
//! writes canonical JSON only. Unknown top-level fields follow the
//! same preserve-and-re-emit rule as goals (see `goal_state`).

use hermes_session_rules::automation::LoopState as RulesLoopState;
use hermes_session_rules::{ensure_finite, parse_json};
use serde_json::{Map, Value};

use crate::error::{GoalsError, Result};

/// Top-level field names of the canonical loop schema: the automation
/// fields plus this crate's cadence accounting.
pub const LOOP_FIELDS: [&str; 22] = [
    "prompt",
    "status",
    "mode",
    "interval_seconds",
    "current_delay",
    "times",
    "until",
    "max_ticks",
    "ticks_fired",
    "created_at",
    "last_fired_at",
    "next_due_at",
    "awaiting_response",
    "last_response_digest",
    "paused_reason",
    "last_stop_reason",
    "route",
    "queued_turn",
    "quiet",
    "cadence_every_n_turns",
    "turns_observed",
    "next_due_turn",
];

/// Canonical loop status (Python vocabulary; loops have no `failed` —
/// a dead stop condition pauses, mirroring Python's blocked→paused).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoopStatus {
    Active,
    Paused,
    Done,
    Cleared,
}

impl LoopStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Paused => "paused",
            Self::Done => "done",
            Self::Cleared => "cleared",
        }
    }

    pub fn from_legacy_str(raw: &str) -> Option<Self> {
        match raw {
            "active" => Some(Self::Active),
            "paused" => Some(Self::Paused),
            "done" => Some(Self::Done),
            "cleared" => Some(Self::Cleared),
            _ => None,
        }
    }

    pub fn has_loop(&self) -> bool {
        matches!(self, Self::Active | Self::Paused)
    }
}

impl std::fmt::Display for LoopStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// How a loop becomes due. `Interval`/`SelfPaced` mirror Python;
/// `EveryNTurns` is the Wave 4 runner cadence (the driver counts
/// completed turns via `note_turn_completed`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoopMode {
    Interval,
    SelfPaced,
    EveryNTurns,
}

impl LoopMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Interval => "interval",
            Self::SelfPaced => "self_paced",
            Self::EveryNTurns => "every_n_turns",
        }
    }

    pub fn from_legacy_str(raw: &str) -> Option<Self> {
        match raw {
            "interval" => Some(Self::Interval),
            "self_paced" => Some(Self::SelfPaced),
            "every_n_turns" => Some(Self::EveryNTurns),
            _ => None,
        }
    }
}

/// Canonical loop state.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopState {
    pub prompt: String,
    pub status: LoopStatus,
    pub mode: LoopMode,
    pub interval_seconds: f64,
    pub current_delay: f64,
    /// User `--times` cap; 0 = unset.
    pub times: i64,
    /// Judge stop-condition text; empty = unset.
    pub until: String,
    /// Backstop tick budget; 0 = unlimited.
    pub max_ticks: i64,
    pub ticks_fired: i64,
    pub created_at: f64,
    pub last_fired_at: f64,
    pub next_due_at: f64,
    pub awaiting_response: bool,
    pub last_response_digest: String,
    pub paused_reason: Option<String>,
    pub last_stop_reason: Option<String>,
    pub route: Map<String, Value>,
    /// CAS claim token of the in-flight tick (uuid hex); empty = none.
    pub queued_turn: String,
    pub quiet: bool,
    /// Every-n-turns cadence period; 0 = off (interval/self-paced).
    pub cadence_every_n_turns: i64,
    /// Turns observed by the runner for cadence accounting.
    pub turns_observed: i64,
    /// Next `turns_observed` value at which a tick becomes due.
    pub next_due_turn: i64,
    /// Unknown top-level fields preserved across a round-trip.
    pub extra: Map<String, Value>,
}

impl LoopState {
    pub fn is_active(&self) -> bool {
        self.status == LoopStatus::Active
    }

    /// Parse stored JSON (legacy automation shape or canonical).
    /// Malformed input or unknown status/mode is
    /// [`GoalsError::Corrupt`]; `key` names the store row.
    pub fn from_json_with_key(key: &str, raw: &str) -> Result<Self> {
        let value = parse_json(raw).map_err(|e| GoalsError::corrupt(key, e.to_string()))?;
        let map = value
            .as_object()
            .ok_or_else(|| GoalsError::corrupt(key, "loop state must be a JSON object"))?;
        // Cadence accounting fields are read before delegating the
        // shared fields to the session-rules codec.
        let cad = |name: &str| -> Result<i64> {
            match map.get(name) {
                None | Some(Value::Null) => Ok(0),
                Some(v) => hermes_session_rules::py_int(v)
                    .map_err(|e| GoalsError::corrupt(key, e.to_string())),
            }
        };
        let cadence_every_n_turns = cad("cadence_every_n_turns")?;
        let turns_observed = cad("turns_observed")?;
        let next_due_turn = cad("next_due_turn")?;
        let rules_text = serde_json::to_string(&value)
            .map_err(|e| GoalsError::corrupt(key, format!("re-encode: {e}")))?;
        let rules = RulesLoopState::from_json(&rules_text)
            .map_err(|e| GoalsError::corrupt(key, e.to_string()))?;
        let status = LoopStatus::from_legacy_str(&rules.status).ok_or_else(|| {
            GoalsError::corrupt(key, format!("unknown loop status: {:?}", rules.status))
        })?;
        let mode = LoopMode::from_legacy_str(&rules.mode).ok_or_else(|| {
            GoalsError::corrupt(key, format!("unknown loop mode: {:?}", rules.mode))
        })?;
        let extra: Map<String, Value> = map
            .iter()
            .filter(|(k, _)| !LOOP_FIELDS.contains(&k.as_str()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        Ok(Self {
            prompt: rules.prompt,
            status,
            mode,
            interval_seconds: rules.interval_seconds,
            current_delay: rules.current_delay,
            times: rules.times,
            until: rules.until,
            max_ticks: rules.max_ticks,
            ticks_fired: rules.ticks_fired,
            created_at: rules.created_at,
            last_fired_at: rules.last_fired_at,
            next_due_at: rules.next_due_at,
            awaiting_response: rules.awaiting_response,
            last_response_digest: rules.last_response_digest,
            paused_reason: rules.paused_reason,
            last_stop_reason: rules.last_stop_reason,
            route: rules.route,
            queued_turn: rules.queued_turn,
            quiet: rules.quiet,
            cadence_every_n_turns,
            turns_observed,
            next_due_turn,
            extra,
        })
    }

    pub fn from_json(raw: &str) -> Result<Self> {
        Self::from_json_with_key("", raw)
    }

    /// Canonical JSON value: shared-codec fields with typed
    /// status/mode + cadence accounting, unknowns underneath.
    pub fn to_json_value(&self) -> Result<Value> {
        for (name, v) in [
            ("interval_seconds", self.interval_seconds),
            ("current_delay", self.current_delay),
            ("created_at", self.created_at),
            ("last_fired_at", self.last_fired_at),
            ("next_due_at", self.next_due_at),
        ] {
            if !v.is_finite() {
                return Err(GoalsError::InvalidInput(format!(
                    "loop {name} must be finite"
                )));
            }
        }
        let rules = RulesLoopState {
            prompt: self.prompt.clone(),
            status: self.status.as_str().to_owned(),
            mode: self.mode.as_str().to_owned(),
            interval_seconds: self.interval_seconds,
            current_delay: self.current_delay,
            times: self.times,
            until: self.until.clone(),
            max_ticks: self.max_ticks,
            ticks_fired: self.ticks_fired,
            created_at: self.created_at,
            last_fired_at: self.last_fired_at,
            next_due_at: self.next_due_at,
            awaiting_response: self.awaiting_response,
            last_response_digest: self.last_response_digest.clone(),
            paused_reason: self.paused_reason.clone(),
            last_stop_reason: self.last_stop_reason.clone(),
            route: self.route.clone(),
            queued_turn: self.queued_turn.clone(),
            quiet: self.quiet,
        };
        let mut merged = self.extra.clone();
        let known = serde_json::to_value(&rules)
            .map_err(|e| GoalsError::InvalidInput(format!("loop serialization: {e}")))?;
        if let Value::Object(known_map) = known {
            for (k, v) in known_map {
                merged.insert(k, v);
            }
        }
        merged.insert(
            "cadence_every_n_turns".into(),
            Value::from(self.cadence_every_n_turns),
        );
        merged.insert("turns_observed".into(), Value::from(self.turns_observed));
        merged.insert("next_due_turn".into(), Value::from(self.next_due_turn));
        let value = Value::Object(merged);
        ensure_finite(&value).map_err(GoalsError::from)?;
        Ok(value)
    }

    pub fn to_json(&self) -> Result<String> {
        let value = self.to_json_value()?;
        serde_json::to_string(&value)
            .map_err(|e| GoalsError::InvalidInput(format!("loop serialization: {e}")))
    }

    /// Convert to the store-side codec shape.
    pub fn to_rules(&self) -> RulesLoopState {
        RulesLoopState {
            prompt: self.prompt.clone(),
            status: self.status.as_str().to_owned(),
            mode: self.mode.as_str().to_owned(),
            interval_seconds: self.interval_seconds,
            current_delay: self.current_delay,
            times: self.times,
            until: self.until.clone(),
            max_ticks: self.max_ticks,
            ticks_fired: self.ticks_fired,
            created_at: self.created_at,
            last_fired_at: self.last_fired_at,
            next_due_at: self.next_due_at,
            awaiting_response: self.awaiting_response,
            last_response_digest: self.last_response_digest.clone(),
            paused_reason: self.paused_reason.clone(),
            last_stop_reason: self.last_stop_reason.clone(),
            route: self.route.clone(),
            queued_turn: self.queued_turn.clone(),
            quiet: self.quiet,
        }
    }
}

/// Render seconds compactly (Python `format_interval`: `90` → `1m30s`).
pub fn format_interval(seconds: f64) -> String {
    let total = seconds.max(0.0).round() as i64;
    let h = total / 3600;
    let rem = total % 3600;
    let m = rem / 60;
    let s = rem % 60;
    let mut parts = String::new();
    if h > 0 {
        parts.push_str(&format!("{h}h"));
    }
    if m > 0 {
        parts.push_str(&format!("{m}m"));
    }
    if s > 0 || parts.is_empty() {
        parts.push_str(&format!("{s}s"));
    }
    parts
}
