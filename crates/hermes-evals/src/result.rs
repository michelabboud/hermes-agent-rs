//! One scenario result and the `RESULT_JSON:` worker line that
//! carries it (upstream `evals/browser_use/single_run.py` protocol:
//! the worker prints `RESULT_JSON:{...}` and the orchestrator scans
//! for lines with that prefix).

use serde::{Deserialize, Serialize};

/// Prefix marking a result line in worker output.
pub const RESULT_JSON_PREFIX: &str = "RESULT_JSON:";

/// Terminal status of one scenario cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScenarioStatus {
    /// The scenario ran and its checks passed.
    Pass,
    /// The scenario ran and at least one check failed.
    Fail,
    /// The scenario was not run (gated out); neither pass nor fail.
    Skip,
    /// The scenario could not complete (panic, seam error, bad input).
    Error,
}

impl ScenarioStatus {
    /// Wire name (`"pass"` / `"fail"` / `"skip"` / `"error"`).
    pub fn as_str(self) -> &'static str {
        match self {
            ScenarioStatus::Pass => "pass",
            ScenarioStatus::Fail => "fail",
            ScenarioStatus::Skip => "skip",
            ScenarioStatus::Error => "error",
        }
    }

    /// Parse a wire name; `None` for anything else.
    pub fn from_wire(value: &str) -> Option<Self> {
        match value {
            "pass" => Some(ScenarioStatus::Pass),
            "fail" => Some(ScenarioStatus::Fail),
            "skip" => Some(ScenarioStatus::Skip),
            "error" => Some(ScenarioStatus::Error),
            _ => None,
        }
    }
}

impl std::fmt::Display for ScenarioStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One cell result: exactly the `RESULT_JSON` payload shape
/// `{scenario, status, duration_ms, detail}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScenarioResult {
    /// Scenario name (stable identifier, e.g. `"postmortem"`).
    pub scenario: String,
    /// Terminal status.
    pub status: ScenarioStatus,
    /// Wall time of the scenario in whole milliseconds.
    pub duration_ms: u64,
    /// Human-readable outcome detail (marker text, mismatch list,
    /// or error reason). Never carries credentials by construction.
    pub detail: String,
}

impl ScenarioResult {
    /// Build a result with zero duration; the orchestrator stamps
    /// the measured duration before emission.
    pub fn new(
        scenario: impl Into<String>,
        status: ScenarioStatus,
        detail: impl Into<String>,
    ) -> Self {
        ScenarioResult {
            scenario: scenario.into(),
            status,
            duration_ms: 0,
            detail: detail.into(),
        }
    }

    /// Serialize as the single worker line `RESULT_JSON:{...}`
    /// (compact JSON, no trailing newline).
    pub fn to_result_line(&self) -> String {
        // Serializing this fixed shape cannot fail in practice; fall
        // back to a hand-built error line rather than panicking.
        match serde_json::to_string(self) {
            Ok(json) => format!("{RESULT_JSON_PREFIX}{json}"),
            Err(_) => format!(
                "{RESULT_JSON_PREFIX}{{\"scenario\":{},\"status\":\"error\",\"duration_ms\":0,\"detail\":\"result serialization failed\"}}",
                serde_json::to_string(&self.scenario).unwrap_or_else(|_| "\"\"".into())
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_wire_names_roundtrip() {
        for (status, wire) in [
            (ScenarioStatus::Pass, "pass"),
            (ScenarioStatus::Fail, "fail"),
            (ScenarioStatus::Skip, "skip"),
            (ScenarioStatus::Error, "error"),
        ] {
            assert_eq!(status.as_str(), wire);
            assert_eq!(ScenarioStatus::from_wire(wire), Some(status));
            assert_eq!(status.to_string(), wire);
        }
        assert_eq!(ScenarioStatus::from_wire("passed"), None);
        assert_eq!(ScenarioStatus::from_wire(""), None);
        assert_eq!(ScenarioStatus::from_wire("PASS"), None);
    }

    #[test]
    fn result_line_shape() {
        let result = ScenarioResult {
            scenario: "postmortem".into(),
            status: ScenarioStatus::Pass,
            duration_ms: 12,
            detail: "4/4 incidents diagnosed".into(),
        };
        let line = result.to_result_line();
        assert_eq!(
            line,
            "RESULT_JSON:{\"scenario\":\"postmortem\",\"status\":\"pass\",\
             \"duration_ms\":12,\"detail\":\"4/4 incidents diagnosed\"}"
        );
    }
}
