//! Battery orchestrator: run scenarios (sequentially or with a
//! bounded thread pool), aggregate counts, emit the summary JSON,
//! and map the outcome to a process exit code.
//!
//! Exit-code contract (protocol errors dominate, because a worker
//! that broke the `RESULT_JSON` protocol makes every result in its
//! output untrustworthy):
//!
//! - `2` — at least one protocol error was recorded;
//! - `1` — no protocol errors, but at least one scenario ended
//!   `fail` or `error`;
//! - `0` — everything passed or was skipped (including an empty
//!   battery, which reports `total: 0`).

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::time::Instant;

use serde::Serialize;

use crate::protocol::{ParseOutcome, ProtocolError};
use crate::result::{ScenarioResult, ScenarioStatus};
use crate::scenario::{Scenario, ScenarioOutcome};

/// Exit code for a battery with protocol errors.
pub const EXIT_PROTOCOL_ERROR: i32 = 2;
/// Exit code for a battery with failures but a clean protocol.
pub const EXIT_FAILURE: i32 = 1;
/// Exit code for an all-pass (or all-skip / empty) battery.
pub const EXIT_OK: i32 = 0;

/// Per-status tallies over a result set.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StatusCounts {
    /// Scenarios that passed.
    pub pass: usize,
    /// Scenarios that failed.
    pub fail: usize,
    /// Scenarios skipped.
    pub skip: usize,
    /// Scenarios that errored.
    pub error: usize,
}

impl StatusCounts {
    /// Total results across all statuses.
    pub fn total(&self) -> usize {
        self.pass + self.fail + self.skip + self.error
    }

    /// True when any scenario failed or errored.
    pub fn has_failures(&self) -> bool {
        self.fail > 0 || self.error > 0
    }
}

/// Aggregated battery outcome: scenario results plus any protocol
/// errors absorbed from worker output.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BatterySummary {
    /// Scenario results, in battery order.
    pub results: Vec<ScenarioResult>,
    /// Protocol errors merged from parsed worker output.
    pub protocol_errors: Vec<ProtocolError>,
    /// Interleaved log lines skipped while parsing worker output.
    pub log_lines_skipped: usize,
    /// Blank lines skipped while parsing worker output.
    pub blank_lines: usize,
}

impl BatterySummary {
    /// Summary built solely from parsed worker output.
    pub fn from_parse_outcome(outcome: ParseOutcome) -> Self {
        BatterySummary {
            results: outcome.results,
            protocol_errors: outcome.protocol_errors,
            log_lines_skipped: outcome.log_lines_skipped,
            blank_lines: outcome.blank_lines,
        }
    }

    /// Merge one parsed worker output into this summary.
    pub fn merge_parse_outcome(&mut self, outcome: ParseOutcome) {
        self.results.extend(outcome.results);
        self.protocol_errors.extend(outcome.protocol_errors);
        self.log_lines_skipped += outcome.log_lines_skipped;
        self.blank_lines += outcome.blank_lines;
    }

    /// Per-status tallies over `results`.
    pub fn counts(&self) -> StatusCounts {
        let mut counts = StatusCounts::default();
        for result in &self.results {
            match result.status {
                ScenarioStatus::Pass => counts.pass += 1,
                ScenarioStatus::Fail => counts.fail += 1,
                ScenarioStatus::Skip => counts.skip += 1,
                ScenarioStatus::Error => counts.error += 1,
            }
        }
        counts
    }

    /// True when any protocol error was recorded.
    pub fn has_protocol_errors(&self) -> bool {
        !self.protocol_errors.is_empty()
    }

    /// Process exit code per the module contract.
    pub fn exit_code(&self) -> i32 {
        if self.has_protocol_errors() {
            EXIT_PROTOCOL_ERROR
        } else if self.counts().has_failures() {
            EXIT_FAILURE
        } else {
            EXIT_OK
        }
    }

    /// The summary document emitted to operators (stable JSON shape
    /// for dashboards and snapshot tests).
    pub fn to_document(&self) -> BatterySummaryDocument {
        let counts = self.counts();
        BatterySummaryDocument {
            total: counts.total(),
            pass: counts.pass,
            fail: counts.fail,
            skip: counts.skip,
            error: counts.error,
            protocol_errors: self.protocol_errors.len(),
            log_lines_skipped: self.log_lines_skipped,
            blank_lines: self.blank_lines,
            exit_code: self.exit_code(),
            results: self.results.clone(),
        }
    }

    /// Pretty-printed summary JSON (see [`Self::to_document`]).
    /// Falls back to `{}` rather than panicking if serialization
    /// somehow fails.
    pub fn to_summary_json(&self) -> String {
        serde_json::to_string_pretty(&self.to_document()).unwrap_or_else(|_| "{}".into())
    }
}

/// Serializable summary shape (`to_summary_json` payload).
/// `protocol_errors` here is a *count*; the verbatim errors stay
/// on [`BatterySummary`] for callers that need line detail.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BatterySummaryDocument {
    /// Total scenario results.
    pub total: usize,
    /// Passed count.
    pub pass: usize,
    /// Failed count.
    pub fail: usize,
    /// Skipped count.
    pub skip: usize,
    /// Errored count.
    pub error: usize,
    /// Protocol-error count.
    pub protocol_errors: usize,
    /// Interleaved log lines skipped during parsing.
    pub log_lines_skipped: usize,
    /// Blank lines skipped during parsing.
    pub blank_lines: usize,
    /// Exit code this summary maps to.
    pub exit_code: i32,
    /// Verbatim scenario results, in battery order.
    pub results: Vec<ScenarioResult>,
}

/// How to schedule a battery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatteryConfig {
    /// Max scenarios running at once. `0` and `1` mean sequential.
    pub max_parallel: usize,
}

impl Default for BatteryConfig {
    fn default() -> Self {
        BatteryConfig { max_parallel: 1 }
    }
}

impl BatteryConfig {
    /// Sequential execution.
    pub fn sequential() -> Self {
        BatteryConfig { max_parallel: 1 }
    }

    /// Bounded-parallel execution with at most `n` scenarios in
    /// flight (`n == 0` behaves as sequential).
    pub fn parallel(n: usize) -> Self {
        BatteryConfig { max_parallel: n }
    }
}

fn run_one(scenario: &dyn Scenario) -> ScenarioResult {
    let name = scenario.name().to_string();
    let started = Instant::now();
    let caught = catch_unwind(AssertUnwindSafe(|| scenario.run()));
    let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let outcome: ScenarioOutcome = match caught {
        Ok(outcome) => outcome,
        Err(_) => ScenarioOutcome::error("scenario panicked (caught by orchestrator)"),
    };
    ScenarioResult {
        scenario: name,
        status: outcome.status,
        duration_ms,
        detail: outcome.detail,
    }
}

/// Run `scenarios` per `config`, preserving battery order in the
/// summary regardless of scheduling. A panicking scenario becomes
/// an `error` result; the battery always completes.
pub fn run_battery(scenarios: &[Arc<dyn Scenario>], config: BatteryConfig) -> BatterySummary {
    let mut results: Vec<ScenarioResult> = Vec::with_capacity(scenarios.len());
    let width = config.max_parallel.max(1);
    if width == 1 {
        for scenario in scenarios {
            results.push(run_one(scenario.as_ref()));
        }
    } else {
        results = run_parallel_chunked(scenarios, width);
    }
    BatterySummary {
        results,
        ..BatterySummary::default()
    }
}

fn run_parallel_chunked(scenarios: &[Arc<dyn Scenario>], width: usize) -> Vec<ScenarioResult> {
    let mut results: Vec<ScenarioResult> = Vec::with_capacity(scenarios.len());
    for chunk in scenarios.chunks(width) {
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(chunk.len());
            for scenario in chunk {
                let scenario = Arc::clone(scenario);
                handles.push(scope.spawn(move || run_one(scenario.as_ref())));
            }
            for handle in handles {
                match handle.join() {
                    // run_one already catches scenario panics; a
                    // join failure here means the thread itself
                    // died — surface it as an error cell, never
                    // panic the orchestrator.
                    Ok(result) => results.push(result),
                    Err(_) => results.push(ScenarioResult::new(
                        "unknown",
                        ScenarioStatus::Error,
                        "scenario thread panicked (caught by orchestrator)",
                    )),
                }
            }
        });
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenario::{FnScenario, ScenarioOutcome};

    fn scenario(name: &'static str, status: ScenarioStatus) -> Arc<dyn Scenario> {
        Arc::new(FnScenario::new(name, move || match status {
            ScenarioStatus::Pass => ScenarioOutcome::pass("ok"),
            ScenarioStatus::Fail => ScenarioOutcome::fail("bad"),
            ScenarioStatus::Skip => ScenarioOutcome::skip("gated"),
            ScenarioStatus::Error => ScenarioOutcome::error("boom"),
        }))
    }

    #[test]
    fn sequential_run_preserves_order_and_counts() {
        let battery = vec![
            scenario("a", ScenarioStatus::Pass),
            scenario("b", ScenarioStatus::Fail),
            scenario("c", ScenarioStatus::Skip),
            scenario("d", ScenarioStatus::Error),
        ];
        let summary = run_battery(&battery, BatteryConfig::sequential());
        let names: Vec<&str> = summary
            .results
            .iter()
            .map(|r| r.scenario.as_str())
            .collect();
        assert_eq!(names, vec!["a", "b", "c", "d"]);
        assert_eq!(
            summary.counts(),
            StatusCounts {
                pass: 1,
                fail: 1,
                skip: 1,
                error: 1
            }
        );
        assert_eq!(summary.exit_code(), EXIT_FAILURE);
    }

    #[test]
    fn parallel_run_preserves_order() {
        let battery: Vec<Arc<dyn Scenario>> = (0..9)
            .map(|_| scenario("p", ScenarioStatus::Pass))
            .collect();
        let mut indexed: Vec<Arc<dyn Scenario>> = Vec::new();
        for i in 0..9 {
            indexed.push(Arc::new(FnScenario::new(format!("s{i}"), || {
                ScenarioOutcome::pass("ok")
            })));
        }
        let _ = battery;
        let summary = run_battery(&indexed, BatteryConfig::parallel(3));
        let names: Vec<String> = summary.results.iter().map(|r| r.scenario.clone()).collect();
        assert_eq!(names, (0..9).map(|i| format!("s{i}")).collect::<Vec<_>>());
        assert_eq!(summary.exit_code(), EXIT_OK);
    }

    #[test]
    fn zero_parallel_means_sequential_and_empty_battery_is_ok() {
        let battery = vec![scenario("a", ScenarioStatus::Pass)];
        let summary = run_battery(&battery, BatteryConfig::parallel(0));
        assert_eq!(summary.results.len(), 1);
        let empty = run_battery(&[], BatteryConfig::parallel(4));
        assert_eq!(empty.counts().total(), 0);
        assert_eq!(empty.exit_code(), EXIT_OK);
    }

    #[test]
    fn panicking_scenario_becomes_error_result() {
        let bomb: Arc<dyn Scenario> = Arc::new(FnScenario::new("bomb", || panic!(" kaboom")));
        let ok = scenario("ok", ScenarioStatus::Pass);
        let summary = run_battery(&[bomb, ok], BatteryConfig::sequential());
        assert_eq!(summary.results[0].status, ScenarioStatus::Error);
        assert!(summary.results[0].detail.contains("panicked"));
        assert_eq!(summary.results[1].status, ScenarioStatus::Pass);
        assert_eq!(summary.exit_code(), EXIT_FAILURE);
    }

    #[test]
    fn exit_code_precedence_protocol_error_dominates_fail() {
        let mut summary = BatterySummary::from_parse_outcome(crate::protocol::parse_worker_output(
            "RESULT_JSON:{\"scenario\":\"a\",\"status\":\"fail\",\"duration_ms\":1,\"detail\":\"x\"}\nRESULT_JSON:{broken}\n",
        ));
        assert_eq!(summary.exit_code(), EXIT_PROTOCOL_ERROR);
        summary.protocol_errors.clear();
        assert_eq!(summary.exit_code(), EXIT_FAILURE);
        summary.results[0].status = ScenarioStatus::Pass;
        assert_eq!(summary.exit_code(), EXIT_OK);
        summary.results[0].status = ScenarioStatus::Skip;
        assert_eq!(summary.exit_code(), EXIT_OK);
    }

    #[test]
    fn summary_json_carries_counts_and_results() {
        let battery = vec![
            scenario("a", ScenarioStatus::Pass),
            scenario("b", ScenarioStatus::Fail),
        ];
        let summary = run_battery(&battery, BatteryConfig::sequential());
        let document = summary.to_document();
        assert_eq!(document.total, 2);
        assert_eq!(document.pass, 1);
        assert_eq!(document.fail, 1);
        assert_eq!(document.exit_code, EXIT_FAILURE);
        let json = summary.to_summary_json();
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["total"], 2);
        assert_eq!(parsed["results"][0]["scenario"], "a");
        assert_eq!(parsed["results"][1]["status"], "fail");
    }

    #[test]
    fn merge_parse_outcome_accumulates() {
        let mut summary = run_battery(
            &[scenario("a", ScenarioStatus::Pass)],
            BatteryConfig::sequential(),
        );
        summary.merge_parse_outcome(crate::protocol::parse_worker_output(
            "log line\nRESULT_JSON:{\"scenario\":\"b\",\"status\":\"pass\",\"duration_ms\":2,\"detail\":\"\"}\n",
        ));
        assert_eq!(summary.results.len(), 2);
        assert_eq!(summary.log_lines_skipped, 1);
        assert_eq!(summary.exit_code(), EXIT_OK);
    }
}
