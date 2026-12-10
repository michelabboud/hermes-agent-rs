//! Worker-output parser for the `RESULT_JSON` line protocol.
//!
//! Line classification (after trimming leading whitespace):
//!
//! - `RESULT_JSON:<payload>` lines and bare lines starting with
//!   `{` are *result attempts*: the payload must be a JSON object
//!   with a non-empty string `scenario`, a valid `status`, a
//!   non-negative numeric `duration_ms` (absent defaults to 0), and
//!   a string `detail` (absent defaults to `""`). Unknown extra
//!   fields are ignored. Any parse or schema failure is recorded
//!   as a [`ProtocolError`] — never a panic, never a skipped line.
//! - Blank lines are counted separately (`blank_lines`).
//! - Every other line (human logs interleaved by the worker) is
//!   skipped and counted in `log_lines_skipped`.

use serde_json::Value;

use crate::result::{RESULT_JSON_PREFIX, ScenarioResult, ScenarioStatus};

/// Max raw chars kept on a protocol error (logs can be huge).
const MAX_RAW_CHARS: usize = 200;

/// One malformed result attempt found in worker output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtocolError {
    /// 1-based line number in the parsed output.
    pub line_number: usize,
    /// Why the line was rejected (JSON syntax or schema reason).
    pub reason: String,
    /// The offending line, truncated to [`MAX_RAW_CHARS`] chars.
    pub raw: String,
}

/// Everything recovered from one worker's stdout/stderr text.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ParseOutcome {
    /// Valid results, in output order.
    pub results: Vec<ScenarioResult>,
    /// Malformed result attempts, in output order.
    pub protocol_errors: Vec<ProtocolError>,
    /// Non-JSON, non-blank lines skipped (interleaved logs).
    pub log_lines_skipped: usize,
    /// Blank lines seen.
    pub blank_lines: usize,
    /// Total lines examined.
    pub total_lines: usize,
}

impl ParseOutcome {
    /// True when at least one result attempt was malformed.
    pub fn has_protocol_errors(&self) -> bool {
        !self.protocol_errors.is_empty()
    }
}

/// Parse worker output text line by line. Never panics on any
/// input; malformed result lines become [`ProtocolError`]s.
pub fn parse_worker_output(output: &str) -> ParseOutcome {
    let mut outcome = ParseOutcome::default();
    for (index, line) in output.lines().enumerate() {
        outcome.total_lines += 1;
        let line_number = index + 1;
        let trimmed = line.trim_start();
        if trimmed.is_empty() {
            outcome.blank_lines += 1;
            continue;
        }
        let payload = if let Some(rest) = trimmed.strip_prefix(RESULT_JSON_PREFIX) {
            Some(rest)
        } else if trimmed.starts_with('{') {
            Some(trimmed)
        } else {
            None
        };
        let Some(payload) = payload else {
            outcome.log_lines_skipped += 1;
            continue;
        };
        match parse_result_payload(payload) {
            Ok(result) => outcome.results.push(result),
            Err(reason) => outcome.protocol_errors.push(ProtocolError {
                line_number,
                reason,
                raw: truncate(line),
            }),
        }
    }
    outcome
}

fn truncate(line: &str) -> String {
    if line.chars().count() <= MAX_RAW_CHARS {
        line.to_owned()
    } else {
        let kept: String = line.chars().take(MAX_RAW_CHARS).collect();
        format!("{kept}...")
    }
}

/// Parse and schema-validate one result payload. Manual validation
/// (rather than a derived `Deserialize`) so each rejection carries
/// a precise reason and unknown worker fields stay tolerated.
fn parse_result_payload(payload: &str) -> Result<ScenarioResult, String> {
    let value: Value = serde_json::from_str(payload).map_err(|e| format!("invalid JSON: {e}"))?;
    let obj = value
        .as_object()
        .ok_or_else(|| "payload is not a JSON object".to_string())?;

    let scenario = match obj.get("scenario") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
        Some(Value::String(_)) => return Err("scenario is empty".into()),
        Some(_) => return Err("scenario is not a string".into()),
        None => return Err("missing scenario".into()),
    };
    let status = match obj.get("status") {
        Some(Value::String(s)) => {
            ScenarioStatus::from_wire(s).ok_or_else(|| format!("unknown status {s:?}"))?
        }
        Some(_) => return Err("status is not a string".into()),
        None => return Err("missing status".into()),
    };
    let duration_ms = match obj.get("duration_ms") {
        None => 0,
        Some(Value::Number(n)) => {
            let millis = n
                .as_f64()
                .ok_or_else(|| "duration_ms is not a finite number".to_string())?;
            if !millis.is_finite() || millis < 0.0 {
                return Err("duration_ms must be a non-negative number".into());
            }
            // Saturate instead of wrapping on absurd magnitudes.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let truncated = millis as u64;
            truncated
        }
        Some(_) => return Err("duration_ms is not a number".into()),
    };
    let detail = match obj.get("detail") {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => return Err("detail is not a string".into()),
    };
    Ok(ScenarioResult {
        scenario,
        status,
        duration_ms,
        detail,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_prefixed_and_bare_lines_with_logs_between() {
        let output = "starting worker\n\
            RESULT_JSON:{\"scenario\":\"a\",\"status\":\"pass\",\"duration_ms\":3,\"detail\":\"ok\"}\n\
            some interleaved log line\n\
            {\"scenario\":\"b\",\"status\":\"skip\",\"duration_ms\":0,\"detail\":\"gated\"}\n\
            done\n";
        let outcome = parse_worker_output(output);
        assert_eq!(outcome.results.len(), 2);
        assert_eq!(outcome.results[0].scenario, "a");
        assert_eq!(outcome.results[0].status, ScenarioStatus::Pass);
        assert_eq!(outcome.results[0].duration_ms, 3);
        assert_eq!(outcome.results[1].scenario, "b");
        assert_eq!(outcome.results[1].status, ScenarioStatus::Skip);
        assert_eq!(outcome.log_lines_skipped, 3);
        assert_eq!(outcome.blank_lines, 0);
        assert_eq!(outcome.total_lines, 5);
        assert!(outcome.protocol_errors.is_empty());
    }

    #[test]
    fn malformed_result_lines_become_protocol_errors_not_panics() {
        let output = "RESULT_JSON:{not json}\n\
            {\"scenario\":\"x\",\"status\":\"passed\",\"duration_ms\":1,\"detail\":\"\"}\n\
            {\"scenario\":\"x\",\"status\":\"pass\",\"duration_ms\":-5,\"detail\":\"\"}\n\
            {\"status\":\"pass\",\"duration_ms\":1,\"detail\":\"\"}\n\
            RESULT_JSON:\n\
            {\"scenario\":\"ok\",\"status\":\"fail\",\"duration_ms\":9,\"detail\":\"bad\"}\n";
        let outcome = parse_worker_output(output);
        assert_eq!(outcome.results.len(), 1);
        assert_eq!(outcome.results[0].status, ScenarioStatus::Fail);
        assert_eq!(outcome.protocol_errors.len(), 5);
        let lines: Vec<usize> = outcome
            .protocol_errors
            .iter()
            .map(|e| e.line_number)
            .collect();
        assert_eq!(lines, vec![1, 2, 3, 4, 5]);
        for error in &outcome.protocol_errors {
            assert!(!error.reason.is_empty());
            assert!(!error.raw.is_empty());
        }
    }

    #[test]
    fn blank_and_leading_whitespace_lines() {
        let output = "\n  \n  RESULT_JSON:{\"scenario\":\"a\",\"status\":\"error\",\"duration_ms\":1,\"detail\":\"boom\"}\n";
        let outcome = parse_worker_output(output);
        assert_eq!(outcome.blank_lines, 2);
        assert_eq!(outcome.log_lines_skipped, 0);
        assert_eq!(outcome.results.len(), 1);
        assert_eq!(outcome.results[0].status, ScenarioStatus::Error);
        assert_eq!(outcome.total_lines, 3);
    }

    #[test]
    fn missing_optional_fields_default_and_extras_ignored() {
        let outcome = parse_worker_output(
            "{\"scenario\":\"a\",\"status\":\"pass\",\"cell_wall_s\":1.5,\"extra\":true}\n",
        );
        assert_eq!(outcome.results.len(), 1);
        assert_eq!(outcome.results[0].duration_ms, 0);
        assert_eq!(outcome.results[0].detail, "");
        assert!(outcome.protocol_errors.is_empty());
    }

    #[test]
    fn non_object_json_and_plain_text_are_log_lines() {
        let outcome = parse_worker_output("[1,2,3]\n\"hello\"\nplain log {brace}\n");
        assert!(outcome.results.is_empty());
        assert!(outcome.protocol_errors.is_empty());
        assert_eq!(outcome.log_lines_skipped, 3);
    }

    #[test]
    fn empty_output_is_empty_outcome() {
        let outcome = parse_worker_output("");
        assert_eq!(outcome, ParseOutcome::default());
        assert!(!outcome.has_protocol_errors());
    }

    #[test]
    fn long_raw_line_is_truncated() {
        let long = format!("RESULT_JSON:{{{{\"scenario\":\"{}\"}}}}", "x".repeat(500));
        let outcome = parse_worker_output(&long);
        assert_eq!(outcome.protocol_errors.len(), 1);
        assert!(outcome.protocol_errors[0].raw.chars().count() <= 203);
        assert!(outcome.protocol_errors[0].raw.ends_with("..."));
    }

    #[test]
    fn roundtrip_worker_lines() {
        let results = vec![
            ScenarioResult::new("postmortem", ScenarioStatus::Pass, "ok"),
            ScenarioResult {
                scenario: "wire-canary".into(),
                status: ScenarioStatus::Error,
                duration_ms: 42,
                detail: "boom \"quoted\"".into(),
            },
        ];
        let text = results
            .iter()
            .map(ScenarioResult::to_result_line)
            .collect::<Vec<_>>()
            .join("\n");
        let outcome = parse_worker_output(&text);
        assert_eq!(outcome.results, results);
        assert!(outcome.protocol_errors.is_empty());
    }
}
