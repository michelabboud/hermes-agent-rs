//! Judge verdict parsing and failure counters.
//!
//! Pure ports of Python `_parse_judge_response` / `_extract_json_object`
//! (`hermes_cli/goals.py`) and the counter update inside
//! `evaluate_after_turn`. The LLM call itself stays outside this crate
//! (an injected closure in the loop runner; the gateway's aux client
//! in production) — only its reply classification lives here.
//!
//! Failure classes are kept separate, as in Python: unparseable judge
//! output increments the parse counter, transport/API errors (which
//! the caller classifies before calling [`apply_judge_outcome`])
//! increment the transport counter, and a usable reply — including a
//! transport-classified one for the *other* counter — resets each
//! counter independently. Caps auto-pause: parse ≥ 3, transport ≥ 5.

use hermes_session_rules::truthy;
use serde_json::{Map, Value};

use crate::error::{GoalsError, Result};
use crate::goal_state::GoalState;

/// Consecutive parse failures that auto-pause (Python
/// `DEFAULT_MAX_CONSECUTIVE_PARSE_FAILURES`).
pub const MAX_CONSECUTIVE_PARSE_FAILURES: i64 = 3;
/// Consecutive transport failures that auto-pause (Python
/// `DEFAULT_MAX_CONSECUTIVE_TRANSPORT_FAILURES`).
pub const MAX_CONSECUTIVE_TRANSPORT_FAILURES: i64 = 5;

/// Where a `wait` verdict parks the goal. Preference order mirrors
/// Python: session (own trigger) > pid (exit) > seconds (deadline).
#[derive(Debug, Clone, PartialEq)]
pub enum WaitDirective {
    Session(String),
    Pid(i64),
    Seconds(i64),
}

/// Parsed judge verdict.
#[derive(Debug, Clone, PartialEq)]
pub enum JudgeVerdict {
    Done,
    Blocked,
    Continue,
    Wait(WaitDirective),
}

impl JudgeVerdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Done => "done",
            Self::Blocked => "blocked",
            Self::Continue => "continue",
            Self::Wait(_) => "wait",
        }
    }
}

/// Result of parsing one judge reply.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedJudge {
    pub verdict: JudgeVerdict,
    pub reason: String,
    /// True when the reply was empty/non-JSON (fail-open `continue`).
    pub parse_failed: bool,
}

/// How one judge call ended, for counter accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JudgeOutcome {
    /// Usable reply (any verdict, including parse-failed handled by
    /// the parser): both counters handled per Python rules below.
    Parsed { parse_failed: bool },
    /// The judge call itself failed (API/transport): fail-open
    /// continue, transport counter increments, parse counter resets.
    TransportFailed,
}

/// Best-effort JSON-object extraction (Python `_extract_json_object`):
/// strip code fences, parse the blob, else pull the first `{...}` out.
pub fn extract_json_object(raw: &str) -> Option<Map<String, Value>> {
    if raw.is_empty() {
        return None;
    }
    let mut text = raw.trim();
    if text.starts_with("```") {
        text = text.trim_matches('`');
        if let Some(nl) = text.find('\n') {
            text = &text[nl + 1..];
        }
    }
    if let Ok(value) = serde_json::from_str::<Value>(text) {
        return value.as_object().cloned();
    }
    let start = text.find('{')?;
    let rest = &text[start..];
    let end = rest.find('}')? + start;
    let value: Value = serde_json::from_str(&text[start..=end]).ok()?;
    value.as_object().cloned()
}

fn first_positive_int(data: &Map<String, Value>, keys: &[&str]) -> Option<i64> {
    for key in keys {
        if let Some(v) = data.get(*key)
            && let Ok(iv) = hermes_session_rules::py_int(v)
            && iv > 0
        {
            return Some(iv);
        }
    }
    None
}

/// Parse a judge reply, fail-open (Python `_parse_judge_response`).
///
/// Accepts `{"verdict": ...}` and the legacy `{"done": <bool>}` shape
/// (string values `true|yes|1|done`, case-insensitive, count as done).
/// Unknown verdicts downgrade to `continue`. A `wait` verdict without
/// a resolvable target downgrades to `continue` with an annotated
/// reason. Empty/non-JSON replies return `parse_failed: true`.
pub fn parse_judge_response(raw: &str) -> ParsedJudge {
    if raw.is_empty() {
        return ParsedJudge {
            verdict: JudgeVerdict::Continue,
            reason: "judge returned empty response".to_owned(),
            parse_failed: true,
        };
    }
    let Some(data) = extract_json_object(raw) else {
        return ParsedJudge {
            verdict: JudgeVerdict::Continue,
            reason: format!("judge reply was not JSON: {:?}", truncate(raw, 200)),
            parse_failed: true,
        };
    };
    let reason_raw = hermes_session_rules::or_str(data.get("reason"));
    let reason = {
        let trimmed = reason_raw.trim().to_owned();
        if trimmed.is_empty() {
            "no reason provided".to_owned()
        } else {
            trimmed
        }
    };
    enum Head {
        Done,
        Blocked,
        Continue,
        Wait,
    }
    let head = match data.get("verdict") {
        Some(Value::String(s)) => {
            let v = s.trim().to_ascii_lowercase();
            match v.as_str() {
                "done" => Head::Done,
                "blocked" => Head::Blocked,
                "wait" => Head::Wait,
                _ => Head::Continue,
            }
        }
        _ => {
            let done = match data.get("done") {
                Some(Value::String(s)) => {
                    matches!(
                        s.trim().to_ascii_lowercase().as_str(),
                        "true" | "yes" | "1" | "done"
                    )
                }
                Some(v) => truthy(v),
                None => false,
            };
            if done { Head::Done } else { Head::Continue }
        }
    };
    match head {
        Head::Done => {
            return ParsedJudge {
                verdict: JudgeVerdict::Done,
                reason,
                parse_failed: false,
            };
        }
        Head::Blocked => {
            return ParsedJudge {
                verdict: JudgeVerdict::Blocked,
                reason,
                parse_failed: false,
            };
        }
        Head::Continue => {
            return ParsedJudge {
                verdict: JudgeVerdict::Continue,
                reason,
                parse_failed: false,
            };
        }
        Head::Wait => {}
    }
    // Wait target preference: session > pid > seconds.
    let session = ["wait_on_session", "session_id", "wait_session"]
        .iter()
        .find_map(|k| data.get(*k))
        .filter(|v| matches!(v, Value::String(_)))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(sess) = session {
        return ParsedJudge {
            verdict: JudgeVerdict::Wait(WaitDirective::Session(sess.to_owned())),
            reason,
            parse_failed: false,
        };
    }
    if let Some(pid) = first_positive_int(&data, &["wait_on_pid", "pid", "wait_pid"]) {
        return ParsedJudge {
            verdict: JudgeVerdict::Wait(WaitDirective::Pid(pid)),
            reason,
            parse_failed: false,
        };
    }
    if let Some(secs) = first_positive_int(&data, &["wait_for_seconds", "seconds", "wait_seconds"])
    {
        return ParsedJudge {
            verdict: JudgeVerdict::Wait(WaitDirective::Seconds(secs)),
            reason,
            parse_failed: false,
        };
    }
    ParsedJudge {
        verdict: JudgeVerdict::Continue,
        reason: format!("{reason} (wait verdict had no target — continuing)"),
        parse_failed: false,
    }
}

fn truncate(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

/// Apply one judge outcome to the counters (Python `evaluate_after_turn`
/// counter update). Checked arithmetic: overflow is a typed error,
/// never a wrap or panic.
pub fn apply_judge_outcome(state: &mut GoalState, outcome: JudgeOutcome) -> Result<()> {
    match outcome {
        JudgeOutcome::Parsed { parse_failed } => {
            state.consecutive_parse_failures = if parse_failed {
                state.consecutive_parse_failures.checked_add(1).ok_or(
                    GoalsError::CounterOverflow {
                        counter: "consecutive_parse_failures",
                    },
                )?
            } else {
                0
            };
            state.consecutive_transport_failures = 0;
        }
        JudgeOutcome::TransportFailed => {
            state.consecutive_transport_failures = state
                .consecutive_transport_failures
                .checked_add(1)
                .ok_or(GoalsError::CounterOverflow {
                    counter: "consecutive_transport_failures",
                })?;
            state.consecutive_parse_failures = 0;
        }
    }
    Ok(())
}

/// Which cap, if any, `state` has reached (auto-pause condition).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CapHit {
    ParseFailures,
    TransportFailures,
}

pub fn cap_hit(state: &GoalState) -> Option<CapHit> {
    if state.consecutive_transport_failures >= MAX_CONSECUTIVE_TRANSPORT_FAILURES {
        Some(CapHit::TransportFailures)
    } else if state.consecutive_parse_failures >= MAX_CONSECUTIVE_PARSE_FAILURES {
        Some(CapHit::ParseFailures)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verdict_shapes() {
        let p = parse_judge_response(r#"{"verdict":"done","reason":"ok"}"#);
        assert_eq!(p.verdict, JudgeVerdict::Done);
        assert!(!p.parse_failed);
        // Legacy done shapes.
        assert_eq!(
            parse_judge_response(r#"{"done":true}"#).verdict,
            JudgeVerdict::Done
        );
        assert_eq!(
            parse_judge_response(r#"{"done":"yes"}"#).verdict,
            JudgeVerdict::Done
        );
        assert_eq!(
            parse_judge_response(r#"{"done":false}"#).verdict,
            JudgeVerdict::Continue
        );
        // Unknown verdict downgrades.
        assert_eq!(
            parse_judge_response(r#"{"verdict":"maybe"}"#).verdict,
            JudgeVerdict::Continue
        );
        // Empty / non-JSON are parse failures.
        assert!(parse_judge_response("").parse_failed);
        assert!(parse_judge_response("not json at all").parse_failed);
        // Fences and surrounding prose.
        assert_eq!(
            parse_judge_response("```json\n{\"verdict\":\"blocked\"}\n```").verdict,
            JudgeVerdict::Blocked
        );
        assert_eq!(
            parse_judge_response("here is my call: {\"verdict\":\"done\"} end").verdict,
            JudgeVerdict::Done
        );
    }

    #[test]
    fn wait_target_preference() {
        let p = parse_judge_response(
            r#"{"verdict":"wait","pid":42,"session_id":"sess-1","seconds":30}"#,
        );
        assert_eq!(
            p.verdict,
            JudgeVerdict::Wait(WaitDirective::Session("sess-1".into()))
        );
        let p = parse_judge_response(r#"{"verdict":"WAIT","wait_on_pid":7}"#);
        assert_eq!(p.verdict, JudgeVerdict::Wait(WaitDirective::Pid(7)));
        let p = parse_judge_response(r#"{"verdict":"wait","wait_for_seconds":90}"#);
        assert_eq!(p.verdict, JudgeVerdict::Wait(WaitDirective::Seconds(90)));
        // No target -> continue with annotated reason.
        let p = parse_judge_response(r#"{"verdict":"wait","reason":"later"}"#);
        assert_eq!(p.verdict, JudgeVerdict::Continue);
        assert!(p.reason.contains("no target"));
        assert!(!p.parse_failed);
    }

    #[test]
    fn counter_cross_reset_and_overflow() {
        let mut s = GoalState::new("g", 20, 0.0);
        apply_judge_outcome(&mut s, JudgeOutcome::Parsed { parse_failed: true }).unwrap();
        apply_judge_outcome(&mut s, JudgeOutcome::Parsed { parse_failed: true }).unwrap();
        assert_eq!(s.consecutive_parse_failures, 2);
        // Transport outcome resets parse, increments transport (Python).
        apply_judge_outcome(&mut s, JudgeOutcome::TransportFailed).unwrap();
        assert_eq!(s.consecutive_parse_failures, 0);
        assert_eq!(s.consecutive_transport_failures, 1);
        // Parsed outcome resets transport.
        apply_judge_outcome(
            &mut s,
            JudgeOutcome::Parsed {
                parse_failed: false,
            },
        )
        .unwrap();
        assert_eq!(s.consecutive_transport_failures, 0);
        // Overflow is typed, not a wrap.
        s.consecutive_parse_failures = i64::MAX;
        assert!(matches!(
            apply_judge_outcome(&mut s, JudgeOutcome::Parsed { parse_failed: true }),
            Err(GoalsError::CounterOverflow { .. })
        ));
    }
}
