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

use hermes_session_rules::automation::GoalContract;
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

/// Judge prompt truncations (upstream `judge_goal`).
pub const JUDGE_GOAL_MAX_CHARS: usize = 2_000;
pub const JUDGE_RESPONSE_MAX_CHARS: usize = 4_000;
pub const JUDGE_CONTRACT_MAX_CHARS: usize = 2_500;
pub const JUDGE_SUBGOALS_MAX_CHARS: usize = 2_000;

/// Goal judge system prompt (upstream `JUDGE_SYSTEM_PROMPT`,
/// goals.py — verbatim; the judge replies with one JSON object).
pub const JUDGE_SYSTEM_PROMPT: &str = "You are a strict judge evaluating whether an autonomous agent has achieved a user's stated goal. You receive the goal text, the agent's most recent response, and — when present — a list of background processes the agent has running. Decide one of four verdicts.\n\nDONE — the goal is fully satisfied:\n- The response explicitly confirms the goal was completed, OR\n- The response clearly shows the final deliverable was produced.\nDONE requires the deliverable to actually exist. If the response only explains why the goal cannot be reached, the verdict is BLOCKED, not DONE.\n\nBLOCKED — the goal cannot be satisfied as stated:\n- The response explains the goal is genuinely unachievable (impossible, out of scope, no valid path to the deliverable), or refuses to fabricate a deliverable that cannot exist, OR\n- The response explains progress is blocked and the next step needs user input to proceed.\nReturn BLOCKED with the reason describing what is blocking. BLOCKED is a refusal, not a completion — never return BLOCKED for a goal that was achieved.\nWhen the block is an error the agent hit (an HTTP status, an API, sign-in or token failure), quote the error text verbatim in the reason and attribute it only to a provider, service or credential the response itself names. Never infer one the response does not name — an unnamed 401 belongs to the model provider the agent was calling, not to some other service's token.\n\nWAIT — the goal is NOT done, but the next step is to wait for async work to finish rather than act again. Choose this ONLY when the agent's progress is genuinely gated on something running on its own:\n- A background process listed below is still running AND the response shows the agent is waiting on its result (e.g. a CI poller, build, test run, deploy). If the process has a session id, return it in ``wait_on_session`` — that releases when the process exits OR its watch_patterns trigger fires (use this for a long-lived watcher that signals mid-run and may never exit). Otherwise return its pid in ``wait_on_pid`` (releases on exit only).\n- The agent says it is rate-limited / backing off / must wait a fixed period — return seconds in ``wait_for_seconds``.\n- The agent has delegated subagents still running (stated below as active delegations) and the response says it is waiting on them with nothing else dispatchable — return ``wait_for_seconds`` between 600 and 1800. Their results wake the agent on their own; re-poking it now only produces a status recap.\nPicking WAIT parks the loop without burning a turn; it resumes automatically when the pid exits or the time elapses. Do NOT pick WAIT just because work remains — only when re-poking now would be pure busy-work because the agent can't progress until the async thing finishes.\n\nCONTINUE — not done, and there is a concrete next step the agent can take right now. This is the default when in doubt.\n\nReply ONLY with a single JSON object on one line. Shapes:\n{\"verdict\": \"done\", \"reason\": \"<one sentence>\"}\n{\"verdict\": \"blocked\", \"reason\": \"<one sentence>\"}\n{\"verdict\": \"continue\", \"reason\": \"<one sentence>\"}\n{\"verdict\": \"wait\", \"wait_on_session\": \"<id>\", \"reason\": \"<one sentence>\"}\n{\"verdict\": \"wait\", \"wait_on_pid\": <int>, \"reason\": \"<one sentence>\"}\n{\"verdict\": \"wait\", \"wait_for_seconds\": <int>, \"reason\": \"<one sentence>\"}\nThe legacy shape {\"done\": <true|false>, \"reason\": \"...\"} is still accepted (true=done, false=continue).";

fn judge_truncate(text: &str, limit: usize) -> String {
    if text.is_empty() || text.chars().count() <= limit {
        return text.to_owned();
    }
    let cut: String = text.chars().take(limit).collect();
    format!("{cut}… [truncated]")
}

fn render_contract_block(contract: &GoalContract) -> String {
    let fields: [(&str, &str); 5] = [
        ("Outcome", &contract.outcome),
        ("Verification", &contract.verification),
        ("Constraints", &contract.constraints),
        ("Boundaries", &contract.boundaries),
        ("Stop when blocked", &contract.stop_when),
    ];
    fields
        .iter()
        .filter(|(_, value)| !value.trim().is_empty())
        .map(|(label, value)| format!("- {label}: {}", value.trim()))
        .collect::<Vec<_>>()
        .join("\n")
}

fn render_extra_criteria(subgoals: &[String]) -> String {
    subgoals
        .iter()
        .enumerate()
        .map(|(index, text)| format!("- Extra criterion {}: {}", index + 1, text))
        .collect::<Vec<_>>()
        .join("\n")
}

fn render_subgoals_block(subgoals: &[String]) -> String {
    subgoals
        .iter()
        .enumerate()
        .map(|(index, text)| format!("- {}. {}", index + 1, text))
        .collect::<Vec<_>>()
        .join("\n")
}

fn judge_current_time(epoch: f64) -> String {
    let secs = epoch.max(0.0) as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02} UTC",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// Build the `(system, user)` judge prompts. Prompt priority
/// is contract > subgoals > plain (upstream `judge_goal`);
/// with both, subgoals fold into the contract block as extra
/// criteria. Background-process and delegation blocks are
/// empty in this build (no registry backs them — documented
/// P0 deviation, never invented content).
pub fn build_goal_judge_prompts(
    goal_text: &str,
    response: &str,
    subgoals: &[String],
    contract: Option<&GoalContract>,
    now: f64,
) -> (String, String) {
    let clean_subgoals: Vec<String> = subgoals
        .iter()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect();
    let goal = judge_truncate(goal_text, JUDGE_GOAL_MAX_CHARS);
    let response = judge_truncate(response, JUDGE_RESPONSE_MAX_CHARS);
    let current_time = judge_current_time(now);
    let user = if let Some(contract) = contract.filter(|c| !c.is_empty()) {
        let mut block = render_contract_block(contract);
        if !clean_subgoals.is_empty() {
            block = format!("{block}\n{}", render_extra_criteria(&clean_subgoals));
        }
        let block = judge_truncate(&block, JUDGE_CONTRACT_MAX_CHARS);
        format!(
            "Goal:\n{goal}\n\nCompletion contract (the authoritative definition of done):\n{block}\n\nAgent's most recent response:\n{response}\n\nCurrent time: {current_time}\n\nDecision rules:\n- The goal is DONE only when the Verification criterion is satisfied AND the response shows concrete evidence of it (a command result, file contents excerpt, test/benchmark output) — not a claim like 'done' or 'all tests pass' without evidence.\n- If any stated Constraint was violated, the goal is NOT done — CONTINUE.\n- If the response shows the agent is waiting on a listed background process to satisfy the Verification criterion (e.g. CI is the verification and it's still running), return WAIT on that process instead of re-poking — re-poking now would be pure busy-work.\n- If the response explains the work is genuinely unachievable or hits the stated Stop condition and needs user input, the goal is NOT done — return BLOCKED with the reason describing the block.\n- Otherwise the goal is NOT done — CONTINUE.\n\nIs the goal satisfied per its completion contract — done, blocked, continue, or wait?"
        )
    } else if !clean_subgoals.is_empty() {
        let block = judge_truncate(
            &render_subgoals_block(&clean_subgoals),
            JUDGE_SUBGOALS_MAX_CHARS,
        );
        format!(
            "Goal:\n{goal}\n\nAdditional criteria the user added mid-loop (all must also be satisfied for the goal to be DONE):\n{block}\n\nAgent's most recent response:\n{response}\n\nCurrent time: {current_time}\n\nDecision: For each numbered criterion above, find concrete evidence in the agent's response that the criterion is satisfied. Do not accept generic phrases like 'all requirements met' or 'implying it was done' — require specific evidence (a file contents excerpt, an output line, a command result). If ANY criterion lacks specific evidence in the response, the goal is NOT done — return CONTINUE (or WAIT if blocked on a listed background process).\n\nIs the goal AND every additional criterion satisfied?"
        )
    } else {
        format!(
            "Goal:\n{goal}\n\nAgent's most recent response:\n{response}\n\nCurrent time: {current_time}\n\nIs the goal satisfied — done, blocked, continue, or wait?"
        )
    };
    (JUDGE_SYSTEM_PROMPT.to_owned(), user)
}

/// Continuation prompt for the next goal turn (upstream
/// `next_continuation_prompt`: contract > subgoals > plain).
pub fn next_continuation_prompt(state: &GoalState) -> Option<String> {
    if !state.is_active() {
        return None;
    }
    if state.has_contract() {
        let mut block = render_contract_block(&state.contract);
        if !state.subgoals.is_empty() {
            block = format!("{block}\n{}", render_extra_criteria(&state.subgoals));
        }
        Some(format!(
            "[Continuing toward your standing goal]\nGoal: {}\n\nCompletion contract:\n{block}\n\nContinue working toward the outcome above. Take the next concrete step. Stay within the stated boundaries and do not violate the constraints. Before claiming the goal is done, satisfy the Verification criterion and show the concrete evidence (command output, file contents, test result). If you hit the stated stop condition or are otherwise blocked and need user input, say so clearly and stop.",
            state.goal
        ))
    } else if !state.subgoals.is_empty() {
        Some(format!(
            "[Continuing toward your standing goal]\nGoal: {}\n\nAdditional criteria the user added mid-loop:\n{}\n\nContinue working toward the goal AND all additional criteria. Take the next concrete step. If you believe the goal and every additional criterion are complete, state so explicitly and stop. If you are blocked and need input from the user, say so clearly and stop.",
            state.goal,
            render_subgoals_block(&state.subgoals)
        ))
    } else {
        Some(format!(
            "[Continuing toward your standing goal]\nGoal: {}\n\nContinue working toward this goal. Take the next concrete step. If you believe the goal is complete, state so explicitly and stop. If you are blocked and need input from the user, say so clearly and stop.",
            state.goal
        ))
    }
}

/// Days-from-epoch to (year, month, day) — Howard Hinnant's
/// algorithm, ported from `hermes-cli`'s `civil_from_days`
/// (identical arithmetic; judge timestamps must stay
/// byte-identical across the relocation).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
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

    #[test]
    fn relocated_prompt_golden_branches() {
        // Byte-parity goldens captured from the pre-move TUI builder.
        let (system, user) =
            build_goal_judge_prompts("ship it", "done: tests pass", &[], None, 0.0);
        assert_eq!(system, JUDGE_SYSTEM_PROMPT);
        assert_eq!(
            user,
            "Goal:\nship it\n\nAgent's most recent response:\ndone: tests pass\n\nCurrent time: 1970-01-01 00:00:00 UTC\n\nIs the goal satisfied — done, blocked, continue, or wait?"
        );
        // Subgoal branch.
        let subs = vec!["tests green".to_owned(), "  ".to_owned()];
        let (_, user) = build_goal_judge_prompts("ship it", "resp", &subs, None, 0.0);
        assert!(user.contains("Additional criteria the user added mid-loop"));
        assert!(user.contains("- 1. tests green"));
        assert!(user.ends_with("Is the goal AND every additional criterion satisfied?"));
        // Contract branch wins over subgoals; blank criteria fold out.
        let contract = GoalContract {
            outcome: "released".into(),
            verification: "suite green".into(),
            ..GoalContract::default()
        };
        let (_, user) = build_goal_judge_prompts("ship it", "resp", &subs, Some(&contract), 0.0);
        assert!(user.contains("Completion contract (the authoritative definition of done):"));
        assert!(user.contains("- Outcome: released"));
        assert!(user.contains("- Extra criterion 1: tests green"));
        assert!(user.ends_with(
            "Is the goal satisfied per its completion contract — done, blocked, continue, or wait?"
        ));
        // Truncation markers at the moved caps.
        let long = "x".repeat(JUDGE_GOAL_MAX_CHARS + 10);
        let (_, user) = build_goal_judge_prompts(&long, "r", &[], None, 0.0);
        assert!(user.contains("[truncated]"));
        // Continuation prompt branches.
        let mut state = GoalState::new("ship it", 20, 0.0);
        let plain = next_continuation_prompt(&state).expect("active");
        assert!(plain.starts_with("[Continuing toward your standing goal]\nGoal: ship it\n"));
        state.subgoals = vec!["tests green".into()];
        assert!(
            next_continuation_prompt(&state)
                .expect("active")
                .contains("Additional criteria the user added mid-loop:\n- 1. tests green")
        );
        state.status = crate::goal_state::GoalStatus::Paused;
        assert_eq!(next_continuation_prompt(&state), None);
    }

    #[test]
    fn relocated_civil_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19_782), (2024, 2, 29));
        assert_eq!(civil_from_days(19_723), (2024, 1, 1));
        assert_eq!(judge_current_time(0.0), "1970-01-01 00:00:00 UTC");
        assert_eq!(judge_current_time(-5.0), "1970-01-01 00:00:00 UTC");
        assert_eq!(
            judge_current_time(1_709_164_800.0),
            "2024-02-29 00:00:00 UTC"
        );
    }
}
