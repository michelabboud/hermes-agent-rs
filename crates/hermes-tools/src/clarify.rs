//! `clarify` tool: structured questions to the user, ported from
//! Python `tools/clarify_tool.py` (schema, validation, result
//! shaping). The presentation surface is injected as a
//! [`ClarifyPrompt`] by the hosting turn runtime — the TUI
//! supplies a channel-backed prompt that renders a card
//! (`hermes-cli`); headless turns (daemon/cron/delegate, REPL)
//! register the tool with no prompt, and every call then returns
//! an honest `undelivered` error payload: nothing is asked,
//! nothing is faked, and the call never blocks.
//!
//! Outcomes mirror upstream: `submitted` (the user answered),
//! `cancelled` (Esc / turn ended), `timed_out` (no answer within
//! [`CLARIFY_TIMEOUT_SECS`], or the prompt's own timeout), and
//! `undelivered` (no surface ever saw the question). Every
//! non-error result carries one response per question with
//! `status` `answered`/`skipped`/`unanswered` and
//! `user_response` null unless answered.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use hermes_contracts::ToolSpec;
use serde_json::{Map, Value, json};

use crate::registry::{HermesToolRegistry, ToolHandler, handler_fn};

/// Canonical (Python) tool name.
pub const CLARIFY_NAME: &str = "clarify";
/// Independent questions per call (upstream `MAX_QUESTIONS`).
pub const MAX_QUESTIONS: usize = 5;
/// Choices per question (upstream `MAX_CHOICES`); surfaces always
/// append an "Other (type your answer)" row beyond these.
pub const MAX_CHOICES: usize = 4;
/// Per-choice character cap (upstream `MAX_CHOICE_CHARS`).
pub const MAX_CHOICE_CHARS: usize = 8000;
/// Suffix marking the recommended (first) choice on display
/// copies (upstream `RECOMMENDED_LABEL`); stripped from answers.
pub const RECOMMENDED_LABEL: &str = "(Recommended)";
/// Default wait for a user answer, in seconds (upstream
/// `agent.clarify_timeout` default, 90s). The CLI layers the
/// profile's configured value over this const per registry.
pub const CLARIFY_TIMEOUT_SECS: u64 = 90;
/// Upstream unavailable-context error text, verbatim.
const UNAVAILABLE: &str = "Clarify tool is not available in this execution context.";
/// Upstream shape hint appended to validation errors, verbatim.
const SHAPE_HINT: &str =
    "Pass questions=[{question, choices?, multi_select?}]; a single question is a one-entry array.";

/// One normalized question handed to the prompt surface.
#[derive(Debug, Clone, PartialEq)]
pub struct ClarifyQuestion {
    /// Stable wire id (`q<index>`) answers key by.
    pub qid: String,
    /// Bare question text.
    pub question: String,
    /// Display choices: the first entry carries the
    /// [`RECOMMENDED_LABEL`] suffix when there are 2+.
    pub choices: Option<Vec<String>>,
    /// Bare choices as offered (answers echo these).
    pub choices_offered: Option<Vec<String>>,
    /// True only when choices exist and `multi_select` was set.
    pub multi_select: bool,
}

impl ClarifyQuestion {
    fn to_json(&self) -> Value {
        json!({
            "qid": self.qid,
            "question": self.question,
            "choices": self.choices,
            "choices_offered": self.choices_offered,
            "multi_select": self.multi_select,
        })
    }
}

/// Suffix the first choice with `(Recommended)`; idempotent and
/// a lone choice is left untouched (upstream `mark_recommended`).
pub fn mark_recommended(choices: &[String]) -> Vec<String> {
    if choices.len() < 2 {
        return choices.to_vec();
    }
    let first = choices[0].trim();
    if first != strip_recommended(first) {
        return choices.to_vec();
    }
    let mut out = vec![format!("{first} {RECOMMENDED_LABEL}")];
    out.extend(choices[1..].iter().cloned());
    out
}

/// Remove the recommendation label so presentation never leaks
/// into `user_response` (upstream `strip_recommended`).
pub fn strip_recommended(text: &str) -> String {
    let stripped = text.trim();
    if stripped.len() >= RECOMMENDED_LABEL.len()
        && stripped
            .to_lowercase()
            .ends_with(&RECOMMENDED_LABEL.to_lowercase())
    {
        return stripped[..stripped.len() - RECOMMENDED_LABEL.len()]
            .trim()
            .to_string();
    }
    stripped.to_string()
}

/// Clean one raw locked answer (upstream `_clean_answer`): strip
/// the label; multi-select answers may be a list, a JSON-array
/// string, or one typed ("Other") answer.
fn clean_answer(raw: &Value, multi: bool) -> Value {
    if !multi {
        let text = match raw {
            Value::String(s) => s.clone(),
            Value::Null => String::new(),
            other => other.to_string(),
        };
        return Value::String(strip_recommended(&text));
    }
    let items: Vec<Value> = match raw {
        Value::Array(items) => items.clone(),
        Value::String(s) => match serde_json::from_str::<Value>(s) {
            Ok(Value::Array(items)) => items,
            _ => vec![Value::String(s.clone())],
        },
        Value::Null => Vec::new(),
        other => vec![other.clone()],
    };
    Value::Array(
        items
            .iter()
            .filter_map(|item| match item {
                Value::String(s) if !s.trim().is_empty() => {
                    Some(Value::String(strip_recommended(s)))
                }
                Value::Null => None,
                other => {
                    let text = other.to_string();
                    if text.trim().is_empty() {
                        None
                    } else {
                        Some(Value::String(strip_recommended(&text)))
                    }
                }
            })
            .collect(),
    )
}

fn is_empty_answer(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::String(s) => s.trim().is_empty(),
        Value::Array(items) => items.is_empty(),
        _ => false,
    }
}

/// Validate and normalize the `questions` argument (upstream
/// `_normalize_questions`). `Err` carries the upstream error text.
pub fn normalize_questions(questions: &Value) -> Result<Vec<ClarifyQuestion>, String> {
    let Some(items) = questions.as_array() else {
        return Err(format!("questions must be a non-empty array. {SHAPE_HINT}"));
    };
    if items.is_empty() {
        return Err(format!("questions must be a non-empty array. {SHAPE_HINT}"));
    }
    if items.len() > MAX_QUESTIONS {
        return Err(format!("questions supports at most {MAX_QUESTIONS} items."));
    }
    let mut normalized = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            return Err(format!(
                "questions[{index}] must be an object. {SHAPE_HINT}"
            ));
        };
        let text = obj
            .get("question")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if text.is_empty() {
            return Err(format!(
                "questions[{index}].question must be non-empty text."
            ));
        }
        let mut choices: Option<Vec<String>> = None;
        if let Some(raw_choices) = obj.get("choices")
            && !raw_choices.is_null()
        {
            let Some(list) = raw_choices.as_array() else {
                return Err(format!(
                    "questions[{index}].choices must be a list of strings."
                ));
            };
            let mut strings: Vec<String> = Vec::with_capacity(list.len());
            for choice in list {
                match choice.as_str() {
                    Some(s) => strings.push(s.to_string()),
                    None => {
                        return Err(format!(
                            "questions[{index}].choices must be a list of strings."
                        ));
                    }
                }
            }
            for (pos, choice) in strings.iter().enumerate() {
                let len = choice.trim().chars().count();
                if len > MAX_CHOICE_CHARS {
                    return Err(format!(
                        "questions[{index}].choices[{pos}] is {len} characters; the limit is {MAX_CHOICE_CHARS}. Move detail into the question text and resend."
                    ));
                }
            }
            let cleaned: Vec<String> = strings
                .iter()
                .map(|c| c.trim().to_string())
                .filter(|c| !c.is_empty())
                .take(MAX_CHOICES)
                .collect();
            if !strings.is_empty() && cleaned.is_empty() {
                return Err(format!(
                    "questions[{index}].choices has {} entries but all are blank. Send real labels, or omit choices to ask open-ended.",
                    strings.len()
                ));
            }
            choices = if cleaned.is_empty() {
                None
            } else {
                Some(cleaned)
            };
        }
        let multi_select = obj
            .get("multi_select")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            && choices.is_some();
        normalized.push(ClarifyQuestion {
            qid: format!("q{index}"),
            question: text,
            choices: choices.as_ref().map(|c| mark_recommended(c)),
            choices_offered: choices,
            multi_select,
        });
    }
    Ok(normalized)
}

/// A prompt surface's settled answer to one clarify call.
#[derive(Debug, Clone)]
pub struct ClarifyReply {
    /// Raw answers keyed by `qid`; `Null` records an explicit
    /// skip, an absent key leaves the question unanswered.
    pub answers: Map<String, Value>,
    /// `submitted` | `cancelled` | `timed_out` | `undelivered`.
    pub outcome: String,
    /// Why the wait ended without a submit, when applicable.
    pub notice: Option<String>,
}

impl ClarifyReply {
    /// The user submitted answers (possibly with skips).
    pub fn submitted(answers: Map<String, Value>) -> Self {
        Self {
            answers,
            outcome: "submitted".to_string(),
            notice: None,
        }
    }

    /// The wait ended early with `outcome` and a human notice.
    pub fn ended(outcome: &str, answers: Map<String, Value>, notice: &str) -> Self {
        Self {
            answers,
            outcome: outcome.to_string(),
            notice: Some(notice.to_string()),
        }
    }

    /// No surface ever saw the question.
    pub fn undelivered(notice: &str) -> Self {
        Self::ended("undelivered", Map::new(), notice)
    }
}

/// Presentation surface for clarify questions. The TUI channel
/// prompt is the interactive implementation; headless surfaces
/// pass no prompt at all (see [`clarify_handler`]).
#[async_trait]
pub trait ClarifyPrompt: Send + Sync {
    /// Present `questions` and resolve with the user's reply.
    /// Implementations must resolve (never hang forever): the
    /// handler additionally races its own timeout.
    async fn ask(&self, questions: &[ClarifyQuestion]) -> ClarifyReply;
}

/// Prompt that always reports `undelivered` — for surfaces that
/// register the tool without any interactive card.
pub struct UndeliveredClarifyPrompt;

#[async_trait]
impl ClarifyPrompt for UndeliveredClarifyPrompt {
    async fn ask(&self, _questions: &[ClarifyQuestion]) -> ClarifyReply {
        ClarifyReply::undelivered(UNAVAILABLE)
    }
}

/// Build the upstream result payload from normalized questions
/// and a settled reply (upstream `_result` shape).
pub fn clarify_result(normalized: &[ClarifyQuestion], reply: &ClarifyReply) -> Value {
    let mut responses = Vec::with_capacity(normalized.len());
    for entry in normalized {
        let (status, user_response) = match reply.answers.get(&entry.qid) {
            Some(raw) => {
                let cleaned = clean_answer(raw, entry.multi_select);
                if is_empty_answer(raw) || is_empty_answer(&cleaned) {
                    ("skipped", Value::Null)
                } else {
                    ("answered", cleaned)
                }
            }
            None => ("unanswered", Value::Null),
        };
        responses.push(json!({
            "question": entry.question,
            "choices_offered": entry.choices_offered,
            "status": status,
            "user_response": user_response,
        }));
    }
    let mut result = json!({
        "responses": responses,
        "outcome": reply.outcome,
    });
    if let Some(notice) = &reply.notice {
        result["notice"] = json!(notice);
    }
    result
}

/// Execute one clarify call: validate, ask through `prompt`
/// (raced against `timeout`), and shape the result. A `None`
/// prompt is the headless path: an honest `undelivered` error
/// payload, returned immediately.
pub async fn clarify_payload(
    prompt: Option<&Arc<dyn ClarifyPrompt>>,
    timeout: Duration,
    args: &Value,
) -> Value {
    let Some(raw_questions) = args.get("questions") else {
        return json!({"error": format!("questions must be a non-empty array. {SHAPE_HINT}")});
    };
    let normalized = match normalize_questions(raw_questions) {
        Ok(n) => n,
        Err(e) => return json!({"error": e}),
    };
    let Some(prompt) = prompt else {
        // Headless: no surface can present the card. Report
        // undelivered with every question unanswered — never a
        // fabricated answer, never a hang.
        let reply = ClarifyReply::undelivered(UNAVAILABLE);
        let mut result = clarify_result(&normalized, &reply);
        result["error"] = json!(UNAVAILABLE);
        return result;
    };
    let shown = normalized.clone();
    match tokio::time::timeout(timeout, prompt.ask(&shown)).await {
        Ok(reply) => {
            let mut result = clarify_result(&normalized, &reply);
            if reply.outcome == "undelivered" {
                result["error"] = json!(reply.notice.as_deref().unwrap_or(UNAVAILABLE));
            }
            result
        }
        Err(_) => {
            let secs = timeout.as_secs();
            let reply = ClarifyReply::ended(
                "timed_out",
                Map::new(),
                &format!(
                    "No answer within {secs}s; the question was not presented to completion and no answer was recorded."
                ),
            );
            clarify_result(&normalized, &reply)
        }
    }
}

/// Hand-written JSON schema mirroring upstream `CLARIFY_SCHEMA`.
pub fn clarify_spec() -> ToolSpec {
    ToolSpec {
        name: CLARIFY_NAME.to_string(),
        description: "Ask the user one or more questions when you need a decision or feedback. Pass every question in `questions` — a single question is a one-entry array, and several INDEPENDENT questions belong in ONE call (one form beats a chain of clarify calls; if one answer would change another question, ask separately). Per question: single-select (put your recommended option FIRST, the UI marks it '(Recommended)' and auto-appends an 'Other' free-text row), multi-select (multi_select=true), or open-ended (omit choices). Options go ONLY in `choices`, never enumerated inside the question text (choices render as pickable rows; options written into the question are dead prose the user can't click). Result: {responses: [...], outcome} in question order. Each response has status answered, skipped or unanswered (user_response is null unless answered); outcome is submitted, cancelled, timed_out or undelivered, with a notice saying why when the wait ended without a submit. In a headless turn with no user surface the result is an undelivered error and no answer is recorded. Prefer deciding low-stakes questions yourself; don't use this for dangerous-command confirmation (the terminal tool handles that).".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_QUESTIONS,
                    "description": "The question(s). Each: question text (options excluded), optional choices (recommended first; omit for free-text), optional multi_select. Responses come back in question order with the question text echoed.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string"},
                            "choices": {
                                "type": "array",
                                "items": {"type": "string"},
                                "maxItems": MAX_CHOICES
                            },
                            "multi_select": {"type": "boolean"}
                        },
                        "required": ["question"]
                    }
                }
            },
            "required": ["questions"]
        }),
    }
}

/// Build the `clarify` handler. `prompt=None` registers the
/// honest headless behavior (immediate `undelivered` error).
pub fn clarify_handler(prompt: Option<Arc<dyn ClarifyPrompt>>, timeout: Duration) -> ToolHandler {
    handler_fn(move |args: Value| {
        let prompt = prompt.clone();
        async move { Ok(clarify_payload(prompt.as_ref(), timeout, &args).await) }
    })
}

impl HermesToolRegistry {
    /// Register `clarify`. Interactive turns pass their channel
    /// prompt; headless turns pass `None`.
    pub fn register_clarify(
        &self,
        prompt: Option<Arc<dyn ClarifyPrompt>>,
        timeout: Duration,
    ) -> hermes_contracts::ContractsResult<()> {
        self.register_with_handler(clarify_spec(), clarify_handler(prompt, timeout))
    }
}

/// JSON rendering of normalized questions for card surfaces.
pub fn questions_to_json(questions: &[ClarifyQuestion]) -> Value {
    Value::Array(questions.iter().map(ClarifyQuestion::to_json).collect())
}
