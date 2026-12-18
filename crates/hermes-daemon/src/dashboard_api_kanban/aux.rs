//! Auxiliary completion seam (K23): one small, injectable way for the
//! kanban estimator, specifier, decomposer and profile describer to ask
//! a configured auxiliary model a single system+user question.
//!
//! # Resolution
//!
//! A call names an [`AuxSlot`], which maps to a block under
//! `auxiliary.<slot>` in the serving profile's `config.yaml`:
//! `provider`, `model`, `base_url`, `api_key`, `reasoning_effort`,
//! `max_tokens` and `timeout`. This is the goal judge's resolution
//! (`goals_watcher::make_goal_judge`) generalized to a named slot:
//!
//! - `provider` empty or `auto` infers the wire from the resolved model;
//! - `model` falls back to the profile's main resolved chat model;
//! - the key, endpoint and Codex relay rule come from the turn factory's
//!   checked mapping (`judge_wire_for`, `resolve_judge_base`,
//!   `make_aux_judge_transport`), never from a parallel implementation:
//!   a Codex relay is callable only with the slot's own key;
//! - a configured `max_tokens` / `timeout` wins, otherwise the caller's
//!   [`AuxRequest`] values apply.
//!
//! Config and credential reads are blocking filesystem work and run on
//! the blocking pool, never on a runtime worker.
//!
//! # Wire subset and affinity
//!
//! The request is a [`hermes_llm::NormalizedRequest`] with exactly one
//! system and one user message, no tools, the caller's temperature and
//! the resolved token cap and reasoning effort — the same subset the
//! goal judge sends. There is no arbitrary `extra_body` path. The
//! normalized request has no affinity header field, so
//! [`AuxRequest::affinity`] is carried for adapters that gain one and
//! routing stays local to trusted config; a relay that rejects the
//! missing affinity answers with a provider error, reported as the
//! named failure `provider rejected the affinity option`.
//!
//! # Errors
//!
//! Every failure is a fixed string. Provider and transport errors can
//! carry response bodies, endpoints or echoed credentials, so the
//! provider's text is never copied into the result or the log: it is
//! classified ([`classify_transport_error`]) and only the class
//! surfaces, as `LLM error: <class>`. A slot that cannot be routed or
//! has no usable credential is exactly [`AUX_UNAVAILABLE`].
//!
//! # Injection
//!
//! Handlers take an [`AuxCompleter`] rather than calling
//! [`complete_aux`] directly. [`production_completer`] is the live
//! one; unit tests pass a closure (or a `FakeTransport` through
//! [`run_completion`]) and never reach a provider.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use futures::future::BoxFuture;
use hermes_llm::{NormalizedRequest, Transport, TransportError};
use serde_json::{Map, Value};

/// Result text when the slot has no usable transport: unknown
/// provider, no resolvable credential, or a relay without its own key.
pub const AUX_UNAVAILABLE: &str = "auxiliary client unavailable";

/// Prefix of every provider/timeout failure.
const LLM_ERROR_PREFIX: &str = "LLM error";

/// One kanban feature's auxiliary model slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuxSlot {
    Estimator,
    Specifier,
    Decomposer,
    Describer,
}

impl AuxSlot {
    /// The `auxiliary.<key>` block this slot reads.
    pub fn config_key(self) -> &'static str {
        match self {
            AuxSlot::Estimator => "kanban_estimator",
            AuxSlot::Specifier => "triage_specifier",
            AuxSlot::Decomposer => "kanban_decomposer",
            AuxSlot::Describer => "profile_describer",
        }
    }
}

/// One completion request. `max_tokens` and `timeout` are the caller's
/// defaults; the slot's configured values override them.
#[derive(Debug, Clone)]
pub struct AuxRequest {
    pub slot: AuxSlot,
    pub system: String,
    pub user: String,
    /// Routing-affinity token for adapters that support one. The
    /// current normalized request has no field for it.
    pub affinity: String,
    pub temperature: f32,
    pub max_tokens: u32,
    pub timeout: Duration,
}

/// A finished text answer and the model label that produced it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuxReply {
    pub text: String,
    /// The configured, resolved model; the normalized reply carries no
    /// provider-reported model.
    pub model: Option<String>,
}

/// Injectable completion function: what request handlers hold.
pub type AuxCompleter =
    Arc<dyn Fn(AuxRequest) -> BoxFuture<'static, Result<AuxReply, String>> + Send + Sync>;

/// The live completer for the profile at `home`.
pub fn production_completer(home: PathBuf) -> AuxCompleter {
    Arc::new(move |request| {
        let home = home.clone();
        Box::pin(async move { complete_aux(&home, request).await })
    })
}

/// `auxiliary.<slot>` as written in `config.yaml`; empty strings and
/// absent numbers mean "not set".
#[derive(Debug, Clone, Default, PartialEq)]
struct SlotConfig {
    provider: String,
    model: String,
    base_url: String,
    api_key: String,
    reasoning_effort: String,
    max_tokens: Option<u32>,
    timeout_secs: Option<f64>,
}

fn read_slot_config(home: &Path, slot: AuxSlot) -> SlotConfig {
    let value = std::fs::read_to_string(home.join("config.yaml"))
        .ok()
        .and_then(|text| hermes_yaml::parse_yaml_to_value(&text).ok());
    let block = value
        .as_ref()
        .and_then(|v| v.get("auxiliary"))
        .and_then(|a| a.get(slot.config_key()));
    let field = |key: &str| {
        block
            .and_then(|b| b.get(key))
            .and_then(Value::as_str)
            .map(|s| s.trim().to_owned())
            .unwrap_or_default()
    };
    SlotConfig {
        provider: field("provider"),
        model: field("model"),
        base_url: field("base_url"),
        api_key: field("api_key"),
        reasoning_effort: field("reasoning_effort"),
        max_tokens: block
            .and_then(|b| b.get("max_tokens"))
            .and_then(Value::as_u64)
            .filter(|n| *n > 0)
            .and_then(|n| u32::try_from(n).ok()),
        timeout_secs: crate::goals_watcher::config_aux_timeout_at(home, slot.config_key()),
    }
}

/// A slot ready to call: transport plus the limits that apply.
struct ResolvedAux {
    transport: Arc<dyn Transport>,
    model: String,
    reasoning_effort: Option<String>,
    max_tokens: u32,
    timeout: Duration,
}

impl ResolvedAux {
    /// Merge slot config over the caller's defaults.
    fn new(
        transport: Arc<dyn Transport>,
        model: String,
        config: &SlotConfig,
        request: &AuxRequest,
    ) -> Self {
        let effort = config.reasoning_effort.to_lowercase();
        let reasoning_effort = hermes_agent::turn_factory::VALID_REASONING_EFFORTS
            .contains(&effort.as_str())
            .then_some(effort);
        // `try_from_secs_f64` rejects values `from_secs_f64` would
        // panic on; an absurd configured timeout falls back to the caller's.
        let timeout = config
            .timeout_secs
            .and_then(|secs| Duration::try_from_secs_f64(secs).ok())
            .unwrap_or(request.timeout);
        Self {
            transport,
            model,
            reasoning_effort,
            max_tokens: config.max_tokens.unwrap_or(request.max_tokens),
            timeout,
        }
    }
}

/// Blocking half of [`complete_aux`]: config and credential reads.
fn resolve_slot(home: &Path, request: &AuxRequest) -> Result<ResolvedAux, String> {
    use hermes_agent::turn_factory::{
        ProfileSecrets, judge_wire_for, make_aux_judge_transport, resolve_chat_model,
        resolve_judge_base,
    };
    let secrets = ProfileSecrets::load_from_process_env(home, None);
    let config = read_slot_config(home, request.slot);
    let model = if config.model.is_empty() {
        resolve_chat_model(home, None, &secrets)
    } else {
        config.model.clone()
    };
    let wire =
        judge_wire_for(&config.provider, &model).ok_or_else(|| AUX_UNAVAILABLE.to_owned())?;
    let base_url = resolve_judge_base(wire, &config.base_url, home, &secrets);
    let transport =
        make_aux_judge_transport(wire, base_url, &config.api_key, &model, home, &secrets)
            .ok_or_else(|| AUX_UNAVAILABLE.to_owned())?;
    Ok(ResolvedAux::new(transport, model, &config, request))
}

/// Ask the `request.slot` auxiliary model one question.
pub async fn complete_aux(home: &Path, request: AuxRequest) -> Result<AuxReply, String> {
    let blocking_home = home.to_path_buf();
    let blocking_request = request.clone();
    let resolved =
        match tokio::task::spawn_blocking(move || resolve_slot(&blocking_home, &blocking_request))
            .await
        {
            Ok(result) => result?,
            Err(join_error) => {
                eprintln!("hermes-agent dashboard: kanban aux resolution failed: {join_error}");
                return Err(AUX_UNAVAILABLE.to_owned());
            }
        };
    run_completion(&resolved, &request).await
}

/// Send the request and sanitize the outcome.
async fn run_completion(resolved: &ResolvedAux, request: &AuxRequest) -> Result<AuxReply, String> {
    let mut wire = NormalizedRequest::new(
        resolved.model.clone(),
        vec![
            serde_json::json!({"role": "system", "content": request.system}),
            serde_json::json!({"role": "user", "content": request.user}),
        ],
    );
    wire.reasoning_effort = resolved.reasoning_effort.clone();
    wire.temperature = Some(request.temperature);
    wire.max_tokens = Some(resolved.max_tokens);
    let outcome = tokio::time::timeout(resolved.timeout, resolved.transport.complete(&wire)).await;
    let class = match outcome {
        Ok(Ok(response)) if response.has_complete_text_finish() => {
            return Ok(AuxReply {
                text: response.text,
                model: Some(resolved.model.clone()),
            });
        }
        Ok(Ok(_)) => "unfinished response".to_owned(),
        Ok(Err(error)) => classify_transport_error(&error).to_owned(),
        Err(_) => format!("timed out after {:.1}s", resolved.timeout.as_secs_f64()),
    };
    // Only the class is logged: the provider's own text can carry a body,
    // an endpoint or an echoed credential.
    eprintln!(
        "hermes-agent dashboard: kanban aux {} failed: {class}",
        request.slot.config_key()
    );
    Err(format!("{LLM_ERROR_PREFIX}: {class}"))
}

/// Fixed classification of a transport failure. Looks at the provider's
/// text only to choose among constant labels; none of it is returned.
fn classify_transport_error(error: &TransportError) -> &'static str {
    match error {
        TransportError::Provider(detail) => {
            let lower = detail.to_ascii_lowercase();
            if lower.contains("affinity") {
                "provider rejected the affinity option"
            } else if lower.contains("401") || lower.contains("403") {
                "authentication failed"
            } else if lower.contains("404") {
                "model or endpoint not found"
            } else if lower.contains("429") {
                "rate limited"
            } else if ["500", "502", "503", "504", "529"]
                .iter()
                .any(|code| lower.contains(code))
            {
                "provider unavailable"
            } else {
                "provider rejected the request"
            }
        }
        TransportError::Transport(_) => "connection failed",
        TransportError::InvalidResponse(_) => "invalid provider response",
    }
}

/// The first JSON object in a model's answer: the whole text (a single
/// code fence stripped) when it is one, else the first balanced `{…}`
/// that parses. A text that is valid JSON but not an object, or has no
/// parseable object, is `None`.
pub fn extract_json_object(raw: &str) -> Option<Map<String, Value>> {
    let text = strip_single_fence(raw.trim());
    if let Ok(whole) = serde_json::from_str::<Value>(text) {
        return match whole {
            Value::Object(map) => Some(map),
            _ => None,
        };
    }
    let mut from = 0;
    while let Some(offset) = text[from..].find('{') {
        let start = from + offset;
        if let Some(end) = balanced_object_end(text, start)
            && let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&text[start..end])
        {
            return Some(map);
        }
        from = start + 1;
    }
    None
}

/// `text` without one leading ```` ```[lang] ```` line and one trailing
/// ```` ``` ````; unchanged unless it starts with a fence.
fn strip_single_fence(text: &str) -> &str {
    let Some(rest) = text.strip_prefix("```") else {
        return text;
    };
    let body = rest.split_once('\n').map_or("", |(_, body)| body);
    body.trim_end().strip_suffix("```").unwrap_or(body).trim()
}

/// Byte index just past the `}` closing the `{` at `start`, honoring
/// string literals and escapes; `None` when it never closes.
fn balanced_object_end(text: &str, start: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (offset, ch) in text[start..].char_indices() {
        if in_string {
            match ch {
                _ if escaped => escaped = false,
                '\\' => escaped = true,
                '"' => in_string = false,
                _ => {}
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(start + offset + ch.len_utf8());
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_llm::{FakeTransport, NormalizedResponse};

    /// Stands in for a credential a provider echoes back in an error.
    const FIXTURE_SECRET: &str = "sk-fixture-0123456789abcdef";
    const FIXTURE_BASE_URL: &str = "https://relay.fixture.invalid/v1";

    fn request(slot: AuxSlot) -> AuxRequest {
        AuxRequest {
            slot,
            system: "You estimate.".to_owned(),
            user: "How long is this card?".to_owned(),
            affinity: "card-7".to_owned(),
            temperature: 0.25,
            max_tokens: 300,
            timeout: Duration::from_secs(5),
        }
    }

    fn resolved(fake: &Arc<FakeTransport>, config: &SlotConfig, req: &AuxRequest) -> ResolvedAux {
        let model = if config.model.is_empty() {
            "main-chat-model".to_owned()
        } else {
            config.model.clone()
        };
        ResolvedAux::new(fake.clone(), model, config, req)
    }

    #[tokio::test]
    async fn aux_slot_shape_and_error_sanitization() {
        let home = tempfile::tempdir().unwrap();
        std::fs::write(
            home.path().join("config.yaml"),
            "auxiliary:\n  kanban_estimator:\n    model: estimator-model\n    max_tokens: 777\n    reasoning_effort: HIGH\n    timeout: 9\n",
        )
        .unwrap();
        let req = request(AuxSlot::Estimator);
        let config = read_slot_config(home.path(), AuxSlot::Estimator);
        assert_eq!(config.model, "estimator-model");
        assert_eq!(config.max_tokens, Some(777));
        assert_eq!(config.timeout_secs, Some(9.0));

        // Request shape: slot model, temperature, configured cap, effort,
        // system + user only, no tools.
        let fake = Arc::new(FakeTransport::new());
        fake.push_response(NormalizedResponse::text("{\"hours\": 3}"));
        let slot = resolved(&fake, &config, &req);
        assert_eq!(slot.timeout, Duration::from_secs(9));
        let reply = run_completion(&slot, &req).await.unwrap();
        assert_eq!(reply.text, "{\"hours\": 3}");
        assert_eq!(reply.model.as_deref(), Some("estimator-model"));
        let seen = fake.requests();
        assert_eq!(seen.len(), 1);
        let sent = &seen[0];
        assert_eq!(sent.model, "estimator-model");
        assert_eq!(sent.temperature, Some(0.25));
        assert_eq!(sent.max_tokens, Some(777));
        assert_eq!(sent.reasoning_effort.as_deref(), Some("high"));
        assert!(sent.tools.is_empty());
        assert_eq!(sent.messages.len(), 2);
        assert_eq!(sent.messages[0]["role"], "system");
        assert_eq!(sent.messages[0]["content"], "You estimate.");
        assert_eq!(sent.messages[1]["role"], "user");
        assert_eq!(sent.messages[1]["content"], "How long is this card?");

        // Without slot config the caller's cap and the main model apply.
        let bare = SlotConfig::default();
        let fake = Arc::new(FakeTransport::new());
        fake.push_response(NormalizedResponse::text("ok"));
        let slot = resolved(&fake, &bare, &req);
        let reply = run_completion(&slot, &req).await.unwrap();
        assert_eq!(reply.model.as_deref(), Some("main-chat-model"));
        assert_eq!(fake.requests()[0].max_tokens, Some(300));
        assert_eq!(fake.requests()[0].reasoning_effort, None);

        // Extraction.
        let plain = extract_json_object("{\"a\": 1}").unwrap();
        assert_eq!(plain["a"], 1);
        let fenced = extract_json_object("```json\n{\"a\": 2}\n```").unwrap();
        assert_eq!(fenced["a"], 2);
        let prose = extract_json_object(
            "Sure! Here you go: {\"a\": \"}\", \"b\": {\"c\": \"q\\\"}\"}} hope it helps",
        )
        .unwrap();
        assert_eq!(prose["a"], "}");
        assert_eq!(prose["b"]["c"], "q\"}");
        assert!(extract_json_object("{\"a\": ").is_none());
        assert!(extract_json_object("no object here").is_none());
        assert!(extract_json_object("[1, 2, 3]").is_none());
        assert!(extract_json_object("42").is_none());

        // Sanitization: nothing the provider echoed reaches the result.
        for error in [
            TransportError::Provider(format!(
                "401 Unauthorized from {FIXTURE_BASE_URL}: invalid key {FIXTURE_SECRET}"
            )),
            TransportError::Transport(format!("connect {FIXTURE_BASE_URL} {FIXTURE_SECRET}")),
            TransportError::InvalidResponse(format!("body {FIXTURE_SECRET}")),
        ] {
            let fake = Arc::new(FakeTransport::new());
            fake.push_error(error);
            let slot = resolved(&fake, &config, &req);
            let failure = run_completion(&slot, &req).await.unwrap_err();
            assert!(failure.starts_with("LLM error: "), "{failure}");
            assert!(!failure.contains(FIXTURE_SECRET), "{failure}");
            assert!(!failure.contains("fixture.invalid"), "{failure}");
        }
        let fake = Arc::new(FakeTransport::new());
        fake.push_error(TransportError::Provider(format!(
            "401 key {FIXTURE_SECRET}"
        )));
        let failure = run_completion(&resolved(&fake, &config, &req), &req)
            .await
            .unwrap_err();
        assert_eq!(failure, "LLM error: authentication failed");
    }

    #[tokio::test]
    async fn aux_provider_failures_have_named_classes() {
        let req = request(AuxSlot::Specifier);
        let config = SlotConfig::default();
        let cases = [
            (
                TransportError::Provider("400 unsupported header x-affinity".to_owned()),
                "LLM error: provider rejected the affinity option",
            ),
            (
                TransportError::Provider("429 slow down".to_owned()),
                "LLM error: rate limited",
            ),
            (
                TransportError::Provider("503 overloaded".to_owned()),
                "LLM error: provider unavailable",
            ),
            (
                TransportError::Provider("400 bad".to_owned()),
                "LLM error: provider rejected the request",
            ),
            (
                TransportError::Transport("reset".to_owned()),
                "LLM error: connection failed",
            ),
        ];
        for (error, expected) in cases {
            let fake = Arc::new(FakeTransport::new());
            fake.push_error(error);
            let failure = run_completion(&resolved(&fake, &config, &req), &req)
                .await
                .unwrap_err();
            assert_eq!(failure, expected);
        }
        // A tool-call answer is not a finished text answer.
        let fake = Arc::new(FakeTransport::new());
        let mut unfinished = NormalizedResponse::text("partial");
        unfinished.finish_reason = Some("length".to_owned());
        fake.push_response(unfinished);
        let failure = run_completion(&resolved(&fake, &config, &req), &req)
            .await
            .unwrap_err();
        assert_eq!(failure, "LLM error: unfinished response");
    }

    #[tokio::test]
    async fn aux_unknown_provider_is_unavailable_and_injection_works() {
        let home = tempfile::tempdir().unwrap();
        std::fs::write(
            home.path().join("config.yaml"),
            "auxiliary:\n  profile_describer:\n    provider: no-such-provider\n",
        )
        .unwrap();
        let failure = complete_aux(home.path(), request(AuxSlot::Describer))
            .await
            .unwrap_err();
        assert_eq!(failure, AUX_UNAVAILABLE);

        let injected: AuxCompleter = Arc::new(|request| {
            Box::pin(async move {
                Ok(AuxReply {
                    text: request.user,
                    model: None,
                })
            })
        });
        let reply = injected(request(AuxSlot::Decomposer)).await.unwrap();
        assert_eq!(reply.text, "How long is this card?");
    }

    #[test]
    fn aux_slot_config_keys_and_timeout_fallback() {
        assert_eq!(AuxSlot::Estimator.config_key(), "kanban_estimator");
        assert_eq!(AuxSlot::Specifier.config_key(), "triage_specifier");
        assert_eq!(AuxSlot::Decomposer.config_key(), "kanban_decomposer");
        assert_eq!(AuxSlot::Describer.config_key(), "profile_describer");
        let req = request(AuxSlot::Estimator);
        let config = SlotConfig {
            timeout_secs: Some(f64::MAX),
            ..SlotConfig::default()
        };
        let slot = ResolvedAux::new(
            Arc::new(FakeTransport::new()),
            "m".to_owned(),
            &config,
            &req,
        );
        assert_eq!(slot.timeout, req.timeout);
    }
}
