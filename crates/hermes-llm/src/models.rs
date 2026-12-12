//! Live per-provider model listing shared by the TUI `/model`
//! picker, the CLI `hermes model` command, and the dashboard
//! model-options handler.
//!
//! The effective provider lists its real models when a key is
//! configured (OpenAI `GET /v1/models`, Anthropic `GET /v1/models`);
//! every failure falls back fail-soft to the curated built-in list
//! with an honest `(live list unavailable: <reason>)` notice — a
//! live label is never faked. Codex has no public list endpoint, so
//! its built-in names are labelled as such. Any other provider
//! slug gets an honest no-live-catalog subset (the current model).
//! Key values never appear in notices or errors: HTTP failures
//! report the status code only.

use crate::anthropic::ANTHROPIC_VERSION;

/// Timeout for one live model-list request, in seconds.
pub const MODEL_LIST_FETCH_TIMEOUT_SECS: u64 = 10;

/// Built-in OpenAI model names with context windows, shown when no
/// live list is reachable (or its entries' windows are otherwise
/// known). These were the CLI's `KNOWN_MODELS` table; the CLI now
/// aliases this constant so there is exactly one copy.
pub const OPENAI_CURATED_MODELS: &[(&str, usize)] = &[
    ("gpt-4o-mini", 128_000),
    ("gpt-4o", 128_000),
    ("gpt-4-turbo", 128_000),
    ("gpt-4.1-mini", 128_000),
    ("gpt-4.1", 128_000),
    ("gpt-4.1-nano", 1_048_576),
    ("o1-preview", 128_000),
    ("o1-mini", 128_000),
    ("o1", 200_000),
    ("o3-mini", 200_000),
    ("o3", 200_000),
    ("o4-mini", 200_000),
];

/// Current-generation Anthropic names (upstream catalog), shown
/// when no live list is reachable. Context windows are not
/// asserted here; a live listing carries none either.
pub const ANTHROPIC_CURATED_MODELS: &[&str] =
    &["claude-opus-4-8", "claude-sonnet-4-6", "claude-haiku-4-5"];

/// Built-in Codex model names, mirroring upstream Python's
/// `DEFAULT_CODEX_MODELS` offline fallback (slugs the ChatGPT
/// Codex OAuth backend accepts). There is no public list
/// endpoint, so this list is always labelled built-in.
pub const CODEX_CURATED_MODELS: &[&str] = &[
    "gpt-6-sol",
    "gpt-6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
];

/// Where a listing's models came from. The label is user-facing
/// and is printed next to the list by every consumer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSource {
    /// Fetched live from the provider's models endpoint.
    Live,
    /// Built-in curated names (no live list this run).
    Curated,
    /// Provider has no public list endpoint; built-in names only.
    BuiltIn,
}

impl ModelSource {
    pub fn label(self) -> &'static str {
        match self {
            ModelSource::Live => "live",
            ModelSource::Curated => "curated",
            ModelSource::BuiltIn => "built-in",
        }
    }
}

/// One listed model: its wire id plus a context window when the
/// listing source knows one (curated OpenAI entries only; live
/// lists carry no window data here).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListedModel {
    pub id: String,
    pub context_length: Option<usize>,
}

/// The model list for one effective provider, with its source and
/// an optional honest notice (live-failure reason, built-in label,
/// or no-live-catalog statement).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelListing {
    /// Normalized provider slug the listing belongs to.
    pub provider: String,
    pub source: ModelSource,
    pub models: Vec<ListedModel>,
    pub notice: Option<String>,
}

/// Provider slugs whose wires expose a list endpoint this build
/// speaks live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LiveWire {
    OpenAi,
    Anthropic,
}

fn live_wire_for(provider_slug: &str) -> Option<LiveWire> {
    match provider_slug {
        "openai" => Some(LiveWire::OpenAi),
        "anthropic" | "claude" => Some(LiveWire::Anthropic),
        _ => None,
    }
}

/// Models-endpoint URL for a provider base: strip a trailing
/// `/chat/completions` (the OpenAI transport's full endpoint),
/// then append `/models` to a `/v1` base or `/v1/models` otherwise.
fn models_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    let base = trimmed.strip_suffix("/chat/completions").unwrap_or(trimmed);
    if base.ends_with("/v1") {
        format!("{base}/models")
    } else {
        format!("{base}/v1/models")
    }
}

/// Parse an OpenAI- or Anthropic-shaped model list body
/// (`{"data": [{"id": ...}, ...]}`) into deduped ids in returned
/// order. Anything else is an error naming no body content.
fn parse_model_ids(body: &str) -> Result<Vec<String>, String> {
    let value: serde_json::Value =
        serde_json::from_str(body).map_err(|_| "response was not JSON".to_owned())?;
    let entries = value
        .get("data")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| "response had no model list".to_owned())?;
    let mut ids: Vec<String> = Vec::new();
    for entry in entries {
        if let Some(id) = entry.get("id").and_then(serde_json::Value::as_str) {
            let id = id.trim();
            if !id.is_empty() && !ids.iter().any(|seen| seen == id) {
                ids.push(id.to_owned());
            }
        }
    }
    Ok(ids)
}

/// The curated fallback (or built-in/subset listing) for a slug,
/// with its honest notice. `current_model` is the caller's
/// effective bare model name, used only for the subset case.
fn curated_listing(
    provider_slug: &str,
    current_model: &str,
) -> (ModelSource, Vec<ListedModel>, Option<String>) {
    match provider_slug {
        "openai" => (
            ModelSource::Curated,
            OPENAI_CURATED_MODELS
                .iter()
                .map(|(id, window)| ListedModel {
                    id: (*id).to_owned(),
                    context_length: Some(*window),
                })
                .collect(),
            None,
        ),
        "anthropic" | "claude" => (
            ModelSource::Curated,
            ANTHROPIC_CURATED_MODELS
                .iter()
                .map(|id| ListedModel {
                    id: (*id).to_owned(),
                    context_length: None,
                })
                .collect(),
            None,
        ),
        "openai-codex" | "codex" => (
            ModelSource::BuiltIn,
            CODEX_CURATED_MODELS
                .iter()
                .map(|id| ListedModel {
                    id: (*id).to_owned(),
                    context_length: None,
                })
                .collect(),
            Some(
                "Built-in Codex models (no public model-list endpoint). \
                 Type /model <name> for any other Codex model."
                    .to_owned(),
            ),
        ),
        other => {
            let current = current_model.trim();
            let models = if current.is_empty() {
                Vec::new()
            } else {
                vec![ListedModel {
                    id: current.to_owned(),
                    context_length: None,
                }]
            };
            let notice = if current.is_empty() {
                format!(
                    "No live model catalog for provider '{other}' in this build, \
                     and no models are known for it. Type /model <name> to set one."
                )
            } else {
                format!(
                    "No live model catalog for provider '{other}' in this build; \
                     showing the current model only. Type /model <name> for any other."
                )
            };
            (ModelSource::Curated, models, Some(notice))
        }
    }
}

/// Fail-soft assembly: a live failure reason replaces the curated
/// notice with `(live list unavailable: <reason>)`; the curated
/// models are returned unchanged.
fn fallback_listing(provider_slug: &str, current_model: &str, reason: String) -> ModelListing {
    let (source, models, _) = curated_listing(provider_slug, current_model);
    ModelListing {
        provider: provider_slug.to_owned(),
        source,
        models,
        notice: Some(format!("(live list unavailable: {reason})")),
    }
}

async fn fetch_live_ids_async(
    wire: LiveWire,
    base_url: &str,
    api_key: &str,
) -> Result<Vec<String>, String> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(
            MODEL_LIST_FETCH_TIMEOUT_SECS,
        ))
        .build()
        .map_err(|e| format!("client build failed: {e}"))?;
    let mut request = client.get(models_url(base_url));
    request = match wire {
        LiveWire::OpenAi => {
            request.header(reqwest::header::AUTHORIZATION, format!("Bearer {api_key}"))
        }
        LiveWire::Anthropic => request
            .header("x-api-key", api_key)
            .header("anthropic-version", ANTHROPIC_VERSION),
    };
    let response = request
        .send()
        .await
        .map_err(|e| format!("request failed: {e}"))?;
    if !response.status().is_success() {
        return Err(format!("HTTP {}", response.status().as_u16()));
    }
    let body = response
        .text()
        .await
        .map_err(|e| format!("body read failed: {e}"))?;
    let ids = parse_model_ids(&body)?;
    if ids.is_empty() {
        return Err("provider returned no models".to_owned());
    }
    Ok(ids)
}

fn fetch_live_ids_blocking(
    wire: LiveWire,
    base_url: &str,
    api_key: &str,
) -> Result<Vec<String>, String> {
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(
            MODEL_LIST_FETCH_TIMEOUT_SECS,
        ))
        .build()
        .map_err(|e| format!("client build failed: {e}"))?;
    let mut request = client.get(models_url(base_url));
    request = match wire {
        LiveWire::OpenAi => {
            request.header(reqwest::header::AUTHORIZATION, format!("Bearer {api_key}"))
        }
        LiveWire::Anthropic => request
            .header("x-api-key", api_key)
            .header("anthropic-version", ANTHROPIC_VERSION),
    };
    let response = request.send().map_err(|e| format!("request failed: {e}"))?;
    if !response.status().is_success() {
        return Err(format!("HTTP {}", response.status().as_u16()));
    }
    let body = response
        .text()
        .map_err(|e| format!("body read failed: {e}"))?;
    let ids = parse_model_ids(&body)?;
    if ids.is_empty() {
        return Err("provider returned no models".to_owned());
    }
    Ok(ids)
}

/// List models for one provider slug. `base_url`/`api_key` are the
/// caller's already-resolved values for that provider's wire
/// (never printed); `current_model` is the effective bare model
/// name used only by the no-live-catalog subset case. Live-capable
/// slugs with a key try the provider endpoint first and fall back
/// fail-soft to the curated list with an honest notice.
pub async fn list_provider_models(
    provider_slug: &str,
    base_url: &str,
    api_key: Option<&str>,
    current_model: &str,
) -> ModelListing {
    let slug = provider_slug.trim().to_lowercase();
    let Some(wire) = live_wire_for(&slug) else {
        let (source, models, notice) = curated_listing(&slug, current_model);
        return ModelListing {
            provider: slug,
            source,
            models,
            notice,
        };
    };
    let key = api_key.map(str::trim).filter(|k| !k.is_empty());
    let Some(key) = key else {
        return fallback_listing(
            &slug,
            current_model,
            format!("no API key configured for {slug}"),
        );
    };
    match fetch_live_ids_async(wire, base_url, key).await {
        Ok(ids) => ModelListing {
            provider: slug,
            source: ModelSource::Live,
            models: ids
                .into_iter()
                .map(|id| ListedModel {
                    context_length: OPENAI_CURATED_MODELS
                        .iter()
                        .find(|(name, _)| *name == id)
                        .map(|(_, window)| *window),
                    id,
                })
                .collect(),
            notice: None,
        },
        Err(reason) => fallback_listing(&slug, current_model, reason),
    }
}

/// Blocking twin of [`list_provider_models`] for synchronous
/// callers (the TUI slash handler, the CLI `model` command). Call
/// it from a blocking thread, never inside a tokio runtime task.
pub fn list_provider_models_blocking(
    provider_slug: &str,
    base_url: &str,
    api_key: Option<&str>,
    current_model: &str,
) -> ModelListing {
    let slug = provider_slug.trim().to_lowercase();
    let Some(wire) = live_wire_for(&slug) else {
        let (source, models, notice) = curated_listing(&slug, current_model);
        return ModelListing {
            provider: slug,
            source,
            models,
            notice,
        };
    };
    let key = api_key.map(str::trim).filter(|k| !k.is_empty());
    let Some(key) = key else {
        return fallback_listing(
            &slug,
            current_model,
            format!("no API key configured for {slug}"),
        );
    };
    match fetch_live_ids_blocking(wire, base_url, key) {
        Ok(ids) => ModelListing {
            provider: slug,
            source: ModelSource::Live,
            models: ids
                .into_iter()
                .map(|id| ListedModel {
                    context_length: OPENAI_CURATED_MODELS
                        .iter()
                        .find(|(name, _)| *name == id)
                        .map(|(_, window)| *window),
                    id,
                })
                .collect(),
            notice: None,
        },
        Err(reason) => fallback_listing(&slug, current_model, reason),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc;

    /// One-shot fake models endpoint on an ephemeral loopback
    /// port: captures the request head, then replies with the
    /// given status and body. Returns (base_url, request_rx).
    fn fake_models_server(status_line: &str, body: &str) -> (String, mpsc::Receiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake server");
        let port = listener.local_addr().expect("local addr").port();
        let (tx, rx) = mpsc::channel();
        let status_line = status_line.to_owned();
        let body = body.to_owned();
        std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
            let mut buf = [0u8; 4096];
            let mut request = String::new();
            if let Ok(n) = stream.read(&mut buf) {
                request = String::from_utf8_lossy(&buf[..n]).into_owned();
            }
            let _ = tx.send(request);
            let response = format!(
                "HTTP/1.1 {status_line}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        });
        (format!("http://127.0.0.1:{port}/v1"), rx)
    }

    fn ids(listing: &ModelListing) -> Vec<&str> {
        listing.models.iter().map(|m| m.id.as_str()).collect()
    }

    #[test]
    fn openai_without_key_is_curated_with_honest_notice() {
        let listing =
            list_provider_models_blocking("openai", "https://api.openai.com/v1", None, "gpt-4o");
        assert_eq!(listing.provider, "openai");
        assert_eq!(listing.source, ModelSource::Curated);
        assert_eq!(
            ids(&listing),
            [
                "gpt-4o-mini",
                "gpt-4o",
                "gpt-4-turbo",
                "gpt-4.1-mini",
                "gpt-4.1",
                "gpt-4.1-nano",
                "o1-preview",
                "o1-mini",
                "o1",
                "o3-mini",
                "o3",
                "o4-mini"
            ]
        );
        let notice = listing.notice.expect("notice");
        assert!(notice.contains("(live list unavailable:"), "{notice}");
        assert!(
            notice.contains("no API key configured for openai"),
            "{notice}"
        );
        assert_eq!(listing.models[1].context_length, Some(128_000));
    }

    #[test]
    fn anthropic_without_key_is_curated_claude_list() {
        let listing = list_provider_models_blocking(
            "anthropic",
            "https://api.anthropic.com/v1",
            None,
            "claude-sonnet-4-6",
        );
        assert_eq!(listing.source, ModelSource::Curated);
        assert_eq!(
            ids(&listing),
            ["claude-opus-4-8", "claude-sonnet-4-6", "claude-haiku-4-5"]
        );
        assert!(
            listing
                .notice
                .expect("notice")
                .contains("no API key configured for anthropic")
        );
    }

    #[test]
    fn codex_is_built_in_even_with_a_key() {
        let listing = list_provider_models_blocking(
            "openai-codex",
            "https://chatgpt.com/backend-api/codex",
            Some("unused-token"),
            "gpt-5.6-sol",
        );
        assert_eq!(listing.source, ModelSource::BuiltIn);
        assert_eq!(ids(&listing), CODEX_CURATED_MODELS);
        assert!(
            listing
                .notice
                .expect("notice")
                .contains("no public model-list endpoint")
        );
    }

    #[test]
    fn unknown_provider_is_honest_subset_of_current_model() {
        let listing = list_provider_models_blocking("nous", "", None, "hermes-4");
        assert_eq!(listing.provider, "nous");
        assert_eq!(ids(&listing), ["hermes-4"]);
        assert!(
            listing
                .notice
                .expect("notice")
                .contains("No live model catalog for provider 'nous'")
        );
        let empty = list_provider_models_blocking("nous", "", None, "");
        assert!(empty.models.is_empty());
        assert!(
            empty
                .notice
                .expect("notice")
                .contains("no models are known")
        );
    }

    #[test]
    fn openai_live_listing_comes_from_the_endpoint() {
        let (base, rx) = fake_models_server(
            "200 OK",
            "{\"object\":\"list\",\"data\":[{\"id\":\"gpt-live-a\"},{\"id\":\"gpt-live-b\"},{\"id\":\"gpt-4o\"}]}",
        );
        let listing =
            list_provider_models_blocking("openai", &base, Some("test-key-value"), "gpt-4o");
        assert_eq!(listing.source, ModelSource::Live);
        assert_eq!(listing.provider, "openai");
        assert_eq!(ids(&listing), ["gpt-live-a", "gpt-live-b", "gpt-4o"]);
        assert!(listing.notice.is_none());
        let request = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("request captured");
        assert!(request.starts_with("GET /v1/models"), "{request}");
        assert!(
            request
                .to_lowercase()
                .contains("authorization: bearer test-key-value"),
            "{request}"
        );
        // A live id that is also curated keeps its known window.
        assert_eq!(listing.models[2].context_length, Some(128_000));
        assert_eq!(listing.models[0].context_length, None);
    }

    #[test]
    fn anthropic_live_listing_sends_x_api_key() {
        let (base, rx) = fake_models_server(
            "200 OK",
            "{\"data\":[{\"type\":\"model\",\"id\":\"claude-live-1\"}],\"has_more\":false}",
        );
        let listing = list_provider_models_blocking(
            "anthropic",
            &base,
            Some("test-key-value"),
            "claude-sonnet-4-6",
        );
        assert_eq!(listing.source, ModelSource::Live);
        assert_eq!(ids(&listing), ["claude-live-1"]);
        let request = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("request captured");
        assert!(request.starts_with("GET /v1/models"), "{request}");
        assert!(
            request.to_lowercase().contains("x-api-key: test-key-value"),
            "{request}"
        );
        assert!(
            request.to_lowercase().contains("anthropic-version:"),
            "{request}"
        );
    }

    #[test]
    fn live_http_failure_falls_back_to_curated_with_status_only() {
        let (base, _rx) = fake_models_server("500 Internal Server Error", "{\"error\":\"boom\"}");
        let listing =
            list_provider_models_blocking("openai", &base, Some("test-key-value"), "gpt-4o");
        assert_eq!(listing.source, ModelSource::Curated);
        assert_eq!(listing.models.len(), OPENAI_CURATED_MODELS.len());
        let notice = listing.notice.expect("notice");
        assert!(
            notice.contains("(live list unavailable: HTTP 500)"),
            "{notice}"
        );
        assert!(!notice.contains("test-key-value"), "{notice}");
    }

    #[test]
    fn live_connection_failure_falls_back_honestly() {
        // Bind then drop to learn a closed loopback port.
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("local addr").port();
        drop(listener);
        let base = format!("http://127.0.0.1:{port}/v1");
        let listing = list_provider_models_blocking(
            "anthropic",
            &base,
            Some("test-key-value"),
            "claude-sonnet-4-6",
        );
        assert_eq!(listing.source, ModelSource::Curated);
        assert_eq!(ids(&listing), ANTHROPIC_CURATED_MODELS);
        let notice = listing.notice.expect("notice");
        assert!(notice.contains("(live list unavailable:"), "{notice}");
        assert!(!notice.contains("test-key-value"), "{notice}");
    }

    #[test]
    fn models_url_shapes() {
        assert_eq!(
            models_url("https://api.openai.com/v1"),
            "https://api.openai.com/v1/models"
        );
        assert_eq!(
            models_url("https://api.openai.com/v1/"),
            "https://api.openai.com/v1/models"
        );
        assert_eq!(
            models_url("https://gateway.example"),
            "https://gateway.example/v1/models"
        );
        assert_eq!(
            models_url("http://127.0.0.1:9/v1/chat/completions"),
            "http://127.0.0.1:9/v1/models"
        );
    }

    #[test]
    fn parse_model_ids_dedupes_and_skips_garbage() {
        let parsed = parse_model_ids(
            "{\"data\":[{\"id\":\"a\"},{\"id\":\"a\"},{\"id\":\"\"},{},{\"id\":\"b\"}]}",
        )
        .expect("parse");
        assert_eq!(parsed, ["a", "b"]);
        assert!(parse_model_ids("not json").is_err());
        assert!(parse_model_ids("{\"nope\":[]}").is_err());
    }

    #[tokio::test]
    async fn async_openai_without_key_matches_blocking_path() {
        let listing =
            list_provider_models("openai", "https://api.openai.com/v1", None, "gpt-4o").await;
        assert_eq!(listing.source, ModelSource::Curated);
        assert_eq!(listing.models.len(), OPENAI_CURATED_MODELS.len());
    }
}
