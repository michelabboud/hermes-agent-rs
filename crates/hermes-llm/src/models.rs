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

/// Maximum Anthropic `/v1/models` pages fetched per listing
/// (upstream `_ANTHROPIC_MODELS_MAX_PAGES`).
pub const ANTHROPIC_MODELS_MAX_PAGES: usize = 20;

/// Anthropic curated names (upstream
/// `hermes_cli/models_catalog_static.py` `anthropic` row, current
/// generation first), shown when no live list is reachable.
/// Context windows are not asserted here; a live listing carries
/// none either.
pub const ANTHROPIC_CURATED_MODELS: &[&str] = &[
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-fable-5",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
    "claude-sonnet-5",
    "claude-haiku-5-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-opus-4-5-20251101",
    "claude-sonnet-4-5-20250929",
    "claude-opus-4-20250514",
    "claude-sonnet-4-20250514",
    "claude-haiku-4-5-20251001",
];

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

/// One page of a model list: its deduped ids plus the Anthropic
/// pagination cursor (`last_id`) when the page reports more
/// results (`has_more`). OpenAI pages never carry a cursor.
fn parse_model_page(body: &str) -> Result<(Vec<String>, Option<String>), String> {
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
    let cursor = if value.get("has_more").and_then(serde_json::Value::as_bool) == Some(true) {
        value
            .get("last_id")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
    } else {
        None
    };
    Ok((ids, cursor))
}

/// Anthropic models-endpoint URL for one page: the maximum page
/// size (upstream asks `limit=1000`; the endpoint default page
/// would truncate real catalogs) plus the `after_id` cursor on
/// continuation pages.
fn anthropic_page_url(base_url: &str, after_id: Option<&str>) -> String {
    let url = models_url(base_url);
    let separator = if url.contains('?') { '&' } else { '?' };
    match after_id {
        Some(cursor) => format!(
            "{url}{separator}limit=1000&after_id={}",
            percent_encode_query(cursor)
        ),
        None => format!("{url}{separator}limit=1000"),
    }
}

/// Percent-encode a query value: unreserved bytes pass through,
/// everything else becomes `%XX` (uppercase hex).
fn percent_encode_query(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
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

/// Page URL for one live fetch: OpenAI is a single unpaginated
/// list; Anthropic pages by `after_id` cursor.
fn page_url(wire: LiveWire, base_url: &str, after_id: Option<&str>) -> String {
    match wire {
        LiveWire::OpenAi => models_url(base_url),
        LiveWire::Anthropic => anthropic_page_url(base_url, after_id),
    }
}

/// Fold one fetched page into the accumulated ids (deduped, in
/// returned order) and decide the next cursor: Anthropic only,
/// at most [`ANTHROPIC_MODELS_MAX_PAGES`] pages, stopping on a
/// repeated cursor (upstream `_anthropic_next_cursor`).
fn absorb_page(
    wire: LiveWire,
    page: (Vec<String>, Option<String>),
    ids: &mut Vec<String>,
    seen_cursors: &mut Vec<String>,
    fetched_pages: usize,
) -> Option<String> {
    let (page_ids, cursor) = page;
    for id in page_ids {
        if !ids.iter().any(|seen| seen == &id) {
            ids.push(id);
        }
    }
    if wire != LiveWire::Anthropic || fetched_pages >= ANTHROPIC_MODELS_MAX_PAGES {
        return None;
    }
    let cursor = cursor?;
    if seen_cursors.iter().any(|seen| seen == &cursor) {
        return None;
    }
    seen_cursors.push(cursor.clone());
    Some(cursor)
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
    let mut ids: Vec<String> = Vec::new();
    let mut seen_cursors: Vec<String> = Vec::new();
    let mut after_id: Option<String> = None;
    let mut fetched_pages = 0usize;
    loop {
        let mut request = client.get(page_url(wire, base_url, after_id.as_deref()));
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
        fetched_pages += 1;
        after_id = absorb_page(
            wire,
            parse_model_page(&body)?,
            &mut ids,
            &mut seen_cursors,
            fetched_pages,
        );
        if after_id.is_none() {
            break;
        }
    }
    if ids.is_empty() {
        return Err("provider returned no models".to_owned());
    }
    Ok(ids)
}

/// Runs the blocking fetch on a dedicated thread. A
/// `reqwest::blocking` client owns an internal tokio runtime that
/// must be created and dropped outside any ambient tokio runtime
/// context — dropping it inside a runtime task panics
/// (`Cannot drop a runtime in a context where blocking is not
/// allowed`). The dedicated thread makes this safe to call from
/// sync and async contexts alike; it blocks the caller for the
/// fetch duration (bounded by the fetch timeout).
fn fetch_live_ids_blocking(
    wire: LiveWire,
    base_url: &str,
    api_key: &str,
) -> Result<Vec<String>, String> {
    std::thread::scope(|scope| {
        let handle = scope.spawn(|| fetch_live_ids_blocking_on_thread(wire, base_url, api_key));
        match handle.join() {
            Ok(result) => result,
            Err(_) => Err("live model list fetch thread panicked".to_owned()),
        }
    })
}

fn fetch_live_ids_blocking_on_thread(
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
    let mut ids: Vec<String> = Vec::new();
    let mut seen_cursors: Vec<String> = Vec::new();
    let mut after_id: Option<String> = None;
    let mut fetched_pages = 0usize;
    loop {
        let mut request = client.get(page_url(wire, base_url, after_id.as_deref()));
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
        fetched_pages += 1;
        after_id = absorb_page(
            wire,
            parse_model_page(&body)?,
            &mut ids,
            &mut seen_cursors,
            fetched_pages,
        );
        if after_id.is_none() {
            break;
        }
    }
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
/// callers (the TUI slash handler, the CLI `model` command). The
/// live fetch runs on a dedicated thread, so this is safe to call
/// from inside a tokio runtime task as well; it blocks the calling
/// thread for the fetch duration. Async callers should prefer
/// [`list_provider_models`].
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
            [
                "claude-fable-5-2",
                "claude-fable-5-1",
                "claude-fable-5",
                "claude-opus-5-5",
                "claude-opus-5",
                "claude-sonnet-5-5",
                "claude-sonnet-5",
                "claude-haiku-5-5",
                "claude-opus-4-8",
                "claude-opus-4-7",
                "claude-opus-4-6",
                "claude-sonnet-4-6",
                "claude-opus-4-5-20251101",
                "claude-sonnet-4-5-20250929",
                "claude-opus-4-20250514",
                "claude-sonnet-4-20250514",
                "claude-haiku-4-5-20251001",
            ]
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
    fn anthropic_live_listing_paginates_until_cursor_repeats() {
        use std::io::{Read, Write};
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake server");
        let port = listener.local_addr().expect("local addr").port();
        let (tx, rx) = mpsc::channel::<String>();
        std::thread::spawn(move || {
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                let mut buf = [0u8; 4096];
                let mut request = String::new();
                if let Ok(n) = stream.read(&mut buf) {
                    request = String::from_utf8_lossy(&buf[..n]).into_owned();
                }
                let body = if request.contains("after_id=") {
                    // Repeated cursor: the client must stop instead
                    // of looping on this page forever.
                    "{\"data\":[{\"id\":\"claude-c\"}],\"has_more\":true,\"last_id\":\"claude-b\"}"
                } else {
                    "{\"data\":[{\"id\":\"claude-a\"},{\"id\":\"claude-b\"}],\"has_more\":true,\"last_id\":\"claude-b\"}"
                };
                let _ = tx.send(request);
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        let base = format!("http://127.0.0.1:{port}/v1");
        let listing =
            list_provider_models_blocking("anthropic", &base, Some("test-key-value"), "claude-a");
        assert_eq!(listing.source, ModelSource::Live);
        assert_eq!(ids(&listing), ["claude-a", "claude-b", "claude-c"]);
        let first = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("first request");
        assert!(first.starts_with("GET /v1/models?limit=1000"), "{first}");
        let second = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("second request");
        assert!(second.contains("after_id=claude-b"), "{second}");
        assert!(second.contains("limit=1000"), "{second}");
    }

    /// Regression: `list_provider_models_blocking` called from
    /// inside a tokio runtime task must not panic. The reqwest
    /// blocking client's internal runtime cannot be dropped in a
    /// "blocking not allowed" context, so the fetch runs on a
    /// dedicated thread.
    #[tokio::test]
    async fn blocking_listing_inside_runtime_task_does_not_panic() {
        let (base, _rx) = fake_models_server(
            "200 OK",
            "{\"object\":\"list\",\"data\":[{\"id\":\"gpt-live-a\"}]}",
        );
        let listing =
            list_provider_models_blocking("openai", &base, Some("test-key-value"), "gpt-4o");
        assert_eq!(listing.source, ModelSource::Live);
        assert_eq!(ids(&listing), ["gpt-live-a"]);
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
    fn parse_model_page_dedupes_and_skips_garbage() {
        let (parsed, cursor) = parse_model_page(
            "{\"data\":[{\"id\":\"a\"},{\"id\":\"a\"},{\"id\":\"\"},{},{\"id\":\"b\"}]}",
        )
        .expect("parse");
        assert_eq!(parsed, ["a", "b"]);
        assert_eq!(cursor, None);
        let (_, cursor) =
            parse_model_page("{\"data\":[],\"has_more\":true,\"last_id\":\"b\"}").expect("parse");
        assert_eq!(cursor.as_deref(), Some("b"));
        assert!(parse_model_page("not json").is_err());
        assert!(parse_model_page("{\"nope\":[]}").is_err());
    }

    #[tokio::test]
    async fn async_openai_without_key_matches_blocking_path() {
        let listing =
            list_provider_models("openai", "https://api.openai.com/v1", None, "gpt-4o").await;
        assert_eq!(listing.source, ModelSource::Curated);
        assert_eq!(listing.models.len(), OPENAI_CURATED_MODELS.len());
    }
}
