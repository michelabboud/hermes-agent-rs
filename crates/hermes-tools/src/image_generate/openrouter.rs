//! OpenRouter (`openrouter`) image generation via chat completions:
//! text prompt plus up to three `image_url` reference parts, output
//! parsed from `choices[].message.images[].image_url.url` (upstream
//! Python `plugins/image_gen/openrouter` `_generate_via_chat`), and
//! via the Dedicated Images API (`POST /images/generations`, see
//! [`image_api`]) for models routed there by surface selection.
//!
//! The tool layer inlines local source files to guarded data URLs
//! under the profile home before dispatch, so references reaching
//! this module are already `http(s)`/`data:` URLs. The default
//! model chain carries a fallback classified exactly like upstream
//! `_generate_via_chat`: an access-gated OpenAI model
//! (`_access_error_hint`), a request timeout, or a billed 200 with
//! no image retries the next chain model; every other failure is
//! final. An explicit model pin is a single-model chain and never
//! falls back. Usage from a billed call is kept on the outcome (and
//! on the empty-result error envelope).

use std::time::Duration;

use hermes_media::MediaError;
use hermes_media::image_gen::{
    ImageGenRequest, ImageGenResult, ImageOutput, decode_b64, resolve_aspect_ratio,
};
use hermes_media::transport::{HttpBody, HttpRequest, auth_header, join_url, validate_base_url};
use serde_json::{Value, json};

use super::{ImageGenToolConfig, ProviderEndpoint};

pub(super) mod image_api;

/// Upstream provider id.
pub(super) const PROVIDER_ID: &str = "openrouter";
/// Default API base (upstream OpenRouter base URL).
pub(super) const DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/v1";
/// Quality-first default model (upstream `DEFAULT_MODEL`).
pub(super) const DEFAULT_MODEL: &str = "openai/gpt-5.4-image-2";
/// Fallback chain model (upstream `_FALLBACK_MODEL`).
const FALLBACK_MODEL: &str = "google/gemini-3-pro-image";
/// Bare default chain; only this chain carries a fallback.
const DEFAULT_CHAIN: [&str; 2] = [DEFAULT_MODEL, FALLBACK_MODEL];
/// Chat reference cap (upstream `_MAX_REFERENCE_IMAGES`).
pub(super) const MAX_REFERENCE_IMAGES: usize = 3;
/// Per-call request budget (upstream `_REQUEST_TIMEOUT`).
pub(super) const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);
/// Display name used in upstream error strings.
const DISPLAY_NAME: &str = "OpenRouter";
/// Model env var named in the access hint (resolved by the
/// registering layer into the endpoint model pin).
const MODEL_ENV_VAR: &str = "OPENROUTER_IMAGE_MODEL";
/// Response JSON cap, mirroring the Meta backend: a base64 image
/// inflates ~4/3 over the image bytes.
const MAX_RESPONSE_BYTES: usize = 50 * 1024 * 1024;
/// Upstream attribution headers (`_ATTRIBUTION_HEADERS` minus
/// `Content-Type`, which the JSON transport supplies).
const ATTRIBUTION_HEADERS: [(&str, &str); 2] = [
    (
        "HTTP-Referer",
        "https://github.com/NousResearch/hermes-agent",
    ),
    ("X-Title", "Hermes Agent"),
];

/// Successful OpenRouter call: the shared result plus billed usage
/// when the provider reported it.
pub(super) struct OpenRouterOutcome {
    pub(super) result: ImageGenResult,
    pub(super) usage: Option<Value>,
    /// Images API success extras (`endpoint`, notes, additional
    /// images, cost) merged into the envelope without overriding
    /// standard keys; `None` on the chat surface.
    pub(super) extra: Option<Value>,
}

/// Failed OpenRouter call, classified for the tool envelope.
pub(super) struct OpenRouterFailure {
    pub(super) message: String,
    pub(super) error_type: &'static str,
    pub(super) model: String,
    pub(super) usage: Option<Value>,
    /// Whether the default chain may continue with the next model.
    retryable: bool,
    /// Upstream HTTP status when the failure came from a response
    /// (Portal entitlement classification, plan 08 F4).
    pub(super) status: Option<u16>,
}

impl OpenRouterFailure {
    fn new(message: String, error_type: &'static str, model: &str, retryable: bool) -> Self {
        Self {
            message,
            error_type,
            model: model.to_string(),
            usage: None,
            retryable,
            status: None,
        }
    }

    fn with_usage(mut self, usage: Option<Value>) -> Self {
        self.usage = usage;
        self
    }

    fn with_status(mut self, status: u16) -> Self {
        self.status = Some(status);
        self
    }
}

/// Upstream model precedence: explicit caller model, then the
/// configured endpoint model (`OPENROUTER_IMAGE_MODEL` env resolved
/// over scoped config by the registering layer), then the bare
/// default chain. Any pin is a single-model chain.
fn resolve_model_chain(explicit: Option<&str>, configured: Option<&str>) -> Vec<String> {
    for candidate in [explicit, configured] {
        if let Some(id) = candidate.map(str::trim).filter(|id| !id.is_empty()) {
            return vec![id.to_string()];
        }
    }
    DEFAULT_CHAIN.iter().map(|m| m.to_string()).collect()
}

/// Semantic aspect ratio -> OpenRouter `image_config.aspect_ratio`.
fn image_aspect_ratio(aspect: &str) -> &'static str {
    match aspect {
        "square" => "1:1",
        "portrait" => "9:16",
        _ => "16:9",
    }
}

/// URLs and data URIs pass through; anything else is dropped
/// (upstream `_to_image_url_part` unreadable -> `None`). Local
/// files never reach this module in the tool path: the handler
/// inlines them under profile confinement before dispatch.
fn to_image_url_part(reference: &str) -> Option<String> {
    let trimmed = reference.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("data:")
    {
        Some(trimmed.to_string())
    } else {
        None
    }
}

/// Generated image URLs from `choices[].message.images[].image_url.url`
/// (upstream `_extract_images`).
fn extract_images(payload: &Value) -> Vec<String> {
    let mut out = Vec::new();
    let Some(choices) = payload.get("choices").and_then(Value::as_array) else {
        return out;
    };
    for choice in choices {
        let Some(images) = choice
            .get("message")
            .and_then(|m| m.get("images"))
            .and_then(Value::as_array)
        else {
            continue;
        };
        for image in images {
            if let Some(url) = image
                .get("image_url")
                .and_then(|u| u.get("url"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|u| !u.is_empty())
            {
                out.push(url.to_string());
            }
        }
    }
    out
}

/// Upstream access hint for a gated OpenAI image model (valid key,
/// but the model needs account enablement). `None` otherwise.
fn access_error_hint(model_id: &str, status: u16, err_msg: &str) -> Option<String> {
    if !model_id.starts_with("openai/") {
        return None;
    }
    let low = err_msg.to_ascii_lowercase();
    let gated = matches!(status, 402..=404)
        || [
            "no endpoints",
            "no allowed",
            "not a valid model",
            "data policy",
        ]
        .iter()
        .any(|needle| low.contains(needle));
    gated.then(|| {
        format!(
            "{DISPLAY_NAME} can't reach image model '{model_id}' ({status}) — enable OpenAI \
             image access in your {DISPLAY_NAME} account, or set \
             {MODEL_ENV_VAR}={FALLBACK_MODEL}."
        )
    })
}

/// Provider error message from a non-2xx body, capped like the
/// upstream extractor; empty when the body carries none.
fn extract_error_message(body: &[u8]) -> String {
    let Ok(value) = serde_json::from_slice::<Value>(body) else {
        return String::new();
    };
    let message = value
        .get("error")
        .and_then(|e| e.get("message"))
        .and_then(Value::as_str)
        .or_else(|| value.get("error").and_then(Value::as_str))
        .or_else(|| value.get("message").and_then(Value::as_str))
        .unwrap_or_default()
        .trim();
    message.chars().take(300).collect()
}

fn billed_usage(payload: &Value) -> Option<Value> {
    payload
        .get("usage")
        .filter(|usage| usage.is_object())
        .cloned()
}

/// Generate or edit one OpenRouter image over the chat surface.
/// Walks the resolved model chain, continuing only on the upstream
/// retryable classifications (access-gated model, timeout, billed
/// 200 with no image) and only while a next model remains.
// The rich OpenRouterFailure crosses this boundary once per
// generation and is consumed immediately by the payload layer;
// boxing it would churn every caller for no runtime gain.
#[allow(clippy::result_large_err)]
pub(super) async fn generate_openrouter(
    config: &ImageGenToolConfig,
    endpoint: &ProviderEndpoint,
    request: &ImageGenRequest,
    knobs: &image_api::ImageApiKnobs,
) -> Result<OpenRouterOutcome, OpenRouterFailure> {
    let chain = resolve_model_chain(request.model.as_deref(), endpoint.model.as_deref());
    let first_model = chain.first().map(String::as_str).unwrap_or(DEFAULT_MODEL);
    let prompt = request.prompt.trim();
    if prompt.is_empty() {
        return Err(OpenRouterFailure::new(
            "image prompt is empty".into(),
            "invalid_argument",
            first_model,
            false,
        ));
    }
    let aspect = resolve_aspect_ratio(request.aspect_ratio.as_deref());
    let base = match validate_base_url(if endpoint.base_url.trim().is_empty() {
        DEFAULT_BASE_URL
    } else {
        endpoint.base_url.trim()
    }) {
        Ok(base) => base,
        Err(error) => {
            let (error_type, message) = super::map_media_error(&error);
            return Err(OpenRouterFailure::new(
                message,
                error_type,
                first_model,
                false,
            ));
        }
    };
    let mut references: Vec<String> = Vec::new();
    if let Some(primary) = &request.image_url {
        references.push(primary.clone());
    }
    references.extend(request.reference_image_urls.iter().cloned());
    let mut headers = auth_header(&endpoint.api_key);
    for (name, value) in ATTRIBUTION_HEADERS {
        headers.push((name.to_string(), value.to_string()));
    }
    let mut content: Vec<Value> = vec![json!({"type": "text", "text": prompt})];
    for reference in references.iter().take(MAX_REFERENCE_IMAGES) {
        if let Some(part) = to_image_url_part(reference) {
            content.push(json!({"type": "image_url", "image_url": {"url": part}}));
        }
    }

    let last_index = chain.len().saturating_sub(1);
    for (index, model_id) in chain.iter().enumerate() {
        // Image API and chat models are not interchangeable: this
        // is routing, not preference (upstream `generate`).
        let surface = image_api::select_surface(
            config,
            model_id,
            &base,
            endpoint.api_key.as_deref(),
            knobs.surface.as_ref(),
        )
        .await;
        let attempt = match surface {
            image_api::Surface::Images => {
                image_api::attempt_image_model(image_api::ImageAttempt {
                    config,
                    base: &base,
                    headers: &headers,
                    model_id,
                    prompt,
                    semantic_aspect: aspect,
                    references: &references,
                    knobs,
                })
                .await
            }
            image_api::Surface::Chat => {
                attempt_chat_model(config, &base, &headers, model_id, aspect, &content).await
            }
        };
        match attempt {
            Ok(outcome) => return Ok(outcome),
            Err(failure) => {
                if failure.retryable && index < last_index {
                    continue;
                }
                return Err(failure);
            }
        }
    }
    // Unreachable: the chain always holds at least one model and
    // the final iteration returns either outcome or failure above.
    Err(OpenRouterFailure::new(
        format!("{DISPLAY_NAME} image generation failed after trying all candidate models."),
        "api_error",
        chain.last().map(String::as_str).unwrap_or(DEFAULT_MODEL),
        false,
    ))
}

/// Nous Portal image generation through the chat surface (plan
/// 08 F4): the resolved Nous OpenAI-compatible runtime speaks the
/// same chat-completions image shape, but Portal routing is
/// single-model and final — an explicit Portal model NEVER falls
/// back to another model or backend. The endpoint carries the
/// resolved Portal base and Nous bearer (resolved by the
/// registering layer, gated to that exact origin by the payload
/// layer). HTTP 401/403 answers are named managed-entitlement
/// refusals; every other failure keeps its chat classification
/// with Portal naming. No OpenRouter attribution headers travel
/// to the Portal runtime.
#[allow(clippy::result_large_err)]
pub(super) async fn generate_portal_chat(
    config: &ImageGenToolConfig,
    endpoint: &ProviderEndpoint,
    request: &ImageGenRequest,
) -> Result<OpenRouterOutcome, OpenRouterFailure> {
    let model = [request.model.as_deref(), endpoint.model.as_deref()]
        .into_iter()
        .flatten()
        .map(str::trim)
        .find(|id| !id.is_empty())
        .map(str::to_string);
    let Some(model_id) = model else {
        return Err(OpenRouterFailure::new(
            "Nous Portal image model is not configured (set NOUS_IMAGE_MODEL or image_gen.nous.model).".into(),
            "invalid_argument",
            "",
            false,
        ));
    };
    let prompt = request.prompt.trim();
    if prompt.is_empty() {
        return Err(OpenRouterFailure::new(
            "image prompt is empty".into(),
            "invalid_argument",
            &model_id,
            false,
        ));
    }
    let aspect = resolve_aspect_ratio(request.aspect_ratio.as_deref());
    let base = match validate_base_url(endpoint.base_url.trim()) {
        Ok(base) => base,
        Err(error) => {
            let (error_type, message) = super::map_media_error(&error);
            return Err(OpenRouterFailure::new(
                message, error_type, &model_id, false,
            ));
        }
    };
    let headers = auth_header(&endpoint.api_key);
    let mut content: Vec<Value> = vec![json!({"type": "text", "text": prompt})];
    let mut references: Vec<String> = Vec::new();
    if let Some(primary) = &request.image_url {
        references.push(primary.clone());
    }
    references.extend(request.reference_image_urls.iter().cloned());
    for reference in references.iter().take(MAX_REFERENCE_IMAGES) {
        if let Some(part) = to_image_url_part(reference) {
            content.push(json!({"type": "image_url", "image_url": {"url": part}}));
        }
    }
    match attempt_chat_model(config, &base, &headers, &model_id, aspect, &content).await {
        Ok(mut outcome) => {
            outcome.result.provider = "nous".to_string();
            Ok(outcome)
        }
        Err(failure) => {
            if matches!(failure.status, Some(401 | 403)) {
                // Entitlement failure: name it, drop any upstream
                // body text, never retry another backend.
                return Err(OpenRouterFailure::new(
                    format!(
                        "Nous Portal refused image model '{model_id}': the Nous managed entitlement does not cover this call."
                    ),
                    "nous_entitlement_required",
                    &model_id,
                    false,
                )
                .with_usage(failure.usage)
                .with_status(failure.status.unwrap_or_default()));
            }
            let message = if failure.error_type == "model_access" {
                format!(
                    "Nous Portal can't reach image model '{}': the Nous managed entitlement does not cover it.",
                    failure.model
                )
            } else {
                failure.message.replace(DISPLAY_NAME, "Nous Portal")
            };
            let mut renamed =
                OpenRouterFailure::new(message, failure.error_type, &failure.model, false);
            renamed.usage = failure.usage;
            renamed.status = failure.status;
            Err(renamed)
        }
    }
}

/// One `/chat/completions` attempt for one chain model.
// Consumed immediately by generate_openrouter (see its allow).
#[allow(clippy::result_large_err)]
async fn attempt_chat_model(
    config: &ImageGenToolConfig,
    base: &str,
    headers: &[(String, String)],
    model_id: &str,
    aspect: &str,
    content: &[Value],
) -> Result<OpenRouterOutcome, OpenRouterFailure> {
    let http_req = HttpRequest {
        method: "POST".into(),
        url: join_url(base, "/chat/completions"),
        headers: headers.to_vec(),
        body: HttpBody::Json(json!({
            "model": model_id,
            "modalities": ["image", "text"],
            "messages": [{"role": "user", "content": content}],
            "image_config": {"aspect_ratio": image_aspect_ratio(aspect)},
        })),
    };
    let resp = match tokio::time::timeout(
        REQUEST_TIMEOUT,
        config
            .transport
            .execute_limited(&http_req, MAX_RESPONSE_BYTES),
    )
    .await
    {
        Ok(Ok(resp)) => resp,
        Ok(Err(error)) => {
            let (error_type, message) = super::map_media_error(&error);
            return Err(OpenRouterFailure::new(message, error_type, model_id, false));
        }
        Err(_) => {
            return Err(OpenRouterFailure::new(
                format!(
                    "OpenRouter chat request did not finish within {} seconds",
                    REQUEST_TIMEOUT.as_secs()
                ),
                "timeout",
                model_id,
                true,
            ));
        }
    };
    if !(200..300).contains(&resp.status) {
        let upstream = extract_error_message(&resp.body);
        if let Some(hint) = access_error_hint(model_id, resp.status, &upstream) {
            return Err(OpenRouterFailure::new(hint, "model_access", model_id, true)
                .with_status(resp.status));
        }
        let message = if upstream.is_empty() {
            MediaError::HttpStatus {
                provider: PROVIDER_ID.to_string(),
                status: resp.status,
            }
            .to_string()
        } else {
            upstream
        };
        return Err(
            OpenRouterFailure::new(message, "api_error", model_id, false).with_status(resp.status),
        );
    }
    let value: Value = match serde_json::from_slice(&resp.body) {
        Ok(value) => value,
        Err(error) => {
            let message =
                MediaError::invalid_response(PROVIDER_ID, format!("not JSON: {error}")).to_string();
            return Err(OpenRouterFailure::new(
                message,
                "invalid_response",
                model_id,
                false,
            ));
        }
    };
    // The provider billed these tokens on HTTP 200 whether or not
    // an image came back: keep the usage on every outcome below.
    let usage = billed_usage(&value);
    let images = extract_images(&value);
    let Some(first) = images.first() else {
        return Err(OpenRouterFailure::new(
            format!(
                "{DISPLAY_NAME} returned no image. Ensure the model '{model_id}' supports image output."
            ),
            "empty_response",
            model_id,
            true,
        )
        .with_usage(usage));
    };
    let image = if let Some(data_url) = first.strip_prefix("data:") {
        let Some((_, b64)) = data_url.split_once(',') else {
            return Err(OpenRouterFailure::new(
                "Could not save generated image: malformed data URL".into(),
                "io_error",
                model_id,
                false,
            )
            .with_usage(usage));
        };
        match decode_b64(PROVIDER_ID, b64) {
            Ok(bytes) => ImageOutput::Bytes(bytes),
            Err(error) => {
                return Err(OpenRouterFailure::new(
                    format!("Could not save generated image: {error}"),
                    "io_error",
                    model_id,
                    false,
                )
                .with_usage(usage));
            }
        }
    } else {
        ImageOutput::Url(first.clone())
    };
    Ok(OpenRouterOutcome {
        result: ImageGenResult {
            image,
            model: model_id.to_string(),
            provider: PROVIDER_ID.to_string(),
            aspect_ratio: aspect.to_string(),
            upscaled: false,
            revised_prompt: None,
            size: None,
            quality: None,
        },
        usage,
        extra: None,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, VecDeque};
    use std::path::Path;
    use std::sync::{Arc, Mutex as StdMutex};
    use std::time::Duration;

    use hermes_media::MediaError;
    use hermes_media::transport::{
        HttpBody, HttpRequest, HttpResponse, HttpTransport, PinnedResolutions,
    };
    use serde_json::{Value, json};

    use crate::image_generate::xai::XaiStorageConfig;
    use crate::image_generate::{
        ImageGenToolConfig, ProviderEndpoint, encode_base64, image_generate_handler,
    };

    struct ScriptedTransport {
        responses: StdMutex<VecDeque<HttpResponse>>,
        requests: Arc<StdMutex<Vec<HttpRequest>>>,
    }

    impl ScriptedTransport {
        fn new(responses: Vec<HttpResponse>) -> Arc<Self> {
            Arc::new(Self {
                responses: StdMutex::new(responses.into()),
                requests: Arc::new(StdMutex::new(Vec::new())),
            })
        }

        fn captured(&self) -> Vec<HttpRequest> {
            self.requests
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
        }
    }

    #[async_trait::async_trait]
    impl HttpTransport for ScriptedTransport {
        async fn execute_pinned(
            &self,
            req: &HttpRequest,
            _resolutions: PinnedResolutions,
        ) -> hermes_media::Result<HttpResponse> {
            self.execute(req).await
        }

        async fn execute(&self, req: &HttpRequest) -> hermes_media::Result<HttpResponse> {
            self.requests
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(req.clone());
            self.responses
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop_front()
                .ok_or_else(|| MediaError::Transport {
                    provider: "scripted".into(),
                    detail: "no queued response".into(),
                })
        }
    }

    fn json_resp(status: u16, value: Value) -> HttpResponse {
        HttpResponse {
            status,
            headers: vec![("content-type".into(), "application/json".into())],
            body: serde_json::to_vec(&value).unwrap_or_default(),
        }
    }

    fn bytes_resp(status: u16, body: Vec<u8>) -> HttpResponse {
        HttpResponse {
            status,
            headers: vec![("content-type".into(), "image/png".into())],
            body,
        }
    }

    fn png_bytes(tag: &str) -> Vec<u8> {
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.extend_from_slice(tag.as_bytes());
        bytes
    }

    fn public_resolver() -> Arc<crate::url_guard::DnsResolver> {
        Arc::new(|_host: String| {
            Box::pin(async move { Ok(vec!["93.184.216.34".parse().unwrap()]) })
        })
    }

    fn openrouter_config(
        transport: Arc<ScriptedTransport>,
        profile: &Path,
        model: Option<&str>,
    ) -> ImageGenToolConfig {
        let mut providers = HashMap::new();
        providers.insert(
            "openrouter".to_string(),
            ProviderEndpoint {
                api_key: Some("or-test-key".into()),
                base_url: "https://openrouter.test/api/v1".into(),
                model: model.map(str::to_string),
            },
        );
        ImageGenToolConfig {
            providers,
            default_provider: Some("openrouter".into()),
            transport,
            cache_dir: profile.join("cache"),
            profile_home: profile.to_path_buf(),
            poll_interval: Duration::ZERO,
            max_polls: 5,
            dns_resolver: Some(public_resolver()),
            nous: None,
            xai_storage: XaiStorageConfig::default(),
        }
    }

    fn header_value<'a>(req: &'a HttpRequest, name: &str) -> Option<&'a str> {
        req.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    fn chat_image_resp(url: &str, usage: Value) -> HttpResponse {
        json_resp(
            200,
            json!({
                "choices": [{
                    "message": {
                        "images": [{"image_url": {"url": url}}]
                    }
                }],
                "usage": usage,
            }),
        )
    }

    #[tokio::test]
    async fn openrouter_chat_images_include_guarded_refs() {
        let dir = tempfile::tempdir().unwrap();
        let mut ref_paths = Vec::new();
        for tag in ["REFZERO", "REFONE", "REFTWO", "REFTHREE"] {
            let path = dir.path().join(format!("{tag}.png"));
            std::fs::write(&path, png_bytes(tag)).unwrap();
            ref_paths.push(path.to_string_lossy().into_owned());
        }
        let out_bytes = png_bytes("OUTIMAGE");
        let usage = json!({"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8});
        let data_url = format!("data:image/png;base64,{}", encode_base64(&out_bytes));
        let fake = ScriptedTransport::new(vec![chat_image_resp(&data_url, usage.clone())]);
        let cfg = openrouter_config(fake.clone(), dir.path(), None);
        let out = image_generate_handler(cfg)(json!({
            "prompt": "edit these",
            "aspect_ratio": "square",
            "image_url": ref_paths[0],
            "reference_image_urls": [ref_paths[1], ref_paths[2], ref_paths[3]],
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["provider"], "openrouter");
        assert_eq!(out["model"], "openai/gpt-5.4-image-2");
        assert_eq!(out["modality"], "image");
        assert_eq!(out["usage"], usage, "{out}");
        let image_path = Path::new(out["image"].as_str().expect("image path"));
        assert!(image_path.starts_with(dir.path().join("cache")), "{out}");
        assert_eq!(std::fs::read(image_path).unwrap(), out_bytes);
        assert!(!out.to_string().contains("or-test-key"), "{out}");

        let captured = fake.captured();
        assert_eq!(captured.len(), 1, "{captured:?}");
        let req = &captured[0];
        assert_eq!(req.method, "POST");
        assert_eq!(req.url, "https://openrouter.test/api/v1/chat/completions");
        assert_eq!(
            header_value(req, "authorization"),
            Some("Bearer or-test-key")
        );
        assert_eq!(
            header_value(req, "HTTP-Referer"),
            Some("https://github.com/NousResearch/hermes-agent")
        );
        assert_eq!(header_value(req, "X-Title"), Some("Hermes Agent"));
        match &req.body {
            HttpBody::Json(body) => {
                assert_eq!(body["model"], "openai/gpt-5.4-image-2");
                assert_eq!(body["modalities"], json!(["image", "text"]));
                assert_eq!(body["image_config"]["aspect_ratio"], "1:1");
                let content = body["messages"][0]["content"].as_array().unwrap();
                assert_eq!(content[0], json!({"type": "text", "text": "edit these"}));
                assert_eq!(
                    content.len(),
                    4,
                    "text plus exactly three refs: {content:?}"
                );
                for (part, tag) in content[1..].iter().zip(["REFZERO", "REFONE", "REFTWO"]) {
                    assert_eq!(part["type"], "image_url");
                    let url = part["image_url"]["url"].as_str().unwrap();
                    assert_eq!(
                        url,
                        format!("data:image/png;base64,{}", encode_base64(&png_bytes(tag)))
                    );
                }
                assert!(
                    !body
                        .to_string()
                        .contains(&encode_base64(&png_bytes("REFTHREE"))),
                    "fourth ref must be clamped away: {body}"
                );
            }
            other => panic!("expected JSON body, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn openrouter_chat_explicit_model_never_falls_back() {
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![json_resp(
            403,
            json!({"error": {"message": "image access denied for this account"}}),
        )]);
        let cfg = openrouter_config(fake.clone(), dir.path(), Some("openai/gpt-5.4-image-2"));
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "model_access", "{out}");
        assert_eq!(out["model"], "openai/gpt-5.4-image-2", "{out}");
        assert!(
            out["error"]
                .as_str()
                .unwrap()
                .contains("can't reach image model 'openai/gpt-5.4-image-2' (403)"),
            "{out}"
        );
        let captured = fake.captured();
        assert_eq!(captured.len(), 1, "a pinned model must never fall back");
        match &captured[0].body {
            HttpBody::Json(body) => assert_eq!(body["model"], "openai/gpt-5.4-image-2"),
            other => panic!("expected JSON body, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn openrouter_chat_default_chain_falls_back_on_access_denial() {
        let dir = tempfile::tempdir().unwrap();
        let downloaded = png_bytes("FALLBACKOUT");
        let fake = ScriptedTransport::new(vec![
            json_resp(
                403,
                json!({"error": {"message": "image access denied for this account"}}),
            ),
            chat_image_resp(
                "https://cdn.example.test/fallback.png",
                json!({"total_tokens": 4}),
            ),
            bytes_resp(200, downloaded.clone()),
        ]);
        let cfg = openrouter_config(fake.clone(), dir.path(), None);
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["model"], "google/gemini-3-pro-image", "{out}");
        let image_path = Path::new(out["image"].as_str().expect("image path"));
        assert_eq!(std::fs::read(image_path).unwrap(), downloaded);
        let captured = fake.captured();
        assert_eq!(captured.len(), 3, "{captured:?}");
        match &captured[1].body {
            HttpBody::Json(body) => assert_eq!(body["model"], "google/gemini-3-pro-image"),
            other => panic!("expected JSON body, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn openrouter_chat_empty_result_keeps_usage() {
        let dir = tempfile::tempdir().unwrap();
        let usage = json!({"total_tokens": 9, "cost": 0.01});
        let fake = ScriptedTransport::new(vec![json_resp(
            200,
            json!({
                "choices": [{"message": {"content": "text only, no image"}}],
                "usage": usage,
            }),
        )]);
        let cfg = openrouter_config(fake.clone(), dir.path(), Some("google/gemini-3-pro-image"));
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "empty_response", "{out}");
        assert_eq!(out["model"], "google/gemini-3-pro-image", "{out}");
        assert_eq!(out["usage"], usage, "billed usage must be kept: {out}");
        assert!(
            out["error"].as_str().unwrap().contains("returned no image"),
            "{out}"
        );
        assert_eq!(fake.captured().len(), 1);
    }

    #[tokio::test]
    async fn openrouter_chat_non_gated_http_error_does_not_fall_back() {
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![json_resp(
            500,
            json!({"error": {"message": "upstream exploded"}}),
        )]);
        let cfg = openrouter_config(fake.clone(), dir.path(), None);
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "api_error", "{out}");
        assert_eq!(fake.captured().len(), 1, "500 is not a chat fallback class");
    }
}
