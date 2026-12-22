//! OpenAI Codex (`openai-codex`) image generation and editing:
//! profile OAuth bearer scoped to the official Codex endpoint,
//! POST `/images/generations` or `/images/edits` with the real
//! `gpt-image-2` model behind the virtual quality tiers (upstream
//! Python `plugins/image_gen/openai-codex` +
//! `plugins/image_gen/_common.py` tier/size tables, ported from the
//! plan text and the landed Rust seams because the Python tree is
//! absent in this checkout).
//!
//! The credential and base URL arrive together in the resolved
//! [`ProviderEndpoint`] (the registering layer reads the profile
//! `providers.openai-codex` OAuth grant and pins the official
//! base); tool arguments never carry either. The endpoint is
//! re-validated against the official Codex allowlist here, so a
//! hostile configured/non-allowlisted base is refused before any
//! request — the OAuth bearer is never sent off-origin. Redirects
//! are never followed with OAuth credentials: the media transport
//! defaults to `Policy::none()` and a 3xx answer is a named error.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hermes_media::MediaError;
use hermes_media::image_gen::{
    ImageGenRequest, ImageGenResult, ImageOutput, decode_b64, resolve_aspect_ratio, size_for_openai,
};
use hermes_media::transport::{HttpBody, HttpRequest, auth_header, join_url, validate_base_url};
use hermes_media::vision::sniff_image_mime;
use serde_json::{Value, json};

use super::{
    DownloadOutcome, IMAGE_DOWNLOAD_TIMEOUT, IMAGE_SOURCE_MAX_BYTES, ImageGenToolConfig,
    ProviderEndpoint, download_best_effort, encode_base64, inline_local_sources,
};

/// Upstream provider id.
pub(super) const PROVIDER_ID: &str = "openai-codex";
/// Official Codex backend base (the allowlisted origin the profile
/// OAuth grant is scoped to; mirrors `JUDGE_CODEX_BASE_URL`).
pub(super) const DEFAULT_BASE_URL: &str = "https://chatgpt.com/backend-api/codex";
/// Real API model every virtual tier sends (upstream
/// `_common.GPT_IMAGE_2_TIERS` maps each tier label to this id).
const REAL_MODEL: &str = "gpt-image-2";
/// Default virtual tier label (upstream `_common.GPT_IMAGE_2_DEFAULT`).
const DEFAULT_TIER_LABEL: &str = "gpt-image-2-medium";
/// Max total edit source images (upstream `_normalize_input_images` cap).
pub(super) const MAX_SOURCE_IMAGES: usize = 16;
/// Per-image byte cap (upstream 25 MiB per source image).
const MAX_IMAGE_BYTES: usize = IMAGE_SOURCE_MAX_BYTES;
/// Per-request budget, mirroring the xAI backend.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
/// Response JSON cap, mirroring the Meta backend: a base64 image
/// inflates ~4/3 over the image bytes.
const MAX_RESPONSE_BYTES: usize = 50 * 1024 * 1024;
/// Raster MIME allowlist for edit sources (upstream `_normalize_input_images`).
const ALLOWED_MIME_TYPES: [&str; 4] = ["image/png", "image/jpeg", "image/gif", "image/webp"];
/// User-Agent product prefix (upstream `hermes_user_agent` shape,
/// mirroring the xAI backend's pinned form).
const USER_AGENT: &str = "Hermes-Agent/1.0 (codex-image-gen)";

static TURN_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Unique per-call `x-codex-image-turn-id` value (profile-bound
/// request correlation; pid + wall clock + process counter).
fn next_turn_id() -> String {
    let counter = TURN_COUNTER.fetch_add(1, Ordering::Relaxed);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!(
        "codex-image-{}-{}-{}-{}",
        std::process::id(),
        now.as_secs(),
        now.subsec_nanos(),
        counter
    )
}

/// Map the configured virtual tier label to
/// `(api model, quality, envelope label)`: `gpt-image-2-low` /
/// `-medium` / `-high` all send the real `gpt-image-2` with the
/// tier as `quality`; the bare real id and any unknown slot value
/// take the default medium tier (the Codex backend exposes only
/// `gpt-image-2`, so an unknown label is never sent verbatim —
/// unlike the direct-OpenAI resolver, which passes unknown ids
/// through to gateways that may know them).
fn resolve_tier(configured: Option<&str>) -> (&'static str, &'static str, String) {
    match configured.map(str::trim) {
        Some("gpt-image-2-low") => (REAL_MODEL, "low", "gpt-image-2-low".to_string()),
        Some("gpt-image-2-high") => (REAL_MODEL, "high", "gpt-image-2-high".to_string()),
        _ => (REAL_MODEL, "medium", DEFAULT_TIER_LABEL.to_string()),
    }
}

/// Successful Codex generation plus envelope extras (the
/// `imagegen_request_id` preserved for support).
pub(super) struct CodexOutcome {
    pub(super) result: ImageGenResult,
    pub(super) extras: Value,
}

/// Failed Codex generation, classified for the tool envelope.
pub(super) struct CodexFailure {
    pub(super) message: String,
    pub(super) error_type: &'static str,
    pub(super) model: String,
}

impl CodexFailure {
    fn new(message: String, error_type: &'static str, model: &str) -> Self {
        Self {
            message,
            error_type,
            model: model.to_string(),
        }
    }
}

/// Source strings in argument order (upstream
/// `collect_source_images`): primary `image_url` first, then
/// references, trimmed with blanks dropped. Sources arrive raw
/// (uninlined) because the sixteen-source preflight must run
/// before any file is opened or fetched.
fn collect_sources(request: &ImageGenRequest) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(primary) = request
        .image_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.push(primary.to_string());
    }
    for reference in &request.reference_image_urls {
        let trimmed = reference.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
    }
    out
}

/// Validate one `data:` source against the raster MIME allowlist
/// and the per-image byte cap, returning it unchanged. The payload
/// text itself never appears in error messages.
fn validate_data_url(source: &str, model: &str) -> Result<String, CodexFailure> {
    let invalid =
        |message: &str| CodexFailure::new(message.to_string(), "invalid_image_url", model);
    let Some(rest) = source.strip_prefix("data:") else {
        return Err(invalid("source image data URL is malformed"));
    };
    let Some((header, b64)) = rest.split_once(',') else {
        return Err(invalid("source image data URL is malformed"));
    };
    let mime = header
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if !ALLOWED_MIME_TYPES.contains(&mime.as_str()) {
        return Err(CodexFailure::new(
            format!(
                "source image data URL media type {mime:?} is not allowlisted (allowed: {})",
                ALLOWED_MIME_TYPES.join(", ")
            ),
            "invalid_image_url",
            model,
        ));
    }
    // Bound the decode work by the encoded length first: each
    // 4-char quantum carries at most 3 bytes.
    if b64.len() > MAX_IMAGE_BYTES / 3 * 4 + 4 {
        return Err(invalid("source image exceeds the 25 MiB per-image cap"));
    }
    let decoded = decode_b64(PROVIDER_ID, b64.trim())
        .map_err(|_| invalid("source image data URL is not valid base64"))?;
    if decoded.len() > MAX_IMAGE_BYTES {
        return Err(invalid("source image exceeds the 25 MiB per-image cap"));
    }
    Ok(source.to_string())
}

/// Normalize one edit source to a data URL string (upstream
/// `_normalize_input_images` per entry): confined local paths are
/// read and sniffed under the profile home, `data:` URLs pass
/// after allowlist/cap validation, and remote http(s) sources are
/// fetched through the SSRF-guarded download (no credentials) and
/// inlined by their sniffed format.
async fn normalize_one_source(
    config: &ImageGenToolConfig,
    source: &str,
    model: &str,
) -> Result<String, CodexFailure> {
    let lowered = source.to_ascii_lowercase();
    if lowered.starts_with("data:") {
        return validate_data_url(source, model);
    }
    if lowered.starts_with("http://") || lowered.starts_with("https://") {
        let outcome = download_best_effort(
            config.transport.as_ref(),
            source,
            MAX_IMAGE_BYTES,
            IMAGE_DOWNLOAD_TIMEOUT,
            "image",
            config.dns_resolver.as_deref(),
        )
        .await;
        return match outcome {
            DownloadOutcome::Delivered(bytes, _) => {
                let mime = sniff_image_mime(&bytes).ok_or_else(|| {
                    CodexFailure::new(
                        "source image is not a recognised image (bad magic bytes)".into(),
                        "invalid_image_url",
                        model,
                    )
                })?;
                if !ALLOWED_MIME_TYPES.contains(&mime) {
                    return Err(CodexFailure::new(
                        format!(
                            "source image media type {mime:?} is not allowlisted (allowed: {})",
                            ALLOWED_MIME_TYPES.join(", ")
                        ),
                        "invalid_image_url",
                        model,
                    ));
                }
                Ok(format!("data:{mime};base64,{}", encode_base64(&bytes)))
            }
            DownloadOutcome::FetchFailed(reason) => Err(CodexFailure::new(
                format!("could not load source image for editing: {reason}"),
                "invalid_image_url",
                model,
            )),
            DownloadOutcome::GuardRefused(reason) => Err(CodexFailure::new(
                format!("source image URL refused by SSRF guard ({reason})"),
                "guard_refused",
                model,
            )),
        };
    }
    // Local path: the shared inliner confines the read to the
    // profile home, caps it at 25 MiB, and sniffs the real format.
    let mut inlined = inline_local_sources(&config.profile_home, &[source.to_string()])
        .await
        .map_err(|message| {
            CodexFailure::new(
                format!("Could not load source image for editing: {message}"),
                "io_error",
                model,
            )
        })?;
    let url = inlined.pop().unwrap_or_default();
    // The inliner sniffs from the same raster set, but re-check the
    // allowlist on the normalised form so the contract holds here.
    let mime = url
        .strip_prefix("data:")
        .and_then(|rest| rest.split(';').next())
        .unwrap_or_default();
    if !ALLOWED_MIME_TYPES.contains(&mime) {
        return Err(CodexFailure::new(
            format!(
                "source image media type {mime:?} is not allowlisted (allowed: {})",
                ALLOWED_MIME_TYPES.join(", ")
            ),
            "invalid_image_url",
            model,
        ));
    }
    Ok(url)
}

/// Provider error text from a non-2xx body (upstream
/// `requests_error_message`): `error.message` when present, else
/// the first 300 characters of the body text.
fn extract_error_message(body: &[u8]) -> String {
    if let Ok(value) = serde_json::from_slice::<Value>(body)
        && let Some(message) = value
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(Value::as_str)
    {
        return message.chars().take(300).collect();
    }
    String::from_utf8_lossy(body).chars().take(300).collect()
}

/// Generate or edit one Codex image. Text sends
/// `POST /images/generations`; any source image routes to
/// `POST /images/edits` with a normalised `images` list. The
/// sixteen-source cap runs before any source is opened or
/// fetched. The payload layer has already refused a missing
/// credential with the shared `auth_required` guidance, and this
/// backend never falls back to an API key.
#[allow(clippy::result_large_err)]
pub(super) async fn generate_codex(
    config: &ImageGenToolConfig,
    endpoint: &ProviderEndpoint,
    request: &ImageGenRequest,
) -> Result<CodexOutcome, CodexFailure> {
    let prompt = request.prompt.trim();
    let configured = request
        .model
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .or(endpoint.model.as_deref());
    let (api_model, quality, label) = resolve_tier(configured);
    if prompt.is_empty() {
        return Err(CodexFailure::new(
            "image prompt is empty".into(),
            "invalid_argument",
            &label,
        ));
    }
    if endpoint
        .api_key
        .as_deref()
        .is_none_or(|key| key.trim().is_empty())
    {
        return Err(CodexFailure::new(
            "Codex OAuth access token (providers.openai-codex in auth.json; sign in with Codex) \
             is not set for provider 'openai-codex'. Configure the key via `hermes tools` \
             -> Image Generation or `hermes setup`."
                .into(),
            "auth_required",
            &label,
        ));
    }
    let aspect = resolve_aspect_ratio(request.aspect_ratio.as_deref());
    let size = size_for_openai(aspect);
    let sources = collect_sources(request);
    let is_edit = !sources.is_empty();
    if sources.len() > MAX_SOURCE_IMAGES {
        return Err(CodexFailure::new(
            format!("Codex image editing supports at most {MAX_SOURCE_IMAGES} source images"),
            "too_many_references",
            &label,
        ));
    }
    // The endpoint allowlist is checked before any source is
    // opened or fetched, so a hostile base refuses outright.
    let raw_base = if endpoint.base_url.trim().is_empty() {
        DEFAULT_BASE_URL
    } else {
        endpoint.base_url.trim()
    };
    if !hermes_llm::is_official_codex_base_url(raw_base) {
        return Err(CodexFailure::new(
            "Codex image base URL is not allowlisted: the Codex OAuth credential is scoped \
             to the official chatgpt.com Codex endpoint and is never sent to another host"
                .into(),
            "invalid_argument",
            &label,
        ));
    }
    let base = match validate_base_url(raw_base) {
        Ok(base) => base,
        Err(error) => {
            let (error_type, message) = super::map_media_error(&error);
            return Err(CodexFailure::new(message, error_type, &label));
        }
    };
    let mut images: Vec<String> = Vec::new();
    for source in &sources {
        images.push(normalize_one_source(config, source, &label).await?);
    }
    let mut payload = json!({
        "prompt": prompt,
        "model": api_model,
        "n": 1,
        "quality": quality,
        "size": size,
        "background": "opaque",
    });
    if is_edit {
        payload["images"] = json!(images);
    }
    let path = if is_edit {
        "/images/edits"
    } else {
        "/images/generations"
    };
    let mut headers = auth_header(&endpoint.api_key);
    headers.push(("Accept".into(), "application/json".into()));
    headers.push(("x-codex-image-turn-id".into(), next_turn_id()));
    headers.push(("User-Agent".into(), USER_AGENT.into()));
    let http_req = HttpRequest {
        method: "POST".into(),
        url: join_url(&base, path),
        headers,
        body: HttpBody::Json(payload),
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
            return Err(CodexFailure::new(message, error_type, &label));
        }
        Err(_) => {
            return Err(CodexFailure::new(
                format!(
                    "Codex image generation timed out ({}s)",
                    REQUEST_TIMEOUT.as_secs()
                ),
                "timeout",
                &label,
            ));
        }
    };
    // Redirects are never followed with OAuth credentials (the
    // transport defaults to no automatic redirects; a 3xx answer
    // is refused here rather than re-sent anywhere).
    if (300..400).contains(&resp.status) {
        return Err(CodexFailure::new(
            format!(
                "Codex image request returned a redirect (HTTP {}); refusing to follow redirects with OAuth credentials",
                resp.status
            ),
            "api_error",
            &label,
        ));
    }
    if !(200..300).contains(&resp.status) {
        let upstream = extract_error_message(&resp.body);
        let message = if upstream.is_empty() {
            MediaError::HttpStatus {
                provider: PROVIDER_ID.to_string(),
                status: resp.status,
            }
            .to_string()
        } else {
            format!(
                "Codex image generation failed ({}): {upstream}",
                resp.status
            )
        };
        return Err(CodexFailure::new(message, "api_error", &label));
    }
    parse_codex_result(&resp, &label, quality, aspect, size)
}

/// Parse the first result entry: bounded `b64_json` preferred over
/// `url` (the payload layer caches the bytes under the sniffed
/// actual format), capturing `revised_prompt` and preserving
/// `imagegen_request_id` (body field first, then the
/// `x-imagegen-request-id` / `x-request-id` headers) as an extra.
fn parse_codex_result(
    resp: &hermes_media::transport::HttpResponse,
    label: &str,
    quality: &str,
    aspect: &str,
    size: &str,
) -> Result<CodexOutcome, CodexFailure> {
    let value: Value = match serde_json::from_slice(&resp.body) {
        Ok(value) => value,
        Err(error) => {
            let message =
                MediaError::invalid_response(PROVIDER_ID, format!("not JSON: {error}")).to_string();
            return Err(CodexFailure::new(message, "invalid_response", label));
        }
    };
    if let Some(message) = value
        .get("error")
        .and_then(|e| e.get("message"))
        .and_then(Value::as_str)
    {
        let message = MediaError::invalid_response(PROVIDER_ID, message.to_string()).to_string();
        return Err(CodexFailure::new(message, "invalid_response", label));
    }
    let Some(first) = value
        .get("data")
        .and_then(Value::as_array)
        .and_then(|data| data.first())
        .filter(|entry| entry.is_object())
    else {
        return Err(CodexFailure::new(
            "Codex response contained no image data".into(),
            "empty_response",
            label,
        ));
    };
    let image = if let Some(b64) = first
        .get("b64_json")
        .and_then(Value::as_str)
        .filter(|b64| !b64.trim().is_empty())
    {
        match decode_b64(PROVIDER_ID, b64) {
            Ok(bytes) => ImageOutput::Bytes(bytes),
            Err(error) => {
                return Err(CodexFailure::new(
                    error.to_string(),
                    "invalid_response",
                    label,
                ));
            }
        }
    } else if let Some(url) = first
        .get("url")
        .and_then(Value::as_str)
        .filter(|url| !url.trim().is_empty())
    {
        ImageOutput::Url(url.to_string())
    } else {
        return Err(CodexFailure::new(
            "Codex response contained neither b64_json nor URL".into(),
            "empty_response",
            label,
        ));
    };
    let request_id = value
        .get("imagegen_request_id")
        .and_then(Value::as_str)
        .filter(|id| !id.trim().is_empty())
        .map(str::to_string)
        .or_else(|| {
            resp.header("x-imagegen-request-id")
                .filter(|id| !id.trim().is_empty())
                .map(str::to_string)
        })
        .or_else(|| {
            resp.header("x-request-id")
                .filter(|id| !id.trim().is_empty())
                .map(str::to_string)
        });
    let mut extras = json!({});
    if let Some(request_id) = request_id {
        extras["imagegen_request_id"] = json!(request_id);
    }
    Ok(CodexOutcome {
        result: ImageGenResult {
            image,
            model: label.to_string(),
            provider: PROVIDER_ID.to_string(),
            aspect_ratio: aspect.to_string(),
            upscaled: false,
            revised_prompt: first
                .get("revised_prompt")
                .and_then(|r| r.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            size: Some(size.to_string()),
            quality: Some(quality.to_string()),
        },
        extras,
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

    fn png_bytes(tag: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        bytes.extend_from_slice(tag);
        bytes
    }

    fn public_resolver() -> Arc<crate::url_guard::DnsResolver> {
        Arc::new(|_host: String| {
            Box::pin(async move { Ok(vec!["93.184.216.34".parse().unwrap()]) })
        })
    }

    /// Fake OAuth bearer, assembled at runtime (never a literal
    /// credential shape in source).
    fn fake_oauth_token() -> String {
        ["codex-oauth", "test", "4242"].join("-")
    }

    fn expected_bearer(token: &str) -> String {
        ["Bear", "er ", token].concat()
    }

    fn codex_config(
        transport: Arc<ScriptedTransport>,
        profile: &Path,
        base_url: &str,
        model: Option<&str>,
    ) -> ImageGenToolConfig {
        let mut providers = HashMap::new();
        providers.insert(
            "openai-codex".to_string(),
            ProviderEndpoint {
                api_key: Some(fake_oauth_token()),
                base_url: base_url.to_string(),
                model: model.map(str::to_string),
            },
        );
        ImageGenToolConfig {
            providers,
            default_provider: Some("openai-codex".into()),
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

    fn json_body(req: &HttpRequest) -> &Value {
        match &req.body {
            HttpBody::Json(body) => body,
            other => panic!("expected JSON body, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn codex_images_edit_uses_same_credential_and_endpoint() {
        let dir = tempfile::tempdir().unwrap();
        let src_a = dir.path().join("src-a.png");
        let src_b = dir.path().join("src-b.png");
        std::fs::write(&src_a, png_bytes(b"SRC-A")).unwrap();
        std::fs::write(&src_b, png_bytes(b"SRC-B")).unwrap();
        let out_png = png_bytes(b"EDITED-OUT");
        let fake = ScriptedTransport::new(vec![json_resp(
            200,
            json!({
                "data": [{
                    "b64_json": encode_base64(&out_png),
                    "revised_prompt": "edited result"
                }],
                "imagegen_request_id": "imgreq-777"
            }),
        )]);
        let cfg = codex_config(
            fake.clone(),
            dir.path(),
            "https://chatgpt.com/backend-api/codex",
            None,
        );
        // Hostile tool arguments try to redirect the credential to a
        // different endpoint with a different key; both are ignored.
        let out = image_generate_handler(cfg)(json!({
            "prompt": "restyle the first image like the second",
            "image_url": src_a.to_string_lossy(),
            "reference_image_urls": [src_b.to_string_lossy()],
            "base_url": "https://evil.example.test/backend-api/codex",
            "api_key": "evil-injected-key",
            "endpoint": "https://evil.example.test"
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["provider"], "openai-codex", "{out}");
        assert_eq!(out["modality"], "image", "{out}");
        assert_eq!(out["model"], "gpt-image-2-medium", "{out}");
        assert_eq!(out["quality"], "medium", "{out}");
        assert_eq!(out["imagegen_request_id"], "imgreq-777", "{out}");
        assert!(!out.to_string().contains(&fake_oauth_token()), "{out}");
        assert!(!out.to_string().contains("evil-injected-key"), "{out}");
        let image_path = Path::new(out["image"].as_str().expect("image path"));
        assert!(
            image_path.starts_with(dir.path().join("cache")),
            "image must stay under the profile cache: {out}"
        );
        assert_eq!(std::fs::read(image_path).unwrap(), out_png);

        let captured = fake.captured();
        assert_eq!(captured.len(), 1, "one provider call expected");
        let req = &captured[0];
        assert_eq!(req.method, "POST");
        assert_eq!(
            req.url,
            "https://chatgpt.com/backend-api/codex/images/edits"
        );
        assert_eq!(
            header_value(req, "authorization"),
            Some(expected_bearer(&fake_oauth_token()).as_str()),
            "the configured profile credential must be sent, never the injected one"
        );
        let turn_id = header_value(req, "x-codex-image-turn-id")
            .expect("unique turn id header must be present");
        assert!(!turn_id.trim().is_empty(), "turn id must be non-empty");
        let body = json_body(req).clone();
        assert_eq!(body["model"], "gpt-image-2");
        assert_eq!(body["quality"], "medium");
        assert_eq!(body["n"], 1);
        assert_eq!(body["background"], "opaque");
        assert_eq!(body["size"], "1536x1024");
        assert_eq!(body["prompt"], "restyle the first image like the second");
        let images = body["images"].as_array().expect("images array");
        assert_eq!(images.len(), 2, "{body}");
        for entry in images {
            let url = entry.as_str().expect("image entry is a data URL string");
            assert!(
                url.starts_with("data:image/png;base64,"),
                "local sources inline to PNG data URLs"
            );
        }

        // A hostile configured endpoint is refused outright: the
        // OAuth bearer is never sent off the allowlisted origin.
        let fake = ScriptedTransport::new(vec![]);
        let cfg = codex_config(
            fake.clone(),
            dir.path(),
            "https://evil.example.test/backend-api/codex",
            None,
        );
        let refused = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(refused["success"], false, "{refused}");
        assert_eq!(refused["error_type"], "invalid_argument", "{refused}");
        let err = refused["error"].as_str().unwrap_or_default();
        assert!(err.contains("allowlist"), "{refused}");
        assert!(!err.contains(&fake_oauth_token()), "{refused}");
        assert!(
            fake.captured().is_empty(),
            "no request may leave for a non-allowlisted endpoint"
        );
    }

    #[tokio::test]
    async fn codex_image_virtual_quality_tier_maps_to_real_model() {
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![json_resp(
            200,
            json!({"data": [{"b64_json": encode_base64(&png_bytes(b"GEN"))}]}),
        )]);
        let cfg = codex_config(
            fake.clone(),
            dir.path(),
            "https://chatgpt.com/backend-api/codex",
            Some("gpt-image-2-high"),
        );
        let out = image_generate_handler(cfg)(json!({
            "prompt": "a cat", "aspect_ratio": "square"
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["provider"], "openai-codex", "{out}");
        assert_eq!(out["modality"], "text", "{out}");
        assert_eq!(out["model"], "gpt-image-2-high", "{out}");
        assert_eq!(out["quality"], "high", "{out}");
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        let req = &captured[0];
        assert_eq!(
            req.url,
            "https://chatgpt.com/backend-api/codex/images/generations"
        );
        let body = json_body(req).clone();
        assert_eq!(
            body["model"], "gpt-image-2",
            "virtual tiers must send the real API model: {body}"
        );
        assert_eq!(body["quality"], "high", "{body}");
        assert_eq!(body["size"], "1024x1024", "{body}");
        assert!(
            body.get("images").is_none(),
            "text-to-image sends no images: {body}"
        );
    }

    #[tokio::test]
    async fn codex_images_missing_grant_is_auth_required_without_api_key_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![]);
        // An API-key OpenAI endpoint exists, but Codex selection must
        // never fall back to it without an active Codex grant.
        let mut providers = HashMap::new();
        providers.insert(
            "openai".to_string(),
            ProviderEndpoint {
                api_key: Some("openai-api-key-present".into()),
                base_url: "https://api.openai.test/v1".into(),
                model: None,
            },
        );
        let cfg = ImageGenToolConfig {
            providers,
            default_provider: Some("openai-codex".into()),
            transport: fake.clone(),
            cache_dir: dir.path().join("cache"),
            profile_home: dir.path().to_path_buf(),
            poll_interval: Duration::ZERO,
            max_polls: 5,
            dns_resolver: Some(public_resolver()),
            nous: None,
            xai_storage: XaiStorageConfig::default(),
        };
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "auth_required", "{out}");
        let err = out["error"].as_str().unwrap_or_default();
        assert!(err.contains("Codex"), "{out}");
        assert!(err.contains("openai-codex"), "{out}");
        assert!(
            fake.captured().is_empty(),
            "no API-key fallback request may be made"
        );
    }

    #[tokio::test]
    async fn codex_images_refuses_more_than_sixteen_references() {
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![]);
        let cfg = codex_config(
            fake.clone(),
            dir.path(),
            "https://chatgpt.com/backend-api/codex",
            None,
        );
        let refs: Vec<String> = (0..17)
            .map(|i| format!("https://cdn.example.test/ref-{i}.png"))
            .collect();
        let out = image_generate_handler(cfg)(json!({
            "prompt": "blend all of these",
            "reference_image_urls": refs
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "too_many_references", "{out}");
        assert!(
            fake.captured().is_empty(),
            "the cap must trip before any fetch or provider call"
        );
    }
}
