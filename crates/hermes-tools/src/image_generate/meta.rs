//! Meta Model API (`meta-ai`) image generation: text-to-image only,
//! OpenAI-compatible POST `/images/generations` (upstream Python
//! `plugins/image_gen/meta-ai`). Source-image arguments are ignored,
//! never read from disk, matching the upstream provider.

use hermes_media::MediaError;
use hermes_media::image_gen::{
    ImageGenRequest, ImageGenResult, ImageOutput, decode_b64, resolve_aspect_ratio, size_for_openai,
};
use hermes_media::transport::{HttpBody, HttpRequest, auth_header, join_url, validate_base_url};

use super::{ImageGenToolConfig, ProviderEndpoint};

/// Upstream provider id.
pub(super) const PROVIDER_ID: &str = "meta-ai";
/// Default API base (upstream `DEFAULT_BASE_URL`).
pub(super) const DEFAULT_BASE_URL: &str = "https://api.meta.ai/v1";
/// Default model (upstream `DEFAULT_MODEL`, the only catalog entry).
pub(super) const DEFAULT_MODEL: &str = "muse-image-1.0";
/// Extension for materialised base64 results (upstream saves WebP).
pub(super) const IMAGE_EXTENSION: &str = "webp";
/// Response JSON cap: a base64 image inflates ~4/3 over the image
/// bytes, so the cap mirrors the 50 MiB download precedent with room
/// for the envelope instead of retaining an unbounded body.
pub(super) const MAX_RESPONSE_BYTES: usize = 50 * 1024 * 1024;

/// Known catalog ids (upstream `_MODELS`): unknown candidates fall
/// through to the default, never sent verbatim.
const KNOWN_MODELS: [&str; 1] = [DEFAULT_MODEL];

/// Upstream model precedence: explicit caller model, then the
/// configured endpoint model (`META_IMAGE_MODEL` env resolved over
/// config by the registering layer, else `image_gen.meta-ai.model`,
/// else `image_gen.model`), then the default. First known id wins.
fn resolve_model(explicit: Option<&str>, configured: Option<&str>) -> String {
    for candidate in [explicit, configured] {
        if let Some(id) = candidate
            .map(str::trim)
            .filter(|id| KNOWN_MODELS.contains(id))
        {
            return id.to_string();
        }
    }
    DEFAULT_MODEL.to_string()
}

/// Generate one Meta image. Text-only: `request.image_url` and
/// `request.reference_image_urls` are deliberately never read (the
/// payload layer already skips source inlining for this provider).
pub(super) async fn generate_meta(
    config: &ImageGenToolConfig,
    endpoint: &ProviderEndpoint,
    request: &ImageGenRequest,
) -> Result<ImageGenResult, MediaError> {
    let prompt = request.prompt.trim();
    if prompt.is_empty() {
        return Err(MediaError::InvalidArgument("image prompt is empty".into()));
    }
    let aspect = resolve_aspect_ratio(request.aspect_ratio.as_deref());
    let model = resolve_model(request.model.as_deref(), endpoint.model.as_deref());
    let size = size_for_openai(aspect);
    let base = validate_base_url(if endpoint.base_url.trim().is_empty() {
        DEFAULT_BASE_URL
    } else {
        endpoint.base_url.trim()
    })?;
    let http_req = HttpRequest {
        method: "POST".into(),
        url: join_url(&base, "/images/generations"),
        headers: auth_header(&endpoint.api_key),
        body: HttpBody::Json(serde_json::json!({
            "model": model,
            "prompt": prompt,
            "size": size,
            "n": 1,
        })),
    };
    let resp = config
        .transport
        .execute_limited(&http_req, MAX_RESPONSE_BYTES)
        .await?;
    resp.require_success(PROVIDER_ID)?;
    parse_meta_result(&resp.body, &model, aspect, size)
}

/// Parse the first result entry: `b64_json` preferred over `url`
/// (upstream materialisation order), capturing `revised_prompt`.
fn parse_meta_result(
    body: &[u8],
    model: &str,
    aspect: &str,
    size: &str,
) -> Result<ImageGenResult, MediaError> {
    let value: serde_json::Value = serde_json::from_slice(body)
        .map_err(|e| MediaError::invalid_response(PROVIDER_ID, format!("not JSON: {e}")))?;
    if let Some(message) = value
        .get("error")
        .and_then(|e| e.get("message"))
        .and_then(|m| m.as_str())
    {
        return Err(MediaError::invalid_response(
            PROVIDER_ID,
            message.to_string(),
        ));
    }
    let Some(first) = value
        .get("data")
        .and_then(|d| d.as_array())
        .and_then(|a| a.first())
    else {
        return Err(MediaError::invalid_response(
            PROVIDER_ID,
            "Meta response contained no image data",
        ));
    };
    let b64 = first
        .get("b64_json")
        .and_then(|b| b.as_str())
        .filter(|b| !b.trim().is_empty());
    let image = if let Some(b64) = b64 {
        ImageOutput::Bytes(decode_b64(PROVIDER_ID, b64)?)
    } else if let Some(url) = first
        .get("url")
        .and_then(|u| u.as_str())
        .filter(|u| !u.is_empty())
    {
        ImageOutput::Url(url.to_string())
    } else {
        return Err(MediaError::invalid_response(
            PROVIDER_ID,
            "Meta response contained neither b64_json nor URL",
        ));
    };
    Ok(ImageGenResult {
        image,
        model: model.to_string(),
        provider: PROVIDER_ID.to_string(),
        aspect_ratio: aspect.to_string(),
        upscaled: false,
        revised_prompt: first
            .get("revised_prompt")
            .and_then(|r| r.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        size: Some(size.to_string()),
        quality: None,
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
            headers: vec![("content-type".into(), "image/webp".into())],
            body,
        }
    }

    /// Minimal RIFF/WEBP-magic payload (magic kept verbatim end to end).
    fn webp_bytes() -> Vec<u8> {
        let mut bytes = b"RIFF".to_vec();
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(b"WEBPVP8 ");
        bytes.extend_from_slice(b"METAWEBPDATA");
        bytes
    }

    fn public_resolver() -> Arc<crate::url_guard::DnsResolver> {
        Arc::new(|_host: String| {
            Box::pin(async move { Ok(vec!["93.184.216.34".parse().unwrap()]) })
        })
    }

    fn meta_config(
        transport: Arc<ScriptedTransport>,
        profile: &Path,
        provider_selection: &str,
        model: Option<&str>,
    ) -> ImageGenToolConfig {
        let mut providers = HashMap::new();
        providers.insert(
            "meta-ai".to_string(),
            ProviderEndpoint {
                api_key: Some("meta-test-key".into()),
                base_url: "https://api.meta.ai.test/v1".into(),
                model: model.map(str::to_string),
            },
        );
        ImageGenToolConfig {
            providers,
            default_provider: Some(provider_selection.into()),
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

    #[tokio::test]
    async fn meta_base64_webp_and_auth_precedence() {
        let dir = tempfile::tempdir().unwrap();
        let webp = webp_bytes();
        let fake = ScriptedTransport::new(vec![json_resp(
            200,
            json!({"data": [{
                "b64_json": encode_base64(&webp),
                "revised_prompt": "a revised cat"
            }]}),
        )]);
        let cfg = meta_config(fake.clone(), dir.path(), "meta-ai", None);
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["provider"], "meta-ai");
        assert_eq!(out["modality"], "text");
        assert_eq!(out["model"], "muse-image-1.0");
        assert_eq!(out["size"], "1536x1024");
        assert_eq!(out["revised_prompt"], "a revised cat");
        let image_path = Path::new(out["image"].as_str().expect("image path"));
        assert_eq!(image_path.extension().unwrap_or_default(), "webp", "{out}");
        let saved = std::fs::read(image_path).unwrap();
        assert_eq!(saved, webp, "WebP magic and bytes kept verbatim");
        assert!(!out.to_string().contains("meta-test-key"), "{out}");

        let captured = fake.captured();
        assert_eq!(captured.len(), 1, "{captured:?}");
        assert_eq!(captured[0].method, "POST");
        assert_eq!(
            captured[0].url,
            "https://api.meta.ai.test/v1/images/generations"
        );
        assert!(
            captured[0].headers.iter().any(
                |(k, v)| k.eq_ignore_ascii_case("authorization") && v == "Bearer meta-test-key"
            ),
            "resolved endpoint key must be sent: {:?}",
            captured[0].headers
        );
        match &captured[0].body {
            HttpBody::Json(body) => {
                assert_eq!(body["model"], "muse-image-1.0");
                assert_eq!(body["prompt"], "a cat");
                assert_eq!(body["size"], "1536x1024");
                assert_eq!(body["n"], 1);
            }
            other => panic!("expected JSON body, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn meta_drops_no_input_file_for_text_only() {
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![json_resp(
            200,
            json!({"data": [{"b64_json": encode_base64(&webp_bytes())}]}),
        )]);
        let cfg = meta_config(fake.clone(), dir.path(), "meta-ai", None);
        let missing = dir.path().join("not-there.png");
        let out = image_generate_handler(cfg)(json!({
            "prompt": "a cat",
            "image_url": missing.to_string_lossy(),
            "reference_image_urls": [dir.path().join("also-missing.jpg").to_string_lossy()]
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["modality"], "text", "{out}");
        let captured = fake.captured();
        assert_eq!(captured.len(), 1, "{captured:?}");
        assert!(
            captured[0].url.ends_with("/images/generations"),
            "source must not route to edits: {}",
            captured[0].url
        );
    }

    #[tokio::test]
    async fn meta_empty_data_is_empty_response() {
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![json_resp(200, json!({"data": []}))]);
        let cfg = meta_config(fake.clone(), dir.path(), "meta-ai", None);
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "empty_response", "{out}");
        assert!(
            out["error"]
                .as_str()
                .unwrap_or_default()
                .contains("Meta response contained no image data"),
            "{out}"
        );
        assert_eq!(fake.captured().len(), 1);
    }

    #[tokio::test]
    async fn meta_alias_and_url_result_materialize_webp() {
        let dir = tempfile::tempdir().unwrap();
        let webp = webp_bytes();
        let fake = ScriptedTransport::new(vec![
            json_resp(
                200,
                json!({"data": [{"url": "https://cdn.example.test/meta.webp"}]}),
            ),
            bytes_resp(200, webp.clone()),
        ]);
        let cfg = meta_config(fake.clone(), dir.path(), "meta", None);
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["provider"], "meta-ai", "{out}");
        let image_path = Path::new(out["image"].as_str().expect("image path"));
        assert_eq!(image_path.extension().unwrap_or_default(), "webp", "{out}");
        assert_eq!(std::fs::read(image_path).unwrap(), webp);
        assert_eq!(fake.captured().len(), 2);
    }

    #[tokio::test]
    async fn meta_unknown_model_falls_back_to_default() {
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![json_resp(
            200,
            json!({"data": [{"b64_json": encode_base64(&webp_bytes())}]}),
        )]);
        let cfg = meta_config(fake.clone(), dir.path(), "meta-ai", Some("not-a-model"));
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["model"], "muse-image-1.0", "{out}");
        match &fake.captured()[0].body {
            HttpBody::Json(body) => assert_eq!(body["model"], "muse-image-1.0"),
            other => panic!("expected JSON body, got {other:?}"),
        }
    }
}
