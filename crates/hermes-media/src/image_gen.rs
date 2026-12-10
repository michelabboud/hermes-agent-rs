//! Image generation/edit provider (OpenAI-shaped HTTP).
//!
//! Python semantics (`agent/image_gen_provider.py`): aspect ratios are
//! `landscape|square|portrait` with invalid values coercing to landscape;
//! any source image routes to the edit endpoint; reference images clamp
//! to the provider's declared `max_reference_images`; unknown extra
//! request fields are ignored by construction (typed struct).
//!
//! This port speaks one generic wire shape (POST `/images/generations`,
//! POST `/images/edits` for source-image requests) parsed for either a
//! result `url` or `b64_json`. Per-vendor queue/poll dialects (fal, xAI,
//! Krea) are integrator wiring over the same trait — see crate docs.

use crate::error::{MediaError, Result};
use crate::transport::{
    HttpBody, HttpRequest, HttpTransport, MultipartPart, auth_header, join_url, validate_base_url,
};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;

/// Python `VALID_ASPECT_RATIOS`.
pub const VALID_ASPECT_RATIOS: [&str; 3] = ["landscape", "square", "portrait"];
/// Python default aspect ratio.
pub const DEFAULT_ASPECT_RATIO: &str = "landscape";

/// Verbatim Python clamp: invalid input coerces to landscape.
pub fn resolve_aspect_ratio(value: Option<&str>) -> &'static str {
    match value {
        Some(v) => {
            let v = v.trim().to_ascii_lowercase();
            VALID_ASPECT_RATIOS
                .iter()
                .find(|r| **r == v)
                .map_or(DEFAULT_ASPECT_RATIO, |r| {
                    // SAFETY of logic: r borrows the const table; leak-free
                    // static mapping via match below instead.
                    match *r {
                        "square" => "square",
                        "portrait" => "portrait",
                        _ => "landscape",
                    }
                })
        }
        None => DEFAULT_ASPECT_RATIO,
    }
}

/// Wire size for an aspect ratio (OpenAI image sizes).
pub fn size_for_aspect(aspect: &str) -> &'static str {
    match resolve_aspect_ratio(Some(aspect)) {
        "square" => "1024x1024",
        "portrait" => "1024x1792",
        _ => "1792x1024",
    }
}

/// Coerce a str-or-list into clean non-blank refs; `None` when nothing
/// usable remains (Python `normalize_reference_images`).
pub fn normalize_reference_images(values: &[String]) -> Option<Vec<String>> {
    let cleaned: Vec<String> = values
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned)
    }
}

/// Provider capabilities surfaced to the tool schema layer.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageCapabilities {
    /// Modalities: `"text"` and/or `"image"` (edit).
    pub modalities: Vec<String>,
    /// Maximum reference images honoured (clamped, extras dropped).
    pub max_reference_images: usize,
    /// Whether a post-generation upscale pass is supported.
    pub supports_upscale: bool,
}

impl Default for ImageCapabilities {
    /// Python text-only default: fails closed.
    fn default() -> Self {
        Self {
            modalities: vec!["text".into()],
            max_reference_images: 0,
            supports_upscale: false,
        }
    }
}

/// Image generation/edit request.
#[derive(Debug, Clone, Default)]
pub struct ImageGenRequest {
    /// Text prompt.
    pub prompt: String,
    /// Aspect ratio input (clamped via [`resolve_aspect_ratio`]).
    pub aspect_ratio: Option<String>,
    /// Source image to edit; presence routes to the edit endpoint.
    pub image_url: Option<String>,
    /// Extra reference/style images (clamped to capability).
    pub reference_image_urls: Vec<String>,
    /// Post-generation upscale request.
    pub upscale: bool,
    /// Seed, when the provider supports it.
    pub seed: Option<i64>,
}

/// Generated image payload.
#[derive(Debug, Clone, PartialEq)]
pub enum ImageOutput {
    /// Remote URL (ephemeral; callers materialise via `media_files`).
    Url(String),
    /// Decoded image bytes from a `b64_json` result.
    Bytes(Vec<u8>),
}

/// Successful image generation.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageGenResult {
    /// Output image.
    pub image: ImageOutput,
    /// Effective model.
    pub model: String,
    /// Provider name.
    pub provider: String,
    /// Resolved aspect ratio actually used.
    pub aspect_ratio: String,
    /// Whether an upscale pass ran.
    pub upscaled: bool,
}

/// Image generation provider trait.
#[async_trait::async_trait]
pub trait ImageGenProvider: Send + Sync {
    /// Stable provider name.
    fn name(&self) -> &str;
    /// Declared capabilities.
    fn capabilities(&self) -> ImageCapabilities;
    /// Generate or edit one image.
    async fn generate(&self, req: &ImageGenRequest) -> Result<ImageGenResult>;
}

/// Decode a base64 payload; malformed input is `InvalidResponse`.
pub fn decode_b64(provider: &str, data: &str) -> Result<Vec<u8>> {
    BASE64
        .decode(data.trim())
        .map_err(|e| MediaError::invalid_response(provider, format!("bad base64: {e}")))
}

/// HTTP image client with injected transport + base URL.
pub struct HttpImageClient {
    name: String,
    base_url: String,
    api_key: Option<String>,
    default_model: String,
    capabilities: ImageCapabilities,
    transport: std::sync::Arc<dyn HttpTransport>,
}

impl HttpImageClient {
    /// Construct (validates name + base URL eagerly).
    pub fn new(
        name: impl Into<String>,
        base_url: &str,
        api_key: Option<String>,
        default_model: impl Into<String>,
        capabilities: ImageCapabilities,
        transport: std::sync::Arc<dyn HttpTransport>,
    ) -> Result<Self> {
        let name = name.into();
        crate::error::validate_provider_name(&name)?;
        Ok(Self {
            name,
            base_url: validate_base_url(base_url)?,
            api_key,
            default_model: default_model.into(),
            capabilities,
            transport,
        })
    }

    /// Clamp references to the declared capability (extras dropped, counted nowhere).
    fn clamp_refs(&self, req: &ImageGenRequest) -> Vec<String> {
        let refs = normalize_reference_images(&req.reference_image_urls).unwrap_or_default();
        refs.into_iter()
            .take(self.capabilities.max_reference_images)
            .collect()
    }

    /// Parse the first result entry (`url` preferred, else `b64_json`).
    pub fn parse_response(&self, body: &[u8], aspect: &str) -> Result<ImageGenResult> {
        let v: serde_json::Value = serde_json::from_slice(body)
            .map_err(|e| MediaError::invalid_response(&self.name, format!("not JSON: {e}")))?;
        if let Some(err) = v
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(|m| m.as_str())
        {
            return Err(MediaError::invalid_response(&self.name, err.to_string()));
        }
        let first = v
            .get("data")
            .and_then(|d| d.as_array())
            .and_then(|a| a.first())
            .ok_or_else(|| MediaError::invalid_response(&self.name, "missing data[0]"))?;
        let image = if let Some(url) = first.get("url").and_then(|u| u.as_str()) {
            if url.is_empty() {
                return Err(MediaError::invalid_response(&self.name, "empty url"));
            }
            ImageOutput::Url(url.to_string())
        } else if let Some(b64) = first.get("b64_json").and_then(|b| b.as_str()) {
            ImageOutput::Bytes(decode_b64(&self.name, b64)?)
        } else {
            return Err(MediaError::invalid_response(
                &self.name,
                "data[0] has neither url nor b64_json",
            ));
        };
        Ok(ImageGenResult {
            image,
            model: self.default_model.clone(),
            provider: self.name.clone(),
            aspect_ratio: aspect.to_string(),
            upscaled: false,
        })
    }
}

#[async_trait::async_trait]
impl ImageGenProvider for HttpImageClient {
    fn name(&self) -> &str {
        &self.name
    }

    fn capabilities(&self) -> ImageCapabilities {
        self.capabilities.clone()
    }

    async fn generate(&self, req: &ImageGenRequest) -> Result<ImageGenResult> {
        if req.prompt.trim().is_empty() {
            return Err(MediaError::InvalidArgument("image prompt is empty".into()));
        }
        let aspect = resolve_aspect_ratio(req.aspect_ratio.as_deref());
        let has_source = req
            .image_url
            .as_deref()
            .is_some_and(|u| !u.trim().is_empty());
        let refs = self.clamp_refs(req);
        let http_req = if has_source {
            if !self.capabilities.modalities.iter().any(|m| m == "image") {
                return Err(MediaError::Unsupported(
                    "provider does not declare image (edit) modality".into(),
                ));
            }
            // Edit: multipart with the source URL as a field (generic shape).
            let mut parts = vec![
                MultipartPart::field("model", self.default_model.clone()),
                MultipartPart::field("prompt", req.prompt.clone()),
                MultipartPart::field("image_url", req.image_url.clone().unwrap_or_default()),
            ];
            for r in &refs {
                parts.push(MultipartPart::field("reference_image_url", r.clone()));
            }
            if let Some(seed) = req.seed {
                parts.push(MultipartPart::field("seed", seed.to_string()));
            }
            HttpRequest {
                method: "POST".into(),
                url: join_url(&self.base_url, "/images/edits"),
                headers: auth_header(&self.api_key),
                body: HttpBody::Multipart(parts),
            }
        } else {
            let mut body = serde_json::json!({
                "model": self.default_model,
                "prompt": req.prompt,
                "size": size_for_aspect(aspect),
                "n": 1,
            });
            if let Some(seed) = req.seed {
                body["seed"] = serde_json::json!(seed);
            }
            HttpRequest {
                method: "POST".into(),
                url: join_url(&self.base_url, "/images/generations"),
                headers: auth_header(&self.api_key),
                body: HttpBody::Json(body),
            }
        };
        let resp = self.transport.execute(&http_req).await?;
        resp.require_success(&self.name)?;
        let mut result = self.parse_response(&resp.body, aspect)?;
        result.upscaled = req.upscale && self.capabilities.supports_upscale;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::fake::FakeTransport;

    fn caps(edit: bool, max_refs: usize) -> ImageCapabilities {
        ImageCapabilities {
            modalities: if edit {
                vec!["text".into(), "image".into()]
            } else {
                vec!["text".into()]
            },
            max_reference_images: max_refs,
            supports_upscale: false,
        }
    }

    #[test]
    fn aspect_clamp_verbatim() {
        assert_eq!(resolve_aspect_ratio(None), "landscape");
        assert_eq!(resolve_aspect_ratio(Some(" SQUARE ")), "square");
        assert_eq!(resolve_aspect_ratio(Some("portrait")), "portrait");
        assert_eq!(resolve_aspect_ratio(Some("banana")), "landscape");
        assert_eq!(resolve_aspect_ratio(Some("")), "landscape");
        assert_eq!(size_for_aspect("square"), "1024x1024");
        assert_eq!(size_for_aspect("portrait"), "1024x1792");
        assert_eq!(size_for_aspect("landscape"), "1792x1024");
        assert_eq!(
            normalize_reference_images(&[" a ".into(), " ".into(), "b".into()]),
            Some(vec!["a".to_string(), "b".to_string()])
        );
        assert_eq!(normalize_reference_images(&[" ".into()]), None);
        assert_eq!(normalize_reference_images(&[]), None);
    }

    #[tokio::test]
    async fn generation_url_and_b64_paths() {
        // URL result.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"data":[{"url":"https://cdn.example.test/x.png"}]}),
        )]));
        let client = HttpImageClient::new(
            "img",
            "https://api.example.test/v1",
            None,
            "img-1",
            caps(false, 0),
            fake.clone(),
        )
        .unwrap();
        let out = client
            .generate(&ImageGenRequest {
                prompt: "a cat".into(),
                aspect_ratio: Some("square".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(
            out.image,
            ImageOutput::Url("https://cdn.example.test/x.png".into())
        );
        assert_eq!(out.aspect_ratio, "square");
        let captured = fake.captured();
        assert_eq!(
            captured[0].url,
            "https://api.example.test/v1/images/generations"
        );
        match &captured[0].body {
            HttpBody::Json(v) => assert_eq!(v["size"], "1024x1024"),
            other => panic!("expected JSON, got {other:?}"),
        }

        // b64 result decodes.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"data":[{"b64_json": BASE64.encode(b"PNGDATA")}]}),
        )]));
        let client =
            HttpImageClient::new("img", "https://h", None, "img-1", caps(false, 0), fake).unwrap();
        let out = client
            .generate(&ImageGenRequest {
                prompt: "p".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(out.image, ImageOutput::Bytes(b"PNGDATA".to_vec()));
        assert_eq!(out.aspect_ratio, "landscape");
    }

    #[tokio::test]
    async fn edit_routing_clamps_and_gates() {
        // Text-only provider refuses edit before any transport call.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![]));
        let client =
            HttpImageClient::new("img", "https://h", None, "m", caps(false, 0), fake.clone())
                .unwrap();
        let r = client
            .generate(&ImageGenRequest {
                prompt: "p".into(),
                image_url: Some("https://i/x.png".into()),
                ..Default::default()
            })
            .await;
        assert!(matches!(r, Err(MediaError::Unsupported(_))));
        assert!(fake.captured().is_empty());

        // Edit-capable provider clamps refs to max_reference_images=1.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"data":[{"url":"https://o/y.png"}]}),
        )]));
        let client =
            HttpImageClient::new("img", "https://h", None, "m", caps(true, 1), fake.clone())
                .unwrap();
        let out = client
            .generate(&ImageGenRequest {
                prompt: "p".into(),
                image_url: Some("https://i/x.png".into()),
                reference_image_urls: vec!["https://r/1.png".into(), "https://r/2.png".into()],
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(out.image, ImageOutput::Url("https://o/y.png".into()));
        let captured = fake.captured();
        assert_eq!(captured[0].url, "https://h/images/edits");
        match &captured[0].body {
            HttpBody::Multipart(parts) => {
                let refs: Vec<_> = parts
                    .iter()
                    .filter(|p| p.name == "reference_image_url")
                    .collect();
                assert_eq!(refs.len(), 1);
            }
            other => panic!("expected multipart, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn malformed_results_error_not_panic() {
        for body in [
            b"junk".to_vec(),
            serde_json::to_vec(&serde_json::json!({"data":[]})).unwrap(),
            serde_json::to_vec(&serde_json::json!({"data":[{}]})).unwrap(),
            serde_json::to_vec(&serde_json::json!({"data":[{"b64_json":"@@not-base64@@"}]}))
                .unwrap(),
            serde_json::to_vec(&serde_json::json!({"error":{"message":"quota"}})).unwrap(),
        ] {
            let fake =
                std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
                    200, body,
                )]));
            let client =
                HttpImageClient::new("img", "https://h", None, "m", caps(false, 0), fake).unwrap();
            let r = client
                .generate(&ImageGenRequest {
                    prompt: "p".into(),
                    ..Default::default()
                })
                .await;
            assert!(
                matches!(r, Err(MediaError::InvalidResponse { .. })),
                "got {r:?}"
            );
        }
        // Empty prompt refused pre-transport.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![]));
        let client =
            HttpImageClient::new("img", "https://h", None, "m", caps(false, 0), fake.clone())
                .unwrap();
        assert!(client.generate(&ImageGenRequest::default()).await.is_err());
        assert!(fake.captured().is_empty());
    }
}
