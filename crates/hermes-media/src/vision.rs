//! Vision provider: describe an image through an injected HTTP transport.
//!
//! Mirrors the Python aux-vision path (`tools/vision_tools.py`): the caller
//! supplies image bytes (already resolved/confined by their layer), we
//! probe dimensions, cap the longest side at `max_dimension` (default
//! 1568), send an OpenAI-shaped chat-completions request with a data URL,
//! and parse the assistant text. Every failure is a typed error; malformed
//! payloads never panic.

use crate::audio::{DEFAULT_VISION_MAX_DIMENSION, MAX_IMAGE_BYTES};
use crate::error::{MediaError, Result};
use crate::transport::{
    HttpBody, HttpRequest, HttpTransport, auth_header, join_url, validate_base_url,
};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;

/// Image input for vision describe.
#[derive(Debug, Clone)]
pub enum VisionImage {
    /// Raw image bytes (PNG/JPEG/GIF/WebP sniffed). Capped at 20 MiB.
    Bytes(Vec<u8>),
    /// Data URL supplied by the caller (size-checked by decoded length estimate).
    DataUrl(String),
    /// Remote URL supplied by the caller (their SSRF layer already vetted it).
    Url(String),
}

/// Vision describe request.
#[derive(Debug, Clone)]
pub struct VisionRequest {
    /// Image source.
    pub image: VisionImage,
    /// Question/prompt for the model.
    pub prompt: String,
    /// Longest-side cap in pixels; `0` uses the 1568 default.
    pub max_dimension: u32,
}

impl VisionRequest {
    /// New request with default dimension cap.
    pub fn new(image: VisionImage, prompt: impl Into<String>) -> Self {
        Self {
            image,
            prompt: prompt.into(),
            max_dimension: 0,
        }
    }
}

/// Successful vision analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionResult {
    /// Model's textual analysis.
    pub analysis: String,
    /// Provider name that answered.
    pub provider: String,
    /// Model used.
    pub model: String,
}

/// Vision provider trait (Python aux vision LLM).
#[async_trait::async_trait]
pub trait VisionProvider: Send + Sync {
    /// Stable provider name (config key).
    fn name(&self) -> &str;
    /// Describe one image.
    async fn describe(&self, req: &VisionRequest) -> Result<VisionResult>;
}

/// Sniff a MIME type from magic bytes; `None` when unrecognised.
pub fn sniff_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

/// Dimensions of a PNG/JPEG byte image via the `image` crate. Malformed or
/// unsupported bytes are a typed error.
pub fn probe_image_dimensions(bytes: &[u8]) -> Result<(u32, u32)> {
    let img = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| MediaError::InvalidArgument(format!("image probe: {e}")))?;
    let dims = img
        .into_dimensions()
        .map_err(|e| MediaError::InvalidArgument(format!("image probe: {e}")))?;
    Ok(dims)
}

/// Thumbnail target size preserving aspect: longest side capped at `max`.
/// Never upscales. `(0, _)` inputs error via the caller-visible contract:
/// returns the input unchanged only when it already fits.
pub fn thumbnail_dims(width: u32, height: u32, max_dimension: u32) -> (u32, u32) {
    let max_side = width.max(height);
    if max_side == 0 || max_dimension == 0 || max_side <= max_dimension {
        return (width, height);
    }
    let scale = f64::from(max_dimension) / f64::from(max_side);
    let w = ((f64::from(width) * scale).round() as u32).max(1);
    let h = ((f64::from(height) * scale).round() as u32).max(1);
    (w, h)
}

/// Resize raw image bytes so the longest side fits `cap` (PNG re-encode;
/// no-op byte-identical return when already within cap). Mirrors Python's
/// decode-validate + thumbnail prep.
pub fn resize_to_cap(bytes: &[u8], cap: u32) -> Result<Vec<u8>> {
    let (w, h) = probe_image_dimensions(bytes)?;
    let (tw, th) = thumbnail_dims(w, h, cap);
    if (tw, th) == (w, h) {
        return Ok(bytes.to_vec());
    }
    let img = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| MediaError::InvalidArgument(format!("image decode: {e}")))?
        .decode()
        .map_err(|e| MediaError::InvalidArgument(format!("image decode: {e}")))?;
    let resized = img.thumbnail(tw, th);
    let mut out = Vec::new();
    resized
        .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .map_err(|e| MediaError::InvalidArgument(format!("image encode: {e}")))?;
    Ok(out)
}

/// Build the data URL (or passthrough URL) for the wire, enforcing caps.
pub fn image_url_for_wire(image: &VisionImage) -> Result<String> {
    match image {
        VisionImage::Bytes(bytes) => {
            if bytes.is_empty() {
                return Err(MediaError::InvalidArgument("image bytes are empty".into()));
            }
            if bytes.len() > MAX_IMAGE_BYTES {
                return Err(MediaError::InvalidArgument(format!(
                    "image bytes {} exceed {MAX_IMAGE_BYTES} cap",
                    bytes.len()
                )));
            }
            let mime = sniff_image_mime(bytes).ok_or_else(|| {
                MediaError::InvalidArgument("unrecognised image magic bytes".into())
            })?;
            Ok(format!("data:{mime};base64,{}", BASE64.encode(bytes)))
        }
        VisionImage::DataUrl(url) => {
            // Decoded size estimate: base64 chars * 3/4. Reject before decode.
            let payload = url
                .strip_prefix("data:")
                .and_then(|u| u.split(',').nth(1))
                .ok_or_else(|| MediaError::InvalidArgument("malformed data URL".into()))?;
            let est = payload.len() * 3 / 4;
            if est > MAX_IMAGE_BYTES {
                return Err(MediaError::InvalidArgument(format!(
                    "data URL image exceeds {MAX_IMAGE_BYTES} cap"
                )));
            }
            Ok(url.clone())
        }
        VisionImage::Url(url) => {
            if !(url.starts_with("https://") || url.starts_with("http://")) {
                return Err(MediaError::InvalidArgument(format!(
                    "image URL must be http(s): {url:?}"
                )));
            }
            Ok(url.clone())
        }
    }
}

/// HTTP vision client with injected transport + base URL.
pub struct HttpVisionClient {
    name: String,
    base_url: String,
    api_key: Option<String>,
    model: String,
    transport: std::sync::Arc<dyn HttpTransport>,
}

impl HttpVisionClient {
    /// Construct (validates name + base URL eagerly).
    pub fn new(
        name: impl Into<String>,
        base_url: &str,
        api_key: Option<String>,
        model: impl Into<String>,
        transport: std::sync::Arc<dyn HttpTransport>,
    ) -> Result<Self> {
        let name = name.into();
        crate::error::validate_provider_name(&name)?;
        let model = model.into();
        if model.trim().is_empty() {
            return Err(MediaError::InvalidArgument("vision model is empty".into()));
        }
        Ok(Self {
            name,
            base_url: validate_base_url(base_url)?,
            api_key,
            model,
            transport,
        })
    }

    /// OpenAI-shaped chat-completions body for this request.
    pub fn build_body(&self, req: &VisionRequest) -> Result<serde_json::Value> {
        if req.prompt.trim().is_empty() {
            return Err(MediaError::InvalidArgument("vision prompt is empty".into()));
        }
        let url = image_url_for_wire(&req.image)?;
        Ok(serde_json::json!({
            "model": self.model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": req.prompt},
                    {"type": "image_url", "image_url": {"url": url}}
                ]
            }],
            "temperature": 0.0,
        }))
    }

    /// Parse an assistant reply: `choices[0].message.content` as string or
    /// array of text parts. Anything else is `InvalidResponse`.
    pub fn parse_response(&self, body: &[u8]) -> Result<VisionResult> {
        let v: serde_json::Value = serde_json::from_slice(body)
            .map_err(|e| MediaError::invalid_response(&self.name, format!("not JSON: {e}")))?;
        let content = v
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .ok_or_else(|| {
                MediaError::invalid_response(&self.name, "missing choices[0].message.content")
            })?;
        let analysis = match content {
            serde_json::Value::String(s) if !s.is_empty() => s.clone(),
            serde_json::Value::Array(parts) => {
                let mut text = String::new();
                for p in parts {
                    if let Some(t) = p.get("text").and_then(|t| t.as_str()) {
                        text.push_str(t);
                    }
                }
                if text.is_empty() {
                    return Err(MediaError::invalid_response(
                        &self.name,
                        "empty content parts",
                    ));
                }
                text
            }
            _ => {
                return Err(MediaError::invalid_response(
                    &self.name,
                    "content is not text",
                ));
            }
        };
        Ok(VisionResult {
            analysis,
            provider: self.name.clone(),
            model: self.model.clone(),
        })
    }
}

#[async_trait::async_trait]
impl VisionProvider for HttpVisionClient {
    fn name(&self) -> &str {
        &self.name
    }

    async fn describe(&self, req: &VisionRequest) -> Result<VisionResult> {
        // Raw bytes: decode-validate + thumbnail to cap (Python aux path).
        // URL inputs skip local probing (the caller's layer vetted them).
        let effective_req;
        let req = if let VisionImage::Bytes(bytes) = &req.image {
            let cap = if req.max_dimension == 0 {
                DEFAULT_VISION_MAX_DIMENSION
            } else {
                req.max_dimension
            };
            effective_req = VisionRequest {
                image: VisionImage::Bytes(resize_to_cap(bytes, cap)?),
                prompt: req.prompt.clone(),
                max_dimension: cap,
            };
            &effective_req
        } else {
            req
        };
        let body = self.build_body(req)?;
        let http_req = HttpRequest {
            method: "POST".into(),
            url: join_url(&self.base_url, "/chat/completions"),
            headers: auth_header(&self.api_key),
            body: HttpBody::Json(body),
        };
        let resp = self.transport.execute(&http_req).await?;
        resp.require_success(&self.name)?;
        self.parse_response(&resp.body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::fake::FakeTransport;

    fn png_bytes(w: u32, h: u32) -> Vec<u8> {
        let img = image::RgbaImage::from_pixel(w, h, image::Rgba([10, 20, 30, 255]));
        let mut buf = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .unwrap();
        buf
    }

    #[test]
    fn mime_sniff_and_thumbnail_math() {
        assert_eq!(sniff_image_mime(&png_bytes(2, 2)), Some("image/png"));
        assert_eq!(sniff_image_mime(b"\xff\xd8\xff\xe0"), Some("image/jpeg"));
        assert_eq!(sniff_image_mime(b"GIF89a"), Some("image/gif"));
        assert_eq!(sniff_image_mime(b"RIFFxxxxWEBP"), Some("image/webp"));
        assert_eq!(sniff_image_mime(b"nope"), None);
        // 3136x1568 capped at 1568 -> exactly halved.
        assert_eq!(thumbnail_dims(3136, 1568, 1568), (1568, 784));
        // Already small: unchanged (never upscale).
        assert_eq!(thumbnail_dims(100, 50, 1568), (100, 50));
        // Extreme aspect clamps minor side to >=1.
        assert_eq!(thumbnail_dims(10000, 1, 100), (100, 1));
        assert_eq!(probe_image_dimensions(&png_bytes(7, 3)).unwrap(), (7, 3));
        assert!(probe_image_dimensions(b"garbage").is_err());
        // Real resize path: 100x50 capped at 10 -> 10x5 PNG.
        let resized = resize_to_cap(&png_bytes(100, 50), 10).unwrap();
        assert_eq!(probe_image_dimensions(&resized).unwrap(), (10, 5));
        // Within cap: byte-identical passthrough.
        let small = png_bytes(4, 4);
        assert_eq!(resize_to_cap(&small, 1568).unwrap(), small);
    }

    #[test]
    fn wire_url_caps() {
        assert!(image_url_for_wire(&VisionImage::Bytes(vec![])).is_err());
        assert!(image_url_for_wire(&VisionImage::Bytes(b"junk".to_vec())).is_err());
        let big = vec![0u8; MAX_IMAGE_BYTES + 1];
        assert!(image_url_for_wire(&VisionImage::Bytes(big)).is_err());
        assert!(
            image_url_for_wire(&VisionImage::DataUrl("data:image/png;base64,@@".into())).is_ok()
        ); // size-only gate
        assert!(image_url_for_wire(&VisionImage::DataUrl("not-a-data-url".into())).is_err());
        assert!(image_url_for_wire(&VisionImage::Url("ftp://x/y.png".into())).is_err());
        assert!(image_url_for_wire(&VisionImage::Url("https://x/y.png".into())).is_ok());
    }

    #[tokio::test]
    async fn describe_happy_and_malformed() {
        let resp = FakeTransport::json_response(
            200,
            serde_json::json!({"choices":[{"message":{"content":"a red square"}}]}),
        );
        let fake = std::sync::Arc::new(FakeTransport::new(vec![resp]));
        let client = HttpVisionClient::new(
            "vision-http",
            "https://api.example.test/v1",
            Some("k".into()),
            "v-model",
            fake.clone(),
        )
        .unwrap();
        let req = VisionRequest::new(VisionImage::Bytes(png_bytes(4, 4)), "what is this?");
        let out = client.describe(&req).await.unwrap();
        assert_eq!(out.analysis, "a red square");
        assert_eq!(out.provider, "vision-http");
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(
            captured[0].url,
            "https://api.example.test/v1/chat/completions"
        );
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, v)| k == "authorization" && v == "Bearer k")
        );
        match &captured[0].body {
            HttpBody::Json(v) => {
                assert_eq!(v["model"], "v-model");
                let content = &v["messages"][0]["content"];
                assert_eq!(content[1]["type"], "image_url");
                assert!(
                    content[1]["image_url"]["url"]
                        .as_str()
                        .unwrap()
                        .starts_with("data:image/png;base64,")
                );
            }
            other => panic!("expected JSON body, got {other:?}"),
        }

        // Array-of-parts content parses by concatenation.
        let resp2 = FakeTransport::json_response(
            200,
            serde_json::json!({"choices":[{"message":{"content":[{"type":"text","text":"hel"},{"type":"text","text":"lo"}]}}]}),
        );
        let fake2 = std::sync::Arc::new(FakeTransport::new(vec![resp2]));
        let client2 = HttpVisionClient::new("v2", "https://h", None, "m", fake2).unwrap();
        let out2 = client2
            .describe(&VisionRequest::new(
                VisionImage::Url("https://img/x.png".into()),
                "q",
            ))
            .await
            .unwrap();
        assert_eq!(out2.analysis, "hello");
    }

    #[tokio::test]
    async fn describe_malformed_payloads_error_not_panic() {
        for body in [
            b"not json".to_vec(),
            vec![],
            serde_json::to_vec(&serde_json::json!({"choices":[]})).unwrap(),
            serde_json::to_vec(&serde_json::json!({"choices":[{"message":{"content":42}}]}))
                .unwrap(),
            serde_json::to_vec(&serde_json::json!({"choices":[{"message":{"content":""}}]}))
                .unwrap(),
        ] {
            let fake =
                std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
                    200, body,
                )]));
            let client = HttpVisionClient::new("v", "https://h", None, "m", fake).unwrap();
            let r = client
                .describe(&VisionRequest::new(
                    VisionImage::Url("https://i/x.png".into()),
                    "q",
                ))
                .await;
            assert!(
                matches!(r, Err(MediaError::InvalidResponse { .. })),
                "got {r:?}"
            );
        }
        // HTTP failure status.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            429,
            b"slow down".to_vec(),
        )]));
        let client = HttpVisionClient::new("v", "https://h", None, "m", fake).unwrap();
        assert!(matches!(
            client
                .describe(&VisionRequest::new(
                    VisionImage::Url("https://i/x.png".into()),
                    "q"
                ))
                .await,
            Err(MediaError::HttpStatus { status: 429, .. })
        ));
        // Empty prompt rejected before any transport call.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![]));
        let client = HttpVisionClient::new("v", "https://h", None, "m", fake.clone()).unwrap();
        assert!(
            client
                .describe(&VisionRequest::new(
                    VisionImage::Url("https://i/x.png".into()),
                    "  "
                ))
                .await
                .is_err()
        );
        assert!(fake.captured().is_empty());
    }
}
