//! Video generation provider (HTTP submit + poll) and capability clamps.
//!
//! Python semantics (`agent/video_gen_provider.py`): common aspect ratios
//! and resolutions are advertised enums the provider clamps to; duration is
//! bounded by declared min/max; an `image_url` routes to the
//! image-to-video modality. The HTTP client here speaks a generic
//! submit-then-poll shape: POST returns `{id, status_url}` (or a completed
//! `{video_url}` directly), then GETs poll until `completed`/`failed`.
//! Vendor dialects (fal queue, xAI poll-by-id) wire over the same trait.

use crate::error::{MediaError, Result};
use crate::transport::{
    HttpBody, HttpRequest, HttpTransport, auth_header, join_url, validate_base_url,
};
use std::time::Duration;

/// Python `COMMON_ASPECT_RATIOS`.
pub const COMMON_ASPECT_RATIOS: [&str; 8] =
    ["16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "21:9"];
/// Python default aspect ratio.
pub const DEFAULT_ASPECT_RATIO: &str = "16:9";
/// Python `COMMON_RESOLUTIONS`.
pub const COMMON_RESOLUTIONS: [&str; 5] = ["480p", "540p", "720p", "768p", "1080p"];
/// Python default resolution.
pub const DEFAULT_RESOLUTION: &str = "720p";

/// Clamp an aspect ratio to the common set; unknown -> default.
pub fn resolve_video_aspect(value: &str) -> &'static str {
    let v = value.trim();
    COMMON_ASPECT_RATIOS
        .iter()
        .find(|r| **r == v)
        .map_or(DEFAULT_ASPECT_RATIO, |r| match *r {
            "9:16" => "9:16",
            "1:1" => "1:1",
            "4:3" => "4:3",
            "3:4" => "3:4",
            "3:2" => "3:2",
            "2:3" => "2:3",
            "21:9" => "21:9",
            _ => "16:9",
        })
}

/// Clamp a resolution to the common set; unknown -> default.
pub fn resolve_video_resolution(value: &str) -> &'static str {
    let v = value.trim();
    COMMON_RESOLUTIONS
        .iter()
        .find(|r| **r == v)
        .map_or(DEFAULT_RESOLUTION, |r| match *r {
            "480p" => "480p",
            "540p" => "540p",
            "768p" => "768p",
            "1080p" => "1080p",
            _ => "720p",
        })
}

/// Video provider capabilities (Python default fails closed: text-only).
#[derive(Debug, Clone, PartialEq)]
pub struct VideoCapabilities {
    /// Modalities: `"text"` and/or `"image"`.
    pub modalities: Vec<String>,
    /// Advertised aspect ratios.
    pub aspect_ratios: Vec<String>,
    /// Advertised resolutions.
    pub resolutions: Vec<String>,
    /// Minimum duration seconds (0 = unbounded below).
    pub min_duration: i64,
    /// Maximum duration seconds (0 = unbounded above).
    pub max_duration: i64,
    /// Audio generation supported.
    pub supports_audio: bool,
    /// Seed supported.
    pub supports_seed: bool,
}

impl Default for VideoCapabilities {
    fn default() -> Self {
        Self {
            modalities: vec!["text".into()],
            aspect_ratios: COMMON_ASPECT_RATIOS.iter().map(|s| s.to_string()).collect(),
            resolutions: COMMON_RESOLUTIONS.iter().map(|s| s.to_string()).collect(),
            min_duration: 1,
            max_duration: 10,
            supports_audio: false,
            supports_seed: false,
        }
    }
}

/// Clamp duration into [min, max] when bounds are declared; `None` -> max.
pub fn clamp_duration(duration: Option<i64>, caps: &VideoCapabilities) -> i64 {
    let mut d = duration.unwrap_or(if caps.max_duration > 0 {
        caps.max_duration
    } else {
        5
    });
    if caps.min_duration > 0 && d < caps.min_duration {
        d = caps.min_duration;
    }
    if caps.max_duration > 0 && d > caps.max_duration {
        d = caps.max_duration;
    }
    d.max(0)
}

/// Video generation request.
#[derive(Debug, Clone, Default)]
pub struct VideoGenRequest {
    /// Text prompt.
    pub prompt: String,
    /// Model override; falls back to the client default.
    pub model: Option<String>,
    /// Source image for image-to-video.
    pub image_url: Option<String>,
    /// Requested duration seconds.
    pub duration: Option<i64>,
    /// Aspect ratio input (clamped).
    pub aspect_ratio: Option<String>,
    /// Resolution input (clamped).
    pub resolution: Option<String>,
    /// Negative prompt (sent only when non-empty).
    pub negative_prompt: Option<String>,
    /// Audio requested.
    pub audio: Option<bool>,
    /// Seed.
    pub seed: Option<i64>,
    /// Extra reference images (providers clamp/ignore per capabilities).
    pub reference_image_urls: Vec<String>,
    /// Post-generation upscale request (best-effort; see result flag).
    pub upscale: Option<bool>,
}

/// Successful video generation.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoGenResult {
    /// Remote video URL or local materialised path (caller's choice).
    pub video: String,
    /// Effective model.
    pub model: String,
    /// Provider name.
    pub provider: String,
    /// Modality used: `"text"` or `"image"`.
    pub modality: String,
    /// Resolved aspect ratio.
    pub aspect_ratio: String,
    /// Resolved duration seconds.
    pub duration: i64,
    /// Whether a post-generation upscale pass produced this video.
    pub upscaled: bool,
    /// Provider endpoint that produced this video (empty when generic).
    pub endpoint: String,
}

/// Job status parsed from a poll response.
#[derive(Debug, Clone, PartialEq)]
pub enum VideoJobStatus {
    /// Still running.
    Pending,
    /// Finished with a usable video location.
    Completed(String),
    /// Provider reported failure (message included).
    Failed(String),
}

/// Video generation provider trait.
#[async_trait::async_trait]
pub trait VideoGenProvider: Send + Sync {
    /// Stable provider name.
    fn name(&self) -> &str;
    /// Declared capabilities.
    fn capabilities(&self) -> VideoCapabilities;
    /// Generate one video (submit + poll inside).
    async fn generate(&self, req: &VideoGenRequest) -> Result<VideoGenResult>;
}

/// HTTP video client: submit POST then poll GET until terminal state.
pub struct HttpVideoClient {
    name: String,
    base_url: String,
    api_key: Option<String>,
    default_model: String,
    capabilities: VideoCapabilities,
    poll_interval: Duration,
    max_polls: usize,
    transport: std::sync::Arc<dyn HttpTransport>,
}

impl HttpVideoClient {
    /// Construct (validates name + base URL eagerly).
    pub fn new(
        name: impl Into<String>,
        base_url: &str,
        api_key: Option<String>,
        default_model: impl Into<String>,
        capabilities: VideoCapabilities,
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
            poll_interval: Duration::from_secs(2),
            max_polls: 150,
            transport,
        })
    }

    /// Poll cadence + budget (tests shrink both to zero-ish values).
    pub fn with_poll(mut self, interval: Duration, max_polls: usize) -> Self {
        self.poll_interval = interval;
        self.max_polls = max_polls;
        self
    }

    /// Parse a poll/submit payload into a job status. Accepts
    /// `{status, video_url|url, error}` shapes; missing status with a
    /// video URL counts as completed (synchronous providers).
    pub fn parse_status(&self, body: &[u8]) -> Result<VideoJobStatus> {
        let v: serde_json::Value = serde_json::from_slice(body)
            .map_err(|e| MediaError::invalid_response(&self.name, format!("not JSON: {e}")))?;
        if let Some(msg) = v
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(|m| m.as_str())
        {
            return Ok(VideoJobStatus::Failed(msg.to_string()));
        }
        let location = v
            .get("video_url")
            .or_else(|| v.get("url"))
            .and_then(|u| u.as_str())
            .filter(|u| !u.is_empty())
            .map(str::to_string);
        let status = v.get("status").and_then(|s| s.as_str()).unwrap_or("");
        match status {
            "completed" | "complete" | "succeeded" | "done" => match location {
                Some(url) => Ok(VideoJobStatus::Completed(url)),
                None => Err(MediaError::invalid_response(
                    &self.name,
                    "completed job without video URL",
                )),
            },
            "failed" | "error" | "cancelled" | "canceled" => Ok(VideoJobStatus::Failed(
                v.get("error")
                    .and_then(|e| e.as_str())
                    .unwrap_or("provider reported failure")
                    .to_string(),
            )),
            "" if location.is_some() => Ok(VideoJobStatus::Completed(location.unwrap_or_default())),
            "pending" | "queued" | "processing" | "running" | "in_progress" | "" => {
                Ok(VideoJobStatus::Pending)
            }
            other => Err(MediaError::invalid_response(
                &self.name,
                format!("unknown job status {other:?}"),
            )),
        }
    }
}

#[async_trait::async_trait]
impl VideoGenProvider for HttpVideoClient {
    fn name(&self) -> &str {
        &self.name
    }

    fn capabilities(&self) -> VideoCapabilities {
        self.capabilities.clone()
    }

    async fn generate(&self, req: &VideoGenRequest) -> Result<VideoGenResult> {
        if req.prompt.trim().is_empty() {
            return Err(MediaError::InvalidArgument("video prompt is empty".into()));
        }
        let has_image = req
            .image_url
            .as_deref()
            .is_some_and(|u| !u.trim().is_empty());
        let modality = if has_image { "image" } else { "text" };
        if has_image && !self.capabilities.modalities.iter().any(|m| m == "image") {
            return Err(MediaError::Unsupported(
                "provider does not declare image-to-video modality".into(),
            ));
        }
        let aspect =
            resolve_video_aspect(req.aspect_ratio.as_deref().unwrap_or(DEFAULT_ASPECT_RATIO));
        let resolution =
            resolve_video_resolution(req.resolution.as_deref().unwrap_or(DEFAULT_RESOLUTION));
        let duration = clamp_duration(req.duration, &self.capabilities);
        let model = req
            .model
            .clone()
            .unwrap_or_else(|| self.default_model.clone());

        let mut body = serde_json::json!({
            "model": model,
            "prompt": req.prompt,
            "aspect_ratio": aspect,
            "resolution": resolution,
            "duration": duration,
            "modality": modality,
        });
        if let Some(u) = &req.image_url {
            body["image_url"] = serde_json::Value::String(u.clone());
        }
        if let Some(np) = &req.negative_prompt
            && !np.trim().is_empty()
        {
            body["negative_prompt"] = serde_json::Value::String(np.clone());
        }
        if self.capabilities.supports_audio
            && let Some(a) = req.audio
        {
            body["audio"] = serde_json::json!(a);
        }
        if self.capabilities.supports_seed
            && let Some(seed) = req.seed
        {
            body["seed"] = serde_json::json!(seed);
        }

        let submit = HttpRequest {
            method: "POST".into(),
            url: join_url(&self.base_url, "/videos/generations"),
            headers: auth_header(&self.api_key),
            body: HttpBody::Json(body),
        };
        let resp = self.transport.execute(&submit).await?;
        resp.require_success(&self.name)?;
        match self.parse_status(&resp.body)? {
            VideoJobStatus::Completed(url) => Ok(VideoGenResult {
                video: url,
                model,
                provider: self.name.clone(),
                modality: modality.into(),
                aspect_ratio: aspect.into(),
                duration,
                upscaled: false,
                endpoint: String::new(),
            }),
            VideoJobStatus::Failed(msg) => Err(MediaError::invalid_response(&self.name, msg)),
            VideoJobStatus::Pending => {
                // Poll: prefer an explicit status_url, else /videos/{id}.
                let v: serde_json::Value = serde_json::from_slice(&resp.body).map_err(|e| {
                    MediaError::invalid_response(&self.name, format!("not JSON: {e}"))
                })?;
                let status_url = v
                    .get("status_url")
                    .and_then(|s| s.as_str())
                    .map(str::to_string)
                    .or_else(|| {
                        v.get("id")
                            .and_then(|i| i.as_str())
                            .map(|id| join_url(&self.base_url, &format!("/videos/{id}")))
                    })
                    .ok_or_else(|| {
                        MediaError::invalid_response(
                            &self.name,
                            "pending job without status_url or id",
                        )
                    })?;
                for _ in 0..self.max_polls {
                    if !self.poll_interval.is_zero() {
                        tokio::time::sleep(self.poll_interval).await;
                    }
                    let poll = HttpRequest {
                        method: "GET".into(),
                        url: status_url.clone(),
                        headers: auth_header(&self.api_key),
                        body: HttpBody::Empty,
                    };
                    let r = self.transport.execute(&poll).await?;
                    r.require_success(&self.name)?;
                    match self.parse_status(&r.body)? {
                        VideoJobStatus::Completed(url) => {
                            return Ok(VideoGenResult {
                                video: url,
                                model,
                                provider: self.name.clone(),
                                modality: modality.into(),
                                aspect_ratio: aspect.into(),
                                duration,
                                upscaled: false,
                                endpoint: String::new(),
                            });
                        }
                        VideoJobStatus::Failed(msg) => {
                            return Err(MediaError::invalid_response(&self.name, msg));
                        }
                        VideoJobStatus::Pending => continue,
                    }
                }
                Err(MediaError::invalid_response(
                    &self.name,
                    format!("job did not finish within {} polls", self.max_polls),
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::fake::FakeTransport;

    #[test]
    fn clamps_verbatim() {
        assert_eq!(resolve_video_aspect("16:9"), "16:9");
        assert_eq!(resolve_video_aspect(" 9:16 "), "9:16");
        assert_eq!(resolve_video_aspect("banana"), "16:9");
        assert_eq!(resolve_video_resolution("1080p"), "1080p");
        assert_eq!(resolve_video_resolution("4k"), "720p");
        let caps = VideoCapabilities::default();
        assert_eq!(clamp_duration(Some(30), &caps), 10);
        assert_eq!(clamp_duration(Some(0), &caps), 1);
        assert_eq!(clamp_duration(None, &caps), 10);
        assert_eq!(clamp_duration(Some(5), &caps), 5);
    }

    fn client(fake: std::sync::Arc<FakeTransport>) -> HttpVideoClient {
        HttpVideoClient::new(
            "vid",
            "https://api.example.test/v1",
            None,
            "vid-1",
            VideoCapabilities::default(),
            fake,
        )
        .unwrap()
        .with_poll(Duration::ZERO, 5)
    }

    #[tokio::test]
    async fn sync_completion_and_polling_paths() {
        // Synchronous completed submit.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"video_url":"https://cdn.example.test/v.mp4"}),
        )]));
        let out = client(fake.clone())
            .generate(&VideoGenRequest {
                prompt: "waves".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(out.video, "https://cdn.example.test/v.mp4");
        assert_eq!(fake.captured().len(), 1);

        // Async submit -> poll pending -> completed via id.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::json_response(
                200,
                serde_json::json!({"id":"job-9","status":"processing"}),
            ),
            FakeTransport::json_response(200, serde_json::json!({"status":"processing"})),
            FakeTransport::json_response(
                200,
                serde_json::json!({"status":"completed","video_url":"https://cdn.example.test/done.mp4"}),
            ),
        ]));
        let out = client(fake.clone())
            .generate(&VideoGenRequest {
                prompt: "waves".into(),
                duration: Some(99),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(out.video, "https://cdn.example.test/done.mp4");
        assert_eq!(out.duration, 10); // clamped to max
        let captured = fake.captured();
        assert_eq!(captured.len(), 3);
        assert_eq!(captured[1].url, "https://api.example.test/v1/videos/job-9");
        assert_eq!(captured[1].method, "GET");
    }

    #[tokio::test]
    async fn failure_and_malformed_paths() {
        // Provider failure on poll.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::json_response(
                200,
                serde_json::json!({"status_url":"https://api.example.test/j/1","status":"queued"}),
            ),
            FakeTransport::json_response(200, serde_json::json!({"status":"failed","error":"OOM"})),
        ]));
        let r = client(fake)
            .generate(&VideoGenRequest {
                prompt: "p".into(),
                ..Default::default()
            })
            .await;
        assert!(
            matches!(r, Err(MediaError::InvalidResponse { .. })),
            "got {r:?}"
        );

        // Malformed variants.
        for body in [
            b"junk".to_vec(),
            serde_json::to_vec(&serde_json::json!({"status":"mystery"})).unwrap(),
            serde_json::to_vec(&serde_json::json!({"status":"completed"})).unwrap(),
            serde_json::to_vec(&serde_json::json!({"status":"pending"})).unwrap(), // no status_url/id
        ] {
            let fake =
                std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
                    200, body,
                )]));
            let r = client(fake)
                .generate(&VideoGenRequest {
                    prompt: "p".into(),
                    ..Default::default()
                })
                .await;
            assert!(
                matches!(r, Err(MediaError::InvalidResponse { .. })),
                "got {r:?}"
            );
        }

        // Image modality gate + empty prompt run pre-transport.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![]));
        let c = client(fake.clone());
        assert!(matches!(
            c.generate(&VideoGenRequest {
                prompt: "p".into(),
                image_url: Some("https://i/x.png".into()),
                ..Default::default()
            })
            .await,
            Err(MediaError::Unsupported(_))
        ));
        assert!(c.generate(&VideoGenRequest::default()).await.is_err());
        assert!(fake.captured().is_empty());
    }
}
