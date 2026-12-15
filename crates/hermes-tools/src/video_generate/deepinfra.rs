//! DeepInfra video generation: OpenAI-compatible `POST /videos` ->
//! poll `GET /videos/{id}` -> delivery `data[].url` or authenticated
//! `GET /videos/{id}/content` at the configured origin. Ported from
//! Python `plugins/video_gen/deepinfra` +
//! `agent/video_gen_provider.py:OpenAICompatibleVideoGenProvider`.
//!
//! The model is never baked in: the configured DeepInfra video model
//! wins, else the first `video-gen`-tagged id from the live scoped
//! catalogue (`GET /models?filter=true&sort_by=hermes`, bearer-scoped
//! like upstream `_fetch_deepinfra_models_by_tag("video-gen")`).

use std::time::Duration;

use hermes_media::MediaError;
use hermes_media::transport::{
    HttpBody, HttpRequest, HttpTransport, auth_header, join_url, validate_base_url,
};
use hermes_media::video_gen::{FalVideoFamily, VIDEO_DOWNLOAD_MAX_BYTES};
use serde_json::{Value, json};

use super::VIDEO_DOWNLOAD_TIMEOUT;

/// Provider name used in wire/error labelling.
pub(crate) const DEEPINFRA_PROVIDER: &str = "deepinfra";
/// Poll cadence (upstream `_poll_interval_s`).
pub(crate) const DEEPINFRA_POLL_INTERVAL: Duration = Duration::from_secs(5);
/// Poll wall-clock deadline (upstream `_poll_deadline_s`).
pub(crate) const DEEPINFRA_POLL_DEADLINE: Duration = Duration::from_secs(900);
/// Poll budget at the default cadence (deadline / interval = 900s / 5s).
pub(crate) const DEEPINFRA_MAX_POLLS: usize =
    (DEEPINFRA_POLL_DEADLINE.as_secs() / DEEPINFRA_POLL_INTERVAL.as_secs()) as usize;
/// Live catalogue lookup timeout (upstream catalog fetch).
pub(crate) const DEEPINFRA_CATALOG_TIMEOUT: Duration = Duration::from_secs(5);
/// Live catalogue query (upstream `_DEEPINFRA_MODELS_QUERY`).
pub(crate) const DEEPINFRA_CATALOG_QUERY: &str = "filter=true&sort_by=hermes";
/// Catalogue surface tag for video models.
pub(crate) const DEEPINFRA_VIDEO_TAG: &str = "video-gen";
/// Advertised aspect ratios (upstream DeepInfra capabilities).
pub(crate) const DEEPINFRA_ASPECT_RATIOS: [&str; 3] = ["16:9", "9:16", "1:1"];
/// Advertised resolutions (upstream DeepInfra capabilities).
pub(crate) const DEEPINFRA_RESOLUTIONS: [&str; 3] = ["480p", "720p", "1080p"];
/// Minimum advertised duration seconds.
pub(crate) const DEEPINFRA_MIN_DURATION: i64 = 1;
/// Maximum advertised duration seconds.
pub(crate) const DEEPINFRA_MAX_DURATION: i64 = 10;

/// Percent-encode one path segment: RFC 3986 unreserved bytes pass
/// through, everything else becomes uppercase `%XX` of its UTF-8
/// bytes, so a server-supplied job id cannot alter the path or
/// query of bearer-authenticated poll/content GETs (mirrors the
/// `percent_encode` precedent in hermes-media `tts_minimax`).
fn percent_encode_path_segment(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(char::from(byte));
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// DeepInfra capability row for the dynamic `video_generate` schema.
/// Only the advertised-capability fields are read by
/// `video_generate_spec_for`; the endpoint fields name the single
/// OpenAI-compatible `/videos` surface.
pub(crate) fn deepinfra_family() -> FalVideoFamily {
    FalVideoFamily {
        id: DEEPINFRA_PROVIDER.into(),
        text_endpoint: Some("/videos"),
        image_endpoint: Some("/videos"),
        aspect_ratios: Some(&DEEPINFRA_ASPECT_RATIOS),
        resolutions: Some(&DEEPINFRA_RESOLUTIONS),
        durations: Some((DEEPINFRA_MIN_DURATION, DEEPINFRA_MAX_DURATION)),
        duration_enum: None,
        duration_int: false,
        duration_suffix: "",
        duration_cap_by_resolution: &[],
        audio: false,
        audio_param_key: None,
        negative: true,
        seed: true,
        image_param_key: None,
        image_drop_keys: &[],
        resolution_aliases: &[],
        static_payload: &[],
    }
}

/// One DeepInfra video request (already source-inlined by the caller).
pub(crate) struct DeepInfraVideoRequest {
    pub prompt: String,
    pub image_url: Option<String>,
    pub duration: Option<i64>,
    pub aspect_ratio: String,
    pub resolution: String,
    pub negative_prompt: Option<String>,
    pub seed: Option<i64>,
}

/// Completed-job output: a delivery URL the caller downloads through
/// the guarded downloader (no bearer), or authenticated content bytes
/// with their cache extension.
pub(crate) enum DeepInfraOutput {
    Url(String),
    Bytes(Vec<u8>, String),
}

/// Successful DeepInfra generation (upstream `success_response` parts).
pub(crate) struct DeepInfraResult {
    pub model: String,
    pub modality: String,
    pub aspect_ratio: String,
    pub duration: i64,
    pub output: DeepInfraOutput,
}

/// Clamp an aspect ratio to the DeepInfra advertised set.
fn clamp_aspect(value: &str) -> &'static str {
    match value.trim() {
        "9:16" => "9:16",
        "1:1" => "1:1",
        _ => "16:9",
    }
}

/// Clamp a resolution to the DeepInfra advertised set.
fn clamp_resolution(value: &str) -> &'static str {
    match value.trim() {
        "480p" => "480p",
        "1080p" => "1080p",
        _ => "720p",
    }
}

/// Clamp an optional duration into the advertised range.
fn clamp_duration(duration: Option<i64>) -> Option<i64> {
    duration.map(|d| d.clamp(DEEPINFRA_MIN_DURATION, DEEPINFRA_MAX_DURATION))
}

fn status_of(value: &Value) -> &str {
    value.get("status").and_then(Value::as_str).unwrap_or("")
}

fn is_success_status(status: &str) -> bool {
    matches!(status, "completed" | "succeeded")
}

fn is_failure_status(status: &str) -> bool {
    matches!(status, "failed" | "error" | "cancelled" | "canceled")
}

/// `data[].url`, first non-empty (DeepInfra/FAL delivery shape).
fn data_url(value: &Value) -> Option<String> {
    value.get("data")?.as_array().and_then(|items| {
        items.iter().find_map(|item| {
            item.get("url")
                .and_then(Value::as_str)
                .filter(|u| !u.trim().is_empty())
                .map(str::to_string)
        })
    })
}

/// Provider job-failure message (`error` string or `error.message`).
fn job_error(value: &Value) -> String {
    match value.get("error") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
        Some(err) => err
            .get("message")
            .and_then(Value::as_str)
            .filter(|m| !m.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| err.to_string()),
        None => format!("video job ended with status={:?}", status_of(value)),
    }
}

/// Cache extension for an authenticated content download.
fn video_extension_for_content_type(content_type: Option<&str>) -> &'static str {
    let ct = content_type
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match ct.as_str() {
        "video/webm" => "webm",
        "video/quicktime" => "mov",
        "video/x-matroska" => "mkv",
        _ => "mp4",
    }
}

/// DeepInfra OpenAI-compatible video client.
pub(crate) struct DeepInfraVideoClient {
    base_url: String,
    api_key: Option<String>,
    configured_model: Option<String>,
    transport: std::sync::Arc<dyn HttpTransport>,
    poll_interval: Duration,
    max_polls: usize,
}

impl DeepInfraVideoClient {
    /// Construct with the resolved base/key/model from config.
    pub fn new(
        base_url: &str,
        api_key: Option<String>,
        configured_model: Option<String>,
        transport: std::sync::Arc<dyn HttpTransport>,
    ) -> hermes_media::Result<Self> {
        Ok(Self {
            base_url: validate_base_url(base_url)?,
            api_key,
            configured_model,
            transport,
            poll_interval: DEEPINFRA_POLL_INTERVAL,
            max_polls: DEEPINFRA_MAX_POLLS,
        })
    }

    /// Poll cadence + budget (production defaults 5s / 900s; tests shrink).
    pub fn with_poll(mut self, interval: Duration, max_polls: usize) -> Self {
        self.poll_interval = interval;
        self.max_polls = max_polls;
        self
    }

    /// Configured model, else the first `video-gen` id from the live
    /// scoped catalogue. `None` when both are empty/unreachable; the
    /// caller answers the upstream `no_model` refusal. No generation
    /// request is sent before a model resolves.
    pub async fn resolve_model(&self) -> Option<String> {
        if let Some(model) = self
            .configured_model
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty())
        {
            return Some(model.to_string());
        }
        self.fetch_catalog_model().await
    }

    /// First catalogue id whose `metadata.tags` carries `video-gen`
    /// (upstream `_fetch_deepinfra_models_by_tag`). Any fetch, status
    /// or shape failure yields `None` (the catalogue is best-effort
    /// discovery; a retired/absent model must never be guessed).
    async fn fetch_catalog_model(&self) -> Option<String> {
        let req = HttpRequest {
            method: "GET".into(),
            url: join_url(
                &self.base_url,
                &format!("/models?{DEEPINFRA_CATALOG_QUERY}"),
            ),
            headers: auth_header(&self.api_key),
            body: HttpBody::Empty,
        };
        let resp = tokio::time::timeout(DEEPINFRA_CATALOG_TIMEOUT, self.transport.execute(&req))
            .await
            .ok()?
            .ok()?;
        if !(200..300).contains(&resp.status) {
            return None;
        }
        let value: Value = serde_json::from_slice(&resp.body).ok()?;
        let data = value.get("data")?.as_array()?;
        for item in data {
            let Some(id) = item
                .get("id")
                .and_then(Value::as_str)
                .filter(|id| !id.trim().is_empty())
            else {
                continue;
            };
            let tags = item
                .get("metadata")
                .and_then(|m| m.get("tags"))
                .and_then(Value::as_array);
            let Some(tags) = tags else { continue };
            if tags.iter().any(|t| t.as_str() == Some(DEEPINFRA_VIDEO_TAG)) {
                return Some(id.to_string());
            }
        }
        None
    }

    /// Create + poll to a terminal status, then resolve the output:
    /// prefer `data[].url`; otherwise download
    /// `GET /videos/{id}/content` with bearer at the configured
    /// origin only (the URL is built from the configured base, and
    /// the default transport never follows redirects, so the bearer
    /// cannot cross origin).
    pub async fn generate(
        &self,
        model: &str,
        req: &DeepInfraVideoRequest,
    ) -> hermes_media::Result<DeepInfraResult> {
        let aspect = clamp_aspect(&req.aspect_ratio);
        let resolution = clamp_resolution(&req.resolution);
        let duration = clamp_duration(req.duration);
        let has_image = req
            .image_url
            .as_deref()
            .is_some_and(|u| !u.trim().is_empty());
        let modality = if has_image { "image" } else { "text" };

        let mut body = json!({
            "model": model,
            "prompt": req.prompt,
            "size": resolution,
            "aspect_ratio": aspect,
        });
        if let Some(d) = duration {
            body["seconds"] = json!(d.to_string());
        }
        if let Some(u) = &req.image_url
            && !u.trim().is_empty()
        {
            body["image_url"] = json!(u);
        }
        if let Some(np) = &req.negative_prompt
            && !np.trim().is_empty()
        {
            body["negative_prompt"] = json!(np);
        }
        if let Some(seed) = req.seed {
            body["seed"] = json!(seed);
        }

        let submit = HttpRequest {
            method: "POST".into(),
            url: join_url(&self.base_url, "/videos"),
            headers: auth_header(&self.api_key),
            body: HttpBody::Json(body),
        };
        let resp = self.transport.execute(&submit).await?;
        resp.require_success(DEEPINFRA_PROVIDER)?;
        let created: Value = serde_json::from_slice(&resp.body).map_err(|e| {
            MediaError::invalid_response(DEEPINFRA_PROVIDER, format!("not JSON: {e}"))
        })?;
        let created_id = created
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.trim().is_empty())
            .map(str::to_string);

        let finish = |output: DeepInfraOutput| DeepInfraResult {
            model: model.to_string(),
            modality: modality.to_string(),
            aspect_ratio: aspect.to_string(),
            duration: duration.unwrap_or(0),
            output,
        };

        let status = status_of(&created).to_string();
        if is_success_status(&status) {
            let output = self.output_from(&created, created_id.as_deref()).await?;
            return Ok(finish(output));
        }
        if is_failure_status(&status) {
            return Err(MediaError::invalid_response(
                DEEPINFRA_PROVIDER,
                job_error(&created),
            ));
        }
        let Some(id) = created_id else {
            return Err(MediaError::invalid_response(
                DEEPINFRA_PROVIDER,
                "pending job without id",
            ));
        };

        let mut last_status = status;
        for _ in 0..self.max_polls {
            if !self.poll_interval.is_zero() {
                tokio::time::sleep(self.poll_interval).await;
            }
            let poll = HttpRequest {
                method: "GET".into(),
                url: join_url(
                    &self.base_url,
                    &format!("/videos/{}", percent_encode_path_segment(&id)),
                ),
                headers: auth_header(&self.api_key),
                body: HttpBody::Empty,
            };
            let r = self.transport.execute(&poll).await?;
            r.require_success(DEEPINFRA_PROVIDER)?;
            let value: Value = serde_json::from_slice(&r.body).map_err(|e| {
                MediaError::invalid_response(DEEPINFRA_PROVIDER, format!("not JSON: {e}"))
            })?;
            let poll_status = status_of(&value).to_string();
            if is_success_status(&poll_status) {
                let output = self.output_from(&value, Some(&id)).await?;
                return Ok(finish(output));
            }
            if is_failure_status(&poll_status) {
                return Err(MediaError::invalid_response(
                    DEEPINFRA_PROVIDER,
                    job_error(&value),
                ));
            }
            last_status = poll_status;
        }
        let budget_secs = self.poll_interval.saturating_mul(self.max_polls as u32);
        Err(MediaError::invalid_response(
            DEEPINFRA_PROVIDER,
            format!(
                "video job {id} did not finish within {}s (last status={last_status:?})",
                budget_secs.as_secs()
            ),
        ))
    }

    /// Output for a succeeded job: `data[].url` when present, else the
    /// authenticated content download at the configured origin.
    async fn output_from(
        &self,
        value: &Value,
        id: Option<&str>,
    ) -> hermes_media::Result<DeepInfraOutput> {
        if let Some(url) = data_url(value) {
            return Ok(DeepInfraOutput::Url(url));
        }
        let Some(id) = id else {
            return Err(MediaError::invalid_response(
                DEEPINFRA_PROVIDER,
                "no video URL in succeeded job and no job id for content download",
            ));
        };
        let req = HttpRequest {
            method: "GET".into(),
            url: join_url(
                &self.base_url,
                &format!("/videos/{}/content", percent_encode_path_segment(id)),
            ),
            headers: auth_header(&self.api_key),
            body: HttpBody::Empty,
        };
        let no_output = |detail: String| {
            MediaError::invalid_response(
                DEEPINFRA_PROVIDER,
                format!("no video URL could be retrieved for succeeded job: {detail}"),
            )
        };
        let resp = match tokio::time::timeout(
            VIDEO_DOWNLOAD_TIMEOUT,
            self.transport
                .execute_limited(&req, VIDEO_DOWNLOAD_MAX_BYTES),
        )
        .await
        {
            Ok(Ok(resp)) => resp,
            Ok(Err(e)) => {
                return Err(no_output(format!("content download failed: {e}")));
            }
            Err(_) => {
                return Err(no_output("content download timed out".into()));
            }
        };
        resp.require_success(DEEPINFRA_PROVIDER)
            .map_err(|e| no_output(format!("content download failed: {e}")))?;
        if resp.body.is_empty() {
            return Err(no_output("content download was empty (0 bytes)".into()));
        }
        let ext = video_extension_for_content_type(resp.header("content-type")).to_string();
        Ok(DeepInfraOutput::Bytes(resp.body, ext))
    }
}
