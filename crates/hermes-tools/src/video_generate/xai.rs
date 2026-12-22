//! xAI (`xai`) video generation: `POST /videos/generations` ->
//! poll `GET /videos/{request_id}` -> validated result URL.
//! Ported from Python `plugins/video_gen/xai`
//! (`_generate_xai_video_async`, `_clamp_duration`,
//! `_resolve_model_for_modality`, `_submit_xai_video_payload`).
//!
//! Credentials and endpoint resolution are shared with the xAI
//! image backend (F2) and resolved by the registering layer into
//! the endpoint: profile `xai-oauth` pool first, else
//! `XAI_API_KEY`; base pinned to the xAI inference origin there.
//! This client never reads env/config and the key never appears
//! in envelopes.
//!
//! Submit happens exactly once with an `x-idempotency-key`
//! header (60s timeout); there is no arbitrary re-submit after a
//! timeout — a timed-out submit is a named error and the caller
//! may retry explicitly. Polling accepts `done` only as success;
//! other terminal statuses surface as `xai_<status>` errors.
//! The result URL is guard-validated by the payload layer before
//! it is returned (the signed URL itself is the deliverable the
//! agent needs for chaining; it is never logged or echoed into
//! error text). Edit/extend (F7b) reuse the same submit/poll seam
//! against `/videos/edits` and `/videos/extensions` with a nested
//! `video:{url}` input that must pass the public-HTTPS-MP4 shape
//! plus the common URL guard before any vendor call. Public
//! storage (`storage_options`) is sent only on explicit opt-in.

use std::io::Read;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use hermes_media::MediaError;
use hermes_media::transport::{
    HttpBody, HttpRequest, HttpTransport, auth_header, join_url, validate_base_url,
};
use hermes_media::video_gen::FalVideoFamily;
use serde_json::{Value, json};

use crate::image_generate::xai::{XaiStorageConfig, build_xai_storage_options};

/// Provider name used in wire/error labelling.
pub(crate) const XAI_PROVIDER: &str = "xai";
/// Default API base (upstream `DEFAULT_XAI_BASE_URL`).
pub(crate) const XAI_DEFAULT_BASE_URL: &str = "https://api.x.ai/v1";
/// Default text/reference-to-video model (upstream
/// `DEFAULT_TEXT_TO_VIDEO_MODEL`).
pub(crate) const XAI_TEXT_MODEL: &str = "grok-imagine-video";
/// Default image-to-video model (upstream
/// `DEFAULT_IMAGE_TO_VIDEO_MODEL`).
pub(crate) const XAI_IMAGE_MODEL: &str = "grok-imagine-video-1.5";
/// Image-only model ids that correct to the text model on
/// text/reference modalities (upstream
/// `_IMAGE_TO_VIDEO_COMPAT_MODEL_IDS`).
const IMAGE_COMPAT_MODEL_IDS: [&str; 2] = [
    "grok-imagine-video-1.5-preview",
    "grok-imagine-video-1.5-2026-05-30",
];
/// Valid aspect ratios (upstream `VALID_ASPECT_RATIOS`).
const VALID_ASPECT_RATIOS: [&str; 7] = ["1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3"];
/// Aspect ratios advertised in the schema, sorted (upstream
/// `capabilities()` sorts the set).
const ADVERTISED_ASPECT_RATIOS: [&str; 7] = ["1:1", "16:9", "2:3", "3:2", "3:4", "4:3", "9:16"];
/// Valid resolutions (upstream `VALID_RESOLUTIONS`).
const VALID_RESOLUTIONS: [&str; 2] = ["480p", "720p"];
/// Reference-image cap (upstream `MAX_REFERENCE_IMAGES`).
pub(crate) const XAI_MAX_REFERENCE_IMAGES: usize = 7;
/// Default duration in seconds (upstream `DEFAULT_DURATION`).
const DEFAULT_DURATION: i64 = 8;
/// Default aspect ratio (upstream `DEFAULT_ASPECT_RATIO`).
const DEFAULT_ASPECT_RATIO: &str = "16:9";
/// Default resolution (upstream `DEFAULT_RESOLUTION`).
const DEFAULT_RESOLUTION: &str = "720p";
/// Submit timeout (upstream `timeout=60`).
pub(crate) const XAI_SUBMIT_TIMEOUT: Duration = Duration::from_secs(60);
/// Per-poll timeout (upstream `timeout=30`).
const POLL_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Poll cadence (upstream `DEFAULT_POLL_INTERVAL_SECONDS`).
pub(crate) const XAI_POLL_INTERVAL: Duration = Duration::from_secs(5);
/// Poll deadline (upstream `DEFAULT_TIMEOUT_SECONDS`).
pub(crate) const XAI_POLL_DEADLINE: Duration = Duration::from_secs(240);
/// Terminal poll statuses (upstream `_TERMINAL_POLL_STATUSES`):
/// only `done` is success, the rest are named failures.
const TERMINAL_STATUSES: [&str; 5] = ["done", "failed", "error", "expired", "cancelled"];
/// `file_output` metadata keys preserved on the success envelope
/// (upstream `_submit_xai_video_payload` allowlist).
const FILE_OUTPUT_META_KEYS: [&str; 5] = [
    "filename",
    "expires_at",
    "public_url_expires_at",
    "public_url_error",
    "storage_error",
];
/// User-Agent product label (mirrors the xAI image backend).
const USER_AGENT: &str = "Hermes-Agent/1.0 (xai-video-gen)";
/// Upstream public-URL hint appended to input-validation errors.
const PUBLIC_URL_HINT: &str = "(e.g. the `image`/`public_url` from a prior Imagine result)";
/// Extend duration default in seconds (upstream `run_xai_video_extend`).
const EXTEND_DEFAULT_DURATION: i64 = 6;
/// Extend duration ceiling in seconds (upstream clamp 1..10).
const EXTEND_MAX_DURATION: i64 = 10;
/// Exact invalid-`video_url` error for edit/extend inputs (upstream
/// `_video_input_from_public_url` user-facing message). Never
/// carries the input URL, so signed parameters cannot leak here.
const INVALID_VIDEO_URL_MESSAGE: &str = "video_url must be a public HTTPS MP4 URL (e.g. the `video`/`public_url` from a prior Imagine result)";

/// Capability row for the dynamic `video_generate` schema,
/// mirroring upstream `capabilities()`: text + image modalities,
/// 1-15s, the valid aspect/resolution sets. Seed is advertised
/// exactly as upstream declares it (`supports_seed: true`); the
/// generation wire never sends it (upstream `generate` ignores
/// the seed kwarg after accepting it).
pub(crate) fn xai_family() -> FalVideoFamily {
    FalVideoFamily {
        id: XAI_PROVIDER.into(),
        text_endpoint: Some("/videos/generations"),
        image_endpoint: Some("/videos/generations"),
        aspect_ratios: Some(&ADVERTISED_ASPECT_RATIOS),
        resolutions: Some(&VALID_RESOLUTIONS),
        durations: Some((1, 15)),
        duration_enum: None,
        duration_int: false,
        duration_suffix: "",
        duration_cap_by_resolution: &[],
        audio: false,
        audio_param_key: None,
        negative: false,
        seed: true,
        image_param_key: None,
        image_drop_keys: &[],
        resolution_aliases: &[],
        static_payload: &[],
    }
}

/// Clamp duration to `[1, 15]`, references additionally capped
/// at 10; absent defaults to 8 (upstream `_clamp_duration`).
fn clamp_duration(duration: Option<i64>, has_reference_images: bool) -> i64 {
    let clamped = duration.unwrap_or(DEFAULT_DURATION).clamp(1, 15);
    if has_reference_images {
        clamped.min(10)
    } else {
        clamped
    }
}

/// Extend duration: absent defaults to 6, clamped to `[1, 10]`
/// (upstream `run_xai_video_extend`).
fn clamp_extend_duration(duration: Option<i64>) -> i64 {
    duration
        .unwrap_or(EXTEND_DEFAULT_DURATION)
        .clamp(1, EXTEND_MAX_DURATION)
}

/// Public-HTTPS-MP4 shape probe for edit/extend inputs (upstream
/// `_video_input_from_public_url`): https scheme (case-insensitive
/// here; the guard re-checks strictly) and a path — query and
/// fragment stripped, so signed result URLs qualify — ending in
/// `.mp4`. Local paths, `data:` URIs, and non-MP4 URLs fail here
/// without any network or filesystem access.
fn video_input_shape_ok(url: &str) -> bool {
    let lowered = url.trim().to_ascii_lowercase();
    if !lowered.starts_with("https://") {
        return false;
    }
    let path = lowered.split(['?', '#']).next().unwrap_or_default();
    path.ends_with(".mp4")
}

/// Validate one edit/extend `video_url` (upstream
/// `_video_input_from_public_url` plus the common URL guard):
/// shape first, then the SSRF guard (named public host, every
/// DNS answer public). Failures carry the exact upstream message
/// plus the static guard class — never the URL itself, so a
/// signed vendor result cannot leak its parameters into errors.
async fn validate_video_input(
    url: &str,
    resolver: Option<&crate::url_guard::DnsResolver>,
) -> Result<String, String> {
    let trimmed = url.trim();
    if !video_input_shape_ok(trimmed) {
        return Err(INVALID_VIDEO_URL_MESSAGE.to_string());
    }
    let guard = match resolver {
        Some(resolver) => crate::url_guard::validate_public_https_url_with(trimmed, resolver).await,
        None => crate::url_guard::validate_public_https_url(trimmed).await,
    };
    guard.map_err(|message| {
        format!(
            "{INVALID_VIDEO_URL_MESSAGE} (refused by SSRF guard: {})",
            guard_refusal_class(&message)
        )
    })?;
    Ok(trimmed.to_string())
}

/// Select the model for a modality (upstream
/// `_resolve_model_for_modality`): an explicit per-request model
/// wins verbatim; image modality always resolves to the image
/// model; other modalities correct an image-only pin (or an
/// absent pin) to the text model and pass any other configured
/// pin through. The unified Rust tool has no per-request model
/// override (the agent never picks the backend/model), so
/// callers pass `explicit_model: false` with the configured pin.
fn resolve_model_for_modality(model: Option<&str>, modality: &str, explicit_model: bool) -> String {
    let requested = model.map(str::trim).unwrap_or_default();
    if explicit_model && !requested.is_empty() {
        return requested.to_string();
    }
    if modality == "image" {
        return XAI_IMAGE_MODEL.to_string();
    }
    let is_image_only = requested == XAI_IMAGE_MODEL
        || IMAGE_COMPAT_MODEL_IDS.contains(&requested)
        || requested.is_empty();
    if is_image_only {
        XAI_TEXT_MODEL.to_string()
    } else {
        requested.to_string()
    }
}

/// Aspect ratio: the trimmed value when valid, else the `16:9`
/// default (upstream silent fallback, never an error).
fn resolve_aspect_ratio(value: &str) -> String {
    let trimmed = value.trim();
    if VALID_ASPECT_RATIOS.contains(&trimmed) {
        trimmed.to_string()
    } else {
        DEFAULT_ASPECT_RATIO.to_string()
    }
}

/// Resolution: lowercased value when valid (`480p`/`720p`),
/// else the `720p` default (upstream silent fallback).
fn resolve_resolution(value: &str) -> String {
    let lowered = value.trim().to_ascii_lowercase();
    if VALID_RESOLUTIONS.contains(&lowered.as_str()) {
        lowered
    } else {
        DEFAULT_RESOLUTION.to_string()
    }
}

/// One xAI image input object (`{"url": ...}`), or `None` when
/// the source is not a remote URL or `data:image/` URI (upstream
/// `_image_ref_to_xai_input`). Confined local files arrive
/// already inlined to data URIs by the tool layer.
fn image_input(value: &str) -> Option<Value> {
    let trimmed = value.trim();
    let lowered = trimmed.to_ascii_lowercase();
    if lowered.starts_with("http://")
        || lowered.starts_with("https://")
        || lowered.starts_with("data:image/")
    {
        Some(json!({"url": trimmed}))
    } else {
        None
    }
}

/// Python truthiness for a JSON value (usage/reported-duration
/// fallbacks upstream use `or` semantics).
fn json_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
        Value::Number(number) => number.as_f64().is_some_and(|n| n != 0.0),
    }
}

/// Reported duration for the success envelope: the provider's
/// `video.duration` truncated to an integer when truthy
/// (upstream `int(video.get("duration") or duration)` in
/// `success_response`), else the clamped request duration.
fn reported_duration(video: &Value, clamped: i64) -> i64 {
    match video.get("duration") {
        Some(Value::Number(n)) => match n.as_f64().filter(|f| *f != 0.0 && f.is_finite()) {
            Some(f) => f.trunc() as i64,
            None => clamped,
        },
        Some(Value::String(s)) => match s.trim().parse::<f64>() {
            Ok(f) if f != 0.0 && f.is_finite() => f.trunc() as i64,
            _ => clamped,
        },
        _ => clamped,
    }
}

/// One-shot idempotency key for the submit POST (upstream
/// `uuid4`): 16 random bytes hex-encoded, with a time/pid/counter
/// fallback when the OS random source is unavailable. Never
/// reused across submits and never derived from the prompt.
fn idempotency_key() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut bytes = [0u8; 16];
    let filled = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .is_ok();
    if filled {
        return bytes.iter().map(|b| format!("{b:02x}")).collect();
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() ^ u64::from(d.subsec_nanos()))
        .unwrap_or_default();
    let scramble = nanos
        ^ (u64::from(std::process::id()) << 32)
        ^ COUNTER
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    format!("{scramble:032x}")
}

/// Percent-encode one path segment (RFC 3986 unreserved pass
/// through), so a server-supplied request id cannot alter the
/// path or query of bearer-authenticated poll GETs.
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

/// Guard-class name for a `url_guard` refusal message (static
/// class strings only; mirrors the OpenRouter backend). The
/// class never contains the URL, so a signed result URL cannot
/// leak into an error envelope through this path.
fn guard_refusal_class(message: &str) -> &'static str {
    if message.contains("did not resolve") {
        "validation-incomplete: delivery host did not resolve"
    } else if message.contains("userinfo") {
        "userinfo in URL"
    } else if message.contains("must use https") || message.contains("must be an https URL") {
        "non-https scheme"
    } else if message.contains("IP literal") {
        "IP-literal host"
    } else if message.contains("loopback") {
        "loopback host"
    } else if message.contains("metadata") {
        "metadata host"
    } else if message.contains("non-public") {
        "private or non-public resolution"
    } else if message.contains("no host") || message.contains("malformed") {
        "malformed host"
    } else {
        "SSRF guard refusal"
    }
}

/// Validate a provider-returned result URL with the SSRF guard
/// (https only, named public hosts, every DNS answer public)
/// without fetching it: the payload layer returns the validated
/// URL itself for upstream chaining semantics. On refusal the
/// error is the static guard class, never URL text.
pub(crate) async fn validate_result_url(
    url: &str,
    resolver: Option<&crate::url_guard::DnsResolver>,
) -> Result<(), String> {
    let validated = match resolver {
        Some(resolver) => crate::url_guard::validate_public_https_url_with(url, resolver).await,
        None => crate::url_guard::validate_public_https_url(url).await,
    };
    validated.map_err(|message| guard_refusal_class(&message).to_string())?;
    Ok(())
}

/// One xAI video request (sources already inlined by the tool
/// layer under profile confinement).
pub(crate) struct XaiVideoRequest {
    pub(crate) prompt: String,
    pub(crate) image_url: Option<String>,
    pub(crate) reference_image_urls: Vec<String>,
    pub(crate) duration: Option<i64>,
    pub(crate) aspect_ratio: String,
    pub(crate) resolution: String,
    /// Resolved public-storage opt-in; options ride the wire only
    /// when enabled (default off).
    pub(crate) storage: XaiStorageConfig,
}

/// One xAI edit/extend request (upstream `run_xai_video_edit` /
/// `run_xai_video_extend`): `duration` is honoured on extend only;
/// edit always sends its 8s default.
pub(crate) struct XaiVideoEditRequest {
    pub(crate) prompt: String,
    pub(crate) video_url: String,
    pub(crate) duration: Option<i64>,
    pub(crate) storage: XaiStorageConfig,
}

/// Successful xAI generation: effective envelope fields plus
/// the upstream provider metadata the payload layer preserves
/// (`usage`, request id, operation, stored-public/temporary URL
/// split, `file_output` allowlist). `video_url` is the primary
/// result URL (stored public URL when present, else the
/// temporary `video.url`), still unvalidated here — the payload
/// layer guard-validates before returning it.
pub(crate) struct XaiVideoResult {
    pub(crate) model: String,
    pub(crate) modality: String,
    pub(crate) aspect_ratio: String,
    pub(crate) duration: i64,
    pub(crate) resolution: String,
    pub(crate) request_id: String,
    pub(crate) operation: &'static str,
    pub(crate) usage: Option<Value>,
    pub(crate) video_url: String,
    pub(crate) stored_public_url: Option<String>,
    pub(crate) temporary_url: Option<String>,
    pub(crate) file_output_meta: Vec<(String, Value)>,
}

/// Failure classified for the tool envelope: upstream-shaped
/// rejections (validation, submit/rich status errors) keep
/// their exact `error_type`; transport/HTTP/media failures ride
/// the shared media-error map.
pub(crate) enum XaiError {
    Media(MediaError),
    Rejected {
        message: String,
        error_type: String,
        model: String,
    },
}

impl XaiError {
    fn rejected(message: String, error_type: &str, model: &str) -> Self {
        Self::Rejected {
            message,
            error_type: error_type.to_string(),
            model: model.to_string(),
        }
    }
}

impl From<MediaError> for XaiError {
    fn from(error: MediaError) -> Self {
        Self::Media(error)
    }
}

type XaiResultOf<T> = std::result::Result<T, XaiError>;

/// Provider job-failure message (`error.message`, a string
/// `error`, or `message`).
fn job_error_message(body: &Value, status: &str) -> String {
    match body.get("error") {
        Some(Value::String(s)) if !s.trim().is_empty() => return s.clone(),
        Some(err) => {
            if let Some(message) = err
                .get("message")
                .and_then(Value::as_str)
                .filter(|m| !m.trim().is_empty())
            {
                return message.to_string();
            }
        }
        None => {}
    }
    match body.get("message") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
        _ => format!("xAI video request ended with status '{status}'"),
    }
}

/// Trimmed non-empty string field, if any.
fn trimmed_str(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// xAI video client (see module docs). `submit_poll` is the
/// shared seam upstream `_submit_xai_video_payload` provides
/// for generation (F7a) and edit/extend (F7b).
pub(crate) struct XaiVideoClient {
    base_url: String,
    api_key: Option<String>,
    configured_model: Option<String>,
    transport: Arc<dyn HttpTransport>,
    poll_interval: Duration,
    poll_deadline: Duration,
}

impl XaiVideoClient {
    /// Construct with the resolved base/key/model from config.
    pub fn new(
        base_url: &str,
        api_key: Option<String>,
        configured_model: Option<String>,
        transport: Arc<dyn HttpTransport>,
    ) -> hermes_media::Result<Self> {
        Ok(Self {
            base_url: validate_base_url(base_url)?,
            api_key,
            configured_model,
            transport,
            poll_interval: XAI_POLL_INTERVAL,
            poll_deadline: XAI_POLL_DEADLINE,
        })
    }

    /// Poll cadence + deadline (production defaults 5s / 240s; tests shrink).
    pub fn with_poll(mut self, interval: Duration, deadline: Duration) -> Self {
        self.poll_interval = interval;
        self.poll_deadline = deadline;
        self
    }

    fn headers(&self) -> Vec<(String, String)> {
        let mut headers = auth_header(&self.api_key);
        headers.push(("User-Agent".into(), USER_AGENT.into()));
        headers
    }

    /// Validate inputs (upstream order: image validity,
    /// reference validity, prompt, reference cap, conflicting
    /// inputs), resolve modality/model/limits, then submit +
    /// poll. The configured model pin is never an explicit
    /// per-request model, so references always correct to the
    /// text model (upstream implicit-correction branch).
    pub async fn generate(&self, req: &XaiVideoRequest) -> XaiResultOf<XaiVideoResult> {
        let prompt = req.prompt.trim();
        let image_raw = req
            .image_url
            .as_deref()
            .map(str::trim)
            .filter(|u| !u.is_empty());
        let image = image_raw.and_then(image_input);
        let ref_inputs: Vec<Option<Value>> = req
            .reference_image_urls
            .iter()
            .map(|r| r.trim())
            .filter(|r| !r.is_empty())
            .map(image_input)
            .collect();
        if image_raw.is_some() && image.is_none() {
            return Err(XaiError::rejected(
                format!("image_url must be a public HTTPS URL or data URI {PUBLIC_URL_HINT}"),
                "invalid_image_url",
                "",
            ));
        }
        if ref_inputs.iter().any(Option::is_none) {
            return Err(XaiError::rejected(
                format!(
                    "reference_image_urls must be public HTTPS URLs or data URIs {PUBLIC_URL_HINT}"
                ),
                "invalid_reference_image_urls",
                "",
            ));
        }
        if prompt.is_empty() {
            return Err(XaiError::rejected(
                "prompt is required for xAI video generation".into(),
                "missing_prompt",
                "",
            ));
        }
        if ref_inputs.len() > XAI_MAX_REFERENCE_IMAGES {
            return Err(XaiError::rejected(
                format!(
                    "reference_image_urls supports at most {XAI_MAX_REFERENCE_IMAGES} images on xAI"
                ),
                "too_many_references",
                "",
            ));
        }
        let references: Vec<Value> = ref_inputs.into_iter().flatten().collect();
        if image.is_some() && !references.is_empty() {
            return Err(XaiError::rejected(
                "image_url and reference_image_urls cannot be combined on xAI".into(),
                "conflicting_inputs",
                "",
            ));
        }
        let aspect_ratio = resolve_aspect_ratio(&req.aspect_ratio);
        let resolution = resolve_resolution(&req.resolution);
        let modality = if !references.is_empty() {
            "reference"
        } else if image.is_some() {
            "image"
        } else {
            "text"
        };
        let mut resolved_model =
            resolve_model_for_modality(self.configured_model.as_deref(), modality, false);
        if modality == "reference" && resolved_model != XAI_TEXT_MODEL {
            // Reference-to-video exists only on the text model;
            // the implicit (configured) pin is corrected.
            resolved_model = XAI_TEXT_MODEL.to_string();
        }
        let clamped = clamp_duration(req.duration, modality == "reference");
        let mut payload = json!({
            "model": resolved_model,
            "prompt": prompt,
            "duration": clamped,
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
        });
        if let Some(image_value) = &image {
            payload["image"] = image_value.clone();
        }
        if !references.is_empty() {
            payload["reference_images"] = Value::Array(references);
        }
        if let Some(options) = build_xai_storage_options(&req.storage, "hermes-xai-video", "mp4") {
            payload["storage_options"] = options;
        }
        self.submit_poll(
            "generations",
            payload,
            modality,
            "generate",
            &aspect_ratio,
            clamped,
            Some(&resolution),
        )
        .await
    }

    /// Edit one video (upstream `run_xai_video_edit`):
    /// `POST /videos/edits` with the nested `video:{url}` input;
    /// duration defaults to 8. The input URL is shape- and
    /// guard-validated before any vendor call.
    pub(crate) async fn edit(
        &self,
        req: &XaiVideoEditRequest,
        resolver: Option<&crate::url_guard::DnsResolver>,
    ) -> XaiResultOf<XaiVideoResult> {
        self.edit_extend("edit", req, resolver).await
    }

    /// Extend one video (upstream `run_xai_video_extend`):
    /// `POST /videos/extensions` with the nested `video:{url}`
    /// input; duration defaults to 6 and clamps to 1..10. The
    /// input URL is shape- and guard-validated before any vendor
    /// call.
    pub(crate) async fn extend(
        &self,
        req: &XaiVideoEditRequest,
        resolver: Option<&crate::url_guard::DnsResolver>,
    ) -> XaiResultOf<XaiVideoResult> {
        self.edit_extend("extend", req, resolver).await
    }

    /// Shared edit/extend seam (upstream `_run_xai_video_tool`):
    /// validate the public input first, then submit + poll via
    /// the F7a seam. Model resolution mirrors generation's text
    /// branch (image-only pins correct to the text model).
    async fn edit_extend(
        &self,
        operation: &'static str,
        req: &XaiVideoEditRequest,
        resolver: Option<&crate::url_guard::DnsResolver>,
    ) -> XaiResultOf<XaiVideoResult> {
        let video_url = match validate_video_input(&req.video_url, resolver).await {
            Ok(url) => url,
            Err(message) => {
                return Err(XaiError::rejected(message, "invalid_video_url", ""));
            }
        };
        let prompt = req.prompt.trim();
        if prompt.is_empty() {
            return Err(XaiError::rejected(
                format!("prompt is required for xAI video {operation}"),
                "missing_prompt",
                "",
            ));
        }
        let resolved_model =
            resolve_model_for_modality(self.configured_model.as_deref(), "text", false);
        let (endpoint, duration) = if operation == "edit" {
            ("edits", clamp_duration(req.duration, false))
        } else {
            ("extensions", clamp_extend_duration(req.duration))
        };
        let mut payload = json!({
            "model": resolved_model,
            "prompt": prompt,
            "duration": duration,
            "video": {"url": video_url},
        });
        if let Some(options) = build_xai_storage_options(&req.storage, "hermes-xai-video", "mp4") {
            payload["storage_options"] = options;
        }
        self.submit_poll(endpoint, payload, operation, operation, "", duration, None)
            .await
    }

    /// POST `payload` to `/videos/{endpoint}` once (60s,
    /// idempotency key), poll `/videos/{request_id}` every
    /// `poll_interval` up to the deadline (per-poll 30s), and
    /// shape the success (upstream `_submit_xai_video_payload`).
    /// A submit timeout is a terminal named error: never an
    /// automatic re-submit.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn submit_poll(
        &self,
        endpoint: &str,
        payload: Value,
        modality: &str,
        operation: &'static str,
        aspect_ratio: &str,
        duration: i64,
        resolution: Option<&str>,
    ) -> XaiResultOf<XaiVideoResult> {
        let resolved_model = payload
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let label = match operation {
            "edit" => "edit",
            "extend" => "extend",
            _ => "generation",
        };
        let mut headers = self.headers();
        headers.push(("x-idempotency-key".into(), idempotency_key()));
        let submit = HttpRequest {
            method: "POST".into(),
            url: join_url(&self.base_url, &format!("/videos/{endpoint}")),
            headers,
            body: HttpBody::Json(payload),
        };
        let resp = tokio::time::timeout(XAI_SUBMIT_TIMEOUT, self.transport.execute(&submit))
            .await
            .map_err(|_| {
                XaiError::Media(MediaError::Transport {
                    provider: XAI_PROVIDER.into(),
                    detail: "submit request timed out".into(),
                })
            })??;
        if !(200..300).contains(&resp.status) {
            let detail: String = String::from_utf8_lossy(&resp.body)
                .chars()
                .take(500)
                .collect();
            let detail = detail.trim();
            let message = if detail.is_empty() {
                format!("xAI submit failed ({})", resp.status)
            } else {
                format!("xAI submit failed ({}): {detail}", resp.status)
            };
            return Err(XaiError::rejected(message, "api_error", &resolved_model));
        }
        let created: Value = serde_json::from_slice(&resp.body).map_err(|e| {
            XaiError::Media(MediaError::invalid_response(
                XAI_PROVIDER,
                format!("not JSON: {e}"),
            ))
        })?;
        let request_id = match created.get("request_id") {
            Some(Value::String(s)) if !s.is_empty() => s.clone(),
            Some(Value::Number(n)) => n.to_string(),
            _ => {
                return Err(XaiError::rejected(
                    format!(
                        "xAI video {label} failed: xAI video response did not include request_id"
                    ),
                    "api_error",
                    &resolved_model,
                ));
            }
        };
        let body = self.poll(&request_id, &resolved_model).await?;
        let status = body
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_ascii_lowercase();
        if status != "done" {
            return Err(XaiError::rejected(
                job_error_message(&body, &status),
                &format!("xai_{status}"),
                &resolved_model,
            ));
        }
        let empty = Value::Object(serde_json::Map::new());
        let video = body
            .get("video")
            .filter(|v| v.is_object())
            .unwrap_or(&empty);
        let file_output = video
            .get("file_output")
            .filter(|v| v.is_object())
            .unwrap_or(&empty);
        let stored_public = trimmed_str(file_output.get("public_url"));
        let temporary = trimmed_str(video.get("url"));
        let model = trimmed_str(body.get("model")).unwrap_or_else(|| resolved_model.clone());
        let Some(primary) = stored_public.clone().or_else(|| temporary.clone()) else {
            return Err(XaiError::rejected(
                "xAI video request completed without a video URL".into(),
                "empty_response",
                &model,
            ));
        };
        let temporary_url = match (&stored_public, &temporary) {
            (Some(stored), Some(temp)) if temp != stored => Some(temp.clone()),
            _ => None,
        };
        let file_output_meta: Vec<(String, Value)> = FILE_OUTPUT_META_KEYS
            .iter()
            .filter_map(|key| {
                file_output
                    .get(*key)
                    .map(|v| ((*key).to_string(), v.clone()))
            })
            .collect();
        Ok(XaiVideoResult {
            model,
            modality: modality.to_string(),
            aspect_ratio: aspect_ratio.to_string(),
            duration: reported_duration(video, duration),
            resolution: resolution.unwrap_or_default().to_string(),
            request_id,
            operation,
            usage: body.get("usage").filter(|u| json_truthy(u)).cloned(),
            video_url: primary,
            stored_public_url: stored_public,
            temporary_url,
            file_output_meta,
        })
    }

    /// Poll `GET /videos/{request_id}` until a terminal status
    /// or the deadline (upstream poll loop in
    /// `_submit_xai_video_payload`).
    async fn poll(&self, request_id: &str, resolved_model: &str) -> XaiResultOf<Value> {
        let deadline = Instant::now() + self.poll_deadline;
        let url = join_url(
            &self.base_url,
            &format!("/videos/{}", percent_encode_path_segment(request_id)),
        );
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(XaiError::rejected(
                    format!(
                        "Timed out waiting for xAI video request after {}s",
                        self.poll_deadline.as_secs()
                    ),
                    "timeout",
                    resolved_model,
                ));
            }
            let req = HttpRequest {
                method: "GET".into(),
                url: url.clone(),
                headers: self.headers(),
                body: HttpBody::Empty,
            };
            let resp = tokio::time::timeout(
                POLL_REQUEST_TIMEOUT.min(remaining),
                self.transport.execute(&req),
            )
            .await
            .map_err(|_| {
                XaiError::Media(MediaError::Transport {
                    provider: XAI_PROVIDER.into(),
                    detail: "poll request timed out".into(),
                })
            })??;
            resp.require_success(XAI_PROVIDER)?;
            let value: Value = serde_json::from_slice(&resp.body).map_err(|e| {
                XaiError::Media(MediaError::invalid_response(
                    XAI_PROVIDER,
                    format!("not JSON: {e}"),
                ))
            })?;
            let status = value
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_ascii_lowercase();
            if TERMINAL_STATUSES.contains(&status.as_str()) {
                return Ok(value);
            }
            if !self.poll_interval.is_zero() {
                let wait = self
                    .poll_interval
                    .min(deadline.saturating_duration_since(Instant::now()));
                if !wait.is_zero() {
                    tokio::time::sleep(wait).await;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, VecDeque};
    use std::path::Path;
    use std::sync::Mutex as StdMutex;

    use hermes_media::transport::HttpResponse;

    use crate::image_generate::xai::{
        XaiStorageConfig, build_xai_storage_options, read_xai_imagine_storage_config,
    };
    use crate::video_generate::{
        VideoGenToolConfig, xai_video_edit_handler, xai_video_edit_spec, xai_video_extend_handler,
        xai_video_extend_spec,
    };

    #[test]
    fn xai_video_clamp_duration_defaults_and_reference_cap() {
        assert_eq!(clamp_duration(None, false), 8);
        assert_eq!(clamp_duration(Some(0), false), 1);
        assert_eq!(clamp_duration(Some(-3), false), 1);
        assert_eq!(clamp_duration(Some(99), false), 15);
        assert_eq!(clamp_duration(Some(12), false), 12);
        assert_eq!(clamp_duration(None, true), 8);
        assert_eq!(clamp_duration(Some(99), true), 10);
        assert_eq!(clamp_duration(Some(10), true), 10);
    }

    #[test]
    fn xai_video_model_resolution_by_modality() {
        // Absent pin: text/reference -> text model, image -> image model.
        assert_eq!(
            resolve_model_for_modality(None, "text", false),
            XAI_TEXT_MODEL
        );
        assert_eq!(
            resolve_model_for_modality(None, "reference", false),
            XAI_TEXT_MODEL
        );
        assert_eq!(
            resolve_model_for_modality(None, "image", false),
            XAI_IMAGE_MODEL
        );
        // Image-only pins correct to the text model off-image.
        assert_eq!(
            resolve_model_for_modality(Some(XAI_IMAGE_MODEL), "text", false),
            XAI_TEXT_MODEL
        );
        assert_eq!(
            resolve_model_for_modality(Some("grok-imagine-video-1.5-preview"), "reference", false),
            XAI_TEXT_MODEL
        );
        // A text pin is overridden by the image modality.
        assert_eq!(
            resolve_model_for_modality(Some(XAI_TEXT_MODEL), "image", false),
            XAI_IMAGE_MODEL
        );
        // Any other configured pin passes through off-image.
        assert_eq!(
            resolve_model_for_modality(Some("custom-model"), "text", false),
            "custom-model"
        );
        // An explicit per-request model wins verbatim.
        assert_eq!(
            resolve_model_for_modality(Some("custom-model"), "image", true),
            "custom-model"
        );
    }

    #[test]
    fn xai_video_aspect_resolution_and_input_fallbacks() {
        assert_eq!(resolve_aspect_ratio("9:16"), "9:16");
        assert_eq!(resolve_aspect_ratio("21:9"), "16:9");
        assert_eq!(resolve_aspect_ratio(""), "16:9");
        assert_eq!(resolve_resolution("480P"), "480p");
        assert_eq!(resolve_resolution("1080p"), "720p");
        assert_eq!(resolve_resolution(""), "720p");
        assert!(image_input("https://img.example.test/a.png").is_some());
        assert!(image_input("data:image/png;base64,AA==").is_some());
        assert!(image_input("/local/path.png").is_none());
        let video = json!({"duration": 6.9});
        assert_eq!(reported_duration(&video, 8), 6);
        assert_eq!(reported_duration(&json!({"duration": 0}), 8), 8);
        assert_eq!(reported_duration(&json!({}), 8), 8);
    }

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
            _resolutions: hermes_media::transport::PinnedResolutions,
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

    fn public_dns() -> Arc<crate::url_guard::DnsResolver> {
        Arc::new(|_host: String| {
            Box::pin(async move { Ok(vec!["93.184.216.34".parse().unwrap()]) })
        })
    }

    fn private_dns() -> Arc<crate::url_guard::DnsResolver> {
        Arc::new(|_host: String| Box::pin(async move { Ok(vec!["10.0.0.5".parse().unwrap()]) }))
    }

    fn xai_edit_config(
        fake: Arc<ScriptedTransport>,
        profile: &Path,
        dns: Arc<crate::url_guard::DnsResolver>,
    ) -> VideoGenToolConfig {
        let mut providers = HashMap::new();
        providers.insert(
            "xai".to_string(),
            crate::image_generate::ProviderEndpoint {
                api_key: Some("xai-test-secret".into()),
                base_url: "https://api.xai.test/v1".into(),
                model: None,
            },
        );
        let mut cfg = VideoGenToolConfig::new(
            providers,
            fake,
            profile.join("cache"),
            profile.to_path_buf(),
        );
        cfg.xai_poll_interval = Duration::ZERO;
        cfg.xai_poll_deadline = Duration::from_secs(30);
        cfg.dns_resolver = Some(dns);
        cfg
    }

    fn header_of(req: &HttpRequest, name: &str) -> Option<String> {
        req.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.clone())
    }

    fn xai_done_video() -> HttpResponse {
        json_resp(
            200,
            json!({
                "status": "done",
                "model": "grok-imagine-video",
                "video": {"url": "https://cdn.example.test/out.mp4", "duration": 8},
            }),
        )
    }

    #[tokio::test]
    async fn xai_video_edit_extend_wire_and_duration() {
        let dir = tempfile::tempdir().unwrap();
        let edit_spec = xai_video_edit_spec();
        assert_eq!(edit_spec.name, "xai_video_edit");
        let ext_spec = xai_video_extend_spec();
        assert_eq!(ext_spec.name, "xai_video_extend");
        for spec in [&edit_spec, &ext_spec] {
            assert_eq!(spec.parameters["required"], json!(["prompt", "video_url"]));
            let props = spec.parameters["properties"].as_object().expect("props");
            assert!(props.contains_key("prompt"), "{props:?}");
            assert!(props.contains_key("video_url"), "{props:?}");
        }
        let eprops = edit_spec.parameters["properties"]
            .as_object()
            .expect("props");
        assert!(
            !eprops.contains_key("duration"),
            "edit schema carries no duration: {eprops:?}"
        );
        let xprops = ext_spec.parameters["properties"]
            .as_object()
            .expect("props");
        assert_eq!(xprops["duration"]["minimum"], 1, "{xprops:?}");
        assert_eq!(xprops["duration"]["maximum"], 10, "{xprops:?}");

        // Edit: POST /videos/edits, nested video field, duration
        // defaults to 8 on the wire (a supplied duration is not
        // part of the edit schema and is ignored).
        let fake = ScriptedTransport::new(vec![
            json_resp(200, json!({"request_id": "req-edit"})),
            xai_done_video(),
        ]);
        let out = xai_video_edit_handler(xai_edit_config(fake.clone(), dir.path(), public_dns()))(
            json!({
                "prompt": "make it night",
                "video_url": "https://cdn.example.test/in.mp4",
                "duration": 3
            }),
        )
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["operation"], "edit", "{out}");
        assert_eq!(out["modality"], "edit", "{out}");
        assert_eq!(out["provider"], "xai", "{out}");
        let captured = fake.captured();
        assert_eq!(captured.len(), 2, "{captured:?}");
        assert_eq!(captured[0].method, "POST");
        assert_eq!(captured[0].url, "https://api.xai.test/v1/videos/edits");
        assert_eq!(
            header_of(&captured[0], "authorization").as_deref(),
            Some(["Bearer", "xai-test-secret"].join(" ").as_str())
        );
        match &captured[0].body {
            HttpBody::Json(v) => {
                assert_eq!(v["model"], "grok-imagine-video", "{v}");
                assert_eq!(v["prompt"], "make it night", "{v}");
                assert_eq!(
                    v["video"],
                    json!({"url": "https://cdn.example.test/in.mp4"}),
                    "{v}"
                );
                assert_eq!(v["duration"], 8, "{v}");
                assert!(v.get("aspect_ratio").is_none(), "{v}");
                assert!(v.get("resolution").is_none(), "{v}");
                assert!(v.get("image").is_none(), "{v}");
            }
            other => panic!("expected JSON, got {other:?}"),
        }
        assert_eq!(captured[1].method, "GET");
        assert_eq!(captured[1].url, "https://api.xai.test/v1/videos/req-edit");

        // Extend: POST /videos/extensions, duration defaults to 6
        // and clamps to 1..10.
        for (duration_arg, expected) in [(None, 6), (Some(99), 10), (Some(0), 1), (Some(4), 4)] {
            let fake = ScriptedTransport::new(vec![
                json_resp(200, json!({"request_id": "req-ext"})),
                xai_done_video(),
            ]);
            let mut args = json!({
                "prompt": "continue the wave",
                "video_url": "https://cdn.example.test/in.mp4",
            });
            if let Some(d) = duration_arg {
                args["duration"] = json!(d);
            }
            let out =
                xai_video_extend_handler(xai_edit_config(fake.clone(), dir.path(), public_dns()))(
                    args,
                )
                .await
                .unwrap();
            assert_eq!(out["success"], true, "{out}");
            assert_eq!(out["operation"], "extend", "{out}");
            let captured = fake.captured();
            assert_eq!(
                captured[0].url, "https://api.xai.test/v1/videos/extensions",
                "{captured:?}"
            );
            match &captured[0].body {
                HttpBody::Json(v) => {
                    assert_eq!(
                        v["video"],
                        json!({"url": "https://cdn.example.test/in.mp4"}),
                        "{v}"
                    );
                    assert_eq!(v["duration"], expected, "{v}");
                }
                other => panic!("expected JSON, got {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn xai_video_rejects_private_or_local_input_before_submit() {
        let dir = tempfile::tempdir().unwrap();

        // A publicly named host resolving to a private address is
        // refused by the common URL guard before any vendor call.
        let fake = ScriptedTransport::new(vec![]);
        let out = xai_video_edit_handler(xai_edit_config(fake.clone(), dir.path(), private_dns()))(
            json!({
                "prompt": "make it night",
                "video_url": "https://cdn.example.test/in.mp4"
            }),
        )
        .await
        .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "invalid_video_url", "{out}");
        assert!(
            out["error"]
                .as_str()
                .unwrap_or_default()
                .contains("public HTTPS"),
            "{out}"
        );
        assert!(
            !out.to_string().contains("cdn.example.test"),
            "rejection must not echo the input URL: {out}"
        );
        assert!(
            fake.captured().is_empty(),
            "no auth-target call may be sent: {:?}",
            fake.captured()
        );

        // Local paths are never inlined or submitted for extend.
        let fake = ScriptedTransport::new(vec![]);
        let out =
            xai_video_extend_handler(xai_edit_config(fake.clone(), dir.path(), public_dns()))(
                json!({
                    "prompt": "continue",
                    "video_url": "/tmp/clip.mp4"
                }),
            )
            .await
            .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "invalid_video_url", "{out}");
        assert!(
            !out.to_string().contains("/tmp/clip.mp4"),
            "rejection must not echo the input path: {out}"
        );
        assert!(fake.captured().is_empty(), "{:?}", fake.captured());

        // A signed vendor-result URL that fails validation never
        // reflects its sensitive parameters into the error.
        let fake = ScriptedTransport::new(vec![]);
        let out = xai_video_edit_handler(xai_edit_config(fake.clone(), dir.path(), private_dns()))(
            json!({
                "prompt": "make it night",
                "video_url": "https://cdn.example.test/in.mp4?sig=SENTINELSECRET"
            }),
        )
        .await
        .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "invalid_video_url", "{out}");
        assert!(
            !out.to_string().contains("SENTINELSECRET"),
            "signed params must never surface: {out}"
        );
        assert!(
            !out.to_string().contains("cdn.example.test"),
            "signed host must never surface: {out}"
        );
        assert!(fake.captured().is_empty(), "{:?}", fake.captured());

        // Non-HTTPS and non-MP4 public-shape inputs are refused
        // before submit as well.
        for video_url in [
            "http://cdn.example.test/in.mp4",
            "https://cdn.example.test/in.mov",
            "clip.mp4",
        ] {
            let fake = ScriptedTransport::new(vec![]);
            let out =
                xai_video_extend_handler(xai_edit_config(fake.clone(), dir.path(), public_dns()))(
                    json!({"prompt": "continue", "video_url": video_url}),
                )
                .await
                .unwrap();
            assert_eq!(out["success"], false, "{out} ({video_url})");
            assert_eq!(out["error_type"], "invalid_video_url", "{out}");
            assert!(fake.captured().is_empty(), "{:?}", fake.captured());
        }
    }

    #[test]
    fn xai_video_storage_resolver_defaults_ttl_and_opt_in() {
        // Privacy defaults: storage off, public URL on, no expiry.
        let default = read_xai_imagine_storage_config(None, "video_gen");
        assert_eq!(default, XaiStorageConfig::default());
        assert!(!default.enabled);
        assert!(default.public_url);
        assert_eq!(default.expires_after, None);

        let enabled = read_xai_imagine_storage_config(
            Some(&json!({
                "video_gen": {"xai": {"storage": {
                    "enabled": true, "public_url": false, "expires_after": 3600
                }}}
            })),
            "video_gen",
        );
        assert_eq!(
            enabled,
            XaiStorageConfig {
                enabled: true,
                public_url: false,
                expires_after: Some(3600),
            }
        );

        // The image section resolves through the same shared fn.
        let image = read_xai_imagine_storage_config(
            Some(&json!({
                "image_gen": {"xai": {"storage": {"enabled": true}}}
            })),
            "image_gen",
        );
        assert!(image.enabled && image.public_url && image.expires_after.is_none());

        // TTL: capped at 30 days; invalid positive input falls
        // back to two days; explicit null stays unset.
        let ttl_of = |value: Value| {
            read_xai_imagine_storage_config(
                Some(&json!({
                    "video_gen": {"xai": {"storage": {
                        "enabled": true, "expires_after": value
                    }}}
                })),
                "video_gen",
            )
            .expires_after
        };
        assert_eq!(ttl_of(json!(99_999_999)), Some(2_592_000));
        assert_eq!(ttl_of(json!("soon")), Some(172_800));
        assert_eq!(ttl_of(json!(0)), Some(172_800));
        assert_eq!(ttl_of(json!(-5)), Some(172_800));
        assert_eq!(ttl_of(Value::Null), None);

        // storage_options are sent only after opt-in, with the
        // upstream filename shape and optional TTL.
        assert!(
            build_xai_storage_options(&XaiStorageConfig::default(), "hermes-xai-video", "mp4")
                .is_none()
        );
        let opts = build_xai_storage_options(
            &XaiStorageConfig {
                enabled: true,
                public_url: true,
                expires_after: None,
            },
            "hermes-xai-video",
            "mp4",
        )
        .expect("enabled storage builds options");
        let filename = opts["filename"].as_str().expect("filename");
        assert!(filename.starts_with("hermes-xai-video-"), "{filename}");
        assert!(filename.ends_with(".mp4"), "{filename}");
        assert_eq!(opts["public_url"], true, "{opts}");
        assert!(opts.get("expires_after").is_none(), "{opts}");
        let opts = build_xai_storage_options(
            &XaiStorageConfig {
                enabled: true,
                public_url: false,
                expires_after: Some(3600),
            },
            "hermes-xai-video",
            "mp4",
        )
        .expect("enabled storage builds options");
        assert_eq!(opts["expires_after"], 3600, "{opts}");
        assert_eq!(opts["public_url"], false, "{opts}");
    }

    #[tokio::test]
    async fn xai_storage_enabled_flags_and_safe_result_fields() {
        let dir = tempfile::tempdir().unwrap();

        // Opted-in extend: storage_options ride the wire, only
        // allowlisted file-output fields surface, provider store
        // secrets never appear, and the first-use notice lands.
        let fake = ScriptedTransport::new(vec![
            json_resp(200, json!({"request_id": "req-store"})),
            json_resp(
                200,
                json!({
                    "status": "done",
                    "model": "grok-imagine-video",
                    "video": {
                        "url": "https://cdn.example.test/tmp.mp4?sig=tmpsecret",
                        "duration": 6,
                        "file_output": {
                            "public_url": "https://storage.example.test/pub/out.mp4",
                            "filename": "hermes-xai-video-out.mp4",
                            "expires_at": "2030-01-01T00:00:00Z",
                            "public_url_expires_at": "2031-01-01T00:00:00Z",
                            "public_url_error": "no-error",
                            "storage_error": "soft-note",
                            "api_key": "STORESECRETKEY",
                            "store_token": "STORESECRETTOKEN"
                        }
                    }
                }),
            ),
        ]);
        let mut cfg = xai_edit_config(fake.clone(), dir.path(), public_dns());
        cfg.xai_storage = XaiStorageConfig {
            enabled: true,
            public_url: true,
            expires_after: Some(3600),
        };
        let out = xai_video_extend_handler(cfg)(json!({
            "prompt": "continue the wave",
            "video_url": "https://cdn.example.test/in.mp4"
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["storage_enabled"], true, "{out}");
        assert_eq!(out["operation"], "extend", "{out}");
        assert_eq!(
            out["public_url"], "https://storage.example.test/pub/out.mp4",
            "{out}"
        );
        assert_eq!(out["expires_at"], "2030-01-01T00:00:00Z", "{out}");
        assert_eq!(out["storage_error"], "soft-note", "{out}");
        assert!(out.get("api_key").is_none(), "store key filtered: {out}");
        assert!(
            out.get("store_token").is_none(),
            "store token filtered: {out}"
        );
        let rendered = out.to_string();
        assert!(!rendered.contains("STORESECRETKEY"), "{out}");
        assert!(!rendered.contains("STORESECRETTOKEN"), "{out}");
        assert!(!rendered.contains("xai-test-secret"), "{out}");
        assert_eq!(
            out["temporary_url"], "https://cdn.example.test/tmp.mp4?sig=tmpsecret",
            "distinct validated temporary URL is reported: {out}"
        );
        let captured = fake.captured();
        match &captured[0].body {
            HttpBody::Json(v) => {
                let opts = &v["storage_options"];
                assert_eq!(opts["public_url"], true, "{v}");
                assert_eq!(opts["expires_after"], 3600, "{v}");
                let filename = opts["filename"].as_str().expect("filename");
                assert!(filename.starts_with("hermes-xai-video-"), "{filename}");
                assert!(filename.ends_with(".mp4"), "{filename}");
            }
            other => panic!("expected JSON, got {other:?}"),
        }
        let notice_text = std::fs::read_to_string(dir.path().join(".xai-storage-notice"))
            .expect("first-use notice written");
        assert!(notice_text.contains("public URL"), "{notice_text}");
        assert!(notice_text.contains("billed"), "{notice_text}");
        assert!(
            notice_text.contains("video_gen.xai.storage.enabled"),
            "{notice_text}"
        );

        // Default (opt-out) config sends no storage_options.
        let fake = ScriptedTransport::new(vec![
            json_resp(200, json!({"request_id": "req-plain"})),
            xai_done_video(),
        ]);
        let out = xai_video_edit_handler(xai_edit_config(fake.clone(), dir.path(), public_dns()))(
            json!({
                "prompt": "make it night",
                "video_url": "https://cdn.example.test/in.mp4"
            }),
        )
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["storage_enabled"], false, "{out}");
        match &fake.captured()[0].body {
            HttpBody::Json(v) => {
                assert!(
                    v.get("storage_options").is_none(),
                    "opt-out sends nothing: {v}"
                )
            }
            other => panic!("expected JSON, got {other:?}"),
        }
    }
}
