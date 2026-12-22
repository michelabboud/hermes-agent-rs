//! Krea image generation (`krea`): asynchronous submit -> poll ->
//! result-URL flow (upstream Python `plugins/image_gen/krea`). Krea 2
//! takes style references; Krea 3 edits its reference images; the
//! optional Enhance pass upscales the native result best-effort.

use std::path::Path;
use std::time::Duration;

use hermes_media::MediaError;
use hermes_media::image_gen::{ImageGenRequest, ImageGenResult, ImageOutput, resolve_aspect_ratio};
use hermes_media::transport::{
    HttpBody, HttpRequest, HttpTransport, auth_header, join_url, validate_base_url,
};
use serde_json::{Value, json};

use super::{ImageGenToolConfig, ProviderEndpoint, encode_base64};

/// Upstream provider id.
pub(super) const PROVIDER_ID: &str = "krea";
/// Default API base (upstream `BASE_URL`).
pub(super) const DEFAULT_BASE_URL: &str = "https://api.krea.ai";
/// Default model (upstream `DEFAULT_MODEL`).
pub(super) const DEFAULT_MODEL: &str = "krea-2-medium";
/// Upstream `_USER_AGENT`.
const USER_AGENT: &str = "Hermes-Agent/1.0 (krea-image-gen)";
/// Upstream `DEFAULT_RESOLUTION` (text payloads in this task).
const DEFAULT_RESOLUTION: &str = "1K";
/// Submit budget (upstream `post_json(..., timeout=30)`).
const SUBMIT_TIMEOUT: Duration = Duration::from_secs(30);
/// Per-poll GET budget (upstream `requests.get(..., timeout=30)`).
const POLL_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// First poll delay (upstream `_POLL_INITIAL_INTERVAL`).
const POLL_INITIAL_INTERVAL: Duration = Duration::from_secs(2);
/// Poll delay cap (upstream `_POLL_MAX_INTERVAL`).
const POLL_MAX_INTERVAL: Duration = Duration::from_secs(5);
/// Poll delay multiplier (upstream `_POLL_BACKOFF`).
const POLL_BACKOFF: f64 = 1.3;
/// Absolute poll deadline (upstream `_POLL_TIMEOUT_SECONDS`).
const POLL_DEADLINE: Duration = Duration::from_secs(180);
/// Transient poll statuses worth retrying (upstream
/// `_RETRYABLE_POLL_STATUSES`); other non-2xx polls fail fast.
const RETRYABLE_POLL_STATUSES: [u16; 8] = [408, 409, 425, 429, 500, 502, 503, 504];
/// Response JSON cap, mirroring the Meta envelope precedent.
const MAX_RESPONSE_BYTES: usize = 50 * 1024 * 1024;
/// Krea 2 default style-reference strength (upstream
/// `_DEFAULT_STYLE_REFERENCE_STRENGTH`).
const DEFAULT_STYLE_REFERENCE_STRENGTH: f64 = 0.6;
/// Max Krea 2 style references (upstream `_MAX_STYLE_REFERENCES`).
pub(super) const MAX_STYLE_REFERENCES: usize = 10;
/// Total local-reference byte budget before base64 (upstream
/// `_MAX_LOCAL_REFERENCE_BYTES`).
const MAX_LOCAL_REFERENCE_BYTES: usize = 3 * 1024 * 1024;
/// Valid Krea 2 creativity values (upstream `_VALID_CREATIVITY`).
const VALID_CREATIVITY: [&str; 4] = ["raw", "low", "medium", "high"];
/// Krea 2 generative sliders (upstream `_K2_SLIDERS`).
const K2_SLIDERS: [&str; 3] = ["intensity", "complexity", "movement"];
/// Krea 3 resolutions (upstream `_KREA3_RESOLUTIONS`).
const KREA3_RESOLUTIONS: [&str; 2] = ["1K", "2K"];
/// Max Krea 3 reference images (upstream `_MAX_KREA3_REFERENCE_IMAGES`).
pub(super) const MAX_KREA3_REFERENCE_IMAGES: usize = 4;
/// Enhance submit path (upstream `_ENHANCE_PATH`).
const ENHANCE_PATH: &str = "/generate/enhance/krea/enhance";
/// Enhance scale factor (upstream `_ENHANCE_SCALE_FACTOR`).
const ENHANCE_SCALE_FACTOR: u32 = 2;
/// Percent-encode one path segment: RFC 3986 unreserved bytes
/// pass through, everything else becomes uppercase `%XX`, so a
/// vendor-supplied job id cannot alter the poll URL's path or
/// query (mirrors the DeepInfra precedent).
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

/// Flatten and bound vendor-supplied text (job ids, statuses,
/// error payloads) before it reaches an error detail: control
/// characters become spaces, whitespace collapses, and the
/// result is capped at 300 characters.
pub(super) fn clean_error_text(text: &str) -> String {
    text.chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(300)
        .collect()
}

/// Catalog submit paths (upstream `_MODELS` `path` values).
const MODEL_PATHS: [(&str, &str); 4] = [
    ("krea-3", "/generate/image/krea/krea-3"),
    ("krea-2-medium", "/generate/image/krea/krea-2/medium"),
    ("krea-2-large", "/generate/image/krea/krea-2/large"),
    (
        "krea-2-medium-turbo",
        "/generate/image/krea/krea-2/medium-turbo",
    ),
];

/// Upstream model precedence: explicit caller model, then the
/// configured endpoint model (`KREA_IMAGE_MODEL` env resolved over
/// config by the registering layer, else `image_gen.krea.model`,
/// else `image_gen.model`), then the default. First known id wins;
/// unknown ids fall through to the default, never sent verbatim.
pub(super) fn resolve_model(explicit: Option<&str>, configured: Option<&str>) -> &'static str {
    for candidate in [explicit, configured] {
        if let Some(id) = candidate.map(str::trim)
            && let Some((known, _)) = MODEL_PATHS.iter().find(|(known, _)| *known == id)
        {
            return known;
        }
    }
    DEFAULT_MODEL
}

fn model_path(model: &str) -> &'static str {
    MODEL_PATHS
        .iter()
        .find(|(id, _)| *id == model)
        .map_or("/generate/image/krea/krea-2/medium", |(_, path)| path)
}

/// Advertised reference cap for the model the endpoint pin resolves
/// to (upstream `capabilities()`): Krea 3 edits at most four
/// references; every Krea 2 tier takes ten style references.
pub(super) fn advertised_max_references(configured: Option<&str>) -> usize {
    if resolve_model(None, configured) == "krea-3" {
        MAX_KREA3_REFERENCE_IMAGES
    } else {
        MAX_STYLE_REFERENCES
    }
}

/// Krea generation knobs parsed from tool args by the payload layer
/// (upstream `generate()` kwargs). Absent or invalid values fall back
/// to the upstream defaults inside the payload builders.
#[derive(Debug, Clone, Default)]
pub(super) struct KreaOptions {
    pub(super) creativity: Option<String>,
    pub(super) thinking: Option<String>,
    pub(super) resolution: Option<String>,
    pub(super) seed: Option<i64>,
    pub(super) intensity: Option<i64>,
    pub(super) complexity: Option<i64>,
    pub(super) movement: Option<i64>,
    pub(super) styles: Option<Value>,
    pub(super) moodboards: Option<Value>,
    pub(super) image_style_references: Vec<Value>,
}

/// Successful Krea generation plus the upstream `extra` envelope
/// fields (`job_id`, `resolution`, `upscaled`, ...) the payload
/// layer merges into the result envelope.
pub(super) struct KreaOutcome {
    pub(super) result: ImageGenResult,
    pub(super) extras: Value,
}

/// Hermes abstract ratio -> Krea enum (upstream `_ASPECT_MAP`).
fn krea_aspect(aspect: &str) -> &'static str {
    match resolve_aspect_ratio(Some(aspect)) {
        "square" => "1:1",
        "portrait" => "9:16",
        _ => "16:9",
    }
}

fn krea_headers(api_key: &Option<String>) -> Vec<(String, String)> {
    let mut headers = auth_header(api_key);
    headers.push(("User-Agent".into(), USER_AGENT.into()));
    headers
}

/// Source strings in argument order (upstream
/// `collect_source_images`): primary `image_url` first, then
/// references, trimmed with blanks dropped. Deduplication and caps
/// are per-model below; sources arrive raw (uninlined) because the
/// Krea local budget must be enforced before encoding.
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

fn dedup_strings(sources: Vec<String>) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    sources
        .into_iter()
        .filter(|source| seen.insert(source.clone()))
        .collect()
}

/// Python truthiness for a JSON value (legacy reference items).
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

/// Krea 2 style references (upstream `_collect_style_refs`): primary
/// and reference strings first, then legacy `image_style_references`
/// items (strings trimmed, other truthy items passed through);
/// string references deduped in order, capped at ten.
fn collect_style_refs(request: &ImageGenRequest, options: &KreaOptions) -> Vec<Value> {
    let mut refs: Vec<Value> = collect_sources(request)
        .into_iter()
        .map(Value::String)
        .collect();
    for legacy in &options.image_style_references {
        match legacy {
            Value::String(text) => {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    refs.push(Value::String(trimmed.to_string()));
                }
            }
            other if json_truthy(other) => refs.push(other.clone()),
            _ => {}
        }
    }
    let mut seen = std::collections::HashSet::new();
    let mut deduped = Vec::new();
    for reference in refs {
        if let Value::String(text) = &reference
            && !seen.insert(text.clone())
        {
            continue;
        }
        deduped.push(reference);
    }
    deduped.truncate(MAX_STYLE_REFERENCES);
    deduped
}

/// Coerce `creativity` to a valid Krea value; default `medium`
/// (upstream `_resolve_creativity` without the config leg, which
/// this build does not plumb into the tool config).
fn resolve_creativity(value: Option<&str>) -> &'static str {
    value
        .and_then(|candidate| {
            let lowered = candidate.trim().to_ascii_lowercase();
            VALID_CREATIVITY
                .iter()
                .find(|known| **known == lowered)
                .copied()
        })
        .unwrap_or("medium")
}

fn slider_value(options: &KreaOptions, name: &str) -> Option<i64> {
    match name {
        "intensity" => options.intensity,
        "complexity" => options.complexity,
        "movement" => options.movement,
        _ => None,
    }
}

/// Remote sources pass through untouched (upstream
/// `_REMOTE_REFERENCE_PREFIXES`, case-insensitive); everything else
/// is a local path to inline.
fn is_remote_source(source: &str) -> bool {
    let lowered = source.to_ascii_lowercase();
    lowered.starts_with("http://")
        || lowered.starts_with("https://")
        || lowered.starts_with("data:")
}

/// MIME type by file extension (upstream
/// `mimetypes.guess_type(path.name)`), defaulting to PNG.
fn mime_for_source(source: &str) -> &'static str {
    match Path::new(source)
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("bmp") => "image/bmp",
        Some("svg") => "image/svg+xml",
        Some("avif") => "image/avif",
        Some("tif" | "tiff") => "image/tiff",
        _ => "image/png",
    }
}

/// Inline one local source as a data URI under the shared budget
/// (upstream `_inline_local_images` per-file step): reads at most
/// the remaining budget plus one byte, so an over-budget total is
/// refused by length instead of by stat. Returns the data URI and
/// the raw byte count read.
async fn inline_one_local(
    profile_home: &Path,
    source: &str,
    total_so_far: usize,
) -> Result<(String, usize), MediaError> {
    let remaining = MAX_LOCAL_REFERENCE_BYTES - total_so_far;
    let bytes = super::read_confined_source_bounded(profile_home, source, remaining)
        .await
        .map_err(MediaError::InvalidArgument)?;
    if bytes.len() > remaining {
        return Err(MediaError::InvalidArgument(
            "Local reference images total over 3 MB; resize them or pass public URLs".into(),
        ));
    }
    let len = bytes.len();
    Ok((
        format!(
            "data:{};base64,{}",
            mime_for_source(source),
            encode_base64(&bytes)
        ),
        len,
    ))
}

/// Inline local style-reference objects (upstream
/// `_inline_local_images`): remote URLs pass through, local `url`
/// values become data URIs with sibling keys (e.g. `strength`)
/// preserved, non-object items pass through unchanged.
async fn inline_style_refs(
    profile_home: &Path,
    refs: Vec<Value>,
) -> Result<Vec<Value>, MediaError> {
    let mut total = 0usize;
    let mut out = Vec::with_capacity(refs.len());
    for reference in refs {
        let source = match &reference {
            Value::Object(map) => map.get("url").and_then(Value::as_str).map(str::to_string),
            Value::String(text) => Some(text.clone()),
            _ => None,
        };
        let Some(source) = source else {
            out.push(reference);
            continue;
        };
        if is_remote_source(&source) {
            out.push(reference);
            continue;
        }
        let (uri, len) = inline_one_local(profile_home, &source, total).await?;
        total += len;
        match reference {
            Value::Object(mut map) => {
                map.insert("url".into(), Value::String(uri));
                out.push(Value::Object(map));
            }
            Value::String(_) => out.push(Value::String(uri)),
            other => out.push(other),
        }
    }
    Ok(out)
}

/// Inline local Krea 3 source strings to data URIs; remote strings
/// pass through (upstream `_inline_local_images` string case).
async fn inline_image_urls(
    profile_home: &Path,
    sources: Vec<String>,
) -> Result<Vec<String>, MediaError> {
    let mut total = 0usize;
    let mut out = Vec::with_capacity(sources.len());
    for source in sources {
        if is_remote_source(&source) {
            out.push(source);
            continue;
        }
        let (uri, len) = inline_one_local(profile_home, &source, total).await?;
        total += len;
        out.push(uri);
    }
    Ok(out)
}

/// Krea 2 request body (upstream `_build_payload`): style references
/// are wrapped as `{url, strength}` objects (bare strings get the
/// recommended 0.6 strength; legacy objects pass through), locals
/// inlined under the shared 3 MiB budget, moodboards capped at one,
/// styles passthrough capped at the style-reference limit.
/// This build wires direct Krea only (the managed Nous gateway is
/// refused at the payload layer and arrives with F4), so the
/// managed styles/moodboards refusal has no managed path to bind
/// to here; direct payloads pass both through as upstream does.
async fn build_krea2_payload(
    profile_home: &Path,
    prompt: &str,
    aspect: &str,
    request: &ImageGenRequest,
    options: &KreaOptions,
) -> Result<Value, MediaError> {
    let mut payload = json!({
        "prompt": prompt,
        "aspect_ratio": krea_aspect(aspect),
        "resolution": DEFAULT_RESOLUTION,
        "creativity": resolve_creativity(options.creativity.as_deref()),
    });
    if let Some(seed) = options.seed.or(request.seed) {
        payload["seed"] = json!(seed);
    }
    for slider in K2_SLIDERS {
        if let Some(value) =
            slider_value(options, slider).filter(|value| (-100..=100).contains(value))
        {
            payload[slider] = json!(value);
        }
    }
    if let Some(styles) = &options.styles {
        // Bound passthrough at the style-reference cap.
        payload["styles"] = match styles.as_array() {
            Some(items) => json!(
                items
                    .iter()
                    .take(MAX_STYLE_REFERENCES)
                    .cloned()
                    .collect::<Vec<_>>()
            ),
            None => styles.clone(),
        };
    }
    if let Some(moodboards) = &options.moodboards
        && let Some(first) = moodboards.as_array().and_then(|items| items.first())
    {
        payload["moodboards"] = json!([first.clone()]);
    }
    let refs = collect_style_refs(request, options);
    if !refs.is_empty() {
        let wrapped: Vec<Value> = refs
            .into_iter()
            .map(|reference| match reference {
                Value::String(url) => {
                    json!({"url": url, "strength": DEFAULT_STYLE_REFERENCE_STRENGTH})
                }
                other => other,
            })
            .collect();
        let inlined = inline_style_refs(profile_home, wrapped).await?;
        payload["image_style_references"] = Value::Array(inlined);
    }
    Ok(payload)
}

/// Krea 3 request body (upstream `_krea3_payload`): sources are
/// deduplicated and capped at four, then inlined; an edit sends
/// `image_urls` and omits `aspect_ratio` so Krea keeps the source
/// framing, while text-only sends the mapped aspect ratio.
async fn build_krea3_payload(
    profile_home: &Path,
    prompt: &str,
    aspect: &str,
    request: &ImageGenRequest,
    options: &KreaOptions,
) -> Result<Value, MediaError> {
    let sources: Vec<String> = dedup_strings(collect_sources(request))
        .into_iter()
        .take(MAX_KREA3_REFERENCE_IMAGES)
        .collect();
    let image_urls = inline_image_urls(profile_home, sources).await?;
    let requested = options
        .resolution
        .as_deref()
        .unwrap_or("")
        .trim()
        .to_ascii_uppercase();
    let resolution = if KREA3_RESOLUTIONS.contains(&requested.as_str()) {
        requested
    } else {
        DEFAULT_RESOLUTION.to_string()
    };
    let thinking_mode = if options.thinking.as_deref().map(str::trim) == Some("high") {
        "high"
    } else {
        "fast"
    };
    let mut payload = json!({
        "prompt": prompt,
        "resolution": resolution,
        "thinking_mode": thinking_mode,
    });
    if image_urls.is_empty() {
        payload["aspect_ratio"] = json!(krea_aspect(aspect));
    } else {
        payload["image_urls"] = json!(image_urls);
    }
    if let Some(seed) = options.seed.or(request.seed) {
        payload["seed"] = json!(seed);
    }
    Ok(payload)
}

/// Krea Enhance on `image_url` -> enhanced URL, or `None` on any
/// failure (upstream `_enhance_image`, best-effort: an upscale
/// failure must never destroy an already-successful generation).
async fn enhance_image(
    transport: &dyn HttpTransport,
    base_url: &str,
    api_key: &Option<String>,
    image_url: &str,
    prompt: &str,
    initial_interval: Duration,
) -> Option<String> {
    let req = HttpRequest {
        method: "POST".into(),
        url: join_url(base_url, ENHANCE_PATH),
        headers: krea_headers(api_key),
        body: HttpBody::Json(json!({
            "image_url": image_url,
            "image_scaling_factor": ENHANCE_SCALE_FACTOR,
            "prompt": prompt,
        })),
    };
    let outcome = tokio::time::timeout(
        SUBMIT_TIMEOUT,
        transport.execute_limited(&req, MAX_RESPONSE_BYTES),
    )
    .await;
    let resp = outcome.ok()?.ok()?;
    if !(200..300).contains(&resp.status) {
        return None;
    }
    let submitted: Value = serde_json::from_slice(&resp.body).ok()?;
    let job_id = submitted
        .get("job_id")
        .and_then(Value::as_str)
        .filter(|job_id| !job_id.is_empty())?;
    let job = poll_krea_job(
        transport,
        base_url,
        api_key,
        job_id,
        initial_interval,
        POLL_DEADLINE,
    )
    .await
    .ok()?;
    if matches!(
        job.get("status").and_then(Value::as_str),
        Some("failed" | "cancelled")
    ) {
        return None;
    }
    extract_result_url(&job)
}

/// Terminal backstop (upstream `_is_terminal`): a truthy
/// `completed_at` ends the poll even for an unfamiliar status enum.
fn is_terminal(job: &Value) -> bool {
    let status_terminal = matches!(
        job.get("status").and_then(Value::as_str),
        Some("completed" | "failed" | "cancelled")
    );
    let completed_at = match job.get("completed_at") {
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Bool(b)) => *b,
        Some(Value::Null) | None => false,
        Some(_) => true,
    };
    status_terminal || completed_at
}

/// First result URL (upstream `_extract_result_url`): the first
/// non-blank `result.urls[]` entry, else `result.url`. Bearer of
/// surrounding whitespace is trimmed like upstream.
fn extract_result_url(job: &Value) -> Option<String> {
    let result = job.get("result")?.as_object()?;
    if let Some(urls) = result.get("urls").and_then(Value::as_array) {
        for candidate in urls {
            if let Some(url) = candidate.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                return Some(url.to_string());
            }
        }
    }
    result
        .get("url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// Result URL of a terminal job, or its typed failure (upstream
/// `_terminal_result_url`): failed -> api_error detail, cancelled
/// -> cancelled detail, missing result/URL -> empty-response detail
/// (the payload layer maps the Krea detail shapes to error types).
fn terminal_result_url(job: &Value, job_id: &str) -> Result<String, MediaError> {
    let job_id = clean_error_text(job_id);
    match job.get("status").and_then(Value::as_str) {
        Some("failed") => {
            let detail = clean_error_text(&match job.get("result").and_then(|r| r.get("error")) {
                Some(Value::String(s)) if !s.is_empty() => s.clone(),
                Some(other) => other.to_string(),
                None => "unknown error".to_string(),
            });
            Err(MediaError::invalid_response(
                PROVIDER_ID,
                format!("Krea job {job_id} failed: {detail}"),
            ))
        }
        Some("cancelled") => Err(MediaError::invalid_response(
            PROVIDER_ID,
            format!("Krea job {job_id} was cancelled"),
        )),
        _ => {
            if !matches!(job.get("result"), Some(Value::Object(_))) {
                return Err(MediaError::invalid_response(
                    PROVIDER_ID,
                    "Krea job completed but result was missing",
                ));
            }
            extract_result_url(job).ok_or_else(|| {
                MediaError::invalid_response(PROVIDER_ID, "Krea result contained no image URL")
            })
        }
    }
}

/// Poll `GET /jobs/{job_id}` until terminal (upstream
/// `_poll_krea_job` main path): sleep-then-GET each round, delay
/// backed off by 1.3 capped at 5s, absolute monotonic deadline.
/// Only transient statuses and transport/JSON hiccups retry (until
/// the deadline); permanent HTTP statuses fail fast. A known job id
/// is never resubmitted from here.
async fn poll_krea_job(
    transport: &dyn HttpTransport,
    base_url: &str,
    api_key: &Option<String>,
    job_id: &str,
    initial_interval: Duration,
    deadline_span: Duration,
) -> Result<Value, MediaError> {
    let job_url = join_url(
        base_url,
        &format!("/jobs/{}", percent_encode_path_segment(job_id)),
    );
    let display_job_id = clean_error_text(job_id);
    let headers = krea_headers(api_key);
    let deadline = std::time::Instant::now() + deadline_span;
    let mut interval = initial_interval;
    let mut last_status: Option<String> = None;
    loop {
        tokio::time::sleep(interval).await;
        interval = interval.mul_f64(POLL_BACKOFF).min(POLL_MAX_INTERVAL);
        let req = HttpRequest {
            method: "GET".into(),
            url: job_url.clone(),
            headers: headers.clone(),
            body: HttpBody::Empty,
        };
        let outcome = tokio::time::timeout(
            POLL_REQUEST_TIMEOUT,
            transport.execute_limited(&req, MAX_RESPONSE_BYTES),
        )
        .await;
        let resp = match outcome {
            Ok(Ok(resp)) => resp,
            Ok(Err(error)) => {
                if std::time::Instant::now() >= deadline {
                    return Err(MediaError::invalid_response(
                        PROVIDER_ID,
                        format!("Krea poll timed out for job {display_job_id}: {error}"),
                    ));
                }
                continue;
            }
            Err(_) => {
                if std::time::Instant::now() >= deadline {
                    return Err(MediaError::invalid_response(
                        PROVIDER_ID,
                        format!(
                            "Krea poll timed out for job {display_job_id}: request timed out after {}s",
                            POLL_REQUEST_TIMEOUT.as_secs()
                        ),
                    ));
                }
                continue;
            }
        };
        if !(200..300).contains(&resp.status) {
            let status = resp.status;
            if RETRYABLE_POLL_STATUSES.contains(&status) && std::time::Instant::now() < deadline {
                continue;
            }
            return Err(MediaError::invalid_response(
                PROVIDER_ID,
                format!("Krea poll failed ({status}) for job {display_job_id}"),
            ));
        }
        let job: Value = match serde_json::from_slice(&resp.body) {
            Ok(job) => job,
            Err(error) => {
                if std::time::Instant::now() >= deadline {
                    return Err(MediaError::invalid_response(
                        PROVIDER_ID,
                        format!(
                            "Krea poll returned invalid JSON for job {display_job_id}: {error}"
                        ),
                    ));
                }
                continue;
            }
        };
        if let Some(status) = job.get("status").and_then(Value::as_str) {
            last_status = Some(clean_error_text(status));
        }
        if is_terminal(&job) {
            return Ok(job);
        }
        if std::time::Instant::now() >= deadline {
            return Err(MediaError::invalid_response(
                PROVIDER_ID,
                format!(
                    "Krea job {display_job_id} did not complete within {}s (last status: {})",
                    deadline_span.as_secs(),
                    last_status.as_deref().unwrap_or("unknown")
                ),
            ));
        }
    }
}

/// Generate one Krea image. Sources arrive raw from the payload
/// layer and are inlined here under the Krea budget (style
/// references for Krea 2, edits for Krea 3); when the caller asked
/// for an upscale, the best-effort Enhance pass runs on the native
/// result and its failure retains the native image.
pub(super) async fn generate_krea(
    config: &ImageGenToolConfig,
    endpoint: &ProviderEndpoint,
    request: &ImageGenRequest,
    options: &KreaOptions,
) -> Result<KreaOutcome, MediaError> {
    let prompt = request.prompt.trim();
    if prompt.is_empty() {
        return Err(MediaError::InvalidArgument("image prompt is empty".into()));
    }
    let aspect = resolve_aspect_ratio(request.aspect_ratio.as_deref());
    let model = resolve_model(request.model.as_deref(), endpoint.model.as_deref());
    let base = validate_base_url(if endpoint.base_url.trim().is_empty() {
        DEFAULT_BASE_URL
    } else {
        endpoint.base_url.trim()
    })?;
    let payload = if model == "krea-3" {
        build_krea3_payload(&config.profile_home, prompt, aspect, request, options).await?
    } else {
        build_krea2_payload(&config.profile_home, prompt, aspect, request, options).await?
    };
    let submit = HttpRequest {
        method: "POST".into(),
        url: join_url(&base, model_path(model)),
        headers: krea_headers(&endpoint.api_key),
        body: HttpBody::Json(payload.clone()),
    };
    let resp = match tokio::time::timeout(
        SUBMIT_TIMEOUT,
        config
            .transport
            .execute_limited(&submit, MAX_RESPONSE_BYTES),
    )
    .await
    {
        Ok(resp) => resp?,
        Err(_) => {
            return Err(MediaError::invalid_response(
                PROVIDER_ID,
                format!("Krea submit timed out ({}s)", SUBMIT_TIMEOUT.as_secs()),
            ));
        }
    };
    resp.require_success(PROVIDER_ID)?;
    let submitted: Value = serde_json::from_slice(&resp.body).map_err(|e| {
        MediaError::invalid_response(
            PROVIDER_ID,
            format!("Krea returned invalid JSON on submit: {e}"),
        )
    })?;
    let job_id = submitted
        .get("job_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            MediaError::invalid_response(PROVIDER_ID, "Krea submit response missing job_id")
        })?
        .to_string();
    // Test configs shrink the FAL poll cadence to zero; production
    // keeps the upstream 2s initial delay. The deadline stays the
    // absolute upstream 180s either way.
    let initial_interval = if config.poll_interval.is_zero() {
        Duration::ZERO
    } else {
        POLL_INITIAL_INTERVAL
    };
    let job = poll_krea_job(
        config.transport.as_ref(),
        &base,
        &endpoint.api_key,
        &job_id,
        initial_interval,
        POLL_DEADLINE,
    )
    .await?;
    let native_url = terminal_result_url(&job, &job_id)?;
    // Enhance pass — best-effort: failure falls back to the native image.
    let mut url = native_url.clone();
    let mut upscaled = false;
    if request.upscale
        && let Some(enhanced) = enhance_image(
            config.transport.as_ref(),
            &base,
            &endpoint.api_key,
            &native_url,
            prompt,
            initial_interval,
        )
        .await
    {
        url = enhanced;
        upscaled = true;
    }
    let mut extras = serde_json::Map::new();
    extras.insert("job_id".into(), json!(clean_error_text(&job_id)));
    extras.insert(
        "resolution".into(),
        payload
            .get("resolution")
            .cloned()
            .unwrap_or_else(|| json!(DEFAULT_RESOLUTION)),
    );
    extras.insert("upscaled".into(), json!(upscaled));
    if let Some(value) = payload.get("aspect_ratio") {
        extras.insert("krea_aspect_ratio".into(), value.clone());
    }
    if let Some(value) = payload.get("creativity") {
        extras.insert("creativity".into(), value.clone());
    }
    if let Some(value) = payload.get("thinking_mode") {
        extras.insert("thinking_mode".into(), value.clone());
    }
    if upscaled {
        extras.insert("upscale_factor".into(), json!(ENHANCE_SCALE_FACTOR));
    }
    if let Some(Value::String(completed_at)) = job.get("completed_at") {
        extras.insert("completed_at".into(), json!(clean_error_text(completed_at)));
    }
    Ok(KreaOutcome {
        result: ImageGenResult {
            image: ImageOutput::Url(url),
            model: model.to_string(),
            provider: PROVIDER_ID.to_string(),
            aspect_ratio: aspect.to_string(),
            upscaled,
            revised_prompt: None,
            size: None,
            quality: None,
        },
        extras: Value::Object(extras),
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
    use crate::image_generate::{ImageGenToolConfig, ProviderEndpoint, image_generate_handler};

    use super::{
        extract_result_url, is_terminal, percent_encode_path_segment, poll_krea_job,
        terminal_result_url,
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

    fn bytes_resp(status: u16, content_type: &str, body: Vec<u8>) -> HttpResponse {
        HttpResponse {
            status,
            headers: vec![("content-type".into(), content_type.into())],
            body,
        }
    }

    fn public_resolver() -> Arc<crate::url_guard::DnsResolver> {
        Arc::new(|_host: String| {
            Box::pin(async move { Ok(vec!["93.184.216.34".parse().unwrap()]) })
        })
    }

    fn krea_config(
        transport: Arc<ScriptedTransport>,
        profile: &Path,
        selection: &str,
        model: Option<&str>,
    ) -> ImageGenToolConfig {
        let mut providers = HashMap::new();
        providers.insert(
            "krea".to_string(),
            ProviderEndpoint {
                api_key: Some("krea-test-key".into()),
                base_url: "https://api.krea.test".into(),
                model: model.map(str::to_string),
            },
        );
        ImageGenToolConfig {
            providers,
            default_provider: Some(selection.into()),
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

    fn posts(captured: &[HttpRequest]) -> usize {
        captured.iter().filter(|r| r.method == "POST").count()
    }

    #[tokio::test]
    async fn krea_submits_once_then_polls_until_completed() {
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![
            json_resp(200, json!({"job_id": "job-123"})),
            json_resp(200, json!({"status": "processing"})),
            json_resp(
                200,
                json!({
                    "status": "completed",
                    "completed_at": "2026-01-01T00:00:00Z",
                    "result": {"urls": ["https://cdn.example.test/krea.png"]}
                }),
            ),
            bytes_resp(200, "image/png", b"KREADATA".to_vec()),
        ]);
        let cfg = krea_config(fake.clone(), dir.path(), "krea", None);
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat", "aspect_ratio": "square"}))
            .await
            .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["provider"], "krea");
        assert_eq!(out["modality"], "text");
        assert_eq!(out["model"], "krea-2-medium");
        let image_path = Path::new(out["image"].as_str().expect("image path"));
        assert!(
            image_path.starts_with(dir.path().join("cache")),
            "image {image_path:?} must stay under the profile cache"
        );
        assert_eq!(std::fs::read(image_path).unwrap(), b"KREADATA".to_vec());
        assert!(
            !out.to_string().contains("krea-test-key"),
            "key must never surface in the envelope: {out}"
        );

        let captured = fake.captured();
        assert_eq!(captured.len(), 4, "{captured:?}");
        assert_eq!(posts(&captured), 1, "exactly one submit: {captured:?}");
        assert_eq!(captured[0].method, "POST");
        assert_eq!(
            captured[0].url,
            "https://api.krea.test/generate/image/krea/krea-2/medium"
        );
        assert!(
            captured[0].headers.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("authorization")
                    && v.starts_with("Bearer ")
                    && v.contains("krea-test-key")
            }),
            "resolved endpoint key must be sent: {:?}",
            captured[0].headers
        );
        assert!(
            captured[0].headers.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("user-agent") && v == "Hermes-Agent/1.0 (krea-image-gen)"
            }),
            "Krea user agent must be sent: {:?}",
            captured[0].headers
        );
        match &captured[0].body {
            HttpBody::Json(body) => {
                assert_eq!(body["prompt"], "a cat");
                assert_eq!(body["aspect_ratio"], "1:1");
                assert_eq!(body["resolution"], "1K");
                assert_eq!(body["creativity"], "medium");
            }
            other => panic!("expected JSON body, got {other:?}"),
        }
        for poll in [&captured[1], &captured[2]] {
            assert_eq!(poll.method, "GET");
            assert_eq!(poll.url, "https://api.krea.test/jobs/job-123");
        }
        assert_eq!(captured[3].method, "GET");
        assert_eq!(captured[3].url, "https://cdn.example.test/krea.png");
        assert!(
            captured[3]
                .headers
                .iter()
                .all(|(k, _)| !k.eq_ignore_ascii_case("authorization")),
            "delivery download must not carry provider credentials: {:?}",
            captured[3].headers
        );
    }

    #[test]
    fn krea_vendor_text_is_flattened_and_job_ids_encoded() {
        // Job ids are percent-encoded as one path segment.
        assert_eq!(percent_encode_path_segment("job-123"), "job-123");
        assert_eq!(
            percent_encode_path_segment("a/b?c#d e"),
            "a%2Fb%3Fc%23d%20e"
        );
        // Terminal failure detail: flattened and bounded.
        let error_text = format!("boom\u{1b}[31m\n{}", "x".repeat(500));
        let job = json!({"status": "failed", "result": {"error": error_text}});
        let err = terminal_result_url(&job, "job\u{1b}/evil").unwrap_err();
        let text = err.to_string();
        assert!(!text.chars().any(|c| c.is_control()), "{text:?}");
        assert!(text.contains("failed: boom [31m"), "{text}");
        assert!(text.len() < 400, "bounded detail: {}", text.len());
    }

    #[tokio::test]
    async fn krea_terminal_failure_and_missing_job_id() {
        let dir = tempfile::tempdir().unwrap();

        // Failed job: typed api_error naming the job and provider error.
        let fake = ScriptedTransport::new(vec![
            json_resp(200, json!({"job_id": "job-9"})),
            json_resp(
                200,
                json!({"status": "failed", "result": {"error": "boom"}}),
            ),
        ]);
        let cfg = krea_config(fake.clone(), dir.path(), "krea", None);
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "api_error", "{out}");
        assert!(
            out["error"]
                .as_str()
                .unwrap_or_default()
                .contains("Krea job job-9 failed: boom"),
            "{out}"
        );
        let captured = fake.captured();
        assert_eq!(captured.len(), 2, "{captured:?}");
        assert_eq!(posts(&captured), 1, "never resubmit: {captured:?}");

        // Cancelled job: typed cancelled error.
        let fake = ScriptedTransport::new(vec![
            json_resp(200, json!({"job_id": "job-10"})),
            json_resp(200, json!({"status": "cancelled"})),
        ]);
        let cfg = krea_config(fake.clone(), dir.path(), "krea", None);
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "cancelled", "{out}");
        assert!(
            out["error"]
                .as_str()
                .unwrap_or_default()
                .contains("Krea job job-10 was cancelled"),
            "{out}"
        );
        assert_eq!(fake.captured().len(), 2);

        // Submit without job_id (absent or blank): invalid_response, no poll.
        for submit_body in [json!({}), json!({"job_id": ""}), json!({"job_id": 42})] {
            let fake = ScriptedTransport::new(vec![json_resp(200, submit_body)]);
            let cfg = krea_config(fake.clone(), dir.path(), "krea", None);
            let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
                .await
                .unwrap();
            assert_eq!(out["success"], false, "{out}");
            assert_eq!(out["error_type"], "invalid_response", "{out}");
            assert!(
                out["error"]
                    .as_str()
                    .unwrap_or_default()
                    .contains("missing job_id"),
                "{out}"
            );
            assert_eq!(fake.captured().len(), 1, "no poll without a job id");
        }
    }

    #[tokio::test]
    async fn krea3_text_payload_uses_thinking_and_portrait_ratio() {
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![
            json_resp(200, json!({"job_id": "job-77"})),
            json_resp(
                200,
                json!({
                    "status": "completed",
                    "result": {"url": "https://cdn.example.test/k3.png"}
                }),
            ),
            bytes_resp(200, "image/png", b"K3DATA".to_vec()),
        ]);
        let cfg = krea_config(fake.clone(), dir.path(), "krea", Some("krea-3"));
        let out =
            image_generate_handler(cfg)(json!({"prompt": "a fox", "aspect_ratio": "portrait"}))
                .await
                .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["model"], "krea-3", "{out}");
        let image_path = Path::new(out["image"].as_str().expect("image path"));
        assert_eq!(std::fs::read(image_path).unwrap(), b"K3DATA".to_vec());

        let captured = fake.captured();
        assert_eq!(captured.len(), 3, "{captured:?}");
        assert_eq!(
            captured[0].url,
            "https://api.krea.test/generate/image/krea/krea-3"
        );
        match &captured[0].body {
            HttpBody::Json(body) => {
                assert_eq!(body["prompt"], "a fox");
                assert_eq!(body["aspect_ratio"], "9:16");
                assert_eq!(body["resolution"], "1K");
                assert_eq!(body["thinking_mode"], "fast");
                assert!(body.get("creativity").is_none(), "{body}");
                assert!(body.get("image_urls").is_none(), "{body}");
            }
            other => panic!("expected JSON body, got {other:?}"),
        }
        // result.url fallback (no urls array) drives the download.
        assert_eq!(captured[2].url, "https://cdn.example.test/k3.png");
    }

    #[tokio::test]
    async fn krea_transient_poll_status_retries_without_resubmit() {
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![
            json_resp(200, json!({"job_id": "job-5"})),
            json_resp(503, json!({"error": "busy"})),
            json_resp(
                200,
                json!({
                    "status": "completed",
                    "result": {
                        "urls": ["https://cdn.example.test/k5.png"],
                        "url": "https://cdn.example.test/other.png"
                    }
                }),
            ),
            bytes_resp(200, "image/png", b"K5DATA".to_vec()),
        ]);
        let cfg = krea_config(fake.clone(), dir.path(), "krea", None);
        // No aspect_ratio arg: upstream default is landscape -> 16:9.
        let out = image_generate_handler(cfg)(json!({"prompt": "a hill"}))
            .await
            .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["aspect_ratio"], "landscape", "{out}");
        let image_path = Path::new(out["image"].as_str().expect("image path"));
        assert_eq!(std::fs::read(image_path).unwrap(), b"K5DATA".to_vec());

        let captured = fake.captured();
        assert_eq!(captured.len(), 4, "{captured:?}");
        assert_eq!(posts(&captured), 1, "transient poll must not resubmit");
        assert_eq!(captured[1].url, "https://api.krea.test/jobs/job-5");
        assert_eq!(captured[2].url, "https://api.krea.test/jobs/job-5");
        // result.urls[0] wins over result.url.
        assert_eq!(captured[3].url, "https://cdn.example.test/k5.png");
        match &captured[0].body {
            HttpBody::Json(body) => assert_eq!(body["aspect_ratio"], "16:9"),
            other => panic!("expected JSON body, got {other:?}"),
        }
    }

    #[test]
    fn krea_extract_result_url_and_terminal_edges() {
        let job = json!({
            "status": "completed",
            "result": {
                "urls": ["  https://a.test/1.png  ", "https://a.test/2.png"],
                "url": "https://a.test/3.png"
            }
        });
        assert_eq!(
            extract_result_url(&job).as_deref(),
            Some("https://a.test/1.png")
        );
        let job = json!({
            "result": {"urls": [" ", 42], "url": "https://a.test/3.png"}
        });
        assert_eq!(
            extract_result_url(&job).as_deref(),
            Some("https://a.test/3.png")
        );
        assert_eq!(extract_result_url(&json!({"result": {"urls": []}})), None);
        assert_eq!(extract_result_url(&json!({})), None);
        assert_eq!(extract_result_url(&json!({"result": "x"})), None);

        assert!(is_terminal(&json!({"status": "completed"})));
        assert!(is_terminal(&json!({"status": "failed"})));
        assert!(is_terminal(&json!({"status": "cancelled"})));
        assert!(!is_terminal(&json!({"status": "processing"})));
        assert!(is_terminal(
            &json!({"status": "processing", "completed_at": "2026-01-01T00:00:00Z"})
        ));
        assert!(!is_terminal(
            &json!({"status": "processing", "completed_at": ""})
        ));
        assert!(!is_terminal(
            &json!({"status": "processing", "completed_at": null})
        ));
    }

    #[tokio::test]
    async fn krea_poll_deadline_names_last_status() {
        let fake = ScriptedTransport::new(
            (0..64)
                .map(|_| json_resp(200, json!({"status": "processing"})))
                .collect(),
        );
        let err = poll_krea_job(
            &*fake,
            "https://api.krea.test",
            &Some("krea-test-key".into()),
            "job-slow",
            Duration::ZERO,
            Duration::from_millis(35),
        )
        .await
        .unwrap_err();
        match &err {
            MediaError::InvalidResponse { detail, .. } => {
                assert!(detail.contains("did not complete within"), "{detail}");
                assert!(detail.contains("Krea job job-slow"), "{detail}");
                assert!(detail.contains("processing"), "{detail}");
            }
            other => panic!("expected InvalidResponse, got {other:?}"),
        }
        let captured = fake.captured();
        assert!(captured.len() >= 2, "{captured:?}");
        assert_eq!(posts(&captured), 0, "polling never submits");
        assert!(
            captured
                .iter()
                .all(|r| r.url == "https://api.krea.test/jobs/job-slow"),
            "{captured:?}"
        );
    }

    fn write_local_ref(dir: &Path, name: &str, bytes: &[u8]) -> String {
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        path.to_string_lossy().into_owned()
    }

    #[tokio::test]
    async fn krea_missing_local_source_fails_before_submit() {
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![]);
        let cfg = krea_config(fake.clone(), dir.path(), "krea", None);
        let missing = dir.path().join("not-there.png");
        let out = image_generate_handler(cfg)(json!({
            "prompt": "a cat",
            "image_url": missing.to_string_lossy()
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "invalid_image_url", "{out}");
        assert_eq!(out["provider"], "krea", "{out}");
        assert!(fake.captured().is_empty(), "refusal precedes any submit");
    }

    #[tokio::test]
    async fn krea2_style_refs_use_objects_and_caps() {
        let dir = tempfile::tempdir().unwrap();
        let png_bytes: Vec<u8> = [b"\x89PNG\r\n\x1a\n".to_vec(), vec![b'A'; 64]].concat();
        let jpg_bytes: Vec<u8> = [b"\xff\xd8\xff\xe0".to_vec(), vec![b'B'; 48]].concat();
        let src_png = write_local_ref(dir.path(), "ref1.png", &png_bytes);
        let src_jpg = write_local_ref(dir.path(), "ref2.jpg", &jpg_bytes);
        let fake = ScriptedTransport::new(vec![
            json_resp(200, json!({"job_id": "job-s1"})),
            json_resp(
                200,
                json!({
                    "status": "completed",
                    "result": {"urls": ["https://cdn.example.test/out.png"]}
                }),
            ),
            bytes_resp(200, "image/png", b"K2OUT".to_vec()),
        ]);
        let cfg = krea_config(fake.clone(), dir.path(), "krea", None);
        let out = image_generate_handler(cfg)(json!({
            "prompt": "a cat",
            "aspect_ratio": "square",
            "image_url": src_png,
            "reference_image_urls": [
                src_png,
                "https://cdn.example.test/style.png",
                src_jpg,
            ],
            "creativity": "high",
            "seed": 42,
            "intensity": 10,
            "complexity": -5,
            "movement": 999,
            "styles": ["vendor-style"],
            "moodboards": ["mb-a", "mb-b"],
            "image_style_references": [
                {"url": "https://cdn.example.test/legacy.png", "strength": 0.9},
                "https://cdn.example.test/legacy2.png",
            ],
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["modality"], "image", "{out}");
        assert_eq!(out["job_id"], "job-s1", "{out}");
        assert_eq!(out["resolution"], "1K", "{out}");
        assert_eq!(out["creativity"], "high", "{out}");
        assert_eq!(out["krea_aspect_ratio"], "1:1", "{out}");
        assert_eq!(out["upscaled"], false, "{out}");

        let captured = fake.captured();
        assert_eq!(captured.len(), 3, "{captured:?}");
        let HttpBody::Json(body) = &captured[0].body else {
            panic!("expected JSON body, got {:?}", captured[0].body);
        };
        assert_eq!(body["resolution"], "1K", "{body}");
        assert_eq!(body["creativity"], "high", "{body}");
        assert_eq!(body["seed"], 42, "{body}");
        assert_eq!(body["intensity"], 10, "{body}");
        assert_eq!(body["complexity"], -5, "{body}");
        assert!(
            body.get("movement").is_none(),
            "out-of-range slider omitted: {body}"
        );
        assert_eq!(body["styles"], json!(["vendor-style"]), "{body}");
        assert_eq!(
            body["moodboards"],
            json!(["mb-a"]),
            "moodboards capped at one: {body}"
        );
        let refs = body["image_style_references"]
            .as_array()
            .expect("style refs");
        assert_eq!(refs.len(), 5, "deduped refs: {refs:?}");
        assert_eq!(
            refs[0],
            json!({
                "url": format!(
                    "data:image/png;base64,{}",
                    crate::image_generate::encode_base64(&png_bytes)
                ),
                "strength": 0.6,
            }),
            "{refs:?}"
        );
        assert_eq!(
            refs[1],
            json!({"url": "https://cdn.example.test/style.png", "strength": 0.6}),
            "{refs:?}"
        );
        assert_eq!(
            refs[2],
            json!({
                "url": format!(
                    "data:image/jpeg;base64,{}",
                    crate::image_generate::encode_base64(&jpg_bytes)
                ),
                "strength": 0.6,
            }),
            "{refs:?}"
        );
        assert_eq!(
            refs[3],
            json!({"url": "https://cdn.example.test/legacy.png", "strength": 0.9}),
            "legacy object passes through: {refs:?}"
        );
        assert_eq!(
            refs[4],
            json!({"url": "https://cdn.example.test/legacy2.png", "strength": 0.6}),
            "{refs:?}"
        );

        // Reference cap: twelve remote refs collapse to ten objects.
        let many: Vec<String> = (0..12)
            .map(|i| format!("https://cdn.example.test/r{i}.png"))
            .collect();
        let fake = ScriptedTransport::new(vec![
            json_resp(200, json!({"job_id": "job-s2"})),
            json_resp(
                200,
                json!({
                    "status": "completed",
                    "result": {"urls": ["https://cdn.example.test/out2.png"]}
                }),
            ),
            bytes_resp(200, "image/png", b"K2OUT2".to_vec()),
        ]);
        let cfg = krea_config(fake.clone(), dir.path(), "krea", None);
        let out = image_generate_handler(cfg)(json!({
            "prompt": "a cat",
            "reference_image_urls": many,
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        let captured = fake.captured();
        let HttpBody::Json(body) = &captured[0].body else {
            panic!("expected JSON body, got {:?}", captured[0].body);
        };
        assert_eq!(
            body["image_style_references"].as_array().map(Vec::len),
            Some(10),
            "style refs capped at ten: {body}"
        );

        // Local total over 3 MiB: refused before encoding and before submit.
        let big = write_local_ref(dir.path(), "big.png", &vec![b'C'; 3 * 1024 * 1024 + 1]);
        let fake = ScriptedTransport::new(vec![]);
        let cfg = krea_config(fake.clone(), dir.path(), "krea", None);
        let out = image_generate_handler(cfg)(json!({
            "prompt": "a cat",
            "image_url": big,
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "source_too_large", "{out}");
        assert!(
            fake.captured().is_empty(),
            "oversize local refs never submit"
        );
    }

    #[tokio::test]
    async fn krea3_edit_omits_aspect_ratio() {
        let dir = tempfile::tempdir().unwrap();
        let png_bytes: Vec<u8> = [b"\x89PNG\r\n\x1a\n".to_vec(), vec![b'D'; 32]].concat();
        let jpg_bytes: Vec<u8> = [b"\xff\xd8\xff\xe0".to_vec(), vec![b'E'; 32]].concat();
        let src_a = write_local_ref(dir.path(), "a.png", &png_bytes);
        let src_c = write_local_ref(dir.path(), "c.jpg", &jpg_bytes);
        let fake = ScriptedTransport::new(vec![
            json_resp(200, json!({"job_id": "job-e1"})),
            json_resp(
                200,
                json!({
                    "status": "completed",
                    "result": {"urls": ["https://cdn.example.test/edit.png"]}
                }),
            ),
            bytes_resp(200, "image/png", b"EDITED".to_vec()),
        ]);
        let cfg = krea_config(fake.clone(), dir.path(), "krea", Some("krea-3"));
        let out = image_generate_handler(cfg)(json!({
            "prompt": "make it night",
            "aspect_ratio": "landscape",
            "image_url": src_a,
            "reference_image_urls": [
                src_a,
                "https://cdn.example.test/b.png",
                src_c,
                "https://cdn.example.test/d.png",
                "https://cdn.example.test/e.png",
            ],
            "thinking": "high",
            "resolution": "2k",
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["modality"], "image", "{out}");
        assert_eq!(out["thinking_mode"], "high", "{out}");
        assert_eq!(out["resolution"], "2K", "{out}");
        assert!(out.get("krea_aspect_ratio").is_none(), "{out}");

        let captured = fake.captured();
        assert_eq!(captured.len(), 3, "{captured:?}");
        let HttpBody::Json(body) = &captured[0].body else {
            panic!("expected JSON body, got {:?}", captured[0].body);
        };
        assert!(
            body.get("aspect_ratio").is_none(),
            "edit omits aspect_ratio: {body}"
        );
        assert_eq!(body["thinking_mode"], "high", "{body}");
        assert_eq!(body["resolution"], "2K", "{body}");
        assert!(body.get("creativity").is_none(), "{body}");
        let urls = body["image_urls"].as_array().expect("image_urls");
        assert_eq!(urls.len(), 4, "deduped and capped at four: {urls:?}");
        assert_eq!(
            urls[0],
            format!(
                "data:image/png;base64,{}",
                crate::image_generate::encode_base64(&png_bytes)
            ),
            "{urls:?}"
        );
        assert_eq!(urls[1], "https://cdn.example.test/b.png", "{urls:?}");
        assert_eq!(
            urls[2],
            format!(
                "data:image/jpeg;base64,{}",
                crate::image_generate::encode_base64(&jpg_bytes)
            ),
            "{urls:?}"
        );
        assert_eq!(urls[3], "https://cdn.example.test/d.png", "{urls:?}");
    }

    #[tokio::test]
    async fn krea_upscale_failure_returns_native_image() {
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![
            json_resp(200, json!({"job_id": "job-u1"})),
            json_resp(
                200,
                json!({
                    "status": "completed",
                    "result": {"urls": ["https://cdn.example.test/native.png"]}
                }),
            ),
            json_resp(500, json!({"error": "enhance unavailable"})),
            bytes_resp(200, "image/png", b"NATIVE".to_vec()),
        ]);
        let cfg = krea_config(fake.clone(), dir.path(), "krea", None);
        let out = image_generate_handler(cfg)(json!({
            "prompt": "a cat",
            "upscale": true,
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["job_id"], "job-u1", "{out}");
        assert_eq!(
            out["upscaled"], false,
            "failed enhance retains native: {out}"
        );
        assert!(out.get("upscale_factor").is_none(), "{out}");
        let image_path = Path::new(out["image"].as_str().expect("image path"));
        assert_eq!(std::fs::read(image_path).unwrap(), b"NATIVE".to_vec());

        let captured = fake.captured();
        assert_eq!(captured.len(), 4, "{captured:?}");
        assert_eq!(
            posts(&captured),
            2,
            "main submit plus one enhance: {captured:?}"
        );
        assert_eq!(
            captured[2].url,
            "https://api.krea.test/generate/enhance/krea/enhance"
        );
        match &captured[2].body {
            HttpBody::Json(body) => {
                assert_eq!(body["image_url"], "https://cdn.example.test/native.png");
                assert_eq!(body["image_scaling_factor"], 2);
                assert_eq!(body["prompt"], "a cat");
            }
            other => panic!("expected JSON body, got {other:?}"),
        }
        assert_eq!(captured[3].url, "https://cdn.example.test/native.png");
    }

    #[tokio::test]
    async fn krea_upscale_success_uses_enhanced_url() {
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![
            json_resp(200, json!({"job_id": "job-u2"})),
            json_resp(
                200,
                json!({
                    "status": "completed",
                    "result": {"urls": ["https://cdn.example.test/native2.png"]}
                }),
            ),
            json_resp(200, json!({"job_id": "enh-1"})),
            json_resp(
                200,
                json!({
                    "status": "completed",
                    "result": {"urls": ["https://cdn.example.test/enhanced.png"]}
                }),
            ),
            bytes_resp(200, "image/png", b"ENHANCED".to_vec()),
        ]);
        let cfg = krea_config(fake.clone(), dir.path(), "krea", None);
        let out = image_generate_handler(cfg)(json!({
            "prompt": "a cat",
            "upscale": true,
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["upscaled"], true, "{out}");
        assert_eq!(out["upscale_factor"], 2, "{out}");
        let image_path = Path::new(out["image"].as_str().expect("image path"));
        assert_eq!(std::fs::read(image_path).unwrap(), b"ENHANCED".to_vec());

        let captured = fake.captured();
        assert_eq!(captured.len(), 5, "{captured:?}");
        assert_eq!(captured[3].url, "https://api.krea.test/jobs/enh-1");
        assert_eq!(captured[4].url, "https://cdn.example.test/enhanced.png");
    }

    #[test]
    fn krea_schema_advertises_only_model_knobs() {
        let dir = tempfile::tempdir().unwrap();
        // Krea 3 pin: thinking/resolution knobs, four-reference cap.
        let fake = ScriptedTransport::new(vec![]);
        let cfg = krea_config(fake, dir.path(), "krea", Some("krea-3"));
        let registry = crate::HermesToolRegistry::new();
        registry.register_image_generate(cfg).unwrap();
        let defs = registry.definitions();
        let def = defs
            .iter()
            .find(|d| d["function"]["name"] == "image_generate")
            .expect("image_generate definition");
        let props = &def["function"]["parameters"]["properties"];
        assert!(props.get("image_url").is_some(), "{def}");
        assert!(props.get("upscale").is_some(), "{def}");
        assert_eq!(props["reference_image_urls"]["maxItems"], 4, "{def}");
        assert!(props.get("thinking").is_some(), "{def}");
        assert!(props.get("resolution").is_some(), "{def}");
        assert!(props.get("creativity").is_none(), "{def}");
        assert!(props.get("intensity").is_none(), "{def}");

        // Default Krea 2 pin: creativity/slider knobs, ten-reference cap.
        let fake = ScriptedTransport::new(vec![]);
        let cfg = krea_config(fake, dir.path(), "krea", None);
        let registry = crate::HermesToolRegistry::new();
        registry.register_image_generate(cfg).unwrap();
        let defs = registry.definitions();
        let def = defs
            .iter()
            .find(|d| d["function"]["name"] == "image_generate")
            .expect("image_generate definition");
        let props = &def["function"]["parameters"]["properties"];
        assert_eq!(props["reference_image_urls"]["maxItems"], 10, "{def}");
        assert!(props.get("creativity").is_some(), "{def}");
        assert!(props.get("intensity").is_some(), "{def}");
        assert!(props.get("complexity").is_some(), "{def}");
        assert!(props.get("movement").is_some(), "{def}");
        assert!(props.get("thinking").is_none(), "{def}");
        assert!(props.get("resolution").is_none(), "{def}");
    }

    #[tokio::test]
    async fn krea2_styles_passthrough_capped_at_ten() {
        use hermes_media::image_gen::ImageGenRequest;

        use super::{KreaOptions, build_krea2_payload};

        let styles: Vec<Value> = (0..15).map(|i| json!(format!("s{i}"))).collect();
        let options = KreaOptions {
            styles: Some(json!(styles)),
            ..Default::default()
        };
        let request = ImageGenRequest {
            prompt: "p".into(),
            aspect_ratio: None,
            image_url: None,
            reference_image_urls: vec![],
            upscale: false,
            seed: None,
            model: None,
            num_inference_steps: None,
            guidance_scale: None,
            num_images: None,
            output_format: None,
        };
        let payload = build_krea2_payload(Path::new("/tmp"), "p", "landscape", &request, &options)
            .await
            .unwrap();
        assert_eq!(
            payload["styles"].as_array().unwrap().len(),
            10,
            "styles passthrough capped: {payload}"
        );
    }
}
