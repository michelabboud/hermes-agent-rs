//! Krea image generation (`krea`): asynchronous submit -> poll ->
//! result-URL flow (upstream Python `plugins/image_gen/krea`). Text
//! generation only in this task; style references, edits, and the
//! Enhance pass arrive in F1c.

use std::time::Duration;

use hermes_media::MediaError;
use hermes_media::image_gen::{ImageGenRequest, ImageGenResult, ImageOutput, resolve_aspect_ratio};
use hermes_media::transport::{
    HttpBody, HttpRequest, HttpTransport, auth_header, join_url, validate_base_url,
};
use serde_json::{Value, json};

use super::{ImageGenToolConfig, ProviderEndpoint};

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
fn clean_error_text(text: &str) -> String {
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
fn resolve_model(explicit: Option<&str>, configured: Option<&str>) -> &'static str {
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

/// Text-to-image payload per the upstream Krea 2 / Krea 3 builders
/// (text case only; F1c adds style refs, edits, and controls).
fn build_text_payload(model: &str, prompt: &str, aspect: &str, seed: Option<i64>) -> Value {
    let mut payload = if model == "krea-3" {
        json!({
            "prompt": prompt,
            "aspect_ratio": krea_aspect(aspect),
            "resolution": DEFAULT_RESOLUTION,
            "thinking_mode": "fast",
        })
    } else {
        json!({
            "prompt": prompt,
            "aspect_ratio": krea_aspect(aspect),
            "resolution": DEFAULT_RESOLUTION,
            "creativity": "medium",
        })
    };
    if let Some(seed) = seed {
        payload["seed"] = json!(seed);
    }
    payload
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

/// Generate one Krea image (text-only in this task). Sources are
/// refused by the payload layer before any file read, so
/// `request.image_url` / `reference_image_urls` are never read here;
/// F1c extends this path with style references and edits.
pub(super) async fn generate_krea(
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
    let base = validate_base_url(if endpoint.base_url.trim().is_empty() {
        DEFAULT_BASE_URL
    } else {
        endpoint.base_url.trim()
    })?;
    let submit = HttpRequest {
        method: "POST".into(),
        url: join_url(&base, model_path(model)),
        headers: krea_headers(&endpoint.api_key),
        body: HttpBody::Json(build_text_payload(model, prompt, aspect, request.seed)),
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
    let url = terminal_result_url(&job, &job_id)?;
    Ok(ImageGenResult {
        image: ImageOutput::Url(url),
        model: model.to_string(),
        provider: PROVIDER_ID.to_string(),
        aspect_ratio: aspect.to_string(),
        upscaled: false,
        revised_prompt: None,
        size: None,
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

    #[tokio::test]
    async fn krea_source_images_refused_before_io() {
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
        assert_eq!(out["error_type"], "modality_unsupported", "{out}");
        assert_eq!(out["provider"], "krea", "{out}");
        assert!(fake.captured().is_empty(), "refusal precedes any IO");
    }
}
