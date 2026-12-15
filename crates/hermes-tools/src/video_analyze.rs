//! `video_analyze` tool: analyze a video through the auxiliary
//! vision/video model over the normalized LLM transport, ported
//! from Python `tools/vision_tools.py` (`video_analyze_tool` +
//! `VIDEO_ANALYZE_SCHEMA`, toolset `video`).
//!
//! Unlike a frame-sampling design, upstream sends the whole video
//! to a video-capable model: the bytes are base64-encoded into a
//! `data:` URL and carried as one `video_url` content part on
//! [`hermes_llm::Transport`] (there is no ffmpeg step upstream, so
//! there is none here). This tool mirrors that pipeline exactly:
//!
//! - local file path — confined to the configured roots
//!   (workspace / profile) by canonicalized prefix, extension
//!   MIME-checked (mp4/webm/mov/avi/mkv/mpeg/mpg), and refused
//!   when the canonical target is a secret-bearing env file or a
//!   credential store (upstream `raise_if_read_blocked`, so a
//!   `.env` symlinked to `clip.mp4` cannot leak into the prompt);
//! - `https://` URL — SSRF-guarded (see [`crate::url_guard`]),
//!   downloaded through the injected HTTP transport under a size
//!   cap, timeout, and bounded retries, then sent as video/mp4
//!   (upstream's temp download is always `temp_video_*.mp4`);
//! - `data:` URLs and other shapes — refused like upstream
//!   ("Invalid video source").
//!
//! The data URL length is capped at 50 MB (upstream
//! `_MAX_VIDEO_BASE64_BYTES`), checked from the file size before
//! reading. Without a configured model the handler answers the
//! same named configuration error `vision_analyze` gives; it
//! never fabricates an analysis.
//!
//! Registration gating lives with the caller: upstream hides the
//! tool behind `check_video_requirements` (an aux vision client
//! must resolve) and the opt-in `video` toolset. This crate's
//! registry has no toolset filtering, so `turn_factory` registers
//! the tool exactly when it registers `vision_analyze` (the same
//! aux-or-main transport resolution), keeping the two tools'
//! availability identical.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use hermes_contracts::ToolSpec;
use hermes_llm::{NormalizedRequest, Transport};
use hermes_media::transport::{HttpBody, HttpRequest, HttpTransport};
use serde_json::{Value, json};

use crate::registry::{HermesToolRegistry, RegistrationOptions, ToolHandler, handler_fn};
use crate::url_guard::{DnsResolver, validate_public_https_url_with};
use crate::vision_analyze::VisionToolConfig;

/// Canonical (upstream) tool name.
pub const VIDEO_ANALYZE_NAME: &str = "video_analyze";
/// Upstream hard cap on the data-URL length
/// (`_MAX_VIDEO_BASE64_BYTES`, 50 MB), applied to the encoded
/// payload — so the largest accepted file is just under 37.5 MB.
pub const VIDEO_MAX_BASE64_BYTES: usize = 50 * 1024 * 1024;
/// Upstream download cap (`max_bytes=_MAX_VIDEO_BASE64_BYTES`):
/// raw file bytes retained from one URL download.
pub const VIDEO_MAX_DOWNLOAD_BYTES: usize = 50 * 1024 * 1024;
/// Upstream warn-only threshold (`_VIDEO_SIZE_WARN_BYTES`, 20 MB);
/// upstream logs a warning past it and proceeds.
pub const VIDEO_SIZE_WARN_BYTES: usize = 20 * 1024 * 1024;
/// Upstream per-download HTTP timeout (`timeout=60.0`).
pub const VIDEO_DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(60);
/// Upstream download attempts (`_download_media(..., 3, ...)`):
/// transient failures (5xx/429/transport/timeout) retry, policy
/// and size refusals fail fast.
pub const VIDEO_DOWNLOAD_ATTEMPTS: usize = 3;
/// Maximum redirects followed manually per download attempt
/// (same bound as `vision_analyze`; every hop is re-guarded).
pub const VIDEO_MAX_REDIRECTS: usize = 5;
/// Legacy env override for the auxiliary video model (upstream
/// `_configured_aux_model` env rung, first).
pub const AUXILIARY_VIDEO_MODEL_ENV: &str = "AUXILIARY_VIDEO_MODEL";
/// Browser-like UA sent on video downloads (upstream
/// `_DOWNLOAD_USER_AGENT`, shared with the vision download path).
const DOWNLOAD_USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36";

/// Extension → MIME, upstream `_VIDEO_MIME_TYPES` (avi/mkv fall
/// back to mp4). `extension` is the lowercased suffix with dot.
pub fn video_mime_for_extension(extension: &str) -> Option<&'static str> {
    match extension {
        ".mp4" => Some("video/mp4"),
        ".webm" => Some("video/webm"),
        ".mov" => Some("video/mov"),
        ".avi" | ".mkv" => Some("video/mp4"),
        ".mpeg" | ".mpg" => Some("video/mpeg"),
        _ => None,
    }
}

/// Upstream `_unsupported_video_format` message (sorted keys).
fn unsupported_video_format(suffix: &str) -> String {
    format!(
        "Unsupported video format: '{suffix}'. Supported: .avi, .mkv, .mov, .mp4, .mpeg, .mpg, .webm"
    )
}

/// The hand-written JSON schema for `video_analyze`, ported from
/// upstream `VIDEO_ANALYZE_SCHEMA` verbatim (names, description,
/// required fields).
pub fn video_analyze_spec() -> ToolSpec {
    ToolSpec {
        name: VIDEO_ANALYZE_NAME.to_string(),
        description: "Analyze a video from a URL or local file path using a multimodal AI model. Sends the video to a video-capable model (e.g. Gemini) for understanding. Use this for video files \u{2014} for images, use vision_analyze instead. Supports mp4, webm, mov, avi, mkv, mpeg formats. Note: large videos (>20 MB) may be slow; max ~50 MB.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "video_url": {
                    "type": "string",
                    "description": "Video URL (http/https) or local file path to analyze."
                },
                "question": {
                    "type": "string",
                    "description": "Your specific question about the video. The AI will describe what happens in the video and answer your question."
                }
            },
            "required": ["video_url", "question"]
        }),
    }
}

/// Resolve the auxiliary video model the upstream way
/// (`_configured_aux_model(("video", "vision"),
/// ("AUXILIARY_VIDEO_MODEL", "AUXILIARY_VISION_MODEL"))`):
/// first non-empty `auxiliary.video.model`, then
/// `auxiliary.vision.model`, then the env values in that order.
/// A present-but-blank config value stops the config rungs
/// (upstream's `break`) and falls to the env rungs.
pub fn resolve_video_model(
    config: Option<&Value>,
    env_video: Option<&str>,
    env_vision: Option<&str>,
) -> Option<String> {
    for section in ["video", "vision"] {
        let configured = config
            .and_then(|c| c.get("auxiliary"))
            .and_then(|a| a.get(section))
            .and_then(|s| s.get("model"));
        if let Some(Value::String(text)) = configured
            && !text.is_empty()
        {
            if !text.trim().is_empty() {
                return Some(text.trim().to_string());
            }
            break;
        }
    }
    for env in [env_video, env_vision] {
        if let Some(value) = env.map(str::trim).filter(|v| !v.is_empty()) {
            return Some(value.to_string());
        }
    }
    None
}

/// Everything the handler needs, resolved by the registering
/// layer: the LLM transport, the aux video/vision model, the
/// local-path roots, and the download transport for https URLs.
/// Mirrors [`VisionToolConfig`].
#[derive(Clone)]
pub struct VideoToolConfig {
    /// Normalized LLM transport the analysis call runs over.
    pub transport: Arc<dyn Transport>,
    /// Video-capable model id (see [`resolve_video_model`], or the
    /// vision/main fallback the registering layer resolved);
    /// empty is an honest configuration error at call time.
    pub model: String,
    /// Roots local video paths must stay under (canonicalized;
    /// conventionally the workspace base dir and the profile home).
    pub roots: Vec<PathBuf>,
    /// HTTP transport for https video downloads. It must not
    /// follow redirects itself (redirect policy `none`): the
    /// download path follows 3xx responses manually and
    /// revalidates every hop, which a redirect-following
    /// transport would defeat.
    pub download_transport: Arc<dyn HttpTransport>,
    /// DNS resolver for the SSRF guard; `None` uses the system
    /// resolver ([`crate::url_guard::validate_public_https_url`]).
    pub dns_resolver: Option<Arc<DnsResolver>>,
}

impl VideoToolConfig {
    /// Production resolver wiring: system DNS, caller-supplied
    /// transport/model/roots/download transport.
    pub fn new(
        transport: Arc<dyn Transport>,
        model: impl Into<String>,
        roots: Vec<PathBuf>,
        download_transport: Arc<dyn HttpTransport>,
    ) -> Self {
        Self {
            transport,
            model: model.into(),
            roots,
            download_transport,
            dns_resolver: None,
        }
    }

    /// Derive from a resolved [`VisionToolConfig`]: upstream's
    /// video handler falls back to the vision model (and, through
    /// the router, the main model), so the registering layer can
    /// share one transport resolution between both tools.
    pub fn from_vision_config(vision: &VisionToolConfig) -> Self {
        Self {
            transport: vision.transport.clone(),
            model: vision.model.clone(),
            roots: vision.roots.clone(),
            download_transport: vision.download_transport.clone(),
            dns_resolver: vision.dns_resolver.clone(),
        }
    }
}

impl HermesToolRegistry {
    /// Register `video_analyze` over `config`. Parallel-safe for
    /// the same reason `vision_analyze` is: the prep is inline
    /// and the transport call is the only await.
    pub fn register_video_analyze(
        &self,
        config: VideoToolConfig,
    ) -> hermes_contracts::ContractsResult<()> {
        self.register_with_handler_opts(
            video_analyze_spec(),
            video_analyze_handler(config),
            RegistrationOptions {
                parallel_safe: true,
            },
        )
    }
}

/// Build the `video_analyze` handler.
pub fn video_analyze_handler(config: VideoToolConfig) -> ToolHandler {
    handler_fn(move |args: Value| {
        let config = config.clone();
        async move { Ok(video_analyze_payload(&config, &args).await) }
    })
}

/// Upstream `_handle_video_analyze` + `video_analyze_tool` stage:
/// validate inputs, materialize the video bytes + MIME, encode
/// one `video_url` data-URL part, call the model with upstream's
/// prompt wrap (retrying once on empty content, as
/// `_call_vision_llm` does), and envelope the result the
/// `_run_analysis` way (`{"success", "analysis"}` /
/// `{"success": false, "error", "analysis"}` with upstream's
/// video error classification on transport failures).
async fn video_analyze_payload(config: &VideoToolConfig, args: &Value) -> Value {
    let video_url = args.get("video_url").and_then(Value::as_str).unwrap_or("");
    let question = args.get("question").and_then(Value::as_str).unwrap_or("");
    if video_url.trim().is_empty() {
        return failure("missing required field 'video_url'");
    }
    if question.trim().is_empty() {
        return failure("missing required field 'question'");
    }
    if config.model.trim().is_empty() {
        return failure(
            "no video-capable model configured: set auxiliary.video.model (or \
             auxiliary.vision.model, AUXILIARY_VIDEO_MODEL, AUXILIARY_VISION_MODEL) \
             or register the tool with a video-capable fallback model",
        );
    }
    let prepared = match materialize_video(config, video_url.trim()).await {
        Ok(prepared) => prepared,
        Err(message) => return failure(&message),
    };
    let data_url = video_to_data_url(&prepared.bytes, prepared.mime);
    if data_url.len() > VIDEO_MAX_BASE64_BYTES {
        return failure(&too_large_message(data_url.len()));
    }
    let prompt = format!(
        "Fully describe and explain everything happening in this video, \
         including visual content, motion, audio cues, text overlays, and \
         scene transitions. Then answer the following question:\n\n{question}"
    );
    let request = NormalizedRequest::new(
        config.model.clone(),
        vec![json!({
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "video_url", "video_url": {"url": data_url}},
            ],
        })],
    )
    // Upstream `_aux_call_kwargs` defaults to temperature 0.1.
    .with_temperature(Some(0.1));
    let mut attempt = 0;
    loop {
        attempt += 1;
        let response = match config.transport.complete(&request).await {
            Ok(response) => response,
            Err(error) => return classified_failure(&error.to_string()),
        };
        if !response.has_complete_text_finish() {
            return failure("Provider returned an incomplete video analysis");
        }
        let analysis = response.text.trim().to_string();
        if !analysis.is_empty() {
            return json!({"success": true, "analysis": analysis});
        }
        // `_call_vision_llm` retries once on empty content.
        if attempt >= 2 {
            return failure("Empty video response");
        }
    }
}

/// Upstream `_run_analysis` failure envelope (default template).
fn failure(detail: &str) -> Value {
    json!({
        "success": false,
        "error": format!("Error analyzing video: {detail}"),
        "analysis": format!(
            "There was a problem with the request and the video could not be analyzed. Error: {detail}"
        ),
    })
}

/// Failure envelope with upstream `_VIDEO_ERROR_RULES`
/// classification of the transport error text (billing →
/// capability → size, first match wins).
fn classified_failure(detail: &str) -> Value {
    let lower = detail.to_lowercase();
    let template = if [
        "402",
        "insufficient",
        "payment required",
        "credits",
        "billing",
    ]
    .iter()
    .any(|hint| lower.contains(hint))
    {
        "Insufficient credits or payment required. Please top up your API provider account and try again. Error: {detail}"
    } else if [
        "does not support",
        "not support video",
        "content_policy",
        "multimodal",
        "unrecognized request argument",
        "video input",
        "video_url",
    ]
    .iter()
    .any(|hint| lower.contains(hint))
    {
        "The model does not support video analysis or the request was rejected. Ensure you're using a video-capable model (e.g. google/gemini-2.5-flash). Error: {detail}"
    } else if [
        "too large",
        "payload",
        "413",
        "content_too_large",
        "request_too_large",
        "exceeds",
        "size limit",
    ]
    .iter()
    .any(|hint| lower.contains(hint))
    {
        "The video is too large for the API. Try compressing or trimming the video (max ~50 MB). Error: {detail}"
    } else {
        "There was a problem with the request and the video could not be analyzed. Error: {detail}"
    };
    json!({
        "success": false,
        "error": format!("Error analyzing video: {detail}"),
        "analysis": template.replace("{detail}", detail),
    })
}

struct PreparedVideo {
    bytes: Vec<u8>,
    mime: &'static str,
}

/// Upstream `video_analyze_tool` stage size refusal.
fn too_large_message(data_url_len: usize) -> String {
    format!(
        "Video too large for API: base64 payload is {:.1} MB (limit {:.0} MB). Compress or trim the video and retry.",
        data_url_len as f64 / (1024.0 * 1024.0),
        VIDEO_MAX_BASE64_BYTES as f64 / (1024.0 * 1024.0),
    )
}

/// Exact data-URL length for `byte_len` raw bytes (prefix +
/// padded base64), computed before reading/encoding so an
/// oversized local file is refused from its metadata alone.
fn data_url_len(mime: &str, byte_len: usize) -> usize {
    let prefix = format!("data:{mime};base64,").len();
    prefix + byte_len.div_ceil(3) * 4
}

fn video_to_data_url(bytes: &[u8], mime: &str) -> String {
    format!(
        "data:{mime};base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

/// Upstream `_materialize_video` (host-local subset): a
/// `file://` prefix is stripped; http(s) inputs download to
/// bytes sent as video/mp4 (upstream's temp file is always
/// `.mp4`); `data:` and unrecognized shapes are refused with
/// upstream's invalid-source message; local paths are
/// extension-checked, confined to the roots, read-guarded, and
/// size-checked from metadata before any bytes are read.
/// Upstream's non-local terminal-backend branch (reading the
/// video out of the sandbox) is not taken here — this build's
/// terminal tool is local-only, and the roots confinement is
/// the host-side equivalent for local paths.
async fn materialize_video(config: &VideoToolConfig, input: &str) -> Result<PreparedVideo, String> {
    let source = input.strip_prefix("file://").unwrap_or(input);
    let lowered = source.to_lowercase();
    if lowered.starts_with("http://") || lowered.starts_with("https://") {
        let bytes = download_video(config, source).await?;
        return Ok(PreparedVideo {
            bytes,
            mime: "video/mp4",
        });
    }
    if lowered.starts_with("data:") {
        return Err(
            "Invalid video source. Provide an HTTP/HTTPS URL or a valid local file path."
                .to_string(),
        );
    }
    let path = Path::new(source);
    let suffix = path
        .extension()
        .map(|ext| format!(".{}", ext.to_string_lossy()))
        .unwrap_or_default();
    let mime = video_mime_for_extension(&suffix.to_lowercase())
        .ok_or_else(|| unsupported_video_format(&suffix))?;
    let canonical = resolve_local_video(&config.roots, source).await?;
    if let Some(blocked) = read_block_error(&canonical, source) {
        return Err(blocked);
    }
    let metadata = tokio::fs::metadata(&canonical)
        .await
        .map_err(|e| format!("failed to stat video {source:?}: {e}"))?;
    if data_url_len(mime, metadata.len() as usize) > VIDEO_MAX_BASE64_BYTES {
        return Err(too_large_message(data_url_len(
            mime,
            metadata.len() as usize,
        )));
    }
    let bytes = tokio::fs::read(&canonical)
        .await
        .map_err(|e| format!("failed to read video {source:?}: {e}"))?;
    Ok(PreparedVideo { bytes, mime })
}

/// Confine a local path to the configured roots: relative paths
/// join each root, absolute paths must already be under one; the
/// winner is canonicalized (symlinks resolved) and must stay
/// under its root's canonical form. A path that exists outside
/// every root is a traversal refusal; a path that exists
/// nowhere is not-found. Mirrors the `vision_analyze` resolver.
async fn resolve_local_video(roots: &[PathBuf], input: &str) -> Result<PathBuf, String> {
    let expanded = crate::file_read::expand_tilde(input);
    let candidate = Path::new(&expanded);
    let mut exists_outside = false;
    let candidates: Vec<PathBuf> = if candidate.is_absolute() {
        vec![candidate.to_path_buf()]
    } else {
        roots.iter().map(|root| root.join(candidate)).collect()
    };
    for path in &candidates {
        let Ok(canonical) = tokio::fs::canonicalize(path).await else {
            continue;
        };
        for root in roots {
            let Ok(canonical_root) = tokio::fs::canonicalize(root).await else {
                continue;
            };
            if canonical.starts_with(&canonical_root) {
                return Ok(canonical);
            }
        }
        exists_outside = true;
    }
    if exists_outside {
        Err(format!(
            "video path {input:?} is outside the allowed workspace/profile roots and is refused"
        ))
    } else {
        Err(format!("video file not found: {input}"))
    }
}

/// Subset of upstream `agent.file_safety.raise_if_read_blocked`
/// for the video read: the canonical target (symlinks resolved,
/// so a `.env` linked as `clip.mp4` is caught) is refused when
/// its basename is a secret-bearing env file or a Hermes
/// credential store, or when any path component is a denied
/// credential directory. Messages mirror upstream's.
fn read_block_error(canonical: &Path, input: &str) -> Option<String> {
    const DENIED_ENV_BASENAMES: &[&str] = &[
        ".env",
        ".env.local",
        ".env.development",
        ".env.production",
        ".env.test",
        ".env.staging",
        ".envrc",
    ];
    const CREDENTIAL_BASENAMES: &[&str] = &[
        "auth.json",
        "auth.lock",
        ".anthropic_oauth.json",
        "webhook_subscriptions.json",
    ];
    // Preserved corrupt stores keep their credentials: the original
    // copy, its numbered successors, and their staging files.
    const CORRUPT_AUTH_STORE_PREFIX: &str = "auth.json.corrupt";
    const DENIED_DIR_COMPONENTS: &[&str] = &["mcp-tokens", "browser-profile", "vault", "webapp"];
    const DID_SUFFIX: &str =
        " (Defense-in-depth \u{2014} not a security boundary; the terminal tool can still bypass.)";
    let basename = canonical
        .file_name()
        .map(|name| name.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let reason = if DENIED_ENV_BASENAMES.contains(&basename.as_str()) {
        Some(
            "is a secret-bearing environment file and cannot be read to prevent credential \
             leakage. If you need to check the file structure, read .env.example instead."
                .to_string(),
        )
    } else if CREDENTIAL_BASENAMES.contains(&basename.as_str())
        || basename.starts_with(CORRUPT_AUTH_STORE_PREFIX)
    {
        Some(
            "is a Hermes credential store and cannot be read directly. Provider tools \
             consume these credentials through internal channels."
                .to_string(),
        )
    } else if canonical.components().any(|component| {
        component
            .as_os_str()
            .to_str()
            .is_some_and(|part| DENIED_DIR_COMPONENTS.contains(&part))
    }) {
        Some("is inside a Hermes credential store and cannot be read directly.".to_string())
    } else {
        None
    };
    reason.map(|reason| format!("Access denied: {input} {reason}{DID_SUFFIX}"))
}

/// SSRF-guarded video download with upstream's retry policy:
/// up to [`VIDEO_DOWNLOAD_ATTEMPTS`] attempts, retrying only
/// transient failures (transport errors, timeouts, HTTP
/// 429/5xx); guard refusals, credential-shaped URLs, oversize
/// bodies, and redirect overflow fail fast.
async fn download_video(config: &VideoToolConfig, url: &str) -> Result<Vec<u8>, String> {
    let mut last_error = String::new();
    for attempt in 0..VIDEO_DOWNLOAD_ATTEMPTS {
        match download_video_attempt(config, url).await {
            Ok(bytes) => return Ok(bytes),
            Err((message, retryable)) => {
                last_error = message;
                if !retryable || attempt + 1 >= VIDEO_DOWNLOAD_ATTEMPTS {
                    break;
                }
            }
        }
    }
    Err(last_error)
}

/// One download attempt: manual per-hop redirect handling
/// under one [`VIDEO_DOWNLOAD_TIMEOUT`] deadline (DNS time
/// counts against it), every hop revalidated through the SSRF
/// guard and pinned to its validated addresses, bodies read
/// through the capped transport. Mirrors the `vision_analyze`
/// download path with upstream's video timeout/cap/retry
/// parameters.
async fn download_video_attempt(
    config: &VideoToolConfig,
    url: &str,
) -> Result<Vec<u8>, (String, bool)> {
    let deadline = std::time::Instant::now() + VIDEO_DOWNLOAD_TIMEOUT;
    let timeout_message = || {
        format!(
            "video download timed out after {}s",
            VIDEO_DOWNLOAD_TIMEOUT.as_secs()
        )
    };
    let remaining = |deadline: std::time::Instant| {
        deadline
            .checked_duration_since(std::time::Instant::now())
            .filter(|d| !d.is_zero())
    };
    let mut current_url = url.to_string();
    for hop in 0..=VIDEO_MAX_REDIRECTS {
        if crate::web_extract::url_carries_secret(&current_url) {
            return Err((
                "video download refused: URL contains what appears to be an API key or token"
                    .to_string(),
                false,
            ));
        }
        let budget = remaining(deadline).ok_or_else(|| (timeout_message(), true))?;
        let guarded: std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<String, String>> + Send>,
        > = match &config.dns_resolver {
            Some(resolver) => Box::pin(validate_public_https_url_with(
                &current_url,
                resolver.as_ref(),
            )),
            None => Box::pin(crate::url_guard::validate_public_https_url(&current_url)),
        };
        let host = tokio::time::timeout(budget, guarded)
            .await
            .map_err(|_| (timeout_message(), true))?
            // The guard's messages say "image URL"; this is a video.
            .map_err(|e| (e.replace("image URL", "video URL"), false))?;
        let resolutions = crate::web_extract::pinned_resolutions_for(
            &current_url,
            &host,
            config.dns_resolver.as_ref(),
        )
        .await
        .map_err(|e| (e, false))?;
        let budget = remaining(deadline).ok_or_else(|| (timeout_message(), true))?;
        let req = HttpRequest {
            method: "GET".into(),
            url: current_url.clone(),
            headers: vec![
                ("user-agent".into(), DOWNLOAD_USER_AGENT.into()),
                ("accept".into(), "video/*,*/*;q=0.8".into()),
            ],
            body: HttpBody::Empty,
        };
        let resp = tokio::time::timeout(
            budget,
            config.download_transport.execute_pinned_limited(
                &req,
                resolutions,
                VIDEO_MAX_DOWNLOAD_BYTES,
            ),
        )
        .await
        .map_err(|_| (timeout_message(), true))?
        .map_err(|e| {
            let message =
                crate::web_extract::scrub_text_urls(&format!("video download failed: {e}"));
            // Oversize is a ValueError-class refusal upstream:
            // fail fast instead of retrying into the same cap.
            let retryable = !message.contains("exceeds");
            (message, retryable)
        })?;
        if is_redirect_status(resp.status) {
            if hop >= VIDEO_MAX_REDIRECTS {
                return Err((
                    format!("video download exceeded {VIDEO_MAX_REDIRECTS} redirects"),
                    false,
                ));
            }
            let location = resp.header("location").ok_or_else(|| {
                (
                    format!(
                        "video download redirect HTTP {} had no Location header",
                        resp.status
                    ),
                    false,
                )
            })?;
            current_url = resolve_redirect_location(&current_url, location)
                .map_err(|message| (message, false))?;
            continue;
        }
        if !(200..300).contains(&resp.status) {
            let retryable = resp.status == 429 || resp.status >= 500;
            return Err((
                format!("video download returned HTTP {}", resp.status),
                retryable,
            ));
        }
        return Ok(resp.body);
    }
    Err((
        format!("video download exceeded {VIDEO_MAX_REDIRECTS} redirects"),
        false,
    ))
}

fn is_redirect_status(status: u16) -> bool {
    matches!(status, 301 | 302 | 303 | 307 | 308)
}

/// Resolve a redirect `Location` against the current URL, without
/// a URL crate: absolute URLs pass through (the guard revalidates
/// them next hop), scheme-relative and path-relative references
/// inherit scheme/authority/path from the current URL, and
/// fragments are dropped. The result is only ever a candidate —
/// it is requested solely after passing the SSRF guard. Same
/// algorithm as the `vision_analyze` download path.
fn resolve_redirect_location(current_url: &str, location: &str) -> Result<String, String> {
    let location = location.trim();
    if location.is_empty() {
        return Err("video download redirect had an empty Location".to_string());
    }
    if location.starts_with('#') {
        return Err("video download redirect to a fragment-only Location is refused".to_string());
    }
    let location = location.split('#').next().unwrap_or(location);
    if location.contains("://") {
        return Ok(location.to_string());
    }
    let Some((scheme, rest)) = current_url.split_once("://") else {
        return Err("video download redirect could not be resolved".to_string());
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let current_path = rest[authority_end..].split(['?', '#']).next().unwrap_or("");
    if let Some(after_slashes) = location.strip_prefix("//") {
        return Ok(format!("{scheme}://{after_slashes}"));
    }
    if let Some(query) = location.strip_prefix('?') {
        let base_path = if current_path.is_empty() {
            "/"
        } else {
            current_path
        };
        return Ok(format!("{scheme}://{authority}{base_path}?{query}"));
    }
    let (location_path, location_suffix) = match location.find('?') {
        Some(idx) => (&location[..idx], &location[idx..]),
        None => (location, ""),
    };
    if location_path.starts_with('/') {
        return Ok(format!(
            "{scheme}://{authority}{}{location_suffix}",
            normalize_absolute_path(location_path)
        ));
    }
    let directory = match current_path.rfind('/') {
        Some(idx) => &current_path[..=idx],
        None => "/",
    };
    Ok(format!(
        "{scheme}://{authority}{}{location_suffix}",
        normalize_absolute_path(&format!("{directory}{location_path}"))
    ))
}

/// Remove `.`/`..` segments from an absolute path (RFC 3986
/// `remove_dot_segments`, stack form; `..` never climbs above root).
fn normalize_absolute_path(path: &str) -> String {
    let trailing_slash = path.ends_with('/') || path.ends_with("/.") || path.ends_with("/..");
    let mut segments: Vec<&str> = Vec::new();
    for segment in path.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                segments.pop();
            }
            other => segments.push(other),
        }
    }
    let mut out = format!("/{}", segments.join("/"));
    if trailing_slash && !out.ends_with('/') {
        out.push('/');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_contracts::ToolRegistry as _;
    use hermes_llm::{FakeTransport, NormalizedResponse, TransportError};
    use hermes_media::transport::HttpResponse;
    use hermes_media::{MediaError, Result as MediaResult};
    use std::collections::VecDeque;
    use std::net::IpAddr;
    use std::sync::Mutex;

    #[test]
    fn preserved_corrupt_auth_stores_are_refused_under_every_name() {
        for name in [
            "auth.json",
            "auth.json.corrupt",
            "auth.json.corrupt.1",
            "auth.json.corrupt.7",
            "auth.json.corrupt.tmp-42-0",
            "AUTH.JSON.CORRUPT.2",
        ] {
            let path = Path::new("/profile").join(name);
            assert!(
                read_block_error(&path, name)
                    .is_some_and(|message| message.contains("credential store")),
                "{name} must be refused"
            );
        }
        assert!(read_block_error(Path::new("/profile/clip.mp4"), "clip.mp4").is_none());
    }

    /// Recording fake download transport with queued responses.
    /// It does not follow redirects (policy `none`): a 302 is
    /// returned to the caller for manual hop handling.
    struct FakeHttp {
        requests: Arc<Mutex<Vec<HttpRequest>>>,
        responses: Mutex<VecDeque<HttpResponse>>,
    }

    impl FakeHttp {
        fn new(responses: Vec<HttpResponse>) -> Arc<Self> {
            Arc::new(Self {
                requests: Arc::new(Mutex::new(Vec::new())),
                responses: Mutex::new(responses.into()),
            })
        }
        fn captured_urls(&self) -> Vec<String> {
            self.requests
                .lock()
                .unwrap()
                .iter()
                .map(|r| r.url.clone())
                .collect()
        }
    }

    #[async_trait::async_trait]
    impl HttpTransport for FakeHttp {
        async fn execute_pinned(
            &self,
            req: &HttpRequest,
            _resolutions: hermes_media::transport::PinnedResolutions,
        ) -> MediaResult<HttpResponse> {
            self.execute(req).await
        }

        async fn execute(&self, req: &HttpRequest) -> MediaResult<HttpResponse> {
            self.requests.lock().unwrap().push(req.clone());
            self.responses
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| MediaError::Transport {
                    provider: "fake-http".into(),
                    detail: "no queued response".into(),
                })
        }
    }

    fn public_dns() -> Arc<DnsResolver> {
        Arc::new(|host: String| {
            Box::pin(async move {
                if host == "evil.example.test" {
                    Ok(vec!["192.168.1.9".parse::<IpAddr>().unwrap()])
                } else {
                    Ok(vec!["93.184.216.34".parse::<IpAddr>().unwrap()])
                }
            })
        })
    }

    fn config_for(
        llm: &FakeTransport,
        roots: Vec<PathBuf>,
        http: &Arc<FakeHttp>,
    ) -> VideoToolConfig {
        let mut config =
            VideoToolConfig::new(Arc::new(llm.clone()), "video-model", roots, http.clone());
        config.dns_resolver = Some(public_dns());
        config
    }

    fn ok_body(body: Vec<u8>) -> HttpResponse {
        HttpResponse {
            status: 200,
            headers: vec![],
            body,
        }
    }

    fn status_response(status: u16) -> HttpResponse {
        HttpResponse {
            status,
            headers: vec![],
            body: vec![],
        }
    }

    fn args(video_url: &str, question: &str) -> Value {
        json!({"video_url": video_url, "question": question})
    }

    #[test]
    fn schema_matches_upstream() {
        let spec = video_analyze_spec();
        assert_eq!(spec.name, "video_analyze");
        assert_eq!(
            spec.description,
            "Analyze a video from a URL or local file path using a multimodal AI model. Sends the video to a video-capable model (e.g. Gemini) for understanding. Use this for video files \u{2014} for images, use vision_analyze instead. Supports mp4, webm, mov, avi, mkv, mpeg formats. Note: large videos (>20 MB) may be slow; max ~50 MB."
        );
        let props = spec.parameters["properties"].as_object().unwrap();
        // serde_json Map is sorted; compare as a set of names.
        let mut names: Vec<&str> = props.keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(names, ["question", "video_url"]);
        assert_eq!(
            spec.parameters["required"],
            json!(["video_url", "question"])
        );
    }

    #[test]
    fn mime_mapping_mirrors_upstream() {
        assert_eq!(video_mime_for_extension(".mp4"), Some("video/mp4"));
        assert_eq!(video_mime_for_extension(".webm"), Some("video/webm"));
        assert_eq!(video_mime_for_extension(".mov"), Some("video/mov"));
        assert_eq!(video_mime_for_extension(".avi"), Some("video/mp4"));
        assert_eq!(video_mime_for_extension(".mkv"), Some("video/mp4"));
        assert_eq!(video_mime_for_extension(".mpeg"), Some("video/mpeg"));
        assert_eq!(video_mime_for_extension(".mpg"), Some("video/mpeg"));
        assert_eq!(video_mime_for_extension(".flv"), None);
        assert_eq!(
            unsupported_video_format(".flv"),
            "Unsupported video format: '.flv'. Supported: .avi, .mkv, .mov, .mp4, .mpeg, .mpg, .webm"
        );
        // Data-URL length pre-check math: prefix + padded base64.
        assert_eq!(
            data_url_len("video/mp4", 3),
            "data:video/mp4;base64,".len() + 4
        );
        assert_eq!(
            data_url_len("video/mp4", 4),
            "data:video/mp4;base64,".len() + 8
        );
    }

    #[test]
    fn resolve_video_model_rungs() {
        let config = json!({"auxiliary": {
            "video": {"model": "google/gemini-video"},
            "vision": {"model": "google/gemini-vision"},
        }});
        assert_eq!(
            resolve_video_model(Some(&config), Some("env-video"), Some("env-vision")),
            Some("google/gemini-video".to_string())
        );
        let config = json!({"auxiliary": {"vision": {"model": "google/gemini-vision"}}});
        assert_eq!(
            resolve_video_model(Some(&config), Some("env-video"), None),
            Some("google/gemini-vision".to_string())
        );
        // Upstream test_falls_back_to_vision_model_env: blank video
        // env falls through to the vision env.
        assert_eq!(
            resolve_video_model(None, Some(""), Some("google/gemini-flash")),
            Some("google/gemini-flash".to_string())
        );
        // Present-but-blank config value breaks to the env rungs.
        let config = json!({"auxiliary": {
            "video": {"model": "  "},
            "vision": {"model": "google/gemini-vision"},
        }});
        assert_eq!(
            resolve_video_model(Some(&config), Some("env-video"), None),
            Some("env-video".to_string())
        );
        assert_eq!(resolve_video_model(None, None, None), None);
    }

    #[tokio::test]
    async fn local_file_success_sends_video_url_data_url() {
        let tmp = tempfile::TempDir::new().unwrap();
        let video = tmp.path().join("demo.mp4");
        let bytes = vec![0u8, 1, 2, 3, 250];
        std::fs::write(&video, &bytes).unwrap();
        let llm = FakeTransport::new();
        llm.push_response(NormalizedResponse::text("A short video showing a demo."));
        let http = FakeHttp::new(vec![]);
        let config = config_for(&llm, vec![tmp.path().to_path_buf()], &http);
        let result =
            video_analyze_payload(&config, &args(video.to_str().unwrap(), "What is this?")).await;
        assert_eq!(result["success"], true, "{result}");
        assert!(
            result["analysis"]
                .as_str()
                .unwrap()
                .to_lowercase()
                .contains("demo"),
            "{result}"
        );
        let requests = llm.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].model, "video-model");
        assert_eq!(requests[0].temperature, Some(0.1));
        let content = requests[0].messages[0]["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["type"], "text");
        let prompt = content[0]["text"].as_str().unwrap();
        assert!(
            prompt.starts_with("Fully describe and explain everything happening in this video"),
            "{prompt}"
        );
        assert!(prompt.ends_with("What is this?"), "{prompt}");
        assert_eq!(content[1]["type"], "video_url");
        let url = content[1]["video_url"]["url"].as_str().unwrap();
        assert!(url.starts_with("data:video/mp4;base64,"), "{url}");
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(url.split(',').nth(1).unwrap())
            .unwrap();
        assert_eq!(decoded, bytes);
        assert!(
            http.captured_urls().is_empty(),
            "local path must not download"
        );
    }

    #[test]
    fn registration_lists_video_analyze() {
        let registry = HermesToolRegistry::new();
        let llm = FakeTransport::new();
        let http = FakeHttp::new(vec![]);
        let config = VideoToolConfig::new(Arc::new(llm), "video-model", vec![], http.clone());
        registry.register_video_analyze(config).unwrap();
        let names: Vec<String> = registry.list().iter().map(|s| s.name.clone()).collect();
        assert_eq!(names, ["video_analyze"]);
        assert!(registry.is_parallel_safe("video_analyze"));
    }

    #[tokio::test]
    async fn missing_fields_and_missing_model_are_named_errors() {
        let llm = FakeTransport::new();
        let http = FakeHttp::new(vec![]);
        let config = config_for(&llm, vec![], &http);
        let result = video_analyze_payload(&config, &json!({"question": "q"})).await;
        assert_eq!(result["success"], false, "{result}");
        assert!(
            result["error"]
                .as_str()
                .unwrap()
                .contains("missing required field 'video_url'"),
            "{result}"
        );
        let result =
            video_analyze_payload(&config, &json!({"video_url": "x.mp4", "question": "  "})).await;
        assert!(
            result["error"]
                .as_str()
                .unwrap()
                .contains("missing required field 'question'"),
            "{result}"
        );
        let llm2 = FakeTransport::new();
        let mut no_model = config_for(&llm2, vec![], &http);
        no_model.model = String::new();
        let result = video_analyze_payload(&no_model, &args("clip.mp4", "What?")).await;
        assert_eq!(result["success"], false, "{result}");
        let error = result["error"].as_str().unwrap();
        assert!(error.contains("Error analyzing video:"), "{error}");
        assert!(
            error.contains("no video-capable model configured"),
            "{error}"
        );
        assert!(error.contains("auxiliary.video.model"), "{error}");
        assert_eq!(llm2.request_count(), 0, "no model, no transport call");
    }

    #[tokio::test]
    async fn unsupported_extension_refused_before_transport() {
        let tmp = tempfile::TempDir::new().unwrap();
        let video = tmp.path().join("clip.flv");
        std::fs::write(&video, vec![0u8; 100]).unwrap();
        let llm = FakeTransport::new();
        let http = FakeHttp::new(vec![]);
        let config = config_for(&llm, vec![tmp.path().to_path_buf()], &http);
        let result =
            video_analyze_payload(&config, &args(video.to_str().unwrap(), "What is this?")).await;
        assert_eq!(result["success"], false, "{result}");
        assert!(
            result["analysis"]
                .as_str()
                .unwrap()
                .to_lowercase()
                .contains("unsupported video format"),
            "{result}"
        );
        assert_eq!(llm.request_count(), 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn env_symlink_read_guard_blocks_before_transport() {
        // Upstream regression: a .env symlinked with a video
        // extension must still be blocked, and the secret must
        // never reach the transport or the result.
        let tmp = tempfile::TempDir::new().unwrap();
        let secret_value = "sk-fake-video-test-secret";
        let env_file = tmp.path().join(".env");
        std::fs::write(&env_file, format!("OPENAI_API_KEY={secret_value}\n")).unwrap();
        let disguised = tmp.path().join("video.mp4");
        std::os::unix::fs::symlink(&env_file, &disguised).unwrap();
        let llm = FakeTransport::new();
        let http = FakeHttp::new(vec![]);
        let config = config_for(&llm, vec![tmp.path().to_path_buf()], &http);
        let result =
            video_analyze_payload(&config, &args(disguised.to_str().unwrap(), "What is this?"))
                .await;
        assert_eq!(result["success"], false, "{result}");
        let error = result["error"].as_str().unwrap().to_string();
        assert!(error.contains("secret-bearing environment file"), "{error}");
        assert!(!error.contains(secret_value), "{error}");
        assert!(
            !serde_json::to_string(&result)
                .unwrap()
                .contains(secret_value)
        );
        assert_eq!(llm.request_count(), 0);
    }

    #[tokio::test]
    async fn oversized_local_file_refused_from_metadata() {
        let tmp = tempfile::TempDir::new().unwrap();
        let video = tmp.path().join("big.mp4");
        let file = std::fs::File::create(&video).unwrap();
        // Sparse 40 MiB: base64 payload alone exceeds 50 MB.
        file.set_len(40 * 1024 * 1024).unwrap();
        drop(file);
        let llm = FakeTransport::new();
        let http = FakeHttp::new(vec![]);
        let config = config_for(&llm, vec![tmp.path().to_path_buf()], &http);
        let result =
            video_analyze_payload(&config, &args(video.to_str().unwrap(), "What is this?")).await;
        assert_eq!(result["success"], false, "{result}");
        assert!(
            result["error"]
                .as_str()
                .unwrap()
                .contains("Video too large for API"),
            "{result}"
        );
        assert_eq!(llm.request_count(), 0);
    }

    #[tokio::test]
    async fn data_url_input_and_outside_roots_refused() {
        let tmp = tempfile::TempDir::new().unwrap();
        let outside = tempfile::TempDir::new().unwrap();
        let video = outside.path().join("clip.mp4");
        std::fs::write(&video, vec![1u8; 16]).unwrap();
        let llm = FakeTransport::new();
        let http = FakeHttp::new(vec![]);
        let config = config_for(&llm, vec![tmp.path().to_path_buf()], &http);
        let result =
            video_analyze_payload(&config, &args("data:video/mp4;base64,AAAA", "What?")).await;
        assert_eq!(result["success"], false, "{result}");
        assert!(
            result["error"]
                .as_str()
                .unwrap()
                .contains("Invalid video source"),
            "{result}"
        );
        let result = video_analyze_payload(&config, &args(video.to_str().unwrap(), "What?")).await;
        assert_eq!(result["success"], false, "{result}");
        assert!(
            result["error"]
                .as_str()
                .unwrap()
                .contains("outside the allowed workspace/profile roots"),
            "{result}"
        );
        assert_eq!(llm.request_count(), 0);
    }

    #[tokio::test]
    async fn url_guard_refuses_http_and_private_hosts() {
        let llm = FakeTransport::new();
        let http = FakeHttp::new(vec![]);
        let config = config_for(&llm, vec![], &http);
        for (url, needle) in [
            ("http://videos.example.test/clip.mp4", "must use https"),
            ("https://evil.example.test/clip.mp4", "non-public"),
            ("https://127.0.0.1/clip.mp4", "IP literal"),
            ("https://user:pass@videos.example.test/clip.mp4", "userinfo"),
        ] {
            let result = video_analyze_payload(&config, &args(url, "What?")).await;
            assert_eq!(result["success"], false, "{url}: {result}");
            let error = result["error"].as_str().unwrap();
            assert!(error.contains(needle), "{url}: {error}");
            assert!(error.contains("video URL"), "{url}: {error}");
        }
        assert!(
            http.captured_urls().is_empty(),
            "guard refusals must never reach the download transport"
        );
        assert_eq!(llm.request_count(), 0);
    }

    #[tokio::test]
    async fn url_success_follows_redirect_and_sends_mp4_bytes() {
        let llm = FakeTransport::new();
        llm.push_response(NormalizedResponse::text("remote clip analyzed"));
        let remote = b"REMOTE-VIDEO-BYTES".to_vec();
        let redirect = HttpResponse {
            status: 302,
            headers: vec![("location".into(), "/final/clip".into())],
            body: vec![],
        };
        let http = FakeHttp::new(vec![redirect, ok_body(remote.clone())]);
        let config = config_for(&llm, vec![], &http);
        let result = video_analyze_payload(
            &config,
            &args("https://videos.example.test/start/clip", "Describe"),
        )
        .await;
        assert_eq!(result["success"], true, "{result}");
        assert_eq!(
            http.captured_urls(),
            [
                "https://videos.example.test/start/clip",
                "https://videos.example.test/final/clip"
            ]
        );
        let requests = llm.requests();
        let url = requests[0].messages[0]["content"][1]["video_url"]["url"]
            .as_str()
            .unwrap();
        assert!(url.starts_with("data:video/mp4;base64,"), "{url}");
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(url.split(',').nth(1).unwrap())
            .unwrap();
        assert_eq!(decoded, remote);
    }

    #[tokio::test]
    async fn url_transient_5xx_retries_but_404_fails_fast() {
        let llm = FakeTransport::new();
        llm.push_response(NormalizedResponse::text("ok after retry"));
        let http = FakeHttp::new(vec![status_response(503), ok_body(b"v".to_vec())]);
        let config = config_for(&llm, vec![], &http);
        let result = video_analyze_payload(
            &config,
            &args("https://videos.example.test/clip.mp4", "Describe"),
        )
        .await;
        assert_eq!(result["success"], true, "{result}");
        assert_eq!(http.captured_urls().len(), 2, "5xx must retry");

        let llm2 = FakeTransport::new();
        let http2 = FakeHttp::new(vec![status_response(404)]);
        let config2 = config_for(&llm2, vec![], &http2);
        let result = video_analyze_payload(
            &config2,
            &args("https://videos.example.test/clip.mp4", "Describe"),
        )
        .await;
        assert_eq!(result["success"], false, "{result}");
        assert!(
            result["error"].as_str().unwrap().contains("HTTP 404"),
            "{result}"
        );
        assert_eq!(http2.captured_urls().len(), 1, "404 must fail fast");
        assert_eq!(llm2.request_count(), 0);
    }

    #[tokio::test]
    async fn empty_response_retries_once_and_capability_errors_classify() {
        let tmp = tempfile::TempDir::new().unwrap();
        let video = tmp.path().join("clip.mp4");
        std::fs::write(&video, vec![7u8; 32]).unwrap();
        let http = FakeHttp::new(vec![]);

        let llm = FakeTransport::new();
        llm.push_response(NormalizedResponse::text(""));
        llm.push_response(NormalizedResponse::text("second try worked"));
        let config = config_for(&llm, vec![tmp.path().to_path_buf()], &http);
        let result = video_analyze_payload(&config, &args(video.to_str().unwrap(), "What?")).await;
        assert_eq!(result["success"], true, "{result}");
        assert_eq!(result["analysis"], "second try worked");
        assert_eq!(llm.request_count(), 2, "empty content retries once");

        let llm2 = FakeTransport::new();
        llm2.push_error(TransportError::Provider(
            "400: model does not support video input".to_string(),
        ));
        let config2 = config_for(&llm2, vec![tmp.path().to_path_buf()], &http);
        let result = video_analyze_payload(&config2, &args(video.to_str().unwrap(), "What?")).await;
        assert_eq!(result["success"], false, "{result}");
        let analysis = result["analysis"].as_str().unwrap();
        assert!(
            analysis.contains("does not support video analysis"),
            "{analysis}"
        );
        assert!(analysis.contains("google/gemini-2.5-flash"), "{analysis}");
    }

    #[tokio::test]
    async fn video_analysis_refuses_incomplete_nonempty_text() {
        let tmp = tempfile::TempDir::new().unwrap();
        let video = tmp.path().join("demo.mp4");
        std::fs::write(&video, vec![0u8, 1, 2, 3, 250]).unwrap();
        let http = FakeHttp::new(vec![]);
        for finish_reason in ["length", "incomplete"] {
            let llm = FakeTransport::new();
            llm.push_response(NormalizedResponse {
                text: "partial image description".to_string(),
                tool_calls: Vec::new(),
                finish_reason: Some(finish_reason.to_string()),
                usage: None,
            });
            let config = config_for(&llm, vec![tmp.path().to_path_buf()], &http);
            let result =
                video_analyze_payload(&config, &args(video.to_str().unwrap(), "What is this?"))
                    .await;
            assert_eq!(result["success"], false, "{finish_reason}: {result}");
            assert_eq!(
                result["error"],
                "Error analyzing video: Provider returned an incomplete video analysis",
                "{finish_reason}: {result}"
            );
            let serialized = serde_json::to_string(&result).unwrap();
            assert!(
                !serialized.contains("partial image description"),
                "{finish_reason}: partial text must not leak: {result}"
            );
            assert_eq!(
                llm.request_count(),
                1,
                "{finish_reason}: incomplete text must not retry"
            );
        }
    }
}
