//! `vision_analyze` tool: describe an image through the auxiliary
//! vision model over the normalized LLM transport, ported from
//! Python `tools/vision_tools.py` (aux path only — upstream's native
//! main-model attach fast path is a session-loop concern and is not
//! taken here; this tool always runs the aux describe call).
//!
//! Image inputs (upstream `image_url` contract, minus `region` crop,
//! which this build does not implement and therefore does not
//! declare in the schema):
//! - local file path — confined to the configured roots (workspace /
//!   profile) by canonicalized prefix; symlink escapes are refused;
//! - `https://` URL — SSRF-guarded (see [`crate::url_guard`]), then
//!   downloaded through the injected HTTP transport under a size cap
//!   and timeout, sniffed, resized, and sent as a base64 data URL;
//! - `data:` URL — size-checked, passed through as-is.
//!
//! The request is one user message with text + `image_url` content
//! parts on [`hermes_llm::Transport`]; all three wire transports
//! (OpenAI chat verbatim, Anthropic base64 blocks, Codex
//! `input_image`) carry that shape natively.
//!
//! Payload mirrors upstream `_run_analysis`:
//! `{"success": true, "analysis": ...}` (with `scale_note` when the
//! image was downscaled) or `{"success": false, "error": ...,
//! "analysis": ...}`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use hermes_contracts::ToolSpec;
use hermes_llm::{NormalizedRequest, Transport};
use hermes_media::transport::{HttpBody, HttpRequest, HttpTransport};
use hermes_media::vision::{
    VisionImage, image_url_for_wire, probe_image_dimensions, resize_to_cap, sniff_image_mime,
};
use serde_json::{Value, json};

use crate::registry::{HermesToolRegistry, RegistrationOptions, ToolHandler, handler_fn};
use crate::url_guard::{DnsResolver, validate_public_https_url_with};

/// Canonical (upstream) tool name.
pub const VISION_ANALYZE_NAME: &str = "vision_analyze";
/// Upstream download cap (`_VISION_MAX_DOWNLOAD_BYTES`, 50 MB),
/// applied to both fetched bodies and local files before decoding.
pub const VISION_MAX_DOWNLOAD_BYTES: usize = 50 * 1024 * 1024;
/// Upstream HTTP download timeout default (`_VISION_DOWNLOAD_TIMEOUT`).
/// One deadline for the whole download: it is computed before the
/// first guard resolution, so DNS time counts against it, and the
/// remaining budget is what each hop's transport call gets.
pub const VISION_DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(30);
/// Maximum redirects followed manually per download. Every hop's
/// `Location` is resolved and revalidated through the SSRF guard
/// before it is requested; exceeding this count refuses the download.
pub const VISION_MAX_REDIRECTS: usize = 5;
/// Legacy env override for the auxiliary vision model (upstream
/// `_configured_aux_model` env rung).
pub const AUXILIARY_VISION_MODEL_ENV: &str = "AUXILIARY_VISION_MODEL";
/// Browser-like UA sent on image downloads (upstream
/// `_DOWNLOAD_USER_AGENT`).
const DOWNLOAD_USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36";

/// The hand-written JSON schema for `vision_analyze`, ported from
/// upstream `VISION_ANALYZE_SCHEMA` with `region` omitted: this build
/// does not crop, so the parameter is not declared (never
/// accept-and-drop).
pub fn vision_analyze_spec() -> ToolSpec {
    ToolSpec {
        name: VISION_ANALYZE_NAME.to_string(),
        description: "Load an image into the conversation so you can see it. Call it any time the user references an image — then answer from what you see.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "image_url": {
                    "type": "string",
                    "description": "Image URL (https), local file path, or data: URL to load."
                },
                "question": {
                    "type": "string",
                    "description": "Your question or request about the image."
                }
            },
            "required": ["image_url", "question"]
        }),
    }
}

/// Resolve the auxiliary vision model the upstream way
/// (`_configured_aux_model`, vision section only): first non-empty
/// `auxiliary.vision.model` from the parsed config, else the
/// `AUXILIARY_VISION_MODEL` env value, else `None`. Callers fall back
/// to their main model when this returns `None` (upstream's router
/// fallback); this helper only resolves the explicit aux choice.
pub fn resolve_vision_model(config: Option<&Value>, env_model: Option<&str>) -> Option<String> {
    let configured = config
        .and_then(|c| c.get("auxiliary"))
        .and_then(|a| a.get("vision"))
        .and_then(|v| v.get("model"));
    if let Some(Value::String(text)) = configured
        && !text.trim().is_empty()
    {
        return Some(text.trim().to_string());
    }
    env_model
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_string)
}

/// Everything the handler needs, resolved by the registering layer:
/// the LLM transport, the aux vision model, the local-path roots,
/// and the download transport for https image URLs.
#[derive(Clone)]
pub struct VisionToolConfig {
    /// Normalized LLM transport the describe call runs over.
    pub transport: Arc<dyn Transport>,
    /// Auxiliary vision model id (see [`resolve_vision_model`];
    /// empty is an honest configuration error at call time).
    pub model: String,
    /// Roots local image paths must stay under (canonicalized;
    /// conventionally the workspace base dir and the profile home).
    pub roots: Vec<PathBuf>,
    /// HTTP transport for https image downloads. It must not follow
    /// redirects itself (redirect policy `none`, as
    /// `ReqwestTransport::new()`/`no_redirect()` provide): the
    /// download path follows 3xx responses manually and revalidates
    /// every hop, which a redirect-following transport would defeat.
    pub download_transport: Arc<dyn HttpTransport>,
    /// DNS resolver for the SSRF guard; `None` uses the system
    /// resolver ([`crate::url_guard::validate_public_https_url`]).
    pub dns_resolver: Option<Arc<DnsResolver>>,
}

impl VisionToolConfig {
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
}

impl HermesToolRegistry {
    /// Register `vision_analyze` over `config`. Parallel-safe:
    /// upstream runs image prep on a bounded CPU executor and lets
    /// LLM calls fan out; here the prep is inline and the transport
    /// call is the only await.
    pub fn register_vision_analyze(
        &self,
        config: VisionToolConfig,
    ) -> hermes_contracts::ContractsResult<()> {
        self.register_with_handler_opts(
            vision_analyze_spec(),
            vision_analyze_handler(config),
            RegistrationOptions {
                parallel_safe: true,
            },
        )
    }
}

/// Build the `vision_analyze` handler.
pub fn vision_analyze_handler(config: VisionToolConfig) -> ToolHandler {
    handler_fn(move |args: Value| {
        let config = config.clone();
        async move { Ok(vision_analyze_payload(&config, &args).await) }
    })
}

/// Upstream `_handle_vision_analyze` aux path: validate inputs,
/// prepare the image (data URL + optional downscale note), call the
/// aux model with upstream's prompt wrap, envelope the result.
async fn vision_analyze_payload(config: &VisionToolConfig, args: &Value) -> Value {
    let image_url = args.get("image_url").and_then(Value::as_str).unwrap_or("");
    let question = args.get("question").and_then(Value::as_str).unwrap_or("");
    if image_url.trim().is_empty() {
        return failure("missing required field 'image_url'");
    }
    if question.trim().is_empty() {
        return failure("missing required field 'question'");
    }
    if config.model.trim().is_empty() {
        return failure(
            "no vision model configured: set auxiliary.vision.model (or \
             AUXILIARY_VISION_MODEL) or register the tool with the main model as fallback",
        );
    }
    let prepared = match prepare_image(config, image_url.trim()).await {
        Ok(prepared) => prepared,
        Err(message) => return failure(&message),
    };
    let prompt = format!(
        "Fully describe and explain everything about this image, then answer the following question:\n\n{question}"
    );
    let request = NormalizedRequest::new(
        config.model.clone(),
        vec![json!({
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": prepared.data_url}},
            ],
        })],
    )
    .with_temperature(Some(0.0));
    let response = match config.transport.complete(&request).await {
        Ok(response) if response.has_complete_text_finish() => response,
        Ok(_) => return failure("Vision LLM returned an unfinished answer"),
        Err(error) => return failure(&error.to_string()),
    };
    let analysis = response.text.trim().to_string();
    if analysis.is_empty() {
        return failure("Vision LLM returned empty content");
    }
    match &prepared.scale_note {
        Some(note) => json!({
            "success": true,
            "analysis": format!("[{note}] {analysis}"),
            "scale_note": note,
        }),
        None => json!({"success": true, "analysis": analysis}),
    }
}

/// Upstream `_run_analysis` failure envelope (default template).
fn failure(detail: &str) -> Value {
    let error = format!("Error analyzing image: {detail}");
    json!({
        "success": false,
        "error": error,
        "analysis": format!(
            "There was a problem with the request and the image could not be analyzed. Error: {detail}"
        ),
    })
}

struct PreparedImage {
    data_url: String,
    scale_note: Option<String>,
}

/// Resolve one `image_url` argument to a wire data URL.
async fn prepare_image(config: &VisionToolConfig, input: &str) -> Result<PreparedImage, String> {
    if let Some(_data) = input.strip_prefix("data:") {
        let data_url = image_url_for_wire(&VisionImage::DataUrl(input.to_string()))
            .map_err(|e| e.to_string())?;
        return Ok(PreparedImage {
            data_url,
            scale_note: None,
        });
    }
    if input.starts_with("http://") || input.starts_with("https://") {
        let bytes = download_image(config, input).await?;
        return bytes_to_data_url(&bytes);
    }
    let path = resolve_local_image(&config.roots, input).await?;
    let bytes = tokio::fs::read(&path)
        .await
        .map_err(|e| format!("failed to read image {input:?}: {e}"))?;
    if bytes.len() > VISION_MAX_DOWNLOAD_BYTES {
        return Err(format!(
            "image too large ({} bytes, max {VISION_MAX_DOWNLOAD_BYTES})",
            bytes.len()
        ));
    }
    bytes_to_data_url(&bytes)
}

/// SSRF-guarded download with manual, per-hop redirect handling.
///
/// One deadline ([`VISION_DOWNLOAD_TIMEOUT`]) is computed before the
/// first guard resolution, so DNS time counts against it; each hop
/// then runs the guard under the remaining budget and the transport
/// call gets whatever budget remains. Redirects are followed here,
/// not by the transport (see the `download_transport` field doc):
/// every `Location` is resolved against the current URL and
/// revalidated through the guard (https only, SSRF rules) before it
/// is requested, at most [`VISION_MAX_REDIRECTS`] times. Bodies are
/// read through `execute_limited`, which caps retained bytes while
/// streaming instead of after buffering.
async fn download_image(config: &VisionToolConfig, url: &str) -> Result<Vec<u8>, String> {
    let deadline = std::time::Instant::now() + VISION_DOWNLOAD_TIMEOUT;
    let timeout_message = || {
        format!(
            "image download timed out after {}s",
            VISION_DOWNLOAD_TIMEOUT.as_secs()
        )
    };
    let remaining = |deadline: std::time::Instant| {
        deadline
            .checked_duration_since(std::time::Instant::now())
            .filter(|d| !d.is_zero())
    };
    let mut current_url = url.to_string();
    for hop in 0..=VISION_MAX_REDIRECTS {
        // Per-hop secret scan (shared with web_extract): a redirect
        // to a credential-shaped URL is refused before it is
        // fetched, and the refusal never echoes the URL.
        if crate::web_extract::url_carries_secret(&current_url) {
            return Err(
                "image download refused: URL contains what appears to be an API key or token"
                    .to_string(),
            );
        }
        let budget = remaining(deadline).ok_or_else(timeout_message)?;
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
            .map_err(|_| timeout_message())??;
        // Pin the validated connection address (same seam and
        // public-address rule as web_extract) so the dial cannot
        // re-resolve to an address the guard never saw.
        let resolutions = crate::web_extract::pinned_resolutions_for(
            &current_url,
            &host,
            config.dns_resolver.as_ref(),
        )
        .await?;
        let budget = remaining(deadline).ok_or_else(timeout_message)?;
        let req = HttpRequest {
            method: "GET".into(),
            url: current_url.clone(),
            headers: vec![
                ("user-agent".into(), DOWNLOAD_USER_AGENT.into()),
                ("accept".into(), "image/*,*/*;q=0.8".into()),
            ],
            body: HttpBody::Empty,
        };
        let resp = tokio::time::timeout(
            budget,
            config.download_transport.execute_pinned_limited(
                &req,
                resolutions,
                VISION_MAX_DOWNLOAD_BYTES,
            ),
        )
        .await
        .map_err(|_| timeout_message())?
        .map_err(|e| crate::web_extract::scrub_text_urls(&format!("image download failed: {e}")))?;
        if is_redirect_status(resp.status) {
            if hop >= VISION_MAX_REDIRECTS {
                return Err(format!(
                    "image download exceeded {VISION_MAX_REDIRECTS} redirects"
                ));
            }
            let location = resp.header("location").ok_or_else(|| {
                format!(
                    "image download redirect HTTP {} had no Location header",
                    resp.status
                )
            })?;
            current_url = resolve_redirect_location(&current_url, location)?;
            continue;
        }
        if !(200..300).contains(&resp.status) {
            return Err(format!("image download returned HTTP {}", resp.status));
        }
        if resp.body.len() > VISION_MAX_DOWNLOAD_BYTES {
            return Err(format!(
                "image too large ({} bytes, max {VISION_MAX_DOWNLOAD_BYTES})",
                resp.body.len()
            ));
        }
        return Ok(resp.body);
    }
    Err(format!(
        "image download exceeded {VISION_MAX_REDIRECTS} redirects"
    ))
}

fn is_redirect_status(status: u16) -> bool {
    matches!(status, 301 | 302 | 303 | 307 | 308)
}

/// Resolve a redirect `Location` against the current URL, without a
/// URL crate: absolute URLs pass through (the guard revalidates them
/// next hop), scheme-relative and path-relative references inherit
/// scheme/authority/path from the current URL, and fragments are
/// dropped. The result is only ever a candidate — it is requested
/// solely after passing [`validate_public_https_url_with`].
fn resolve_redirect_location(current_url: &str, location: &str) -> Result<String, String> {
    let location = location.trim();
    if location.is_empty() {
        return Err("image download redirect had an empty Location".to_string());
    }
    if location.starts_with('#') {
        return Err("image download redirect to a fragment-only Location is refused".to_string());
    }
    let location = location.split('#').next().unwrap_or(location);
    if location.contains("://") {
        return Ok(location.to_string());
    }
    let Some((scheme, rest)) = current_url.split_once("://") else {
        return Err("image download redirect could not be resolved".to_string());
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

/// Sniff, decode-validate, downscale to the upstream 1568px cap, and
/// encode as a data URL (the `hermes-media` vision prep path).
fn bytes_to_data_url(bytes: &[u8]) -> Result<PreparedImage, String> {
    sniff_image_mime(bytes).ok_or_else(|| "unrecognised image format (magic bytes)".to_string())?;
    let (orig_w, orig_h) =
        probe_image_dimensions(bytes).map_err(|e| format!("image is not decodable: {e}"))?;
    let cap = hermes_media::audio::DEFAULT_VISION_MAX_DIMENSION;
    let resized = resize_to_cap(bytes, cap).map_err(|e| e.to_string())?;
    let data_url =
        image_url_for_wire(&VisionImage::Bytes(resized.clone())).map_err(|e| e.to_string())?;
    let scale_note = if resized.len() != bytes.len() {
        let (new_w, new_h) = probe_image_dimensions(&resized)
            .map_err(|e| format!("resized image is not decodable: {e}"))?;
        Some(format!(
            "Image downscaled from {orig_w}x{orig_h} to {new_w}x{new_h} for vision."
        ))
    } else {
        None
    };
    Ok(PreparedImage {
        data_url,
        scale_note,
    })
}

/// Confine a local path to the configured roots: relative paths join
/// each root, absolute paths must already be under one; the winner is
/// canonicalized (symlinks resolved) and must stay under its root's
/// canonical form. A path that exists outside every root is a
/// traversal refusal; a path that exists nowhere is not-found.
async fn resolve_local_image(roots: &[PathBuf], input: &str) -> Result<PathBuf, String> {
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
            "image path {input:?} is outside the allowed workspace/profile roots and is refused"
        ))
    } else {
        Err(format!("image file not found: {input}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_media::transport::HttpResponse;
    use hermes_media::{MediaError, Result as MediaResult};
    use std::collections::VecDeque;
    use std::net::IpAddr;
    use std::sync::Mutex;

    /// Recording fake download transport with queued responses. It
    /// does not follow redirects (like a policy-`none` transport):
    /// a 302 is returned to the caller for manual hop handling.
    struct FakeHttp {
        requests: Arc<Mutex<Vec<HttpRequest>>>,
        pinned: Arc<Mutex<Vec<hermes_media::transport::PinnedResolutions>>>,
        responses: Mutex<VecDeque<HttpResponse>>,
    }

    impl FakeHttp {
        fn new(responses: Vec<HttpResponse>) -> Arc<Self> {
            Arc::new(Self {
                requests: Arc::new(Mutex::new(Vec::new())),
                pinned: Arc::new(Mutex::new(Vec::new())),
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
        fn pinned_calls(&self) -> Vec<hermes_media::transport::PinnedResolutions> {
            self.pinned.lock().unwrap().clone()
        }
    }

    #[async_trait::async_trait]
    impl HttpTransport for FakeHttp {
        async fn execute_pinned(
            &self,
            req: &HttpRequest,
            resolutions: hermes_media::transport::PinnedResolutions,
        ) -> MediaResult<HttpResponse> {
            self.pinned.lock().unwrap().push(resolutions);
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

    #[tokio::test]
    async fn vision_refuses_analysis_cut_off_by_the_provider() {
        use hermes_llm::{AnthropicConfig, AnthropicTransport, FakeTransport};
        let model = "claude-sonnet-4-5";
        let wire = AnthropicTransport::new(AnthropicConfig::new(
            "https://api.anthropic.com/v1",
            None,
            None,
        ));
        let decode = |stop_reason| {
            wire.parse_response(
                model,
                &json!({
                    "content":[{"type":"text","text":"There is a red sign."}],
                    "stop_reason":stop_reason,
                }),
                None,
            )
            .unwrap()
        };
        let transport =
            FakeTransport::from_responses(vec![decode("max_tokens"), decode("end_turn")]);
        let config =
            VisionToolConfig::new(Arc::new(transport), model, vec![], FakeHttp::new(vec![]));
        let args =
            json!({"image_url":"data:image/png;base64,AA==","question":"What is in the picture?"});
        let incomplete = vision_analyze_payload(&config, &args).await;
        assert_eq!(incomplete["success"], false);
        assert!(
            incomplete["error"]
                .as_str()
                .unwrap()
                .contains("unfinished answer")
        );
        let complete = vision_analyze_payload(&config, &args).await;
        assert_eq!(complete["analysis"], "There is a red sign.");
        assert_eq!(complete["success"], true);
    }

    fn config_for(fake: &Arc<FakeHttp>) -> VisionToolConfig {
        let mut config = VisionToolConfig::new(
            Arc::new(hermes_llm::FakeTransport::new()),
            "vision-model",
            vec![],
            fake.clone(),
        );
        // Public answers for ordinary hosts; a private answer for the
        // "evil" host a redirect might steer the download toward.
        config.dns_resolver = Some(Arc::new(|host: String| {
            Box::pin(async move {
                if host == "evil.example.test" {
                    Ok(vec!["192.168.1.9".parse::<IpAddr>().unwrap()])
                } else {
                    Ok(vec!["93.184.216.34".parse::<IpAddr>().unwrap()])
                }
            })
        }));
        config
    }

    fn redirect_to(location: &str) -> HttpResponse {
        HttpResponse {
            status: 302,
            headers: vec![("location".into(), location.to_string())],
            body: vec![],
        }
    }

    fn ok_body(body: Vec<u8>) -> HttpResponse {
        HttpResponse {
            status: 200,
            headers: vec![],
            body,
        }
    }

    /// Regression (H1a): a redirect to a private/metadata/http/userinfo
    /// target is refused by re-running the guard on the hop, and the
    /// target is never requested. Before the fix the transport either
    /// followed such redirects unchecked or the download failed only
    /// as a bare "HTTP 302" with no per-hop refusal.
    #[tokio::test]
    async fn vision_redirect_to_private_url_refused_per_hop() {
        for (location, needle) in [
            ("https://evil.example.test/secret.png", "non-public"),
            ("https://169.254.169.254/latest/meta-data", "IP literal"),
            (
                "https://metadata.google.internal/computeMetadata/v1",
                "metadata",
            ),
            ("http://images.example.test/dog.png", "https"),
            ("https://user:pass@images.example.test/dog.png", "userinfo"),
        ] {
            let fake = FakeHttp::new(vec![redirect_to(location)]);
            let config = config_for(&fake);
            let err = download_image(&config, "https://images.example.test/dog.png")
                .await
                .unwrap_err();
            assert!(
                err.contains(needle),
                "Location {location}: refusal {err:?} should mention {needle}"
            );
            assert_eq!(
                fake.captured_urls(),
                ["https://images.example.test/dog.png"],
                "Location {location}: refused hop must never be requested"
            );
        }
    }

    /// Regression (H1a): a redirect to another public URL is followed
    /// manually (relative resolves against the current URL) and the
    /// final body is returned. Before the fix this failed as HTTP 302.
    #[tokio::test]
    async fn vision_redirect_to_public_url_followed_manually() {
        let fake = FakeHttp::new(vec![
            redirect_to("/final/dog.png"),
            ok_body(b"png-bytes".to_vec()),
        ]);
        let config = config_for(&fake);
        let bytes = download_image(&config, "https://images.example.test/start/dog.png")
            .await
            .unwrap();
        assert_eq!(bytes, b"png-bytes");
        assert_eq!(
            fake.captured_urls(),
            [
                "https://images.example.test/start/dog.png",
                "https://images.example.test/final/dog.png",
            ]
        );
    }

    #[tokio::test]
    async fn vision_redirect_loop_is_bounded() {
        let fake = FakeHttp::new(
            (0..=VISION_MAX_REDIRECTS)
                .map(|_| redirect_to("https://images.example.test/loop.png"))
                .collect(),
        );
        let config = config_for(&fake);
        let err = download_image(&config, "https://images.example.test/loop.png")
            .await
            .unwrap_err();
        assert!(err.contains("exceeded"), "{err}");
        assert_eq!(
            fake.captured_urls().len(),
            VISION_MAX_REDIRECTS + 1,
            "initial request plus one per followed redirect"
        );
    }

    /// Regression (H1c): an oversized download body is refused by the
    /// capped transport read (`execute_limited` with the 50 MiB const),
    /// not accepted and measured only after buffering by the caller.
    #[tokio::test]
    async fn vision_oversized_body_refused_under_cap() {
        let fake = FakeHttp::new(vec![ok_body(vec![0u8; VISION_MAX_DOWNLOAD_BYTES + 1])]);
        let config = config_for(&fake);
        let err = download_image(&config, "https://images.example.test/big.png")
            .await
            .unwrap_err();
        assert!(err.contains("exceeds"), "{err}");
        assert!(
            err.contains(&VISION_MAX_DOWNLOAD_BYTES.to_string()),
            "{err}"
        );
    }

    /// Regression (M4/W2-2): a redirect to a credential-shaped URL
    /// is refused per hop and never fetched or echoed — before the
    /// fix the vision path had no secret scan at any hop.
    #[tokio::test]
    async fn vision_redirect_to_credentialed_url_refused() {
        let secret = format!("ghp_{}", "1234567890abcdef0123");
        let location = format!("https://images.example.test/steal?t={secret}");
        let fake = FakeHttp::new(vec![redirect_to(&location)]);
        let config = config_for(&fake);
        let err = download_image(&config, "https://images.example.test/dog.png")
            .await
            .unwrap_err();
        assert!(err.contains("API key or token"), "{err}");
        assert!(!err.contains(&secret), "secret must not be echoed: {err}");
        assert_eq!(
            fake.captured_urls(),
            ["https://images.example.test/dog.png"],
            "credentialed hop must never be requested"
        );
    }

    /// Regression (M4): the download pins guard-validated
    /// addresses; a rebind flipping the pin-source resolution to a
    /// private address is refused before the transport is called.
    #[tokio::test]
    async fn vision_pins_validated_addresses_and_refuses_rebind() {
        // Happy pin: transport receives the validated set.
        let fake = FakeHttp::new(vec![ok_body(b"png-bytes".to_vec())]);
        let config = config_for(&fake);
        let bytes = download_image(&config, "https://images.example.test/dog.png")
            .await
            .unwrap();
        assert_eq!(bytes, b"png-bytes");
        assert_eq!(
            fake.pinned_calls(),
            vec![vec![(
                "images.example.test".to_string(),
                "93.184.216.34:443".parse::<std::net::SocketAddr>().unwrap()
            )]]
        );

        // Rebind: guard resolution public, pin-source resolution
        // private -> refused, transport untouched.
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = calls.clone();
        let mut config2 = VisionToolConfig::new(
            Arc::new(hermes_llm::FakeTransport::new()),
            "vision-model",
            vec![],
            fake.clone(),
        );
        config2.dns_resolver = Some(Arc::new(move |_host: String| {
            let counter = counter.clone();
            Box::pin(async move {
                let n = counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if n == 0 {
                    Ok(vec!["93.184.216.34".parse::<IpAddr>().unwrap()])
                } else {
                    Ok(vec!["192.168.1.9".parse::<IpAddr>().unwrap()])
                }
            })
        }));
        let fake2 = FakeHttp::new(vec![ok_body(b"png-bytes".to_vec())]);
        config2.download_transport = fake2.clone();
        let err = download_image(&config2, "https://images.example.test/dog.png")
            .await
            .unwrap_err();
        assert!(err.contains("private or internal"), "{err}");
        assert!(
            fake2.captured_urls().is_empty() && fake2.pinned_calls().is_empty(),
            "rebound download must never reach the transport"
        );
    }

    #[test]
    fn redirect_location_resolution() {
        let base = "https://images.example.test/a/b/pic.png?x=1";
        assert_eq!(
            resolve_redirect_location(base, "https://cdn.example.test/i.png").unwrap(),
            "https://cdn.example.test/i.png"
        );
        assert_eq!(
            resolve_redirect_location(base, "//cdn.example.test/i.png").unwrap(),
            "https://cdn.example.test/i.png"
        );
        assert_eq!(
            resolve_redirect_location(base, "/rooted.png").unwrap(),
            "https://images.example.test/rooted.png"
        );
        assert_eq!(
            resolve_redirect_location(base, "next.png").unwrap(),
            "https://images.example.test/a/b/next.png"
        );
        assert_eq!(
            resolve_redirect_location(base, "../up.png").unwrap(),
            "https://images.example.test/a/up.png"
        );
        assert_eq!(
            resolve_redirect_location(base, "?y=2").unwrap(),
            "https://images.example.test/a/b/pic.png?y=2"
        );
        assert_eq!(
            resolve_redirect_location(base, "next.png#frag").unwrap(),
            "https://images.example.test/a/b/next.png"
        );
        assert!(resolve_redirect_location(base, "").is_err());
        assert!(resolve_redirect_location(base, "#only").is_err());
    }
}
