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
pub const VISION_DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(30);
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
    /// HTTP transport for https image downloads.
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
        Ok(response) => response,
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

/// SSRF-guarded download: guard first (refusals never reach the
/// transport), then one GET under the timeout and byte caps.
async fn download_image(config: &VisionToolConfig, url: &str) -> Result<Vec<u8>, String> {
    match &config.dns_resolver {
        Some(resolver) => validate_public_https_url_with(url, resolver.as_ref()).await?,
        None => crate::url_guard::validate_public_https_url(url).await?,
    };
    let req = HttpRequest {
        method: "GET".into(),
        url: url.to_string(),
        headers: vec![
            ("user-agent".into(), DOWNLOAD_USER_AGENT.into()),
            ("accept".into(), "image/*,*/*;q=0.8".into()),
        ],
        body: HttpBody::Empty,
    };
    let resp = tokio::time::timeout(
        VISION_DOWNLOAD_TIMEOUT,
        config.download_transport.execute(&req),
    )
    .await
    .map_err(|_| {
        format!(
            "image download timed out after {}s",
            VISION_DOWNLOAD_TIMEOUT.as_secs()
        )
    })?
    .map_err(|e| format!("image download failed: {e}"))?;
    if !(200..300).contains(&resp.status) {
        return Err(format!("image download returned HTTP {}", resp.status));
    }
    if resp.body.len() > VISION_MAX_DOWNLOAD_BYTES {
        return Err(format!(
            "image too large ({} bytes, max {VISION_MAX_DOWNLOAD_BYTES})",
            resp.body.len()
        ));
    }
    Ok(resp.body)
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
