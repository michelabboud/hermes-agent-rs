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
    HttpBody, HttpRequest, HttpTransport, MultipartPart, PinnedResolutions, auth_header, join_url,
    validate_base_url,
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
    /// Model override; falls back to the client default.
    pub model: Option<String>,
    /// FAL generation override (filtered to the model whitelist).
    pub num_inference_steps: Option<i64>,
    /// FAL generation override (filtered to the model whitelist).
    pub guidance_scale: Option<f64>,
    /// FAL generation override (filtered to the model whitelist).
    pub num_images: Option<i64>,
    /// FAL generation override (filtered to the model whitelist).
    pub output_format: Option<String>,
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
    /// Provider-reported revised prompt (OpenAI-shaped results).
    pub revised_prompt: Option<String>,
    /// Wire `size` actually sent (OpenAI-shaped results).
    pub size: Option<String>,
    /// Quality tier actually sent (OpenAI-shaped results).
    pub quality: Option<String>,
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
            revised_prompt: first
                .get("revised_prompt")
                .and_then(|r| r.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            size: None,
            quality: None,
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

// ---------------------------------------------------------------------------
// Real provider subset (B6-3): FAL queue, DeepInfra sync, OpenAI images.
// Ports: tools/fal_common.py queue submit/poll (FAL_QUEUE_POLL_SECONDS=2.0),
// tools/image_generation_catalog.py payload rules, plugins/image_gen/_common.py
// OPENAI_SIZES + materialize order (b64 first), plugins/image_gen/openai tiers.
// ---------------------------------------------------------------------------

/// FAL queue poll cadence (upstream `FAL_QUEUE_POLL_SECONDS`).
pub const FAL_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_secs(2);
/// FAL queue poll budget: 300 polls at 2s = 600s wall clock.
pub const FAL_MAX_POLLS: usize = 300;
/// FAL video poll budget: 450 polls at 2s = 900s (upstream OpenAI-compat deadline).
pub const FAL_VIDEO_MAX_POLLS: usize = 450;
/// FAL image queue wall-clock deadline across submit, sleeps, and poll
/// I/O (matches the 300x2s upstream budget). The attempt cap alone does
/// not bound wall time when poll I/O is slow.
pub const FAL_POLL_DEADLINE: std::time::Duration = std::time::Duration::from_secs(600);
/// FAL video queue wall-clock deadline (matches the 450x2s budget).
pub const FAL_VIDEO_POLL_DEADLINE: std::time::Duration = std::time::Duration::from_secs(900);
/// HTTPS hosts always approved for authenticated FAL queue requests, in
/// addition to the operator-configured base host.
pub const FAL_APPROVED_HOSTS: [&str; 2] = ["queue.fal.run", "fal.run"];
/// Inlined source budget in data-URL chars (upstream `_FAL_INLINE_BUDGET`).
pub const FAL_INLINE_BUDGET: usize = 3_500_000;
/// Delivery-image download cap (upstream `save_url_image` max_bytes).
pub const IMAGE_DOWNLOAD_MAX_BYTES: usize = 25 * 1024 * 1024;
/// FAL queue origin used when the operator config leaves base_url empty.
pub const FAL_DEFAULT_BASE_URL: &str = "https://queue.fal.run";
/// DeepInfra OpenAI-compatible base (upstream `deepinfra_base_url` default).
pub const DEEPINFRA_DEFAULT_BASE_URL: &str = "https://api.deepinfra.com/v1/openai";
/// OpenAI API base used when the operator config leaves base_url empty.
pub const OPENAI_DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
/// OpenAI model default tier label (upstream `_common.GPT_IMAGE_2_DEFAULT`).
pub const OPENAI_DEFAULT_IMAGE_MODEL: &str = "gpt-image-2-medium";
/// FAL image catalog default (upstream catalog `DEFAULT_MODEL`).
pub const FAL_DEFAULT_IMAGE_MODEL: &str = "fal-ai/flux-2/klein/9b";
/// FAL Clarity upscaler endpoint (upstream catalog `UPSCALER_MODEL`).
pub const FAL_UPSCALER_MODEL: &str = "fal-ai/clarity-upscaler";
/// Clarity upscale factor (upstream catalog `UPSCALER_FACTOR`).
pub const FAL_UPSCALER_FACTOR: i64 = 2;

/// OpenAI-shaped `size` per semantic aspect (upstream `_common.OPENAI_SIZES`).
pub fn size_for_openai(aspect: &str) -> &'static str {
    match resolve_aspect_ratio(Some(aspect)) {
        "landscape" => "1536x1024",
        "portrait" => "1024x1536",
        _ => "1024x1024",
    }
}

/// DNS resolution seam for untrusted fetch URLs: host name in, resolved
/// addresses out. Mirrors `hermes-tools` `url_guard::DnsResolver` (this
/// crate cannot depend on `hermes-tools`); tests inject fixed answers.
pub type HostResolver = dyn Fn(
        String,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = std::result::Result<Vec<std::net::IpAddr>, String>>
                + Send,
        >,
    > + Send
    + Sync;

/// System resolver: blocking `to_socket_addrs` on the blocking pool.
pub fn system_host_resolver() -> std::sync::Arc<HostResolver> {
    std::sync::Arc::new(|host: String| {
        Box::pin(async move {
            use std::net::ToSocketAddrs as _;
            tokio::task::spawn_blocking(move || {
                (host.as_str(), 443u16)
                    .to_socket_addrs()
                    .map(|addrs| addrs.map(|a| a.ip()).collect::<Vec<_>>())
                    .map_err(|e| e.to_string())
            })
            .await
            .map_err(|e| format!("dns worker failed: {e}"))?
        })
    })
}

/// Whether `ip` is a globally routable public address. Mirrors the
/// `hermes-tools` `url_guard` range list (loopback, private, link-local,
/// CGNAT, multicast, documentation, benchmarking, reserved refused).
pub fn is_public_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let [a, b, _, _] = v4.octets();
            !(v4.is_unspecified()
                || v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_multicast()
                || v4.is_broadcast()
                || v4.is_documentation()
                || a == 0
                || (a == 100 && (64..=127).contains(&b))
                || (a == 198 && (18..=19).contains(&b))
                || a >= 240)
        }
        std::net::IpAddr::V6(v6) => {
            let seg = v6.segments();
            !(v6.is_unspecified()
                || v6.is_loopback()
                || v6.is_multicast()
                || v6.is_unique_local()
                || v6.is_unicast_link_local()
                || (seg[..5] == [0, 0, 0, 0, 0] && seg[5] == 0xffff && {
                    let embedded = std::net::Ipv4Addr::from([
                        (seg[6] >> 8) as u8,
                        (seg[6] & 0xff) as u8,
                        (seg[7] >> 8) as u8,
                        (seg[7] & 0xff) as u8,
                    ]);
                    !is_public_ip(std::net::IpAddr::V4(embedded))
                })
                || (seg[0] == 0x0100 && seg[1] == 0 && seg[2] == 0 && seg[3] == 0)
                || (seg[0] == 0x2001 && seg[1] == 0x0002 && seg[2] == 0)
                || (seg[0] == 0x2001 && (seg[1] & 0xfff0) == 0x0020)
                || (seg[0] & 0xffc0) == 0xfec0)
        }
    }
}

/// Host-only form of [`validate_public_fetch_url_pinned`].
pub async fn validate_public_fetch_url(url: &str, resolver: &HostResolver) -> Result<String> {
    Ok(validate_public_fetch_url_pinned(url, resolver).await?.0)
}

/// Validate an untrusted fetch URL before any request is sent: https
/// only, no userinfo, no IP-literal host, no localhost/metadata
/// hostname, and every resolved address public. Error details never
/// echo the URL or any userinfo in it. Returns the lowercase host,
/// the validated addresses, and the URL's explicit port (443 when
/// absent) so the caller can pin the fetch to exactly the addresses
/// that were validated ([`HttpTransport::execute_pinned_limited`]) —
/// validating and then letting the transport re-resolve the host
/// would reopen the DNS-rebinding gap between check and connect.
pub async fn validate_public_fetch_url_pinned(
    url: &str,
    resolver: &HostResolver,
) -> Result<(String, Vec<std::net::IpAddr>, u16)> {
    let rest = url.strip_prefix("https://").ok_or_else(|| {
        MediaError::InvalidArgument(if url.starts_with("http://") {
            "source URL must use https (http is refused)".into()
        } else {
            "source URL must be an https URL".into()
        })
    })?;
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() {
        return Err(MediaError::InvalidArgument("source URL has no host".into()));
    }
    if authority.contains('@') {
        return Err(MediaError::InvalidArgument(
            "source URL must not contain userinfo".into(),
        ));
    }
    if let Some(bracketed) = authority.strip_prefix('[') {
        let host = bracketed.split(']').next().unwrap_or("");
        return Err(MediaError::InvalidArgument(
            if host.parse::<std::net::Ipv6Addr>().is_ok() {
                "source URL host is an IP literal; named public hosts only".into()
            } else {
                "source URL host is malformed".into()
            },
        ));
    }
    let host = authority
        .split(':')
        .next()
        .unwrap_or("")
        .trim()
        .to_lowercase();
    if host.is_empty() || host.chars().any(|c| c.is_whitespace()) {
        return Err(MediaError::InvalidArgument(
            "source URL host is empty or malformed".into(),
        ));
    }
    if host.parse::<std::net::IpAddr>().is_ok() {
        return Err(MediaError::InvalidArgument(
            "source URL host is an IP literal; named public hosts only".into(),
        ));
    }
    if host == "localhost" || host.ends_with(".localhost") {
        return Err(MediaError::InvalidArgument(
            "source URL host is loopback and is refused".into(),
        ));
    }
    if host == "metadata.google.internal" || host == "metadata.goog" {
        return Err(MediaError::InvalidArgument(
            "source URL host is a metadata endpoint and is refused".into(),
        ));
    }
    let addrs = resolver(host.clone()).await.map_err(|e| {
        MediaError::InvalidArgument(format!("source URL host {host:?} did not resolve: {e}"))
    })?;
    if addrs.is_empty() {
        return Err(MediaError::InvalidArgument(format!(
            "source URL host {host:?} did not resolve"
        )));
    }
    for ip in &addrs {
        if !is_public_ip(*ip) {
            return Err(MediaError::InvalidArgument(format!(
                "source URL host {host:?} resolves to a non-public address ({ip}) and is refused"
            )));
        }
    }
    let port = authority
        .split(':')
        .nth(1)
        .and_then(|p| p.parse::<u16>().ok())
        .filter(|p| *p > 0)
        .unwrap_or(443);
    Ok((host, addrs, port))
}

/// Normalized `https://host:port` origin of an https URL: lowercase
/// host, explicit port or 443 when absent, so `https://h` and
/// `https://h:443` compare equal while a different port does not.
/// `None` for non-https URLs, userinfo, malformed authorities, an
/// unparseable port, or a bare IPv4-literal host (named hosts only,
/// as before).
fn https_origin_of(url: &str) -> Option<String> {
    let rest = url.strip_prefix("https://")?;
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    if let Some(bracketed) = authority.strip_prefix('[') {
        let end = bracketed.find(']')?;
        let host = &bracketed[..end];
        if host.is_empty() {
            return None;
        }
        let after = &bracketed[end + 1..];
        let port = if after.is_empty() {
            443
        } else {
            after.strip_prefix(':')?.parse::<u16>().ok()?
        };
        return Some(format!("https://[{}]:{}", host.to_ascii_lowercase(), port));
    }
    let (host, port) = match authority.split_once(':') {
        Some((host, port_str)) => (host, port_str.parse::<u16>().ok()?),
        None => (authority, 443),
    };
    let host = host.trim().to_ascii_lowercase();
    if host.is_empty() || host.parse::<std::net::IpAddr>().is_ok() {
        return None;
    }
    Some(format!("https://{host}:{port}"))
}

/// Approved origins for authenticated FAL queue follow-up URLs: the
/// configured base origin plus [`FAL_APPROVED_HOSTS`] on the default
/// https port. Comparison is by full origin (scheme + host + port),
/// never by hostname alone: a queue URL on an approved host but a
/// different port is a different origin and must not receive the
/// caller's credentials.
fn fal_approved_origins(base_url: &str) -> Vec<String> {
    let mut origins: Vec<String> = FAL_APPROVED_HOSTS
        .iter()
        .map(|h| format!("https://{h}:443"))
        .collect();
    if let Some(origin) = https_origin_of(base_url)
        && !origins.contains(&origin)
    {
        origins.push(origin);
    }
    origins
}

/// Refuse a provider-supplied queue URL that is not https on an
/// approved FAL origin. Named error; the URL itself is never echoed
/// (it may carry userinfo).
fn validate_fal_queue_url(
    url: &str,
    approved: &[String],
    provider: &str,
    what: &str,
) -> Result<()> {
    let ok = https_origin_of(url).is_some_and(|o| approved.contains(&o));
    if ok {
        Ok(())
    } else {
        Err(MediaError::invalid_response(
            provider,
            format!("{what} is not on an approved fal origin; refusing to send credentials"),
        ))
    }
}

/// Validate one source URL before it is handed to a FAL provider:
/// `data:` sources (tool-inlined local files) pass untouched; every
/// other source must be a public https URL under the delivery guard
/// (https only, no userinfo, no IP literals, publicly resolving).
/// Errors never echo the URL or any userinfo in it.
async fn validate_fal_bound_source(url: &str, resolver: &HostResolver) -> Result<()> {
    if url.starts_with("data:") {
        return Ok(());
    }
    validate_public_fetch_url(url, resolver).await?;
    Ok(())
}

fn fal_auth_headers(api_key: &Option<String>, submit: bool) -> Vec<(String, String)> {
    let mut headers = Vec::new();
    if let Some(key) = api_key
        && !key.trim().is_empty()
    {
        headers.push(("authorization".into(), format!("Key {key}")));
    }
    if submit {
        headers.push(("x-idempotency-key".into(), uuid::Uuid::new_v4().to_string()));
    }
    headers
}

/// Submit one FAL queue job and wait for its result payload.
///
/// Wire shape (upstream `tools/fal_common.py` managed client + fal SDK):
/// POST `{base}/{endpoint}` -> `{request_id, status_url, response_url}`;
/// GET `status_url` until `COMPLETED`; GET `response_url` -> result JSON.
/// A submit body already carrying `images`/`video` counts as completed
/// (synchronous endpoints). Returns `(result_json, request_id)`.
#[allow(clippy::too_many_arguments)] // one queue run: origin+auth+job+poll budget
pub(crate) async fn fal_submit_and_wait(
    transport: &dyn HttpTransport,
    base_url: &str,
    api_key: &Option<String>,
    endpoint: &str,
    payload: serde_json::Value,
    poll_interval: std::time::Duration,
    max_polls: usize,
    poll_deadline: std::time::Duration,
    provider: &str,
) -> Result<(serde_json::Value, String)> {
    let started = std::time::Instant::now();
    let submit = HttpRequest {
        method: "POST".into(),
        url: join_url(base_url, endpoint),
        headers: fal_auth_headers(api_key, true),
        body: HttpBody::Json(payload),
    };
    let resp = transport.execute(&submit).await?;
    resp.require_success(provider)?;
    let submitted: serde_json::Value = serde_json::from_slice(&resp.body)
        .map_err(|e| MediaError::invalid_response(provider, format!("not JSON: {e}")))?;
    let request_id = submitted
        .get("request_id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if submitted.get("images").is_some() || submitted.get("video").is_some() {
        return Ok((submitted, request_id));
    }
    let status_url = submitted
        .get("status_url")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            MediaError::invalid_response(provider, "submit response missing status_url")
        })?
        .to_string();
    let response_url = submitted
        .get("response_url")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            MediaError::invalid_response(provider, "submit response missing response_url")
        })?
        .to_string();
    // Authenticated follow-ups stay on approved fal origins: the
    // configured base origin plus queue.fal.run/fal.run. A foreign
    // status/response URL is a named refusal before any credentialed
    // request to it is made.
    let approved = fal_approved_origins(base_url);
    validate_fal_queue_url(&status_url, &approved, provider, "status_url")?;
    validate_fal_queue_url(&response_url, &approved, provider, "response_url")?;
    let mut completed = false;
    for _ in 0..max_polls {
        let remaining = poll_deadline.checked_sub(started.elapsed());
        let Some(remaining) = remaining.filter(|r| !r.is_zero()) else {
            return Err(MediaError::invalid_response(
                provider,
                format!(
                    "fal job exceeded poll deadline of {}s (endpoint {endpoint})",
                    poll_deadline.as_secs()
                ),
            ));
        };
        if !poll_interval.is_zero() {
            tokio::time::sleep(poll_interval.min(remaining)).await;
        }
        let poll = HttpRequest {
            method: "GET".into(),
            url: status_url.clone(),
            headers: fal_auth_headers(api_key, false),
            body: HttpBody::Empty,
        };
        let r = transport.execute(&poll).await?;
        r.require_success(provider)?;
        let v: serde_json::Value = serde_json::from_slice(&r.body)
            .map_err(|e| MediaError::invalid_response(provider, format!("not JSON: {e}")))?;
        let status = v
            .get("status")
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .to_ascii_uppercase();
        match status.as_str() {
            "COMPLETED" | "COMPLETE" | "SUCCEEDED" | "DONE" => {
                completed = true;
                break;
            }
            "FAILED" | "ERROR" | "CANCELLED" | "CANCELED" => {
                let detail = v
                    .get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(|m| m.as_str())
                    .or_else(|| v.get("detail").and_then(|d| d.as_str()))
                    .unwrap_or("provider reported failure");
                return Err(MediaError::invalid_response(provider, detail.to_string()));
            }
            "IN_QUEUE" | "IN_PROGRESS" | "PENDING" | "RUNNING" | "QUEUED" | "" => {}
            other => {
                return Err(MediaError::invalid_response(
                    provider,
                    format!("unknown queue status {other:?}"),
                ));
            }
        }
    }
    if !completed {
        return Err(MediaError::invalid_response(
            provider,
            format!("fal job did not finish within {max_polls} polls (endpoint {endpoint})"),
        ));
    }
    let get = HttpRequest {
        method: "GET".into(),
        url: response_url,
        headers: fal_auth_headers(api_key, false),
        body: HttpBody::Empty,
    };
    let r = transport.execute(&get).await?;
    r.require_success(provider)?;
    let result: serde_json::Value = serde_json::from_slice(&r.body)
        .map_err(|e| MediaError::invalid_response(provider, format!("not JSON: {e}")))?;
    Ok((result, request_id))
}

/// One ported FAL image catalog row (upstream `image_generation_catalog._model`).
/// The ported subset covers every size style and edit shape upstream ships;
/// endpoint-like ids outside the table are sent verbatim (generic row below).
#[derive(Debug, Clone)]
pub struct FalImageModel {
    /// Catalog model id / endpoint path.
    pub id: String,
    /// Payload size key: `image_size` or `aspect_ratio`.
    pub size_key: &'static str,
    /// Native size per aspect (landscape, square, portrait).
    pub sizes: [&'static str; 3],
    /// Catalog defaults merged under caller overrides.
    pub defaults: Vec<(String, serde_json::Value)>,
    /// Text-to-image whitelist.
    pub supports: &'static [&'static str],
    /// Edit endpoint, when the model can edit.
    pub edit_endpoint: Option<&'static str>,
    /// Edit whitelist (size key sent only when listed here).
    pub edit_supports: &'static [&'static str],
    /// Declared reference-image cap for edits.
    pub max_reference_images: usize,
    /// Singular edit image key (e.g. `image_url`) when not `image_urls`.
    pub edit_image_param: Option<&'static str>,
}

/// Resolve a FAL image model id: catalog hit, verbatim endpoint (ids with
/// `/`), else the upstream default (upstream `_resolve_fal_model` fallback).
pub fn resolve_fal_image_model(requested: Option<&str>, configured: Option<&str>) -> FalImageModel {
    let wanted = [requested, configured]
        .into_iter()
        .flatten()
        .map(str::trim)
        .find(|s| !s.is_empty());
    match wanted {
        Some(id) => {
            if let Some(model) = fal_image_catalog(id) {
                return model;
            }
            if id.contains('/') {
                return FalImageModel {
                    id: id.to_string(),
                    size_key: "image_size",
                    sizes: ["landscape_16_9", "square_hd", "portrait_16_9"],
                    defaults: Vec::new(),
                    supports: &[
                        "prompt",
                        "image_size",
                        "seed",
                        "num_inference_steps",
                        "guidance_scale",
                        "num_images",
                        "output_format",
                    ],
                    edit_endpoint: None,
                    edit_supports: &[],
                    max_reference_images: 0,
                    edit_image_param: None,
                };
            }
            fal_image_catalog(FAL_DEFAULT_IMAGE_MODEL).expect("default in catalog")
        }
        None => fal_image_catalog(FAL_DEFAULT_IMAGE_MODEL).expect("default in catalog"),
    }
}

/// Ported catalog subset (upstream `FAL_MODELS`): default plus one row per
/// size style / edit shape. Defaults and whitelists mirror upstream verbatim.
pub fn fal_image_catalog(id: &str) -> Option<FalImageModel> {
    let preset = ["landscape_16_9", "square_hd", "portrait_16_9"];
    let model = match id {
        "fal-ai/flux-2/klein/9b" => FalImageModel {
            id: id.into(),
            size_key: "image_size",
            sizes: preset,
            defaults: vec![
                ("num_inference_steps".into(), serde_json::json!(4)),
                ("output_format".into(), serde_json::json!("png")),
                ("enable_safety_checker".into(), serde_json::json!(false)),
            ],
            supports: &[
                "prompt",
                "image_size",
                "num_inference_steps",
                "seed",
                "output_format",
                "enable_safety_checker",
            ],
            edit_endpoint: Some("fal-ai/flux-2/klein/9b/edit"),
            edit_supports: &[
                "prompt",
                "image_urls",
                "num_inference_steps",
                "seed",
                "output_format",
                "enable_safety_checker",
            ],
            max_reference_images: 9,
            edit_image_param: None,
        },
        "fal-ai/flux-2-pro" => FalImageModel {
            id: id.into(),
            size_key: "image_size",
            sizes: preset,
            defaults: vec![
                ("num_inference_steps".into(), serde_json::json!(50)),
                ("guidance_scale".into(), serde_json::json!(4.5)),
                ("num_images".into(), serde_json::json!(1)),
                ("output_format".into(), serde_json::json!("png")),
                ("enable_safety_checker".into(), serde_json::json!(false)),
                ("safety_tolerance".into(), serde_json::json!("5")),
                ("sync_mode".into(), serde_json::json!(true)),
            ],
            supports: &[
                "prompt",
                "image_size",
                "num_inference_steps",
                "guidance_scale",
                "num_images",
                "output_format",
                "enable_safety_checker",
                "safety_tolerance",
                "sync_mode",
                "seed",
            ],
            edit_endpoint: Some("fal-ai/flux-2-pro/edit"),
            edit_supports: &[
                "prompt",
                "image_urls",
                "num_inference_steps",
                "guidance_scale",
                "num_images",
                "output_format",
                "enable_safety_checker",
                "safety_tolerance",
                "sync_mode",
                "seed",
            ],
            max_reference_images: 9,
            edit_image_param: None,
        },
        "fal-ai/z-image/turbo" => FalImageModel {
            id: id.into(),
            size_key: "image_size",
            sizes: preset,
            defaults: vec![
                ("num_inference_steps".into(), serde_json::json!(8)),
                ("num_images".into(), serde_json::json!(1)),
                ("output_format".into(), serde_json::json!("png")),
                ("enable_safety_checker".into(), serde_json::json!(false)),
                ("enable_prompt_expansion".into(), serde_json::json!(false)),
            ],
            supports: &[
                "prompt",
                "image_size",
                "num_inference_steps",
                "num_images",
                "seed",
                "output_format",
                "enable_safety_checker",
                "enable_prompt_expansion",
            ],
            edit_endpoint: None,
            edit_supports: &[],
            max_reference_images: 0,
            edit_image_param: None,
        },
        "fal-ai/nano-banana-pro" => FalImageModel {
            id: id.into(),
            size_key: "aspect_ratio",
            sizes: ["16:9", "1:1", "9:16"],
            defaults: vec![
                ("num_images".into(), serde_json::json!(1)),
                ("output_format".into(), serde_json::json!("png")),
                ("safety_tolerance".into(), serde_json::json!("5")),
                ("resolution".into(), serde_json::json!("1K")),
            ],
            supports: &[
                "prompt",
                "aspect_ratio",
                "num_images",
                "output_format",
                "safety_tolerance",
                "seed",
                "sync_mode",
                "resolution",
                "enable_web_search",
                "limit_generations",
            ],
            edit_endpoint: Some("fal-ai/nano-banana-pro/edit"),
            edit_supports: &[
                "prompt",
                "image_urls",
                "aspect_ratio",
                "num_images",
                "output_format",
                "safety_tolerance",
                "seed",
                "sync_mode",
                "resolution",
                "enable_web_search",
                "limit_generations",
            ],
            max_reference_images: 2,
            edit_image_param: None,
        },
        "fal-ai/gpt-image-1.5" => FalImageModel {
            id: id.into(),
            size_key: "image_size",
            sizes: ["1536x1024", "1024x1024", "1024x1536"],
            defaults: vec![
                ("quality".into(), serde_json::json!("medium")),
                ("num_images".into(), serde_json::json!(1)),
                ("output_format".into(), serde_json::json!("png")),
            ],
            supports: &[
                "prompt",
                "image_size",
                "quality",
                "num_images",
                "output_format",
                "background",
                "sync_mode",
            ],
            edit_endpoint: Some("fal-ai/gpt-image-1.5/edit"),
            edit_supports: &[
                "prompt",
                "image_urls",
                "image_size",
                "quality",
                "num_images",
                "output_format",
                "sync_mode",
            ],
            max_reference_images: 16,
            edit_image_param: None,
        },
        "fal-ai/gpt-image-2" => FalImageModel {
            id: id.into(),
            size_key: "image_size",
            sizes: ["landscape_4_3", "square_hd", "portrait_4_3"],
            defaults: vec![
                ("quality".into(), serde_json::json!("medium")),
                ("num_images".into(), serde_json::json!(1)),
                ("output_format".into(), serde_json::json!("png")),
            ],
            supports: &[
                "prompt",
                "image_size",
                "quality",
                "num_images",
                "output_format",
                "sync_mode",
            ],
            edit_endpoint: Some("openai/gpt-image-2/edit"),
            edit_supports: &[
                "prompt",
                "image_urls",
                "quality",
                "num_images",
                "output_format",
                "sync_mode",
                "mask_image_url",
            ],
            max_reference_images: 16,
            edit_image_param: None,
        },
        "fal-ai/ideogram/v3" => FalImageModel {
            id: id.into(),
            size_key: "image_size",
            sizes: preset,
            defaults: vec![
                ("rendering_speed".into(), serde_json::json!("BALANCED")),
                ("expand_prompt".into(), serde_json::json!(true)),
                ("style".into(), serde_json::json!("AUTO")),
            ],
            supports: &[
                "prompt",
                "image_size",
                "rendering_speed",
                "expand_prompt",
                "style",
                "seed",
            ],
            edit_endpoint: Some("fal-ai/ideogram/v3/edit"),
            edit_supports: &[
                "prompt",
                "image_urls",
                "rendering_speed",
                "expand_prompt",
                "style",
                "seed",
            ],
            max_reference_images: 1,
            edit_image_param: None,
        },
        _ => return None,
    };
    Some(model)
}

fn fal_size_for(model: &FalImageModel, aspect: &str) -> &'static str {
    match aspect {
        "square" => model.sizes[1],
        "portrait" => model.sizes[2],
        _ => model.sizes[0],
    }
}

/// Build a FAL payload (upstream `_build_payload`): defaults + prompt +
/// native size (edit endpoints infer size unless whitelisted) + seed +
/// overrides, filtered to the model whitelist; prompt and the edit image
/// key always survive.
pub fn build_fal_image_payload(
    model: &FalImageModel,
    prompt: &str,
    aspect: &str,
    seed: Option<i64>,
    overrides: &serde_json::Map<String, serde_json::Value>,
    sources: Option<&[String]>,
) -> serde_json::Value {
    let edit = sources.is_some();
    let supports: &[&str] = if edit {
        model.edit_supports
    } else {
        model.supports
    };
    let mut payload = serde_json::Map::new();
    for (k, v) in &model.defaults {
        payload.insert(k.clone(), v.clone());
    }
    payload.insert(
        "prompt".into(),
        serde_json::Value::String(prompt.trim().to_string()),
    );
    let mut required: Vec<&str> = vec!["prompt"];
    if let Some(urls) = sources {
        let key = model.edit_image_param.unwrap_or("image_urls");
        let value = if key == "image_urls" {
            serde_json::json!(urls)
        } else {
            serde_json::json!(urls.first().map_or("", String::as_str))
        };
        payload.insert(key.to_string(), value);
        required.push(key);
    }
    if !edit || supports.contains(&model.size_key) {
        payload.insert(
            model.size_key.to_string(),
            serde_json::Value::String(fal_size_for(model, aspect).to_string()),
        );
    }
    if let Some(seed) = seed {
        payload.insert("seed".into(), serde_json::json!(seed));
    }
    for (k, v) in overrides {
        if !v.is_null() {
            payload.insert(k.clone(), v.clone());
        }
    }
    let kept: serde_json::Map<String, serde_json::Value> = payload
        .into_iter()
        .filter(|(k, _)| supports.contains(&k.as_str()) || required.contains(&k.as_str()))
        .collect();
    serde_json::Value::Object(kept)
}

/// Shrink one `data:` image URL until its encoded length fits `budget`
/// chars (upstream `_shrink_data_url`): JPEG unless the image has alpha;
/// undecodable payloads pass through unchanged for the provider to reject.
pub fn shrink_data_url(url: &str, budget: usize) -> String {
    if url.len() <= budget || !url.starts_with("data:") {
        return url.to_string();
    }
    let Some((header, b64)) = url.split_once(',') else {
        return url.to_string();
    };
    let Ok(bytes) = BASE64.decode(b64.trim()) else {
        return url.to_string();
    };
    let Ok(img) = image::ImageReader::new(std::io::Cursor::new(&bytes))
        .with_guessed_format()
        .ok()
        .and_then(|r| r.decode().ok())
        .ok_or(())
    else {
        return url.to_string();
    };
    let _ = header;
    let has_alpha = img.color().has_alpha();
    let (fmt, mime) = if has_alpha {
        (image::ImageFormat::Png, "image/png")
    } else {
        (image::ImageFormat::Jpeg, "image/jpeg")
    };
    let base: image::DynamicImage = if has_alpha {
        image::DynamicImage::ImageRgba8(img.to_rgba8())
    } else {
        image::DynamicImage::ImageRgb8(img.to_rgb8())
    };
    let mut side = base.width().max(base.height()).max(1);
    loop {
        let frame = base.thumbnail(side, side);
        let mut buf: Vec<u8> = Vec::new();
        let encoded = if has_alpha {
            frame
                .write_to(&mut std::io::Cursor::new(&mut buf), fmt)
                .is_ok()
        } else {
            frame
                .to_rgb8()
                .write_to(&mut std::io::Cursor::new(&mut buf), fmt)
                .is_ok()
        };
        if !encoded {
            return url.to_string();
        }
        let out = format!("data:{mime};base64,{}", BASE64.encode(&buf));
        if out.len() <= budget || side <= 256 {
            return out;
        }
        side = (side as f64 * 0.75) as u32;
    }
}

/// Downscale inlined `data:` sources together under `budget` chars
/// (upstream `_fit_inline_budget`); URLs pass through untouched.
pub fn fit_inline_budget(urls: &[String], budget: usize) -> Vec<String> {
    let inline_total: usize = urls
        .iter()
        .filter(|u| u.starts_with("data:"))
        .map(String::len)
        .sum();
    if inline_total <= budget {
        return urls.to_vec();
    }
    let inline_count = urls
        .iter()
        .filter(|u| u.starts_with("data:"))
        .count()
        .max(1);
    let share = budget / inline_count;
    urls.iter()
        .map(|u| {
            if u.starts_with("data:") && u.len() > share {
                shrink_data_url(u, share)
            } else {
                u.clone()
            }
        })
        .collect()
}

fn fal_request_overrides(req: &ImageGenRequest) -> serde_json::Map<String, serde_json::Value> {
    let mut map = serde_json::Map::new();
    if let Some(v) = req.num_inference_steps {
        map.insert("num_inference_steps".into(), serde_json::json!(v));
    }
    if let Some(v) = req.guidance_scale {
        map.insert("guidance_scale".into(), serde_json::json!(v));
    }
    if let Some(v) = req.num_images {
        map.insert("num_images".into(), serde_json::json!(v));
    }
    if let Some(v) = &req.output_format {
        map.insert("output_format".into(), serde_json::json!(v));
    }
    map
}

fn collect_sources(req: &ImageGenRequest) -> Vec<String> {
    let mut sources: Vec<String> = Vec::new();
    if let Some(u) = &req.image_url
        && !u.trim().is_empty()
    {
        sources.push(u.trim().to_string());
    }
    if let Some(refs) = normalize_reference_images(&req.reference_image_urls) {
        sources.extend(refs);
    }
    sources
}

/// FAL.ai image client: queue submit -> poll -> result URL (plus optional
/// Clarity upscale chain). Key/base come from the injected config; sources
/// must already be http(s) or `data:` URLs (the tool inlines local paths,
/// mirroring upstream `_inline_fal_sources`).
pub struct FalImageClient {
    base_url: String,
    api_key: Option<String>,
    configured_model: Option<String>,
    poll_interval: std::time::Duration,
    max_polls: usize,
    poll_deadline: std::time::Duration,
    source_resolver: std::sync::Arc<HostResolver>,
    transport: std::sync::Arc<dyn HttpTransport>,
}

impl FalImageClient {
    /// Construct with the queue origin + direct FAL key from resolved config.
    pub fn new(
        base_url: &str,
        api_key: Option<String>,
        configured_model: Option<String>,
        transport: std::sync::Arc<dyn HttpTransport>,
    ) -> Result<Self> {
        Ok(Self {
            base_url: validate_base_url(base_url)?,
            api_key,
            configured_model,
            poll_interval: FAL_POLL_INTERVAL,
            max_polls: FAL_MAX_POLLS,
            poll_deadline: FAL_POLL_DEADLINE,
            source_resolver: system_host_resolver(),
            transport,
        })
    }

    /// Resolver for untrusted edit/upscale source URLs (tests inject
    /// answers; defaults to the system resolver). Edit sources and
    /// upscale inputs are validated against it before any provider
    /// request carries them.
    pub fn with_source_resolver(mut self, resolver: std::sync::Arc<HostResolver>) -> Self {
        self.source_resolver = resolver;
        self
    }

    /// Poll cadence + budget (tests shrink both).
    pub fn with_poll(mut self, interval: std::time::Duration, max_polls: usize) -> Self {
        self.poll_interval = interval;
        self.max_polls = max_polls;
        self
    }

    /// Wall-clock poll deadline across sleeps and I/O (tests shrink).
    pub fn with_poll_deadline(mut self, deadline: std::time::Duration) -> Self {
        self.poll_deadline = deadline;
        self
    }

    async fn run_queue(
        &self,
        endpoint: &str,
        payload: serde_json::Value,
    ) -> Result<serde_json::Value> {
        let (result, _) = fal_submit_and_wait(
            self.transport.as_ref(),
            &self.base_url,
            &self.api_key,
            endpoint,
            payload,
            self.poll_interval,
            self.max_polls,
            self.poll_deadline,
            "fal",
        )
        .await?;
        Ok(result)
    }

    async fn upscale(&self, image_url: &str, prompt: &str) -> Result<Option<String>> {
        // Guard the provider-returned input like a delivery URL
        // before handing it to the upscaler queue: credentialed,
        // non-https and privately-resolved inputs are hard refusals
        // (named error, never sent). A DNS failure is a fetch
        // failure, not a guard refusal: skip the optional upscale
        // and keep the native image.
        match validate_public_fetch_url(image_url, self.source_resolver.as_ref()).await {
            Ok(_) => {}
            Err(e) if e.to_string().contains("did not resolve") => return Ok(None),
            Err(e) => return Err(e),
        }
        let payload = serde_json::json!({
            "image_url": image_url,
            "prompt": format!("masterpiece, best quality, highres, {prompt}"),
            "upscale_factor": FAL_UPSCALER_FACTOR,
            "negative_prompt": "(worst quality, low quality, normal quality:2)",
            "creativity": 0.35,
            "resemblance": 0.6,
            "guidance_scale": 4,
            "num_inference_steps": 18,
            "enable_safety_checker": false,
        });
        let Ok(result) = self.run_queue(FAL_UPSCALER_MODEL, payload).await else {
            return Ok(None);
        };
        Ok(result
            .get("image")
            .and_then(|i| i.get("url"))
            .and_then(|u| u.as_str())
            .filter(|u| !u.is_empty())
            .map(str::to_string))
    }
}

#[async_trait::async_trait]
impl ImageGenProvider for FalImageClient {
    fn name(&self) -> &str {
        "fal"
    }

    fn capabilities(&self) -> ImageCapabilities {
        let model = resolve_fal_image_model(None, self.configured_model.as_deref());
        if model.edit_endpoint.is_some() {
            ImageCapabilities {
                modalities: vec!["text".into(), "image".into()],
                max_reference_images: model.max_reference_images,
                supports_upscale: true,
            }
        } else {
            ImageCapabilities {
                modalities: vec!["text".into()],
                max_reference_images: 0,
                supports_upscale: true,
            }
        }
    }

    async fn generate(&self, req: &ImageGenRequest) -> Result<ImageGenResult> {
        if req.prompt.trim().is_empty() {
            return Err(MediaError::InvalidArgument("image prompt is empty".into()));
        }
        let aspect = resolve_aspect_ratio(req.aspect_ratio.as_deref());
        let model = resolve_fal_image_model(req.model.as_deref(), self.configured_model.as_deref());
        let sources = collect_sources(req);
        let overrides = fal_request_overrides(req);
        let (endpoint, payload) = if sources.is_empty() {
            let payload =
                build_fal_image_payload(&model, &req.prompt, aspect, req.seed, &overrides, None);
            (model.id.clone(), payload)
        } else {
            let Some(edit_endpoint) = model.edit_endpoint else {
                return Err(MediaError::Unsupported(format!(
                    "model '{}' is not capable of image-to-image/editing; omit image_url for text-to-image or pick an edit-capable model",
                    model.id
                )));
            };
            let cap = model.max_reference_images;
            let mut clamped: Vec<String> = sources.clone();
            if cap > 0 {
                clamped.truncate(cap);
            }
            let fitted = fit_inline_budget(&clamped, FAL_INLINE_BUDGET);
            // Guard every edit source before any provider request
            // carries it (the provider fetches remote sources itself,
            // so an unguarded private/credentialed URL would be
            // handed straight to it).
            for source in &fitted {
                validate_fal_bound_source(source, self.source_resolver.as_ref()).await?;
            }
            let payload = build_fal_image_payload(
                &model,
                &req.prompt,
                aspect,
                req.seed,
                &overrides,
                Some(&fitted),
            );
            (edit_endpoint.to_string(), payload)
        };
        let result = self.run_queue(&endpoint, payload).await?;
        let first = result
            .get("images")
            .and_then(|i| i.as_array())
            .and_then(|a| a.first())
            .ok_or_else(|| {
                MediaError::invalid_response(
                    "fal",
                    "Invalid response from FAL.ai API — no images returned",
                )
            })?;
        let url = first
            .get("url")
            .and_then(|u| u.as_str())
            .filter(|u| !u.is_empty())
            .ok_or_else(|| MediaError::invalid_response("fal", "FAL result image missing url"))?
            .to_string();
        let mut upscaled = false;
        let mut final_url = url;
        if req.upscale
            && let Some(up) = self.upscale(&final_url, req.prompt.trim()).await?
        {
            final_url = up;
            upscaled = true;
        }
        Ok(ImageGenResult {
            image: ImageOutput::Url(final_url),
            model: model.id.clone(),
            provider: "fal".into(),
            aspect_ratio: aspect.to_string(),
            upscaled,
            revised_prompt: result
                .get("revised_prompt")
                .and_then(|r| r.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .or_else(|| {
                    first
                        .get("revised_prompt")
                        .and_then(|r| r.as_str())
                        .map(str::to_string)
                }),
            size: None,
            quality: None,
        })
    }
}

/// Parse an OpenAI-shaped images result (`data[0]`, b64 preferred — upstream
/// `materialize_image` order), capturing `revised_prompt`.
fn parse_openai_image_result(
    body: &[u8],
    provider: &str,
    model: &str,
    aspect: &str,
    size: Option<String>,
    quality: Option<String>,
) -> Result<ImageGenResult> {
    let v: serde_json::Value = serde_json::from_slice(body)
        .map_err(|e| MediaError::invalid_response(provider, format!("not JSON: {e}")))?;
    if let Some(err) = v
        .get("error")
        .and_then(|e| e.get("message"))
        .and_then(|m| m.as_str())
    {
        return Err(MediaError::invalid_response(provider, err.to_string()));
    }
    let first = v
        .get("data")
        .and_then(|d| d.as_array())
        .and_then(|a| a.first())
        .ok_or_else(|| MediaError::invalid_response(provider, "missing data[0]"))?;
    let image = if let Some(b64) = first.get("b64_json").and_then(|b| b.as_str()) {
        if b64.trim().is_empty() {
            return Err(MediaError::invalid_response(provider, "empty b64_json"));
        }
        ImageOutput::Bytes(decode_b64(provider, b64)?)
    } else if let Some(url) = first.get("url").and_then(|u| u.as_str()) {
        if url.is_empty() {
            return Err(MediaError::invalid_response(provider, "empty url"));
        }
        ImageOutput::Url(url.to_string())
    } else {
        return Err(MediaError::invalid_response(
            provider,
            "data[0] has neither b64_json nor url",
        ));
    };
    Ok(ImageGenResult {
        image,
        model: model.to_string(),
        provider: provider.to_string(),
        aspect_ratio: aspect.to_string(),
        upscaled: false,
        revised_prompt: first
            .get("revised_prompt")
            .and_then(|r| r.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        size,
        quality,
    })
}

/// DeepInfra image client: synchronous OpenAI-shaped POST (upstream
/// `plugins/image_gen/deepinfra` via `client.images.generate`). Text-only.
pub struct DeepInfraImageClient {
    base_url: String,
    api_key: Option<String>,
    default_model: String,
    transport: std::sync::Arc<dyn HttpTransport>,
}

impl DeepInfraImageClient {
    /// Construct with the OpenAI-compatible base + key from resolved config.
    pub fn new(
        base_url: &str,
        api_key: Option<String>,
        default_model: impl Into<String>,
        transport: std::sync::Arc<dyn HttpTransport>,
    ) -> Result<Self> {
        Ok(Self {
            base_url: validate_base_url(base_url)?,
            api_key,
            default_model: default_model.into(),
            transport,
        })
    }
}

#[async_trait::async_trait]
impl ImageGenProvider for DeepInfraImageClient {
    fn name(&self) -> &str {
        "deepinfra"
    }

    fn capabilities(&self) -> ImageCapabilities {
        ImageCapabilities {
            modalities: vec!["text".into()],
            max_reference_images: 0,
            supports_upscale: false,
        }
    }

    async fn generate(&self, req: &ImageGenRequest) -> Result<ImageGenResult> {
        let prompt = req.prompt.trim();
        let aspect = resolve_aspect_ratio(req.aspect_ratio.as_deref());
        if !collect_sources(req).is_empty() {
            return Err(MediaError::Unsupported(
                "DeepInfra image generation is text-to-image only in this backend; image_url and reference_image_urls are unsupported.".into(),
            ));
        }
        if prompt.is_empty() {
            return Err(MediaError::InvalidArgument("image prompt is empty".into()));
        }
        let model = req
            .model
            .clone()
            .filter(|m| !m.trim().is_empty())
            .unwrap_or_else(|| self.default_model.trim().to_string());
        if model.is_empty() {
            return Err(MediaError::InvalidArgument(
                "No DeepInfra image-gen model available. Pin one in image_gen.deepinfra.model or check connectivity so the live catalog can be fetched.".into(),
            ));
        }
        let size = size_for_openai(aspect);
        let body = serde_json::json!({
            "model": model,
            "prompt": prompt,
            "size": size,
            "n": 1,
        });
        let http_req = HttpRequest {
            method: "POST".into(),
            url: join_url(&self.base_url, "/images/generations"),
            headers: auth_header(&self.api_key),
            body: HttpBody::Json(body),
        };
        let resp = self.transport.execute(&http_req).await?;
        resp.require_success("deepinfra")?;
        parse_openai_image_result(
            &resp.body,
            "deepinfra",
            &model,
            aspect,
            Some(size.into()),
            None,
        )
    }
}

/// Resolve an OpenAI image tier label to `(api_model, quality, label)`
/// (upstream `plugins/image_gen/openai` + `_common` tiers). Unknown ids pass
/// through verbatim with no quality (gateways reject unknown enums).
pub fn resolve_openai_image_tier(id: &str) -> (String, Option<String>, String) {
    let id = id.trim();
    match id {
        "gpt-image-2-low" => ("gpt-image-2".into(), Some("low".into()), id.into()),
        "gpt-image-2-medium" => ("gpt-image-2".into(), Some("medium".into()), id.into()),
        "gpt-image-2-high" => ("gpt-image-2".into(), Some("high".into()), id.into()),
        _ => {
            for base in ["gpt-image-2.5-flare", "gpt-image-2.5-sunburst"] {
                if id == base {
                    return (base.into(), Some("auto".into()), id.into());
                }
                if let Some(rest) = id.strip_prefix(&format!("{base}-")) {
                    return (base.into(), Some(rest.to_string()), id.into());
                }
            }
            (id.to_string(), None, id.to_string())
        }
    }
}

/// Load one edit source to `(bytes, filename)`: `data:` decoded, https
/// fetched through the injected transport under the download cap after
/// public-address validation (credentials, IP literals, metadata and
/// privately-resolved hosts are refused before any fetch).
async fn load_edit_source(
    transport: &dyn HttpTransport,
    source: &str,
    resolver: &HostResolver,
) -> Result<(Vec<u8>, String)> {
    if let Some(rest) = source.strip_prefix("data:") {
        let (header, b64) = rest
            .split_once(',')
            .ok_or_else(|| MediaError::InvalidArgument("malformed data URL source".into()))?;
        let ext = header
            .strip_prefix("image/")
            .map(|e| e.split(';').next().unwrap_or("png").trim().to_string())
            .filter(|e| !e.is_empty())
            .unwrap_or_else(|| "png".into());
        let bytes = BASE64
            .decode(b64.trim())
            .map_err(|e| MediaError::invalid_response("openai", format!("bad base64: {e}")))?;
        return Ok((bytes, format!("image.{ext}")));
    }
    if source.starts_with("https://") || source.starts_with("http://") {
        // Pin the fetch to the addresses validation just approved:
        // the transport dials them for the URL's original host name
        // instead of re-resolving, so a DNS answer flipped between
        // the public-address check and the connect is never dialed.
        let (host, addrs, port) = validate_public_fetch_url_pinned(source, resolver).await?;
        let resolutions: PinnedResolutions = addrs
            .into_iter()
            .map(|ip| (host.clone(), std::net::SocketAddr::new(ip, port)))
            .collect();
        let req = HttpRequest {
            method: "GET".into(),
            url: source.to_string(),
            headers: vec![],
            body: HttpBody::Empty,
        };
        let resp = transport
            .execute_pinned_limited(&req, resolutions, IMAGE_DOWNLOAD_MAX_BYTES)
            .await?;
        resp.require_success("openai")?;
        let name = source
            .split('?')
            .next()
            .unwrap_or(source)
            .rsplit('/')
            .next()
            .filter(|n| !n.is_empty())
            .unwrap_or("image.png")
            .to_string();
        return Ok((resp.body, name));
    }
    Err(MediaError::InvalidArgument(
        "openai edit sources must be http(s) URLs or data URLs (local paths are inlined by the tool layer)".into(),
    ))
}

/// OpenAI image client: POST `/images/generations` (b64/url) and multipart
/// `/images/edits` for source-image requests (upstream
/// `plugins/image_gen/openai`). No `response_format` is sent (gpt-image
/// rejects it) and no project header is ever added by this layer.
pub struct OpenAiImageClient {
    base_url: String,
    api_key: Option<String>,
    default_tier: String,
    source_resolver: std::sync::Arc<HostResolver>,
    transport: std::sync::Arc<dyn HttpTransport>,
}

impl OpenAiImageClient {
    /// Construct with the API base + key from resolved config.
    pub fn new(
        base_url: &str,
        api_key: Option<String>,
        default_tier: impl Into<String>,
        transport: std::sync::Arc<dyn HttpTransport>,
    ) -> Result<Self> {
        Ok(Self {
            base_url: validate_base_url(base_url)?,
            api_key,
            default_tier: default_tier.into(),
            source_resolver: system_host_resolver(),
            transport,
        })
    }

    /// Resolver for untrusted edit-source URLs (tests inject answers).
    pub fn with_source_resolver(mut self, resolver: std::sync::Arc<HostResolver>) -> Self {
        self.source_resolver = resolver;
        self
    }
}

#[async_trait::async_trait]
impl ImageGenProvider for OpenAiImageClient {
    fn name(&self) -> &str {
        "openai"
    }

    fn capabilities(&self) -> ImageCapabilities {
        ImageCapabilities {
            modalities: vec!["text".into(), "image".into()],
            max_reference_images: 16,
            supports_upscale: false,
        }
    }

    async fn generate(&self, req: &ImageGenRequest) -> Result<ImageGenResult> {
        let prompt = req.prompt.trim();
        if prompt.is_empty() {
            return Err(MediaError::InvalidArgument("image prompt is empty".into()));
        }
        let aspect = resolve_aspect_ratio(req.aspect_ratio.as_deref());
        let tier_id = req
            .model
            .clone()
            .filter(|m| !m.trim().is_empty())
            .unwrap_or_else(|| {
                let d = self.default_tier.trim();
                if d.is_empty() {
                    OPENAI_DEFAULT_IMAGE_MODEL.to_string()
                } else {
                    d.to_string()
                }
            });
        let (api_model, quality, label) = resolve_openai_image_tier(&tier_id);
        let size = size_for_openai(aspect);
        let mut sources = collect_sources(req);
        sources.truncate(16);
        let http_req = if sources.is_empty() {
            let mut body = serde_json::json!({
                "model": api_model,
                "prompt": prompt,
                "size": size,
                "n": 1,
            });
            if let Some(q) = &quality {
                body["quality"] = serde_json::json!(q);
            }
            HttpRequest {
                method: "POST".into(),
                url: join_url(&self.base_url, "/images/generations"),
                headers: auth_header(&self.api_key),
                body: HttpBody::Json(body),
            }
        } else {
            let mut parts = vec![
                MultipartPart::field("model", api_model.clone()),
                MultipartPart::field("prompt", prompt.to_string()),
                MultipartPart::field("size", size),
                MultipartPart::field("n", "1"),
            ];
            if let Some(q) = &quality {
                parts.push(MultipartPart::field("quality", q.clone()));
            }
            let multi = sources.len() > 1;
            for source in &sources {
                let (bytes, filename) = load_edit_source(
                    self.transport.as_ref(),
                    source,
                    self.source_resolver.as_ref(),
                )
                .await?;
                let ctype = filename
                    .rsplit('.')
                    .next()
                    .map(|e| format!("image/{e}"))
                    .unwrap_or_else(|| "image/png".into());
                parts.push(MultipartPart::file(
                    if multi { "image[]" } else { "image" },
                    filename,
                    ctype,
                    bytes,
                ));
            }
            HttpRequest {
                method: "POST".into(),
                url: join_url(&self.base_url, "/images/edits"),
                headers: auth_header(&self.api_key),
                body: HttpBody::Multipart(parts),
            }
        };
        let resp = self.transport.execute(&http_req).await?;
        resp.require_success("openai")?;
        parse_openai_image_result(
            &resp.body,
            "openai",
            &label,
            aspect,
            Some(size.into()),
            quality,
        )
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

    fn fal_submit(status: &str) -> crate::transport::HttpResponse {
        FakeTransport::json_response(
            200,
            serde_json::json!({
                "request_id": "req-1",
                "status_url": "https://queue.example.test/status/req-1",
                "response_url": "https://queue.example.test/result/req-1",
                "cancel_url": "https://queue.example.test/cancel/req-1",
                "status": status,
            }),
        )
    }

    #[tokio::test]
    async fn fal_submit_poll_download_path() {
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            fal_submit("IN_QUEUE"),
            FakeTransport::json_response(200, serde_json::json!({"status":"IN_PROGRESS"})),
            FakeTransport::json_response(200, serde_json::json!({"status":"COMPLETED"})),
            FakeTransport::json_response(
                200,
                serde_json::json!({"images":[{"url":"https://cdn.example.test/a.png","width":1024,"height":576}]}),
            ),
        ]));
        let client = FalImageClient::new(
            "https://queue.example.test",
            Some("fal-secret".into()),
            None,
            fake.clone(),
        )
        .unwrap()
        .with_poll(std::time::Duration::ZERO, 5);
        let out = client
            .generate(&ImageGenRequest {
                prompt: "a cat".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(
            out.image,
            ImageOutput::Url("https://cdn.example.test/a.png".into())
        );
        assert_eq!(out.model, FAL_DEFAULT_IMAGE_MODEL);
        assert_eq!(out.provider, "fal");
        assert!(!out.upscaled);
        let captured = fake.captured();
        assert_eq!(captured.len(), 4);
        assert_eq!(captured[0].method, "POST");
        assert_eq!(
            captured[0].url,
            "https://queue.example.test/fal-ai/flux-2/klein/9b"
        );
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v == "Key fal-secret"),
            "{:?}",
            captured[0].headers
        );
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("x-idempotency-key")),
            "submit must carry an idempotency key"
        );
        match &captured[0].body {
            HttpBody::Json(v) => {
                assert_eq!(v["prompt"], "a cat");
                assert_eq!(v["image_size"], "landscape_16_9");
                assert_eq!(v["num_inference_steps"], 4);
                assert_eq!(v["output_format"], "png");
            }
            other => panic!("expected JSON payload, got {other:?}"),
        }
        assert_eq!(captured[1].method, "GET");
        assert_eq!(captured[1].url, "https://queue.example.test/status/req-1");
        assert_eq!(captured[3].url, "https://queue.example.test/result/req-1");
    }

    #[tokio::test]
    async fn fal_edit_clamps_and_text_only_gate() {
        // Edit routing + ref clamp (nano-banana-pro: max 2, aspect_ratio style).
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            fal_submit("IN_QUEUE"),
            FakeTransport::json_response(200, serde_json::json!({"status":"COMPLETED"})),
            FakeTransport::json_response(
                200,
                serde_json::json!({"images":[{"url":"https://cdn.example.test/edit.png"}]}),
            ),
        ]));
        let client = FalImageClient::new(
            "https://queue.example.test",
            Some("k".into()),
            None,
            fake.clone(),
        )
        .unwrap()
        .with_poll(std::time::Duration::ZERO, 5)
        .with_source_resolver(resolver_returning("93.184.216.34"));
        let out = client
            .generate(&ImageGenRequest {
                prompt: "edit it".into(),
                aspect_ratio: Some("portrait".into()),
                model: Some("fal-ai/nano-banana-pro".into()),
                image_url: Some("https://i.example.test/1.png".into()),
                reference_image_urls: vec![
                    "https://i.example.test/2.png".into(),
                    "https://i.example.test/3.png".into(),
                ],
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(
            out.image,
            ImageOutput::Url("https://cdn.example.test/edit.png".into())
        );
        let captured = fake.captured();
        assert_eq!(
            captured[0].url,
            "https://queue.example.test/fal-ai/nano-banana-pro/edit"
        );
        match &captured[0].body {
            HttpBody::Json(v) => {
                let urls = v["image_urls"].as_array().expect("image_urls array");
                assert_eq!(urls.len(), 2, "third ref must clamp away: {v}");
                assert_eq!(v["aspect_ratio"], "9:16");
            }
            other => panic!("expected JSON payload, got {other:?}"),
        }

        // Text-only model refuses edit sources before any transport call.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![]));
        let client = FalImageClient::new(
            "https://queue.example.test",
            Some("k".into()),
            None,
            fake.clone(),
        )
        .unwrap();
        let r = client
            .generate(&ImageGenRequest {
                prompt: "p".into(),
                model: Some("fal-ai/z-image/turbo".into()),
                image_url: Some("https://i.example.test/x.png".into()),
                ..Default::default()
            })
            .await;
        assert!(
            matches!(r, Err(MediaError::Unsupported(ref m)) if m.contains("not capable")),
            "got {r:?}"
        );
        assert!(fake.captured().is_empty());
    }

    #[tokio::test]
    async fn fal_upscale_chains_and_falls_back() {
        let done = |url: &str| {
            FakeTransport::json_response(200, serde_json::json!({"images":[{"url":url}]}))
        };
        // Happy chain: native -> Clarity upscaler result wins.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            fal_submit("IN_QUEUE"),
            FakeTransport::json_response(200, serde_json::json!({"status":"COMPLETED"})),
            done("https://cdn.example.test/native.png"),
            fal_submit("IN_QUEUE"),
            FakeTransport::json_response(200, serde_json::json!({"status":"COMPLETED"})),
            FakeTransport::json_response(
                200,
                serde_json::json!({"image":{"url":"https://cdn.example.test/big.png","width":2048,"height":1152}}),
            ),
        ]));
        let client = FalImageClient::new(
            "https://queue.example.test",
            Some("k".into()),
            None,
            fake.clone(),
        )
        .unwrap()
        .with_poll(std::time::Duration::ZERO, 5)
        .with_source_resolver(resolver_returning("93.184.216.34"));
        let out = client
            .generate(&ImageGenRequest {
                prompt: "cat".into(),
                upscale: true,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(
            out.image,
            ImageOutput::Url("https://cdn.example.test/big.png".into())
        );
        assert!(out.upscaled);
        let captured = fake.captured();
        assert_eq!(
            captured[3].url,
            "https://queue.example.test/fal-ai/clarity-upscaler"
        );

        // Upscaler failure keeps the native image (upstream fallback).
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            fal_submit("IN_QUEUE"),
            FakeTransport::json_response(200, serde_json::json!({"status":"COMPLETED"})),
            done("https://cdn.example.test/native.png"),
            FakeTransport::json_response(500, serde_json::json!({"detail":"boom"})),
        ]));
        let client =
            FalImageClient::new("https://queue.example.test", Some("k".into()), None, fake)
                .unwrap()
                .with_poll(std::time::Duration::ZERO, 5)
                .with_source_resolver(resolver_returning("93.184.216.34"));
        let out = client
            .generate(&ImageGenRequest {
                prompt: "cat".into(),
                upscale: true,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(
            out.image,
            ImageOutput::Url("https://cdn.example.test/native.png".into())
        );
        assert!(!out.upscaled);
    }

    #[tokio::test]
    async fn fal_poll_timeout_and_failure_are_named() {
        // Poll budget exhausted -> named timeout detail.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            fal_submit("IN_QUEUE"),
            FakeTransport::json_response(200, serde_json::json!({"status":"IN_PROGRESS"})),
            FakeTransport::json_response(200, serde_json::json!({"status":"IN_PROGRESS"})),
        ]));
        let client =
            FalImageClient::new("https://queue.example.test", Some("k".into()), None, fake)
                .unwrap()
                .with_poll(std::time::Duration::ZERO, 2);
        let r = client
            .generate(&ImageGenRequest {
                prompt: "p".into(),
                ..Default::default()
            })
            .await;
        assert!(
            matches!(r, Err(MediaError::InvalidResponse{ref detail,..}) if detail.contains("did not finish within 2 polls")),
            "got {r:?}"
        );

        // Provider failure status surfaces its message, never success.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            fal_submit("IN_QUEUE"),
            FakeTransport::json_response(
                200,
                serde_json::json!({"status":"FAILED","error":{"message":"OOM"}}),
            ),
        ]));
        let client =
            FalImageClient::new("https://queue.example.test", Some("k".into()), None, fake)
                .unwrap()
                .with_poll(std::time::Duration::ZERO, 5);
        let r = client
            .generate(&ImageGenRequest {
                prompt: "p".into(),
                ..Default::default()
            })
            .await;
        assert!(
            matches!(r, Err(MediaError::InvalidResponse{ref detail,..}) if detail.contains("OOM")),
            "got {r:?}"
        );
    }

    fn fal_submit_urls(status_url: &str, response_url: &str) -> crate::transport::HttpResponse {
        FakeTransport::json_response(
            200,
            serde_json::json!({
                "request_id": "req-1",
                "status_url": status_url,
                "response_url": response_url,
            }),
        )
    }

    #[tokio::test]
    async fn fal_foreign_status_and_response_urls_refused_without_credentials() {
        // Foreign status_url: refused before any follow-up request, so
        // the fal secret is never sent to the foreign origin.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![fal_submit_urls(
            "https://evil.example.test/status/req-1",
            "https://queue.example.test/result/req-1",
        )]));
        let client = FalImageClient::new(
            "https://queue.example.test",
            Some("fal-secret".into()),
            None,
            fake.clone(),
        )
        .unwrap()
        .with_poll(std::time::Duration::ZERO, 5);
        let r = client
            .generate(&ImageGenRequest {
                prompt: "p".into(),
                ..Default::default()
            })
            .await;
        assert!(
            matches!(r, Err(MediaError::InvalidResponse{ref detail,..}) if detail.contains("approved fal origin")),
            "got {r:?}"
        );
        let captured = fake.captured();
        assert_eq!(
            captured.len(),
            1,
            "only the submit may be sent: {captured:?}"
        );
        assert!(
            captured
                .iter()
                .all(|req| !req.url.contains("evil.example.test")),
            "foreign origin must never be contacted: {captured:?}"
        );
        assert!(
            !format!("{r:?}").contains("fal-secret"),
            "error must not leak the key: {r:?}"
        );

        // Foreign response_url with approved status_url: same refusal
        // after COMPLETED, still no credentialed foreign request.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            fal_submit_urls(
                "https://queue.example.test/status/req-1",
                "https://evil.example.test/result/req-1",
            ),
            FakeTransport::json_response(200, serde_json::json!({"status":"COMPLETED"})),
        ]));
        let client = FalImageClient::new(
            "https://queue.example.test",
            Some("fal-secret".into()),
            None,
            fake.clone(),
        )
        .unwrap()
        .with_poll(std::time::Duration::ZERO, 5);
        let r = client
            .generate(&ImageGenRequest {
                prompt: "p".into(),
                ..Default::default()
            })
            .await;
        assert!(
            matches!(r, Err(MediaError::InvalidResponse{ref detail,..}) if detail.contains("approved fal origin")),
            "got {r:?}"
        );
        assert!(
            fake.captured()
                .iter()
                .all(|req| !req.url.contains("evil.example.test")),
            "foreign origin must never be contacted: {:?}",
            fake.captured()
        );

        // http (non-TLS) queue URL on the approved host is refused too.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![fal_submit_urls(
            "http://queue.example.test/status/req-1",
            "https://queue.example.test/result/req-1",
        )]));
        let client = FalImageClient::new(
            "https://queue.example.test",
            Some("fal-secret".into()),
            None,
            fake.clone(),
        )
        .unwrap()
        .with_poll(std::time::Duration::ZERO, 5);
        let r = client
            .generate(&ImageGenRequest {
                prompt: "p".into(),
                ..Default::default()
            })
            .await;
        assert!(
            matches!(r, Err(MediaError::InvalidResponse{ref detail,..}) if detail.contains("approved fal origin")),
            "got {r:?}"
        );
        assert_eq!(fake.captured().len(), 1);
    }

    #[tokio::test]
    async fn fal_queue_url_port_mismatch_refused_and_explicit_443_allowed() {
        // Regression (hexe R1): the authenticated queue allowlist
        // compares full origins. An approved hostname on a different
        // port is a different origin and must receive no credentials.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![fal_submit_urls(
            "https://queue.example.test:8443/status/req-1",
            "https://queue.example.test/result/req-1",
        )]));
        let client = FalImageClient::new(
            "https://queue.example.test",
            Some("fal-secret".into()),
            None,
            fake.clone(),
        )
        .unwrap()
        .with_poll(std::time::Duration::ZERO, 5);
        let r = client
            .generate(&ImageGenRequest {
                prompt: "p".into(),
                ..Default::default()
            })
            .await;
        assert!(
            matches!(r, Err(MediaError::InvalidResponse{ref detail,..}) if detail.contains("approved fal origin")),
            "got {r:?}"
        );
        let captured = fake.captured();
        assert_eq!(
            captured.len(),
            1,
            "only the submit may be sent: {captured:?}"
        );
        assert!(
            captured.iter().all(|req| !req.url.contains("8443")),
            "wrong-port origin must never be contacted: {captured:?}"
        );
        assert!(
            !format!("{r:?}").contains("fal-secret"),
            "error must not leak the key: {r:?}"
        );

        // An explicit :443 is the same origin as the implicit port.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            fal_submit_urls(
                "https://queue.example.test:443/status/req-1",
                "https://queue.example.test:443/result/req-1",
            ),
            FakeTransport::json_response(200, serde_json::json!({"status":"COMPLETED"})),
            FakeTransport::json_response(
                200,
                serde_json::json!({"images":[{"url":"https://cdn.example.test/a.png"}]}),
            ),
        ]));
        let client = FalImageClient::new(
            "https://queue.example.test",
            Some("k".into()),
            None,
            fake.clone(),
        )
        .unwrap()
        .with_poll(std::time::Duration::ZERO, 5);
        let out = client
            .generate(&ImageGenRequest {
                prompt: "p".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(
            out.image,
            ImageOutput::Url("https://cdn.example.test/a.png".into())
        );
    }

    #[tokio::test]
    async fn fal_edit_sources_refused_before_provider_call() {
        // Regression (hexe R1): FAL edit inputs reach the provider
        // unchecked before this guard. A privately-resolved source
        // is refused before ANY provider request is sent.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![]));
        let client = FalImageClient::new(
            "https://queue.example.test",
            Some("fal-secret".into()),
            None,
            fake.clone(),
        )
        .unwrap()
        .with_source_resolver(resolver_returning("10.0.0.5"));
        let r = client
            .generate(&ImageGenRequest {
                prompt: "edit".into(),
                model: Some("fal-ai/nano-banana-pro".into()),
                image_url: Some("https://i.example.test/x.png".into()),
                ..Default::default()
            })
            .await;
        assert!(
            matches!(r, Err(MediaError::InvalidArgument(ref m)) if m.contains("non-public")),
            "got {r:?}"
        );
        assert!(
            fake.captured().is_empty(),
            "refused source must reach zero provider requests: {:?}",
            fake.captured()
        );

        // Credentialed and non-https sources are shape refusals; the
        // refusal never echoes the credentials.
        for (source, needle) in [
            ("https://user:hunter2@i.example.test/x.png", "userinfo"),
            ("http://i.example.test/x.png", "must use https"),
        ] {
            let fake = std::sync::Arc::new(FakeTransport::new(vec![]));
            let client = FalImageClient::new(
                "https://queue.example.test",
                Some("fal-secret".into()),
                None,
                fake.clone(),
            )
            .unwrap()
            .with_source_resolver(resolver_returning("93.184.216.34"));
            let r = client
                .generate(&ImageGenRequest {
                    prompt: "edit".into(),
                    model: Some("fal-ai/nano-banana-pro".into()),
                    image_url: Some(source.into()),
                    ..Default::default()
                })
                .await;
            assert!(
                matches!(r, Err(MediaError::InvalidArgument(ref m)) if m.contains(needle)),
                "{source}: got {r:?}"
            );
            assert!(fake.captured().is_empty(), "{source} must not be sent");
            assert!(
                !format!("{r:?}").contains("hunter2"),
                "credentials must never surface: {r:?}"
            );
        }
    }

    #[tokio::test]
    async fn fal_upscale_credentialed_input_refused_never_sent() {
        // Regression (hexe R1): the provider-returned native URL fed
        // the upscaler queue unchecked. A credentialed input is a
        // hard refusal before the upscaler submit.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            fal_submit("IN_QUEUE"),
            FakeTransport::json_response(200, serde_json::json!({"status":"COMPLETED"})),
            FakeTransport::json_response(
                200,
                serde_json::json!({"images":[{"url":"https://user:hunter2@cdn.example.test/native.png"}]}),
            ),
        ]));
        let client = FalImageClient::new(
            "https://queue.example.test",
            Some("k".into()),
            None,
            fake.clone(),
        )
        .unwrap()
        .with_poll(std::time::Duration::ZERO, 5)
        .with_source_resolver(resolver_returning("93.184.216.34"));
        let r = client
            .generate(&ImageGenRequest {
                prompt: "cat".into(),
                upscale: true,
                ..Default::default()
            })
            .await;
        assert!(
            matches!(r, Err(MediaError::InvalidArgument(ref m)) if m.contains("userinfo")),
            "got {r:?}"
        );
        let captured = fake.captured();
        assert_eq!(captured.len(), 3, "submit+poll+result only: {captured:?}");
        assert!(
            captured
                .iter()
                .all(|req| !req.url.contains("clarity-upscaler")),
            "upscaler must never be called with the refused input: {captured:?}"
        );
        assert!(
            !format!("{r:?}").contains("hunter2"),
            "credentials must never surface: {r:?}"
        );
    }

    #[tokio::test]
    async fn fal_poll_deadline_expiry_is_named() {
        // Wall-clock deadline fires long before the attempt budget:
        // interval sleeps plus instant polls still expire by time.
        let mut responses = vec![fal_submit("IN_QUEUE")];
        for _ in 0..64 {
            responses.push(FakeTransport::json_response(
                200,
                serde_json::json!({"status":"IN_PROGRESS"}),
            ));
        }
        let fake = std::sync::Arc::new(FakeTransport::new(responses));
        let client =
            FalImageClient::new("https://queue.example.test", Some("k".into()), None, fake)
                .unwrap()
                .with_poll(std::time::Duration::from_millis(10), 1000)
                .with_poll_deadline(std::time::Duration::from_millis(35));
        let r = client
            .generate(&ImageGenRequest {
                prompt: "p".into(),
                ..Default::default()
            })
            .await;
        assert!(
            matches!(r, Err(MediaError::InvalidResponse{ref detail,..}) if detail.contains("exceeded poll deadline")),
            "got {r:?}"
        );
    }

    fn resolver_returning(ip: &str) -> std::sync::Arc<HostResolver> {
        let ip: std::net::IpAddr = ip.parse().unwrap();
        std::sync::Arc::new(move |_host: String| Box::pin(async move { Ok(vec![ip]) }))
    }

    #[tokio::test]
    async fn openai_edit_source_private_and_credentialed_refused_pre_fetch() {
        // Privately-resolved source host: refused, nothing fetched and
        // nothing uploaded to the edits endpoint.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![]));
        let client = OpenAiImageClient::new(
            "https://api.openai.test/v1",
            Some("oa-secret".into()),
            OPENAI_DEFAULT_IMAGE_MODEL,
            fake.clone(),
        )
        .unwrap()
        .with_source_resolver(resolver_returning("127.0.0.1"));
        let r = client
            .generate(&ImageGenRequest {
                prompt: "p".into(),
                image_url: Some("https://internal.example.test/x.png".into()),
                ..Default::default()
            })
            .await;
        assert!(
            matches!(r, Err(MediaError::InvalidArgument(ref m)) if m.contains("non-public")),
            "got {r:?}"
        );
        assert!(fake.captured().is_empty(), "refusal must precede fetch");

        // Credentials, metadata, IP-literal, loopback and http sources
        // are refused on shape alone (public resolver never consulted
        // for the outcome) and never reach the transport or errors.
        for source in [
            "https://user:hunter2@images.example.test/x.png",
            "https://169.254.169.254/latest/meta-data/x.png",
            "https://metadata.google.internal/x.png",
            "https://10.0.0.5/x.png",
            "https://localhost/x.png",
            "http://images.example.test/x.png",
        ] {
            let fake = std::sync::Arc::new(FakeTransport::new(vec![]));
            let client = OpenAiImageClient::new(
                "https://api.openai.test/v1",
                Some("oa-secret".into()),
                OPENAI_DEFAULT_IMAGE_MODEL,
                fake.clone(),
            )
            .unwrap()
            .with_source_resolver(resolver_returning("93.184.216.34"));
            let r = client
                .generate(&ImageGenRequest {
                    prompt: "p".into(),
                    image_url: Some(source.into()),
                    ..Default::default()
                })
                .await;
            assert!(r.is_err(), "{source} must be refused, got {r:?}");
            assert!(fake.captured().is_empty(), "{source} reached transport");
            assert!(
                !format!("{r:?}").contains("hunter2") && !format!("{r:?}").contains("oa-secret"),
                "error for {source} leaks credentials: {r:?}"
            );
        }
    }

    #[tokio::test]
    async fn openai_edit_source_public_host_fetched_without_auth() {
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::bytes_response(200, b"SRCBYTES".to_vec()),
            FakeTransport::json_response(
                200,
                serde_json::json!({"data":[{"b64_json": BASE64.encode(b"OUT")}]}),
            ),
        ]));
        let client = OpenAiImageClient::new(
            "https://api.openai.test/v1",
            Some("oa-secret".into()),
            OPENAI_DEFAULT_IMAGE_MODEL,
            fake.clone(),
        )
        .unwrap()
        .with_source_resolver(resolver_returning("93.184.216.34"));
        let out = client
            .generate(&ImageGenRequest {
                prompt: "p".into(),
                image_url: Some("https://images.example.test/x.png".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(out.image, ImageOutput::Bytes(b"OUT".to_vec()));
        let captured = fake.captured();
        assert_eq!(captured.len(), 2);
        assert_eq!(captured[0].url, "https://images.example.test/x.png");
        assert!(
            captured[0].headers.is_empty(),
            "source fetch must carry no credentials: {:?}",
            captured[0].headers
        );
        match &captured[1].body {
            HttpBody::Multipart(parts) => {
                assert!(
                    parts.iter().any(|p| p.data == b"SRCBYTES".to_vec()),
                    "fetched bytes must upload to edits"
                );
            }
            other => panic!("expected multipart, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn openai_edit_source_fetches_via_pinned_validated_addresses() {
        // Hexe #5 H1 / M4 adoption: the untrusted edit-source fetch
        // must dial the exact addresses validation approved (single
        // resolution, pinned per call) — a DNS answer that flips
        // between validation and connect must never be dialed.
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counting: std::sync::Arc<HostResolver> = {
            let calls = calls.clone();
            std::sync::Arc::new(move |_host: String| {
                let calls = calls.clone();
                Box::pin(async move {
                    calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    Ok(vec!["93.184.216.34".parse::<std::net::IpAddr>().unwrap()])
                })
            })
        };
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::bytes_response(200, b"SRCBYTES".to_vec()),
            FakeTransport::json_response(
                200,
                serde_json::json!({"data":[{"b64_json": BASE64.encode(b"OUT")}]}),
            ),
        ]));
        let client = OpenAiImageClient::new(
            "https://api.openai.test/v1",
            Some("oa-secret".into()),
            OPENAI_DEFAULT_IMAGE_MODEL,
            fake.clone(),
        )
        .unwrap()
        .with_source_resolver(counting);
        let out = client
            .generate(&ImageGenRequest {
                prompt: "p".into(),
                image_url: Some("https://images.example.test:8443/x.png".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(out.image, ImageOutput::Bytes(b"OUT".to_vec()));
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "source host must resolve exactly once (validation is the pin source)"
        );
        let pinned = fake
            .pinned
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        assert_eq!(
            pinned,
            vec![vec![(
                "images.example.test".to_string(),
                "93.184.216.34:8443"
                    .parse::<std::net::SocketAddr>()
                    .unwrap()
            )]],
            "edit-source fetch must execute pinned to the validated address"
        );
        assert!(
            !format!("{pinned:?}").contains("oa-secret"),
            "provider credential must never ride the source fetch"
        );
    }

    #[tokio::test]
    async fn deepinfra_sync_url_b64_and_gates() {
        // URL result (b64 absent) + wire size for square.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"data":[{"url":"https://cdn.example.test/d.png"}]}),
        )]));
        let client = DeepInfraImageClient::new(
            "https://api.deepinfra.test/v1/openai",
            Some("di-secret".into()),
            "black-forest-labs/FLUX-1-schnell",
            fake.clone(),
        )
        .unwrap();
        let out = client
            .generate(&ImageGenRequest {
                prompt: "cat".into(),
                aspect_ratio: Some("square".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(
            out.image,
            ImageOutput::Url("https://cdn.example.test/d.png".into())
        );
        assert_eq!(out.size.as_deref(), Some("1024x1024"));
        let captured = fake.captured();
        assert_eq!(
            captured[0].url,
            "https://api.deepinfra.test/v1/openai/images/generations"
        );
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v == "Bearer di-secret"),
            "{:?}",
            captured[0].headers
        );

        // b64 preferred over url (materialize order).
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"data":[{"b64_json": BASE64.encode(b"DI"), "url":"https://cdn.example.test/ignored.png"}]}),
        )]));
        let client = DeepInfraImageClient::new(
            "https://api.deepinfra.test/v1/openai",
            Some("k".into()),
            "vendor/img",
            fake,
        )
        .unwrap();
        let out = client
            .generate(&ImageGenRequest {
                prompt: "p".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(out.image, ImageOutput::Bytes(b"DI".to_vec()));

        // Edit sources refused pre-transport; missing model named.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![]));
        let client = DeepInfraImageClient::new(
            "https://api.deepinfra.test/v1/openai",
            Some("k".into()),
            "vendor/img",
            fake.clone(),
        )
        .unwrap();
        let r = client
            .generate(&ImageGenRequest {
                prompt: "p".into(),
                image_url: Some("https://i.example.test/x.png".into()),
                ..Default::default()
            })
            .await;
        assert!(matches!(r, Err(MediaError::Unsupported(_))), "got {r:?}");
        assert!(fake.captured().is_empty());

        let client = DeepInfraImageClient::new(
            "https://api.deepinfra.test/v1/openai",
            Some("k".into()),
            "",
            fake,
        )
        .unwrap();
        let r = client
            .generate(&ImageGenRequest {
                prompt: "p".into(),
                ..Default::default()
            })
            .await;
        assert!(
            matches!(r, Err(MediaError::InvalidArgument(ref m)) if m.contains("No DeepInfra image-gen model")),
            "got {r:?}"
        );
    }

    #[tokio::test]
    async fn openai_tiers_b64_revised_and_edit() {
        assert_eq!(
            resolve_openai_image_tier("gpt-image-2-medium"),
            (
                "gpt-image-2".to_string(),
                Some("medium".to_string()),
                "gpt-image-2-medium".to_string()
            )
        );
        assert_eq!(
            resolve_openai_image_tier("custom-gateway-model"),
            (
                "custom-gateway-model".to_string(),
                None,
                "custom-gateway-model".to_string()
            )
        );

        // Generation: b64 decode + revised prompt + quality on the wire.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"data":[{"b64_json": BASE64.encode(b"PNG"), "revised_prompt":"a revised cat"}]}),
        )]));
        let client = OpenAiImageClient::new(
            "https://api.openai.test/v1",
            Some("oa-secret".into()),
            OPENAI_DEFAULT_IMAGE_MODEL,
            fake.clone(),
        )
        .unwrap();
        let out = client
            .generate(&ImageGenRequest {
                prompt: "cat".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(out.image, ImageOutput::Bytes(b"PNG".to_vec()));
        assert_eq!(out.revised_prompt.as_deref(), Some("a revised cat"));
        assert_eq!(out.quality.as_deref(), Some("medium"));
        assert_eq!(out.model, "gpt-image-2-medium");
        let captured = fake.captured();
        assert_eq!(
            captured[0].url,
            "https://api.openai.test/v1/images/generations"
        );
        match &captured[0].body {
            HttpBody::Json(v) => {
                assert_eq!(v["model"], "gpt-image-2");
                assert_eq!(v["quality"], "medium");
                assert_eq!(v["size"], "1536x1024");
                assert!(
                    v.get("response_format").is_none(),
                    "response_format must never be sent: {v}"
                );
            }
            other => panic!("expected JSON, got {other:?}"),
        }

        // Edit: data-URL sources ride as multipart image[] file parts.
        let data_url = format!("data:image/png;base64,{}", BASE64.encode(b"SRC"));
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"data":[{"b64_json": BASE64.encode(b"OUT")}]}),
        )]));
        let client = OpenAiImageClient::new(
            "https://api.openai.test/v1",
            Some("k".into()),
            OPENAI_DEFAULT_IMAGE_MODEL,
            fake.clone(),
        )
        .unwrap();
        let out = client
            .generate(&ImageGenRequest {
                prompt: "animate".into(),
                image_url: Some(data_url.clone()),
                reference_image_urls: vec![data_url],
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(out.image, ImageOutput::Bytes(b"OUT".to_vec()));
        let captured = fake.captured();
        assert_eq!(captured[0].url, "https://api.openai.test/v1/images/edits");
        match &captured[0].body {
            HttpBody::Multipart(parts) => {
                let images: Vec<_> = parts.iter().filter(|p| p.name == "image[]").collect();
                assert_eq!(images.len(), 2);
                assert_eq!(images[0].data, b"SRC".to_vec());
                assert_eq!(images[0].filename.as_deref(), Some("image.png"));
            }
            other => panic!("expected multipart, got {other:?}"),
        }
    }
}
