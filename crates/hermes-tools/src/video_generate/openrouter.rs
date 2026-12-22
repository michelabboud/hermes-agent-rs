//! OpenRouter video generation: live `GET /videos/models` catalogue
//! (generative rows only, 300s cache, shipped snapshot on failure)
//! -> `POST /videos` clamped with `_nearest` -> poll
//! `GET /videos/{id}` -> authenticated `GET /videos/{id}/content`
//! at the configured origin. Ported from Python
//! `plugins/video_gen/openrouter` (`_catalog`, `_poll`,
//! `_save_completed_video`, `generate`, `_build_payload`).
//!
//! Vendor-supplied unsigned links are never followed with the
//! bearer (in fact never fetched at all): delivery always uses the
//! content endpoint derived from the configured base. The first
//! content hop is trusted-origin (upstream `trusted_origin=True`:
//! operator-chosen base, so a LAN relay keeps working); every
//! redirect hop is revalidated and pinned through the SSRF guard
//! (`guard_delivery_hop` pattern) and credentials are dropped after
//! the first redirect. The final body must carry a known video
//! content type (upstream `require_video_content_type=True`).

use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::{Duration, Instant};

use hermes_media::MediaError;
use hermes_media::transport::{
    HttpBody, HttpRequest, HttpTransport, PinnedResolutions, auth_header, join_url,
    validate_base_url,
};
use hermes_media::video_gen::{FalVideoFamily, VIDEO_DOWNLOAD_MAX_BYTES};
use serde_json::{Value, json};

use super::VIDEO_DOWNLOAD_TIMEOUT;
use crate::image_generate::IMAGE_MAX_REDIRECTS;

/// Provider name used in wire/error labelling.
pub(crate) const OPENROUTER_PROVIDER: &str = "openrouter";
/// Default API base (upstream `DEFAULT_BASE_URL`).
pub(crate) const OPENROUTER_DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/v1";
/// Default model (upstream `DEFAULT_MODEL`).
pub(crate) const OPENROUTER_DEFAULT_MODEL: &str = "minimax/hailuo-3-max";
/// Poll cadence (upstream `_poll_interval_s`).
pub(crate) const OPENROUTER_POLL_INTERVAL: Duration = Duration::from_secs(10);
/// Poll wall-clock deadline (upstream `_poll_deadline_s`).
pub(crate) const OPENROUTER_POLL_DEADLINE: Duration = Duration::from_secs(900);
/// Per-request budget for submit/poll (upstream `_request_timeout_s`).
pub(crate) const OPENROUTER_REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
/// Live catalogue lookup timeout (upstream `_CATALOG_TIMEOUT_S`).
pub(crate) const OPENROUTER_CATALOG_TIMEOUT: Duration = Duration::from_secs(10);
/// Catalogue cache TTL (upstream `_CATALOG_TTL_S`).
pub(crate) const OPENROUTER_CATALOG_TTL: Duration = Duration::from_secs(300);
/// Reference-image cap (upstream `_MAX_REFERENCE_IMAGES`).
pub(crate) const OPENROUTER_MAX_REFERENCE_IMAGES: usize = 3;
/// Terminal job statuses, lowercased (upstream `_TERMINAL_STATUSES`).
const TERMINAL_STATUSES: [&str; 5] = ["completed", "failed", "cancelled", "canceled", "expired"];
/// Snapshot aspect ratios (upstream `_FALLBACK_CATALOG` row).
const SNAPSHOT_ASPECT_RATIOS: [&str; 6] = ["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"];
/// Snapshot resolutions (upstream `_FALLBACK_CATALOG` row).
const SNAPSHOT_RESOLUTIONS: [&str; 2] = ["768p", "480p"];
/// API-wide aspect union (upstream `_ALL_ASPECT_RATIOS`).
const ALL_ASPECT_RATIOS: [&str; 9] = [
    "16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "21:9", "9:21",
];
/// API-wide resolution union (upstream `_RESOLUTION_HEIGHT` keys).
const ALL_RESOLUTIONS: [&str; 8] = ["480p", "540p", "720p", "768p", "1080p", "1K", "2K", "4K"];
/// Upstream attribution headers (`_headers` minus `Content-Type`,
/// which the JSON transport supplies; the public catalogue lookup
/// sends no headers at all, like upstream).
const ATTRIBUTION_HEADERS: [(&str, &str); 2] = [
    (
        "HTTP-Referer",
        "https://github.com/NousResearch/hermes-agent",
    ),
    ("X-Title", "Hermes Agent"),
];

/// Pixel height for a resolution label (upstream `_RESOLUTION_HEIGHT`).
fn resolution_height(value: &str) -> Option<i64> {
    match value {
        "480p" => Some(480),
        "540p" => Some(540),
        "720p" => Some(720),
        "768p" => Some(768),
        "1080p" => Some(1080),
        "1K" => Some(1024),
        "2K" => Some(1440),
        "4K" => Some(2160),
        _ => None,
    }
}

/// Numeric `W:H` ratio (upstream `_ratio`).
fn ratio_of(value: &str) -> Option<f64> {
    let (w, h) = value.split_once(':')?;
    let w: f64 = w.trim().parse().ok()?;
    let h: f64 = h.trim().parse().ok()?;
    if h == 0.0 { None } else { Some(w / h) }
}

/// Closest supported aspect ratio by numeric ratio, first wins ties
/// (upstream `_nearest` ratio branch).
fn nearest_aspect(value: &str, supported: &[String]) -> String {
    if supported.is_empty() || supported.iter().any(|s| s == value) {
        return value.to_string();
    }
    let Some(target) = ratio_of(value) else {
        return supported[0].clone();
    };
    let mut best: Option<(f64, String)> = None;
    for s in supported {
        if let Some(r) = ratio_of(s) {
            let diff = (r - target).abs();
            if best.as_ref().is_none_or(|(d, _)| diff < *d) {
                best = Some((diff, s.clone()));
            }
        }
    }
    best.map_or_else(|| supported[0].clone(), |(_, s)| s)
}

/// Closest supported resolution by pixel height, first wins ties
/// (upstream `_nearest` height branch).
fn nearest_resolution(value: &str, supported: &[String]) -> String {
    if supported.is_empty() || supported.iter().any(|s| s == value) {
        return value.to_string();
    }
    let Some(target) = resolution_height(value) else {
        return supported[0].clone();
    };
    let mut best: Option<(i64, String)> = None;
    for s in supported {
        if let Some(h) = resolution_height(s) {
            let diff = (h - target).abs();
            if best.as_ref().is_none_or(|(d, _)| diff < *d) {
                best = Some((diff, s.clone()));
            }
        }
    }
    best.map_or_else(|| supported[0].clone(), |(_, s)| s)
}

/// Closest supported duration by distance, smaller value wins ties
/// (upstream `_nearest` numeric branch).
fn nearest_duration(value: i64, supported: &[i64]) -> i64 {
    if supported.is_empty() || supported.contains(&value) {
        return value;
    }
    let mut best: Option<(u128, i64)> = None;
    for &s in supported {
        let diff = (i128::from(s) - i128::from(value)).unsigned_abs();
        let replace = match best {
            None => true,
            Some((d, b)) => diff < d || (diff == d && s < b),
        };
        if replace {
            best = Some((diff, s));
        }
    }
    best.map_or(value, |(_, s)| s)
}

/// Python truthiness for catalogue toggle fields (`bool(entry.get(...))`).
fn catalog_truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(_) => true,
    }
}

/// One catalogue row's generation-relevant capabilities.
#[derive(Clone, Default)]
pub(crate) struct OpenRouterCatalogEntry {
    pub(crate) id: String,
    pub(crate) durations: Vec<i64>,
    pub(crate) resolutions: Vec<String>,
    pub(crate) aspect_ratios: Vec<String>,
    pub(crate) generate_audio: bool,
    pub(crate) seed: bool,
}

fn string_list(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// Parse one catalogue row; `None` without a usable `id` (upstream
/// `_catalog` keeps only dict rows with an `id`).
fn parse_entry(value: &Value) -> Option<OpenRouterCatalogEntry> {
    let id = value.get("id")?.as_str()?.trim();
    if id.is_empty() {
        return None;
    }
    let durations = value
        .get("supported_durations")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|d| d.as_f64().filter(|f| f.is_finite()).map(|f| f as i64))
                .collect()
        })
        .unwrap_or_default();
    Some(OpenRouterCatalogEntry {
        id: id.to_string(),
        durations,
        resolutions: string_list(value.get("supported_resolutions")),
        aspect_ratios: string_list(value.get("supported_aspect_ratios")),
        generate_audio: catalog_truthy(value.get("generate_audio")),
        seed: catalog_truthy(value.get("seed")),
    })
}

/// Shipped offline snapshot row (upstream `_FALLBACK_CATALOG`).
fn snapshot_entry() -> OpenRouterCatalogEntry {
    OpenRouterCatalogEntry {
        id: OPENROUTER_DEFAULT_MODEL.to_string(),
        durations: (5..=15).collect(),
        resolutions: SNAPSHOT_RESOLUTIONS.iter().map(|s| s.to_string()).collect(),
        aspect_ratios: SNAPSHOT_ASPECT_RATIOS
            .iter()
            .map(|s| s.to_string())
            .collect(),
        generate_audio: false,
        seed: false,
    }
}

/// Live-catalogue cache shared across handler calls (300s TTL,
/// upstream `_catalog_cache`). Only successful live fetches are
/// stored; the snapshot fallback is never cached, so the next call
/// retries the live catalogue.
pub(crate) struct OpenRouterCatalogCache {
    state: std::sync::Mutex<Option<(Vec<OpenRouterCatalogEntry>, Instant)>>,
}

impl OpenRouterCatalogCache {
    pub(crate) fn new() -> Self {
        Self {
            state: std::sync::Mutex::new(None),
        }
    }

    fn fresh(&self) -> Option<Vec<OpenRouterCatalogEntry>> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            Some((entries, fetched_at)) if fetched_at.elapsed() < OPENROUTER_CATALOG_TTL => {
                Some(entries.clone())
            }
            _ => None,
        }
    }

    fn store(&self, entries: Vec<OpenRouterCatalogEntry>) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some((entries, Instant::now()));
    }
}

impl Default for OpenRouterCatalogCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Capability row for the dynamic `video_generate` schema, mirroring
/// upstream `capabilities()` against the shipped snapshot (the
/// registering layer cannot await the live catalogue): the snapshot
/// row when the selected model is the default model, else the
/// API-wide union. Live clamping at call time governs the wire.
pub(crate) fn openrouter_family(configured_model: Option<&str>) -> FalVideoFamily {
    let model = configured_model
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .unwrap_or(OPENROUTER_DEFAULT_MODEL);
    let (aspect_ratios, resolutions, durations, audio, seed) = if model == OPENROUTER_DEFAULT_MODEL
    {
        (
            &SNAPSHOT_ASPECT_RATIOS[..],
            &SNAPSHOT_RESOLUTIONS[..],
            Some((5, 15)),
            false,
            false,
        )
    } else {
        (
            &ALL_ASPECT_RATIOS[..],
            &ALL_RESOLUTIONS[..],
            Some((1, 30)),
            true,
            true,
        )
    };
    FalVideoFamily {
        id: OPENROUTER_PROVIDER.into(),
        text_endpoint: Some("/videos"),
        image_endpoint: Some("/videos"),
        aspect_ratios: Some(aspect_ratios),
        resolutions: Some(resolutions),
        durations,
        duration_enum: None,
        duration_int: false,
        duration_suffix: "",
        duration_cap_by_resolution: &[],
        audio,
        audio_param_key: None,
        negative: false,
        seed,
        image_param_key: None,
        image_drop_keys: &[],
        resolution_aliases: &[],
        static_payload: &[],
    }
}

/// Percent-encode one path segment (RFC 3986 unreserved pass
/// through), so a server-supplied job id cannot alter the path or
/// query of bearer-authenticated poll/content GETs.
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

/// One OpenRouter video request (already source-inlined by the caller).
pub(crate) struct OpenRouterVideoRequest {
    pub(crate) prompt: String,
    pub(crate) image_url: Option<String>,
    pub(crate) reference_image_urls: Vec<String>,
    pub(crate) duration: Option<i64>,
    pub(crate) aspect_ratio: String,
    pub(crate) resolution: String,
    pub(crate) audio: Option<bool>,
    pub(crate) seed: Option<i64>,
}

/// Successful OpenRouter generation (upstream `success_response`
/// parts plus job id and billed cost when reported).
pub(crate) struct OpenRouterResult {
    pub(crate) model: String,
    pub(crate) modality: String,
    pub(crate) aspect_ratio: String,
    pub(crate) duration: i64,
    pub(crate) job_id: String,
    pub(crate) cost: Option<Value>,
    pub(crate) bytes: Vec<u8>,
    pub(crate) ext: String,
}

/// Failure classified for the tool envelope: SSRF-guard refusals on
/// redirect hops fail closed as `guard_refused` (like the FAL
/// delivery path); everything else rides the shared media-error map.
pub(crate) enum OpenRouterError {
    Media(MediaError),
    GuardRefused(String),
}

impl From<MediaError> for OpenRouterError {
    fn from(error: MediaError) -> Self {
        Self::Media(error)
    }
}

type OpenRouterResultOf<T> = std::result::Result<T, OpenRouterError>;

/// OpenRouter fetches image inputs itself, so only public HTTPS or
/// inline `data:image/` URLs are acceptable (upstream
/// `_acceptable_image_ref`).
fn acceptable_image_ref(value: &str) -> bool {
    let lowered = value.to_ascii_lowercase();
    lowered.starts_with("https://") || lowered.starts_with("data:image/")
}

fn image_part(url: &str) -> Value {
    json!({"type": "image_url", "image_url": {"url": url}})
}

/// Unified inputs -> OpenRouter body, clamped to the entry's limits;
/// unsupported seed/audio toggles are dropped rather than sent
/// (upstream `_build_payload`). An unknown entry (empty lists)
/// passes values through unclamped.
fn build_payload(
    entry: &OpenRouterCatalogEntry,
    model: &str,
    req: &OpenRouterVideoRequest,
    image_url: Option<&str>,
    references: &[String],
) -> Value {
    let mut body = json!({"model": model, "prompt": req.prompt});
    if !req.aspect_ratio.is_empty() {
        body["aspect_ratio"] = json!(nearest_aspect(&req.aspect_ratio, &entry.aspect_ratios));
    }
    if !req.resolution.is_empty() {
        body["resolution"] = json!(nearest_resolution(&req.resolution, &entry.resolutions));
    }
    if let Some(d) = req.duration.filter(|d| *d != 0) {
        body["duration"] = json!(nearest_duration(d, &entry.durations));
    }
    if let Some(u) = image_url {
        body["frame_images"] = json!([{
            "type": "image_url",
            "image_url": {"url": u},
            "frame_type": "first_frame"
        }]);
    }
    if !references.is_empty() {
        body["input_references"] = json!(
            references
                .iter()
                .take(OPENROUTER_MAX_REFERENCE_IMAGES)
                .map(|u| image_part(u))
                .collect::<Vec<_>>()
        );
    }
    if let Some(audio) = req.audio
        && entry.generate_audio
    {
        body["generate_audio"] = json!(audio);
    }
    if let Some(seed) = req.seed
        && entry.seed
    {
        body["seed"] = json!(seed);
    }
    body
}

fn status_of(value: &Value) -> String {
    value
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase()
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

/// Cache extension for a known video content type (upstream
/// `_URL_VIDEO_CONTENT_TYPES`); `None` refuses the download.
fn video_extension_for_content_type(content_type: Option<&str>) -> Option<&'static str> {
    let ct = content_type
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match ct.as_str() {
        "video/mp4" => Some("mp4"),
        "video/webm" => Some("webm"),
        "video/quicktime" => Some("mov"),
        "video/x-matroska" => Some("mkv"),
        _ => None,
    }
}

/// Guard-class name for a `url_guard` refusal message (static class
/// strings only; mirrors `image_generate::guard_refusal_class`).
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

/// Validate one redirect hop and return pinned addresses (mirrors
/// `image_generate::guard_delivery_hop`).
async fn guard_delivery_hop(
    url: &str,
    resolver: Option<&crate::url_guard::DnsResolver>,
) -> Result<PinnedResolutions, OpenRouterError> {
    let guard = |reason: String| OpenRouterError::GuardRefused(reason);
    let validated = match resolver {
        Some(resolver) => crate::url_guard::validate_public_https_url_with(url, resolver).await,
        None => crate::url_guard::validate_public_https_url(url).await,
    };
    let host = validated.map_err(|m| guard(guard_refusal_class(&m).to_string()))?;
    let port = crate::web_extract::url_explicit_port(url).unwrap_or(443);
    let validation_incomplete = || {
        OpenRouterError::GuardRefused("validation-incomplete: delivery host did not resolve".into())
    };
    let addrs: Vec<IpAddr> = match resolver {
        Some(resolver) => resolver(host.clone())
            .await
            .map_err(|_| validation_incomplete())?,
        None => match tokio::net::lookup_host((host.as_str(), port)).await {
            Ok(iter) => iter.map(|addr| addr.ip()).collect(),
            Err(_) => return Err(validation_incomplete()),
        },
    };
    if addrs.is_empty() {
        return Err(validation_incomplete());
    }
    for ip in &addrs {
        if !crate::url_guard::is_public_ip(*ip) {
            return Err(guard("private or non-public resolution".into()));
        }
    }
    Ok(addrs
        .into_iter()
        .map(|ip| (host.clone(), SocketAddr::new(ip, port)))
        .collect())
}

/// Resolve a `Location` against the current URL (mirrors
/// `image_generate::resolve_redirect`).
fn resolve_redirect(current: &str, location: &str) -> String {
    let location = location.trim().split('#').next().unwrap_or("").to_string();
    if location.contains("://") {
        return location;
    }
    let Some((scheme, rest)) = current.split_once("://") else {
        return location;
    };
    let authority_end = rest.find('/').unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if let Some(after) = location.strip_prefix("//") {
        return format!("{scheme}://{after}");
    }
    if location.starts_with('/') {
        return format!("{scheme}://{authority}{location}");
    }
    let path = &rest[authority_end..];
    let dir = path.rsplit_once('/').map_or("", |(d, _)| d);
    format!("{scheme}://{authority}{dir}/{location}")
}

/// OpenRouter video client (see module docs).
pub(crate) struct OpenRouterVideoClient {
    base_url: String,
    api_key: Option<String>,
    configured_model: Option<String>,
    transport: Arc<dyn HttpTransport>,
    catalog_cache: Arc<OpenRouterCatalogCache>,
    dns_resolver: Option<Arc<crate::url_guard::DnsResolver>>,
    poll_interval: Duration,
    poll_deadline: Duration,
}

impl OpenRouterVideoClient {
    /// Construct with the resolved base/key/model from config.
    pub fn new(
        base_url: &str,
        api_key: Option<String>,
        configured_model: Option<String>,
        transport: Arc<dyn HttpTransport>,
        catalog_cache: Arc<OpenRouterCatalogCache>,
        dns_resolver: Option<Arc<crate::url_guard::DnsResolver>>,
    ) -> hermes_media::Result<Self> {
        Ok(Self {
            base_url: validate_base_url(base_url)?,
            api_key,
            configured_model,
            transport,
            catalog_cache,
            dns_resolver,
            poll_interval: OPENROUTER_POLL_INTERVAL,
            poll_deadline: OPENROUTER_POLL_DEADLINE,
        })
    }

    /// Poll cadence + deadline (production defaults 10s / 900s; tests shrink).
    pub fn with_poll(mut self, interval: Duration, deadline: Duration) -> Self {
        self.poll_interval = interval;
        self.poll_deadline = deadline;
        self
    }

    /// Configured model pin, else the upstream default. Never gated
    /// on the catalogue: an unknown id passes through unclamped.
    pub fn resolve_model(&self) -> String {
        self.configured_model
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .unwrap_or(OPENROUTER_DEFAULT_MODEL)
            .to_string()
    }

    fn headers(&self) -> Vec<(String, String)> {
        let mut headers = auth_header(&self.api_key);
        headers.extend(
            ATTRIBUTION_HEADERS
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string())),
        );
        headers
    }

    /// Live generative catalogue rows, cached 300s; the shipped
    /// snapshot when the lookup fails or yields no generative row
    /// (upstream `_catalog`).
    async fn catalog(&self) -> Vec<OpenRouterCatalogEntry> {
        if let Some(fresh) = self.catalog_cache.fresh() {
            return fresh;
        }
        match self.fetch_catalog().await {
            Some(entries) if !entries.is_empty() => {
                self.catalog_cache.store(entries.clone());
                entries
            }
            _ => vec![snapshot_entry()],
        }
    }

    async fn fetch_catalog(&self) -> Option<Vec<OpenRouterCatalogEntry>> {
        let req = HttpRequest {
            method: "GET".into(),
            url: join_url(&self.base_url, "/videos/models"),
            headers: vec![],
            body: HttpBody::Empty,
        };
        let resp = tokio::time::timeout(OPENROUTER_CATALOG_TIMEOUT, self.transport.execute(&req))
            .await
            .ok()?
            .ok()?;
        if !(200..300).contains(&resp.status) {
            return None;
        }
        let value: Value = serde_json::from_slice(&resp.body).ok()?;
        let data = value.get("data")?.as_array()?;
        // Generative rows only (declared durations); edit/upscale/
        // avatar rows stay outside this unified surface.
        Some(
            data.iter()
                .filter_map(parse_entry)
                .filter(|e| !e.durations.is_empty())
                .collect(),
        )
    }

    /// Create + poll + download (see module docs).
    pub async fn generate(
        &self,
        model: &str,
        req: &OpenRouterVideoRequest,
    ) -> OpenRouterResultOf<OpenRouterResult> {
        let image_url = req
            .image_url
            .as_deref()
            .map(str::trim)
            .filter(|u| !u.is_empty())
            .map(str::to_string);
        let references: Vec<String> = req
            .reference_image_urls
            .iter()
            .map(|r| r.trim().to_string())
            .filter(|r| !r.is_empty())
            .collect();
        for source in image_url.iter().chain(references.iter()) {
            if !acceptable_image_ref(source) {
                return Err(MediaError::InvalidArgument(
                    "image inputs must be public HTTPS URLs or data:image/ URLs \
                     (OpenRouter fetches them itself)"
                        .into(),
                )
                .into());
            }
        }
        let modality = if image_url.is_some() {
            "image".to_string()
        } else {
            "text".to_string()
        };

        let catalog = self.catalog().await;
        let entry = catalog
            .iter()
            .find(|e| e.id == model)
            .cloned()
            .unwrap_or_default();
        let body = build_payload(&entry, model, req, image_url.as_deref(), &references);
        let sent_aspect = body["aspect_ratio"].as_str().unwrap_or("").to_string();
        let sent_duration = body["duration"].as_i64().unwrap_or(0);

        let submit = HttpRequest {
            method: "POST".into(),
            url: join_url(&self.base_url, "/videos"),
            headers: self.headers(),
            body: HttpBody::Json(body),
        };
        let resp =
            tokio::time::timeout(OPENROUTER_REQUEST_TIMEOUT, self.transport.execute(&submit))
                .await
                .map_err(|_| {
                    OpenRouterError::Media(MediaError::Transport {
                        provider: OPENROUTER_PROVIDER.into(),
                        detail: "submit request timed out".into(),
                    })
                })??;
        resp.require_success(OPENROUTER_PROVIDER)?;
        let created: Value = serde_json::from_slice(&resp.body).map_err(|e| {
            OpenRouterError::Media(MediaError::invalid_response(
                OPENROUTER_PROVIDER,
                format!("not JSON: {e}"),
            ))
        })?;
        let job_id = created
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.trim().is_empty())
            .map(str::to_string)
            .ok_or_else(|| {
                OpenRouterError::Media(MediaError::invalid_response(
                    OPENROUTER_PROVIDER,
                    "OpenRouter submit response did not contain a job id",
                ))
            })?;

        let job = self.poll(&job_id).await?;
        let status = status_of(&job);
        if status != "completed" {
            return Err(MediaError::invalid_response(OPENROUTER_PROVIDER, job_error(&job)).into());
        }
        let cost = job
            .get("usage")
            .and_then(|u| u.get("cost"))
            .filter(|c| !c.is_null())
            .cloned();
        let (bytes, ext) = self.download_content(&job_id).await?;
        Ok(OpenRouterResult {
            model: model.to_string(),
            modality,
            aspect_ratio: sent_aspect,
            duration: sent_duration,
            job_id,
            cost,
            bytes,
            ext,
        })
    }

    /// Poll `GET /videos/{id}` until a terminal status, the 900s
    /// deadline, or a request failure (upstream `_poll`).
    async fn poll(&self, job_id: &str) -> OpenRouterResultOf<Value> {
        let deadline = Instant::now() + self.poll_deadline;
        let url = join_url(
            &self.base_url,
            &format!("/videos/{}", percent_encode_path_segment(job_id)),
        );
        let mut last_status = "unknown".to_string();
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                let budget_secs = self.poll_deadline.as_secs();
                return Err(MediaError::invalid_response(
                    OPENROUTER_PROVIDER,
                    format!(
                        "video job {job_id} did not finish within {budget_secs}s \
                         (last status={last_status:?})"
                    ),
                )
                .into());
            }
            let req = HttpRequest {
                method: "GET".into(),
                url: url.clone(),
                headers: self.headers(),
                body: HttpBody::Empty,
            };
            let resp = tokio::time::timeout(
                OPENROUTER_REQUEST_TIMEOUT.min(remaining),
                self.transport.execute(&req),
            )
            .await
            .map_err(|_| {
                OpenRouterError::Media(MediaError::Transport {
                    provider: OPENROUTER_PROVIDER.into(),
                    detail: "poll request timed out".into(),
                })
            })??;
            resp.require_success(OPENROUTER_PROVIDER)?;
            let value: Value = serde_json::from_slice(&resp.body).map_err(|e| {
                OpenRouterError::Media(MediaError::invalid_response(
                    OPENROUTER_PROVIDER,
                    format!("not JSON: {e}"),
                ))
            })?;
            let poll_status = status_of(&value);
            last_status = if poll_status.is_empty() {
                "unknown".to_string()
            } else {
                poll_status
            };
            if TERMINAL_STATUSES.contains(&last_status.as_str()) {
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

    /// Download `GET /videos/{id}/content` derived from the
    /// configured origin — never from vendor-supplied links. First
    /// hop trusted-origin with credentials; redirect hops guarded,
    /// pinned, and credential-free; known video MIME required.
    async fn download_content(&self, job_id: &str) -> OpenRouterResultOf<(Vec<u8>, String)> {
        let no_output = |detail: String| {
            OpenRouterError::Media(MediaError::invalid_response(
                OPENROUTER_PROVIDER,
                format!("no video URL could be retrieved for succeeded job: {detail}"),
            ))
        };
        let mut current = join_url(
            &self.base_url,
            &format!("/videos/{}/content", percent_encode_path_segment(job_id)),
        );
        let mut headers = self.headers();
        let mut trusted = true;
        for hop in 0..=IMAGE_MAX_REDIRECTS {
            let req = HttpRequest {
                method: "GET".into(),
                url: current.clone(),
                headers: headers.clone(),
                body: HttpBody::Empty,
            };
            let outcome = if trusted {
                tokio::time::timeout(
                    VIDEO_DOWNLOAD_TIMEOUT,
                    self.transport
                        .execute_limited(&req, VIDEO_DOWNLOAD_MAX_BYTES),
                )
                .await
            } else {
                let resolutions =
                    guard_delivery_hop(&current, self.dns_resolver.as_deref()).await?;
                // Guard passed before the dial; pin-refusal and
                // transport-DNS details stay guard-class
                // (validation never reached the wire), mirroring
                // `download_best_effort`.
                match tokio::time::timeout(
                    VIDEO_DOWNLOAD_TIMEOUT,
                    self.transport.execute_pinned_limited(
                        &req,
                        resolutions,
                        VIDEO_DOWNLOAD_MAX_BYTES,
                    ),
                )
                .await
                {
                    Ok(Ok(resp)) => Ok(Ok(resp)),
                    Ok(Err(error)) => {
                        let detail = match &error {
                            MediaError::Transport { detail, .. } => detail.clone(),
                            other => other.to_string(),
                        };
                        if detail.contains("pinned execution refused") {
                            return Err(OpenRouterError::GuardRefused(
                                "pinned execution refused: transport refused the caller-validated pin"
                                    .into(),
                            ));
                        }
                        if detail.contains("DNS resolution failed") {
                            return Err(OpenRouterError::GuardRefused(
                                "validation-incomplete: delivery host did not resolve".into(),
                            ));
                        }
                        Ok(Err(error))
                    }
                    Err(elapsed) => Err(elapsed),
                }
            };
            let resp = match outcome {
                Ok(Ok(resp)) => resp,
                Ok(Err(e)) => {
                    return Err(no_output(format!("content download failed: {e}")));
                }
                Err(_) => {
                    return Err(no_output("content download timed out".into()));
                }
            };
            if matches!(resp.status, 301 | 302 | 303 | 307 | 308) {
                if hop >= IMAGE_MAX_REDIRECTS {
                    break;
                }
                let Some(location) = resp.header("location") else {
                    return Err(no_output(
                        "content download redirected without a Location".into(),
                    ));
                };
                current = resolve_redirect(&current, location);
                // Credentials (and attribution) ride the first hop
                // only; redirect targets never receive them.
                headers = vec![];
                trusted = false;
                continue;
            }
            resp.require_success(OPENROUTER_PROVIDER)
                .map_err(|e| no_output(format!("content download failed: {e}")))?;
            if resp.body.is_empty() {
                return Err(no_output("content download was empty (0 bytes)".into()));
            }
            let Some(ext) = video_extension_for_content_type(resp.header("content-type")) else {
                let shown = resp
                    .header("content-type")
                    .map(|ct| {
                        ct.split(';')
                            .next()
                            .unwrap_or("")
                            .trim()
                            .to_ascii_lowercase()
                    })
                    .filter(|ct| !ct.is_empty())
                    .unwrap_or_else(|| "(missing)".to_string());
                return Err(no_output(format!(
                    "content download returned unexpected Content-Type {shown}"
                )));
            };
            return Ok((resp.body, ext.to_string()));
        }
        Err(OpenRouterError::GuardRefused(
            "validation-incomplete: too many redirects".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn openrouter_nearest_duration_tie_and_passthrough() {
        assert_eq!(nearest_duration(10, &[4, 8, 12]), 8);
        assert_eq!(nearest_duration(8, &[4, 8, 12]), 8);
        assert_eq!(nearest_duration(7, &[]), 7);
        assert_eq!(nearest_duration(1, &[30]), 30);
    }

    #[test]
    fn openrouter_nearest_resolution_by_height() {
        assert_eq!(
            nearest_resolution("720p", &strings(&["480p", "1080p"])),
            "480p"
        );
        assert_eq!(
            nearest_resolution("1080p", &strings(&["480p", "1080p"])),
            "1080p"
        );
        // Unknown label: first supported, like upstream.
        assert_eq!(
            nearest_resolution("999p", &strings(&["480p", "1080p"])),
            "480p"
        );
        assert_eq!(nearest_resolution("720p", &[]), "720p");
    }

    #[test]
    fn openrouter_nearest_aspect_by_ratio() {
        assert_eq!(nearest_aspect("1:1", &strings(&["16:9", "9:16"])), "9:16");
        assert_eq!(nearest_aspect("16:9", &strings(&["16:9"])), "16:9");
        assert_eq!(nearest_aspect("bogus", &strings(&["16:9", "1:1"])), "16:9");
        assert_eq!(nearest_aspect("16:9", &[]), "16:9");
    }

    #[test]
    fn openrouter_payload_drops_unsupported_toggles() {
        let entry = OpenRouterCatalogEntry {
            id: "acme/video-1".to_string(),
            durations: vec![4, 8],
            resolutions: strings(&["480p"]),
            aspect_ratios: strings(&["16:9"]),
            generate_audio: false,
            seed: false,
        };
        let req = OpenRouterVideoRequest {
            prompt: "waves".to_string(),
            image_url: None,
            reference_image_urls: vec![],
            duration: Some(99),
            aspect_ratio: "9:16".to_string(),
            resolution: "1080p".to_string(),
            audio: Some(true),
            seed: Some(7),
        };
        let body = build_payload(&entry, "acme/video-1", &req, None, &[]);
        assert_eq!(body["duration"], 8, "{body}");
        assert_eq!(body["resolution"], "480p", "{body}");
        assert_eq!(body["aspect_ratio"], "16:9", "{body}");
        assert!(body.get("generate_audio").is_none(), "{body}");
        assert!(body.get("seed").is_none(), "{body}");
        assert!(body.get("frame_images").is_none(), "{body}");
        assert!(body.get("input_references").is_none(), "{body}");
    }

    #[test]
    fn openrouter_snapshot_row_is_generative_default() {
        let entry = snapshot_entry();
        assert_eq!(entry.id, OPENROUTER_DEFAULT_MODEL);
        assert_eq!(entry.durations, (5..=15).collect::<Vec<_>>());
        assert!(!entry.generate_audio);
        assert!(!entry.seed);
        // Non-generative rows parse but carry no durations, so the
        // catalogue filter drops them.
        let parsed = parse_entry(&json!({
            "id": "acme/edit-1",
            "supported_resolutions": ["1080p"]
        }))
        .expect("row with id parses");
        assert!(parsed.durations.is_empty());
    }

    #[test]
    fn openrouter_image_ref_acceptance_matches_upstream() {
        assert!(acceptable_image_ref("https://cdn.example.test/a.png"));
        assert!(acceptable_image_ref("HTTPS://cdn.example.test/a.png"));
        assert!(acceptable_image_ref("data:image/png;base64,AAA"));
        assert!(!acceptable_image_ref("http://cdn.example.test/a.png"));
        assert!(!acceptable_image_ref("/tmp/a.png"));
    }

    #[test]
    fn openrouter_family_snapshot_vs_union() {
        let snapshot = openrouter_family(None);
        assert_eq!(snapshot.aspect_ratios, Some(&SNAPSHOT_ASPECT_RATIOS[..]));
        assert_eq!(snapshot.resolutions, Some(&SNAPSHOT_RESOLUTIONS[..]));
        assert_eq!(snapshot.durations, Some((5, 15)));
        assert!(!snapshot.audio);
        assert!(!snapshot.seed);
        assert!(snapshot.image_endpoint.is_some());
        let union = openrouter_family(Some("acme/video-1"));
        assert_eq!(union.aspect_ratios, Some(&ALL_ASPECT_RATIOS[..]));
        assert_eq!(union.durations, Some((1, 30)));
        assert!(union.audio);
        assert!(union.seed);
    }
}
