//! xAI (`xai`) image generation and editing: text-to-image via
//! `POST /images/generations` and editing via `POST /images/edits`
//! (upstream Python `plugins/image_gen/xai`). Editing accepts at most
//! three source images, validated before any local file is opened;
//! one source sends `image:{url,type}` and several send `images:[...]`.
//! A validated `file_output.public_url` is preferred over the ephemeral
//! result URL or base64 payload.

use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hermes_media::MediaError;
use hermes_media::image_gen::{
    ImageGenRequest, ImageGenResult, ImageOutput, decode_b64, resolve_aspect_ratio,
};
use hermes_media::transport::{HttpBody, HttpRequest, auth_header, join_url, validate_base_url};
use serde_json::{Value, json};

use super::{ImageGenToolConfig, ProviderEndpoint};

/// Upstream provider id.
pub(crate) const PROVIDER_ID: &str = "xai";
/// Default API base (upstream credential-resolution default).
pub(crate) const DEFAULT_BASE_URL: &str = "https://api.x.ai/v1";
/// Default text-to-image model (upstream `DEFAULT_MODEL`).
pub(crate) const DEFAULT_MODEL: &str = "grok-imagine-image";
/// Edit fallback model (upstream `_EDIT_FALLBACK_MODEL`): the quality
/// model is xAI's documented edit-capable baseline.
pub(crate) const EDIT_FALLBACK_MODEL: &str = "grok-imagine-image-quality";
/// Known catalog ids (upstream `_MODELS` offline table): unknown
/// candidates fall through to the default, never sent verbatim. The
/// live catalog refresh (`/image-generation-models`) is not ported;
/// curated entries carry no input modalities offline, so no explicit
/// pin qualifies as edit-capable beyond the fallback itself (upstream
/// `_resolve_edit_model` against the static catalog).
const KNOWN_MODELS: [&str; 3] = [DEFAULT_MODEL, "grok-imagine-image-2.0", EDIT_FALLBACK_MODEL];
/// Models accepted as an explicit edit selection (see KNOWN_MODELS).
const EDIT_CAPABLE_MODELS: [&str; 1] = [EDIT_FALLBACK_MODEL];
/// Default resolution (upstream `DEFAULT_RESOLUTION`).
pub(crate) const DEFAULT_RESOLUTION: &str = "1k";
/// Valid resolutions (upstream `_XAI_RESOLUTIONS`).
const VALID_RESOLUTIONS: [&str; 2] = ["1k", "2k"];
/// Max total edit source images (upstream `_MAX_SOURCE_IMAGES`).
pub(crate) const MAX_SOURCE_IMAGES: usize = 3;
/// Per-request budget (upstream `_REQUEST_TIMEOUT`).
pub(crate) const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
/// Response JSON cap, mirroring the Meta backend: a base64 image
/// inflates ~4/3 over the image bytes.
const MAX_RESPONSE_BYTES: usize = 50 * 1024 * 1024;
/// User-Agent product prefix (upstream `hermes_user_agent` shape,
/// mirroring the Krea backend's pinned form).
const USER_AGENT: &str = "Hermes-Agent/1.0 (xai-image-gen)";
/// `file_output` metadata keys copied to the success envelope
/// (upstream `_FILE_OUTPUT_EXTRA_KEYS`).
const FILE_OUTPUT_EXTRA_KEYS: [&str; 5] = [
    "filename",
    "expires_at",
    "public_url_expires_at",
    "public_url_error",
    "storage_error",
];

/// Resolved xAI Imagine storage settings (upstream
/// `read_xai_imagine_storage_config` over `<section>.xai.storage`).
/// The Rust privacy default is opt-in (`enabled: false`, F7b): public
/// storage is never requested unless the registering layer resolves
/// an explicit enable, mirroring plan decision F.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XaiStorageConfig {
    pub enabled: bool,
    pub public_url: bool,
    pub expires_after: Option<i64>,
}

impl Default for XaiStorageConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            public_url: true,
            expires_after: None,
        }
    }
}

/// Maximum storage TTL in seconds (upstream storage.py cap: 30 days).
pub(crate) const XAI_STORAGE_MAX_TTL_SECS: i64 = 2_592_000;
/// TTL fallback for invalid positive `expires_after` input (upstream
/// storage.py: two days).
pub(crate) const XAI_STORAGE_FALLBACK_TTL_SECS: i64 = 172_800;

/// Python-flavoured bool coercion for one storage flag: bools pass
/// through, known words and non-zero numbers parse, anything else
/// (incl. absent) keeps the default.
fn storage_bool(value: Option<&Value>, default: bool) -> bool {
    match value {
        Some(Value::Bool(flag)) => *flag,
        Some(Value::String(text)) => match text.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => true,
            "false" | "0" | "no" | "off" => false,
            _ => default,
        },
        Some(Value::Number(number)) => number.as_f64().is_some_and(|n| n != 0.0 && n.is_finite()),
        _ => default,
    }
}

/// Storage TTL: absent/null stays unset (no expiry sent); a positive
/// value caps at 30 days; any other supplied value (zero, negative,
/// unparseable) falls back to two days (upstream storage.py).
fn storage_ttl(value: Option<&Value>) -> Option<i64> {
    let value = value?;
    if value.is_null() {
        return None;
    }
    let parsed = match value {
        Value::Number(number) => number
            .as_i64()
            .or_else(|| number.as_f64().map(|f| f.trunc() as i64)),
        Value::String(text) => text
            .trim()
            .parse::<i64>()
            .ok()
            .or_else(|| text.trim().parse::<f64>().ok().map(|f| f.trunc() as i64)),
        _ => None,
    };
    match parsed {
        Some(ttl) if ttl > 0 => Some(ttl.min(XAI_STORAGE_MAX_TTL_SECS)),
        _ => Some(XAI_STORAGE_FALLBACK_TTL_SECS),
    }
}

/// Resolve the shared xAI Imagine storage settings from profile
/// config (`<section>.xai.storage`, upstream
/// `read_xai_imagine_storage_config`): `enabled` defaults off (the
/// Rust privacy default), `public_url` defaults on, `expires_after`
/// defaults unset. The registering layer calls this per section
/// (`image_gen` / `video_gen`) and hands the result to the tools.
pub fn read_xai_imagine_storage_config(config: Option<&Value>, section: &str) -> XaiStorageConfig {
    let storage = config
        .and_then(|root| root.get(section))
        .and_then(|scoped| scoped.get("xai"))
        .and_then(|xai| xai.get("storage"));
    XaiStorageConfig {
        enabled: storage_bool(storage.and_then(|s| s.get("enabled")), false),
        public_url: storage_bool(storage.and_then(|s| s.get("public_url")), true),
        expires_after: storage_ttl(storage.and_then(|s| s.get("expires_after"))),
    }
}

/// Write the one-time-per-profile public-storage notice (public
/// access, billing, and the config disable path) when storage is
/// first opted into. An existing marker is left untouched; a write
/// failure is returned to the caller, never swallowed.
pub(crate) async fn ensure_xai_storage_first_use_notice(
    profile_home: &Path,
    section: &str,
) -> Result<(), String> {
    let path = profile_home.join(".xai-storage-notice");
    let text = format!(
        "xAI Imagine public storage is enabled for this profile \
         ({section}.xai.storage.enabled=true). Generated media will be stored by xAI \
         and given a public URL; anyone with the link can access it. Stored media \
         may be billed by xAI under your plan. To disable, set \
         {section}.xai.storage.enabled to false in your Hermes config. \
         This notice is written once per profile.\n"
    );
    match tokio::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .await
    {
        Ok(mut file) => {
            use tokio::io::AsyncWriteExt;
            file.write_all(text.as_bytes())
                .await
                .map_err(|error| format!("could not write xAI storage notice: {error}"))?;
            // Flush + sync before returning: without this the write can
            // still be buffered when callers proceed, leaving an empty
            // notice file that the AlreadyExists branch never rewrites.
            file.flush()
                .await
                .map_err(|error| format!("could not write xAI storage notice: {error}"))?;
            file.sync_all()
                .await
                .map_err(|error| format!("could not write xAI storage notice: {error}"))?;
            Ok(())
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(format!("could not write xAI storage notice: {error}")),
    }
}

/// Build the wire `storage_options` object (upstream
/// `build_xai_storage_options`), or `None` when storage is disabled.
/// Shared by the image and video xAI backends: the registering layer
/// resolves `XaiStorageConfig` from profile config
/// ([`read_xai_imagine_storage_config`]) and passes it in.
pub(crate) fn build_xai_storage_options(
    config: &XaiStorageConfig,
    filename_prefix: &str,
    extension: &str,
) -> Option<Value> {
    if !config.enabled {
        return None;
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let timestamp = format_utc_timestamp(now.as_secs());
    let suffix_source = (now.subsec_nanos() as u64) ^ now.as_secs();
    let suffix = format!("{:08x}", suffix_source & 0xffff_ffff);
    let ext = extension.trim().trim_start_matches('.');
    let filename = format!(
        "{}-{}-{}.{}",
        filename_prefix,
        timestamp,
        suffix,
        if ext.is_empty() { "bin" } else { ext }
    );
    let mut payload = json!({
        "filename": filename,
        "public_url": config.public_url,
    });
    if let Some(expires_after) = config.expires_after {
        payload["expires_after"] = json!(expires_after);
    }
    Some(payload)
}

/// `YYYYMMDD-HHMMSS` in UTC for a seconds-since-epoch value (the
/// storage filename timestamp shape; Howard Hinnant's civil-from-days
/// algorithm, no calendar dependency).
fn format_utc_timestamp(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let tod = secs % 86_400;
    let (hour, minute, second) = (tod / 3600, (tod % 3600) / 60, tod % 60);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { year + 1 } else { year };
    format!("{year:04}{month:02}{day:02}-{hour:02}{minute:02}{second:02}")
}

/// Upstream text model precedence: explicit caller model, then the
/// configured endpoint model (`XAI_IMAGE_MODEL` env resolved over
/// config by the registering layer), then the default. First known
/// catalog id wins; unknown ids fall through, never sent verbatim.
fn resolve_model(explicit: Option<&str>, configured: Option<&str>) -> &'static str {
    for candidate in [explicit, configured] {
        if let Some(id) = candidate.map(str::trim)
            && let Some(known) = KNOWN_MODELS.iter().find(|known| **known == id)
        {
            return known;
        }
    }
    DEFAULT_MODEL
}

/// Upstream edit model (`_resolve_edit_model`): an explicit selection
/// that is edit-capable, else the quality fallback. Against the
/// static catalog only the fallback itself qualifies (see
/// KNOWN_MODELS), so a non-quality pin edits with the quality model.
fn resolve_edit_model(explicit: Option<&str>, configured: Option<&str>) -> &'static str {
    for candidate in [explicit, configured] {
        if let Some(id) = candidate.map(str::trim)
            && let Some(known) = EDIT_CAPABLE_MODELS.iter().find(|known| **known == id)
        {
            return known;
        }
    }
    EDIT_FALLBACK_MODEL
}

/// Resolution from the tool argument (upstream `_resolve_resolution`
/// reads scoped config; this build's registering layer has no
/// per-provider resolution slot, so the tool arg is the explicit
/// tier): `1k`/`2k` case-insensitively, else the `1k` default.
fn resolve_resolution(explicit: Option<&str>) -> String {
    explicit
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .filter(|value| VALID_RESOLUTIONS.contains(&value.as_str()))
        .unwrap_or_else(|| DEFAULT_RESOLUTION.to_string())
}

/// Hermes abstract ratio -> xAI `aspect_ratio` (upstream
/// `_XAI_ASPECT_RATIOS` for the abstract values the port resolves).
fn xai_aspect(aspect: &str) -> &'static str {
    match aspect {
        "square" => "1:1",
        "portrait" => "9:16",
        _ => "16:9",
    }
}

/// Remote sources pass through untouched (upstream
/// `_REMOTE_PREFIXES`, case-insensitive); anything else is a local
/// path subject to confinement.
fn is_remote_source(source: &str) -> bool {
    let lowered = source.to_ascii_lowercase();
    lowered.starts_with("http://")
        || lowered.starts_with("https://")
        || lowered.starts_with("data:")
}

/// Source strings in argument order (upstream
/// `collect_source_images`): primary `image_url` first, then
/// references, trimmed with blanks dropped. No dedup, matching
/// upstream, so the three-source cap counts duplicates too. Sources
/// arrive raw (uninlined) because the preflight cap and validity
/// checks must run before any file is opened.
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

/// Metadata-only validity probe for one local source (upstream
/// `_check_source_images` `is_file` leg, confined to the profile
/// home like every other local read in this build): canonicalises
/// the confined candidate and requires a regular file under the
/// canonical profile root. Opens no file content.
async fn local_source_exists(profile_home: &Path, source: &str) -> bool {
    let Ok(root) = tokio::fs::canonicalize(profile_home).await else {
        return false;
    };
    let candidate = Path::new(source);
    let absolute = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        root.join(candidate)
    };
    let Ok(resolved) = tokio::fs::canonicalize(&absolute).await else {
        return false;
    };
    resolved.starts_with(&root)
        && tokio::fs::metadata(&resolved)
            .await
            .is_ok_and(|meta| meta.is_file())
}

/// Python truthiness for a JSON value (usage kept only when truthy,
/// upstream `if usage:`).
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

/// Successful xAI generation plus the upstream `extra` envelope
/// fields (`usage`, `resolution`, file-output metadata, ...) the
/// payload layer merges into the result envelope.
pub(super) struct XaiOutcome {
    pub(super) result: ImageGenResult,
    pub(super) extras: Value,
}

/// Failed xAI generation, classified for the tool envelope.
pub(super) struct XaiFailure {
    pub(super) message: String,
    pub(super) error_type: &'static str,
    pub(super) model: String,
}

impl XaiFailure {
    fn new(message: String, error_type: &'static str, model: &str) -> Self {
        Self {
            message,
            error_type,
            model: model.to_string(),
        }
    }
}

/// Provider error text from a non-2xx body (upstream
/// `requests_error_message`): `error.message` when present, else the
/// first 300 characters of the body text.
fn extract_error_message(body: &[u8]) -> String {
    if let Ok(value) = serde_json::from_slice::<Value>(body)
        && let Some(message) = value
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(Value::as_str)
    {
        return message.chars().take(300).collect();
    }
    String::from_utf8_lossy(body).chars().take(300).collect()
}

/// Generate or edit one xAI image. Text sends
/// `POST /images/generations` with ratio and resolution; any source
/// image routes to `POST /images/edits` with `image` (one source) or
/// `images` (two to three), the resolved edit model, and no ratio or
/// resolution fields. The three-source cap and per-source validity
/// run before any local file is opened (upstream
/// `_check_source_images`).
// The rich XaiFailure crosses this boundary once per generation and
// is consumed immediately by the payload layer, mirroring the
// OpenRouter backend.
#[allow(clippy::result_large_err)]
pub(super) async fn generate_xai(
    config: &ImageGenToolConfig,
    endpoint: &ProviderEndpoint,
    request: &ImageGenRequest,
    resolution_arg: Option<&str>,
) -> Result<XaiOutcome, XaiFailure> {
    let prompt = request.prompt.trim();
    let aspect = resolve_aspect_ratio(request.aspect_ratio.as_deref());
    let text_model = resolve_model(request.model.as_deref(), endpoint.model.as_deref());
    if prompt.is_empty() {
        return Err(XaiFailure::new(
            "image prompt is empty".into(),
            "invalid_argument",
            text_model,
        ));
    }
    let sources = collect_sources(request);
    let is_edit = !sources.is_empty();
    let model_id: &'static str = if is_edit {
        resolve_edit_model(request.model.as_deref(), endpoint.model.as_deref())
    } else {
        text_model
    };
    // Preflight (upstream `_check_source_images`, bound to the edit
    // fallback model): count first, then remote-or-confined-file
    // validity, both before any source content is read.
    if sources.len() > MAX_SOURCE_IMAGES {
        return Err(XaiFailure::new(
            format!("xAI image editing supports at most {MAX_SOURCE_IMAGES} source images"),
            "too_many_references",
            EDIT_FALLBACK_MODEL,
        ));
    }
    for (index, source) in sources.iter().enumerate() {
        if is_remote_source(source) {
            continue;
        }
        if local_source_exists(&config.profile_home, source).await {
            continue;
        }
        let field = if index == 0 && request.image_url.is_some() {
            "image_url"
        } else {
            "reference_image_urls"
        };
        return Err(XaiFailure::new(
            format!(
                "{field} must be a public HTTPS URL or data URI \
                 (e.g. the `image`/`public_url` from a prior Imagine result)"
            ),
            "invalid_image_url",
            EDIT_FALLBACK_MODEL,
        ));
    }
    // Inline confined locals to data URIs (the shared helper sniffs
    // the real image format; remote and `data:` sources pass through).
    let image_fields: Vec<Value> = if is_edit {
        match super::inline_local_sources(&config.profile_home, &sources).await {
            Ok(inlined) => inlined
                .into_iter()
                .map(|url| json!({"url": url, "type": "image_url"}))
                .collect(),
            Err(message) => {
                return Err(XaiFailure::new(
                    format!("Could not load source image for editing: {message}"),
                    "io_error",
                    model_id,
                ));
            }
        }
    } else {
        Vec::new()
    };
    let base = match validate_base_url(if endpoint.base_url.trim().is_empty() {
        DEFAULT_BASE_URL
    } else {
        endpoint.base_url.trim()
    }) {
        Ok(base) => base,
        Err(error) => {
            let (error_type, message) = super::map_media_error(&error);
            return Err(XaiFailure::new(message, error_type, model_id));
        }
    };
    let resolution = resolve_resolution(resolution_arg);
    let mut payload = if is_edit {
        let mut payload = json!({"model": model_id, "prompt": prompt});
        if image_fields.len() == 1 {
            payload["image"] = image_fields[0].clone();
        } else {
            payload["images"] = Value::Array(image_fields);
        }
        payload
    } else {
        json!({
            "model": model_id,
            "prompt": prompt,
            "aspect_ratio": xai_aspect(aspect),
            "resolution": resolution,
        })
    };
    // Public storage is opt-in (plan decision F): with the default
    // config this sends nothing. The first opted-in send leaves
    // the one-time public-storage notice in the profile.
    let storage_config = config.xai_storage;
    if storage_config.enabled
        && let Err(message) =
            ensure_xai_storage_first_use_notice(&config.profile_home, "image_gen").await
    {
        return Err(XaiFailure::new(message, "io_error", model_id));
    }
    if let Some(options) = build_xai_storage_options(&storage_config, "hermes-xai-image", "png") {
        payload["storage_options"] = options;
    }
    let path = if is_edit {
        "/images/edits"
    } else {
        "/images/generations"
    };
    let mut headers = auth_header(&endpoint.api_key);
    headers.push(("User-Agent".into(), USER_AGENT.into()));
    let http_req = HttpRequest {
        method: "POST".into(),
        url: join_url(&base, path),
        headers,
        body: HttpBody::Json(payload),
    };
    let resp = match tokio::time::timeout(
        REQUEST_TIMEOUT,
        config
            .transport
            .execute_limited(&http_req, MAX_RESPONSE_BYTES),
    )
    .await
    {
        Ok(Ok(resp)) => resp,
        Ok(Err(error)) => {
            let (error_type, message) = super::map_media_error(&error);
            return Err(XaiFailure::new(message, error_type, model_id));
        }
        Err(_) => {
            return Err(XaiFailure::new(
                format!(
                    "xAI image generation timed out ({}s)",
                    REQUEST_TIMEOUT.as_secs()
                ),
                "timeout",
                model_id,
            ));
        }
    };
    if !(200..300).contains(&resp.status) {
        let upstream = extract_error_message(&resp.body);
        let message = if upstream.is_empty() {
            MediaError::HttpStatus {
                provider: PROVIDER_ID.to_string(),
                status: resp.status,
            }
            .to_string()
        } else {
            format!("xAI image generation failed ({}): {upstream}", resp.status)
        };
        return Err(XaiFailure::new(message, "api_error", model_id));
    }
    parse_xai_result(
        &resp.body,
        model_id,
        aspect,
        is_edit,
        &resolution,
        &storage_config,
    )
}

/// Parse the first result entry (upstream `generate` tail): a
/// validated `file_output.public_url` wins and rides through the
/// payload layer's guarded download/cache path; otherwise base64 is
/// decoded locally or the ephemeral `url` is cached by the payload
/// layer. Usage and the supported file-output metadata keys are
/// preserved as extras.
#[allow(clippy::too_many_arguments)]
fn parse_xai_result(
    body: &[u8],
    model_id: &str,
    aspect: &str,
    is_edit: bool,
    resolution: &str,
    storage_config: &XaiStorageConfig,
) -> Result<XaiOutcome, XaiFailure> {
    let value: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(error) => {
            let message =
                MediaError::invalid_response(PROVIDER_ID, format!("not JSON: {error}")).to_string();
            return Err(XaiFailure::new(message, "invalid_response", model_id));
        }
    };
    if let Some(message) = value
        .get("error")
        .and_then(|e| e.get("message"))
        .and_then(Value::as_str)
    {
        let message = MediaError::invalid_response(PROVIDER_ID, message.to_string()).to_string();
        return Err(XaiFailure::new(message, "invalid_response", model_id));
    }
    let Some(first) = value
        .get("data")
        .and_then(Value::as_array)
        .and_then(|data| data.first())
        .filter(|entry| entry.is_object())
    else {
        return Err(XaiFailure::new(
            "xAI returned no image data".into(),
            "empty_response",
            model_id,
        ));
    };
    let file_output = first
        .get("file_output")
        .filter(|fo| fo.is_object())
        .cloned()
        .unwrap_or_else(|| json!({}));
    let public_url = file_output
        .get("public_url")
        .and_then(Value::as_str)
        .filter(|url| !url.trim().is_empty())
        .map(str::to_string);
    let image = if let Some(url) = &public_url {
        ImageOutput::Url(url.clone())
    } else if let Some(b64) = first
        .get("b64_json")
        .and_then(Value::as_str)
        .filter(|b64| !b64.trim().is_empty())
    {
        match decode_b64(PROVIDER_ID, b64) {
            Ok(bytes) => ImageOutput::Bytes(bytes),
            Err(error) => {
                return Err(XaiFailure::new(
                    error.to_string(),
                    "invalid_response",
                    model_id,
                ));
            }
        }
    } else if let Some(url) = first
        .get("url")
        .and_then(Value::as_str)
        .filter(|url| !url.trim().is_empty())
    {
        ImageOutput::Url(url.to_string())
    } else {
        return Err(XaiFailure::new(
            "xAI response contained neither b64_json nor URL".into(),
            "empty_response",
            model_id,
        ));
    };
    let mut extras = json!({"storage_enabled": storage_config.enabled});
    if !is_edit {
        extras["resolution"] = json!(resolution);
    }
    if let Some(url) = &public_url {
        extras["public_url"] = json!(url);
    }
    if let Some(fo) = file_output.as_object() {
        for key in FILE_OUTPUT_EXTRA_KEYS {
            if let Some(value) = fo.get(key) {
                extras[key] = value.clone();
            }
        }
    }
    if let Some(usage) = value.get("usage").filter(|usage| json_truthy(usage)) {
        extras["usage"] = usage.clone();
    }
    Ok(XaiOutcome {
        result: ImageGenResult {
            image,
            model: model_id.to_string(),
            provider: PROVIDER_ID.to_string(),
            aspect_ratio: aspect.to_string(),
            upscaled: false,
            revised_prompt: None,
            size: None,
            quality: None,
        },
        extras,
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

    use crate::image_generate::{
        ImageGenToolConfig, ProviderEndpoint, encode_base64, image_generate_handler,
    };

    use super::XaiStorageConfig;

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

    fn bytes_resp(status: u16, body: Vec<u8>) -> HttpResponse {
        HttpResponse {
            status,
            headers: vec![("content-type".into(), "image/png".into())],
            body,
        }
    }

    fn png_bytes() -> Vec<u8> {
        let mut bytes = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        bytes.extend_from_slice(b"XAIPNGDATA");
        bytes
    }

    fn public_resolver() -> Arc<crate::url_guard::DnsResolver> {
        Arc::new(|_host: String| {
            Box::pin(async move { Ok(vec!["93.184.216.34".parse().unwrap()]) })
        })
    }

    fn xai_config(
        transport: Arc<ScriptedTransport>,
        profile: &Path,
        model: Option<&str>,
    ) -> ImageGenToolConfig {
        let mut providers = HashMap::new();
        providers.insert(
            "xai".to_string(),
            ProviderEndpoint {
                api_key: Some("xai-test-key".into()),
                base_url: "https://api.x.ai.test/v1".into(),
                model: model.map(str::to_string),
            },
        );
        ImageGenToolConfig {
            providers,
            default_provider: Some("xai".into()),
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

    fn json_body(req: &HttpRequest) -> &Value {
        match &req.body {
            HttpBody::Json(body) => body,
            other => panic!("expected JSON body, got {other:?}"),
        }
    }

    fn assert_bearer_sent(req: &HttpRequest) {
        assert!(
            req.headers.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("authorization") && v.starts_with("Bearer ")
            }),
            "provider request must carry the bearer: {:?}",
            req.headers
        );
    }

    fn assert_no_bearer(req: &HttpRequest) {
        assert!(
            !req.headers
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("authorization")),
            "non-provider request must not carry credentials: {:?}",
            req.headers
        );
    }

    #[tokio::test]
    async fn xai_image_text_resolution_and_edit_shape() {
        let dir = tempfile::tempdir().unwrap();

        // Text-to-image: ratio + explicit 2k resolution, usage kept.
        let fake = ScriptedTransport::new(vec![json_resp(
            200,
            json!({
                "data": [{"b64_json": encode_base64(&png_bytes())}],
                "usage": {"prompt_tokens": 3, "total_tokens": 9}
            }),
        )]);
        let cfg = xai_config(fake.clone(), dir.path(), None);
        let out = image_generate_handler(cfg)(json!({
            "prompt": "a cat", "aspect_ratio": "square", "resolution": "2k"
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["provider"], "xai", "{out}");
        assert_eq!(out["modality"], "text", "{out}");
        assert_eq!(out["model"], "grok-imagine-image", "{out}");
        assert_eq!(out["resolution"], "2k", "{out}");
        assert_eq!(out["usage"]["total_tokens"], 9, "{out}");
        assert!(!out.to_string().contains("xai-test-key"), "{out}");
        let captured = fake.captured();
        assert_eq!(captured.len(), 1, "{captured:?}");
        assert_eq!(captured[0].method, "POST");
        assert_eq!(
            captured[0].url,
            "https://api.x.ai.test/v1/images/generations"
        );
        assert_bearer_sent(&captured[0]);
        let body = json_body(&captured[0]).clone();
        assert_eq!(body["model"], "grok-imagine-image");
        assert_eq!(body["prompt"], "a cat");
        assert_eq!(body["aspect_ratio"], "1:1");
        assert_eq!(body["resolution"], "2k");
        assert!(body.get("image").is_none(), "{body}");
        assert!(body.get("images").is_none(), "{body}");
        assert!(
            body.get("storage_options").is_none(),
            "public storage is opt-in (F7b), never sent by default: {body}"
        );

        // Text default resolution is 1k.
        let fake = ScriptedTransport::new(vec![json_resp(
            200,
            json!({"data": [{"b64_json": encode_base64(&png_bytes())}]}),
        )]);
        let cfg = xai_config(fake.clone(), dir.path(), None);
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["resolution"], "1k", "{out}");
        let body = json_body(&fake.captured()[0]).clone();
        assert_eq!(body["resolution"], "1k", "{body}");
        assert_eq!(body["aspect_ratio"], "16:9", "{body}");

        // Single-source edit: `image` object, quality edit model, and
        // no ratio or resolution fields on the wire.
        let fake = ScriptedTransport::new(vec![json_resp(
            200,
            json!({"data": [{"b64_json": encode_base64(&png_bytes())}]}),
        )]);
        let cfg = xai_config(fake.clone(), dir.path(), None);
        let out = image_generate_handler(cfg)(json!({
            "prompt": "add a hat",
            "image_url": "https://images.example.test/round1.png",
            "aspect_ratio": "portrait",
            "resolution": "2k"
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["modality"], "image", "{out}");
        assert_eq!(out["model"], "grok-imagine-image-quality", "{out}");
        assert!(
            out.get("resolution").is_none(),
            "edit keeps no resolution: {out}"
        );
        let captured = fake.captured();
        assert_eq!(captured[0].url, "https://api.x.ai.test/v1/images/edits");
        assert_bearer_sent(&captured[0]);
        let body = json_body(&captured[0]).clone();
        assert_eq!(body["model"], "grok-imagine-image-quality");
        assert_eq!(body["prompt"], "add a hat");
        assert_eq!(
            body["image"],
            json!({"url": "https://images.example.test/round1.png", "type": "image_url"})
        );
        assert!(body.get("images").is_none(), "{body}");
        assert!(body.get("aspect_ratio").is_none(), "{body}");
        assert!(body.get("resolution").is_none(), "{body}");

        // Multi-source edit (primary + 2 references): `images` array.
        let fake = ScriptedTransport::new(vec![json_resp(
            200,
            json!({"data": [{"b64_json": encode_base64(&png_bytes())}]}),
        )]);
        let cfg = xai_config(fake.clone(), dir.path(), None);
        let out = image_generate_handler(cfg)(json!({
            "prompt": "blend these",
            "image_url": "https://images.example.test/one.png",
            "reference_image_urls": [
                "https://images.example.test/two.png",
                "https://images.example.test/three.png"
            ]
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        let body = json_body(&fake.captured()[0]).clone();
        assert!(body.get("image").is_none(), "{body}");
        let images = body["images"].as_array().expect("images array");
        assert_eq!(images.len(), 3, "{body}");
        assert_eq!(
            images[0],
            json!({"url": "https://images.example.test/one.png", "type": "image_url"})
        );
        assert_eq!(
            images[2],
            json!({"url": "https://images.example.test/three.png", "type": "image_url"})
        );

        // A confined local source is inlined as a data URI for editing.
        let local = dir.path().join("source.png");
        std::fs::write(&local, png_bytes()).unwrap();
        let fake = ScriptedTransport::new(vec![json_resp(
            200,
            json!({"data": [{"b64_json": encode_base64(&png_bytes())}]}),
        )]);
        let cfg = xai_config(fake.clone(), dir.path(), None);
        let out = image_generate_handler(cfg)(json!({
            "prompt": "restyle",
            "image_url": local.to_string_lossy()
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        let body = json_body(&fake.captured()[0]).clone();
        let url = body["image"]["url"].as_str().expect("data uri");
        assert!(
            url.starts_with("data:image/png;base64,"),
            "local source inlined under confinement: {url}"
        );
        assert_eq!(body["image"]["type"], "image_url", "{body}");

        // Four sources fail preflight before any file is opened or
        // request sent: one reference is a missing local path, so a
        // too-many verdict proves the count check ran first.
        let fake = ScriptedTransport::new(vec![]);
        let cfg = xai_config(fake.clone(), dir.path(), None);
        let missing = dir.path().join("missing.png");
        let out = image_generate_handler(cfg)(json!({
            "prompt": "too many",
            "image_url": "https://images.example.test/one.png",
            "reference_image_urls": [
                missing.to_string_lossy(),
                "https://images.example.test/three.png",
                "https://images.example.test/four.png"
            ]
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "too_many_references", "{out}");
        assert_eq!(out["provider"], "xai", "{out}");
        assert_eq!(out["model"], "grok-imagine-image-quality", "{out}");
        assert!(
            out["error"]
                .as_str()
                .unwrap_or_default()
                .contains("at most 3 source images"),
            "{out}"
        );
        assert!(
            fake.captured().is_empty(),
            "preflight must not send: {:?}",
            fake.captured()
        );
    }

    #[tokio::test]
    async fn xai_image_ephemeral_url_is_cached() {
        let dir = tempfile::tempdir().unwrap();
        let png = png_bytes();
        let fake = ScriptedTransport::new(vec![
            json_resp(
                200,
                json!({"data": [{"url": "https://imgen.example.test/xai-tmp-ephemeral.png"}]}),
            ),
            bytes_resp(200, png.clone()),
        ]);
        let cfg = xai_config(fake.clone(), dir.path(), None);
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], true, "{out}");
        let image_path = Path::new(out["image"].as_str().expect("image path"));
        assert!(
            image_path.starts_with(dir.path().join("cache")),
            "ephemeral URL must be cached under the profile: {image_path:?}"
        );
        assert_eq!(std::fs::read(image_path).unwrap(), png);
        let captured = fake.captured();
        assert_eq!(captured.len(), 2, "{captured:?}");
        assert_bearer_sent(&captured[0]);
        assert_eq!(captured[1].method, "GET");
        assert_eq!(
            captured[1].url,
            "https://imgen.example.test/xai-tmp-ephemeral.png"
        );
        assert_no_bearer(&captured[1]);
    }

    #[tokio::test]
    async fn xai_image_public_url_preferred_and_file_output_preserved() {
        let dir = tempfile::tempdir().unwrap();
        let png = png_bytes();
        let fake = ScriptedTransport::new(vec![
            json_resp(
                200,
                json!({
                    "data": [{
                        "b64_json": encode_base64(b"SHOULD-NOT-WIN"),
                        "url": "https://imgen.example.test/xai-tmp-other.png",
                        "file_output": {
                            "public_url": "https://storage.example.test/pub/cat.png",
                            "filename": "hermes-xai-image-cat.png",
                            "expires_at": "2030-01-01T00:00:00Z",
                            "public_url_expires_at": "2031-01-01T00:00:00Z",
                            "storage_error": "soft-note"
                        }
                    }],
                    "usage": {"total_tokens": 4}
                }),
            ),
            bytes_resp(200, png.clone()),
        ]);
        let cfg = xai_config(fake.clone(), dir.path(), None);
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(
            out["public_url"], "https://storage.example.test/pub/cat.png",
            "{out}"
        );
        assert_eq!(out["filename"], "hermes-xai-image-cat.png", "{out}");
        assert_eq!(out["expires_at"], "2030-01-01T00:00:00Z", "{out}");
        assert_eq!(
            out["public_url_expires_at"], "2031-01-01T00:00:00Z",
            "{out}"
        );
        assert_eq!(out["storage_error"], "soft-note", "{out}");
        assert_eq!(out["usage"]["total_tokens"], 4, "{out}");
        let image_path = Path::new(out["image"].as_str().expect("image path"));
        assert_eq!(std::fs::read(image_path).unwrap(), png, "{out}");
        let captured = fake.captured();
        assert_eq!(captured.len(), 2, "{captured:?}");
        assert_eq!(
            captured[1].url, "https://storage.example.test/pub/cat.png",
            "public_url wins over b64 and ephemeral url"
        );
        assert_no_bearer(&captured[1]);
    }

    #[tokio::test]
    async fn xai_storage_image_options_reach_wire_when_enabled() {
        let dir = tempfile::tempdir().unwrap();

        // Opted-in config: `storage_options` rides the wire with
        // the configured public-url flag and TTL, filename in the
        // upstream shape, and the first-use notice lands.
        let fake = ScriptedTransport::new(vec![json_resp(
            200,
            json!({"data": [{"b64_json": encode_base64(&png_bytes())}]}),
        )]);
        let mut cfg = xai_config(fake.clone(), dir.path(), None);
        cfg.xai_storage = XaiStorageConfig {
            enabled: true,
            public_url: true,
            expires_after: Some(3600),
        };
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["provider"], "xai", "{out}");
        let captured = fake.captured();
        assert_eq!(captured.len(), 1, "{captured:?}");
        let body = json_body(&captured[0]).clone();
        let opts = &body["storage_options"];
        assert_eq!(opts["public_url"], true, "{body}");
        assert_eq!(opts["expires_after"], 3600, "{body}");
        let filename = opts["filename"].as_str().expect("filename");
        assert!(filename.starts_with("hermes-xai-image-"), "{filename}");
        assert!(filename.ends_with(".png"), "{filename}");
        let notice_text = std::fs::read_to_string(dir.path().join(".xai-storage-notice"))
            .expect("first-use notice written");
        assert!(notice_text.contains("image_gen"), "{notice_text}");
        assert!(notice_text.contains("public URL"), "{notice_text}");
        assert!(notice_text.contains("billed"), "{notice_text}");

        // Default config: nothing sent and no notice (privacy
        // default stays disabled until explicitly opted in).
        let bare = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![json_resp(
            200,
            json!({"data": [{"b64_json": encode_base64(&png_bytes())}]}),
        )]);
        let cfg = xai_config(fake.clone(), bare.path(), None);
        assert_eq!(cfg.xai_storage, XaiStorageConfig::default());
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], true, "{out}");
        let body = json_body(&fake.captured()[0]).clone();
        assert!(
            body.get("storage_options").is_none(),
            "public storage is opt-in, never sent by default: {body}"
        );
        assert!(
            !bare.path().join(".xai-storage-notice").exists(),
            "no first-use notice without opt-in"
        );
    }
}
