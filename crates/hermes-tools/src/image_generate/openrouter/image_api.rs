//! OpenRouter Dedicated Images API surface (08-F3b; upstream Python
//! `plugins/image_gen/openrouter` `_select_surface`,
//! `_fetch_image_api_catalog`, `_IMAGE_API_MODELS`,
//! `_build_image_api_payload`, `_generate_via_image_api`).
//!
//! Routing: an explicit `surface` knob (`images`/`chat`) wins; the
//! two chat-only defaults stay on chat unless forced; curated Images
//! API models route to `POST /images/generations` offline; unknown
//! ids qualify through the credential-scoped `GET /images/models`
//! catalog cache (900s). Per-model knob enums and input/count caps
//! mirror the upstream table; unsupported knobs are dropped or
//! clamped with notes, never silently sent.

use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use hermes_media::MediaError;
use hermes_media::image_gen::{ImageGenResult, ImageOutput, decode_b64};
use hermes_media::media_files::{GENERATED_IMAGE_KIND, save_bytes};
use hermes_media::transport::{HttpBody, HttpRequest, auth_header, join_url};
use serde_json::{Map, Value, json};

use super::{
    DISPLAY_NAME, MAX_RESPONSE_BYTES, OpenRouterFailure, OpenRouterOutcome, PROVIDER_ID,
    REQUEST_TIMEOUT, billed_usage, to_image_url_part,
};
use crate::image_generate::{
    DownloadOutcome, IMAGE_DOWNLOAD_TIMEOUT, ImageGenToolConfig, download_best_effort,
    ensure_dir_confined, safe_prefix,
};

/// `/images/models` cache TTL (upstream `_CATALOG_TTL_SECONDS`).
const CATALOG_TTL: Duration = Duration::from_secs(900);
/// Catalog probe budget (upstream connect/read pair, totalled).
const CATALOG_TIMEOUT: Duration = Duration::from_secs(30);
/// HTTP statuses worth retrying on the next chain model (upstream
/// `_IMAGE_API_FALLBACK_STATUSES`); 404 is handled separately.
const FALLBACK_STATUSES: [u16; 10] = [402, 404, 408, 409, 425, 429, 500, 502, 503, 504];

const GEMINI_RATIOS: &[&str] = &[
    "1:1", "1:4", "1:8", "2:3", "3:2", "3:4", "4:1", "4:3", "4:5", "5:4", "8:1", "9:16", "16:9",
    "21:9",
];
const MAI_RATIOS: &[&str] = &["1:1", "4:3", "3:4", "16:9", "9:16", "3:2", "2:3", "auto"];
const KREA_RATIOS: &[&str] = &["1:1", "4:3", "3:2", "16:9", "4:5", "2:3", "9:16"];
const OPENAI_QUALITY: &[&str] = &["auto", "low", "medium", "high"];
/// Union of exact ratios across all models (upstream
/// `_ENDPOINT_ASPECT_RATIOS`); sanity for unknown-enum models.
const ENDPOINT_ASPECT_RATIOS: &[&str] = &[
    "1:1", "1:2", "1:4", "1:8", "2:1", "2:3", "3:2", "3:4", "4:1", "4:3", "4:5", "5:4", "8:1",
    "9:16", "16:9", "9:19.5", "19.5:9", "9:20", "20:9", "9:21", "21:9", "auto",
];

/// Per-model knob declarations (upstream `_IMAGE_API_MODELS` entries;
/// unspecified knobs default to "not supported").
struct ModelMeta {
    aspect_ratios: &'static [&'static str],
    resolutions: &'static [&'static str],
    quality: &'static [&'static str],
    background: &'static [&'static str],
    output_format: &'static [&'static str],
    compression: bool,
    seed: bool,
    max_n: usize,
    max_refs: usize,
}

const NO_ENUM: &[&str] = &[];

/// Curated Images API models (upstream `_IMAGE_API_MODELS`).
fn known_meta(model_id: &str) -> Option<ModelMeta> {
    let meta = match model_id {
        "google/gemini-3.1-flash-lite-image" => ModelMeta {
            aspect_ratios: GEMINI_RATIOS,
            resolutions: &["1K"],
            quality: NO_ENUM,
            background: NO_ENUM,
            output_format: NO_ENUM,
            compression: false,
            seed: false,
            max_n: 1,
            max_refs: 14,
        },
        "google/gemini-3.1-flash-image" => ModelMeta {
            aspect_ratios: GEMINI_RATIOS,
            resolutions: &["512", "1K", "2K", "4K"],
            quality: NO_ENUM,
            background: NO_ENUM,
            output_format: NO_ENUM,
            compression: false,
            seed: false,
            max_n: 1,
            max_refs: 14,
        },
        "openai/gpt-image-2" => ModelMeta {
            aspect_ratios: &[
                "1:1", "3:2", "2:3", "4:3", "3:4", "16:9", "9:16", "21:9", "auto",
            ],
            resolutions: NO_ENUM,
            quality: OPENAI_QUALITY,
            background: &["auto", "opaque"],
            output_format: NO_ENUM,
            compression: true,
            seed: false,
            max_n: 10,
            max_refs: 16,
        },
        "openai/gpt-image-1-mini" => ModelMeta {
            aspect_ratios: &["1:1", "3:2", "2:3", "auto"],
            resolutions: NO_ENUM,
            quality: OPENAI_QUALITY,
            background: &["auto", "transparent", "opaque"],
            output_format: NO_ENUM,
            compression: true,
            seed: false,
            max_n: 10,
            max_refs: 16,
        },
        "microsoft/mai-image-2.5" | "microsoft/mai-image-2.5-pro" => ModelMeta {
            aspect_ratios: MAI_RATIOS,
            resolutions: NO_ENUM,
            quality: NO_ENUM,
            background: NO_ENUM,
            output_format: NO_ENUM,
            compression: false,
            seed: false,
            max_n: 1,
            max_refs: 1,
        },
        "x-ai/grok-imagine-image-2.0" => ModelMeta {
            aspect_ratios: &[
                "1:1", "3:4", "4:3", "9:16", "16:9", "2:3", "3:2", "9:19.5", "19.5:9", "9:20",
                "20:9", "1:2", "2:1", "auto",
            ],
            resolutions: &["1K", "2K"],
            quality: &["low", "medium"],
            background: NO_ENUM,
            output_format: NO_ENUM,
            compression: false,
            seed: false,
            max_n: 1,
            max_refs: 3,
        },
        "krea/krea-2-medium" | "krea/krea-2-medium-turbo" => ModelMeta {
            aspect_ratios: KREA_RATIOS,
            resolutions: &["1K"],
            quality: NO_ENUM,
            background: NO_ENUM,
            output_format: NO_ENUM,
            compression: false,
            seed: true,
            max_n: 1,
            max_refs: 1,
        },
        "qwen/qwen-image-3-pro" => ModelMeta {
            aspect_ratios: &[
                "1:1", "1:2", "1:4", "2:1", "2:3", "3:2", "3:4", "4:1", "4:3", "4:5", "5:4",
                "9:16", "16:9",
            ],
            resolutions: &["1K", "2K"],
            quality: NO_ENUM,
            background: NO_ENUM,
            output_format: NO_ENUM,
            compression: false,
            seed: true,
            max_n: 6,
            max_refs: 4,
        },
        _ => return None,
    };
    Some(meta)
}

/// Catalog metadata for `model_id`, or the permissive unknown-model
/// defaults (upstream `_UNKNOWN_IMAGE_API_MODEL`): no knob enums are
/// inferred for an unverified model.
fn image_api_model_meta(model_id: &str) -> ModelMeta {
    known_meta(model_id).unwrap_or(ModelMeta {
        aspect_ratios: NO_ENUM,
        resolutions: NO_ENUM,
        quality: NO_ENUM,
        background: NO_ENUM,
        output_format: NO_ENUM,
        compression: false,
        seed: false,
        max_n: 1,
        max_refs: 16,
    })
}

/// Wire surface for one chain model (upstream `_select_surface`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Surface {
    Images,
    Chat,
}

/// Explicit Images API knobs carried from tool arguments (upstream
/// call kwargs). Raw JSON values; coercion mirrors `_coerce_int` and
/// the enum string check. The env/scoped-config tier upstream reads
/// is resolved by the registering layer in this port, so only the
/// explicit tier is carried here.
pub(crate) struct ImageApiKnobs {
    pub(crate) surface: Option<Value>,
    pub(crate) aspect_ratio_exact: Option<Value>,
    pub(crate) resolution: Option<Value>,
    pub(crate) quality: Option<Value>,
    pub(crate) background: Option<Value>,
    pub(crate) output_format: Option<Value>,
    pub(crate) output_compression: Option<Value>,
    pub(crate) seed: Option<Value>,
    pub(crate) n: Option<Value>,
}

/// Credential fingerprint for the catalog cache key (upstream
/// `fingerprint_secret_value`): SipHash-1-3 (std `DefaultHasher`
/// with fixed keys, deterministic across processes) over the key,
/// hexed. The raw key is never stored in the cache key.
fn credential_fingerprint(api_key: &str) -> String {
    use std::hash::{Hash, Hasher};

    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    api_key.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

/// `(base URL, credential fingerprint) -> (fetched_at, model ids)`;
/// empty sets are cached too (upstream `_CATALOG_CACHE`).
type CatalogCache = Mutex<HashMap<(String, String), (Instant, HashSet<String>)>>;

fn catalog_cache() -> &'static CatalogCache {
    static CACHE: OnceLock<CatalogCache> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Model ids from `GET {base}/images/models`, cached per (base URL,
/// credential) for 900s. Any failure caches an empty set -> chat.
async fn fetch_image_api_catalog(
    config: &ImageGenToolConfig,
    base: &str,
    api_key: Option<&str>,
) -> HashSet<String> {
    let cache_key = (
        base.to_string(),
        credential_fingerprint(api_key.unwrap_or_default()),
    );
    {
        let guard = catalog_cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some((fetched_at, ids)) = guard.get(&cache_key)
            && fetched_at.elapsed() < CATALOG_TTL
        {
            return ids.clone();
        }
    }
    let mut ids: HashSet<String> = HashSet::new();
    let owned_key = api_key.map(str::to_string);
    let req = HttpRequest {
        method: "GET".into(),
        url: join_url(base, "/images/models"),
        headers: auth_header(&owned_key),
        body: HttpBody::Empty,
    };
    let probed = tokio::time::timeout(
        CATALOG_TIMEOUT,
        config.transport.execute_limited(&req, MAX_RESPONSE_BYTES),
    )
    .await;
    if let Ok(Ok(resp)) = probed
        && (200..300).contains(&resp.status)
        && let Ok(value) = serde_json::from_slice::<Value>(&resp.body)
        && let Some(data) = value.get("data").and_then(Value::as_array)
    {
        for entry in data {
            if let Some(id) = entry
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|id| !id.is_empty())
            {
                ids.insert(id.to_string());
            }
        }
    }
    let resolved = ids.clone();
    catalog_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(cache_key, (Instant::now(), resolved));
    ids
}

/// `"images"` or `"chat"`: a forced surface wins; the two chat-only
/// defaults stay on chat unless forced; curated ids are offline;
/// unknown ids consult the cached live catalog.
pub(super) async fn select_surface(
    config: &ImageGenToolConfig,
    model_id: &str,
    base: &str,
    api_key: Option<&str>,
    forced: Option<&Value>,
) -> Surface {
    if model_id.trim().is_empty() {
        return Surface::Chat;
    }
    if let Some(Value::String(raw)) = forced {
        let lowered = raw.trim().to_ascii_lowercase();
        if lowered == "images" {
            return Surface::Images;
        }
        if lowered == "chat" {
            return Surface::Chat;
        }
    }
    if model_id == super::DEFAULT_MODEL || model_id == super::FALLBACK_MODEL {
        return Surface::Chat;
    }
    if known_meta(model_id).is_some() {
        return Surface::Images;
    }
    if fetch_image_api_catalog(config, base, api_key)
        .await
        .contains(model_id)
    {
        return Surface::Images;
    }
    Surface::Chat
}

/// Semantic ratio -> exact-ratio preference order (upstream
/// `_ASPECT_PREFERENCES`).
fn aspect_preferences(semantic: &str) -> &'static [&'static str] {
    match semantic {
        "landscape" => &[
            "16:9", "3:2", "4:3", "5:4", "21:9", "2:1", "19.5:9", "20:9", "4:1", "8:1",
        ],
        "portrait" => &[
            "9:16", "2:3", "3:4", "4:5", "9:21", "1:2", "9:19.5", "9:20", "1:4", "1:8",
        ],
        _ => &["1:1"],
    }
}

/// Trimmed nonblank string knob (upstream blank = unset).
fn knob_string(raw: Option<&Value>) -> Option<String> {
    match raw {
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
        _ => None,
    }
}

/// Best-effort int (upstream `_coerce_int`): bools are not ints,
/// floats truncate, numeric strings parse, anything else is `None`.
fn coerce_int(raw: Option<&Value>) -> Option<i64> {
    match raw {
        Some(Value::Number(n)) => n
            .as_i64()
            .or_else(|| n.as_f64().filter(|f| f.is_finite()).map(|f| f as i64)),
        Some(Value::String(s)) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

/// Exact `aspect_ratio` or `None` to omit (upstream
/// `_pick_exact_aspect_ratio`).
fn pick_exact_aspect_ratio(
    semantic: &str,
    meta: &ModelMeta,
    forced: Option<String>,
    notes: &mut Vec<String>,
) -> Option<String> {
    let supported = meta.aspect_ratios;
    if let Some(value) = forced {
        if (!supported.is_empty() && supported.contains(&value.as_str()))
            || (supported.is_empty() && ENDPOINT_ASPECT_RATIOS.contains(&value.as_str()))
        {
            return Some(value);
        }
        notes.push(format!(
            "requested aspect_ratio '{value}' is unsupported by this model; \
             used the '{semantic}' mapping instead"
        ));
    }
    if supported.is_empty() {
        notes.push(format!(
            "model is not in this backend's catalog, so its aspect_ratio enum is \
             unknown; the field was omitted and '{semantic}' was not applied"
        ));
        return None;
    }
    for candidate in aspect_preferences(semantic) {
        if supported.contains(candidate) {
            return Some((*candidate).to_string());
        }
    }
    if supported.contains(&"auto") {
        return Some("auto".to_string());
    }
    supported.first().map(|s| (*s).to_string())
}

/// Resolve an enum knob, dropping it when this model doesn't accept
/// it (upstream `_image_api_enum`).
fn resolve_enum(
    name: &str,
    raw: Option<&Value>,
    allowed: &[&str],
    notes: &mut Vec<String>,
) -> Option<String> {
    let value = knob_string(raw)?;
    if allowed.is_empty() {
        notes.push(format!("'{name}' is not supported by this model; dropped"));
        return None;
    }
    if !allowed.contains(&value.as_str()) {
        notes.push(format!(
            "'{name}={value}' is not valid for this model (accepts {}); dropped",
            allowed.join(", ")
        ));
        return None;
    }
    Some(value)
}

struct BuiltPayload {
    payload: Map<String, Value>,
    notes: Vec<String>,
}

/// `/images/generations` body (upstream `_build_image_api_payload`):
/// every knob filtered against what the model declares.
fn build_payload(
    model_id: &str,
    prompt: &str,
    semantic_aspect: &str,
    references: &[String],
    knobs: &ImageApiKnobs,
) -> BuiltPayload {
    let meta = image_api_model_meta(model_id);
    let mut notes: Vec<String> = Vec::new();
    let mut payload = Map::new();
    payload.insert("model".into(), json!(model_id));
    payload.insert("prompt".into(), json!(prompt));

    let forced_ratio = knob_string(knobs.aspect_ratio_exact.as_ref());
    if let Some(ratio) = pick_exact_aspect_ratio(semantic_aspect, &meta, forced_ratio, &mut notes) {
        payload.insert("aspect_ratio".into(), json!(ratio));
    }
    // Enum knobs in upstream `_IMAGE_API_ENUMS` order.
    for (name, raw, allowed) in [
        ("resolution", &knobs.resolution, meta.resolutions),
        ("quality", &knobs.quality, meta.quality),
        ("background", &knobs.background, meta.background),
        ("output_format", &knobs.output_format, meta.output_format),
    ] {
        if let Some(value) = resolve_enum(name, raw.as_ref(), allowed, &mut notes) {
            payload.insert(name.into(), json!(value));
        }
    }
    // Integer knobs in upstream `_IMAGE_API_INTS` order.
    if let Some(value) = coerce_int(knobs.output_compression.as_ref()) {
        if meta.compression {
            payload.insert("output_compression".into(), json!(value.clamp(0, 100)));
        } else {
            notes.push("'output_compression' is not supported by this model; dropped".into());
        }
    }
    if let Some(value) = coerce_int(knobs.seed.as_ref()) {
        if meta.seed {
            payload.insert("seed".into(), json!(value));
        } else {
            notes.push("'seed' is not supported by this model; dropped".into());
        }
    }
    if let Some(count) = coerce_int(knobs.n.as_ref())
        && count > 1
    {
        let max_n = i64::try_from(meta.max_n).unwrap_or(1);
        if count > max_n {
            notes.push(format!(
                "'n={count}' exceeds this model's cap of {max_n}; clamped"
            ));
        }
        payload.insert("n".into(), json!(count.clamp(1, max_n)));
    }
    let usable: Vec<&String> = references.iter().take(meta.max_refs).collect();
    if references.len() > usable.len() {
        notes.push(format!(
            "{} reference image(s) supplied but this model accepts {}; extras dropped",
            references.len(),
            meta.max_refs
        ));
    }
    if !usable.is_empty() {
        payload.insert(
            "input_references".into(),
            Value::Array(
                usable
                    .iter()
                    .map(|url| json!({"type": "image_url", "image_url": {"url": url.as_str()}}))
                    .collect(),
            ),
        );
    }
    BuiltPayload { payload, notes }
}

fn take_chars(text: &str, cap: usize) -> String {
    text.chars().take(cap).collect()
}

/// One-line error from an Images API error body (upstream
/// `_extract_image_api_error`): `{"error":{"message"}}` (routing/
/// auth) or the ZodError shape (validation). Vendor text is
/// flattened and bounded before it reaches an error detail.
fn extract_image_api_error(body: &[u8]) -> String {
    super::super::krea::clean_error_text(&extract_image_api_error_raw(body))
}

fn extract_image_api_error_raw(body: &[u8]) -> String {
    let Ok(value) = serde_json::from_slice::<Value>(body) else {
        return take_chars(&String::from_utf8_lossy(body), 300);
    };
    let Some(error) = value.get("error") else {
        if value.is_null() {
            return String::new();
        }
        return take_chars(&value.to_string(), 300);
    };
    if let Some(text) = error.as_str() {
        return text.trim().to_string();
    }
    let Some(error_obj) = error.as_object() else {
        return take_chars(&error.to_string(), 300);
    };
    let message = error_obj.get("message").and_then(Value::as_str);
    if error_obj.get("name").and_then(Value::as_str) == Some("ZodError")
        && let Some(message) = message
    {
        if let Ok(Value::Array(issues)) = serde_json::from_str::<Value>(message) {
            let parts: Vec<String> = issues
                .iter()
                .filter_map(|issue| issue.as_object())
                .map(|issue| {
                    let path = issue
                        .get("path")
                        .and_then(Value::as_array)
                        .map(|parts| {
                            parts
                                .iter()
                                .map(|p| p.as_str().map_or_else(|| p.to_string(), str::to_string))
                                .collect::<Vec<_>>()
                                .join(".")
                        })
                        .filter(|p| !p.is_empty())
                        .unwrap_or_else(|| "request".to_string());
                    let detail = issue
                        .get("message")
                        .and_then(Value::as_str)
                        .filter(|m| !m.is_empty())
                        .unwrap_or("invalid");
                    format!("{path}: {detail}")
                })
                .collect();
            if !parts.is_empty() {
                return take_chars(&parts.join("; "), 400);
            }
        }
        return take_chars(message, 300);
    }
    if let Some(message) = message {
        return take_chars(message, 300);
    }
    take_chars(&error.to_string(), 300)
}

/// File extension for a `b64_json` entry's media type (upstream
/// `_extension_for` / `_MEDIA_TYPE_EXTENSIONS`).
fn extension_for_media_type(media_type: Option<&Value>) -> &'static str {
    let Some(media_type) = media_type.and_then(Value::as_str) else {
        return "png";
    };
    match media_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "image/png" => "png",
        "image/jpeg" | "image/jpg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        "image/svg+xml" => "svg",
        _ => "png",
    }
}

struct SavedCandidate {
    output: ImageOutput,
    extension: &'static str,
}

/// Cache one accepted extra entry (entries past the first) and
/// return its path or bare URL (upstream `_save_image_api_entry`:
/// b64 always cached; URL best-effort). Guard-refused URLs fail
/// closed exactly like the primary delivery path.
// Consumed immediately by the attempt caller (see the allow
// on generate_openrouter in openrouter.rs).
#[allow(clippy::result_large_err)]
async fn save_extra(
    config: &ImageGenToolConfig,
    model_id: &str,
    candidate: &SavedCandidate,
    usage: &Option<Value>,
) -> Result<String, OpenRouterFailure> {
    let dir = config.cache_dir.join(GENERATED_IMAGE_KIND);
    let prefix = safe_prefix(PROVIDER_ID, model_id, "image");
    match &candidate.output {
        ImageOutput::Bytes(bytes) => {
            if let Err(message) = ensure_dir_confined(&config.profile_home, &dir).await {
                return Err(OpenRouterFailure::new(
                    format!("Could not save generated image: {message}"),
                    "io_error",
                    model_id,
                    false,
                )
                .with_usage(usage.clone()));
            }
            match save_bytes(&dir, &prefix, candidate.extension, bytes) {
                Ok(path) => Ok(path.to_string_lossy().into_owned()),
                Err(error) => {
                    let (_, msg) = super::super::map_media_error(&error);
                    Err(OpenRouterFailure::new(
                        format!("Could not save generated image: {msg}"),
                        "io_error",
                        model_id,
                        false,
                    )
                    .with_usage(usage.clone()))
                }
            }
        }
        ImageOutput::Url(url) => {
            let downloaded = download_best_effort(
                config.transport.as_ref(),
                url,
                hermes_media::image_gen::IMAGE_DOWNLOAD_MAX_BYTES,
                IMAGE_DOWNLOAD_TIMEOUT,
                "image",
                config.dns_resolver.as_deref(),
            )
            .await;
            match downloaded {
                DownloadOutcome::Delivered(bytes, ext) => {
                    if ensure_dir_confined(&config.profile_home, &dir)
                        .await
                        .is_err()
                    {
                        return Ok(url.clone());
                    }
                    match save_bytes(&dir, &prefix, &ext, &bytes) {
                        Ok(path) => Ok(path.to_string_lossy().into_owned()),
                        Err(_) => Ok(url.clone()),
                    }
                }
                DownloadOutcome::FetchFailed(_) => Ok(url.clone()),
                DownloadOutcome::GuardRefused(reason) => Err(OpenRouterFailure::new(
                    format!(
                        "generated image delivery URL refused by SSRF guard ({reason}); \
                         refusing to return the unvalidated URL"
                    ),
                    "guard_refused",
                    model_id,
                    false,
                )
                .with_usage(usage.clone())),
            }
        }
    }
}

/// Success `extra` for an Images API result (upstream
/// `_image_api_extra`): knobs sent, extra images, usage cost.
fn image_api_extra(
    payload: &Map<String, Value>,
    additional: Vec<String>,
    usable_refs: &[String],
    notes: &[String],
    usage: &Value,
) -> Value {
    let mut extra = Map::new();
    extra.insert("endpoint".into(), json!("images/generations"));
    extra.insert(
        "exact_aspect_ratio".into(),
        payload.get("aspect_ratio").cloned().unwrap_or(Value::Null),
    );
    for key in [
        "resolution",
        "quality",
        "background",
        "output_format",
        "seed",
        "n",
    ] {
        if let Some(value) = payload.get(key) {
            extra.insert(key.to_string(), value.clone());
        }
    }
    if !additional.is_empty() {
        extra.insert(
            "additional_images".into(),
            Value::Array(additional.into_iter().map(Value::String).collect()),
        );
    }
    if !usable_refs.is_empty() {
        let sent = payload
            .get("input_references")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        extra.insert("reference_images_used".into(), json!(sent));
    }
    if !notes.is_empty() {
        extra.insert(
            "notes".into(),
            Value::Array(notes.iter().cloned().map(Value::String).collect()),
        );
    }
    if let Some(cost) = usage.get("cost").and_then(Value::as_f64) {
        extra.insert("cost_usd".into(), json!(cost));
    }
    if let Some(tokens) = usage.get("total_tokens").and_then(Value::as_i64) {
        extra.insert("total_tokens".into(), json!(tokens));
    }
    Value::Object(extra)
}

/// Arguments of one Images API attempt.
pub(super) struct ImageAttempt<'a> {
    pub(super) config: &'a ImageGenToolConfig,
    pub(super) base: &'a str,
    pub(super) headers: &'a [(String, String)],
    pub(super) model_id: &'a str,
    pub(super) prompt: &'a str,
    pub(super) semantic_aspect: &'a str,
    pub(super) references: &'a [String],
    pub(super) knobs: &'a ImageApiKnobs,
}

/// One `POST /images/generations` attempt (upstream
/// `_generate_via_image_api`); retryable classifications mirror
/// `_IMAGE_API_FALLBACK_STATUSES` plus timeout and empty-data.
// Consumed immediately by generate_openrouter (see its allow
// in openrouter.rs).
#[allow(clippy::result_large_err)]
pub(super) async fn attempt_image_model(
    attempt: ImageAttempt<'_>,
) -> Result<OpenRouterOutcome, OpenRouterFailure> {
    let ImageAttempt {
        config,
        base,
        headers,
        model_id,
        prompt,
        semantic_aspect,
        references,
        knobs,
    } = attempt;
    let fail = |message: String, error_type: &'static str, retryable: bool| {
        OpenRouterFailure::new(message, error_type, model_id, retryable)
    };
    let mut usable_refs: Vec<String> = Vec::new();
    let mut unreadable: Vec<String> = Vec::new();
    for reference in references {
        match to_image_url_part(reference) {
            Some(part) => usable_refs.push(part),
            None => unreadable.push(reference.clone()),
        }
    }
    if !unreadable.is_empty() && usable_refs.is_empty() {
        return Err(fail(
            format!(
                "Could not read the reference image(s) requested for editing: {}. \
                 Refusing to silently fall back to text-to-image.",
                unreadable.join(", ")
            ),
            "io_error",
            false,
        ));
    }
    let mut built = build_payload(model_id, prompt, semantic_aspect, &usable_refs, knobs);
    if !unreadable.is_empty() {
        built.notes.insert(
            0,
            format!(
                "dropped unreadable reference image(s): {}",
                unreadable.join(", ")
            ),
        );
    }
    let http_req = HttpRequest {
        method: "POST".into(),
        url: join_url(base, "/images/generations"),
        headers: headers.to_vec(),
        body: HttpBody::Json(Value::Object(built.payload.clone())),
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
            let (error_type, message) = super::super::map_media_error(&error);
            return Err(fail(message, error_type, false));
        }
        Err(_) => {
            return Err(fail(
                format!(
                    "{DISPLAY_NAME} image generation timed out ({}s)",
                    REQUEST_TIMEOUT.as_secs()
                ),
                "timeout",
                true,
            ));
        }
    };
    if !(200..300).contains(&resp.status) {
        let extracted = extract_image_api_error(&resp.body);
        let message = if extracted.trim().is_empty() {
            MediaError::HttpStatus {
                provider: PROVIDER_ID.to_string(),
                status: resp.status,
            }
            .to_string()
        } else {
            extracted
        };
        if matches!(resp.status, 401 | 403) {
            return Err(fail(
                format!(
                    "{DISPLAY_NAME} rejected the API key ({}): {message}",
                    resp.status
                ),
                "auth_error",
                false,
            ));
        }
        if resp.status == 404 {
            return Err(fail(
                format!(
                    "Model '{model_id}' does not exist on the OpenRouter Image API \
                     (its catalog is separate from chat-completions — check \
                     GET {base}/images/models)."
                ),
                "model_access",
                true,
            ));
        }
        let retryable = FALLBACK_STATUSES.contains(&resp.status);
        return Err(fail(
            format!(
                "{DISPLAY_NAME} image generation failed ({}): {message}",
                resp.status
            ),
            "api_error",
            retryable,
        ));
    }
    let value: Value = match serde_json::from_slice(&resp.body) {
        Ok(value) => value,
        Err(error) => {
            let message =
                MediaError::invalid_response(PROVIDER_ID, format!("not JSON: {error}")).to_string();
            return Err(fail(message, "invalid_response", false));
        }
    };
    // Billed on HTTP 200 whether or not an image came back/saved.
    let usage = billed_usage(&value);
    let empty_usage = Value::Object(Map::new());
    let usage_ref = usage.as_ref().unwrap_or(&empty_usage);
    let entries: Vec<&Value> = value
        .get("data")
        .and_then(Value::as_array)
        .map(|data| data.iter().filter(|entry| entry.is_object()).collect())
        .unwrap_or_default();
    if entries.is_empty() {
        return Err(fail(
            format!("{DISPLAY_NAME} returned no image data for '{model_id}'."),
            "empty_response",
            true,
        )
        .with_usage(usage));
    }
    let mut candidates: Vec<SavedCandidate> = Vec::new();
    for entry in &entries {
        if let Some(b64) = entry
            .get("b64_json")
            .and_then(Value::as_str)
            .filter(|b64| !b64.trim().is_empty())
        {
            match decode_b64(PROVIDER_ID, b64) {
                Ok(bytes) => candidates.push(SavedCandidate {
                    output: ImageOutput::Bytes(bytes),
                    extension: extension_for_media_type(entry.get("media_type")),
                }),
                Err(error) => {
                    return Err(fail(
                        format!("Could not save generated image: {error}"),
                        "io_error",
                        false,
                    )
                    .with_usage(usage));
                }
            }
        } else if let Some(url) = entry
            .get("url")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|url| !url.is_empty())
        {
            candidates.push(SavedCandidate {
                output: ImageOutput::Url(url.to_string()),
                extension: "png",
            });
        }
    }
    if candidates.is_empty() {
        return Err(fail(
            format!("{DISPLAY_NAME} response carried neither b64_json nor url."),
            "empty_response",
            false,
        )
        .with_usage(usage));
    }
    let mut additional: Vec<String> = Vec::new();
    for extra in &candidates[1..] {
        additional.push(save_extra(config, model_id, extra, &usage).await?);
    }
    let first = candidates.into_iter().next().expect("nonempty candidates");
    let extra = image_api_extra(
        &built.payload,
        additional,
        &usable_refs,
        &built.notes,
        usage_ref,
    );
    Ok(OpenRouterOutcome {
        result: ImageGenResult {
            image: first.output,
            model: model_id.to_string(),
            provider: PROVIDER_ID.to_string(),
            aspect_ratio: semantic_aspect.to_string(),
            upscaled: false,
            revised_prompt: None,
            size: None,
            quality: None,
        },
        usage,
        extra: Some(extra),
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
    use crate::image_generate::{
        ImageGenToolConfig, ProviderEndpoint, encode_base64, image_generate_handler,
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

    fn png_bytes(tag: &str) -> Vec<u8> {
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.extend_from_slice(tag.as_bytes());
        bytes
    }

    fn public_resolver() -> Arc<crate::url_guard::DnsResolver> {
        Arc::new(|_host: String| {
            Box::pin(async move { Ok(vec!["93.184.216.34".parse().unwrap()]) })
        })
    }

    fn config(
        transport: Arc<ScriptedTransport>,
        profile: &Path,
        base_url: &str,
        api_key: &str,
        model: Option<&str>,
    ) -> ImageGenToolConfig {
        let mut providers = HashMap::new();
        providers.insert(
            "openrouter".to_string(),
            ProviderEndpoint {
                api_key: Some(api_key.into()),
                base_url: base_url.into(),
                model: model.map(str::to_string),
            },
        );
        ImageGenToolConfig {
            providers,
            default_provider: Some("openrouter".into()),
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

    fn b64_entry(bytes: &[u8]) -> Value {
        json!({
            "b64_json": encode_base64(bytes),
            "media_type": "image/png",
        })
    }

    fn images_resp(entries: Vec<Value>, usage: Value) -> HttpResponse {
        json_resp(200, json!({"data": entries, "usage": usage}))
    }

    fn chat_resp(url: &str) -> HttpResponse {
        json_resp(
            200,
            json!({
                "choices": [{"message": {"images": [{"image_url": {"url": url}}]}}],
                "usage": {"total_tokens": 7},
            }),
        )
    }

    fn notes_text(out: &Value) -> String {
        out["notes"]
            .as_array()
            .map(|notes| {
                notes
                    .iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default()
    }

    #[tokio::test]
    async fn openrouter_images_surface_route_and_knob_caps() {
        // Known Images API model: knob filtering/clamping per its table.
        let dir = tempfile::tempdir().unwrap();
        let out_bytes = png_bytes("KNOBOUT");
        let fake = ScriptedTransport::new(vec![images_resp(
            vec![b64_entry(&out_bytes)],
            json!({"cost": 0.04, "total_tokens": 12}),
        )]);
        let cfg = config(
            fake.clone(),
            dir.path(),
            "https://openrouter.test/api/v1",
            "or-test-key",
            Some("openai/gpt-image-2"),
        );
        let out = image_generate_handler(cfg)(json!({
            "prompt": "a cat",
            "aspect_ratio": "landscape",
            "aspect_ratio_exact": "4:1",
            "quality": "high",
            "background": "transparent",
            "output_format": "png",
            "output_compression": 120,
            "seed": 42,
            "num_images": 99,
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["model"], "openai/gpt-image-2", "{out}");
        assert_eq!(out["endpoint"], "images/generations", "{out}");
        assert_eq!(out["exact_aspect_ratio"], "16:9", "{out}");
        assert_eq!(out["cost_usd"], 0.04, "{out}");
        assert_eq!(out["total_tokens"], 12, "{out}");
        let image_path = Path::new(out["image"].as_str().expect("image path"));
        assert_eq!(std::fs::read(image_path).unwrap(), out_bytes);
        let notes = notes_text(&out);
        assert!(
            notes.contains(
                "requested aspect_ratio '4:1' is unsupported by this model; \
                 used the 'landscape' mapping instead"
            ),
            "notes: {notes}"
        );
        assert!(
            notes.contains(
                "'background=transparent' is not valid for this model (accepts auto, opaque); dropped"
            ),
            "notes: {notes}"
        );
        assert!(
            notes.contains("'output_format' is not supported by this model; dropped"),
            "notes: {notes}"
        );
        assert!(
            notes.contains("'seed' is not supported by this model; dropped"),
            "notes: {notes}"
        );
        assert!(
            notes.contains("'n=99' exceeds this model's cap of 10; clamped"),
            "notes: {notes}"
        );

        let captured = fake.captured();
        assert_eq!(captured.len(), 1, "{captured:?}");
        let req = &captured[0];
        assert_eq!(req.method, "POST");
        assert_eq!(req.url, "https://openrouter.test/api/v1/images/generations");
        match &req.body {
            HttpBody::Json(body) => {
                assert_eq!(body["model"], "openai/gpt-image-2");
                assert_eq!(body["prompt"], "a cat");
                assert_eq!(body["aspect_ratio"], "16:9");
                assert_eq!(body["quality"], "high");
                assert_eq!(body["output_compression"], 100);
                assert_eq!(body["n"], 10);
                for dropped in ["background", "output_format", "seed", "resolution"] {
                    assert!(
                        body.get(dropped).is_none(),
                        "{dropped} must be dropped: {body}"
                    );
                }
            }
            other => panic!("expected JSON body, got {other:?}"),
        }

        // Chat-only default stays on chat without a force; forcing
        // `images` routes it there with the unknown-model meta.
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![chat_resp("https://cdn.example.test/chatonly.png")]);
        let cfg = config(
            fake.clone(),
            dir.path(),
            "https://openrouter.test/api/v1",
            "or-test-key",
            Some("google/gemini-3-pro-image"),
        );
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], true, "{out}");
        let captured = fake.captured();
        assert_eq!(
            captured[0].url, "https://openrouter.test/api/v1/chat/completions",
            "chat-only model must stay on chat: {captured:?}"
        );

        let dir = tempfile::tempdir().unwrap();
        let forced_bytes = png_bytes("FORCEDOUT");
        let fake =
            ScriptedTransport::new(vec![images_resp(vec![b64_entry(&forced_bytes)], json!({}))]);
        let cfg = config(
            fake.clone(),
            dir.path(),
            "https://openrouter.test/api/v1",
            "or-test-key",
            Some("google/gemini-3-pro-image"),
        );
        let out = image_generate_handler(cfg)(json!({
            "prompt": "a cat",
            "surface": "images",
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["endpoint"], "images/generations", "{out}");
        assert_eq!(out["exact_aspect_ratio"], Value::Null, "{out}");
        let captured = fake.captured();
        assert_eq!(captured.len(), 1, "{captured:?}");
        assert_eq!(
            captured[0].url,
            "https://openrouter.test/api/v1/images/generations"
        );
        match &captured[0].body {
            HttpBody::Json(body) => {
                assert!(
                    body.get("aspect_ratio").is_none(),
                    "unknown aspect enum must be omitted: {body}"
                );
            }
            other => panic!("expected JSON body, got {other:?}"),
        }
        assert!(
            notes_text(&out).contains(
                "model is not in this backend's catalog, so its aspect_ratio enum is unknown"
            ),
            "notes: {}",
            notes_text(&out)
        );

        // Unpinned default chain + forced images: a fallback status
        // (404) continues to the next chain model; a pinned model
        // never silently changes.
        let dir = tempfile::tempdir().unwrap();
        let chain_bytes = png_bytes("CHAINOUT");
        let fake = ScriptedTransport::new(vec![
            json_resp(404, json!({"error": {"message": "no such model"}})),
            images_resp(vec![b64_entry(&chain_bytes)], json!({})),
        ]);
        let cfg = config(
            fake.clone(),
            dir.path(),
            "https://openrouter.test/api/v1",
            "or-test-key",
            None,
        );
        let out = image_generate_handler(cfg)(json!({
            "prompt": "a cat",
            "surface": "images",
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["model"], "google/gemini-3-pro-image", "{out}");
        let captured = fake.captured();
        assert_eq!(captured.len(), 2, "{captured:?}");
        match &captured[0].body {
            HttpBody::Json(body) => {
                assert_eq!(body["model"], "openai/gpt-5.4-image-2");
            }
            other => panic!("expected JSON body, got {other:?}"),
        }

        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![json_resp(
            404,
            json!({"error": {"message": "no such model"}}),
        )]);
        let cfg = config(
            fake.clone(),
            dir.path(),
            "https://openrouter.test/api/v1",
            "or-test-key",
            Some("openai/gpt-image-2"),
        );
        let out = image_generate_handler(cfg)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "model_access", "{out}");
        assert_eq!(out["model"], "openai/gpt-image-2", "{out}");
        assert!(
            out["error"]
                .as_str()
                .unwrap()
                .contains("does not exist on the OpenRouter Image API"),
            "{out}"
        );
        assert_eq!(
            fake.captured().len(),
            1,
            "a pinned model must never fall back"
        );
    }

    #[tokio::test]
    async fn openrouter_images_supports_reference_edit() {
        let dir = tempfile::tempdir().unwrap();
        let mut ref_paths = Vec::new();
        for tag in ["EDITREF0", "EDITREF1", "EDITREF2"] {
            let path = dir.path().join(format!("{tag}.png"));
            std::fs::write(&path, png_bytes(tag)).unwrap();
            ref_paths.push(path.to_string_lossy().into_owned());
        }
        let first = png_bytes("EDITOUT1");
        let second = png_bytes("EDITOUT2");
        let fake = ScriptedTransport::new(vec![images_resp(
            vec![b64_entry(&first), b64_entry(&second)],
            json!({}),
        )]);
        let cfg = config(
            fake.clone(),
            dir.path(),
            "https://openrouter.test/api/v1",
            "or-test-key",
            Some("openai/gpt-image-1-mini"),
        );
        let out = image_generate_handler(cfg)(json!({
            "prompt": "edit these",
            "image_url": ref_paths[0],
            "reference_image_urls": [ref_paths[1], ref_paths[2]],
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["model"], "openai/gpt-image-1-mini", "{out}");
        assert_eq!(out["modality"], "image", "{out}");
        assert_eq!(out["reference_images_used"], 3, "{out}");
        let image_path = Path::new(out["image"].as_str().expect("image path"));
        assert_eq!(std::fs::read(image_path).unwrap(), first);
        let additional = out["additional_images"]
            .as_array()
            .expect("additional_images array");
        assert_eq!(additional.len(), 1, "{out}");
        assert_eq!(
            std::fs::read(additional[0].as_str().expect("extra path")).unwrap(),
            second
        );

        let captured = fake.captured();
        assert_eq!(captured.len(), 1, "{captured:?}");
        assert_eq!(
            captured[0].url,
            "https://openrouter.test/api/v1/images/generations"
        );
        match &captured[0].body {
            HttpBody::Json(body) => {
                let refs = body["input_references"].as_array().unwrap();
                assert_eq!(refs.len(), 3, "{body}");
                for (part, tag) in refs.iter().zip(["EDITREF0", "EDITREF1", "EDITREF2"]) {
                    assert_eq!(part["type"], "image_url");
                    assert_eq!(
                        part["image_url"]["url"],
                        format!("data:image/png;base64,{}", encode_base64(&png_bytes(tag)))
                    );
                }
            }
            other => panic!("expected JSON body, got {other:?}"),
        }

        // Per-model reference cap: MAI accepts one; extras drop with a note.
        let dir = tempfile::tempdir().unwrap();
        let mut ref_paths = Vec::new();
        for tag in ["CAPREF0", "CAPREF1", "CAPREF2"] {
            let path = dir.path().join(format!("{tag}.png"));
            std::fs::write(&path, png_bytes(tag)).unwrap();
            ref_paths.push(path.to_string_lossy().into_owned());
        }
        let fake = ScriptedTransport::new(vec![images_resp(
            vec![b64_entry(&png_bytes("CAPOUT"))],
            json!({}),
        )]);
        let cfg = config(
            fake.clone(),
            dir.path(),
            "https://openrouter.test/api/v1",
            "or-test-key",
            Some("microsoft/mai-image-2.5"),
        );
        let out = image_generate_handler(cfg)(json!({
            "prompt": "edit these",
            "image_url": ref_paths[0],
            "reference_image_urls": [ref_paths[1], ref_paths[2]],
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["reference_images_used"], 1, "{out}");
        assert!(
            notes_text(&out)
                .contains("3 reference image(s) supplied but this model accepts 1; extras dropped"),
            "notes: {}",
            notes_text(&out)
        );
        let captured = fake.captured();
        match &captured[0].body {
            HttpBody::Json(body) => {
                assert_eq!(
                    body["input_references"].as_array().unwrap().len(),
                    1,
                    "{body}"
                );
            }
            other => panic!("expected JSON body, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn openrouter_images_model_catalog_cache_is_scoped() {
        // Unknown id qualifies through GET /images/models; the cache
        // is keyed by (base URL, credential) so a sibling key at the
        // same base is not pinned to the first key's answer.
        let base = "https://orimg-cache.example.test/api/v1";
        let dir = tempfile::tempdir().unwrap();
        let listed = png_bytes("LISTEDOUT");
        let again = png_bytes("AGAINOUT");
        let fake_a = ScriptedTransport::new(vec![
            json_resp(200, json!({"data": [{"id": "vendor/new-image-model"}]})),
            images_resp(vec![b64_entry(&listed)], json!({})),
            images_resp(vec![b64_entry(&again)], json!({})),
        ]);
        let cfg_a = config(
            fake_a.clone(),
            dir.path(),
            base,
            "key-a-for-test",
            Some("vendor/new-image-model"),
        );
        let handler_a = image_generate_handler(cfg_a);
        let out = handler_a(json!({"prompt": "a cat"})).await.unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["endpoint"], "images/generations", "{out}");
        assert!(
            notes_text(&out).contains(
                "model is not in this backend's catalog, so its aspect_ratio enum is unknown"
            ),
            "notes: {}",
            notes_text(&out)
        );
        // Second call under key A reuses the cached catalog (no GET).
        let out = handler_a(json!({"prompt": "a cat"})).await.unwrap();
        assert_eq!(out["success"], true, "{out}");
        let captured_a = fake_a.captured();
        assert_eq!(captured_a.len(), 3, "{captured_a:?}");
        assert_eq!(captured_a[0].method, "GET");
        assert_eq!(captured_a[0].url, format!("{base}/images/models"));
        assert_eq!(
            captured_a[1].url,
            format!("{base}/images/generations"),
            "{captured_a:?}"
        );
        assert_eq!(captured_a[2].url, format!("{base}/images/generations"));
        match &captured_a[1].body {
            HttpBody::Json(body) => {
                assert!(
                    body.get("aspect_ratio").is_none(),
                    "unknown aspect enum must be omitted: {body}"
                );
            }
            other => panic!("expected JSON body, got {other:?}"),
        }

        // Same base, different credential: fresh probe; an empty
        // catalog keeps the unknown id on the chat surface.
        let dir = tempfile::tempdir().unwrap();
        let fake_b = ScriptedTransport::new(vec![
            json_resp(200, json!({"data": []})),
            chat_resp("https://cdn.example.test/scoped.png"),
        ]);
        let cfg_b = config(
            fake_b.clone(),
            dir.path(),
            base,
            "key-b-for-test",
            Some("vendor/new-image-model"),
        );
        let out = image_generate_handler(cfg_b)(json!({"prompt": "a cat"}))
            .await
            .unwrap();
        assert_eq!(out["success"], true, "{out}");
        let captured_b = fake_b.captured();
        assert_eq!(captured_b[0].method, "GET");
        assert_eq!(captured_b[0].url, format!("{base}/images/models"));
        assert_eq!(
            captured_b[1].url,
            format!("{base}/chat/completions"),
            "key B must not inherit key A's catalog verdict: {captured_b:?}"
        );
    }
}
