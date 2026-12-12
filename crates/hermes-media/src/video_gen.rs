//! FAL.ai video generation: queue submit -> poll -> result URL.
//!
//! Ports `plugins/video_gen/fal`: the user picks a model *family*; the
//! client routes to its text-to-video endpoint without `image_url` and to
//! its image-to-video endpoint otherwise. Capability flags gate which keys
//! reach the payload (durations clamp/snap per family, resolution aliases,
//! `image_drop_keys` on i2v, `audio_param_key`, static payload keys).
//! Auth is the injected direct FAL key (`Authorization: Key …`); the Nous
//! managed gateway is not wired in this build (see the video tool layer,
//! which names that refusal instead of silently falling back).

use crate::error::{MediaError, Result};
use crate::image_gen::{
    FAL_POLL_INTERVAL, FAL_VIDEO_MAX_POLLS, FAL_VIDEO_POLL_DEADLINE, HostResolver,
    fal_submit_and_wait, system_host_resolver, validate_public_fetch_url,
};
use crate::transport::{HttpTransport, validate_base_url};
use crate::video::{
    VideoCapabilities, VideoGenProvider, VideoGenRequest, VideoGenResult, resolve_video_aspect,
    resolve_video_resolution,
};
use std::time::Duration;

/// Upstream default family (`DEFAULT_MODEL`): cheap, both modalities.
pub const FAL_DEFAULT_VIDEO_MODEL: &str = "pixverse-v6";
/// SeedVR2 upscale endpoint (upstream `UPSCALER_ENDPOINT`).
pub const FAL_VIDEO_UPSCALER_ENDPOINT: &str = "fal-ai/seedvr/upscale/video";
/// SeedVR2 upscale factor (upstream `UPSCALER_FACTOR`).
pub const FAL_VIDEO_UPSCALER_FACTOR: i64 = 2;
/// Delivery-video download cap (upstream `save_url_video` max_bytes).
pub const VIDEO_DOWNLOAD_MAX_BYTES: usize = 200 * 1024 * 1024;

/// One ported FAL video family row (upstream `_family` + `FAL_FAMILIES`).
#[derive(Debug, Clone)]
pub struct FalVideoFamily {
    /// Family id (picker/config key).
    pub id: String,
    /// Text-to-video endpoint path.
    pub text_endpoint: Option<&'static str>,
    /// Image-to-video endpoint path.
    pub image_endpoint: Option<&'static str>,
    /// Advertised aspect ratios (`None` = endpoint decides, key omitted).
    pub aspect_ratios: Option<&'static [&'static str]>,
    /// Advertised resolutions (`None` = key omitted).
    pub resolutions: Option<&'static [&'static str]>,
    /// `(min, max)` duration range (`None` = unbounded, key omitted).
    pub durations: Option<(i64, i64)>,
    /// Discrete duration enum (snap to nearest).
    pub duration_enum: Option<&'static [i64]>,
    /// Duration sent as JSON int (default: queue-API string).
    pub duration_int: bool,
    /// Duration unit suffix (e.g. Veo `"4s"`).
    pub duration_suffix: &'static str,
    /// Per-resolution duration ceilings, applied after clamp/snap.
    pub duration_cap_by_resolution: &'static [(&'static str, i64)],
    /// `generate_audio`-style toggle honoured.
    pub audio: bool,
    /// Audio param key when not `generate_audio`.
    pub audio_param_key: Option<&'static str>,
    /// `negative_prompt` honoured.
    pub negative: bool,
    /// `seed` honoured.
    pub seed: bool,
    /// Image-to-video image key when not `image_url`.
    pub image_param_key: Option<&'static str>,
    /// Keys the i2v endpoint rejects outright.
    pub image_drop_keys: &'static [&'static str],
    /// Tool resolution -> endpoint enum aliases.
    pub resolution_aliases: &'static [(&'static str, &'static str)],
    /// Always-required static payload keys.
    pub static_payload: &'static [(&'static str, &'static str)],
}

fn fam(id: &str, text: Option<&'static str>, image: Option<&'static str>) -> FalVideoFamily {
    FalVideoFamily {
        id: id.into(),
        text_endpoint: text,
        image_endpoint: image,
        aspect_ratios: None,
        resolutions: None,
        durations: None,
        duration_enum: None,
        duration_int: false,
        duration_suffix: "",
        duration_cap_by_resolution: &[],
        audio: false,
        audio_param_key: None,
        negative: false,
        seed: false,
        image_param_key: None,
        image_drop_keys: &[],
        resolution_aliases: &[],
        static_payload: &[],
    }
}

const SIX_ASPECTS: [&str; 6] = ["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"];
const H3_ALIASES: [(&str, &str); 8] = [
    ("480p", "768P"),
    ("540p", "768P"),
    ("720p", "768P"),
    ("768p", "768P"),
    ("1080p", "2K"),
    ("2k", "2K"),
    ("4k", "4K"),
    ("2160p", "4K"),
];
const H3_MAX_ALIASES: [(&str, &str); 8] = [
    ("480p", "480P"),
    ("540p", "480P"),
    ("720p", "768P"),
    ("768p", "768P"),
    ("1080p", "768P"),
    ("2k", "768P"),
    ("4k", "768P"),
    ("2160p", "768P"),
];
const H3_MAX_TURBO_ALIASES: [(&str, &str); 8] = [
    ("480p", "480P"),
    ("540p", "480P"),
    ("720p", "768P"),
    ("768p", "768P"),
    ("1080p", "1080P"),
    ("2k", "1080P"),
    ("4k", "1080P"),
    ("2160p", "1080P"),
];

/// Every ported family id, in upstream catalog order.
pub const FAL_VIDEO_FAMILY_IDS: [&str; 21] = [
    "ltx-2.3",
    "ltx-2.5",
    "pixverse-v6",
    "seedance-2.0-mini",
    "veo3.1",
    "seedance-2.0",
    "seedance-2.5",
    "minimax-h3",
    "minimax-h3-max",
    "minimax-h3-max-turbo",
    "flux-3",
    "grok-imagine-1.5",
    "gemini-omni-flash",
    "kling-v3",
    "kling-v3-pro",
    "kling-v3-4k",
    "kling-o3",
    "wan-3.0",
    "wan-3.0-prime",
    "wan-2.7",
    "happy-horse",
];
/// Ported family table (upstream `FAL_FAMILIES`): endpoints and capability
/// flags mirror the Python rows; picker display strings are not ported.
pub fn fal_video_family(id: &str) -> Option<FalVideoFamily> {
    let mut f = match id {
        "ltx-2.3" => fam(
            id,
            Some("fal-ai/ltx-2.3-22b/text-to-video"),
            Some("fal-ai/ltx-2.3-22b/image-to-video"),
        ),
        "ltx-2.5" => {
            let mut f = fam(
                id,
                Some("lightricks/ltx-2.5/text-to-video/fast"),
                Some("lightricks/ltx-2.5/image-to-video/fast"),
            );
            f.duration_int = true;
            f.aspect_ratios = Some(&["16:9", "9:16"]);
            f.resolutions = Some(&["720p", "1080p", "1440p", "2160p"]);
            f.resolution_aliases = &[("2k", "1440p"), ("4k", "2160p")];
            f.durations = Some((6, 20));
            f.duration_enum = Some(&[6, 8, 10, 12, 14, 16, 18, 20]);
            f.duration_cap_by_resolution = &[("1440p", 10), ("2160p", 10)];
            f.audio = true;
            return Some(f);
        }
        "pixverse-v6" => {
            let mut f = fam(
                id,
                Some("fal-ai/pixverse/v6/text-to-video"),
                Some("fal-ai/pixverse/v6/image-to-video"),
            );
            f.resolutions = Some(&["360p", "540p", "720p", "1080p"]);
            f.durations = Some((1, 15));
            f.audio = true;
            f.negative = true;
            f.seed = true;
            return Some(f);
        }
        "seedance-2.0-mini" => {
            let mut f = fam(
                id,
                Some("bytedance/seedance-2.0/mini/text-to-video"),
                Some("bytedance/seedance-2.0/mini/image-to-video"),
            );
            f.aspect_ratios = Some(&SIX_ASPECTS);
            f.resolutions = Some(&["480p", "720p"]);
            f.durations = Some((4, 15));
            f.audio = true;
            return Some(f);
        }
        "veo3.1" => {
            let mut f = fam(
                id,
                Some("fal-ai/veo3.1"),
                Some("fal-ai/veo3.1/image-to-video"),
            );
            f.aspect_ratios = Some(&["16:9", "9:16"]);
            f.resolutions = Some(&["720p", "1080p", "4k"]);
            f.durations = Some((4, 8));
            f.duration_enum = Some(&[4, 6, 8]);
            f.duration_suffix = "s";
            f.audio = true;
            f.negative = true;
            f.seed = true;
            return Some(f);
        }
        "seedance-2.0" => {
            let mut f = fam(
                id,
                Some("bytedance/seedance-2.0/text-to-video"),
                Some("bytedance/seedance-2.0/image-to-video"),
            );
            f.aspect_ratios = Some(&SIX_ASPECTS);
            f.resolutions = Some(&["480p", "720p", "1080p"]);
            f.durations = Some((4, 15));
            f.audio = true;
            return Some(f);
        }
        "seedance-2.5" => {
            let mut f = fam(
                id,
                Some("bytedance/seedance-2.5/text-to-video"),
                Some("bytedance/seedance-2.5/image-to-video"),
            );
            f.image_drop_keys = &["aspect_ratio"];
            f.aspect_ratios = Some(&SIX_ASPECTS);
            f.resolutions = Some(&["480p", "720p"]);
            f.durations = Some((4, 30));
            f.audio = true;
            return Some(f);
        }
        "minimax-h3" => {
            let mut f = fam(
                id,
                Some("minimax/h3/text-to-video"),
                Some("minimax/h3/image-to-video"),
            );
            f.duration_int = true;
            f.image_drop_keys = &["aspect_ratio"];
            f.aspect_ratios = Some(&SIX_ASPECTS);
            f.resolutions = Some(&["768P", "2K", "4K"]);
            f.resolution_aliases = &H3_ALIASES;
            f.durations = Some((5, 15));
            return Some(f);
        }
        "minimax-h3-max" => {
            let mut f = fam(
                id,
                Some("minimax/h3-max/text-to-video"),
                Some("minimax/h3-max/image-to-video"),
            );
            f.duration_int = true;
            f.image_drop_keys = &["aspect_ratio"];
            f.aspect_ratios = Some(&SIX_ASPECTS);
            f.resolutions = Some(&["480P", "768P"]);
            f.resolution_aliases = &H3_MAX_ALIASES;
            f.durations = Some((5, 15));
            f.static_payload = &[("prompt_expansion_mode", "balanced")];
            f.seed = true;
            return Some(f);
        }
        "minimax-h3-max-turbo" => {
            let mut f = fam(
                id,
                Some("minimax/h3-max-turbo/text-to-video"),
                Some("minimax/h3-max-turbo/image-to-video"),
            );
            f.duration_int = true;
            f.image_drop_keys = &["aspect_ratio"];
            f.aspect_ratios = Some(&SIX_ASPECTS);
            f.resolutions = Some(&["480P", "768P", "1080P"]);
            f.resolution_aliases = &H3_MAX_TURBO_ALIASES;
            f.durations = Some((5, 15));
            f.static_payload = &[("prompt_expansion_mode", "balanced")];
            f.seed = true;
            return Some(f);
        }
        _ => return fal_video_family_late(id),
    };
    f.audio = true;
    f.negative = true;
    f.seed = true;
    Some(f)
}

fn fal_video_family_late(id: &str) -> Option<FalVideoFamily> {
    match id {
        "flux-3" => {
            let mut f = fam(
                id,
                Some("blackforestlabs/flux-3/text-to-video"),
                Some("blackforestlabs/flux-3/image-to-video"),
            );
            f.duration_int = true;
            f.aspect_ratios = Some(&["21:9", "2:1", "16:9", "4:3", "1:1", "3:4", "9:16"]);
            f.resolutions = Some(&["720p", "1080p"]);
            f.durations = Some((5, 20));
            f.audio = true;
            Some(f)
        }
        "grok-imagine-1.5" => {
            let mut f = fam(
                id,
                Some("xai/grok-imagine-video/v1.5/text-to-video"),
                Some("xai/grok-imagine-video/v1.5/image-to-video"),
            );
            f.duration_int = true;
            f.image_drop_keys = &["aspect_ratio"];
            f.aspect_ratios = Some(&["16:9", "4:3", "3:2", "1:1", "2:3", "3:4", "9:16"]);
            f.resolutions = Some(&["480p", "720p", "1080p"]);
            f.durations = Some((1, 15));
            Some(f)
        }
        "gemini-omni-flash" => {
            let mut f = fam(
                id,
                Some("google/gemini-omni-flash/v1.1/text-to-video"),
                Some("google/gemini-omni-flash/v1.1/image-to-video"),
            );
            f.duration_int = true;
            f.aspect_ratios = Some(&["16:9", "9:16"]);
            f.resolutions = Some(&["360p", "720p", "1080p", "4k"]);
            f.durations = Some((3, 10));
            Some(f)
        }
        "kling-v3" | "kling-v3-pro" => {
            let (text, image) = if id == "kling-v3" {
                (
                    "fal-ai/kling-video/v3/standard/text-to-video",
                    "fal-ai/kling-video/v3/standard/image-to-video",
                )
            } else {
                (
                    "fal-ai/kling-video/v3/pro/text-to-video",
                    "fal-ai/kling-video/v3/pro/image-to-video",
                )
            };
            let mut f = fam(id, Some(text), Some(image));
            f.image_param_key = Some("start_image_url");
            f.image_drop_keys = &["aspect_ratio"];
            f.aspect_ratios = Some(&["16:9", "9:16", "1:1"]);
            f.durations = Some((3, 15));
            f.audio = true;
            f.negative = true;
            Some(f)
        }
        "kling-v3-4k" => {
            let mut f = fam(
                id,
                Some("fal-ai/kling-video/v3/4k/text-to-video"),
                Some("fal-ai/kling-video/v3/4k/image-to-video"),
            );
            f.image_param_key = Some("start_image_url");
            f.aspect_ratios = Some(&["16:9", "9:16", "1:1"]);
            f.durations = Some((3, 15));
            f.audio = true;
            f.negative = true;
            f.seed = true;
            Some(f)
        }
        "kling-o3" => {
            let mut f = fam(
                id,
                Some("fal-ai/kling-video/o3/standard/text-to-video"),
                Some("fal-ai/kling-video/o3/standard/image-to-video"),
            );
            f.image_drop_keys = &["aspect_ratio"];
            f.aspect_ratios = Some(&["16:9", "9:16", "1:1"]);
            f.durations = Some((3, 15));
            f.audio = true;
            Some(f)
        }
        "wan-3.0" | "wan-3.0-prime" => {
            let (text, image) = if id == "wan-3.0" {
                (
                    "alibaba/wan-3.0/text-to-video",
                    "alibaba/wan-3.0/image-to-video",
                )
            } else {
                (
                    "alibaba/wan-3.0-prime/text-to-video",
                    "alibaba/wan-3.0-prime/image-to-video",
                )
            };
            let mut f = fam(id, Some(text), Some(image));
            f.image_param_key = Some("start_image_url");
            f.duration_int = true;
            f.audio_param_key = Some("audio");
            f.aspect_ratios = Some(&["16:9", "4:3", "1:1", "3:4", "9:16"]);
            f.resolutions = Some(&["480p", "720p", "1080p"]);
            f.durations = Some((2, 30));
            f.audio = true;
            f.seed = true;
            Some(f)
        }
        "wan-2.7" => {
            let mut f = fam(
                id,
                Some("fal-ai/wan/v2.7/text-to-video"),
                Some("fal-ai/wan/v2.7/image-to-video"),
            );
            f.duration_int = true;
            f.image_drop_keys = &["aspect_ratio"];
            f.aspect_ratios = Some(&["16:9", "4:3", "1:1", "3:4"]);
            f.resolutions = Some(&["720p", "1080p"]);
            f.durations = Some((2, 15));
            f.negative = true;
            f.seed = true;
            Some(f)
        }
        "happy-horse" => {
            let mut f = fam(
                id,
                Some("alibaba/happy-horse/v1.1/text-to-video"),
                Some("alibaba/happy-horse/v1.1/image-to-video"),
            );
            f.duration_int = true;
            f.image_drop_keys = &["aspect_ratio"];
            f.aspect_ratios = Some(&["16:9", "1:1", "4:3", "3:4", "21:9", "9:21", "5:4", "4:5"]);
            f.resolutions = Some(&["720p", "1080p"]);
            f.durations = Some((3, 15));
            f.seed = true;
            Some(f)
        }
        _ => None,
    }
}
/// Normalize a family key (upstream `_normalize_family_key`): bare id,
/// full endpoint path, truncated stem, or longest id path-segment match.
pub fn normalize_fal_family_key(candidate: &str) -> Option<String> {
    let c = candidate.trim();
    if c.is_empty() {
        return None;
    }
    if FAL_VIDEO_FAMILY_IDS.contains(&c) {
        return Some(c.to_string());
    }
    let mut endpoints: Vec<(String, &'static str)> = Vec::new();
    for id in FAL_VIDEO_FAMILY_IDS {
        let f = fal_video_family(id)?;
        if let Some(ep) = f.text_endpoint {
            endpoints.push((id.to_string(), ep));
        }
        if let Some(ep) = f.image_endpoint {
            endpoints.push((id.to_string(), ep));
        }
    }
    if let Some(hit) = endpoints.iter().find(|(_, ep)| *ep == c) {
        return Some(hit.0.clone());
    }
    let stem_prefix = format!("{c}/");
    if let Some(hit) = endpoints.iter().find(|(_, ep)| {
        ep.starts_with(&stem_prefix)
            && matches!(
                ep[stem_prefix.len()..].split('/').next(),
                Some("text-to-video") | Some("image-to-video")
            )
    }) {
        return Some(hit.0.clone());
    }
    let segments: Vec<&str> = c.split('/').collect();
    let mut hits: Vec<&str> = FAL_VIDEO_FAMILY_IDS
        .iter()
        .copied()
        .filter(|fid| segments.contains(fid))
        .collect();
    hits.sort_by_key(|fid| std::cmp::Reverse(fid.len()));
    hits.first().map(|s| s.to_string())
}

/// Resolve the active family: explicit -> configured -> default
/// (upstream `_resolve_family` precedence without env/config reads).
pub fn resolve_fal_video_family(
    explicit: Option<&str>,
    configured: Option<&str>,
) -> (String, FalVideoFamily) {
    for cand in [explicit, configured].into_iter().flatten() {
        if let Some(id) = normalize_fal_family_key(cand)
            && let Some(f) = fal_video_family(&id)
        {
            return (id, f);
        }
    }
    let f = fal_video_family(FAL_DEFAULT_VIDEO_MODEL).expect("default in table");
    (FAL_DEFAULT_VIDEO_MODEL.to_string(), f)
}

/// Snap/clamp a duration (upstream `_clamp_duration`); `None` stays `None`.
pub fn clamp_fal_duration(
    family: &FalVideoFamily,
    duration: Option<i64>,
    resolved_resolution: &str,
) -> Option<i64> {
    let duration = duration?;
    let mut clamped = if let Some(enum_values) = family.duration_enum {
        *enum_values
            .iter()
            .min_by_key(|d| (**d - duration).abs())
            .unwrap_or(&duration)
    } else if let Some((lo, hi)) = family.durations {
        duration.clamp(lo, hi)
    } else {
        return None;
    };
    for (res, cap) in family.duration_cap_by_resolution {
        if *res == resolved_resolution {
            clamped = clamped.min(*cap);
        }
    }
    Some(clamped)
}

/// Build a family payload (upstream `_build_payload`): keys a family does
/// not declare are never sent; unsupported enum values omit the key.
#[allow(clippy::too_many_arguments)] // mirrors upstream keyword payload inputs
pub fn build_fal_video_payload(
    family: &FalVideoFamily,
    prompt: &str,
    image_url: Option<&str>,
    duration: Option<i64>,
    aspect_ratio: &str,
    resolution: &str,
    negative_prompt: Option<&str>,
    audio: Option<bool>,
    seed: Option<i64>,
) -> serde_json::Value {
    let lower = resolution.trim().to_lowercase();
    let resolved = family
        .resolution_aliases
        .iter()
        .find(|(tool_value, _)| *tool_value == lower)
        .map(|(_, endpoint_value)| *endpoint_value)
        .unwrap_or(resolution);
    let clamped = clamp_fal_duration(family, duration, resolved);
    let mut payload = serde_json::Map::new();
    payload.insert(
        "prompt".into(),
        serde_json::Value::String(prompt.to_string()),
    );
    if let Some(url) = image_url.filter(|u| !u.trim().is_empty()) {
        let key = family.image_param_key.unwrap_or("image_url");
        payload.insert(key.into(), serde_json::Value::String(url.to_string()));
    }
    if let Some(seed) = seed
        && family.seed
    {
        payload.insert("seed".into(), serde_json::json!(seed));
    }
    if let Some(allowed) = family.aspect_ratios
        && allowed.contains(&aspect_ratio)
    {
        payload.insert("aspect_ratio".into(), serde_json::json!(aspect_ratio));
    }
    if let Some(allowed) = family.resolutions
        && allowed.contains(&resolved)
    {
        payload.insert("resolution".into(), serde_json::json!(resolved));
    }
    if let Some(d) = clamped {
        let value = if family.duration_int {
            serde_json::json!(d)
        } else {
            serde_json::json!(format!("{d}{}", family.duration_suffix))
        };
        payload.insert("duration".into(), value);
    }
    if family.audio
        && let Some(audio) = audio
    {
        let key = family.audio_param_key.unwrap_or("generate_audio");
        payload.insert(key.into(), serde_json::json!(audio));
    }
    if family.negative
        && let Some(np) = negative_prompt.filter(|s| !s.trim().is_empty())
    {
        payload.insert("negative_prompt".into(), serde_json::json!(np));
    }
    if image_url.is_some_and(|u| !u.trim().is_empty()) {
        for key in family.image_drop_keys {
            payload.remove(*key);
        }
    }
    for (key, value) in family.static_payload {
        payload
            .entry(key.to_string())
            .or_insert_with(|| serde_json::json!(value));
    }
    serde_json::Value::Object(payload)
}

/// Capabilities of one family (upstream resolved-family `capabilities()`).
pub fn fal_video_capabilities(family: &FalVideoFamily) -> VideoCapabilities {
    let mut modalities = Vec::new();
    if family.text_endpoint.is_some() {
        modalities.push("text".to_string());
    }
    if family.image_endpoint.is_some() {
        modalities.push("image".to_string());
    }
    if modalities.is_empty() {
        modalities.push("text".into());
    }
    let (min_duration, max_duration) = family.durations.unwrap_or((1, 1));
    VideoCapabilities {
        modalities,
        aspect_ratios: family
            .aspect_ratios
            .map(|a| a.iter().map(|s| s.to_string()).collect())
            .unwrap_or_default(),
        resolutions: family
            .resolutions
            .map(|r| r.iter().map(|s| s.to_string()).collect())
            .unwrap_or_default(),
        min_duration,
        max_duration,
        supports_audio: family.audio,
        supports_seed: family.seed,
    }
}

fn fal_video_url(result: &serde_json::Value) -> Option<String> {
    let video = result.get("video")?;
    match video {
        serde_json::Value::Object(_) => video
            .get("url")
            .and_then(|u| u.as_str())
            .filter(|u| !u.is_empty())
            .map(str::to_string),
        serde_json::Value::String(s) if !s.is_empty() => Some(s.clone()),
        _ => None,
    }
}

/// FAL.ai video client over the shared queue helper. `reference_image_urls`
/// are accepted and ignored exactly as upstream FAL ignores them (its
/// payload builder has no reference key; caps declare max 0).
pub struct FalVideoClient {
    base_url: String,
    api_key: Option<String>,
    configured_family: Option<String>,
    poll_interval: Duration,
    max_polls: usize,
    poll_deadline: Duration,
    source_resolver: std::sync::Arc<HostResolver>,
    transport: std::sync::Arc<dyn HttpTransport>,
}

impl FalVideoClient {
    /// Construct with the queue origin + direct FAL key from resolved config.
    pub fn new(
        base_url: &str,
        api_key: Option<String>,
        configured_family: Option<String>,
        transport: std::sync::Arc<dyn HttpTransport>,
    ) -> Result<Self> {
        Ok(Self {
            base_url: validate_base_url(base_url)?,
            api_key,
            configured_family,
            poll_interval: FAL_POLL_INTERVAL,
            max_polls: FAL_VIDEO_MAX_POLLS,
            poll_deadline: FAL_VIDEO_POLL_DEADLINE,
            source_resolver: system_host_resolver(),
            transport,
        })
    }

    /// Resolver for untrusted image/upscale source URLs (tests
    /// inject answers; defaults to the system resolver). The
    /// image-to-video input and the upscale input are validated
    /// against it before any provider request carries them.
    pub fn with_source_resolver(mut self, resolver: std::sync::Arc<HostResolver>) -> Self {
        self.source_resolver = resolver;
        self
    }

    /// Poll cadence + budget (tests shrink both).
    pub fn with_poll(mut self, interval: Duration, max_polls: usize) -> Self {
        self.poll_interval = interval;
        self.max_polls = max_polls;
        self
    }

    /// Wall-clock poll deadline across sleeps and I/O (tests shrink).
    pub fn with_poll_deadline(mut self, deadline: Duration) -> Self {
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

    async fn upscale(&self, video_url: &str) -> Result<Option<String>> {
        // Guard the provider-returned input like a delivery URL
        // before handing it to the upscaler queue: credentialed,
        // non-https and privately-resolved inputs are hard refusals
        // (named error, never sent). A DNS failure is a fetch
        // failure, not a guard refusal: skip the optional upscale
        // and keep the native video.
        match validate_public_fetch_url(video_url, self.source_resolver.as_ref()).await {
            Ok(_) => {}
            Err(e) if e.to_string().contains("did not resolve") => return Ok(None),
            Err(e) => return Err(e),
        }
        let payload = serde_json::json!({
            "video_url": video_url,
            "upscale_mode": "factor",
            "upscale_factor": FAL_VIDEO_UPSCALER_FACTOR,
        });
        let Ok(result) = self.run_queue(FAL_VIDEO_UPSCALER_ENDPOINT, payload).await else {
            return Ok(None);
        };
        Ok(fal_video_url(&result))
    }
}

#[async_trait::async_trait]
impl VideoGenProvider for FalVideoClient {
    fn name(&self) -> &str {
        "fal"
    }

    fn capabilities(&self) -> VideoCapabilities {
        let (_, family) = resolve_fal_video_family(None, self.configured_family.as_deref());
        fal_video_capabilities(&family)
    }

    async fn generate(&self, req: &VideoGenRequest) -> Result<VideoGenResult> {
        if req.prompt.trim().is_empty() {
            return Err(MediaError::InvalidArgument("video prompt is empty".into()));
        }
        let image_url = req
            .image_url
            .as_deref()
            .map(str::trim)
            .filter(|u| !u.is_empty());
        let modality = if image_url.is_some() { "image" } else { "text" };
        let aspect = resolve_video_aspect(req.aspect_ratio.as_deref().unwrap_or("16:9"));
        let resolution = resolve_video_resolution(req.resolution.as_deref().unwrap_or("720p"));
        // Verbatim endpoint fallback: an endpoint-like model id that no
        // family claims is submitted as-is for either modality.
        let verbatim = req
            .model
            .as_deref()
            .map(str::trim)
            .filter(|m| m.contains('/') && normalize_fal_family_key(m).is_none());
        let (model_label, endpoint, payload) = if let Some(ep) = verbatim {
            let mut payload = serde_json::json!({
                "prompt": req.prompt.trim(),
                "aspect_ratio": aspect,
                "resolution": resolution,
            });
            if let Some(url) = image_url {
                payload["image_url"] = serde_json::json!(url);
            }
            if let Some(d) = req.duration {
                payload["duration"] = serde_json::json!(d.to_string());
            }
            if let Some(np) = req
                .negative_prompt
                .as_deref()
                .filter(|s| !s.trim().is_empty())
            {
                payload["negative_prompt"] = serde_json::json!(np);
            }
            if let Some(a) = req.audio {
                payload["generate_audio"] = serde_json::json!(a);
            }
            if let Some(seed) = req.seed {
                payload["seed"] = serde_json::json!(seed);
            }
            (ep.to_string(), ep.to_string(), payload)
        } else {
            let (family_id, family) =
                resolve_fal_video_family(req.model.as_deref(), self.configured_family.as_deref());
            let endpoint = if modality == "image" {
                family.image_endpoint
            } else {
                family.text_endpoint
            };
            let Some(endpoint) = endpoint else {
                let message = if modality == "image" {
                    format!(
                        "FAL family {family_id} has no image-to-video endpoint. Pick a family with image-to-video support via `hermes tools` → Video Generation."
                    )
                } else {
                    format!(
                        "FAL family {family_id} has no text-to-video endpoint. Pass an image_url to use its image-to-video endpoint, or pick a different family."
                    )
                };
                return Err(MediaError::Unsupported(message));
            };
            let payload = build_fal_video_payload(
                &family,
                req.prompt.trim(),
                image_url,
                req.duration,
                aspect,
                resolution,
                req.negative_prompt.as_deref(),
                req.audio,
                req.seed,
            );
            (family_id, endpoint.to_string(), payload)
        };
        // Guard the image-to-video input before any provider
        // request carries it (the provider fetches remote sources
        // itself). `data:` sources (tool-inlined local files) pass.
        if let Some(url) = image_url
            && !url.starts_with("data:")
        {
            validate_public_fetch_url(url, self.source_resolver.as_ref()).await?;
        }
        let result = self.run_queue(&endpoint, payload.clone()).await?;
        let Some(url) = fal_video_url(&result) else {
            return Err(MediaError::invalid_response(
                "fal",
                "FAL returned no video URL in response",
            ));
        };
        let mut upscaled = false;
        let mut final_url = url;
        if req.upscale.unwrap_or(false)
            && let Some(up) = self.upscale(&final_url).await?
        {
            final_url = up;
            upscaled = true;
        }
        let duration_out = payload
            .get("duration")
            .map(|d| {
                let text = match d {
                    serde_json::Value::Number(n) => n.to_string(),
                    serde_json::Value::String(s) => s.clone(),
                    _ => String::new(),
                };
                text.chars()
                    .filter(|c| c.is_ascii_digit())
                    .collect::<String>()
            })
            .and_then(|digits| digits.parse::<i64>().ok())
            .unwrap_or(0);
        let aspect_out = payload
            .get("aspect_ratio")
            .and_then(|a| a.as_str())
            .unwrap_or("")
            .to_string();
        Ok(VideoGenResult {
            video: final_url,
            model: model_label,
            provider: "fal".into(),
            modality: modality.into(),
            aspect_ratio: aspect_out,
            duration: duration_out,
            upscaled,
            endpoint,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::HttpBody;
    use crate::transport::fake::FakeTransport;

    fn resolver_returning(ip: &str) -> std::sync::Arc<HostResolver> {
        let ip: std::net::IpAddr = ip.parse().unwrap();
        std::sync::Arc::new(move |_host: String| Box::pin(async move { Ok(vec![ip]) }))
    }

    fn fam_of(id: &str) -> FalVideoFamily {
        fal_video_family(id).unwrap_or_else(|| panic!("family {id}"))
    }

    #[test]
    fn kling_payload_shape_verbatim() {
        // Mirror upstream test_kling_v3_standard_and_pro_payload_shape.
        for fid in ["kling-v3", "kling-v3-pro"] {
            let meta = fam_of(fid);
            assert_eq!(meta.image_param_key, Some("start_image_url"), "{fid}");
            let p = build_fal_video_payload(
                &meta,
                "a mecha lands",
                None,
                Some(7),
                "16:9",
                "1080p",
                Some("blurry"),
                Some(true),
                Some(3),
            );
            assert_eq!(
                p,
                serde_json::json!({
                    "prompt": "a mecha lands",
                    "aspect_ratio": "16:9",
                    "duration": "7",
                    "generate_audio": true,
                    "negative_prompt": "blurry",
                }),
                "{fid}"
            );
            let p = build_fal_video_payload(
                &meta,
                "animate it",
                Some("https://example.com/i.png"),
                Some(20),
                "16:9",
                "720p",
                None,
                Some(false),
                None,
            );
            assert_eq!(p["start_image_url"], "https://example.com/i.png", "{fid}");
            assert!(p.get("image_url").is_none(), "{fid}");
            assert!(
                p.get("aspect_ratio").is_none(),
                "{fid} i2v must drop aspect"
            );
            assert_eq!(p["duration"], "15", "{fid} clamps to 15");
            assert_eq!(p["generate_audio"], false, "{fid}");
        }
    }

    #[test]
    fn minimax_wan_veo_payload_shapes() {
        // H3: int duration + alias resolutions, no audio toggle key.
        let meta = fam_of("minimax-h3");
        let p = build_fal_video_payload(
            &meta,
            "x",
            None,
            Some(7),
            "16:9",
            "720p",
            None,
            Some(true),
            None,
        );
        assert_eq!(p["duration"], 7);
        assert_eq!(p["resolution"], "768P");
        assert!(p.get("generate_audio").is_none());
        let hi =
            build_fal_video_payload(&meta, "x", None, Some(5), "16:9", "1080p", None, None, None);
        assert_eq!(hi["resolution"], "2K");

        // H3 Max Turbo: static key + 1080P alias; i2v drops aspect.
        let meta = fam_of("minimax-h3-max-turbo");
        let t2v = build_fal_video_payload(
            &meta,
            "x",
            None,
            Some(7),
            "16:9",
            "1080p",
            None,
            None,
            Some(11),
        );
        assert_eq!(t2v["prompt_expansion_mode"], "balanced");
        assert_eq!(t2v["resolution"], "1080P");
        assert_eq!(t2v["seed"], 11);
        let i2v = build_fal_video_payload(
            &meta,
            "x",
            Some("https://example.com/i.png"),
            Some(5),
            "16:9",
            "480p",
            None,
            None,
            None,
        );
        assert!(i2v.get("aspect_ratio").is_none());
        assert_eq!(i2v["image_url"], "https://example.com/i.png");

        // Drop keys: Seedance 2.5 / H3 / Grok i2v drop aspect, t2v keeps it.
        for fid in ["seedance-2.5", "minimax-h3", "grok-imagine-1.5"] {
            let meta = fam_of(fid);
            let i2v = build_fal_video_payload(
                &meta,
                "x",
                Some("https://example.com/i.png"),
                Some(5),
                "16:9",
                "480p",
                None,
                None,
                None,
            );
            assert!(i2v.get("aspect_ratio").is_none(), "{fid} i2v");
            let t2v = build_fal_video_payload(
                &meta,
                "x",
                None,
                Some(5),
                "16:9",
                "480p",
                None,
                None,
                None,
            );
            assert_eq!(t2v["aspect_ratio"], "16:9", "{fid} t2v");
        }

        // Wan 3.0 audio key + start_image_url + int duration; Veo keeps generate_audio + "s" suffix.
        let kw = ("x", Some(7), "16:9", "720p", None, Some(true), None);
        let p = build_fal_video_payload(
            &fam_of("wan-3.0"),
            kw.0,
            Some("https://i.png"),
            kw.1,
            kw.2,
            kw.3,
            kw.4,
            kw.5,
            kw.6,
        );
        assert_eq!(p["audio"], true);
        assert!(p.get("generate_audio").is_none());
        assert_eq!(p["start_image_url"], "https://i.png");
        assert_eq!(p["duration"], 7);
        let veo = build_fal_video_payload(
            &fam_of("veo3.1"),
            kw.0,
            None,
            kw.1,
            kw.2,
            kw.3,
            kw.4,
            kw.5,
            kw.6,
        );
        assert_eq!(veo["generate_audio"], true);
        assert_eq!(
            veo["duration"], "6s",
            "7 snaps to enum 6 or 8 (6 first on tie-break by min abs): {veo}"
        );

        // Wan 2.7 exact shape (upstream test_wan_27_payload_matches_live_schema).
        let meta = fam_of("wan-2.7");
        let t2v = build_fal_video_payload(
            &meta,
            "x",
            None,
            Some(20),
            "16:9",
            "720p",
            Some("blurry"),
            Some(true),
            Some(7),
        );
        // wan-2.7 resolutions include 720p, so resolution is sent too.
        assert_eq!(t2v["duration"], 15);
        assert_eq!(t2v["negative_prompt"], "blurry");
        assert_eq!(t2v["seed"], 7);
        assert!(t2v.get("generate_audio").is_none() && t2v.get("audio").is_none());
        let low =
            build_fal_video_payload(&meta, "x", None, Some(1), "16:9", "720p", None, None, None);
        assert_eq!(low["duration"], 2);
    }

    #[test]
    fn family_normalization_and_fallback() {
        // Every declared endpoint resolves back to its own family.
        for id in FAL_VIDEO_FAMILY_IDS {
            let f = fam_of(id);
            for ep in [f.text_endpoint, f.image_endpoint].into_iter().flatten() {
                assert_eq!(normalize_fal_family_key(ep).as_deref(), Some(id), "{ep}");
            }
        }
        assert_eq!(
            normalize_fal_family_key("pixverse-v6").as_deref(),
            Some("pixverse-v6")
        );
        assert_eq!(
            normalize_fal_family_key("bytedance/seedance-2.0").as_deref(),
            Some("seedance-2.0")
        );
        assert_eq!(normalize_fal_family_key(""), None);
        // Unknown family falls back to the default (upstream behavior).
        let (id, _) = resolve_fal_video_family(Some("not-a-real-family"), None);
        assert_eq!(id, FAL_DEFAULT_VIDEO_MODEL);
    }

    fn submit_ok(url: &str) -> crate::transport::HttpResponse {
        let _ = url;
        FakeTransport::json_response(
            200,
            serde_json::json!({
                "request_id": "req-9",
                "status_url": "https://queue.example.test/status/req-9",
                "response_url": "https://queue.example.test/result/req-9",
                "cancel_url": "https://queue.example.test/cancel/req-9",
            }),
        )
    }

    #[tokio::test]
    async fn fal_video_submit_poll_result_and_routing() {
        // Text-to-video pixverse routing through the full queue path.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            submit_ok(""),
            FakeTransport::json_response(200, serde_json::json!({"status":"IN_PROGRESS"})),
            FakeTransport::json_response(200, serde_json::json!({"status":"COMPLETED"})),
            FakeTransport::json_response(
                200,
                serde_json::json!({"video":{"url":"https://cdn.example.test/v.mp4","content_type":"video/mp4"}}),
            ),
        ]));
        let client = FalVideoClient::new(
            "https://queue.example.test",
            Some("k".into()),
            None,
            fake.clone(),
        )
        .unwrap()
        .with_poll(Duration::ZERO, 5);
        let out = client
            .generate(&VideoGenRequest {
                prompt: "a dog running".into(),
                model: Some("pixverse-v6".into()),
                duration: Some(7),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(out.video, "https://cdn.example.test/v.mp4");
        assert_eq!(out.modality, "text");
        assert_eq!(out.model, "pixverse-v6");
        assert_eq!(out.endpoint, "fal-ai/pixverse/v6/text-to-video");
        assert_eq!(out.duration, 7);
        assert!(!out.upscaled);
        let captured = fake.captured();
        assert_eq!(captured.len(), 4);
        assert_eq!(
            captured[0].url,
            "https://queue.example.test/fal-ai/pixverse/v6/text-to-video"
        );
        match &captured[0].body {
            HttpBody::Json(v) => {
                assert_eq!(v["prompt"], "a dog running");
                assert_eq!(v["duration"], "7");
                assert!(v.get("image_url").is_none());
            }
            other => panic!("expected JSON, got {other:?}"),
        }
        assert_eq!(captured[3].url, "https://queue.example.test/result/req-9");

        // Image-to-video routes to the image endpoint with image_url.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            submit_ok(""),
            FakeTransport::json_response(200, serde_json::json!({"status":"COMPLETED"})),
            FakeTransport::json_response(
                200,
                serde_json::json!({"video":{"url":"https://cdn.example.test/i2v.mp4"}}),
            ),
        ]));
        let client = FalVideoClient::new(
            "https://queue.example.test",
            Some("k".into()),
            None,
            fake.clone(),
        )
        .unwrap()
        .with_poll(Duration::ZERO, 5)
        .with_source_resolver(resolver_returning("93.184.216.34"));
        let out = client
            .generate(&VideoGenRequest {
                prompt: "animate this dog".into(),
                model: Some("pixverse-v6".into()),
                image_url: Some("https://example.com/dog.png".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(out.modality, "image");
        assert_eq!(out.endpoint, "fal-ai/pixverse/v6/image-to-video");
        let captured = fake.captured();
        match &captured[0].body {
            HttpBody::Json(v) => assert_eq!(v["image_url"], "https://example.com/dog.png"),
            other => panic!("expected JSON, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn fal_video_upscale_and_verbatim_endpoint() {
        // Upscale chain swaps in the SeedVR url; failure would keep native.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::json_response(
                200,
                serde_json::json!({"video":{"url":"https://cdn.example.test/native.mp4"}}),
            ),
            FakeTransport::json_response(
                200,
                serde_json::json!({"video":{"url":"https://cdn.example.test/big.mp4"}}),
            ),
        ]));
        let client = FalVideoClient::new(
            "https://queue.example.test",
            Some("k".into()),
            None,
            fake.clone(),
        )
        .unwrap()
        .with_poll(Duration::ZERO, 5)
        .with_source_resolver(resolver_returning("93.184.216.34"));
        let out = client
            .generate(&VideoGenRequest {
                prompt: "waves".into(),
                upscale: Some(true),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(out.video, "https://cdn.example.test/big.mp4");
        assert!(out.upscaled);
        let captured = fake.captured();
        assert_eq!(
            captured[1].url,
            "https://queue.example.test/fal-ai/seedvr/upscale/video"
        );

        // Verbatim endpoint-like model id submits as-is.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"video":{"url":"https://cdn.example.test/custom.mp4"}}),
        )]));
        let client = FalVideoClient::new(
            "https://queue.example.test",
            Some("k".into()),
            None,
            fake.clone(),
        )
        .unwrap();
        let out = client
            .generate(&VideoGenRequest {
                prompt: "custom".into(),
                model: Some("acme/custom-video/v1".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(out.video, "https://cdn.example.test/custom.mp4");
        assert_eq!(
            fake.captured()[0].url,
            "https://queue.example.test/acme/custom-video/v1"
        );

        // Empty prompt refused pre-transport.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![]));
        let client = FalVideoClient::new(
            "https://queue.example.test",
            Some("k".into()),
            None,
            fake.clone(),
        )
        .unwrap();
        assert!(client.generate(&VideoGenRequest::default()).await.is_err());
        assert!(fake.captured().is_empty());
    }

    #[tokio::test]
    async fn fal_video_image_input_private_refused_pre_provider() {
        // Regression (hexe R1): the image-to-video input reached the
        // provider unchecked. A privately-resolved source is refused
        // before any provider request is sent.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![]));
        let client = FalVideoClient::new(
            "https://queue.example.test",
            Some("fal-secret".into()),
            None,
            fake.clone(),
        )
        .unwrap()
        .with_source_resolver(resolver_returning("10.0.0.5"));
        let r = client
            .generate(&VideoGenRequest {
                prompt: "animate".into(),
                model: Some("pixverse-v6".into()),
                image_url: Some("https://i.example.test/dog.png".into()),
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
    }

    #[tokio::test]
    async fn fal_video_upscale_credentialed_input_refused_never_sent() {
        // Regression (hexe R1): the provider-returned native video
        // URL fed the SeedVR upscaler unchecked. A credentialed
        // input is a hard refusal before the upscaler submit.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"video":{"url":"https://user:hunter2@cdn.example.test/native.mp4"}}),
        )]));
        let client = FalVideoClient::new(
            "https://queue.example.test",
            Some("k".into()),
            None,
            fake.clone(),
        )
        .unwrap()
        .with_poll(Duration::ZERO, 5)
        .with_source_resolver(resolver_returning("93.184.216.34"));
        let r = client
            .generate(&VideoGenRequest {
                prompt: "waves".into(),
                upscale: Some(true),
                ..Default::default()
            })
            .await;
        assert!(
            matches!(r, Err(MediaError::InvalidArgument(ref m)) if m.contains("userinfo")),
            "got {r:?}"
        );
        let captured = fake.captured();
        assert_eq!(captured.len(), 1, "native submit only: {captured:?}");
        assert!(
            captured.iter().all(|req| !req.url.contains("seedvr")),
            "upscaler must never be called with the refused input: {captured:?}"
        );
        assert!(
            !format!("{r:?}").contains("hunter2"),
            "credentials must never surface: {r:?}"
        );
    }
}
