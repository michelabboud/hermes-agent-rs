//! `video_generate` tool: text/image-to-video through the configured
//! provider, ported from Python `tools/video_generation_tool.py` +
//! `agent/video_gen_provider.py` response contracts.
//!
//! Implemented providers (this build): `fal` (queue submit -> poll ->
//! result URL, optional SeedVR upscale), `deepinfra`
//! (OpenAI-compatible create -> poll -> delivery URL or authenticated
//! content download; see `deepinfra`), `openrouter`
//! (live-catalogue-clamped create -> poll -> authenticated content
//! download at the configured origin; see `openrouter`), and `xai`
//! (submit-once with idempotency key -> poll -> validated result
//! URL at the configured origin; see `xai`). Video edit/extend
//! live on the dedicated `xai_video_edit` / `xai_video_extend`
//! tools (same xAI endpoint; see `xai`); the Nous managed gateway
//! (`nous`, which upstream forbids silently falling back from) is
//! a named `unsupported_provider` refusal at call time —
//! never fake success. Selection mirrors upstream `video_gen.provider`: the
//! registering layer resolves keys/bases/models into
//! [`VideoGenToolConfig`]; this crate never reads env or config, and keys
//! never appear in envelopes. The backend/model are user configuration,
//! never agent choice (upstream ruling): a `model` agent arg is ignored
//! in favour of the configured family pin.
//!
//! Envelopes mirror upstream `success_response` / `error_response`:
//! `{success, video, model, prompt, modality, aspect_ratio, duration,
//! provider}` (+ `endpoint`/`upscaled` extras) or the error shape with
//! `video: null`. Local source paths are inlined to data URLs only from
//! under `profile_home`; delivery videos are cached best-effort under
//! `cache_dir/generated/videos/` (bare URL only on post-validation
//! fetch failure — guard-refused delivery URLs and unresolved
//! hosts (`validation-incomplete`) fail closed, never bare-URL
//! success).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use hermes_contracts::ToolSpec;
use hermes_media::MediaError;
use hermes_media::image_gen::{
    DEEPINFRA_DEFAULT_BASE_URL, FAL_DEFAULT_BASE_URL, FAL_POLL_INTERVAL, FAL_VIDEO_MAX_POLLS,
};
use hermes_media::media_files::{GENERATED_VIDEO_KIND, save_bytes};
use hermes_media::transport::HttpTransport;
use hermes_media::video::{VideoGenProvider, VideoGenRequest};
use hermes_media::video_gen::{
    FalVideoClient, FalVideoFamily, VIDEO_DOWNLOAD_MAX_BYTES, resolve_fal_video_family,
};
use serde_json::{Value, json};

use crate::image_generate::{
    DownloadOutcome, ProviderEndpoint, download_best_effort, ensure_dir_confined,
    inline_local_sources, safe_prefix, validate_cache_confined,
};
use crate::registry::{HermesToolRegistry, RegistrationOptions, ToolHandler, handler_fn};

mod deepinfra;
mod openrouter;
mod xai;

use deepinfra::{
    DEEPINFRA_MAX_POLLS, DEEPINFRA_POLL_INTERVAL, DeepInfraOutput, DeepInfraVideoClient,
    DeepInfraVideoRequest,
};
use openrouter::{
    OPENROUTER_DEFAULT_BASE_URL, OPENROUTER_POLL_DEADLINE, OPENROUTER_POLL_INTERVAL,
    OpenRouterCatalogCache, OpenRouterError, OpenRouterVideoClient, OpenRouterVideoRequest,
};
use xai::{
    XAI_DEFAULT_BASE_URL, XAI_POLL_DEADLINE, XAI_POLL_INTERVAL, XaiError, XaiVideoClient,
    XaiVideoEditRequest, XaiVideoRequest,
};

use crate::image_generate::xai::{XaiStorageConfig, ensure_xai_storage_first_use_notice};

/// Canonical (upstream) tool name.
pub const VIDEO_GENERATE_NAME: &str = "video_generate";
/// Canonical (upstream) xAI video-edit tool name.
pub const XAI_VIDEO_EDIT_NAME: &str = "xai_video_edit";
/// Canonical (upstream) xAI video-extend tool name.
pub const XAI_VIDEO_EXTEND_NAME: &str = "xai_video_extend";
/// Providers this build actually implements for video.
pub const IMPLEMENTED_VIDEO_PROVIDERS: [&str; 4] = ["fal", "deepinfra", "openrouter", "xai"];
/// Upstream video providers deliberately not ported here.
pub const UNSUPPORTED_VIDEO_PROVIDERS: [&str; 1] = ["nous"];
/// Delivery-video download timeout (upstream `save_url_video` timeout).
pub const VIDEO_DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(180);

/// Resolved video tool configuration (see module docs). `providers` maps
/// names to endpoints; `fal`, `deepinfra`, `openrouter` and `xai` are honoured by this build.
#[derive(Clone)]
pub struct VideoGenToolConfig {
    /// Provider name -> resolved endpoint.
    pub providers: HashMap<String, ProviderEndpoint>,
    /// `video_gen.provider` selection; `None` falls back to `fal`.
    pub default_provider: Option<String>,
    /// HTTP transport for provider calls and delivery downloads.
    pub transport: Arc<dyn HttpTransport>,
    /// Profile cache root; writes go under `generated/videos/` inside it.
    pub cache_dir: PathBuf,
    /// Profile home confining local source reads and cache writes.
    pub profile_home: PathBuf,
    /// FAL queue poll cadence (tests shrink to zero).
    pub poll_interval: Duration,
    /// FAL queue poll budget (tests shrink).
    pub max_polls: usize,
    /// DeepInfra poll cadence (tests shrink to zero).
    pub deepinfra_poll_interval: Duration,
    /// DeepInfra poll budget (tests shrink).
    pub deepinfra_max_polls: usize,
    /// OpenRouter poll cadence (tests shrink to zero).
    pub openrouter_poll_interval: Duration,
    /// OpenRouter poll deadline (tests shrink).
    pub openrouter_poll_deadline: Duration,
    /// xAI poll cadence (tests shrink to zero).
    pub xai_poll_interval: Duration,
    /// xAI poll deadline (tests shrink).
    pub xai_poll_deadline: Duration,
    /// OpenRouter live-catalogue cache (300s TTL, shared across calls).
    pub(crate) openrouter_catalog_cache: Arc<OpenRouterCatalogCache>,
    /// DNS resolver for provider-returned result URLs; `None` uses the
    /// system resolver ([`crate::url_guard::validate_public_https_url`]).
    pub dns_resolver: Option<Arc<crate::url_guard::DnsResolver>>,
    /// Resolved xAI Imagine public-storage opt-in
    /// (`video_gen.xai.storage`); default disabled (privacy).
    pub xai_storage: XaiStorageConfig,
}

impl VideoGenToolConfig {
    /// Production defaults: upstream poll cadence/budget (900s deadline).
    pub fn new(
        providers: HashMap<String, ProviderEndpoint>,
        transport: Arc<dyn HttpTransport>,
        cache_dir: PathBuf,
        profile_home: PathBuf,
    ) -> Self {
        Self {
            providers,
            default_provider: None,
            transport,
            cache_dir,
            profile_home,
            poll_interval: FAL_POLL_INTERVAL,
            max_polls: FAL_VIDEO_MAX_POLLS,
            deepinfra_poll_interval: DEEPINFRA_POLL_INTERVAL,
            deepinfra_max_polls: DEEPINFRA_MAX_POLLS,
            openrouter_poll_interval: OPENROUTER_POLL_INTERVAL,
            openrouter_poll_deadline: OPENROUTER_POLL_DEADLINE,
            xai_poll_interval: XAI_POLL_INTERVAL,
            xai_poll_deadline: XAI_POLL_DEADLINE,
            openrouter_catalog_cache: Arc::new(OpenRouterCatalogCache::new()),
            dns_resolver: None,
            xai_storage: XaiStorageConfig::default(),
        }
    }
}

/// Tool schema for one FAL family (upstream dynamic schema subset:
/// capability-gated args advertised only when the family honours them).
pub fn video_generate_spec_for(family: &FalVideoFamily) -> ToolSpec {
    let mut properties = serde_json::Map::new();
    properties.insert(
        "prompt".into(),
        json!({
            "type": "string",
            "description": "Text instruction describing the desired video, motion, subject, style, camera movement, etc."
        }),
    );
    if family.image_endpoint.is_some() {
        properties.insert(
            "image_url".into(),
            json!({
                "type": "string",
                "description": "Still image to animate (image-to-video): a public HTTPS URL or a local file path. Omit for text-to-video."
            }),
        );
    }
    let mut duration = json!({
        "type": "integer",
        "description": "Desired video duration in seconds. Providers clamp to their supported range. Omit for the provider default."
    });
    if let Some((lo, hi)) = family.durations {
        duration["minimum"] = json!(lo);
        duration["maximum"] = json!(hi);
        duration["description"] =
            json!("Video duration in seconds. Omit for the provider default.");
    }
    properties.insert("duration".into(), duration);
    let mut aspect = json!({
        "type": "string",
        "description": "Output aspect ratio.",
        "default": "16:9"
    });
    if let Some(allowed) = family.aspect_ratios {
        aspect["enum"] = json!(allowed);
    } else {
        aspect["enum"] = json!(["16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "21:9"]);
    }
    properties.insert("aspect_ratio".into(), aspect);
    let mut resolution = json!({
        "type": "string",
        "description": "Output resolution.",
        "default": "720p"
    });
    if let Some(allowed) = family.resolutions {
        resolution["enum"] = json!(allowed);
    } else {
        resolution["enum"] = json!(["480p", "540p", "720p", "768p", "1080p"]);
    }
    properties.insert("resolution".into(), resolution);
    if family.negative {
        properties.insert(
            "negative_prompt".into(),
            json!({"type": "string", "description": "Content to avoid in the output."}),
        );
    }
    if family.audio {
        properties.insert(
            "audio".into(),
            json!({
                "type": "boolean",
                "description": "Enable native audio generation (affects pricing tier)."
            }),
        );
    }
    if family.seed {
        properties.insert(
            "seed".into(),
            json!({"type": "integer", "description": "Seed for reproducible outputs."}),
        );
    }
    properties.insert(
        "upscale".into(),
        json!({
            "type": "boolean",
            "description": "High-resolution pass via the backend's video upscaler (~2x, extra cost/latency). Omit for native resolution."
        }),
    );
    ToolSpec {
        name: VIDEO_GENERATE_NAME.to_string(),
        description: "Generate video from text or a still image (configured model). Pass `image_url` to animate an image. Video edit/extend workflows are not part of this unified surface. The backend and model family are user-configured; the agent does not pick them. Long-running generations may take 30 seconds to several minutes — the call blocks until the video is ready.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": Value::Object(properties),
            "required": ["prompt"]
        }),
    }
}

/// Static base schema (prompt/duration/aspect/resolution only); the
/// registered schema comes from [`video_generate_spec_for`].
pub fn video_generate_spec() -> ToolSpec {
    let (_, family) = resolve_fal_video_family(None, None);
    let mut spec = video_generate_spec_for(&family);
    if let Value::Object(params) = &mut spec.parameters
        && let Some(Value::Object(props)) = params.get_mut("properties")
    {
        props.retain(|k, _| {
            ["prompt", "duration", "aspect_ratio", "resolution"].contains(&k.as_str())
        });
    }
    spec
}

/// Tool schema for `xai_video_edit` (upstream `_xai_video_schema`):
/// `prompt` and `video_url` required; no duration argument (edit
/// always sends its 8s default).
pub fn xai_video_edit_spec() -> ToolSpec {
    xai_video_edit_extend_spec("edit")
}

/// Tool schema for `xai_video_extend` (upstream `_xai_video_schema`):
/// `prompt` and `video_url` required, `duration` optional on
/// extend only (default 6, clamped 1..10).
pub fn xai_video_extend_spec() -> ToolSpec {
    xai_video_edit_extend_spec("extend")
}

fn xai_video_edit_extend_spec(operation: &str) -> ToolSpec {
    let is_extend = operation == "extend";
    let mut properties = serde_json::Map::new();
    properties.insert(
        "prompt".into(),
        json!({
            "type": "string",
            "description": if is_extend {
                "Text instruction describing how the clip should continue beyond its current end."
            } else {
                "Text instruction describing the desired edit (restyle, subject/scene/camera change, etc.)."
            }
        }),
    );
    properties.insert(
        "video_url".into(),
        json!({
            "type": "string",
            "description": "Public HTTPS MP4 URL of the source video (e.g. the `video`/`public_url` from a prior Imagine result). Local file paths are not accepted."
        }),
    );
    if is_extend {
        properties.insert(
            "duration".into(),
            json!({
                "type": "integer",
                "description": "Seconds to add. Omit for the 6s default; clamped to 1-10.",
                "minimum": 1,
                "maximum": 10
            }),
        );
    }
    ToolSpec {
        name: if is_extend {
            XAI_VIDEO_EXTEND_NAME.to_string()
        } else {
            XAI_VIDEO_EDIT_NAME.to_string()
        },
        description: if is_extend {
            "Extend an existing video with xAI Imagine: pass a public HTTPS MP4 `video_url` and a `prompt` describing the continuation, plus optional `duration` seconds to add (default 6, clamped 1-10). Long-running extensions may take 30 seconds to several minutes — the call blocks until the extended video is ready.".to_string()
        } else {
            "Edit an existing video with xAI Imagine: pass a public HTTPS MP4 `video_url` and a `prompt` describing the edit. Long-running edits may take 30 seconds to several minutes — the call blocks until the edited video is ready.".to_string()
        },
        parameters: json!({
            "type": "object",
            "properties": Value::Object(properties),
            "required": ["prompt", "video_url"]
        }),
    }
}

impl HermesToolRegistry {
    /// Register `video_generate` over resolved `config`.
    pub fn register_video_generate(
        &self,
        config: VideoGenToolConfig,
    ) -> hermes_contracts::ContractsResult<()> {
        let provider = config
            .default_provider
            .as_deref()
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .unwrap_or("fal")
            .to_ascii_lowercase();
        let family = if provider == "deepinfra" {
            deepinfra::deepinfra_family()
        } else if provider == "xai" {
            xai::xai_family()
        } else if provider == "openrouter" {
            let model_pin = config
                .providers
                .get(&provider)
                .and_then(|e| e.model.as_deref());
            openrouter::openrouter_family(model_pin)
        } else {
            let model_pin = config
                .providers
                .get(&provider)
                .and_then(|e| e.model.as_deref());
            let (_, family) = resolve_fal_video_family(None, model_pin);
            family
        };
        self.register_with_handler_opts(
            video_generate_spec_for(&family),
            video_generate_handler(config),
            RegistrationOptions {
                parallel_safe: true,
            },
        )
    }

    /// Register `xai_video_edit` over resolved `config` (same
    /// unkeyed-refusal contract as `video_generate`: the handler
    /// answers `auth_required` until an xAI key is configured).
    pub fn register_xai_video_edit(
        &self,
        config: VideoGenToolConfig,
    ) -> hermes_contracts::ContractsResult<()> {
        self.register_with_handler_opts(
            xai_video_edit_spec(),
            xai_video_edit_handler(config),
            RegistrationOptions {
                parallel_safe: true,
            },
        )
    }

    /// Register `xai_video_extend` over resolved `config` (same
    /// unkeyed-refusal contract as `video_generate`).
    pub fn register_xai_video_extend(
        &self,
        config: VideoGenToolConfig,
    ) -> hermes_contracts::ContractsResult<()> {
        self.register_with_handler_opts(
            xai_video_extend_spec(),
            xai_video_extend_handler(config),
            RegistrationOptions {
                parallel_safe: true,
            },
        )
    }
}

/// Build the `video_generate` handler.
pub fn video_generate_handler(config: VideoGenToolConfig) -> ToolHandler {
    handler_fn(move |args: Value| {
        let config = config.clone();
        async move { Ok(video_generate_payload(&config, &args).await) }
    })
}

/// Build the `xai_video_edit` handler.
pub fn xai_video_edit_handler(config: VideoGenToolConfig) -> ToolHandler {
    handler_fn(move |args: Value| {
        let config = config.clone();
        async move { Ok(xai_video_edit_extend_payload(&config, &args, "edit").await) }
    })
}

/// Build the `xai_video_extend` handler.
pub fn xai_video_extend_handler(config: VideoGenToolConfig) -> ToolHandler {
    handler_fn(move |args: Value| {
        let config = config.clone();
        async move { Ok(xai_video_edit_extend_payload(&config, &args, "extend").await) }
    })
}

/// Upstream `error_response` shape for video.
fn video_error(
    error: &str,
    error_type: &str,
    provider: &str,
    model: &str,
    prompt: &str,
    aspect: &str,
) -> Value {
    json!({
        "success": false,
        "video": Value::Null,
        "error": error,
        "error_type": error_type,
        "model": model,
        "prompt": prompt,
        "aspect_ratio": aspect,
        "provider": provider,
    })
}

/// Python `_coerce_int`: numbers truncate, parseable strings count,
/// anything else (incl. absent/empty) is `None`.
fn coerce_opt_int(value: Option<&Value>) -> Option<i64> {
    match value {
        Some(Value::Number(n)) => n.as_i64().or_else(|| n.as_f64().map(|f| f.trunc() as i64)),
        Some(Value::String(s)) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

/// Python `_coerce_bool`: bools pass through; known words parse.
fn coerce_opt_bool(value: Option<&Value>) -> Option<bool> {
    match value {
        Some(Value::Bool(b)) => Some(*b),
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Some(true),
            "false" | "0" | "no" | "off" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

fn arg_string(args: &Value, key: &str) -> Option<String> {
    args.get(key).and_then(Value::as_str).map(str::to_string)
}

fn arg_ref_list(args: &Value, key: &str) -> Vec<String> {
    match args.get(key) {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

fn configured_list(config: &VideoGenToolConfig) -> String {
    if config.providers.is_empty() {
        "none".to_string()
    } else {
        let mut names: Vec<&str> = config.providers.keys().map(String::as_str).collect();
        names.sort_unstable();
        names.join(", ")
    }
}

/// Map a media error to upstream video `error_type` names.
fn map_media_error(error: &MediaError) -> (&'static str, String) {
    let message = error.to_string();
    match error {
        MediaError::InvalidArgument(_) => ("invalid_argument", message),
        MediaError::Unsupported(_) => ("modality_unsupported", message),
        MediaError::HttpStatus { .. } | MediaError::Transport { .. } => ("api_error", message),
        MediaError::InvalidResponse { detail, .. } => {
            if detail.contains("did not finish within") {
                ("timeout", message)
            } else if detail.contains("no video URL") {
                ("empty_response", message)
            } else {
                ("invalid_response", message)
            }
        }
        MediaError::Io(_) | MediaError::ForeignDatabase(_) => ("io_error", message),
        MediaError::SidecarMissing { .. } | MediaError::SidecarFailed { .. } => {
            ("api_error", message)
        }
    }
}
/// Upstream `_handle_video_generate` order: source confinement/inlining
/// -> coercion/validation -> provider dispatch -> materialise.
async fn video_generate_payload(config: &VideoGenToolConfig, args: &Value) -> Value {
    let prompt = arg_string(args, "prompt")
        .unwrap_or_default()
        .trim()
        .to_string();
    let aspect_raw = arg_string(args, "aspect_ratio")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "16:9".to_string());
    let resolution_raw = arg_string(args, "resolution")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "720p".to_string());

    // Source confinement/inlining first (mirrors the tool chokepoint):
    // local paths become data URLs under profile confinement; reference
    // images ride along for providers that honour them (FAL ignores them).
    let mut raw_sources: Vec<String> = Vec::new();
    if let Some(u) = arg_string(args, "image_url").filter(|s| !s.trim().is_empty()) {
        raw_sources.push(u);
    }
    raw_sources.extend(arg_ref_list(args, "reference_image_urls"));
    let had_image_url = !raw_sources.is_empty()
        && arg_string(args, "image_url").is_some_and(|s| !s.trim().is_empty());
    let inlined = match inline_local_sources(&config.profile_home, &raw_sources).await {
        Ok(v) => v,
        Err(message) => {
            return video_error(&message, "io_error", "", "", &prompt, &aspect_raw);
        }
    };
    let (image_source, ref_sources): (Option<String>, Vec<String>) = if inlined.is_empty() {
        (None, Vec::new())
    } else if had_image_url {
        (Some(inlined[0].clone()), inlined[1..].to_vec())
    } else {
        (None, inlined)
    };

    let duration = coerce_opt_int(args.get("duration"));
    let seed = coerce_opt_int(args.get("seed"));
    let negative_prompt = arg_string(args, "negative_prompt")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let audio = coerce_opt_bool(args.get("audio"));
    let upscale = coerce_opt_bool(args.get("upscale"));

    if prompt.is_empty() {
        return video_error(
            "prompt is required for video generation",
            "invalid_argument",
            "",
            "",
            "",
            &aspect_raw,
        );
    }
    if args.get("operation").is_some() || args.get("video_url").is_some() {
        return video_error(
            "video_generate only supports text-to-video, image-to-video, and reference-to-video; use a provider-specific tool for video edit/extend",
            "invalid_argument",
            "",
            "",
            &prompt,
            &aspect_raw,
        );
    }

    // Provider selection: compat `provider` arg -> configured default ->
    // fal fallback. Unimplemented providers are named refusals.
    let wanted = arg_string(args, "provider")
        .map(|p| p.trim().to_ascii_lowercase())
        .filter(|p| !p.is_empty())
        .or_else(|| {
            config
                .default_provider
                .as_deref()
                .map(|p| p.trim().to_ascii_lowercase())
                .filter(|p| !p.is_empty())
        })
        .unwrap_or_else(|| "fal".to_string());
    if wanted == "nous" {
        return video_error(
            &format!(
                "video_gen.provider='nous' selects the managed Nous gateway, which is not wired in this build (it never falls back to a direct FAL_KEY). Implemented providers: fal, deepinfra, openrouter, xai. Configured providers: {}.",
                configured_list(config)
            ),
            "unsupported_provider",
            "nous",
            "",
            &prompt,
            &aspect_raw,
        );
    }
    if wanted != "fal" && wanted != "deepinfra" && wanted != "openrouter" && wanted != "xai" {
        let known = UNSUPPORTED_VIDEO_PROVIDERS.contains(&wanted.as_str());
        return video_error(
            &format!(
                "video_gen.provider='{wanted}' is not implemented in this build. Implemented providers: fal, deepinfra, openrouter, xai. Configured providers: {}. Upstream providers not ported: nous. Video edit/extend operations are likewise not part of this tool.",
                configured_list(config)
            ),
            if known {
                "unsupported_provider"
            } else {
                "provider_not_registered"
            },
            &wanted,
            "",
            &prompt,
            &aspect_raw,
        );
    }
    if wanted == "deepinfra" {
        return deepinfra_video_payload(
            config,
            &prompt,
            &aspect_raw,
            &resolution_raw,
            duration,
            seed,
            negative_prompt,
            image_source,
        )
        .await;
    }
    if wanted == "openrouter" {
        return openrouter_video_payload(
            config,
            &prompt,
            &aspect_raw,
            &resolution_raw,
            duration,
            seed,
            audio,
            image_source,
            ref_sources,
        )
        .await;
    }
    if wanted == "xai" {
        return xai_video_payload(
            config,
            &prompt,
            &aspect_raw,
            &resolution_raw,
            duration,
            image_source,
            ref_sources,
        )
        .await;
    }
    let Some(endpoint) = config.providers.get("fal") else {
        return video_error(
            "FAL_KEY is not configured for provider 'fal'. Implemented providers: fal, deepinfra, openrouter, xai. Configured providers: none. Configure the key via `hermes tools` -> Video Generation -> FAL or `hermes setup`.",
            "auth_required",
            "fal",
            "",
            &prompt,
            &aspect_raw,
        );
    };
    let key_ready = endpoint
        .api_key
        .as_deref()
        .is_some_and(|k| !k.trim().is_empty());
    if !key_ready {
        return video_error(
            &format!(
                "FAL_KEY is not set for provider 'fal'. Implemented providers: fal, deepinfra, openrouter, xai. Configured providers: {}. Configure the key via `hermes tools` -> Video Generation or `hermes setup`.",
                configured_list(config)
            ),
            "auth_required",
            "fal",
            "",
            &prompt,
            &aspect_raw,
        );
    }
    if let Err(message) = validate_cache_confined(&config.profile_home, &config.cache_dir).await {
        return video_error(&message, "io_error", "fal", "", &prompt, &aspect_raw);
    }
    let base = if endpoint.base_url.trim().is_empty() {
        FAL_DEFAULT_BASE_URL.to_string()
    } else {
        endpoint.base_url.trim().to_string()
    };
    let client = match FalVideoClient::new(
        &base,
        endpoint.api_key.clone(),
        endpoint.model.clone(),
        config.transport.clone(),
    ) {
        Ok(c) => {
            let c = c.with_poll(config.poll_interval, config.max_polls);
            match &config.dns_resolver {
                Some(resolver) => c.with_source_resolver(resolver.clone()),
                None => c,
            }
        }
        Err(e) => {
            let (et, msg) = map_media_error(&e);
            return video_error(&msg, et, "fal", "", &prompt, &aspect_raw);
        }
    };
    let request = VideoGenRequest {
        prompt: prompt.clone(),
        model: endpoint.model.clone(),
        image_url: image_source,
        duration,
        aspect_ratio: Some(aspect_raw.clone()),
        resolution: Some(resolution_raw),
        negative_prompt,
        audio,
        seed,
        reference_image_urls: ref_sources,
        upscale,
    };
    let result = match client.generate(&request).await {
        Ok(r) => r,
        Err(e) => {
            let (et, msg) = map_media_error(&e);
            return video_error(&msg, et, "fal", "", &prompt, &aspect_raw);
        }
    };

    // Cache the delivery video best-effort; bare URL on fetch
    // failure only. A guard refusal fails closed (named refusal,
    // never the unvalidated URL).
    let video_ref: String = match materialise_url_video(
        config,
        "fal",
        &result.model,
        &prompt,
        &aspect_raw,
        &result.video,
    )
    .await
    {
        Ok(video_ref) => video_ref,
        Err(envelope) => return envelope,
    };

    let mut payload = json!({
        "success": true,
        "video": video_ref,
        "model": result.model,
        "prompt": prompt,
        "modality": result.modality,
        "aspect_ratio": result.aspect_ratio,
        "duration": result.duration,
        "provider": "fal",
        "endpoint": result.endpoint,
        "upscaled": result.upscaled,
    });
    if result.upscaled {
        payload["upscale_factor"] = json!(2);
    }
    payload
}

/// Cache a provider delivery URL best-effort through the guarded
/// downloader (no bearer ever rides it): bare URL on post-validation
/// fetch failure only; a guard refusal fails closed with its named
/// envelope, never the unvalidated URL.
async fn materialise_url_video(
    config: &VideoGenToolConfig,
    provider: &str,
    model: &str,
    prompt: &str,
    aspect_raw: &str,
    url: &str,
) -> Result<String, Value> {
    match download_best_effort(
        config.transport.as_ref(),
        url,
        VIDEO_DOWNLOAD_MAX_BYTES,
        VIDEO_DOWNLOAD_TIMEOUT,
        "video",
        config.dns_resolver.as_deref(),
    )
    .await
    {
        DownloadOutcome::Delivered(bytes, ext) => {
            let dir = config.cache_dir.join(GENERATED_VIDEO_KIND);
            // Cache-write failures are fetch-class: the URL passed
            // the guard, so the bare-URL fallback stands.
            if ensure_dir_confined(&config.profile_home, &dir)
                .await
                .is_err()
            {
                Ok(url.to_string())
            } else {
                let prefix = safe_prefix(provider, model, "video");
                match save_bytes(&dir, &prefix, &ext, &bytes) {
                    Ok(path) => Ok(path.to_string_lossy().into_owned()),
                    Err(_) => Ok(url.to_string()),
                }
            }
        }
        DownloadOutcome::FetchFailed(_) => Ok(url.to_string()),
        DownloadOutcome::GuardRefused(reason) => Err(video_error(
            &format!(
                "generated video delivery URL refused by SSRF guard ({reason}); refusing to return the unvalidated URL"
            ),
            "guard_refused",
            provider,
            model,
            prompt,
            aspect_raw,
        )),
    }
}

/// DeepInfra dispatch (upstream `DeepInfraVideoGenProvider`): resolve
/// the model (configured pin, else first live-catalogue `video-gen`
/// id; neither -> `no_model` before any generation request), create +
/// poll, then materialise through the media cache — `data[].url` via
/// the guarded downloader without bearer, authenticated content
/// bytes saved directly.
#[allow(clippy::too_many_arguments)]
async fn deepinfra_video_payload(
    config: &VideoGenToolConfig,
    prompt: &str,
    aspect_raw: &str,
    resolution_raw: &str,
    duration: Option<i64>,
    seed: Option<i64>,
    negative_prompt: Option<String>,
    image_source: Option<String>,
) -> Value {
    let Some(endpoint) = config.providers.get("deepinfra") else {
        return video_error(
            "DEEPINFRA_API_KEY is not configured for provider 'deepinfra'. Implemented providers: fal, deepinfra, openrouter, xai. Configured providers: none. Configure the key via `hermes tools` -> Video Generation -> DeepInfra or `hermes setup`.",
            "auth_required",
            "deepinfra",
            "",
            prompt,
            aspect_raw,
        );
    };
    let key_ready = endpoint
        .api_key
        .as_deref()
        .is_some_and(|k| !k.trim().is_empty());
    if !key_ready {
        return video_error(
            &format!(
                "DEEPINFRA_API_KEY is not set for provider 'deepinfra'. Implemented providers: fal, deepinfra, openrouter, xai. Configured providers: {}. Configure the key via `hermes tools` -> Video Generation or `hermes setup`.",
                configured_list(config)
            ),
            "auth_required",
            "deepinfra",
            "",
            prompt,
            aspect_raw,
        );
    }
    if let Err(message) = validate_cache_confined(&config.profile_home, &config.cache_dir).await {
        return video_error(&message, "io_error", "deepinfra", "", prompt, aspect_raw);
    }
    let base = if endpoint.base_url.trim().is_empty() {
        DEEPINFRA_DEFAULT_BASE_URL.to_string()
    } else {
        endpoint.base_url.trim().to_string()
    };
    let client = match DeepInfraVideoClient::new(
        &base,
        endpoint.api_key.clone(),
        endpoint.model.clone(),
        config.transport.clone(),
    ) {
        Ok(c) => c.with_poll(config.deepinfra_poll_interval, config.deepinfra_max_polls),
        Err(e) => {
            let (et, msg) = map_media_error(&e);
            return video_error(&msg, et, "deepinfra", "", prompt, aspect_raw);
        }
    };
    let Some(model) = client.resolve_model().await else {
        return video_error(
            "no deepinfra video model available (live catalog empty?)",
            "no_model",
            "deepinfra",
            "",
            prompt,
            aspect_raw,
        );
    };
    let request = DeepInfraVideoRequest {
        prompt: prompt.to_string(),
        image_url: image_source,
        duration,
        aspect_ratio: aspect_raw.to_string(),
        resolution: resolution_raw.to_string(),
        negative_prompt,
        seed,
    };
    let result = match client.generate(&model, &request).await {
        Ok(r) => r,
        Err(e) => {
            let (et, msg) = map_media_error(&e);
            return video_error(&msg, et, "deepinfra", &model, prompt, aspect_raw);
        }
    };

    let video_ref = match result.output {
        DeepInfraOutput::Url(url) => {
            match materialise_url_video(
                config,
                "deepinfra",
                &result.model,
                prompt,
                aspect_raw,
                &url,
            )
            .await
            {
                Ok(video_ref) => video_ref,
                Err(envelope) => return envelope,
            }
        }
        DeepInfraOutput::Bytes(bytes, ext) => {
            let dir = config.cache_dir.join(GENERATED_VIDEO_KIND);
            let save_err = |detail: String| {
                video_error(
                    &format!(
                        "deepinfra video job succeeded but no output could be retrieved: {detail}"
                    ),
                    "empty_response",
                    "deepinfra",
                    &result.model,
                    prompt,
                    aspect_raw,
                )
            };
            if let Err(message) = ensure_dir_confined(&config.profile_home, &dir).await {
                return save_err(message);
            }
            let prefix = safe_prefix("deepinfra", &result.model, "video");
            match save_bytes(&dir, &prefix, &ext, &bytes) {
                Ok(path) => path.to_string_lossy().into_owned(),
                Err(e) => return save_err(e.to_string()),
            }
        }
    };

    json!({
        "success": true,
        "video": video_ref,
        "model": result.model,
        "prompt": prompt,
        "modality": result.modality,
        "aspect_ratio": result.aspect_ratio,
        "duration": result.duration,
        "provider": "deepinfra",
        "endpoint": "",
        "upscaled": false,
    })
}

/// OpenRouter dispatch (upstream `OpenRouterVideoGenProvider`):
/// resolve the model (configured pin, else `minimax/hailuo-3-max`),
/// clamp against the live catalogue entry, create + poll, then
/// save the authenticated content download through the media
/// cache. Vendor unsigned links are never followed.
#[allow(clippy::too_many_arguments)]
async fn openrouter_video_payload(
    config: &VideoGenToolConfig,
    prompt: &str,
    aspect_raw: &str,
    resolution_raw: &str,
    duration: Option<i64>,
    seed: Option<i64>,
    audio: Option<bool>,
    image_source: Option<String>,
    ref_sources: Vec<String>,
) -> Value {
    let Some(endpoint) = config.providers.get("openrouter") else {
        return video_error(
            "OPENROUTER_API_KEY is not configured for provider 'openrouter'. Implemented providers: fal, deepinfra, openrouter, xai. Configured providers: none. Configure the key via `hermes tools` -> Video Generation -> OpenRouter or `hermes setup`.",
            "auth_required",
            "openrouter",
            "",
            prompt,
            aspect_raw,
        );
    };
    let key_ready = endpoint
        .api_key
        .as_deref()
        .is_some_and(|k| !k.trim().is_empty());
    if !key_ready {
        return video_error(
            &format!(
                "OPENROUTER_API_KEY is not set for provider 'openrouter'. Implemented providers: fal, deepinfra, openrouter, xai. Configured providers: {}. Configure the key via `hermes tools` -> Video Generation or `hermes setup`.",
                configured_list(config)
            ),
            "auth_required",
            "openrouter",
            "",
            prompt,
            aspect_raw,
        );
    }
    if let Err(message) = validate_cache_confined(&config.profile_home, &config.cache_dir).await {
        return video_error(&message, "io_error", "openrouter", "", prompt, aspect_raw);
    }
    let base = if endpoint.base_url.trim().is_empty() {
        OPENROUTER_DEFAULT_BASE_URL.to_string()
    } else {
        endpoint.base_url.trim().to_string()
    };
    let client = match OpenRouterVideoClient::new(
        &base,
        endpoint.api_key.clone(),
        endpoint.model.clone(),
        config.transport.clone(),
        config.openrouter_catalog_cache.clone(),
        config.dns_resolver.clone(),
    ) {
        Ok(c) => c.with_poll(
            config.openrouter_poll_interval,
            config.openrouter_poll_deadline,
        ),
        Err(e) => {
            let (et, msg) = map_media_error(&e);
            return video_error(&msg, et, "openrouter", "", prompt, aspect_raw);
        }
    };
    let model = client.resolve_model();
    let request = OpenRouterVideoRequest {
        prompt: prompt.to_string(),
        image_url: image_source,
        reference_image_urls: ref_sources,
        duration,
        aspect_ratio: aspect_raw.to_string(),
        resolution: resolution_raw.to_string(),
        audio,
        seed,
    };
    let result = match client.generate(&model, &request).await {
        Ok(r) => r,
        Err(OpenRouterError::GuardRefused(reason)) => {
            return video_error(
                &format!(
                    "openrouter video content redirect refused by SSRF guard ({reason}); refusing to download"
                ),
                "guard_refused",
                "openrouter",
                &model,
                prompt,
                aspect_raw,
            );
        }
        Err(OpenRouterError::Media(e)) => {
            let (et, msg) = map_media_error(&e);
            return video_error(&msg, et, "openrouter", &model, prompt, aspect_raw);
        }
    };

    let dir = config.cache_dir.join(GENERATED_VIDEO_KIND);
    let save_err = |detail: String| {
        video_error(
            &format!("openrouter video job succeeded but no output could be retrieved: {detail}"),
            "empty_response",
            "openrouter",
            &result.model,
            prompt,
            aspect_raw,
        )
    };
    if let Err(message) = ensure_dir_confined(&config.profile_home, &dir).await {
        return save_err(message);
    }
    let prefix = safe_prefix("openrouter", &result.model, "video");
    let video_ref = match save_bytes(&dir, &prefix, &result.ext, &result.bytes) {
        Ok(path) => path.to_string_lossy().into_owned(),
        Err(e) => return save_err(e.to_string()),
    };

    let mut payload = json!({
        "success": true,
        "video": video_ref,
        "model": result.model,
        "prompt": prompt,
        "modality": result.modality,
        "aspect_ratio": result.aspect_ratio,
        "duration": result.duration,
        "provider": "openrouter",
        "endpoint": "",
        "upscaled": false,
        "job_id": result.job_id,
    });
    if let Some(cost) = result.cost {
        payload["cost"] = cost;
    }
    payload
}

/// xAI edit/extend dispatch (upstream `_run_xai_video_tool`):
/// the xAI endpoint/key checks mirror generation; the input URL
/// is validated inside the client before any vendor call. The
/// validated result URL rides the success envelope like
/// generation; allowlisted `file_output` metadata is preserved
/// and raw provider store fields never surface.
async fn xai_video_edit_extend_payload(
    config: &VideoGenToolConfig,
    args: &Value,
    operation: &'static str,
) -> Value {
    let prompt = arg_string(args, "prompt")
        .unwrap_or_default()
        .trim()
        .to_string();
    let video_url = arg_string(args, "video_url").unwrap_or_default();
    let duration = if operation == "extend" {
        coerce_opt_int(args.get("duration"))
    } else {
        None
    };
    let Some(endpoint) = config.providers.get("xai") else {
        return video_error(
            "XAI_API_KEY is not configured for provider 'xai'. Sign in via `hermes auth add xai-oauth` (SuperGrok / Premium+) or set XAI_API_KEY. Implemented providers: fal, deepinfra, openrouter, xai. Configured providers: none. Configure the key via `hermes tools` -> Video Generation -> xAI or `hermes setup`.",
            "auth_required",
            "xai",
            "",
            &prompt,
            "",
        );
    };
    let key_ready = endpoint
        .api_key
        .as_deref()
        .is_some_and(|k| !k.trim().is_empty());
    if !key_ready {
        return video_error(
            &format!(
                "XAI_API_KEY is not set for provider 'xai'. Sign in via `hermes auth add xai-oauth` (SuperGrok / Premium+) or set XAI_API_KEY. Implemented providers: fal, deepinfra, openrouter, xai. Configured providers: {}. Configure the key via `hermes tools` -> Video Generation or `hermes setup`.",
                configured_list(config)
            ),
            "auth_required",
            "xai",
            "",
            &prompt,
            "",
        );
    }
    if config.xai_storage.enabled
        && let Err(message) =
            ensure_xai_storage_first_use_notice(&config.profile_home, "video_gen").await
    {
        return video_error(&message, "io_error", "xai", "", &prompt, "");
    }
    let base = if endpoint.base_url.trim().is_empty() {
        XAI_DEFAULT_BASE_URL.to_string()
    } else {
        endpoint.base_url.trim().to_string()
    };
    let client = match XaiVideoClient::new(
        &base,
        endpoint.api_key.clone(),
        endpoint.model.clone(),
        config.transport.clone(),
    ) {
        Ok(c) => c.with_poll(config.xai_poll_interval, config.xai_poll_deadline),
        Err(e) => {
            let (et, msg) = map_media_error(&e);
            return video_error(&msg, et, "xai", "", &prompt, "");
        }
    };
    let request = XaiVideoEditRequest {
        prompt: prompt.clone(),
        video_url,
        duration,
        storage: config.xai_storage,
    };
    let outcome = if operation == "edit" {
        client.edit(&request, config.dns_resolver.as_deref()).await
    } else {
        client
            .extend(&request, config.dns_resolver.as_deref())
            .await
    };
    let result = match outcome {
        Ok(r) => r,
        Err(XaiError::Rejected {
            message,
            error_type,
            model,
        }) => {
            return video_error(&message, &error_type, "xai", &model, &prompt, "");
        }
        Err(XaiError::Media(e)) => {
            let (et, msg) = map_media_error(&e);
            return video_error(&msg, et, "xai", "", &prompt, "");
        }
    };
    if let Err(class) =
        xai::validate_result_url(&result.video_url, config.dns_resolver.as_deref()).await
    {
        return video_error(
            &format!(
                "generated video delivery URL refused by SSRF guard ({class}); refusing to return the unvalidated URL"
            ),
            "guard_refused",
            "xai",
            &result.model,
            &prompt,
            "",
        );
    }
    let mut payload = json!({
        "success": true,
        "video": result.video_url,
        "model": result.model,
        "prompt": prompt,
        "modality": result.modality,
        "aspect_ratio": result.aspect_ratio,
        "duration": result.duration,
        "provider": "xai",
        "endpoint": "",
        "upscaled": false,
        "request_id": result.request_id,
        "operation": result.operation,
        "resolution": result.resolution,
        "storage_enabled": config.xai_storage.enabled,
    });
    if let Some(usage) = result.usage {
        payload["usage"] = usage;
    }
    if let Some(public_url) = &result.stored_public_url {
        payload["public_url"] = json!(public_url);
    }
    if let Some(temporary) = &result.temporary_url
        && xai::validate_result_url(temporary, config.dns_resolver.as_deref())
            .await
            .is_ok()
    {
        payload["temporary_url"] = json!(temporary);
    }
    if let Some(map) = payload.as_object_mut() {
        for (key, value) in result.file_output_meta {
            map.insert(key, value);
        }
    }
    payload
}

/// xAI dispatch (upstream `XAIVideoGenProvider.generate`):
/// submit once with an idempotency key, poll to `done`, then
/// guard-validate the result URL and return it (upstream
/// chaining semantics: the validated URL is what edit/extend
/// consumes). Provider metadata (`request_id`, `operation`,
/// `resolution`, reported duration, `usage`, `file_output`
/// allowlist, stored-public/temporary split) rides the success
/// envelope; the signed URL is never logged or echoed into
/// errors. No cache write happens on this path, so no cache
/// confinement check runs here.
#[allow(clippy::too_many_arguments)]
async fn xai_video_payload(
    config: &VideoGenToolConfig,
    prompt: &str,
    aspect_raw: &str,
    resolution_raw: &str,
    duration: Option<i64>,
    image_source: Option<String>,
    ref_sources: Vec<String>,
) -> Value {
    let Some(endpoint) = config.providers.get("xai") else {
        return video_error(
            "XAI_API_KEY is not configured for provider 'xai'. Sign in via `hermes auth add xai-oauth` (SuperGrok / Premium+) or set XAI_API_KEY. Implemented providers: fal, deepinfra, openrouter, xai. Configured providers: none. Configure the key via `hermes tools` -> Video Generation -> xAI or `hermes setup`.",
            "auth_required",
            "xai",
            "",
            prompt,
            aspect_raw,
        );
    };
    let key_ready = endpoint
        .api_key
        .as_deref()
        .is_some_and(|k| !k.trim().is_empty());
    if !key_ready {
        return video_error(
            &format!(
                "XAI_API_KEY is not set for provider 'xai'. Sign in via `hermes auth add xai-oauth` (SuperGrok / Premium+) or set XAI_API_KEY. Implemented providers: fal, deepinfra, openrouter, xai. Configured providers: {}. Configure the key via `hermes tools` -> Video Generation or `hermes setup`.",
                configured_list(config)
            ),
            "auth_required",
            "xai",
            "",
            prompt,
            aspect_raw,
        );
    }
    if config.xai_storage.enabled
        && let Err(message) =
            ensure_xai_storage_first_use_notice(&config.profile_home, "video_gen").await
    {
        return video_error(&message, "io_error", "xai", "", prompt, aspect_raw);
    }
    let base = if endpoint.base_url.trim().is_empty() {
        XAI_DEFAULT_BASE_URL.to_string()
    } else {
        endpoint.base_url.trim().to_string()
    };
    let client = match XaiVideoClient::new(
        &base,
        endpoint.api_key.clone(),
        endpoint.model.clone(),
        config.transport.clone(),
    ) {
        Ok(c) => c.with_poll(config.xai_poll_interval, config.xai_poll_deadline),
        Err(e) => {
            let (et, msg) = map_media_error(&e);
            return video_error(&msg, et, "xai", "", prompt, aspect_raw);
        }
    };
    let request = XaiVideoRequest {
        prompt: prompt.to_string(),
        image_url: image_source,
        reference_image_urls: ref_sources,
        duration,
        aspect_ratio: aspect_raw.to_string(),
        resolution: resolution_raw.to_string(),
        storage: config.xai_storage,
    };
    let result = match client.generate(&request).await {
        Ok(r) => r,
        Err(XaiError::Rejected {
            message,
            error_type,
            model,
        }) => {
            return video_error(&message, &error_type, "xai", &model, prompt, aspect_raw);
        }
        Err(XaiError::Media(e)) => {
            let (et, msg) = map_media_error(&e);
            return video_error(&msg, et, "xai", "", prompt, aspect_raw);
        }
    };

    // Guard-validate before returning the URL: a refusal fails
    // closed with the static guard class and never echoes the
    // (possibly signed) URL into the envelope.
    if let Err(class) =
        xai::validate_result_url(&result.video_url, config.dns_resolver.as_deref()).await
    {
        return video_error(
            &format!(
                "generated video delivery URL refused by SSRF guard ({class}); refusing to return the unvalidated URL"
            ),
            "guard_refused",
            "xai",
            &result.model,
            prompt,
            aspect_raw,
        );
    }

    let mut payload = json!({
        "success": true,
        "video": result.video_url,
        "model": result.model,
        "prompt": prompt,
        "modality": result.modality,
        "aspect_ratio": result.aspect_ratio,
        "duration": result.duration,
        "provider": "xai",
        "endpoint": "",
        "upscaled": false,
        "request_id": result.request_id,
        "operation": result.operation,
        "resolution": result.resolution,
    });
    if let Some(usage) = result.usage {
        payload["usage"] = usage;
    }
    if let Some(public_url) = &result.stored_public_url {
        payload["public_url"] = json!(public_url);
    }
    // The temporary signed URL is reported only when it is
    // distinct from the stored public URL and itself passes
    // the guard; otherwise the metadata is simply omitted.
    if let Some(temporary) = &result.temporary_url
        && xai::validate_result_url(temporary, config.dns_resolver.as_deref())
            .await
            .is_ok()
    {
        payload["temporary_url"] = json!(temporary);
    }
    if let Some(map) = payload.as_object_mut() {
        for (key, value) in result.file_output_meta {
            map.insert(key, value);
        }
    }
    payload
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_generate::encode_base64;
    use hermes_media::transport::{HttpBody, HttpRequest, HttpResponse};
    use std::collections::VecDeque;
    use std::path::Path;
    use std::sync::Mutex as StdMutex;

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
        // Record-and-delegate fake (like media FakeTransport): the
        // trait default now refuses non-empty pins, so fakes must
        // override explicitly. Pins are accepted; the scripted dial
        // ignores them and tests assert on recorded requests.
        async fn execute_pinned(
            &self,
            req: &HttpRequest,
            _resolutions: hermes_media::transport::PinnedResolutions,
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

    fn submit_resp() -> HttpResponse {
        json_resp(
            200,
            json!({
                "request_id": "req-9",
                "status_url": "https://queue.example.test/status/req-9",
                "response_url": "https://queue.example.test/result/req-9",
                "cancel_url": "https://queue.example.test/cancel/req-9",
            }),
        )
    }

    fn config(
        transport: Arc<ScriptedTransport>,
        profile: &Path,
        providers: HashMap<String, ProviderEndpoint>,
    ) -> VideoGenToolConfig {
        VideoGenToolConfig {
            providers,
            default_provider: None,
            transport,
            cache_dir: profile.join("cache"),
            profile_home: profile.to_path_buf(),
            poll_interval: Duration::ZERO,
            max_polls: 5,
            deepinfra_poll_interval: Duration::ZERO,
            deepinfra_max_polls: 5,
            openrouter_poll_interval: Duration::ZERO,
            openrouter_poll_deadline: Duration::from_secs(30),
            xai_poll_interval: Duration::ZERO,
            xai_poll_deadline: Duration::from_secs(30),
            openrouter_catalog_cache: Arc::new(OpenRouterCatalogCache::new()),
            dns_resolver: Some(Arc::new(|_host: String| {
                Box::pin(async move { Ok(vec!["93.184.216.34".parse().unwrap()]) })
            })),
            xai_storage: XaiStorageConfig::default(),
        }
    }

    fn fal_endpoint(key: &str) -> ProviderEndpoint {
        ProviderEndpoint {
            api_key: Some(key.into()),
            base_url: "https://queue.example.test".into(),
            model: None,
        }
    }

    #[tokio::test]
    async fn fal_end_to_end_text_video_caches_download() {
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![
            submit_resp(),
            json_resp(200, json!({"status":"COMPLETED"})),
            json_resp(
                200,
                json!({"video":{"url":"https://cdn.example.test/v.mp4","content_type":"video/mp4"}}),
            ),
            bytes_resp(200, "video/mp4", b"VIDDATA".to_vec()),
        ]);
        let mut providers = HashMap::new();
        providers.insert("fal".to_string(), fal_endpoint("fal-secret-for-test"));
        let out = video_generate_handler(config(fake.clone(), dir.path(), providers))(
            json!({"prompt": "waves", "duration": 7}),
        )
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["provider"], "fal");
        assert_eq!(out["modality"], "text");
        assert_eq!(out["model"], "pixverse-v6");
        assert_eq!(out["endpoint"], "fal-ai/pixverse/v6/text-to-video");
        assert_eq!(out["duration"], 7);
        assert_eq!(out["upscaled"], false);
        let p = Path::new(out["video"].as_str().expect("video path"));
        assert!(p.starts_with(dir.path().join("cache")), "{p:?}");
        assert_eq!(std::fs::read(p).unwrap(), b"VIDDATA".to_vec());
        assert!(!out.to_string().contains("fal-secret-for-test"), "{out}");
        let captured = fake.captured();
        assert_eq!(captured.len(), 4);
        match &captured[0].body {
            HttpBody::Json(v) => {
                assert_eq!(v["prompt"], "waves");
                assert_eq!(v["duration"], "7");
            }
            other => panic!("expected JSON, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn fal_image_to_video_routes_i2v_endpoint() {
        let dir = tempfile::tempdir().unwrap();
        let data_url = format!("data:image/png;base64,{}", encode_base64(b"SRC"));
        let fake = ScriptedTransport::new(vec![
            submit_resp(),
            json_resp(200, json!({"status":"COMPLETED"})),
            json_resp(
                200,
                json!({"video":{"url":"https://cdn.example.test/i2v.mp4"}}),
            ),
            bytes_resp(200, "video/mp4", b"I2V".to_vec()),
        ]);
        let mut providers = HashMap::new();
        providers.insert("fal".to_string(), fal_endpoint("k"));
        let out = video_generate_handler(config(fake.clone(), dir.path(), providers))(
            json!({"prompt": "animate", "image_url": data_url}),
        )
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["modality"], "image");
        assert_eq!(out["endpoint"], "fal-ai/pixverse/v6/image-to-video");
        let captured = fake.captured();
        assert_eq!(
            captured[0].url,
            "https://queue.example.test/fal-ai/pixverse/v6/image-to-video"
        );
        match &captured[0].body {
            HttpBody::Json(v) => {
                assert!(
                    v["image_url"]
                        .as_str()
                        .unwrap()
                        .starts_with("data:image/png"),
                    "{v}"
                );
            }
            other => panic!("expected JSON, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn redirect_exhaustion_refuses_video_without_url_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let original_url = "https://cdn.example.test/video.mp4";
        let mut responses = vec![
            submit_resp(),
            json_resp(200, json!({"status":"COMPLETED"})),
            json_resp(200, json!({"video":{"url": original_url}})),
        ];
        responses.extend((0..=crate::image_generate::IMAGE_MAX_REDIRECTS).map(|hop| {
            HttpResponse {
                status: 302,
                headers: vec![("location".into(), format!("/next-{}.mp4", hop + 1))],
                body: vec![],
            }
        }));
        let fake = ScriptedTransport::new(responses);
        let providers = HashMap::from([("fal".to_owned(), fal_endpoint("k"))]);
        let out =
            video_generate_handler(config(fake, dir.path(), providers))(json!({"prompt": "waves"}))
                .await
                .unwrap();
        assert_eq!(out["success"], false);
        assert_eq!(out["error_type"], "guard_refused");
        assert!(!out.to_string().contains(original_url));
    }

    #[tokio::test]
    async fn private_delivery_url_refused_without_bare_url() {
        // Regression (hexe R1): a guard-refused delivery video must
        // fail closed with a named refusal, never bare-URL success.
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![
            submit_resp(),
            json_resp(200, json!({"status":"COMPLETED"})),
            json_resp(
                200,
                json!({"video":{"url":"https://cdn.example.test/v.mp4","content_type":"video/mp4"}}),
            ),
        ]);
        let mut providers = HashMap::new();
        providers.insert("fal".to_string(), fal_endpoint("fal-secret-for-test"));
        let mut cfg = config(fake.clone(), dir.path(), providers);
        cfg.dns_resolver = Some(Arc::new(|_host: String| {
            Box::pin(async move { Ok(vec!["10.0.0.5".parse().unwrap()]) })
        }));
        let out = video_generate_handler(cfg)(json!({"prompt": "waves"}))
            .await
            .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "guard_refused", "{out}");
        assert!(
            out["error"]
                .as_str()
                .unwrap()
                .contains("private or non-public resolution"),
            "{out}"
        );
        assert_eq!(out["video"], Value::Null, "{out}");
        assert!(
            !out.to_string().contains("cdn.example.test"),
            "guard refusal must not echo the result URL: {out}"
        );
        assert!(
            !out.to_string().contains("fal-secret-for-test"),
            "key must never surface: {out}"
        );
        assert_eq!(
            fake.captured().len(),
            3,
            "no download request may be sent: {:?}",
            fake.captured()
        );
    }

    #[tokio::test]
    async fn dns_failure_delivery_url_refused_without_bare_url() {
        // Regression (hexe R7): a delivery host that does not
        // resolve is validation-incomplete (validation never
        // completed), so the video handler fails closed instead
        // of returning bare-URL success.
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![
            submit_resp(),
            json_resp(200, json!({"status":"COMPLETED"})),
            json_resp(
                200,
                json!({"video":{"url":"https://cdn.example.test/v.mp4","content_type":"video/mp4"}}),
            ),
        ]);
        let mut providers = HashMap::new();
        providers.insert("fal".to_string(), fal_endpoint("fal-secret-for-test"));
        let mut cfg = config(fake.clone(), dir.path(), providers);
        cfg.dns_resolver = Some(Arc::new(|_host: String| {
            Box::pin(async move { Err("nxdomain".into()) })
        }));
        let out = video_generate_handler(cfg)(json!({"prompt": "waves"}))
            .await
            .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "guard_refused", "{out}");
        assert!(
            out["error"]
                .as_str()
                .unwrap()
                .contains("validation-incomplete"),
            "{out}"
        );
        assert_eq!(out["video"], Value::Null, "{out}");
        assert!(
            !out.to_string().contains("cdn.example.test"),
            "validation-incomplete must not echo the result URL: {out}"
        );
        assert!(
            !out.to_string().contains("fal-secret-for-test"),
            "key must never surface: {out}"
        );
        assert_eq!(
            fake.captured().len(),
            3,
            "no download request may be sent: {:?}",
            fake.captured()
        );
    }

    #[tokio::test]
    async fn private_image_input_refused_before_provider_call() {
        // Regression (hexe R1): a privately-resolved image-to-video
        // input is refused before any provider request carries it.
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![]);
        let mut providers = HashMap::new();
        providers.insert("fal".to_string(), fal_endpoint("k"));
        let mut cfg = config(fake.clone(), dir.path(), providers);
        cfg.dns_resolver = Some(Arc::new(|_host: String| {
            Box::pin(async move { Ok(vec!["10.0.0.5".parse().unwrap()]) })
        }));
        let out = video_generate_handler(cfg)(
            json!({"prompt": "animate", "image_url": "https://i.example.test/dog.png"}),
        )
        .await
        .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "invalid_argument", "{out}");
        assert!(
            out["error"].as_str().unwrap().contains("non-public"),
            "{out}"
        );
        assert!(
            fake.captured().is_empty(),
            "refused input must reach zero provider requests: {:?}",
            fake.captured()
        );
    }

    #[tokio::test]
    async fn missing_key_unknown_provider_and_operation_rejections() {
        let dir = tempfile::tempdir().unwrap();
        // Unkeyed fal endpoint.
        let fake = ScriptedTransport::new(vec![]);
        let mut providers = HashMap::new();
        providers.insert(
            "fal".to_string(),
            ProviderEndpoint {
                api_key: None,
                base_url: "https://queue.example.test".into(),
                model: None,
            },
        );
        let out = video_generate_handler(config(fake.clone(), dir.path(), providers))(
            json!({"prompt": "waves"}),
        )
        .await
        .unwrap();
        assert_eq!(out["error_type"], "auth_required", "{out}");
        assert!(out["error"].as_str().unwrap().contains("FAL_KEY"), "{out}");
        assert!(fake.captured().is_empty());

        // DeepInfra without a configured key is auth_required, not
        // unsupported (it is implemented).
        {
            let fake = ScriptedTransport::new(vec![]);
            let out = video_generate_handler(config(fake.clone(), dir.path(), HashMap::new()))(
                json!({"prompt": "waves", "provider": "deepinfra"}),
            )
            .await
            .unwrap();
            assert_eq!(out["error_type"], "auth_required", "{out}");
            assert_eq!(out["provider"], "deepinfra", "{out}");
            assert!(
                out["error"].as_str().unwrap().contains("DEEPINFRA_API_KEY"),
                "{out}"
            );
            assert!(fake.captured().is_empty());
        }

        // OpenRouter without a configured key is auth_required,
        // not unsupported (it is implemented).
        {
            let fake = ScriptedTransport::new(vec![]);
            let out = video_generate_handler(config(fake.clone(), dir.path(), HashMap::new()))(
                json!({"prompt": "waves", "provider": "openrouter"}),
            )
            .await
            .unwrap();
            assert_eq!(out["error_type"], "auth_required", "{out}");
            assert_eq!(out["provider"], "openrouter", "{out}");
            assert!(
                out["error"]
                    .as_str()
                    .unwrap()
                    .contains("OPENROUTER_API_KEY"),
                "{out}"
            );
            assert!(fake.captured().is_empty());
        }

        // xAI without a configured key is auth_required, not
        // unsupported (it is implemented).
        {
            let fake = ScriptedTransport::new(vec![]);
            let out = video_generate_handler(config(fake.clone(), dir.path(), HashMap::new()))(
                json!({"prompt": "waves", "provider": "xai"}),
            )
            .await
            .unwrap();
            assert_eq!(out["error_type"], "auth_required", "{out}");
            assert_eq!(out["provider"], "xai", "{out}");
            assert!(
                out["error"].as_str().unwrap().contains("XAI_API_KEY"),
                "{out}"
            );
            assert!(fake.captured().is_empty());
        }

        // Known upstream video providers not ported here.
        for (provider, expected) in [
            ("nous", "unsupported_provider"),
            ("bogus-xyz", "provider_not_registered"),
        ] {
            let fake = ScriptedTransport::new(vec![]);
            let out = video_generate_handler(config(fake.clone(), dir.path(), HashMap::new()))(
                json!({"prompt": "waves", "provider": provider}),
            )
            .await
            .unwrap();
            assert_eq!(out["success"], false, "{out}");
            assert_eq!(out["error_type"], expected, "{out}");
            assert_eq!(out["provider"], provider, "{out}");
            let err = out["error"].as_str().unwrap();
            assert!(
                err.contains("Implemented providers: fal, deepinfra, openrouter, xai"),
                "{err}"
            );
            assert!(fake.captured().is_empty());
        }

        // Video edit/extend operations refused by the unified tool.
        let fake = ScriptedTransport::new(vec![]);
        let mut providers = HashMap::new();
        providers.insert("fal".to_string(), fal_endpoint("k"));
        let handler = video_generate_handler(config(fake.clone(), dir.path(), providers));
        let out = handler(json!({"prompt": "waves", "operation": "extend"}))
            .await
            .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert!(
            out["error"].as_str().unwrap().contains("edit/extend"),
            "{out}"
        );
        assert!(fake.captured().is_empty());

        // Missing prompt.
        let out = handler(json!({})).await.unwrap();
        assert_eq!(out["error_type"], "invalid_argument", "{out}");
        assert!(
            out["error"]
                .as_str()
                .unwrap()
                .contains("prompt is required"),
            "{out}"
        );
    }

    #[test]
    fn register_advertises_pixverse_capabilities() {
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![]);
        let mut providers = HashMap::new();
        providers.insert("fal".to_string(), fal_endpoint("k"));
        let registry = HermesToolRegistry::new();
        registry
            .register_video_generate(config(fake, dir.path(), providers))
            .unwrap();
        let defs = registry.definitions();
        let def = defs
            .iter()
            .find(|d| d["function"]["name"] == "video_generate")
            .expect("video_generate definition");
        let props = &def["function"]["parameters"]["properties"];
        assert!(props.get("image_url").is_some(), "{def}");
        assert!(props.get("seed").is_some(), "{def}");
        assert!(props.get("negative_prompt").is_some(), "{def}");
        assert_eq!(props["duration"]["maximum"], 15, "{def}");
    }

    fn deepinfra_endpoint(key: &str, model: Option<&str>) -> ProviderEndpoint {
        ProviderEndpoint {
            api_key: Some(key.into()),
            base_url: "https://api.deepinfra.test/v1/openai".into(),
            model: model.map(str::to_string),
        }
    }

    fn openrouter_endpoint(key: &str, model: Option<&str>) -> ProviderEndpoint {
        ProviderEndpoint {
            api_key: Some(key.into()),
            base_url: "https://openrouter.test/api/v1".into(),
            model: model.map(str::to_string),
        }
    }

    fn auth_of(req: &HttpRequest) -> Option<String> {
        req.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("authorization"))
            .map(|(_, v)| v.clone())
    }

    #[tokio::test]
    async fn deepinfra_video_create_poll_content() {
        let dir = tempfile::tempdir().unwrap();
        let data_url = format!("data:image/png;base64,{}", encode_base64(b"SRC"));
        let fake = ScriptedTransport::new(vec![
            json_resp(200, json!({"id": "vid-1", "status": "processing"})),
            json_resp(
                200,
                json!({"id": "vid-1", "status": "succeeded", "data": []}),
            ),
            bytes_resp(200, "video/mp4", b"VIDBYTES".to_vec()),
        ]);
        let mut providers = HashMap::new();
        providers.insert(
            "deepinfra".to_string(),
            deepinfra_endpoint("di-secret-for-test", Some("wan/example-video")),
        );
        let mut cfg = config(fake.clone(), dir.path(), providers);
        cfg.default_provider = Some("deepinfra".into());
        let out = video_generate_handler(cfg)(json!({
            "prompt": "waves",
            "duration": 7,
            "aspect_ratio": "9:16",
            "resolution": "1080p",
            "negative_prompt": "blurry",
            "seed": 42,
            "image_url": data_url,
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["provider"], "deepinfra");
        assert_eq!(out["model"], "wan/example-video");
        assert_eq!(out["modality"], "image");
        assert_eq!(out["aspect_ratio"], "9:16");
        assert_eq!(out["duration"], 7);
        let p = Path::new(out["video"].as_str().expect("video path"));
        assert!(p.starts_with(dir.path().join("cache")), "{p:?}");
        assert_eq!(p.extension().unwrap_or_default(), "mp4", "{p:?}");
        assert_eq!(std::fs::read(p).unwrap(), b"VIDBYTES".to_vec());
        assert!(
            !out.to_string().contains("di-secret-for-test"),
            "key must never surface: {out}"
        );
        let captured = fake.captured();
        assert_eq!(captured.len(), 3, "{captured:?}");
        assert_eq!(captured[0].method, "POST");
        assert_eq!(
            captured[0].url,
            "https://api.deepinfra.test/v1/openai/videos"
        );
        assert_eq!(
            auth_of(&captured[0]).as_deref(),
            Some("Bearer di-secret-for-test")
        );
        match &captured[0].body {
            HttpBody::Json(v) => {
                assert_eq!(v["model"], "wan/example-video", "{v}");
                assert_eq!(v["prompt"], "waves", "{v}");
                assert_eq!(v["seconds"], "7", "{v}");
                assert_eq!(v["size"], "1080p", "{v}");
                assert_eq!(v["aspect_ratio"], "9:16", "{v}");
                assert!(
                    v["image_url"]
                        .as_str()
                        .unwrap()
                        .starts_with("data:image/png"),
                    "{v}"
                );
                assert_eq!(v["negative_prompt"], "blurry", "{v}");
                assert_eq!(v["seed"], 42, "{v}");
            }
            other => panic!("expected JSON, got {other:?}"),
        }
        assert_eq!(captured[1].method, "GET");
        assert_eq!(
            captured[1].url,
            "https://api.deepinfra.test/v1/openai/videos/vid-1"
        );
        assert_eq!(
            auth_of(&captured[1]).as_deref(),
            Some("Bearer di-secret-for-test")
        );
        assert_eq!(captured[2].method, "GET");
        assert_eq!(
            captured[2].url,
            "https://api.deepinfra.test/v1/openai/videos/vid-1/content"
        );
        assert_eq!(
            auth_of(&captured[2]).as_deref(),
            Some("Bearer di-secret-for-test")
        );
    }

    #[tokio::test]
    async fn deepinfra_video_missing_model_refuses_before_network() {
        // No configured model and an empty live catalogue: refuse with
        // `no_model` before any generation request is sent (the only
        // request allowed is the catalogue lookup itself).
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![json_resp(200, json!({"data": []}))]);
        let mut providers = HashMap::new();
        providers.insert(
            "deepinfra".to_string(),
            deepinfra_endpoint("di-secret-for-test", None),
        );
        let mut cfg = config(fake.clone(), dir.path(), providers);
        cfg.default_provider = Some("deepinfra".into());
        let out = video_generate_handler(cfg)(json!({"prompt": "waves"}))
            .await
            .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "no_model", "{out}");
        assert_eq!(
            out["error"].as_str().unwrap(),
            "no deepinfra video model available (live catalog empty?)",
            "{out}"
        );
        assert_eq!(out["provider"], "deepinfra");
        assert_eq!(out["video"], Value::Null, "{out}");
        let captured = fake.captured();
        assert!(
            captured.iter().all(|r| r.method == "GET"),
            "no generation request may be sent: {captured:?}"
        );
        assert!(
            !captured.iter().any(|r| r.url.ends_with("/openai/videos")),
            "no POST /videos may be sent: {captured:?}"
        );
        assert!(
            !out.to_string().contains("di-secret-for-test"),
            "key must never surface: {out}"
        );
    }

    #[tokio::test]
    async fn deepinfra_video_catalog_first_id_and_data_url() {
        // Configured model absent: the first `video-gen`-tagged id from
        // the live catalogue wins; a `data[].url` delivery is downloaded
        // through the guarded downloader without the bearer token.
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![
            json_resp(
                200,
                json!({"data": [
                    {"id": "acme/chat-1", "metadata": {"tags": ["chat"]}},
                    {"id": "acme/wan-video", "metadata": {"tags": ["video-gen"]}},
                    {"id": "acme/second-video", "metadata": {"tags": ["video-gen"]}},
                ]}),
            ),
            json_resp(200, json!({"id": "vid-2", "status": "queued"})),
            json_resp(
                200,
                json!({"status": "completed", "data": [{"url": "https://cdn.example.test/di.mp4"}]}),
            ),
            bytes_resp(200, "video/mp4", b"URLVID".to_vec()),
        ]);
        let mut providers = HashMap::new();
        providers.insert(
            "deepinfra".to_string(),
            deepinfra_endpoint("di-secret-for-test", None),
        );
        let mut cfg = config(fake.clone(), dir.path(), providers);
        cfg.default_provider = Some("deepinfra".into());
        let out = video_generate_handler(cfg)(json!({"prompt": "waves"}))
            .await
            .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["provider"], "deepinfra");
        assert_eq!(out["model"], "acme/wan-video", "{out}");
        let p = Path::new(out["video"].as_str().expect("video path"));
        assert_eq!(std::fs::read(p).unwrap(), b"URLVID".to_vec());
        let captured = fake.captured();
        assert_eq!(captured.len(), 4, "{captured:?}");
        assert_eq!(captured[1].method, "POST");
        match &captured[1].body {
            HttpBody::Json(v) => assert_eq!(v["model"], "acme/wan-video", "{v}"),
            other => panic!("expected JSON, got {other:?}"),
        }
        assert_eq!(
            captured[3].url, "https://cdn.example.test/di.mp4",
            "{captured:?}"
        );
        assert_eq!(
            auth_of(&captured[3]),
            None,
            "delivery download must not carry the bearer: {:?}",
            captured[3].headers
        );
        assert!(
            !out.to_string().contains("di-secret-for-test"),
            "key must never surface: {out}"
        );
    }

    #[tokio::test]
    async fn openrouter_video_clamps_live_capabilities_and_polls() {
        // F6: live /videos/models row clamps ratio/resolution/duration
        // via _nearest; seed dropped (unsupported), audio kept
        // (supported); frame image + at most three references; poll
        // to completed, then authenticated content download. Vendor
        // unsigned_urls are never followed.
        let dir = tempfile::tempdir().unwrap();
        let frame = format!("data:image/png;base64,{}", encode_base64(b"FRAME"));
        let refs: Vec<String> = (1..=4)
            .map(|n| {
                format!(
                    "data:image/png;base64,{}",
                    encode_base64(format!("R{n}").as_bytes())
                )
            })
            .collect();
        let fake = ScriptedTransport::new(vec![
            json_resp(
                200,
                json!({"data": [
                    {"id": "acme/edit-1", "supported_resolutions": ["1080p"]},
                    {"id": "acme/video-1",
                     "supported_durations": [4, 8, 12],
                     "supported_resolutions": ["480p", "1080p"],
                     "supported_aspect_ratios": ["16:9", "9:16"],
                     "supported_frame_images": ["first_frame"],
                     "generate_audio": true, "seed": false},
                ]}),
            ),
            json_resp(200, json!({"id": "job-1", "status": "processing"})),
            json_resp(200, json!({"id": "job-1", "status": "processing"})),
            json_resp(
                200,
                json!({"id": "job-1", "status": "completed",
                       "usage": {"cost": 0.42},
                       "unsigned_urls": ["https://evil.example.test/x.mp4"]}),
            ),
            bytes_resp(200, "video/mp4", b"ORVID".to_vec()),
        ]);
        let mut providers = HashMap::new();
        providers.insert(
            "openrouter".to_string(),
            openrouter_endpoint("or-secret-for-test", Some("acme/video-1")),
        );
        let mut cfg = config(fake.clone(), dir.path(), providers);
        cfg.default_provider = Some("openrouter".into());
        let out = video_generate_handler(cfg)(json!({
            "prompt": "waves",
            "duration": 10,
            "aspect_ratio": "1:1",
            "resolution": "720p",
            "audio": true,
            "seed": 42,
            "image_url": frame,
            "reference_image_urls": refs,
        }))
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["provider"], "openrouter");
        assert_eq!(out["model"], "acme/video-1");
        assert_eq!(out["modality"], "image");
        assert_eq!(out["aspect_ratio"], "9:16", "{out}");
        assert_eq!(out["duration"], 8, "{out}");
        assert_eq!(out["job_id"], "job-1", "{out}");
        assert_eq!(out["cost"], 0.42, "{out}");
        let p = Path::new(out["video"].as_str().expect("video path"));
        assert!(p.starts_with(dir.path().join("cache")), "{p:?}");
        assert_eq!(std::fs::read(p).unwrap(), b"ORVID".to_vec());
        assert!(
            !out.to_string().contains("or-secret-for-test"),
            "key must never surface: {out}"
        );
        assert!(
            !out.to_string().contains("evil.example.test"),
            "unsigned vendor URL must never surface: {out}"
        );
        let captured = fake.captured();
        assert_eq!(captured.len(), 5, "{captured:?}");
        assert_eq!(captured[0].method, "GET");
        assert_eq!(
            captured[0].url, "https://openrouter.test/api/v1/videos/models",
            "{captured:?}"
        );
        assert_eq!(
            auth_of(&captured[0]),
            None,
            "catalogue lookup is public (no bearer): {:?}",
            captured[0].headers
        );
        assert_eq!(captured[1].method, "POST");
        assert_eq!(
            captured[1].url, "https://openrouter.test/api/v1/videos",
            "{captured:?}"
        );
        assert_eq!(
            auth_of(&captured[1]).as_deref(),
            Some(["Bearer", "or-secret-for-test"].join(" ").as_str())
        );
        match &captured[1].body {
            HttpBody::Json(v) => {
                assert_eq!(v["model"], "acme/video-1", "{v}");
                assert_eq!(v["prompt"], "waves", "{v}");
                assert_eq!(v["aspect_ratio"], "9:16", "{v}");
                assert_eq!(v["resolution"], "480p", "{v}");
                assert_eq!(v["duration"], 8, "{v}");
                assert_eq!(v["generate_audio"], true, "{v}");
                assert!(v.get("seed").is_none(), "unsupported seed dropped: {v}");
                let frames = v["frame_images"].as_array().expect("frame_images");
                assert_eq!(frames.len(), 1, "{v}");
                assert_eq!(frames[0]["frame_type"], "first_frame", "{v}");
                assert_eq!(frames[0]["type"], "image_url", "{v}");
                assert!(
                    frames[0]["image_url"]["url"]
                        .as_str()
                        .unwrap()
                        .starts_with("data:image/png"),
                    "{v}"
                );
                let inputs = v["input_references"].as_array().expect("input_references");
                assert_eq!(inputs.len(), 3, "references capped at three: {v}");
                for (i, part) in inputs.iter().enumerate() {
                    assert_eq!(part["type"], "image_url", "{v}");
                    assert!(
                        part.get("frame_type").is_none(),
                        "references carry no frame_type: {v}"
                    );
                    assert!(
                        part["image_url"]["url"]
                            .as_str()
                            .unwrap()
                            .ends_with(&encode_base64(format!("R{}", i + 1).as_bytes())),
                        "{v}"
                    );
                }
            }
            other => panic!("expected JSON, got {other:?}"),
        }
        assert_eq!(
            captured[2].url,
            "https://openrouter.test/api/v1/videos/job-1"
        );
        assert_eq!(
            captured[3].url,
            "https://openrouter.test/api/v1/videos/job-1"
        );
        assert_eq!(
            captured[4].url,
            "https://openrouter.test/api/v1/videos/job-1/content"
        );
        assert_eq!(
            auth_of(&captured[4]).as_deref(),
            Some(["Bearer", "or-secret-for-test"].join(" ").as_str())
        );
        assert!(
            captured
                .iter()
                .all(|r| !r.url.contains("evil.example.test")),
            "unsigned vendor link never fetched: {captured:?}"
        );
    }

    #[tokio::test]
    async fn openrouter_video_content_redirect_drops_auth() {
        // F6: catalogue failure falls back to the shipped snapshot
        // (default model); the authenticated content GET at the
        // configured origin redirects cross-origin — every redirect
        // hop is revalidated/pinned and credentials never ride it —
        // and the final body must be a known video MIME type.
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![
            json_resp(500, json!({"error": {"message": "catalogue down"}})),
            json_resp(200, json!({"id": "job-2", "status": "processing"})),
            json_resp(200, json!({"id": "job-2", "status": "completed"})),
            HttpResponse {
                status: 302,
                headers: vec![("location".into(), "https://cdn.example.test/out.mp4".into())],
                body: vec![],
            },
            bytes_resp(200, "video/mp4", b"REDIRVID".to_vec()),
        ]);
        let mut providers = HashMap::new();
        providers.insert(
            "openrouter".to_string(),
            openrouter_endpoint("or-secret-for-test", None),
        );
        let mut cfg = config(fake.clone(), dir.path(), providers);
        cfg.default_provider = Some("openrouter".into());
        let out = video_generate_handler(cfg)(json!({"prompt": "waves"}))
            .await
            .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["provider"], "openrouter");
        assert_eq!(out["model"], "minimax/hailuo-3-max", "{out}");
        assert_eq!(out["modality"], "text");
        assert_eq!(out["aspect_ratio"], "16:9", "{out}");
        assert_eq!(out["duration"], 0, "{out}");
        assert_eq!(out["job_id"], "job-2", "{out}");
        let p = Path::new(out["video"].as_str().expect("video path"));
        assert_eq!(std::fs::read(p).unwrap(), b"REDIRVID".to_vec());
        assert!(
            !out.to_string().contains("or-secret-for-test"),
            "key must never surface: {out}"
        );
        let captured = fake.captured();
        assert_eq!(captured.len(), 5, "{captured:?}");
        assert_eq!(
            captured[3].url, "https://openrouter.test/api/v1/videos/job-2/content",
            "{captured:?}"
        );
        assert_eq!(
            auth_of(&captured[3]).as_deref(),
            Some(["Bearer", "or-secret-for-test"].join(" ").as_str()),
            "first content hop at the configured origin carries the bearer"
        );
        assert_eq!(captured[4].url, "https://cdn.example.test/out.mp4");
        assert_eq!(
            auth_of(&captured[4]),
            None,
            "redirect hop must not carry credentials: {:?}",
            captured[4].headers
        );

        // MIME gate: a non-video content type at the content
        // endpoint is refused, never cached as a video.
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![
            json_resp(500, json!({"error": {"message": "catalogue down"}})),
            json_resp(200, json!({"id": "job-3", "status": "processing"})),
            json_resp(200, json!({"id": "job-3", "status": "completed"})),
            bytes_resp(200, "text/html", b"<html>nope</html>".to_vec()),
        ]);
        let mut providers = HashMap::new();
        providers.insert(
            "openrouter".to_string(),
            openrouter_endpoint("or-secret-for-test", None),
        );
        let mut cfg = config(fake.clone(), dir.path(), providers);
        cfg.default_provider = Some("openrouter".into());
        let out = video_generate_handler(cfg)(json!({"prompt": "waves"}))
            .await
            .unwrap();
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["video"], Value::Null, "{out}");
        assert_eq!(out["provider"], "openrouter", "{out}");
        assert!(
            out["error"]
                .as_str()
                .unwrap()
                .contains("unexpected Content-Type"),
            "{out}"
        );
        assert_eq!(fake.captured().len(), 4, "{:?}", fake.captured());
    }

    #[test]
    fn openrouter_video_spec_advertises_snapshot_capabilities() {
        // Registration cannot await the live catalogue, so the
        // schema advertises the shipped snapshot row for the
        // default model (upstream `capabilities()` against
        // `_FALLBACK_CATALOG`): no seed/audio toggles.
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![]);
        let mut providers = HashMap::new();
        providers.insert("openrouter".to_string(), openrouter_endpoint("k", None));
        let mut cfg = config(fake, dir.path(), providers);
        cfg.default_provider = Some("openrouter".into());
        let registry = HermesToolRegistry::new();
        registry.register_video_generate(cfg).unwrap();
        let defs = registry.definitions();
        let def = defs
            .iter()
            .find(|d| d["function"]["name"] == "video_generate")
            .expect("video_generate definition");
        let props = &def["function"]["parameters"]["properties"];
        assert!(props.get("image_url").is_some(), "{def}");
        assert!(props.get("seed").is_none(), "{def}");
        assert!(props.get("audio").is_none(), "{def}");
        assert!(props.get("negative_prompt").is_none(), "{def}");
        assert_eq!(props["duration"]["minimum"], 5, "{def}");
        assert_eq!(props["duration"]["maximum"], 15, "{def}");
        assert_eq!(
            props["aspect_ratio"]["enum"],
            json!(["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"]),
            "{def}"
        );
        assert_eq!(
            props["resolution"]["enum"],
            json!(["768p", "480p"]),
            "{def}"
        );
    }

    #[tokio::test]
    async fn deepinfra_video_spec_advertises_capabilities() {
        let dir = tempfile::tempdir().unwrap();
        let fake = ScriptedTransport::new(vec![]);
        let mut providers = HashMap::new();
        providers.insert(
            "deepinfra".to_string(),
            deepinfra_endpoint("k", Some("wan/example-video")),
        );
        let mut cfg = config(fake, dir.path(), providers);
        cfg.default_provider = Some("deepinfra".into());
        let registry = HermesToolRegistry::new();
        registry.register_video_generate(cfg).unwrap();
        let defs = registry.definitions();
        let def = defs
            .iter()
            .find(|d| d["function"]["name"] == "video_generate")
            .expect("video_generate definition");
        let props = &def["function"]["parameters"]["properties"];
        assert!(props.get("image_url").is_some(), "{def}");
        assert!(props.get("seed").is_some(), "{def}");
        assert!(props.get("negative_prompt").is_some(), "{def}");
        assert!(props.get("audio").is_none(), "{def}");
        assert_eq!(props["duration"]["minimum"], 1, "{def}");
        assert_eq!(props["duration"]["maximum"], 10, "{def}");
        assert_eq!(
            props["aspect_ratio"]["enum"],
            json!(["16:9", "9:16", "1:1"]),
            "{def}"
        );
        assert_eq!(
            props["resolution"]["enum"],
            json!(["480p", "720p", "1080p"]),
            "{def}"
        );
    }

    fn xai_endpoint(key: &str, model: Option<&str>) -> ProviderEndpoint {
        ProviderEndpoint {
            api_key: Some(key.into()),
            base_url: "https://api.xai.test/v1".into(),
            model: model.map(str::to_string),
        }
    }

    fn header_of(req: &HttpRequest, name: &str) -> Option<String> {
        req.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.clone())
    }

    fn xai_done_resp() -> HttpResponse {
        json_resp(
            200,
            json!({
                "status": "done",
                "model": "grok-imagine-video",
                "video": {"url": "https://cdn.example.test/xai.mp4", "duration": 8},
            }),
        )
    }

    #[tokio::test]
    async fn xai_video_modalities_select_model_and_limits() {
        let dir = tempfile::tempdir().unwrap();
        let data_url = format!("data:image/png;base64,{}", encode_base64(b"SRC"));

        // Text-to-video: text model, defaults with unsupported
        // aspect/resolution falling back (21:9/1080p are outside
        // the xAI sets), duration clamped to 15.
        {
            let fake = ScriptedTransport::new(vec![
                json_resp(200, json!({"request_id": "req-text"})),
                xai_done_resp(),
            ]);
            let mut providers = HashMap::new();
            providers.insert("xai".to_string(), xai_endpoint("xai-secret", None));
            let out = video_generate_handler(config(fake.clone(), dir.path(), providers))(
                json!({"prompt": "waves", "provider": "xai", "duration": 99,
                       "aspect_ratio": "21:9", "resolution": "1080p"}),
            )
            .await
            .unwrap();
            assert_eq!(out["success"], true, "{out}");
            assert_eq!(out["provider"], "xai", "{out}");
            assert_eq!(out["modality"], "text", "{out}");
            assert_eq!(out["model"], "grok-imagine-video", "{out}");
            let captured = fake.captured();
            assert_eq!(captured.len(), 2, "{captured:?}");
            assert_eq!(captured[0].method, "POST");
            assert_eq!(
                captured[0].url,
                "https://api.xai.test/v1/videos/generations"
            );
            match &captured[0].body {
                HttpBody::Json(v) => {
                    assert_eq!(v["model"], "grok-imagine-video", "{v}");
                    assert_eq!(v["prompt"], "waves", "{v}");
                    assert_eq!(v["duration"], 15, "{v}");
                    assert_eq!(v["aspect_ratio"], "16:9", "{v}");
                    assert_eq!(v["resolution"], "720p", "{v}");
                    assert!(v.get("image").is_none(), "{v}");
                    assert!(v.get("reference_images").is_none(), "{v}");
                }
                other => panic!("expected JSON, got {other:?}"),
            }
        }

        // Image-to-video: image model wins over a text-model pin.
        {
            let fake = ScriptedTransport::new(vec![
                json_resp(200, json!({"request_id": "req-image"})),
                xai_done_resp(),
            ]);
            let mut providers = HashMap::new();
            providers.insert(
                "xai".to_string(),
                xai_endpoint("xai-secret", Some("grok-imagine-video")),
            );
            let out = video_generate_handler(config(fake.clone(), dir.path(), providers))(
                json!({"prompt": "animate", "provider": "xai", "image_url": data_url}),
            )
            .await
            .unwrap();
            assert_eq!(out["success"], true, "{out}");
            assert_eq!(out["modality"], "image", "{out}");
            let captured = fake.captured();
            match &captured[0].body {
                HttpBody::Json(v) => {
                    assert_eq!(v["model"], "grok-imagine-video-1.5", "{v}");
                    assert_eq!(v["duration"], 8, "{v}");
                    assert!(
                        v["image"]["url"]
                            .as_str()
                            .unwrap()
                            .starts_with("data:image/png"),
                        "{v}"
                    );
                    assert!(v.get("reference_images").is_none(), "{v}");
                }
                other => panic!("expected JSON, got {other:?}"),
            }
        }

        // Reference-to-video: text model, duration capped at 10.
        {
            let fake = ScriptedTransport::new(vec![
                json_resp(200, json!({"request_id": "req-refs"})),
                xai_done_resp(),
            ]);
            let mut providers = HashMap::new();
            providers.insert(
                "xai".to_string(),
                xai_endpoint("xai-secret", Some("grok-imagine-video-1.5")),
            );
            let out = video_generate_handler(config(fake.clone(), dir.path(), providers))(
                json!({"prompt": "blend", "provider": "xai", "duration": 99,
                "reference_image_urls": [
                    "https://img.example.test/a.png",
                    "https://img.example.test/b.png",
                ]}),
            )
            .await
            .unwrap();
            assert_eq!(out["success"], true, "{out}");
            assert_eq!(out["modality"], "reference", "{out}");
            let captured = fake.captured();
            match &captured[0].body {
                HttpBody::Json(v) => {
                    assert_eq!(v["model"], "grok-imagine-video", "{v}");
                    assert_eq!(v["duration"], 10, "{v}");
                    assert!(v.get("image").is_none(), "{v}");
                    let refs = v["reference_images"].as_array().expect("refs");
                    assert_eq!(refs.len(), 2, "{v}");
                    assert_eq!(refs[0]["url"], "https://img.example.test/a.png", "{v}");
                    assert_eq!(refs[1]["url"], "https://img.example.test/b.png", "{v}");
                }
                other => panic!("expected JSON, got {other:?}"),
            }
        }

        // An image-model pin on a text request corrects to the
        // text model.
        {
            let fake = ScriptedTransport::new(vec![
                json_resp(200, json!({"request_id": "req-pin"})),
                xai_done_resp(),
            ]);
            let mut providers = HashMap::new();
            providers.insert(
                "xai".to_string(),
                xai_endpoint("xai-secret", Some("grok-imagine-video-1.5")),
            );
            let out = video_generate_handler(config(fake.clone(), dir.path(), providers))(
                json!({"prompt": "waves", "provider": "xai"}),
            )
            .await
            .unwrap();
            assert_eq!(out["success"], true, "{out}");
            match &fake.captured()[0].body {
                HttpBody::Json(v) => {
                    assert_eq!(v["model"], "grok-imagine-video", "{v}");
                }
                other => panic!("expected JSON, got {other:?}"),
            }
        }

        // Image plus references is a conflicting-inputs refusal
        // before any request.
        {
            let fake = ScriptedTransport::new(vec![]);
            let mut providers = HashMap::new();
            providers.insert("xai".to_string(), xai_endpoint("xai-secret", None));
            let out = video_generate_handler(config(fake.clone(), dir.path(), providers))(
                json!({"prompt": "blend", "provider": "xai", "image_url": data_url,
                       "reference_image_urls": ["https://img.example.test/a.png"]}),
            )
            .await
            .unwrap();
            assert_eq!(out["success"], false, "{out}");
            assert_eq!(out["error_type"], "conflicting_inputs", "{out}");
            assert!(fake.captured().is_empty(), "{:?}", fake.captured());
        }

        // More than seven references refuses before any request.
        {
            let fake = ScriptedTransport::new(vec![]);
            let mut providers = HashMap::new();
            providers.insert("xai".to_string(), xai_endpoint("xai-secret", None));
            let refs: Vec<String> = (0..8)
                .map(|i| format!("https://img.example.test/{i}.png"))
                .collect();
            let out = video_generate_handler(config(fake.clone(), dir.path(), providers))(
                json!({"prompt": "blend", "provider": "xai",
                       "reference_image_urls": refs}),
            )
            .await
            .unwrap();
            assert_eq!(out["success"], false, "{out}");
            assert_eq!(out["error_type"], "too_many_references", "{out}");
            assert!(fake.captured().is_empty(), "{:?}", fake.captured());
        }
    }

    #[tokio::test]
    async fn xai_video_polls_done_and_reports_usage() {
        let dir = tempfile::tempdir().unwrap();
        let signed = "https://cdn.example.test/out.mp4?sig=topsecret";
        let fake = ScriptedTransport::new(vec![
            json_resp(200, json!({"request_id": "req-xai-1"})),
            json_resp(200, json!({"status": "in_progress"})),
            json_resp(
                200,
                json!({
                    "status": "done",
                    "model": "grok-imagine-video",
                    "video": {"url": signed, "duration": 6},
                    "usage": {"credits": 10, "cost": "0.42"},
                }),
            ),
        ]);
        let mut providers = HashMap::new();
        providers.insert("xai".to_string(), xai_endpoint("xai-secret", None));
        let out = video_generate_handler(config(fake.clone(), dir.path(), providers))(
            json!({"prompt": "waves", "provider": "xai"}),
        )
        .await
        .unwrap();
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["provider"], "xai", "{out}");
        assert_eq!(out["video"], signed, "{out}");
        assert_eq!(out["model"], "grok-imagine-video", "{out}");
        assert_eq!(out["modality"], "text", "{out}");
        assert_eq!(out["aspect_ratio"], "16:9", "{out}");
        assert_eq!(out["duration"], 6, "{out}");
        assert_eq!(out["request_id"], "req-xai-1", "{out}");
        assert_eq!(out["operation"], "generate", "{out}");
        assert_eq!(out["resolution"], "720p", "{out}");
        assert_eq!(
            out["usage"],
            json!({"credits": 10, "cost": "0.42"}),
            "{out}"
        );
        assert!(
            !out.to_string().contains("xai-secret"),
            "key must never surface: {out}"
        );

        let captured = fake.captured();
        assert_eq!(captured.len(), 3, "{captured:?}");
        assert_eq!(captured[0].method, "POST");
        assert_eq!(
            captured[0].url,
            "https://api.xai.test/v1/videos/generations"
        );
        let idem = header_of(&captured[0], "x-idempotency-key")
            .expect("submit carries an idempotency key");
        assert!(!idem.trim().is_empty());
        for poll in &captured[1..] {
            assert_eq!(poll.method, "GET");
            assert_eq!(poll.url, "https://api.xai.test/v1/videos/req-xai-1");
            assert!(
                header_of(poll, "x-idempotency-key").is_none(),
                "polls carry no idempotency key: {:?}",
                poll.headers
            );
        }
        for req in &captured {
            assert_eq!(
                header_of(req, "authorization").as_deref(),
                Some(["Bearer", "xai-secret"].join(" ").as_str()),
                "{req:?}"
            );
        }
    }
}
