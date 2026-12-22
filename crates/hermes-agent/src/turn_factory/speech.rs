//! Scoped speech credential and endpoint resolution (plan 07 S09).
//!
//! [`resolve_speech_route`] turns one TTS or STT provider selection into
//! the endpoint and credential its HTTP client will use. Every secret
//! comes from the caller's [`ProfileSecrets`] snapshot — the active
//! profile's `.env` over the captured process env — and never from the
//! live process environment, so one daemon serving several profiles
//! cannot send one profile's key on another's turn. Config strings are
//! expanded through that same snapshot (`${VAR}` / `${env:VAR}`); an
//! unresolved reference fails closed naming the setting.
//!
//! Endpoint rules:
//! - An explicit `<surface>.<provider>.base_url` beats the provider's
//!   speech environment variable, which beats the built-in default.
//! - A chat endpoint (`model.base_url`, `OPENAI_BASE_URL`) and the shared
//!   raw `XAI_BASE_URL` are never speech endpoints.
//! - Every endpoint passes [`validated_speech_host`]: https, or http on
//!   loopback only; no userinfo or fragment; a query only on MiniMax's
//!   complete endpoint.
//!
//! [`deepinfra_speech_model`] (plan 07 S09b) picks the DeepInfra speech
//! model: the operator's pin, else the first `tts`/`stt`-tagged model the
//! live catalog serves, fetched with the resolved route's own bearer.
//!
//! [`resolve_tts`] (plan 07 S09c) builds the one synthesis client the
//! profile's `tts.provider` selects, from that vendor's route and its
//! `tts.<provider>` options; the default `edge` engine (plan 07 S16)
//! needs no route or key. Plan 07 S17 adds the local `piper` engine
//! (an installed ONNX voice under the profile cache; never downloaded)
//! and operator command providers (`tts.providers.<name>` with
//! `type: command` and an argv `command` list). Names without a
//! built-in engine in this build (the remaining local engines,
//! anything unknown) are refused by name rather than redirected to
//! another engine.
//!
//! [`resolve_local_stt`] (plan 07 S18b) resolves an already-installed
//! local STT engine — the feature-gated Whisper model when present,
//! the reserved `local_command`, then a configured named command —
//! and [`resolve_stt`] prefers it on implicit selection only. Local
//! engines are never installed or downloaded, and an explicit local
//! selection that is not ready refuses by name instead of uploading
//! audio to a cloud vendor.
//!
//! Errors name the missing key or the offending setting and never carry
//! a key or URL value. [`SpeechRoute`] deliberately derives neither
//! `Debug` nor `Serialize`, so a key cannot reach a log by formatting.

use std::ffi::OsString;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

use hermes_media::ffmpeg::Ffmpeg;
use hermes_media::speech_command::{
    COMMAND_STT_DEFAULT_TIMEOUT, COMMAND_TTS_DEFAULT_TIMEOUT, CommandStt, CommandSttOptions,
    CommandTts, CommandTtsOptions, DEFAULT_COMMAND_TTS_FORMAT, DEFAULT_EDGE_PYTHON,
    DEFAULT_EDGE_VOICE, DEFAULT_KITTENTTS_MODEL, DEFAULT_KITTENTTS_VOICE, DEFAULT_NEUTTS_DEVICE,
    DEFAULT_NEUTTS_MODEL, EdgeTts, LocalNeuralTts,
};
use hermes_media::speech_config::{SpeechConfig, validated_speech_host};
#[cfg(feature = "local-stt")]
use hermes_media::speech_wav::LocalFileStt;
#[cfg(feature = "local-stt")]
use hermes_media::stt::WhisperLocalStt;
use hermes_media::stt::{HttpSttClient, OpenAiSttDialect, RestSttDialect, SttOptions, SttProvider};
use hermes_media::stt_prepare::SttPrepOptions;
use hermes_media::transport::{HttpBody, HttpRequest, HttpTransport, auth_header, join_url};
use hermes_media::tts::{
    DEFAULT_PIPER_BINARY, DEFAULT_PIPER_VOICE, HttpTtsClient, PiperTts, TtsProvider,
};
use hermes_media::tts_cloud::{MistralTts, XaiTts, XaiTtsOptions};
use hermes_media::tts_elevenlabs::ElevenLabsTts;
use hermes_media::tts_gemini::{GeminiTts, compose_gemini_prompt};
use hermes_media::tts_minimax::{MiniMaxTts, MiniMaxTtsOptions};
use hermes_tools::handler_fn;
use hermes_tools::text_to_speech::{SpeechSink, TtsEngine, TtsResolveFuture};
use serde_json::{Value, json};

use super::{ProfileSecrets, secret_nonempty};

/// Refusal for the managed `nous` speech alias until the shared Nous
/// Tool Gateway resolves an entitled `openai-audio` route.
pub const NOUS_GATEWAY_UNAVAILABLE: &str =
    "the Nous Tool Gateway is not available (not entitled or unreachable)";

/// OpenAI speech default (plan 07 S02: the resolver supplies it).
pub const OPENAI_SPEECH_BASE_URL: &str = "https://api.openai.com/v1";

/// Groq transcription default (plan 07 S07).
pub const GROQ_SPEECH_BASE_URL: &str = "https://api.groq.com/openai/v1";

/// DeepInfra OpenAI-compatible speech default (plan 07 S07/S09).
pub const DEEPINFRA_SPEECH_BASE_URL: &str = "https://api.deepinfra.com/v1/openai";

/// ElevenLabs transcription default (plan 07 S08). Synthesis uses
/// [`hermes_media::tts_elevenlabs::DEFAULT_BASE_URL`], which the
/// synthesis client extends with `/v1` itself.
pub const ELEVENLABS_STT_BASE_URL: &str = "https://api.elevenlabs.io/v1";

/// Registrable domain of the official global MiniMax endpoint
/// ([`hermes_media::tts_minimax::DEFAULT_ENDPOINT`]).
const MINIMAX_GLOBAL_DOMAIN: &str = "minimax.io";

/// Registrable domain of the official China MiniMax endpoint
/// ([`hermes_media::tts_minimax::DEFAULT_CN_ENDPOINT`]).
const MINIMAX_CN_DOMAIN: &str = "minimaxi.com";

/// OpenAI key chain after an explicit `<surface>.openai.api_key`.
const OPENAI_KEY_ENVS: [&str; 2] = ["VOICE_TOOLS_OPENAI_KEY", "OPENAI_API_KEY"];

/// DeepInfra catalog query (upstream `_fetch_deepinfra_catalog`): only
/// models DeepInfra serves, in Hermes ranking order.
const DEEPINFRA_CATALOG_QUERY: &str = "filter=true&sort_by=hermes";

/// Wall-clock bound on one DeepInfra catalog lookup (plan 07 S09b).
const DEEPINFRA_CATALOG_TIMEOUT: Duration = Duration::from_secs(5);

/// Largest catalog body read (plan 07 S09b: 1 MiB).
const DEEPINFRA_CATALOG_MAX_BYTES: usize = 1024 * 1024;

/// Which speech surface a route serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeechKind {
    Tts,
    Stt,
}

impl SpeechKind {
    /// Config section name (`tts` / `stt`).
    pub fn surface(self) -> &'static str {
        match self {
            Self::Tts => "tts",
            Self::Stt => "stt",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Tts => "TTS",
            Self::Stt => "STT",
        }
    }

    /// The exact `metadata.tags` entry the DeepInfra catalog uses for
    /// this surface.
    fn catalog_tag(self) -> &'static str {
        match self {
            Self::Tts => "tts",
            Self::Stt => "stt",
        }
    }
}

/// One resolved speech endpoint and credential.
///
/// No `Debug`/`Serialize` on purpose: `key` is a live secret.
pub struct SpeechRoute {
    /// Canonical lowercase provider name.
    pub provider: String,
    /// Validated base URL (MiniMax: the complete endpoint), trailing
    /// slashes removed.
    pub base_url: String,
    /// Credential to send; `None` means send no auth header at all.
    pub key: Option<String>,
    /// Whether the route goes through the managed Nous gateway. Always
    /// `false` today: the managed route refuses until it exists.
    pub managed: bool,
}

/// Static description of a directly keyed provider.
struct DirectProvider {
    name: &'static str,
    /// Human-readable vendor name for errors.
    label: &'static str,
    /// Profile secrets tried in order.
    key_envs: &'static [&'static str],
    /// Speech-specific base URL variable, if the provider has one.
    base_env: Option<&'static str>,
    default_base: &'static str,
    /// Auth modes upstream supports that this build cannot use yet,
    /// named in the missing-key error.
    unavailable_auth: Option<&'static str>,
}

/// Resolve the endpoint and credential for `provider` on `kind`.
///
/// `config` is the profile's merged config; `secrets` is the active
/// profile's snapshot (`None` means no secrets at all). Reads no files,
/// no process environment, and makes no network call.
pub fn resolve_speech_route(
    kind: SpeechKind,
    provider: &str,
    config: &Value,
    secrets: Option<&ProfileSecrets>,
) -> Result<SpeechRoute, String> {
    let name = provider.trim().to_ascii_lowercase();
    let section = SpeechConfig::new(config).section(kind.surface(), &name);
    let direct = |spec: DirectProvider| resolve_direct(kind, &spec, section, secrets);
    match (kind, name.as_str()) {
        (_, "nous") => Err(NOUS_GATEWAY_UNAVAILABLE.to_owned()),
        (_, "openai") => resolve_openai(kind, section, secrets),
        (SpeechKind::Stt, "groq") => direct(DirectProvider {
            name: "groq",
            label: "Groq",
            key_envs: &["GROQ_API_KEY"],
            base_env: Some("GROQ_BASE_URL"),
            default_base: GROQ_SPEECH_BASE_URL,
            unavailable_auth: None,
        }),
        (_, "deepinfra") => direct(DirectProvider {
            name: "deepinfra",
            label: "DeepInfra",
            key_envs: &["DEEPINFRA_API_KEY"],
            base_env: Some("DEEPINFRA_BASE_URL"),
            default_base: DEEPINFRA_SPEECH_BASE_URL,
            unavailable_auth: None,
        }),
        (_, "mistral") => direct(DirectProvider {
            name: "mistral",
            label: "Mistral",
            key_envs: &["MISTRAL_API_KEY"],
            base_env: None,
            default_base: hermes_media::tts_cloud::DEFAULT_MISTRAL_BASE_URL,
            unavailable_auth: None,
        }),
        (_, "xai") => direct(DirectProvider {
            name: "xai",
            label: "xAI",
            key_envs: &["XAI_API_KEY"],
            base_env: match kind {
                SpeechKind::Stt => Some("XAI_STT_BASE_URL"),
                SpeechKind::Tts => None,
            },
            default_base: hermes_media::tts_cloud::DEFAULT_XAI_BASE_URL,
            unavailable_auth: Some(
                "xAI OAuth credentials are not supported for speech yet; set XAI_API_KEY",
            ),
        }),
        (_, "elevenlabs") => direct(DirectProvider {
            name: "elevenlabs",
            label: "ElevenLabs",
            key_envs: &["ELEVENLABS_API_KEY"],
            base_env: match kind {
                SpeechKind::Stt => Some("ELEVENLABS_STT_BASE_URL"),
                SpeechKind::Tts => None,
            },
            default_base: match kind {
                SpeechKind::Stt => ELEVENLABS_STT_BASE_URL,
                SpeechKind::Tts => hermes_media::tts_elevenlabs::DEFAULT_BASE_URL,
            },
            unavailable_auth: None,
        }),
        (SpeechKind::Tts, "gemini") => direct(DirectProvider {
            name: "gemini",
            label: "Gemini",
            key_envs: &["GEMINI_API_KEY", "GOOGLE_API_KEY"],
            base_env: Some("GEMINI_BASE_URL"),
            default_base: hermes_media::tts_gemini::DEFAULT_BASE_URL,
            unavailable_auth: None,
        }),
        (SpeechKind::Tts, "minimax") => resolve_minimax(section, secrets),
        _ => Err(format!(
            "{} provider '{name}' is not available",
            kind.label()
        )),
    }
}

/// OpenAI: explicit `<surface>.openai.api_key`, then (STT only) a
/// keyless operator-configured local/LAN server, then
/// `VOICE_TOOLS_OPENAI_KEY`, then `OPENAI_API_KEY`.
fn resolve_openai(
    kind: SpeechKind,
    section: &Value,
    secrets: Option<&ProfileSecrets>,
) -> Result<SpeechRoute, String> {
    let surface = kind.surface();
    let config_key = config_string(section, surface, "openai", "api_key", secrets)?;
    let base_env = match kind {
        SpeechKind::Stt => Some("STT_OPENAI_BASE_URL"),
        SpeechKind::Tts => None,
    };
    let base = resolve_base(
        kind,
        "openai",
        section,
        secrets,
        base_env,
        OPENAI_SPEECH_BASE_URL,
        false,
    )?;
    let key = match config_key {
        Some(key) => Some(key),
        // An operator's own local server takes no bearer: profile keys
        // are for the vendor, never for whatever listens on the LAN.
        None if kind == SpeechKind::Stt && base.operator && is_local_or_lan_host(&base.host) => {
            None
        }
        None => Some(first_secret(secrets, &OPENAI_KEY_ENVS).ok_or_else(|| {
            format!(
                "OpenAI {} requires {surface}.openai.api_key, {} or {} in the active profile",
                kind.label(),
                OPENAI_KEY_ENVS[0],
                OPENAI_KEY_ENVS[1]
            )
        })?),
    };
    Ok(SpeechRoute {
        provider: "openai".to_owned(),
        base_url: base.url,
        key,
        managed: false,
    })
}

fn resolve_direct(
    kind: SpeechKind,
    spec: &DirectProvider,
    section: &Value,
    secrets: Option<&ProfileSecrets>,
) -> Result<SpeechRoute, String> {
    let base = resolve_base(
        kind,
        spec.name,
        section,
        secrets,
        spec.base_env,
        spec.default_base,
        false,
    )?;
    let key = first_secret(secrets, spec.key_envs).ok_or_else(|| {
        let mut message = format!(
            "{} {} requires {} in the active profile",
            spec.label,
            kind.label(),
            spec.key_envs.join(" or ")
        );
        if let Some(note) = spec.unavailable_auth {
            message.push_str(" (");
            message.push_str(note);
            message.push(')');
        }
        message
    })?;
    Ok(SpeechRoute {
        provider: spec.name.to_owned(),
        base_url: base.url,
        key: Some(key),
        managed: false,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MiniMaxRegion {
    Global,
    China,
}

/// MiniMax TTS: the region picks the key and the endpoint together, and
/// an endpoint on the other region's official domain is refused.
fn resolve_minimax(
    section: &Value,
    secrets: Option<&ProfileSecrets>,
) -> Result<SpeechRoute, String> {
    use hermes_media::tts_minimax::{DEFAULT_CN_ENDPOINT, DEFAULT_ENDPOINT};

    let global_key = secret_nonempty(secrets, "MINIMAX_API_KEY");
    let china_key = secret_nonempty(secrets, "MINIMAX_CN_API_KEY");
    let configured = config_string(section, "tts", "minimax", "region", secrets)?
        .map(|region| region.to_ascii_lowercase());
    let region = match configured.as_deref() {
        None if global_key.is_none() && china_key.is_some() => MiniMaxRegion::China,
        None | Some("global") => MiniMaxRegion::Global,
        Some("cn") => MiniMaxRegion::China,
        Some(_) => return Err("tts.minimax.region must be 'global' or 'cn'".to_owned()),
    };
    let (key_name, key, default_endpoint, region_label, foreign_domain, foreign_label) =
        match region {
            MiniMaxRegion::Global => (
                "MINIMAX_API_KEY",
                global_key,
                DEFAULT_ENDPOINT,
                "global",
                MINIMAX_CN_DOMAIN,
                "China",
            ),
            MiniMaxRegion::China => (
                "MINIMAX_CN_API_KEY",
                china_key,
                DEFAULT_CN_ENDPOINT,
                "China",
                MINIMAX_GLOBAL_DOMAIN,
                "global",
            ),
        };
    let key = key.ok_or_else(|| {
        format!("MiniMax TTS ({region_label} region) requires {key_name} in the active profile")
    })?;
    let base = resolve_base(
        SpeechKind::Tts,
        "minimax",
        section,
        secrets,
        None,
        default_endpoint,
        true,
    )?;
    if host_in_domain(&base.host, foreign_domain) {
        return Err(format!(
            "{} points at the official MiniMax {foreign_label} endpoint, but the {region_label} \
             region uses {key_name}; set tts.minimax.region to match the endpoint",
            base.setting
        ));
    }
    Ok(SpeechRoute {
        provider: "minimax".to_owned(),
        base_url: base.url,
        key: Some(key),
        managed: false,
    })
}

/// The DeepInfra model for `kind`: a nonblank `pinned` id (trimmed)
/// returns at once with no HTTP call; otherwise the first id the live
/// catalog serves whose `metadata.tags` holds exactly `tts` / `stt`.
///
/// The catalog is `GET {route.base_url}/models?filter=true&sort_by=hermes`
/// through `transport`, carrying only `route`'s own bearer, bounded to
/// five seconds and a 1 MiB body. The route's base is the OpenAI-compatible
/// one ([`DEEPINFRA_SPEECH_BASE_URL`] or the operator's), so `models` is
/// joined relative to it and never gains a second `/openai` segment.
/// Entries with a blank id, missing or null metadata, or no exact tag are
/// skipped; a chat model is never substituted. Any failure (transport,
/// timeout, status, body cap, shape, no match) returns the one
/// "No DeepInfra … model available" message naming the pin setting, and
/// never a key or URL. Nothing is cached across calls: the caller keeps
/// the resolved id for the client it builds.
pub async fn deepinfra_speech_model(
    kind: SpeechKind,
    pinned: Option<&str>,
    route: &SpeechRoute,
    transport: &dyn HttpTransport,
) -> Result<String, String> {
    deepinfra_speech_model_within(kind, pinned, route, transport, DEEPINFRA_CATALOG_TIMEOUT).await
}

/// [`deepinfra_speech_model`] with an explicit catalog deadline.
async fn deepinfra_speech_model_within(
    kind: SpeechKind,
    pinned: Option<&str>,
    route: &SpeechRoute,
    transport: &dyn HttpTransport,
    limit: Duration,
) -> Result<String, String> {
    if let Some(pin) = pinned.map(str::trim).filter(|pin| !pin.is_empty()) {
        return Ok(pin.to_owned());
    }
    // The catalog request carries the route's bearer: never send another
    // vendor's key to it, nor DeepInfra's key to another vendor.
    if route.provider != "deepinfra" {
        return Err(format!(
            "the DeepInfra {} catalog needs a deepinfra speech route, not '{}'",
            kind.label(),
            route.provider
        ));
    }
    let request = HttpRequest {
        method: "GET".to_owned(),
        url: join_url(
            &route.base_url,
            &format!("models?{DEEPINFRA_CATALOG_QUERY}"),
        ),
        headers: auth_header(&route.key),
        body: HttpBody::Empty,
    };
    let fetch = with_deadline(
        limit,
        transport.execute_limited(&request, DEEPINFRA_CATALOG_MAX_BYTES),
    )
    .map_err(|e| {
        format!(
            "could not start the DeepInfra {} catalog deadline timer: {e}",
            kind.label()
        )
    })?;
    let Some(Ok(response)) = fetch.await else {
        return Err(no_deepinfra_model(kind));
    };
    if !(200..300).contains(&response.status) {
        return Err(no_deepinfra_model(kind));
    }
    let catalog: Value =
        serde_json::from_slice(&response.body).map_err(|_| no_deepinfra_model(kind))?;
    first_tagged_model(&catalog, kind.catalog_tag()).ok_or_else(|| no_deepinfra_model(kind))
}

/// Upstream's "nothing usable in the catalog" message for `kind`.
fn no_deepinfra_model(kind: SpeechKind) -> String {
    format!(
        "No DeepInfra {} model available. Pin one (a DeepInfra model id) under \
         {}.deepinfra.model or check connectivity so the live catalog can be fetched.",
        kind.label(),
        kind.surface()
    )
}

/// First nonblank `data[].id` whose `metadata.tags` array holds `tag`
/// exactly, in catalog order.
fn first_tagged_model(catalog: &Value, tag: &str) -> Option<String> {
    catalog.get("data")?.as_array()?.iter().find_map(|entry| {
        let id = entry.get("id")?.as_str()?.trim();
        if id.is_empty() {
            return None;
        }
        let tags = entry.get("metadata")?.get("tags")?.as_array()?;
        tags.iter()
            .any(|candidate| candidate.as_str() == Some(tag))
            .then(|| id.to_owned())
    })
}

/// One synthesis engine resolved for the active profile (plan 07 S09c).
///
/// No `Debug` on purpose: `provider` holds a live key.
pub struct ResolvedTts {
    /// The configured vendor's client; carries only that vendor's route.
    pub provider: Arc<dyn TtsProvider>,
    /// Default per-call speed when the caller gives none: provider speed,
    /// else `tts.speed`, for OpenAI, DeepInfra and xAI. `None` sends the
    /// vendor default (and always for vendors that ignore per-call speed,
    /// including MiniMax, whose configured speed lives in its client).
    pub speed: Option<f32>,
    /// The vendor can return Opus itself (upstream's OpenAI, ElevenLabs,
    /// Mistral and Gemini set); others produce compatibility output that
    /// delivery converts.
    pub wants_native_opus: bool,
    /// The engine may attempt a voice-note delivery where the platform
    /// supports one. Every built-in engine may.
    pub voice_opt_in: bool,
    /// Characters the engine adds around the spoken text (the Gemini
    /// persona header), subtracted from the chunking cap.
    pub prompt_overhead: usize,
    /// Container a WAV-only or command engine must be asked for; `None`
    /// for every HTTP engine (the caller picks).
    pub preferred_format: Option<String>,
}

impl ResolvedTts {
    /// The speed one request should carry: the caller's override when
    /// given, else the resolved default.
    pub fn request_speed(&self, override_speed: Option<f32>) -> Option<f32> {
        override_speed.or(self.speed)
    }
}

/// Default OpenAI synthesis model (plan 07 S02, upstream
/// `DEFAULT_OPENAI_MODEL`).
pub const OPENAI_TTS_DEFAULT_MODEL: &str = "gpt-4o-mini-tts";

/// Default OpenAI synthesis voice (plan 07 S02).
pub const OPENAI_TTS_DEFAULT_VOICE: &str = "alloy";

/// Default DeepInfra synthesis voice (plan 07 S02, `tts.deepinfra.voice`).
pub const DEEPINFRA_TTS_DEFAULT_VOICE: &str = "default";

/// Largest Gemini persona file read (plan 07 S09c: 16 KiB). A larger
/// file is refused whole rather than cut mid-instruction.
pub const GEMINI_PERSONA_MAX_BYTES: u64 = 16 * 1024;

/// Profile secret consulted for the MiniMax `GroupId` after
/// `tts.minimax.group_id`.
const MINIMAX_GROUP_ID_ENV: &str = "MINIMAX_GROUP_ID";

/// TTS provider names with a built-in engine. A
/// `tts.providers.<name>` command provider may not shadow any of them.
/// `neutts` / `kittentts` left this reserved set when their built-in
/// arms landed (plan 07 S17b); the resolver's literal match arms still
/// win over a same-named command provider.
const BUILTIN_TTS_NAMES: [&str; 10] = [
    "openai",
    "deepinfra",
    "elevenlabs",
    "mistral",
    "xai",
    "minimax",
    "gemini",
    "edge",
    "nous",
    "piper",
];

/// `tts.piper` keys this client does not pass to the chosen piper
/// executable. Setting one is a named error rather than a silently
/// ignored knob (plan 07 S17). The synthesis knobs the executable does
/// support (`length_scale`, `noise_scale`, `noise_w_scale`,
/// `sentence_silence`) are read in [`resolve_piper`].
const UNSUPPORTED_PIPER_KNOBS: [&str; 5] =
    ["cuda", "use_cuda", "onnx_provider", "device", "sample_rate"];

/// Resolve the active profile's synthesis engine.
///
/// `tts.provider` is trimmed and lowercased (default `edge`); only the
/// selected vendor's route and key are resolved, through
/// [`resolve_speech_route`], so every other configured key stays unused.
/// Options are read from `tts.<provider>.<option>` with case-sensitive
/// option keys; blank or missing strings take the client's documented
/// defaults and invalid numbers take the vendor default. No HTTP call is
/// made, except DeepInfra's catalog lookup when `tts.deepinfra.model` is
/// unpinned. Gemini's `tts.gemini.persona_prompt_file` is read only from
/// inside `home`.
///
/// The default `edge` engine (plan 07 S16) is the local Python
/// sidecar: `tts.edge.python` (default `python3`) and `tts.edge.voice`
/// (default `en-US-AriaNeural`), with its speed layered provider >
/// global > 1.0 into the client.
///
/// The `piper` engine (plan 07 S17) resolves an installed ONNX voice
/// (`tts.piper.voice`, default `en_US-lessac-medium`) from an explicit
/// `model_path` or under `voices_dir` / the profile `cache/piper`
/// directory, with the adjacent JSON config when present; a missing
/// voice is a named error and voices are never downloaded. The
/// `neutts` / `kittentts` engines (plan 07 S17b) are local Python
/// sidecars (WAV-preferring, explicit selection only, installed or
/// cached models only): NeuTTS requires the configured
/// `tts.neutts.ref_audio` + `ref_text` pair, KittenTTS takes
/// `tts.kittentts.{model,voice,speed,clean_text}`. Any other
/// name may select an operator command provider:
/// `tts.providers.<name>` with `type: command` and an argv `command`
/// list (a shell scalar is refused). A name without a built-in engine
/// or a command provider — the remaining local engines, until their
/// tasks land — fails with `TTS provider '<name>' is not available`:
/// text is never sent to a different engine than the one chosen.
pub async fn resolve_tts(
    home: &Path,
    config: &Value,
    secrets: Option<&ProfileSecrets>,
    transport: Arc<dyn HttpTransport>,
) -> Result<ResolvedTts, String> {
    let speech = SpeechConfig::new(config);
    let name = speech.tts_provider().trim().to_ascii_lowercase();
    let section = speech.section("tts", &name);
    let global = config
        .get("tts")
        .filter(|value| value.is_object())
        .unwrap_or(&Value::Null);
    let text = |field: &str| -> Result<String, String> {
        Ok(config_string(section, "tts", &name, field, secrets)?.unwrap_or_default())
    };
    let media = |e: hermes_media::MediaError| format!("TTS provider '{name}' setup failed: {e}");
    let http =
        |provider: Arc<dyn TtsProvider>, speed: Option<f32>, wants_native_opus: bool| ResolvedTts {
            provider,
            speed,
            wants_native_opus,
            voice_opt_in: true,
            prompt_overhead: 0,
            preferred_format: None,
        };
    match name.as_str() {
        "openai" => {
            let route = resolve_speech_route(SpeechKind::Tts, &name, config, secrets)?;
            let client = HttpTtsClient::new(
                "openai",
                &route.base_url,
                route.key,
                nonblank_or(text("model")?, OPENAI_TTS_DEFAULT_MODEL),
                Some(nonblank_or(text("voice")?, OPENAI_TTS_DEFAULT_VOICE)),
                transport,
            )
            .map_err(media)?
            .with_openai_options(
                nonblank(text("language")?),
                nonblank(text("consent_attestation")?),
            );
            Ok(http(Arc::new(client), layered_speed(section, global), true))
        }
        "deepinfra" => {
            let route = resolve_speech_route(SpeechKind::Tts, &name, config, secrets)?;
            let pin = text("model")?;
            let model = deepinfra_speech_model(
                SpeechKind::Tts,
                Some(pin.as_str()),
                &route,
                transport.as_ref(),
            )
            .await?;
            let client = HttpTtsClient::new(
                "deepinfra",
                &route.base_url,
                route.key,
                model,
                Some(nonblank_or(text("voice")?, DEEPINFRA_TTS_DEFAULT_VOICE)),
                transport,
            )
            .map_err(media)?;
            Ok(http(
                Arc::new(client),
                layered_speed(section, global),
                false,
            ))
        }
        "elevenlabs" => {
            let route = resolve_speech_route(SpeechKind::Tts, &name, config, secrets)?;
            let client = ElevenLabsTts::new(
                &route.base_url,
                route.key.unwrap_or_default(),
                text("model_id")?,
                text("voice_id")?,
                transport,
            )
            .map_err(media)?;
            Ok(http(Arc::new(client), None, true))
        }
        "mistral" => {
            let route = resolve_speech_route(SpeechKind::Tts, &name, config, secrets)?;
            let client = MistralTts::new(
                &route.base_url,
                route.key.unwrap_or_default(),
                text("model")?,
                text("voice_id")?,
                transport,
            )
            .map_err(media)?;
            Ok(http(Arc::new(client), None, true))
        }
        "xai" => {
            let route = resolve_speech_route(SpeechKind::Tts, &name, config, secrets)?;
            let speed = layered_speed(section, global);
            let defaults = XaiTtsOptions::default();
            let options = XaiTtsOptions {
                voice_id: text("voice_id")?,
                language: text("language")?,
                sample_rate: config_u32(section, "sample_rate").unwrap_or(defaults.sample_rate),
                bit_rate: config_u32(section, "bit_rate").unwrap_or(defaults.bit_rate),
                speed,
                optimize_streaming_latency: config_integer(section, "optimize_streaming_latency")
                    .and_then(|value| u8::try_from(value).ok())
                    .unwrap_or(defaults.optimize_streaming_latency),
                text_normalization: config_bool(section, "text_normalization")
                    .unwrap_or(defaults.text_normalization),
                auto_speech_tags: config_bool(section, "auto_speech_tags")
                    .unwrap_or(defaults.auto_speech_tags),
            };
            let client = XaiTts::new(
                &route.base_url,
                route.key.unwrap_or_default(),
                options,
                transport,
            )
            .map_err(media)?;
            Ok(http(Arc::new(client), speed, false))
        }
        "minimax" => {
            let route = resolve_speech_route(SpeechKind::Tts, &name, config, secrets)?;
            let defaults = MiniMaxTtsOptions::default();
            let group_id = nonblank(text("group_id")?)
                .or_else(|| secret_nonempty(secrets, MINIMAX_GROUP_ID_ENV));
            let options = MiniMaxTtsOptions {
                model: text("model")?,
                voice_id: text("voice_id")?,
                group_id,
                speed: config_f32(section, "speed").unwrap_or(defaults.speed),
                vol: config_f32(section, "vol").unwrap_or(defaults.vol),
                pitch: config_integer(section, "pitch")
                    .and_then(|value| i32::try_from(value).ok())
                    .unwrap_or(defaults.pitch),
                emotion: text("emotion")?,
                sample_rate: config_u32(section, "sample_rate").unwrap_or(defaults.sample_rate),
                bitrate: config_u32(section, "bitrate").unwrap_or(defaults.bitrate),
            };
            let client = MiniMaxTts::new(
                &route.base_url,
                route.key.unwrap_or_default(),
                options,
                transport,
            )
            .map_err(media)?;
            // MiniMax speaks at its own configured speed; a per-call
            // speed is ignored, as upstream does.
            Ok(http(Arc::new(client), None, false))
        }
        "gemini" => {
            let route = resolve_speech_route(SpeechKind::Tts, &name, config, secrets)?;
            let persona = gemini_persona(home, &text("persona_prompt_file")?);
            let prompt_overhead = compose_gemini_prompt("", &persona).chars().count();
            let client = GeminiTts::new(
                &route.base_url,
                route.key.unwrap_or_default(),
                text("model")?,
                text("voice")?,
                persona,
                // Zero selects the client's 32,000-character default; the
                // operator's `max_text_length` is applied by chunking.
                0,
                transport,
            )
            .map_err(media)?;
            Ok(ResolvedTts {
                prompt_overhead,
                ..http(Arc::new(client), None, true)
            })
        }
        "edge" => {
            // The default engine: a local Python sidecar with no route
            // or key. The layered speed lives in the client (provider >
            // global > 1.0); a per-call override still wins over it.
            let speed = layered_speed(section, global);
            let client = EdgeTts::new(
                PathBuf::from(nonblank_or(text("python")?, DEFAULT_EDGE_PYTHON)),
                nonblank_or(text("voice")?, DEFAULT_EDGE_VOICE),
                speed.unwrap_or(1.0),
            )
            .map_err(media)?;
            let mut resolved = http(Arc::new(client), speed, false);
            resolved.preferred_format = Some("mp3".to_owned());
            Ok(resolved)
        }
        "piper" => resolve_piper(home, section, secrets),
        "neutts" => resolve_neutts(home, section, secrets),
        "kittentts" => resolve_kittentts(section, secrets),
        "nous" => Err(NOUS_GATEWAY_UNAVAILABLE.to_owned()),
        // Any other name may be an operator command provider.
        _ => resolve_command_tts(&name, config, global),
    }
}

/// `text_to_speech` tool configuration for one turn profile (plan 07
/// S13). Captures the owned profile home, merged config, secrets
/// snapshot, and HTTP transport; nothing is read from files, the
/// process environment, or the network here. The synthesis engine
/// resolves lazily through [`resolve_tts`] on first dispatch (after
/// the tool handler's local validation), mapped field-for-field
/// from [`ResolvedTts`] into the tool crate's engine shape. The
/// audio root is `media_roots(home).0.join("audio")` (the profile
/// `cache/audio` directory); `platform` comes from the caller only
/// (the shared core builder passes `default`; chat composition
/// supplies its own platform through S14a). The ElevenLabs
/// `find_voices` callback is bound only when the configured
/// provider is ElevenLabs, and resolves the same route and key at
/// call time. A missing provider key or route surfaces as a typed
/// error on invocation, never at registration.
pub fn tts_tool_config(
    home: &Path,
    config: &Value,
    secrets: Option<&ProfileSecrets>,
    transport: Arc<dyn HttpTransport>,
    platform: &str,
) -> hermes_tools::text_to_speech::TtsToolConfig {
    let audio_root = super::media_roots(home).0.join("audio");
    let provider_name = SpeechConfig::new(config)
        .tts_provider()
        .trim()
        .to_ascii_lowercase();
    let elevenlabs = provider_name == "elevenlabs";
    let tts_section = config
        .get("tts")
        .filter(|value| value.is_object())
        .cloned()
        .unwrap_or(Value::Null);
    let resolve_home = home.to_path_buf();
    let resolve_config = config.clone();
    let resolve_secrets = secrets.cloned();
    let resolve_transport = transport.clone();
    let resolve: Arc<dyn Fn() -> TtsResolveFuture + Send + Sync> = Arc::new(move || {
        let home = resolve_home.clone();
        let config = resolve_config.clone();
        let secrets = resolve_secrets.clone();
        let transport = resolve_transport.clone();
        Box::pin(async move {
            let resolved = resolve_tts(&home, &config, secrets.as_ref(), transport).await?;
            Ok(TtsEngine {
                provider: resolved.provider,
                speed: resolved.speed,
                wants_native_opus: resolved.wants_native_opus,
                voice_opt_in: resolved.voice_opt_in,
                prompt_overhead: resolved.prompt_overhead,
                preferred_format: resolved.preferred_format,
            })
        })
    });
    let find_voices = if elevenlabs {
        Some(elevenlabs_find_voices_handler(config, secrets, transport))
    } else {
        None
    };
    hermes_tools::text_to_speech::TtsToolConfig {
        audio_root,
        platform: platform.to_owned(),
        tts: tts_section,
        elevenlabs,
        resolve,
        find_voices,
        speech_sink: None,
    }
}

/// One chat turn's trusted speech destination (plan 07 S14a): the
/// platform the message arrived on and the per-turn typed sink its
/// worker created for that admitted event. Built only by the
/// messaging worker from the post-admission event; tool arguments
/// can never supply or override either field.
pub struct ChatSpeech {
    /// Arrival platform (`telegram`, `matrix`, ...).
    pub platform: String,
    /// Bounded per-turn speech outbox sink.
    pub sink: SpeechSink,
}

/// [`tts_tool_config`] for a chat turn (plan 07 S14a): when a
/// [`ChatSpeech`] destination is present, its trusted platform and
/// sink replace the caller platform (`default` on the shared
/// builder path) and the absent sink. Without one, the result is
/// exactly [`tts_tool_config`]'s.
pub fn tts_tool_config_with_chat_speech(
    home: &Path,
    config: &Value,
    secrets: Option<&ProfileSecrets>,
    transport: Arc<dyn HttpTransport>,
    platform: &str,
    speech: Option<&ChatSpeech>,
) -> hermes_tools::text_to_speech::TtsToolConfig {
    let mut cfg = tts_tool_config(home, config, secrets, transport, platform);
    if let Some(speech) = speech {
        cfg.platform = speech.platform.clone();
        cfg.speech_sink = Some(speech.sink.clone());
    }
    cfg
}

/// The ElevenLabs `find_voices` search callback (plan 07 S03b),
/// bound only for the ElevenLabs provider (plan 07 S13). Each call
/// re-resolves the ElevenLabs TTS route and profile key through
/// [`resolve_speech_route`] — the same route synthesis uses — so a
/// missing key names the setting and never reaches the wire. The
/// configured `tts.elevenlabs.voice_id` rides along as the reported
/// configured voice. Errors are success-false payloads; neither
/// the key nor the base URL appears in them.
fn elevenlabs_find_voices_handler(
    config: &Value,
    secrets: Option<&ProfileSecrets>,
    transport: Arc<dyn HttpTransport>,
) -> hermes_tools::ToolHandler {
    let config = config.clone();
    let secrets = secrets.cloned();
    handler_fn(move |find: Value| {
        let config = config.clone();
        let secrets = secrets.clone();
        let transport = transport.clone();
        async move {
            let failure = |message: String| Err(json!({"success": false, "error": message}));
            let route = match resolve_speech_route(
                SpeechKind::Tts,
                "elevenlabs",
                &config,
                secrets.as_ref(),
            ) {
                Ok(route) => route,
                Err(message) => return failure(message),
            };
            let section = SpeechConfig::new(&config).section("tts", "elevenlabs");
            let configured_voice =
                match config_string(section, "tts", "elevenlabs", "voice_id", secrets.as_ref()) {
                    Ok(voice) => voice.filter(|voice| !voice.trim().is_empty()),
                    Err(message) => return failure(message),
                };
            let found = hermes_media::elevenlabs_voices::search_voices(
                transport.as_ref(),
                &route.base_url,
                route.key.as_deref().unwrap_or_default(),
                configured_voice.as_deref(),
                &find,
            )
            .await;
            match found {
                Ok(payload) => Ok(payload),
                Err(error) => failure(error.to_string()),
            }
        }
    })
}

/// Resolve the local Piper engine (plan 07 S17) from `tts.piper`:
/// `binary` (default `piper`), `voice` (default
/// `en_US-lessac-medium`), optional `model_path` / `config_path` /
/// `voices_dir`, `speaker_id` (default 0) and the synthesis knobs the
/// piper executable supports (`length_scale`, `noise_scale`,
/// `noise_w_scale`, `sentence_silence`). With no explicit model path
/// the voice's ONNX file is looked up under `voices_dir`, else the
/// profile `cache/piper` directory, and the adjacent JSON config is
/// used when present. No model is ever downloaded: an absent voice is
/// a named error. Piper is WAV-only, so the preferred format is WAV.
fn resolve_piper(
    home: &Path,
    section: &Value,
    secrets: Option<&ProfileSecrets>,
) -> Result<ResolvedTts, String> {
    let media = |e: hermes_media::MediaError| format!("TTS provider 'piper' setup failed: {e}");
    for knob in UNSUPPORTED_PIPER_KNOBS {
        if section.get(knob).is_some_and(|value| !value.is_null()) {
            return Err(format!(
                "tts.piper.{knob} is not supported by the Piper sidecar client"
            ));
        }
    }
    let text = |field: &str| -> Result<String, String> {
        Ok(config_string(section, "tts", "piper", field, secrets)?.unwrap_or_default())
    };
    let binary = nonblank_or(text("binary")?, DEFAULT_PIPER_BINARY);
    let voice = nonblank_or(text("voice")?, DEFAULT_PIPER_VOICE);
    if voice.starts_with('-')
        || voice.contains('/')
        || voice.contains('\\')
        || voice.contains("..")
        || voice.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(
            "tts.piper.voice must be a plain Piper voice name without path separators".to_owned(),
        );
    }
    let voice_base = voice.strip_suffix(".onnx").unwrap_or(voice.as_str());
    let voices_dir = match nonblank(text("voices_dir")?) {
        Some(dir) => profile_path(home, &dir),
        None => home.join("cache").join("piper"),
    };
    let (model_path, adjacent_json) = match nonblank(text("model_path")?) {
        Some(configured) => {
            let model = profile_path(home, &configured);
            if !model.is_file() {
                return Err(format!(
                    "Piper voice '{voice}' is not installed locally: no model file at \
                     tts.piper.model_path; install the '{voice}' voice locally or fix \
                     tts.piper.model_path (Piper voices are never downloaded automatically)"
                ));
            }
            let adjacent = model.with_extension("json");
            (model, adjacent.is_file().then_some(adjacent))
        }
        None => {
            let candidate = voices_dir.join(format!("{voice_base}.onnx"));
            if !candidate.is_file() {
                return Err(format!(
                    "Piper voice '{voice}' is not installed locally: no ONNX model under \
                     tts.piper.voices_dir or the profile cache/piper directory; install \
                     the '{voice}' voice locally (Piper voices are never downloaded \
                     automatically)"
                ));
            }
            let adjacent = candidate.with_extension("json");
            (candidate, adjacent.is_file().then_some(adjacent))
        }
    };
    let mut client = PiperTts::new("piper", binary, &model_path).map_err(media)?;
    if let Some(configured) = nonblank(text("config_path")?) {
        let configured = profile_path(home, &configured);
        if !configured.is_file() {
            return Err(format!(
                "tts.piper.config_path was not found for Piper voice '{voice}'; \
                 install the '{voice}' voice locally or fix tts.piper.config_path"
            ));
        }
        client = client.with_config(configured).map_err(media)?;
    } else if let Some(adjacent) = adjacent_json {
        client = client.with_config(adjacent).map_err(media)?;
    }
    client = client.with_speaker_id(config_integer(section, "speaker_id").unwrap_or(0));
    for (field, apply) in [
        (
            "length_scale",
            PiperTts::with_length_scale as fn(PiperTts, f32) -> PiperTts,
        ),
        ("noise_scale", PiperTts::with_noise_scale),
        ("noise_w_scale", PiperTts::with_noise_w_scale),
        ("sentence_silence", PiperTts::with_sentence_silence),
    ] {
        if section.get(field).is_some_and(|value| !value.is_null()) {
            let value = config_number(section, field)
                .filter(|value| *value >= 0.0)
                .ok_or_else(|| format!("tts.piper.{field} must be a non-negative number"))?
                as f32;
            client = apply(client, value);
        }
    }
    if let Some(timeout) = config_number(section, "timeout")
        .filter(|value| *value > 0.0)
        .and_then(|s| Duration::try_from_secs_f64(s).ok())
    {
        client = client.with_timeout(timeout);
    }
    let mut resolved = ResolvedTts {
        provider: Arc::new(client),
        speed: None,
        wants_native_opus: false,
        voice_opt_in: true,
        prompt_overhead: 0,
        preferred_format: None,
    };
    resolved.preferred_format = Some("wav".to_owned());
    Ok(resolved)
}

/// Resolve the local NeuTTS engine (plan 07 S17b) from `tts.neutts`:
/// `python` (default `python3`), `model` (default
/// `neuphonic/neutts-air-q4-gguf`), `device` (default `cpu`), and the
/// required reference pair `ref_audio` / `ref_text`. Either missing
/// reference is a named error before anything launches — NeuTTS
/// clones a voice from the pair and no upstream samples are bundled
/// or substituted. Configured references are trusted operator paths:
/// [`profile_path`] resolves relative values against the profile
/// `home`, each must canonicalize to an existing regular file, and
/// only the canonical path reaches the sidecar. Both engines emit
/// WAV, so the preferred format is WAV and central voice conversion
/// stays the delivery layer's job (S11).
fn resolve_neutts(
    home: &Path,
    section: &Value,
    secrets: Option<&ProfileSecrets>,
) -> Result<ResolvedTts, String> {
    let media = |e: hermes_media::MediaError| format!("TTS provider 'neutts' setup failed: {e}");
    let text = |field: &str| -> Result<String, String> {
        Ok(config_string(section, "tts", "neutts", field, secrets)?.unwrap_or_default())
    };
    let ref_audio_raw = text("ref_audio")?;
    let ref_text_raw = text("ref_text")?;
    let mut missing: Vec<&str> = Vec::new();
    if ref_audio_raw.trim().is_empty() {
        missing.push("tts.neutts.ref_audio");
    }
    if ref_text_raw.trim().is_empty() {
        missing.push("tts.neutts.ref_text");
    }
    if !missing.is_empty() {
        return Err(format!(
            "NeuTTS requires a configured reference pair \
             (tts.neutts.ref_audio and tts.neutts.ref_text); missing: {}; \
             no reference samples are bundled or substituted",
            missing.join(", ")
        ));
    }
    let checked_reference = |field: &str, raw: &str| -> Result<PathBuf, String> {
        let candidate = profile_path(home, raw);
        let canonical = std::fs::canonicalize(&candidate).map_err(|_| {
            format!("{field} was not found; configure an existing operator file at {field}")
        })?;
        if !canonical.is_file() {
            return Err(format!("{field} is not a regular file"));
        }
        Ok(canonical)
    };
    let ref_audio = checked_reference("tts.neutts.ref_audio", &ref_audio_raw)?;
    let ref_text = checked_reference("tts.neutts.ref_text", &ref_text_raw)?;
    let python = PathBuf::from(nonblank_or(text("python")?, DEFAULT_EDGE_PYTHON));
    let model = nonblank_or(text("model")?, DEFAULT_NEUTTS_MODEL);
    let device = nonblank_or(text("device")?, DEFAULT_NEUTTS_DEVICE);
    let settings = vec![
        OsString::from(format!("model={model}")),
        OsString::from(format!("device={device}")),
        OsString::from(format!("ref_audio={}", ref_audio.to_string_lossy())),
        OsString::from(format!("ref_text={}", ref_text.to_string_lossy())),
    ];
    let client = LocalNeuralTts::new(python, "neutts".to_owned(), settings).map_err(media)?;
    Ok(ResolvedTts {
        provider: Arc::new(client),
        speed: None,
        wants_native_opus: false,
        voice_opt_in: true,
        prompt_overhead: 0,
        preferred_format: Some("wav".to_owned()),
    })
}

/// Resolve the local KittenTTS engine (plan 07 S17b) from
/// `tts.kittentts`: `python` (default `python3`), `model` (default
/// `KittenML/kitten-tts-nano-0.8-int8`), `voice` (default `Jasper`),
/// `speed` (default 1.0; non-positive or invalid takes the default)
/// and `clean_text` (default true). Like NeuTTS it is explicit
/// selection only, WAV-preferring, and reuses installed or cached
/// models only — the sidecar never installs or fetches (a missing
/// package is a named optional-dependency error at synthesis time).
fn resolve_kittentts(
    section: &Value,
    secrets: Option<&ProfileSecrets>,
) -> Result<ResolvedTts, String> {
    let media = |e: hermes_media::MediaError| format!("TTS provider 'kittentts' setup failed: {e}");
    let text = |field: &str| -> Result<String, String> {
        Ok(config_string(section, "tts", "kittentts", field, secrets)?.unwrap_or_default())
    };
    let python = PathBuf::from(nonblank_or(text("python")?, DEFAULT_EDGE_PYTHON));
    let model = nonblank_or(text("model")?, DEFAULT_KITTENTTS_MODEL);
    let voice = nonblank_or(text("voice")?, DEFAULT_KITTENTTS_VOICE);
    let speed = config_f32(section, "speed")
        .filter(|value| *value > 0.0)
        .unwrap_or(1.0);
    let clean_text = config_bool(section, "clean_text").unwrap_or(true);
    let settings = vec![
        OsString::from(format!("model={model}")),
        OsString::from(format!("voice={voice}")),
        OsString::from(format!("speed={speed}")),
        OsString::from(format!("clean_text={clean_text}")),
    ];
    let client = LocalNeuralTts::new(python, "kittentts".to_owned(), settings).map_err(media)?;
    Ok(ResolvedTts {
        provider: Arc::new(client),
        speed: None,
        wants_native_opus: false,
        voice_opt_in: true,
        prompt_overhead: 0,
        preferred_format: Some("wav".to_owned()),
    })
}

/// Resolve an operator command provider (plan 07 S17) from
/// `tts.providers.<name>`: `type` must be `command` and `command` an
/// argv list of strings (`[program, args...]`); a shell scalar is
/// refused by name. Options: `format` (default MP3), `timeout` seconds
/// (default 120), `voice`, `model`, `speed` (layered provider >
/// global) and `env` (an object of strings). Built-in names are
/// reserved. Without a `providers.<name>` section the name keeps the
/// honest not-available refusal.
fn resolve_command_tts(name: &str, config: &Value, global: &Value) -> Result<ResolvedTts, String> {
    if BUILTIN_TTS_NAMES.contains(&name) {
        return Err(format!("TTS provider '{name}' is not available"));
    }
    let Some(section) = providers_section(config, name) else {
        return Err(format!("TTS provider '{name}' is not available"));
    };
    let kind = raw_config_string(section, "type").to_ascii_lowercase();
    if kind != "command" {
        return Err(format!(
            "tts.providers.{name}.type must be 'command' to use a command TTS provider"
        ));
    }
    let argv: Vec<String> = match section.get("command") {
        Some(Value::Array(items)) if !items.is_empty() => items
            .iter()
            .map(|item| item.as_str().map(str::to_owned))
            .collect::<Option<Vec<String>>>()
            .ok_or_else(|| {
                format!("tts.providers.{name}.command: speech command must be an argv list")
            })?,
        _ => {
            return Err(format!(
                "tts.providers.{name}.command: speech command must be an argv list"
            ));
        }
    };
    let format = {
        let configured = raw_config_string(section, "format");
        if configured.is_empty() {
            DEFAULT_COMMAND_TTS_FORMAT.to_owned()
        } else {
            configured
        }
    };
    let timeout = config_number(section, "timeout")
        .filter(|value| *value > 0.0)
        .and_then(|s| Duration::try_from_secs_f64(s).ok())
        .unwrap_or(COMMAND_TTS_DEFAULT_TIMEOUT);
    let speed = layered_speed(section, global);
    let env = match section.get("env") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Object(entries)) => {
            let mut env = Vec::with_capacity(entries.len());
            for (key, value) in entries {
                let Some(value) = value.as_str() else {
                    return Err(format!("tts.providers.{name}.env.{key} must be a string"));
                };
                env.push((key.clone().into(), value.to_owned().into()));
            }
            env
        }
        Some(_) => {
            return Err(format!(
                "tts.providers.{name}.env must be an object of strings"
            ));
        }
    };
    let options = CommandTtsOptions {
        format,
        timeout,
        voice: raw_config_string(section, "voice"),
        model: raw_config_string(section, "model"),
        speed,
        env,
    };
    let client = CommandTts::new(name.to_owned(), argv, options)
        .map_err(|e| format!("TTS provider '{name}' setup failed: {e}"))?;
    let preferred_format = client.declared_format().to_owned();
    Ok(ResolvedTts {
        provider: Arc::new(client),
        speed,
        wants_native_opus: false,
        // Command output is voice-capable only when delivery staging
        // verifies Opus in the actual container (plan 07 S11/S17).
        voice_opt_in: false,
        prompt_overhead: 0,
        preferred_format: Some(preferred_format),
    })
}

/// The `tts.providers.<name>` object (exact key, then a trimmed
/// case-insensitive match), when it is an object.
fn providers_section<'a>(config: &'a Value, name: &str) -> Option<&'a Value> {
    let tts = config.get("tts")?.as_object()?;
    let providers = tts
        .get("providers")
        .or_else(|| {
            tts.iter()
                .find(|(key, _)| key.trim().eq_ignore_ascii_case("providers"))
                .map(|(_, value)| value)
        })?
        .as_object()?;
    providers
        .get(name)
        .or_else(|| {
            providers
                .iter()
                .find(|(key, _)| key.trim().eq_ignore_ascii_case(name))
                .map(|(_, value)| value)
        })
        .filter(|section| section.is_object())
}

/// Trimmed string at `section.field`, verbatim (no `${VAR}` expansion:
/// command argv and env values are literal operator configuration).
fn raw_config_string(section: &Value, field: &str) -> String {
    section
        .get(field)
        .and_then(Value::as_str)
        .map(|value| value.trim().to_owned())
        .unwrap_or_default()
}

/// `value` as a path: absolute verbatim, relative against the active
/// profile `home` (the Gemini persona rule).
fn profile_path(home: &Path, value: &str) -> PathBuf {
    let path = Path::new(value.trim());
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        home.join(path)
    }
}

/// Speed for engines that honor a per-call speed: the provider's own
/// `speed` when the key is present, else the global `tts.speed`. The
/// first layer that is present decides; an invalid value there (not a
/// positive finite number) means the vendor default (`None`).
fn layered_speed(section: &Value, global: &Value) -> Option<f32> {
    let positive = |value: f32| (value > 0.0).then_some(value);
    if section.get("speed").is_some_and(|value| !value.is_null()) {
        config_f32(section, "speed").and_then(positive)
    } else {
        config_f32(global, "speed").and_then(positive)
    }
}

/// A finite number at `section.key`: a JSON number or a numeric string
/// (YAML may quote it). Booleans and anything else are invalid.
fn config_number(section: &Value, key: &str) -> Option<f64> {
    let number = match section.get(key)? {
        Value::Number(number) => number.as_f64()?,
        Value::String(text) => text.trim().parse::<f64>().ok()?,
        _ => return None,
    };
    number.is_finite().then_some(number)
}

/// [`config_number`] narrowed to a finite `f32`.
fn config_f32(section: &Value, key: &str) -> Option<f32> {
    let narrowed = config_number(section, key)? as f32;
    narrowed.is_finite().then_some(narrowed)
}

/// [`config_number`] when it is a whole number.
fn config_integer(section: &Value, key: &str) -> Option<i64> {
    let number = config_number(section, key)?;
    if number.fract() != 0.0 || number < i64::MIN as f64 || number > i64::MAX as f64 {
        return None;
    }
    Some(number as i64)
}

/// [`config_integer`] within `u32`.
fn config_u32(section: &Value, key: &str) -> Option<u32> {
    config_integer(section, key).and_then(|value| u32::try_from(value).ok())
}

/// A JSON boolean at `section.key`; anything else is invalid.
fn config_bool(section: &Value, key: &str) -> Option<bool> {
    section.get(key)?.as_bool()
}

fn nonblank(value: String) -> Option<String> {
    (!value.trim().is_empty()).then_some(value)
}

fn nonblank_or(value: String, default: &str) -> String {
    nonblank(value).unwrap_or_else(|| default.to_owned())
}

/// The operator's Gemini persona text, or empty for none.
///
/// `file` is resolved against the active profile `home`; an absolute
/// path is accepted only when it lies under that same root. Both sides
/// are canonicalized, so `..` segments and symlinks cannot leave the
/// profile. The file must be a regular file of at most
/// [`GEMINI_PERSONA_MAX_BYTES`] of UTF-8. Any failure warns once,
/// without the path, and synthesizes with no persona.
fn gemini_persona(home: &Path, file: &str) -> String {
    let file = file.trim();
    if file.is_empty() {
        return String::new();
    }
    match read_profile_persona(home, Path::new(file)) {
        Ok(persona) => persona,
        Err(reason) => {
            eprintln!(
                "warning: tts.gemini.persona_prompt_file {reason}; synthesizing without a persona"
            );
            String::new()
        }
    }
}

/// [`gemini_persona`]'s checked read; the error is a generic reason
/// that never names the path.
fn read_profile_persona(home: &Path, file: &Path) -> Result<String, &'static str> {
    use std::io::Read;

    const UNREADABLE: &str = "could not be read";
    let root = std::fs::canonicalize(home).map_err(|_| UNREADABLE)?;
    let candidate = if file.is_absolute() {
        file.to_path_buf()
    } else {
        root.join(file)
    };
    let resolved = std::fs::canonicalize(&candidate).map_err(|_| UNREADABLE)?;
    if !resolved.starts_with(&root) {
        return Err("is outside the active profile");
    }
    let handle = std::fs::File::open(&resolved).map_err(|_| UNREADABLE)?;
    let metadata = handle.metadata().map_err(|_| UNREADABLE)?;
    if !metadata.is_file() {
        return Err("is not a regular file");
    }
    let mut bytes = Vec::new();
    handle
        .take(GEMINI_PERSONA_MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| UNREADABLE)?;
    if bytes.len() as u64 > GEMINI_PERSONA_MAX_BYTES {
        return Err("is larger than 16 KiB");
    }
    String::from_utf8(bytes).map_err(|_| "is not UTF-8 text")
}

/// One transcription engine resolved for the active profile (plan 07 S09d).
///
/// No `Debug` on purpose: `provider` holds a live key.
pub struct ResolvedStt {
    /// The selected vendor's client; carries only that vendor's route.
    pub provider: Arc<dyn SttProvider>,
    /// Per-call hints: `model` is always the final model id the client
    /// sends (the S06 duration limit keys on it), `language` the S01
    /// hint, and `prompt` is never defaulted for cloud engines.
    pub options: SttOptions,
    /// S06b silence trimming and the S06c Silk decoder for this profile.
    pub prep: SttPrepOptions,
}

/// Refusal when `stt.enabled` is false (upstream wording).
pub const STT_DISABLED: &str = "STT is disabled in config.yaml (stt.enabled: false).";

/// Default request timeout for the OpenAI-compatible transcription
/// family (`stt.openai.timeout`, upstream 60 s).
pub const STT_OPENAI_DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);

/// Default transient retries for native OpenAI transcription
/// (`stt.openai.max_retries`, upstream 1).
pub const STT_OPENAI_DEFAULT_MAX_RETRIES: u8 = 1;

/// Profile secret supplying the last-resort language hint (S01).
const STT_LANGUAGE_ENV: &str = "HERMES_LOCAL_STT_LANGUAGE";

/// Profile secret naming the one executable of the reserved
/// `local_command` provider (plan 07 S18b), when `stt.local.command`
/// carries no argv list. One program only: the input and output paths
/// are its two arguments and no shell expansion ever applies.
const STT_LOCAL_COMMAND_ENV: &str = "HERMES_LOCAL_STT_COMMAND";

/// STT provider names with a built-in meaning (plan 07 S18b, the STT
/// analog of [`BUILTIN_TTS_NAMES`]). A `stt.providers.<name>` command
/// provider may not shadow any of them: the resolver's literal cloud,
/// `nous`, `local` and `local_command` arms always win, and the
/// implicit local scan skips these names.
const BUILTIN_STT_NAMES: [&str; 9] = [
    "groq",
    "openai",
    "mistral",
    "xai",
    "elevenlabs",
    "deepinfra",
    "nous",
    "local",
    "local_command",
];

/// Whisper model names accepted for `stt.local.model` without an
/// explicit path (plan 07 S18b; the same catalog the config
/// migrations recognize). Anything else must be an explicit operator
/// path (`stt.local.model_path` or a path-like model value).
#[cfg(feature = "local-stt")]
const KNOWN_LOCAL_WHISPER_MODELS: [&str; 19] = [
    "tiny.en",
    "tiny",
    "base.en",
    "base",
    "small.en",
    "small",
    "medium.en",
    "medium",
    "large-v1",
    "large-v2",
    "large-v3",
    "large",
    "distil-large-v2",
    "distil-medium.en",
    "distil-small.en",
    "distil-large-v3",
    "distil-large-v3.5",
    "large-v3-turbo",
    "turbo",
];

/// Task defaults per vendor (plan 07 S07/S08, mirroring the private
/// dialect defaults in `hermes_media::stt`). Kept here because
/// [`SttOptions::model`] must carry the final id, not a blank.
const OPENAI_STT_DEFAULT_MODEL: &str = "whisper-1";
const GROQ_STT_DEFAULT_MODEL: &str = "whisper-large-v3-turbo";
const MISTRAL_STT_DEFAULT_MODEL: &str = "voxtral-mini-latest";
const XAI_STT_DEFAULT_MODEL: &str = "grok-voice-transcribe-2.0";
const ELEVENLABS_STT_DEFAULT_MODEL: &str = "scribe_v2";

/// Legacy xAI id upstream's `normalize_xai_stt_model` rewrites.
const XAI_LEGACY_STT_MODEL: &str = "grok-stt";

/// OpenAI's transcription catalog: Groq cannot serve these, so the
/// Groq dialect remaps them to its default (S07).
const OPENAI_STT_CATALOG: [&str; 4] = [
    "whisper-1",
    "gpt-4o-mini-transcribe",
    "gpt-4o-transcribe",
    "gpt-transcribe",
];

/// Groq's transcription catalog: native OpenAI cannot serve these (S07).
const GROQ_STT_CATALOG: [&str; 2] = ["whisper-large-v3-turbo", "whisper-large-v3"];

/// Groq models shut down upstream; both OpenAI dialects remap them (S07).
const RETIRED_GROQ_STT_MODELS: [&str; 1] = ["distil-whisper-large-v3-en"];

/// One cloud transcription candidate, in upstream auto-detect order.
/// `key_settings` and `base_env` restate [`resolve_speech_route`]'s STT
/// specs: they decide whether a candidate is usable before its route is
/// resolved, and name the settings in the no-provider error.
struct SttCandidate {
    name: &'static str,
    key_settings: &'static [&'static str],
    base_env: Option<&'static str>,
    default_base: &'static str,
}

/// Auto-detect order until S18 adds the local engines ahead of these.
const STT_AUTODETECT: [SttCandidate; 6] = [
    SttCandidate {
        name: "groq",
        key_settings: &["GROQ_API_KEY"],
        base_env: Some("GROQ_BASE_URL"),
        default_base: GROQ_SPEECH_BASE_URL,
    },
    SttCandidate {
        name: "openai",
        key_settings: &OPENAI_KEY_ENVS,
        base_env: Some("STT_OPENAI_BASE_URL"),
        default_base: OPENAI_SPEECH_BASE_URL,
    },
    SttCandidate {
        name: "mistral",
        key_settings: &["MISTRAL_API_KEY"],
        base_env: None,
        default_base: hermes_media::tts_cloud::DEFAULT_MISTRAL_BASE_URL,
    },
    SttCandidate {
        name: "xai",
        key_settings: &["XAI_API_KEY"],
        base_env: Some("XAI_STT_BASE_URL"),
        default_base: hermes_media::tts_cloud::DEFAULT_XAI_BASE_URL,
    },
    SttCandidate {
        name: "elevenlabs",
        key_settings: &["ELEVENLABS_API_KEY"],
        base_env: Some("ELEVENLABS_STT_BASE_URL"),
        default_base: ELEVENLABS_STT_BASE_URL,
    },
    SttCandidate {
        name: "deepinfra",
        key_settings: &["DEEPINFRA_API_KEY"],
        base_env: Some("DEEPINFRA_BASE_URL"),
        default_base: DEEPINFRA_SPEECH_BASE_URL,
    },
];

/// Resolve the active profile's transcription engine.
///
/// Order of decisions:
/// 1. `stt.enabled` false refuses with [`STT_DISABLED`] before anything
///    else, so no key is read and no HTTP call is made.
/// 2. An explicit `stt.provider` (trimmed, lowercased) is the only engine
///    tried: a missing key, a malformed endpoint or an unknown name is
///    that provider's error, never another vendor's client. The local
///    names are exact too: `local` is the Whisper model engine,
///    `local_command` the reserved command, and any other name a
///    configured `stt.providers.<name>` command — an unavailable or
///    malformed explicit local selection names its setting and never
///    uploads audio to a cloud vendor instead.
/// 3. With no provider configured, a ready local engine wins first
///    ([`resolve_local_stt`]: Whisper model, then `local_command`,
///    then a configured named command); a malformed local command
///    configuration fails closed there. Otherwise the first usable
///    candidate of Groq, OpenAI, Mistral, xAI, ElevenLabs, DeepInfra
///    wins. A candidate is
///    usable when its key is present, or (OpenAI only) when the operator
///    points it at a keyless local server. A candidate whose endpoint the
///    operator configured is validated first, and a malformed one fails
///    the whole resolution rather than letting audio fall through to a
///    later cloud vendor. Nothing usable returns the upstream
///    `No STT provider available.` message naming every key setting.
///
/// The model is the operator's nonblank `stt.<provider>.model`
/// (`model_id` for ElevenLabs), else the matching `STT_<VENDOR>_MODEL`
/// profile secret, else the task default; DeepInfra without a pin asks
/// its live catalog (the only HTTP call made here). Because the merged
/// config always carries the shipped default model, a configured value
/// equal to that default counts as the operator's only when `home`'s own
/// `config.yaml` sets it; otherwise the environment override still
/// applies. The language follows S01 with `HERMES_LOCAL_STT_LANGUAGE`
/// from `secrets` as the last hint. OpenAI-family engines take
/// `stt.openai.timeout` (positive seconds, default 60) and native OpenAI
/// `stt.openai.max_retries` (default 1, capped at 2 by the client).
/// Silence trimming comes from `stt.cloud_trim_*` and the Silk decoder
/// from the absolute path in `stt.silk.decoder`.
pub async fn resolve_stt(
    home: &Path,
    config: &Value,
    secrets: Option<&ProfileSecrets>,
    transport: Arc<dyn HttpTransport>,
) -> Result<ResolvedStt, String> {
    let speech = SpeechConfig::new(config);
    if !speech.stt_enabled() {
        return Err(STT_DISABLED.to_owned());
    }
    if let Some(selected) = speech.stt_provider() {
        let name = selected.trim().to_ascii_lowercase();
        return match name.as_str() {
            "local" => match resolve_whisper_local(home, config, secrets)? {
                Some(resolved) => Ok(resolved),
                None => Err(local_unavailable_message()),
            },
            "local_command" => match resolve_local_command(home, config, secrets)? {
                Some(resolved) => Ok(resolved),
                None => Err("STT provider 'local_command' is not available: configure \
                     stt.local.command as an argv list or set \
                     HERMES_LOCAL_STT_COMMAND to one installed executable program \
                     (local command programs are never installed automatically)"
                    .to_owned()),
            },
            // Built-in cloud names (and the managed `nous` refusal) keep
            // their exact route handling; they win over any same-named
            // entry under stt.providers.
            "groq" | "openai" | "mistral" | "xai" | "elevenlabs" | "deepinfra" | "nous" => {
                let prep = stt_prep_options(config, secrets, true)?;
                let route = resolve_speech_route(SpeechKind::Stt, &name, config, secrets)?;
                build_stt(home, config, secrets, transport, route, prep).await
            }
            // Any other name may be an operator command provider. A
            // configured-but-unavailable command is that provider's
            // error, never a cloud fallthrough; an unconfigured name
            // keeps the plain not-available refusal.
            _ => {
                if stt_providers_section(config, &name).is_none() {
                    return Err(format!("STT provider '{name}' is not available"));
                }
                match resolve_named_command_stt(home, config, secrets, &name)? {
                    Some(resolved) => Ok(resolved),
                    None => Err(format!(
                        "STT provider '{name}' is not available: the command program \
                         configured at stt.providers.{name}.command was not found; \
                         install the program or fix stt.providers.{name}.command"
                    )),
                }
            }
        };
    }
    // Implicit selection only: a ready local engine (already
    // installed, never downloaded) beats every cloud candidate.
    if let Some(local) = resolve_local_stt(home, config, secrets)? {
        return Ok(local);
    }
    let prep = stt_prep_options(config, secrets, true)?;
    for candidate in &STT_AUTODETECT {
        let section = speech.section("stt", candidate.name);
        let has_key = if candidate.name == "openai" {
            config_string(section, "stt", "openai", "api_key", secrets)?.is_some()
                || first_secret(secrets, candidate.key_settings).is_some()
        } else {
            first_secret(secrets, candidate.key_settings).is_some()
        };
        let has_endpoint = section
            .get("base_url")
            .and_then(Value::as_str)
            .is_some_and(|base| !base.trim().is_empty())
            || candidate
                .base_env
                .is_some_and(|env| secret_nonempty(secrets, env).is_some());
        if !has_key && !has_endpoint {
            continue;
        }
        if has_endpoint {
            resolve_base(
                SpeechKind::Stt,
                candidate.name,
                section,
                secrets,
                candidate.base_env,
                candidate.default_base,
                false,
            )?;
        }
        match resolve_speech_route(SpeechKind::Stt, candidate.name, config, secrets) {
            Ok(route) => return build_stt(home, config, secrets, transport, route, prep).await,
            Err(error) if has_key => return Err(error),
            // A valid operator endpoint with no credential (and not a
            // keyless local OpenAI server) is simply not usable.
            Err(_) => continue,
        }
    }
    Err(no_stt_provider())
}

/// Resolve an already-installed local STT engine for the active
/// profile (plan 07 S18b), without ever installing or downloading
/// anything.
///
/// Preference order: the Whisper model engine when this build has
/// the native `local-stt` feature and the model file is present; then
/// the reserved `local_command` (the `stt.local.command` argv list, or
/// the single executable named by `HERMES_LOCAL_STT_COMMAND`); then
/// the first ready `stt.providers.<name>` command provider. `Ok(None)`
/// means nothing local is ready — a missing model file, a missing
/// command program, or no local configuration at all — so implicit
/// selection falls through to cloud. A malformed local configuration
/// (a shell-string command, a bad format or placeholder, an unknown
/// bare model name) is an `Err` naming its setting, so resolution
/// fails closed instead of uploading audio to a cloud vendor the
/// operator's local setup was meant to replace. Every engine returned
/// here carries `prep.cloud == false`: no cloud trim, transcode or
/// chunk split applies to it.
pub fn resolve_local_stt(
    home: &Path,
    config: &Value,
    secrets: Option<&ProfileSecrets>,
) -> Result<Option<ResolvedStt>, String> {
    if let Some(resolved) = resolve_whisper_local(home, config, secrets)? {
        return Ok(Some(resolved));
    }
    if let Some(resolved) = resolve_local_command(home, config, secrets)? {
        return Ok(Some(resolved));
    }
    for name in named_command_stt_names(config) {
        if let Some(resolved) = resolve_named_command_stt(home, config, secrets, &name)? {
            return Ok(Some(resolved));
        }
    }
    Ok(None)
}

/// How an unavailable explicit `local` selection explains itself
/// (plan 07 S18b): the model settings to fix, with the feature note
/// in builds without native Whisper support. Never a download hint.
fn local_unavailable_message() -> String {
    #[cfg(feature = "local-stt")]
    {
        "STT provider 'local' is not available: no local Whisper model is \
         installed; place ggml-<model>.bin under cache/whisper \
         (stt.local.model, default base) or set stt.local.model_path to an \
         installed GGML model file (models are never downloaded automatically)"
            .to_owned()
    }
    #[cfg(not(feature = "local-stt"))]
    {
        "STT provider 'local' is not available: this build has no native \
         Whisper support enabled, so no local model can run here; in a \
         build with the local-stt feature, place ggml-<model>.bin under \
         cache/whisper (stt.local.model, default base) or set \
         stt.local.model_path (models are never downloaded automatically), \
         or choose local_command or a named command provider with \
         stt.provider"
            .to_owned()
    }
}

/// The Whisper model engine (plan 07 S18b) when this build carries
/// the native `local-stt` feature and the model file is present:
/// `stt.local.model` (default `base`) names a known Whisper model
/// under `cache/whisper/ggml-<model>.bin`, or an explicit operator
/// path; `stt.local.model_path` always wins as the explicit path.
/// The prompt is `stt.local.initial_prompt`. A missing file is
/// `Ok(None)` (not ready), never a download.
#[cfg(feature = "local-stt")]
fn resolve_whisper_local(
    home: &Path,
    config: &Value,
    secrets: Option<&ProfileSecrets>,
) -> Result<Option<ResolvedStt>, String> {
    let speech = SpeechConfig::new(config);
    let section = speech.section("stt", "local");
    let model = config_string(section, "stt", "local", "model", secrets)?
        .unwrap_or_else(|| "base".to_owned());
    let configured_path = config_string(section, "stt", "local", "model_path", secrets)?;
    let (model_label, path) = if let Some(configured) = configured_path {
        (model, profile_path(home, &configured))
    } else if let Some(known) = known_whisper_model(&model) {
        (
            known.to_owned(),
            home.join("cache")
                .join("whisper")
                .join(format!("ggml-{known}.bin")),
        )
    } else if is_explicit_model_path(&model) {
        let path = profile_path(home, &model);
        (model, path)
    } else {
        return Err(format!(
            "stt.local.model is not a known Whisper model ({}) or an explicit \
             model path; set stt.local.model_path to an installed GGML model file",
            KNOWN_LOCAL_WHISPER_MODELS.join(", ")
        ));
    };
    if !path.is_file() {
        return Ok(None);
    }
    let prep = stt_prep_options(config, secrets, false)?;
    let language_hint = secret_nonempty(secrets, STT_LANGUAGE_ENV);
    let options = SttOptions {
        model: Some(model_label),
        language: speech.stt_language("local", language_hint.as_deref()),
        prompt: config_string(section, "stt", "local", "initial_prompt", secrets)?,
    };
    let engine = WhisperLocalStt::new("local", &path)
        .map_err(|e| format!("STT provider 'local' setup failed: {e}"))?;
    let provider = LocalFileStt::new(Arc::new(engine), Ffmpeg::default());
    Ok(Some(ResolvedStt {
        provider: Arc::new(provider),
        options,
        prep,
    }))
}

/// Without the native `local-stt` feature the Whisper engine is never
/// ready in this build (plan 07 S18b): the default build stays
/// native-off and only command/cloud engines resolve.
#[cfg(not(feature = "local-stt"))]
fn resolve_whisper_local(
    _home: &Path,
    _config: &Value,
    _secrets: Option<&ProfileSecrets>,
) -> Result<Option<ResolvedStt>, String> {
    Ok(None)
}

/// The canonical known-model name for `model` (case-insensitive), or
/// `None` when it is not in [`KNOWN_LOCAL_WHISPER_MODELS`].
#[cfg(feature = "local-stt")]
fn known_whisper_model(model: &str) -> Option<&'static str> {
    KNOWN_LOCAL_WHISPER_MODELS
        .iter()
        .find(|known| known.eq_ignore_ascii_case(model.trim()))
        .copied()
}

/// Whether a model value reads as an explicit operator path (a
/// separator or a `.bin` suffix) rather than a bare model name.
#[cfg(feature = "local-stt")]
fn is_explicit_model_path(model: &str) -> bool {
    let model = model.trim();
    model.contains('/') || model.contains('\\') || model.to_ascii_lowercase().ends_with(".bin")
}

/// The reserved `local_command` engine (plan 07 S18b) when ready:
/// the `stt.local.command` argv list with its sibling settings, else
/// the single executable named by `HERMES_LOCAL_STT_COMMAND` receiving
/// `{input_path}` and `{output_path}` arguments. A shell-string
/// program in either source is refused by name — never expanded,
/// never rewritten. `Ok(None)` means no command is configured or its
/// program is not installed.
fn resolve_local_command(
    home: &Path,
    config: &Value,
    secrets: Option<&ProfileSecrets>,
) -> Result<Option<ResolvedStt>, String> {
    let section = SpeechConfig::new(config).section("stt", "local");
    if section.get("command").is_some_and(|value| !value.is_null()) {
        return command_stt_from_section(
            "local_command",
            section,
            "stt.local",
            config,
            secrets,
            home,
        );
    }
    let Some(executable) = secret_nonempty(secrets, STT_LOCAL_COMMAND_ENV) else {
        return Ok(None);
    };
    if executable
        .chars()
        .any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(format!(
            "{STT_LOCAL_COMMAND_ENV} must name one executable program; shell \
             command strings are refused and never expanded (set \
             stt.local.command to an argv list instead)"
        ));
    }
    let argv = vec![
        executable,
        "{input_path}".to_owned(),
        "{output_path}".to_owned(),
    ];
    let options = CommandSttOptions {
        language: secret_nonempty(secrets, STT_LANGUAGE_ENV).unwrap_or_default(),
        ..CommandSttOptions::default()
    };
    let language = nonblank(options.language.clone());
    command_stt_from_argv(
        "local_command",
        argv,
        &options,
        None,
        language,
        config,
        secrets,
        home,
    )
}

/// One named command provider (plan 07 S18b) from
/// `stt.providers.<name>`: `type` must be `command`. `Ok(None)` means
/// the section is absent or its program is not installed; malformed
/// sections are named errors.
fn resolve_named_command_stt(
    home: &Path,
    config: &Value,
    secrets: Option<&ProfileSecrets>,
    name: &str,
) -> Result<Option<ResolvedStt>, String> {
    let Some(section) = stt_providers_section(config, name) else {
        return Ok(None);
    };
    let kind = raw_config_string(section, "type").to_ascii_lowercase();
    if kind != "command" {
        return Err(format!(
            "stt.providers.{name}.type must be 'command' to use a command STT provider"
        ));
    }
    command_stt_from_section(
        name,
        section,
        &format!("stt.providers.{name}"),
        config,
        secrets,
        home,
    )
}

/// Build one command STT engine from its configuration section: the
/// argv `command` list (a shell scalar is refused by name) plus the
/// S18a settings (`format`, `timeout`, `language`, `normalize`,
/// `env`, `model`). `Ok(None)` when the program is not installed.
fn command_stt_from_section(
    name: &str,
    section: &Value,
    setting: &str,
    config: &Value,
    secrets: Option<&ProfileSecrets>,
    home: &Path,
) -> Result<Option<ResolvedStt>, String> {
    let argv: Vec<String> = match section.get("command") {
        Some(Value::Array(items)) if !items.is_empty() => items
            .iter()
            .map(|item| item.as_str().map(str::to_owned))
            .collect::<Option<Vec<String>>>()
            .ok_or_else(|| format!("{setting}.command: speech command must be an argv list"))?,
        _ => {
            return Err(format!(
                "{setting}.command: speech command must be an argv list \
                 [program, args...]; shell command strings are refused and \
                 never auto-rewritten (migrate the setting to an argv list)"
            ));
        }
    };
    let options = command_stt_options(section, setting, config, secrets)?;
    let model = nonblank(raw_config_string(section, "model"));
    let language = nonblank(options.language.clone());
    command_stt_from_argv(name, argv, &options, model, language, config, secrets, home)
}

/// S18a settings for one command STT section. Language precedence:
/// the section's `language`, then global `stt.language`, then the
/// `HERMES_LOCAL_STT_LANGUAGE` profile secret; blank leaves the
/// client default (`en`). Invalid timeouts take the 300 s default,
/// like the command TTS resolver.
fn command_stt_options(
    section: &Value,
    setting: &str,
    config: &Value,
    secrets: Option<&ProfileSecrets>,
) -> Result<CommandSttOptions, String> {
    let format = {
        let configured = raw_config_string(section, "format");
        if configured.is_empty() {
            hermes_media::speech_command::DEFAULT_COMMAND_STT_FORMAT.to_owned()
        } else {
            configured
        }
    };
    let timeout = config_number(section, "timeout")
        .filter(|value| *value > 0.0)
        .and_then(|s| Duration::try_from_secs_f64(s).ok())
        .unwrap_or(COMMAND_STT_DEFAULT_TIMEOUT);
    let global_language = config
        .get("stt")
        .and_then(|stt| stt.get("language"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|language| !language.is_empty())
        .map(str::to_owned);
    let language = nonblank(raw_config_string(section, "language"))
        .or(global_language)
        .or_else(|| secret_nonempty(secrets, STT_LANGUAGE_ENV))
        .unwrap_or_default();
    let env = match section.get("env") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Object(entries)) => {
            let mut env = Vec::with_capacity(entries.len());
            for (key, value) in entries {
                let Some(value) = value.as_str() else {
                    return Err(format!("{setting}.env.{key} must be a string"));
                };
                env.push((key.clone().into(), value.to_owned().into()));
            }
            env
        }
        Some(_) => return Err(format!("{setting}.env must be an object of strings")),
    };
    Ok(CommandSttOptions {
        format,
        timeout,
        language,
        normalize: config_bool(section, "normalize").unwrap_or(false),
        env,
    })
}

/// Construct one command STT client and keep it only when its program
/// is installed (ready): construction validates the argv syntax and
/// placeholders, the readiness check then gates on the executable.
/// The resolved engine always carries `prep.cloud == false`.
#[allow(
    clippy::too_many_arguments,
    reason = "one command STT construction from a parsed section"
)]
fn command_stt_from_argv(
    name: &str,
    argv: Vec<String>,
    options: &CommandSttOptions,
    model: Option<String>,
    language: Option<String>,
    config: &Value,
    secrets: Option<&ProfileSecrets>,
    home: &Path,
) -> Result<Option<ResolvedStt>, String> {
    let program = argv.first().cloned().unwrap_or_default();
    let client = CommandStt::new(name.to_owned(), argv, options.clone(), Ffmpeg::default())
        .map_err(|e| format!("STT provider '{name}' setup failed: {e}"))?;
    if !command_program_ready(home, &program, secrets) {
        return Ok(None);
    }
    let prep = stt_prep_options(config, secrets, false)?;
    Ok(Some(ResolvedStt {
        provider: Arc::new(client),
        options: SttOptions {
            model,
            language,
            prompt: None,
        },
        prep,
    }))
}

/// Whether a command program is installed and runnable: a path-like
/// program must be an executable file (absolute, or relative to the
/// profile `home` / the working directory); a bare name must resolve
/// on `PATH` (the profile snapshot's `PATH` first, then the process
/// `PATH` the runner inherits). Existence only — nothing is spawned.
fn command_program_ready(home: &Path, program: &str, secrets: Option<&ProfileSecrets>) -> bool {
    let program = program.trim();
    if program.is_empty() {
        return false;
    }
    if program.contains('/') || program.contains('\\') {
        let candidate = profile_path(home, program);
        return executable_file(&candidate) || executable_file(Path::new(program));
    }
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(path) = secret_nonempty(secrets, "PATH") {
        dirs.extend(std::env::split_paths(&path));
    }
    if let Some(path) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path));
    }
    dirs.iter().any(|dir| executable_file(&dir.join(program)))
}

/// Whether `path` is a regular file an operator could execute.
fn executable_file(path: &Path) -> bool {
    let Ok(metadata) = std::fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    let executable = {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode() & 0o111 != 0
    };
    #[cfg(not(unix))]
    let executable = true;
    executable
}

/// Configured `stt.providers.<name>` command provider names for the
/// implicit local scan, in configuration order, with built-in names
/// (which a command provider may not shadow) and blanks removed.
fn named_command_stt_names(config: &Value) -> Vec<String> {
    let providers = SpeechConfig::new(config).section("stt", "providers");
    let Some(providers) = providers.as_object() else {
        return Vec::new();
    };
    let mut names: Vec<String> = Vec::new();
    for key in providers.keys() {
        let name = key.trim().to_ascii_lowercase();
        if name.is_empty() || BUILTIN_STT_NAMES.contains(&name.as_str()) || names.contains(&name) {
            continue;
        }
        names.push(name);
    }
    names
}

/// The `stt.providers.<name>` object (exact key, then a trimmed
/// case-insensitive match), when it is an object.
fn stt_providers_section<'a>(config: &'a Value, name: &str) -> Option<&'a Value> {
    let providers = SpeechConfig::new(config).section("stt", "providers");
    let providers = providers.as_object()?;
    providers
        .get(name)
        .or_else(|| {
            providers
                .iter()
                .find(|(key, _)| key.trim().eq_ignore_ascii_case(name))
                .map(|(_, value)| value)
        })
        .filter(|section| section.is_object())
}

/// Upstream's no-provider message, naming every key setting that would
/// make a candidate usable. Never carries a value.
fn no_stt_provider() -> String {
    let keys: Vec<String> = STT_AUTODETECT
        .iter()
        .map(|candidate| candidate.key_settings.join(" or "))
        .collect();
    format!(
        "No STT provider available. Set {} in the active profile, point \
         stt.openai.base_url at a local OpenAI-compatible server, configure a \
         local engine (stt.local.model_path, stt.local.command, or an \
         stt.providers.<name> command of type command), or choose an engine \
         with stt.provider.",
        keys.join(", ")
    )
}

/// The client, options and prep for one resolved STT `route`.
async fn build_stt(
    home: &Path,
    config: &Value,
    secrets: Option<&ProfileSecrets>,
    transport: Arc<dyn HttpTransport>,
    route: SpeechRoute,
    prep: SttPrepOptions,
) -> Result<ResolvedStt, String> {
    let speech = SpeechConfig::new(config);
    let name = route.provider.clone();
    let section = speech.section("stt", &name);
    let model = match name.as_str() {
        "deepinfra" => {
            let pin = config_string(section, "stt", &name, "model", secrets)?;
            deepinfra_speech_model(SpeechKind::Stt, pin.as_deref(), &route, transport.as_ref())
                .await?
        }
        _ => stt_model(home, &name, section, secrets)?,
    };
    let language_hint = secret_nonempty(secrets, STT_LANGUAGE_ENV);
    let options = SttOptions {
        model: Some(model.clone()),
        language: speech.stt_language(&name, language_hint.as_deref()),
        prompt: None,
    };
    let media = |e: hermes_media::MediaError| format!("STT provider '{name}' setup failed: {e}");
    let client = HttpSttClient::new(name.as_str(), &route.base_url, route.key, model, transport)
        .map_err(media)?;
    let openai_section = speech.section("stt", "openai");
    let client = match name.as_str() {
        "openai" => client
            .with_openai_dialect(OpenAiSttDialect::OpenAi, stt_openai_timeout(openai_section))
            .with_max_retries(stt_openai_max_retries(openai_section)),
        "groq" => {
            client.with_openai_dialect(OpenAiSttDialect::Groq, stt_openai_timeout(openai_section))
        }
        "deepinfra" => client.with_openai_dialect(
            OpenAiSttDialect::DeepInfra,
            stt_openai_timeout(openai_section),
        ),
        "mistral" => client.with_rest_dialect(RestSttDialect::Mistral),
        "xai" => client.with_rest_dialect(RestSttDialect::Xai {
            format: config_bool(section, "format").unwrap_or(true),
            diarize: config_bool(section, "diarize").unwrap_or(false),
        }),
        "elevenlabs" => client.with_rest_dialect(RestSttDialect::ElevenLabs {
            diarize: config_bool(section, "diarize").unwrap_or(false),
            tag_audio_events: config_bool(section, "tag_audio_events").unwrap_or(false),
        }),
        // resolve_speech_route only yields the six cloud STT vendors.
        _ => return Err(format!("STT provider '{name}' is not available")),
    };
    Ok(ResolvedStt {
        provider: Arc::new(client),
        options,
        prep,
    })
}

/// The final model id for a directly keyed STT vendor (see
/// [`resolve_stt`] for the precedence), normalized the way the S07/S08
/// dialects will send it.
fn stt_model(
    home: &Path,
    name: &str,
    section: &Value,
    secrets: Option<&ProfileSecrets>,
) -> Result<String, String> {
    let (field, env, default) = match name {
        "openai" => ("model", "STT_OPENAI_MODEL", OPENAI_STT_DEFAULT_MODEL),
        "groq" => ("model", "STT_GROQ_MODEL", GROQ_STT_DEFAULT_MODEL),
        "mistral" => ("model", "STT_MISTRAL_MODEL", MISTRAL_STT_DEFAULT_MODEL),
        "xai" => ("model", "STT_XAI_MODEL", XAI_STT_DEFAULT_MODEL),
        "elevenlabs" => (
            "model_id",
            "STT_ELEVENLABS_MODEL",
            ELEVENLABS_STT_DEFAULT_MODEL,
        ),
        _ => return Err(format!("STT provider '{name}' is not available")),
    };
    let configured = config_string(section, "stt", name, field, secrets)?;
    let env_model = secret_nonempty(secrets, env);
    let chosen = match (configured, env_model) {
        (Some(configured), Some(env_model)) => {
            if operator_set_stt_model(home, name, field, &configured) {
                configured
            } else {
                env_model
            }
        }
        (Some(configured), None) => configured,
        (None, Some(env_model)) => env_model,
        (None, None) => default.to_owned(),
    };
    Ok(normalize_stt_model(name, chosen))
}

/// Whether a configured STT model is the operator's rather than the
/// shipped default merged underneath: any value other than that default
/// is, and the default value itself only when `home`'s own `config.yaml`
/// writes this key (the same raw-file explicitness the profile config
/// readers use).
fn operator_set_stt_model(home: &Path, name: &str, field: &str, configured: &str) -> bool {
    let defaults = hermes_config::default_config();
    let shipped = SpeechConfig::new(&defaults)
        .section("stt", name)
        .get(field)
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or_default();
    if configured != shipped {
        return true;
    }
    super::raw_profile_config_at(home).is_some_and(|raw| {
        SpeechConfig::new(&raw)
            .section("stt", name)
            .get(field)
            .and_then(Value::as_str)
            .is_some_and(|value| !value.trim().is_empty())
    })
}

/// Apply the S07/S08 dialect remaps so [`SttOptions::model`] names what
/// the client will actually send: xAI's legacy id, and catalog models
/// one OpenAI-compatible vendor cannot serve for the other.
fn normalize_stt_model(name: &str, model: String) -> String {
    let id = model.as_str();
    let remapped = match name {
        "xai" if id == XAI_LEGACY_STT_MODEL => XAI_STT_DEFAULT_MODEL,
        "groq" if OPENAI_STT_CATALOG.contains(&id) || RETIRED_GROQ_STT_MODELS.contains(&id) => {
            GROQ_STT_DEFAULT_MODEL
        }
        "openai" if GROQ_STT_CATALOG.contains(&id) || RETIRED_GROQ_STT_MODELS.contains(&id) => {
            OPENAI_STT_DEFAULT_MODEL
        }
        _ => return model,
    };
    remapped.to_owned()
}

/// `stt.openai.timeout`: positive finite seconds, else (with a warning
/// naming the setting) [`STT_OPENAI_DEFAULT_TIMEOUT`]. Absent or null
/// is the default without a warning.
fn stt_openai_timeout(section: &Value) -> Duration {
    if section.get("timeout").is_none_or(Value::is_null) {
        return STT_OPENAI_DEFAULT_TIMEOUT;
    }
    match config_number(section, "timeout")
        .filter(|seconds| *seconds > 0.0)
        .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
    {
        Some(timeout) => timeout,
        None => {
            eprintln!(
                "warning: stt.openai.timeout must be a positive number of seconds; using {}s",
                STT_OPENAI_DEFAULT_TIMEOUT.as_secs()
            );
            STT_OPENAI_DEFAULT_TIMEOUT
        }
    }
}

/// `stt.openai.max_retries`: a whole number from zero (the client caps
/// it at two), else (with a warning naming the setting)
/// [`STT_OPENAI_DEFAULT_MAX_RETRIES`].
fn stt_openai_max_retries(section: &Value) -> u8 {
    if section.get("max_retries").is_none_or(Value::is_null) {
        return STT_OPENAI_DEFAULT_MAX_RETRIES;
    }
    match config_integer(section, "max_retries").filter(|retries| *retries >= 0) {
        Some(retries) => u8::try_from(retries).unwrap_or(u8::MAX),
        None => {
            eprintln!(
                "warning: stt.openai.max_retries must be a whole number of at least 0; \
                 using {STT_OPENAI_DEFAULT_MAX_RETRIES}"
            );
            STT_OPENAI_DEFAULT_MAX_RETRIES
        }
    }
}

/// S06b trimming from `stt.cloud_trim_silence` / `_threshold_db` /
/// `_keep_ms` (invalid values take the defaults: a threshold must be at
/// most 0 dBFS) and the S06c decoder from `stt.silk.decoder`, which must
/// be an absolute path. Operator config only; no chat input reaches it.
/// `cloud` is false for every local or configured command engine
/// (plan 07 S18b follow-up; `local`/`local_command` take the local
/// preparation branch by name in `stt_prepare` regardless) and true
/// for the cloud autodetect/explicit engines.
fn stt_prep_options(
    config: &Value,
    secrets: Option<&ProfileSecrets>,
    cloud: bool,
) -> Result<SttPrepOptions, String> {
    let defaults = SttPrepOptions::default();
    let stt = config
        .get("stt")
        .filter(|value| value.is_object())
        .unwrap_or(&Value::Null);
    let threshold_db = config_integer(stt, "cloud_trim_threshold_db")
        .and_then(|value| i32::try_from(value).ok())
        .filter(|value| *value <= 0)
        .unwrap_or(defaults.threshold_db);
    let silk = SpeechConfig::new(config).section("stt", "silk");
    let silk_decoder = match config_string(silk, "stt", "silk", "decoder", secrets)? {
        None => None,
        Some(decoder) => {
            let path = std::path::PathBuf::from(decoder);
            if !path.is_absolute() {
                return Err("stt.silk.decoder must be an absolute path".to_owned());
            }
            Some(path)
        }
    };
    Ok(SttPrepOptions {
        trim_silence: config_bool(stt, "cloud_trim_silence").unwrap_or(defaults.trim_silence),
        threshold_db,
        keep_ms: config_u32(stt, "cloud_trim_keep_ms").unwrap_or(defaults.keep_ms),
        silk_decoder,
        cloud,
    })
}

/// State shared between a [`Deadline`] and its timer thread.
struct DeadlineShared {
    expired: AtomicBool,
    finished: AtomicBool,
    waker: Mutex<Option<Waker>>,
}

/// `work` raced against a wall-clock deadline, independent of any async
/// runtime (this crate has no tokio dependency; its callers choose the
/// runtime). Resolves `Some(output)` if `work` finishes first, `None`
/// once the deadline passes.
struct Deadline<'a, T> {
    work: Pin<Box<dyn Future<Output = T> + Send + 'a>>,
    shared: Arc<DeadlineShared>,
    timer: std::thread::Thread,
}

impl<T> Future for Deadline<'_, T> {
    type Output = Option<T>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if let Poll::Ready(output) = self.work.as_mut().poll(cx) {
            return Poll::Ready(Some(output));
        }
        // Store the waker before reading the flag: the timer sets the flag
        // before taking the waker, so one side always sees the other.
        *self
            .shared
            .waker
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(cx.waker().clone());
        if self.shared.expired.load(Ordering::Acquire) {
            Poll::Ready(None)
        } else {
            Poll::Pending
        }
    }
}

impl<T> Drop for Deadline<'_, T> {
    fn drop(&mut self) {
        // Release the timer thread now instead of at the deadline.
        self.shared.finished.store(true, Ordering::Release);
        self.timer.unpark();
    }
}

/// Start the timer thread for `limit` and wrap `work` in a [`Deadline`].
fn with_deadline<'a, T>(
    limit: Duration,
    work: impl Future<Output = T> + Send + 'a,
) -> std::io::Result<Deadline<'a, T>> {
    let shared = Arc::new(DeadlineShared {
        expired: AtomicBool::new(false),
        finished: AtomicBool::new(false),
        waker: Mutex::new(None),
    });
    let timer_shared = Arc::clone(&shared);
    let deadline = Instant::now() + limit;
    let handle = std::thread::Builder::new()
        .name("speech-catalog-deadline".to_owned())
        .spawn(move || {
            loop {
                if timer_shared.finished.load(Ordering::Acquire) {
                    return;
                }
                let now = Instant::now();
                if now >= deadline {
                    timer_shared.expired.store(true, Ordering::Release);
                    let waker = timer_shared
                        .waker
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .take();
                    if let Some(waker) = waker {
                        waker.wake();
                    }
                    return;
                }
                std::thread::park_timeout(deadline - now);
            }
        })?;
    Ok(Deadline {
        work: Box::pin(work),
        shared,
        timer: handle.thread().clone(),
    })
}

/// A validated base URL and where it came from.
struct ResolvedBase {
    url: String,
    host: String,
    /// Set by the operator (config or speech env), not the built-in default.
    operator: bool,
    /// Setting name for errors (never the value).
    setting: String,
}

/// Explicit `<surface>.<provider>.base_url` > `base_env` > `default`,
/// normalized once (trimmed, trailing slashes removed) and validated.
fn resolve_base(
    kind: SpeechKind,
    provider: &str,
    section: &Value,
    secrets: Option<&ProfileSecrets>,
    base_env: Option<&str>,
    default: &str,
    allow_query: bool,
) -> Result<ResolvedBase, String> {
    let surface = kind.surface();
    let (raw, setting, operator) =
        if let Some(value) = config_string(section, surface, provider, "base_url", secrets)? {
            (value, format!("{surface}.{provider}.base_url"), true)
        } else if let Some(env) = base_env
            && let Some(value) = secret_nonempty(secrets, env)
        {
            (value, env.to_owned(), true)
        } else {
            (
                default.to_owned(),
                format!("the built-in {provider} {} endpoint", kind.label()),
                false,
            )
        };
    let url = normalize_base(&raw);
    let host = validated_speech_host(&url, allow_query)
        .map_err(|e| format!("{setting} is not a usable {} endpoint: {e}", kind.label()))?;
    Ok(ResolvedBase {
        url,
        host,
        operator,
        setting,
    })
}

/// Trim, and drop trailing slashes from the path (never from a query).
fn normalize_base(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.contains('?') {
        trimmed.to_owned()
    } else {
        trimmed.trim_end_matches('/').to_owned()
    }
}

/// Trimmed nonblank string at `section.field`, `${VAR}` references
/// expanded from the profile snapshot only. A reference the snapshot
/// cannot resolve is an error naming the setting and the variable.
fn config_string(
    section: &Value,
    surface: &str,
    provider: &str,
    field: &str,
    secrets: Option<&ProfileSecrets>,
) -> Result<Option<String>, String> {
    let Some(raw) = section.get(field).and_then(Value::as_str) else {
        return Ok(None);
    };
    let lookup = |name: &str| secrets.and_then(|s| s.get(name)).map(str::to_owned);
    let mut referenced = Vec::new();
    hermes_config::collect_env_refs(&Value::String(raw.to_owned()), &mut referenced);
    let missing: Vec<String> = referenced
        .into_iter()
        .filter(|name| lookup(name).is_none())
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "{surface}.{provider}.{field} references {} which the active profile does not set",
            missing.join(", ")
        ));
    }
    let expanded = hermes_config::expand_env_in_str(raw, &lookup);
    let trimmed = expanded.trim();
    Ok((!trimmed.is_empty()).then(|| trimmed.to_owned()))
}

fn first_secret(secrets: Option<&ProfileSecrets>, names: &[&str]) -> Option<String> {
    names.iter().find_map(|name| secret_nonempty(secrets, name))
}

/// `host` is `domain` or one of its subdomains.
fn host_in_domain(host: &str, domain: &str) -> bool {
    host == domain
        || host
            .strip_suffix(domain)
            .is_some_and(|prefix| prefix.ends_with('.'))
}

/// Loopback, private-LAN, link-local, or `.local` / `localhost` host:
/// a server the operator runs, which never receives a vendor key.
fn is_local_or_lan_host(host: &str) -> bool {
    use std::net::IpAddr;

    if host == "localhost" || host.ends_with(".localhost") || host.ends_with(".local") {
        return true;
    }
    match host.parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => v4.is_loopback() || v4.is_private() || v4.is_link_local(),
        Ok(IpAddr::V6(v6)) => {
            let first = v6.segments()[0];
            v6.is_loopback()
                // fc00::/7 unique local, fe80::/10 link-local.
                || (first & 0xfe00) == 0xfc00
                || (first & 0xffc0) == 0xfe80
                || v6
                    .to_ipv4_mapped()
                    .is_some_and(|v4| v4.is_loopback() || v4.is_private() || v4.is_link_local())
        }
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::path::Path;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use hermes_media::{
        AudioUpload, HttpBody, HttpRequest, HttpResponse, HttpTransport, TtsRequest,
    };
    use serde_json::json;

    use super::super::ProfileSecrets;
    use super::{
        ChatSpeech, NOUS_GATEWAY_UNAVAILABLE, OPENAI_SPEECH_BASE_URL, ResolvedStt, ResolvedTts,
        SpeechKind, SpeechRoute, deepinfra_speech_model, deepinfra_speech_model_within,
        no_deepinfra_model, resolve_local_stt, resolve_speech_route, resolve_stt, resolve_tts,
        tts_tool_config, tts_tool_config_with_chat_speech,
    };

    /// One injected profile snapshot; nothing here reads the process env.
    fn profile(vars: &[(&str, &str)]) -> ProfileSecrets {
        ProfileSecrets {
            vars: vars
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
            provider_pin: None,
            base_url_pin: None,
            reasoning_effort_pin: None,
        }
    }

    fn ok(result: Result<SpeechRoute, String>) -> SpeechRoute {
        match result {
            Ok(route) => route,
            Err(e) => panic!("expected a route, got error: {e}"),
        }
    }

    fn err(result: Result<SpeechRoute, String>) -> String {
        match result {
            Ok(route) => panic!("expected an error, got route to {}", route.provider),
            Err(e) => e,
        }
    }

    #[test]
    fn speech_keys_stay_scoped_and_pinned() {
        let alpha = profile(&[
            ("OPENAI_API_KEY", "alpha-openai"),
            ("VOICE_TOOLS_OPENAI_KEY", "alpha-voice"),
            ("OPENAI_BASE_URL", "https://chat.alpha.example/v1"),
            ("MY_TTS_KEY", "alpha-expanded"),
            ("XAI_API_KEY", "alpha-xai"),
            ("XAI_BASE_URL", "https://shared.xai.example/v1"),
            ("XAI_STT_BASE_URL", "https://stt.xai.example/v1/"),
        ]);
        let beta = profile(&[("OPENAI_API_KEY", "beta-openai")]);
        let empty = serde_json::json!({});

        // Explicit config key beats both profile keys; chat endpoint is never inherited.
        let config = json!({"tts": {"openai": {"api_key": " config-key "}}});
        let route = ok(resolve_speech_route(
            SpeechKind::Tts,
            "OpenAI",
            &config,
            Some(&alpha),
        ));
        assert_eq!(route.provider, "openai");
        assert_eq!(route.key.as_deref(), Some("config-key"));
        assert_eq!(route.base_url, OPENAI_SPEECH_BASE_URL);
        assert!(!route.managed);

        // Without a config key each profile answers with its own secret.
        let route = ok(resolve_speech_route(
            SpeechKind::Tts,
            "openai",
            &empty,
            Some(&alpha),
        ));
        assert_eq!(route.key.as_deref(), Some("alpha-voice"));
        assert_eq!(route.base_url, OPENAI_SPEECH_BASE_URL);
        let route = ok(resolve_speech_route(
            SpeechKind::Stt,
            "openai",
            &empty,
            Some(&beta),
        ));
        assert_eq!(route.key.as_deref(), Some("beta-openai"));

        // Config strings expand through the active profile only, and an
        // unresolved reference fails closed naming the setting.
        let expanding = json!({"tts": {"openai": {"api_key": "${MY_TTS_KEY}"}}});
        let route = ok(resolve_speech_route(
            SpeechKind::Tts,
            "openai",
            &expanding,
            Some(&alpha),
        ));
        assert_eq!(route.key.as_deref(), Some("alpha-expanded"));
        let message = err(resolve_speech_route(
            SpeechKind::Tts,
            "openai",
            &expanding,
            Some(&beta),
        ));
        assert!(message.contains("tts.openai.api_key"), "{message}");
        assert!(message.contains("MY_TTS_KEY"), "{message}");
        assert!(!message.contains("beta-openai"), "{message}");

        // Keyless loopback STT sends no bearer, even with profile keys present.
        let loopback = json!({"stt": {"openai": {"base_url": "http://127.0.0.1:8000/v1/"}}});
        let route = ok(resolve_speech_route(
            SpeechKind::Stt,
            "openai",
            &loopback,
            Some(&alpha),
        ));
        assert_eq!(route.key, None);
        assert_eq!(route.base_url, "http://127.0.0.1:8000/v1");
        let env_loopback = profile(&[
            ("OPENAI_API_KEY", "gamma-openai"),
            ("STT_OPENAI_BASE_URL", "http://localhost:9000/v1"),
        ]);
        let route = ok(resolve_speech_route(
            SpeechKind::Stt,
            "openai",
            &empty,
            Some(&env_loopback),
        ));
        assert_eq!(route.key, None);
        assert_eq!(route.base_url, "http://localhost:9000/v1");
        // An explicit config key still rides along to the operator's local server.
        let keyed_loopback = json!({"stt": {"openai": {
            "base_url": "http://127.0.0.1:8000/v1",
            "api_key": "local-key"
        }}});
        let route = ok(resolve_speech_route(
            SpeechKind::Stt,
            "openai",
            &keyed_loopback,
            Some(&alpha),
        ));
        assert_eq!(route.key.as_deref(), Some("local-key"));
        // Config base beats the STT environment base.
        let route = ok(resolve_speech_route(
            SpeechKind::Stt,
            "openai",
            &loopback,
            Some(&env_loopback),
        ));
        assert_eq!(route.base_url, "http://127.0.0.1:8000/v1");

        // Remote plain HTTP is refused, naming the setting but not the URL.
        let remote_http = json!({"stt": {"openai": {"base_url": "http://speech.example/v1"}}});
        let message = err(resolve_speech_route(
            SpeechKind::Stt,
            "openai",
            &remote_http,
            Some(&alpha),
        ));
        assert!(message.contains("stt.openai.base_url"), "{message}");
        assert!(!message.contains("speech.example"), "{message}");

        // nous never borrows a direct key.
        let message = err(resolve_speech_route(
            SpeechKind::Tts,
            " Nous ",
            &empty,
            Some(&alpha),
        ));
        assert_eq!(message, NOUS_GATEWAY_UNAVAILABLE);
        let message = err(resolve_speech_route(
            SpeechKind::Stt,
            "nous",
            &empty,
            Some(&alpha),
        ));
        assert_eq!(message, NOUS_GATEWAY_UNAVAILABLE);

        // Missing keys name the settings and never leak values.
        let message = err(resolve_speech_route(
            SpeechKind::Tts,
            "openai",
            &empty,
            None,
        ));
        assert!(message.contains("OPENAI_API_KEY"), "{message}");
        assert!(message.contains("VOICE_TOOLS_OPENAI_KEY"), "{message}");

        // xAI STT honors only its speech base; the shared XAI_BASE_URL is ignored.
        let route = ok(resolve_speech_route(
            SpeechKind::Stt,
            "xai",
            &empty,
            Some(&alpha),
        ));
        assert_eq!(route.base_url, "https://stt.xai.example/v1");
        assert_eq!(route.key.as_deref(), Some("alpha-xai"));
        let route = ok(resolve_speech_route(
            SpeechKind::Tts,
            "xai",
            &empty,
            Some(&alpha),
        ));
        assert_eq!(
            route.base_url,
            hermes_media::tts_cloud::DEFAULT_XAI_BASE_URL
        );
        let message = err(resolve_speech_route(
            SpeechKind::Stt,
            "xai",
            &empty,
            Some(&beta),
        ));
        assert!(message.contains("XAI_API_KEY"), "{message}");
        assert!(message.contains("OAuth"), "{message}");

        // Gemini falls back to GOOGLE_API_KEY; Groq is STT only.
        let google = profile(&[("GOOGLE_API_KEY", "google-key")]);
        let route = ok(resolve_speech_route(
            SpeechKind::Tts,
            "gemini",
            &empty,
            Some(&google),
        ));
        assert_eq!(route.key.as_deref(), Some("google-key"));
        let message = err(resolve_speech_route(
            SpeechKind::Tts,
            "groq",
            &empty,
            Some(&alpha),
        ));
        assert!(message.contains("'groq' is not available"), "{message}");
    }

    #[test]
    fn minimax_region_and_key_select_together() {
        use hermes_media::tts_minimax::{DEFAULT_CN_ENDPOINT, DEFAULT_ENDPOINT};

        let china_only = profile(&[("MINIMAX_CN_API_KEY", "cn-key")]);
        let both = profile(&[
            ("MINIMAX_API_KEY", "global-key"),
            ("MINIMAX_CN_API_KEY", "cn-key"),
        ]);
        let empty = json!({});

        // Unset region with only a China key selects the China endpoint.
        let route = ok(resolve_speech_route(
            SpeechKind::Tts,
            "minimax",
            &empty,
            Some(&china_only),
        ));
        assert_eq!(route.base_url, DEFAULT_CN_ENDPOINT);
        assert_eq!(route.key.as_deref(), Some("cn-key"));

        // Unset region with both keys stays global.
        let route = ok(resolve_speech_route(
            SpeechKind::Tts,
            "minimax",
            &empty,
            Some(&both),
        ));
        assert_eq!(route.base_url, DEFAULT_ENDPOINT);
        assert_eq!(route.key.as_deref(), Some("global-key"));

        // Explicit global never borrows the China key.
        let global = json!({"tts": {"minimax": {"region": " Global "}}});
        let message = err(resolve_speech_route(
            SpeechKind::Tts,
            "minimax",
            &global,
            Some(&china_only),
        ));
        assert!(message.contains("MINIMAX_API_KEY"), "{message}");
        assert!(!message.contains("cn-key"), "{message}");

        // Explicit CN aimed at the official global host is refused.
        let cn_global_url = json!({"tts": {"minimax": {
            "region": "CN",
            "base_url": "https://api.minimax.io/v1/t2a_v2"
        }}});
        let message = err(resolve_speech_route(
            SpeechKind::Tts,
            "minimax",
            &cn_global_url,
            Some(&both),
        ));
        assert!(message.contains("tts.minimax.base_url"), "{message}");
        assert!(!message.contains("api.minimax.io"), "{message}");

        // And the mirror image.
        let global_cn_url = json!({"tts": {"minimax": {
            "region": "global",
            "base_url": "https://API.MINIMAXI.COM/v1/t2a_v2"
        }}});
        let message = err(resolve_speech_route(
            SpeechKind::Tts,
            "minimax",
            &global_cn_url,
            Some(&both),
        ));
        assert!(message.contains("tts.minimax.base_url"), "{message}");

        // The complete MiniMax endpoint may carry a query.
        let with_query = json!({"tts": {"minimax": {
            "base_url": "https://api.minimax.io/v1/t2a_v2?GroupId=g1"
        }}});
        let route = ok(resolve_speech_route(
            SpeechKind::Tts,
            "minimax",
            &with_query,
            Some(&both),
        ));
        assert_eq!(
            route.base_url,
            "https://api.minimax.io/v1/t2a_v2?GroupId=g1"
        );
        assert_eq!(route.key.as_deref(), Some("global-key"));

        // An unknown region is a named configuration error.
        let bad_region = json!({"tts": {"minimax": {"region": "eu"}}});
        let message = err(resolve_speech_route(
            SpeechKind::Tts,
            "minimax",
            &bad_region,
            Some(&both),
        ));
        assert!(message.contains("tts.minimax.region"), "{message}");

        // No key at all names the region's key.
        let message = err(resolve_speech_route(
            SpeechKind::Tts,
            "minimax",
            &empty,
            None,
        ));
        assert!(message.contains("MINIMAX_API_KEY"), "{message}");
    }

    /// Recording transport: captures every request and the body cap it
    /// was sent with, answers from a queue, or never answers at all.
    struct CatalogTransport {
        captured: Mutex<Vec<(HttpRequest, usize)>>,
        responses: Mutex<VecDeque<HttpResponse>>,
        hang: bool,
    }

    impl CatalogTransport {
        fn answering(responses: Vec<HttpResponse>) -> Self {
            Self {
                captured: Mutex::new(Vec::new()),
                responses: Mutex::new(responses.into()),
                hang: false,
            }
        }

        fn hanging() -> Self {
            Self {
                hang: true,
                ..Self::answering(Vec::new())
            }
        }

        fn captured(&self) -> Vec<(HttpRequest, usize)> {
            self.captured
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
        }
    }

    #[async_trait::async_trait]
    impl HttpTransport for CatalogTransport {
        async fn execute(&self, _req: &HttpRequest) -> hermes_media::Result<HttpResponse> {
            Err(hermes_media::MediaError::Transport {
                provider: "catalog-test".into(),
                detail: "the catalog must use the capped path".into(),
            })
        }

        async fn execute_limited(
            &self,
            req: &HttpRequest,
            max_body_bytes: usize,
        ) -> hermes_media::Result<HttpResponse> {
            self.captured
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((req.clone(), max_body_bytes));
            if self.hang {
                std::future::pending::<()>().await;
            }
            let response = self
                .responses
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop_front()
                .ok_or_else(|| hermes_media::MediaError::Transport {
                    provider: "catalog-test".into(),
                    detail: "no queued response".into(),
                })?;
            if response.body.len() > max_body_bytes {
                return Err(hermes_media::MediaError::Transport {
                    provider: "catalog-test".into(),
                    detail: "response body exceeds cap".into(),
                });
            }
            Ok(response)
        }
    }

    fn json_response(status: u16, value: &serde_json::Value) -> HttpResponse {
        HttpResponse {
            status,
            headers: vec![("content-type".into(), "application/json".into())],
            body: serde_json::to_vec(value).unwrap_or_default(),
        }
    }

    fn catalog_fixture() -> serde_json::Value {
        json!({"data": [
            {"id": "acme/untagged"},
            {"id": "acme/null-metadata", "metadata": null},
            {"id": "acme/chat", "metadata": {"tags": ["text-generation"]}},
            {"id": "acme/near-miss", "metadata": {"tags": ["tts-hd", "STT"]}},
            {"id": "acme/string-tags", "metadata": {"tags": "tts"}},
            {"id": "   ", "metadata": {"tags": ["tts", "stt"]}},
            {"metadata": {"tags": ["tts", "stt"]}},
            {"id": "acme/first-stt", "metadata": {"tags": ["stt"]}},
            {"id": "acme/first-tts", "metadata": {"tags": ["text-generation", "tts"]}},
            {"id": "acme/second-tts", "metadata": {"tags": ["tts"]}},
            {"id": "acme/second-stt", "metadata": {"tags": ["stt"]}}
        ]})
    }

    fn deepinfra_route(vars: &[(&str, &str)]) -> SpeechRoute {
        ok(resolve_speech_route(
            SpeechKind::Tts,
            "deepinfra",
            &json!({}),
            Some(&profile(vars)),
        ))
    }

    fn bearer(req: &HttpRequest) -> Vec<&str> {
        req.headers
            .iter()
            .filter(|(name, _)| name.eq_ignore_ascii_case("authorization"))
            .map(|(_, value)| value.as_str())
            .collect()
    }

    #[tokio::test]
    async fn deepinfra_catalog_selects_first_served_matching_tag() {
        let route = deepinfra_route(&[("DEEPINFRA_API_KEY", "alpha-deepinfra")]);
        // A second profile's key must never ride on this route's request.
        let _other = deepinfra_route(&[("DEEPINFRA_API_KEY", "beta-deepinfra")]);
        let transport = CatalogTransport::answering(vec![
            json_response(200, &catalog_fixture()),
            json_response(200, &catalog_fixture()),
        ]);

        let tts = deepinfra_speech_model(SpeechKind::Tts, None, &route, &transport).await;
        assert_eq!(tts.as_deref(), Ok("acme/first-tts"));
        let stt = deepinfra_speech_model(SpeechKind::Stt, Some("  "), &route, &transport).await;
        assert_eq!(stt.as_deref(), Ok("acme/first-stt"));

        let captured = transport.captured();
        assert_eq!(captured.len(), 2, "one catalog GET per call, no cache");
        for (req, cap) in &captured {
            assert_eq!(req.method, "GET");
            assert_eq!(
                req.url,
                "https://api.deepinfra.com/v1/openai/models?filter=true&sort_by=hermes"
            );
            assert_eq!(req.body, HttpBody::Empty);
            assert_eq!(bearer(req), vec!["Bearer alpha-deepinfra"]);
            assert_eq!(*cap, 1024 * 1024);
        }

        // A configured base that already carries the OpenAI route path is
        // joined as-is: no duplicated `/openai` segment.
        let proxied = deepinfra_route(&[
            ("DEEPINFRA_API_KEY", "gamma-deepinfra"),
            ("DEEPINFRA_BASE_URL", "https://proxy.example/v1/openai/"),
        ]);
        let transport = CatalogTransport::answering(vec![json_response(200, &catalog_fixture())]);
        let tts = deepinfra_speech_model(SpeechKind::Tts, None, &proxied, &transport).await;
        assert_eq!(tts.as_deref(), Ok("acme/first-tts"));
        let captured = transport.captured();
        assert_eq!(
            captured[0].0.url,
            "https://proxy.example/v1/openai/models?filter=true&sort_by=hermes"
        );
        assert_eq!(bearer(&captured[0].0), vec!["Bearer gamma-deepinfra"]);
    }

    #[tokio::test]
    async fn deepinfra_pin_skips_catalog() {
        let route = deepinfra_route(&[("DEEPINFRA_API_KEY", "alpha-deepinfra")]);
        let transport = CatalogTransport::answering(vec![json_response(200, &catalog_fixture())]);
        let tts = deepinfra_speech_model(
            SpeechKind::Tts,
            Some("  hexgrad/Kokoro-82M "),
            &route,
            &transport,
        )
        .await;
        assert_eq!(tts.as_deref(), Ok("hexgrad/Kokoro-82M"));
        let stt = deepinfra_speech_model(
            SpeechKind::Stt,
            Some("openai/whisper-large-v3"),
            &route,
            &transport,
        )
        .await;
        assert_eq!(stt.as_deref(), Ok("openai/whisper-large-v3"));
        assert!(transport.captured().is_empty(), "a pin makes no HTTP call");

        // Callers hold this future across spawned tasks: it must be Send.
        fn assert_send<T: Send>(_: &T) {}
        let lookup = deepinfra_speech_model(SpeechKind::Tts, None, &route, &transport);
        assert_send(&lookup);
        drop(lookup);
        assert!(
            transport.captured().is_empty(),
            "an unpolled lookup sends nothing"
        );
    }

    #[tokio::test]
    async fn deepinfra_catalog_failures_name_the_pin_setting() {
        let route = deepinfra_route(&[("DEEPINFRA_API_KEY", "alpha-deepinfra")]);
        let tts_failure = no_deepinfra_model(SpeechKind::Tts);
        let stt_failure = no_deepinfra_model(SpeechKind::Stt);
        assert!(
            tts_failure.starts_with("No DeepInfra TTS model available. Pin one"),
            "{tts_failure}"
        );
        assert!(
            tts_failure.contains("under tts.deepinfra.model"),
            "{tts_failure}"
        );
        assert!(
            stt_failure.starts_with("No DeepInfra STT model available. Pin one"),
            "{stt_failure}"
        );
        assert!(
            stt_failure.contains("under stt.deepinfra.model"),
            "{stt_failure}"
        );

        let oversized = HttpResponse {
            status: 200,
            headers: Vec::new(),
            body: vec![b' '; 1024 * 1024 + 1],
        };
        let only_chat = json!({"data": [
            {"id": "acme/chat", "metadata": {"tags": ["text-generation"]}}
        ]});
        let cases: Vec<(&str, HttpResponse)> = vec![
            ("unauthorized", json_response(401, &catalog_fixture())),
            ("server error", json_response(503, &catalog_fixture())),
            (
                "not JSON",
                HttpResponse {
                    status: 200,
                    headers: Vec::new(),
                    body: b"<html>".to_vec(),
                },
            ),
            ("no data array", json_response(200, &json!({"models": []}))),
            ("chat models only", json_response(200, &only_chat)),
            ("oversized body", oversized),
        ];
        for (label, response) in cases {
            let transport = CatalogTransport::answering(vec![response]);
            let result = deepinfra_speech_model(SpeechKind::Tts, None, &route, &transport).await;
            let message = result.expect_err(label);
            assert_eq!(message, tts_failure, "{label}");
            assert!(!message.contains("alpha-deepinfra"), "{label}");
        }

        // Transport failure (empty queue) on the STT surface.
        let transport = CatalogTransport::answering(Vec::new());
        let result = deepinfra_speech_model(SpeechKind::Stt, None, &route, &transport).await;
        assert_eq!(result, Err(stt_failure.clone()));

        // A catalog that never answers is cut off by the deadline.
        let transport = CatalogTransport::hanging();
        let started = std::time::Instant::now();
        let result = deepinfra_speech_model_within(
            SpeechKind::Stt,
            None,
            &route,
            &transport,
            Duration::from_millis(50),
        )
        .await;
        assert_eq!(result, Err(stt_failure));
        assert!(started.elapsed() < Duration::from_secs(4));
        assert_eq!(transport.captured().len(), 1);

        // Another provider's route never reaches the DeepInfra catalog.
        let openai = ok(resolve_speech_route(
            SpeechKind::Tts,
            "openai",
            &json!({}),
            Some(&profile(&[("OPENAI_API_KEY", "alpha-openai")])),
        ));
        let transport = CatalogTransport::answering(vec![json_response(200, &catalog_fixture())]);
        let message = deepinfra_speech_model(SpeechKind::Tts, None, &openai, &transport)
            .await
            .expect_err("openai route");
        assert!(message.contains("openai"), "{message}");
        assert!(!message.contains("alpha-openai"), "{message}");
        assert!(transport.captured().is_empty());
    }

    // ---- S09c: HTTP synthesis factory -------------------------------

    /// Every synthesis key a profile can hold, one distinct value each.
    fn all_tts_keys() -> ProfileSecrets {
        profile(&[
            ("OPENAI_API_KEY", "openai-key"),
            ("DEEPINFRA_API_KEY", "deepinfra-key"),
            ("ELEVENLABS_API_KEY", "elevenlabs-key"),
            ("MISTRAL_API_KEY", "mistral-key"),
            ("XAI_API_KEY", "xai-key"),
            ("MINIMAX_API_KEY", "minimax-key"),
            ("GEMINI_API_KEY", "gemini-key"),
        ])
    }

    fn audio_response() -> HttpResponse {
        HttpResponse {
            status: 200,
            headers: vec![("content-type".into(), "audio/mpeg".into())],
            body: b"audio".to_vec(),
        }
    }

    /// Gemini answers raw 16-bit PCM inside the first candidate.
    fn gemini_response() -> HttpResponse {
        json_response(
            200,
            &json!({"candidates": [{"content": {"parts": [
                {"inlineData": {"mimeType": "audio/L16;codec=pcm;rate=24000", "data": "AQI="}}
            ]}}]}),
        )
    }

    async fn resolve_ok(
        home: &Path,
        config: &serde_json::Value,
        secrets: &ProfileSecrets,
        transport: &Arc<CatalogTransport>,
    ) -> ResolvedTts {
        let shared: Arc<dyn HttpTransport> = transport.clone();
        match resolve_tts(home, config, Some(secrets), shared).await {
            Ok(resolved) => resolved,
            Err(e) => panic!("expected a TTS provider, got error: {e}"),
        }
    }

    async fn resolve_err(
        home: &Path,
        config: &serde_json::Value,
        secrets: &ProfileSecrets,
        transport: &Arc<CatalogTransport>,
    ) -> String {
        let shared: Arc<dyn HttpTransport> = transport.clone();
        match resolve_tts(home, config, Some(secrets), shared).await {
            Ok(resolved) => panic!(
                "expected an error, got provider {}",
                resolved.provider.name()
            ),
            Err(e) => e,
        }
    }

    /// Synthesize `text` once and return the JSON body that went on the wire.
    async fn wire_body(
        resolved: &ResolvedTts,
        transport: &CatalogTransport,
        request: TtsRequest,
    ) -> (HttpRequest, serde_json::Value) {
        let before = transport.captured().len();
        if let Err(e) = resolved.provider.synthesize(&request).await {
            panic!("synthesis failed: {e}");
        }
        let captured = transport.captured();
        assert_eq!(captured.len(), before + 1, "one synthesis request");
        let (req, _) = captured[before].clone();
        let body = match &req.body {
            HttpBody::Json(value) => value.clone(),
            _ => panic!("synthesis body must be JSON"),
        };
        (req, body)
    }

    fn tempdir() -> tempfile::TempDir {
        match tempfile::tempdir() {
            Ok(dir) => dir,
            Err(e) => panic!("tempdir: {e}"),
        }
    }

    fn write(path: &Path, bytes: &[u8]) {
        if let Some(parent) = path.parent()
            && let Err(e) = std::fs::create_dir_all(parent)
        {
            panic!("mkdir {}: {e}", parent.display());
        }
        if let Err(e) = std::fs::write(path, bytes) {
            panic!("write {}: {e}", path.display());
        }
    }

    #[tokio::test]
    async fn tts_config_resolves_in_the_turn_profile() {
        // Plan 07 S13: `tts_tool_config` captures each turn's own
        // home/config/secrets/transport. Two profiles resolve through
        // disjoint `cache/audio` roots, and each synthesis carries
        // only its own profile's key. Building either config makes
        // no HTTP call.
        let home_a = tempdir();
        let home_b = tempdir();
        let config = json!({"tts": {"provider": "elevenlabs"}});
        let alpha = profile(&[("ELEVENLABS_API_KEY", "alpha-elevenlabs-key")]);
        let beta = profile(&[("ELEVENLABS_API_KEY", "beta-elevenlabs-key")]);
        let transport_a = Arc::new(CatalogTransport::answering(vec![audio_response()]));
        let transport_b = Arc::new(CatalogTransport::answering(vec![audio_response()]));
        let shared_a: Arc<dyn HttpTransport> = transport_a.clone();
        let shared_b: Arc<dyn HttpTransport> = transport_b.clone();
        let cfg_a = tts_tool_config(home_a.path(), &config, Some(&alpha), shared_a, "cli");
        let cfg_b = tts_tool_config(home_b.path(), &config, Some(&beta), shared_b, "cli");

        let root_a = std::fs::canonicalize(home_a.path())
            .expect("canonical a")
            .join("cache")
            .join("audio");
        let root_b = std::fs::canonicalize(home_b.path())
            .expect("canonical b")
            .join("cache")
            .join("audio");
        assert_eq!(cfg_a.audio_root, root_a);
        assert_eq!(cfg_b.audio_root, root_b);
        assert_ne!(cfg_a.audio_root, cfg_b.audio_root);
        assert_eq!(cfg_a.platform, "cli");
        assert_eq!(cfg_b.platform, "cli");
        assert!(cfg_a.elevenlabs && cfg_b.elevenlabs);
        assert!(cfg_a.find_voices.is_some() && cfg_b.find_voices.is_some());
        assert!(transport_a.captured().is_empty(), "no HTTP at config build");
        assert!(transport_b.captured().is_empty(), "no HTTP at config build");

        let xi_key = |req: &HttpRequest| -> Vec<String> {
            req.headers
                .iter()
                .filter(|(name, _)| name.eq_ignore_ascii_case("xi-api-key"))
                .map(|(_, value)| value.clone())
                .collect()
        };
        let engine_a = (cfg_a.resolve)().await.expect("alpha engine resolves");
        assert_eq!(engine_a.provider.name(), "elevenlabs");
        assert!(engine_a.wants_native_opus && engine_a.voice_opt_in);
        assert!(
            transport_a.captured().is_empty(),
            "resolve is lazy, no HTTP"
        );
        engine_a
            .provider
            .synthesize(&TtsRequest::new("Hello from alpha"))
            .await
            .expect("alpha synthesizes");
        let captured_a = transport_a.captured();
        assert_eq!(captured_a.len(), 1, "one alpha synthesis request");
        assert_eq!(xi_key(&captured_a[0].0), vec!["alpha-elevenlabs-key"]);
        assert!(transport_b.captured().is_empty(), "beta untouched by alpha");

        let engine_b = (cfg_b.resolve)().await.expect("beta engine resolves");
        engine_b
            .provider
            .synthesize(&TtsRequest::new("Hello from beta"))
            .await
            .expect("beta synthesizes");
        let captured_b = transport_b.captured();
        assert_eq!(captured_b.len(), 1, "one beta synthesis request");
        assert_eq!(xi_key(&captured_b[0].0), vec!["beta-elevenlabs-key"]);
        assert_eq!(transport_a.captured().len(), 1, "alpha untouched by beta");
    }

    /// Minimal Ogg Opus page the container sniffer accepts as voice.
    fn ogg_opus_bytes() -> Vec<u8> {
        let mut packet = b"OpusHead".to_vec();
        packet.push(1);
        packet.push(1);
        packet.extend_from_slice(&0u16.to_le_bytes());
        packet.extend_from_slice(&48_000u32.to_le_bytes());
        packet.extend_from_slice(&0i16.to_le_bytes());
        packet.push(0);
        let mut page = Vec::new();
        page.extend_from_slice(b"OggS\x00\x02");
        page.extend_from_slice(&[0u8; 8]);
        page.extend_from_slice(&[0u8; 12]);
        page.push(1);
        page.push(packet.len() as u8);
        page.extend_from_slice(&packet);
        page
    }

    fn ogg_audio_response() -> HttpResponse {
        HttpResponse {
            status: 200,
            headers: vec![("content-type".into(), "audio/ogg".into())],
            body: ogg_opus_bytes(),
        }
    }

    #[tokio::test]
    async fn chat_speech_platform_is_bound_to_arrival() {
        use hermes_contracts::{ToolCall, ToolRegistry as _};
        use hermes_tools::HermesToolRegistry;
        use hermes_tools::text_to_speech::{SpeechAttachment, SpeechSink};

        // Plan 07 S14a: the chat turn's trusted platform binds the
        // speech registry. The same profile built without a chat
        // destination keeps the `default` platform and no sink, and
        // a forged `platform` tool argument changes neither.
        let home = tempdir();
        let config = json!({"tts": {"provider": "elevenlabs"}});
        let secrets = profile(&[("ELEVENLABS_API_KEY", "arrival-key")]);
        let recorded: Arc<Mutex<Vec<SpeechAttachment>>> = Arc::new(Mutex::new(Vec::new()));
        let sink: SpeechSink = {
            let recorded = recorded.clone();
            Arc::new(move |items: Vec<SpeechAttachment>| {
                recorded
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(items);
                Ok(())
            })
        };
        let chat = ChatSpeech {
            platform: "telegram".to_owned(),
            sink,
        };

        let transport_telegram = Arc::new(CatalogTransport::answering(vec![ogg_audio_response()]));
        let shared_telegram: Arc<dyn HttpTransport> = transport_telegram.clone();
        let cfg_telegram = tts_tool_config_with_chat_speech(
            home.path(),
            &config,
            Some(&secrets),
            shared_telegram,
            "default",
            Some(&chat),
        );
        assert_eq!(cfg_telegram.platform, "telegram");
        assert!(cfg_telegram.speech_sink.is_some());
        let registry_telegram = HermesToolRegistry::new();
        registry_telegram
            .register_text_to_speech(cfg_telegram)
            .expect("register telegram text_to_speech");
        let unwrap_envelope =
            |value: serde_json::Value| value.get("content").cloned().unwrap_or(value);
        let out_telegram = unwrap_envelope(
            registry_telegram
                .dispatch(ToolCall {
                    name: "text_to_speech".to_string(),
                    arguments: json!({"text": "Hello arrival", "platform": "cli"}),
                })
                .await
                .expect("dispatch telegram text_to_speech"),
        );
        assert_eq!(out_telegram["success"], json!(true), "{out_telegram}");
        let captured_telegram = transport_telegram.captured();
        assert_eq!(captured_telegram.len(), 1, "one telegram synthesis request");
        assert!(
            captured_telegram[0]
                .0
                .url
                .contains("output_format=opus_48000_64"),
            "telegram arrival must ask for the native voice format: {}",
            captured_telegram[0].0.url
        );
        {
            let items = recorded.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(items.len(), 1, "telegram synthesis exports one item");
            assert!(items[0].voice, "telegram ogg opus item is voice audio");
            assert!(items[0].name.ends_with(".ogg"), "{}", items[0].name);
        }

        // The stub-free default registry for the same profile: the
        // forged telegram argument is ignored, no native format is
        // asked for, and nothing reaches the chat sink.
        let transport_default = Arc::new(CatalogTransport::answering(vec![ogg_audio_response()]));
        let shared_default: Arc<dyn HttpTransport> = transport_default.clone();
        let cfg_default = tts_tool_config(
            home.path(),
            &config,
            Some(&secrets),
            shared_default,
            "default",
        );
        assert_eq!(cfg_default.platform, "default");
        assert!(cfg_default.speech_sink.is_none());
        let registry_default = HermesToolRegistry::new();
        registry_default
            .register_text_to_speech(cfg_default)
            .expect("register default text_to_speech");
        let out_default = unwrap_envelope(
            registry_default
                .dispatch(ToolCall {
                    name: "text_to_speech".to_string(),
                    arguments: json!({"text": "Hello default", "platform": "telegram"}),
                })
                .await
                .expect("dispatch default text_to_speech"),
        );
        assert_eq!(out_default["success"], json!(true), "{out_default}");
        let captured_default = transport_default.captured();
        assert_eq!(captured_default.len(), 1, "one default synthesis request");
        assert!(
            captured_default[0]
                .0
                .url
                .contains("output_format=mp3_44100_128"),
            "default arrival must not ask for the native voice format: {}",
            captured_default[0].0.url
        );
        assert_eq!(
            recorded.lock().unwrap_or_else(|e| e.into_inner()).len(),
            1,
            "the default registry has no chat destination"
        );
    }

    #[tokio::test]
    async fn tts_selects_only_configured_provider() {
        let home = tempdir();
        let keys = all_tts_keys();

        // Every key present, xAI selected: an xAI client, and resolving
        // makes no HTTP call at all.
        let config = json!({"tts": {
            "provider": " XAI ",
            "speed": 0.9,
            "xai": {"speed": 1.2, "voice_id": "rex"},
            "deepinfra": {"model": ""}
        }});
        let transport = Arc::new(CatalogTransport::answering(vec![audio_response()]));
        let resolved = resolve_ok(home.path(), &config, &keys, &transport).await;
        assert_eq!(resolved.provider.name(), "xai");
        assert!(transport.captured().is_empty(), "no GET at resolve time");
        assert!(!resolved.wants_native_opus);
        assert!(resolved.voice_opt_in);
        assert_eq!(resolved.prompt_overhead, 0);
        assert_eq!(resolved.preferred_format, None);
        assert_eq!(resolved.speed, Some(1.2));
        // The client carries only the xAI route: its endpoint, its key.
        let (req, body) = wire_body(&resolved, &transport, TtsRequest::new("Hello")).await;
        assert_eq!(req.url, "https://api.x.ai/v1/tts");
        assert_eq!(bearer(&req), vec!["Bearer xai-key"]);
        assert_eq!(body["voice_id"], "rex");
        assert_eq!(body["speed"], json!(1.2));

        // Each built-in HTTP provider resolves to itself, with Python's
        // native-Opus set, and without touching the network.
        for (name, native_opus) in [
            ("openai", true),
            ("elevenlabs", true),
            ("mistral", true),
            ("gemini", true),
            ("minimax", false),
        ] {
            let config = json!({"tts": {"provider": name}});
            let transport = Arc::new(CatalogTransport::answering(Vec::new()));
            let resolved = resolve_ok(home.path(), &config, &keys, &transport).await;
            assert_eq!(resolved.provider.name(), name);
            assert_eq!(resolved.wants_native_opus, native_opus, "{name}");
            assert!(resolved.voice_opt_in, "{name}");
            assert_eq!(resolved.preferred_format, None, "{name}");
            assert!(
                transport.captured().is_empty(),
                "{name}: no HTTP at resolve"
            );
        }

        // DeepInfra with a pin: no catalog GET, compatibility output.
        let pinned = json!({"tts": {
            "provider": "deepinfra",
            "deepinfra": {"model": " hexgrad/Kokoro-82M "}
        }});
        let transport = Arc::new(CatalogTransport::answering(vec![audio_response()]));
        let resolved = resolve_ok(home.path(), &pinned, &keys, &transport).await;
        assert_eq!(resolved.provider.name(), "deepinfra");
        assert!(!resolved.wants_native_opus);
        assert!(transport.captured().is_empty(), "a pin skips the catalog");
        let (req, body) = wire_body(&resolved, &transport, TtsRequest::new("Hello")).await;
        assert_eq!(req.url, "https://api.deepinfra.com/v1/openai/audio/speech");
        assert_eq!(bearer(&req), vec!["Bearer deepinfra-key"]);
        assert_eq!(body["model"], "hexgrad/Kokoro-82M");
        assert_eq!(body["voice"], "default");

        // DeepInfra without a pin asks the live catalog exactly once.
        let unpinned = json!({"tts": {"provider": "deepinfra"}});
        let transport = Arc::new(CatalogTransport::answering(vec![
            json_response(200, &catalog_fixture()),
            audio_response(),
        ]));
        let resolved = resolve_ok(home.path(), &unpinned, &keys, &transport).await;
        let captured = transport.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].0.method, "GET");
        let (_, body) = wire_body(&resolved, &transport, TtsRequest::new("Hello")).await;
        assert_eq!(body["model"], "acme/first-tts");

        // Explicit unknown engines get the honest refusal and never
        // fall back. (`piper` resolves since S17; `neutts` /
        // `kittentts` resolve since S17b — see
        // neutts_requires_configured_reference_pair.)
        for (selection, name) in [(json!({"tts": {"provider": "Festival"}}), "festival")] {
            let transport = Arc::new(CatalogTransport::answering(vec![audio_response()]));
            let message = resolve_err(home.path(), &selection, &keys, &transport).await;
            assert_eq!(message, format!("TTS provider '{name}' is not available"));
            assert!(transport.captured().is_empty());
        }

        // The default Edge engine resolves with no key and no HTTP
        // call, explicit, absent or blank alike; it must be asked for
        // MP3 and its speed layers provider > global > client default.
        for selection in [
            json!({"tts": {"provider": "edge"}}),
            json!({}),
            json!({"tts": {"provider": "   "}}),
        ] {
            let transport = Arc::new(CatalogTransport::answering(vec![audio_response()]));
            let resolved = resolve_ok(home.path(), &selection, &keys, &transport).await;
            assert_eq!(resolved.provider.name(), "edge", "{selection}");
            assert_eq!(resolved.preferred_format.as_deref(), Some("mp3"));
            assert!(!resolved.wants_native_opus);
            assert!(resolved.voice_opt_in);
            assert_eq!(resolved.speed, None, "{selection}");
            assert!(transport.captured().is_empty(), "edge makes no HTTP call");
        }
        let configured = json!({"tts": {
            "provider": "edge",
            "speed": 0.8,
            "edge": {"speed": 1.25, "python": "python3.12", "voice": "en-GB-RyanNeural"}
        }});
        let transport = Arc::new(CatalogTransport::answering(Vec::new()));
        let resolved = resolve_ok(home.path(), &configured, &keys, &transport).await;
        assert_eq!(resolved.provider.name(), "edge");
        assert_eq!(resolved.speed, Some(1.25));
        let global_only = json!({"tts": {"provider": "edge", "speed": "0.8"}});
        let resolved = resolve_ok(home.path(), &global_only, &keys, &transport).await;
        assert_eq!(resolved.speed, Some(0.8));

        // A selected provider without its key is a named error, never
        // another vendor's client.
        let transport = Arc::new(CatalogTransport::answering(Vec::new()));
        let message = resolve_err(
            home.path(),
            &json!({"tts": {"provider": "xai"}}),
            &profile(&[("OPENAI_API_KEY", "openai-key")]),
            &transport,
        )
        .await;
        assert!(message.contains("XAI_API_KEY"), "{message}");
        assert!(!message.contains("openai-key"), "{message}");
        let message = resolve_err(
            home.path(),
            &json!({"tts": {"provider": "nous"}}),
            &keys,
            &transport,
        )
        .await;
        assert_eq!(message, NOUS_GATEWAY_UNAVAILABLE);
    }

    #[tokio::test]
    async fn tts_vendor_speed_and_persona_defaults() {
        let home = tempdir();
        let keys = profile(&[
            ("OPENAI_API_KEY", "openai-key"),
            ("MINIMAX_API_KEY", "minimax-key"),
            ("MINIMAX_GROUP_ID", "g-42"),
            ("GEMINI_API_KEY", "gemini-key"),
        ]);

        // OpenAI: provider speed beats the global speed; a per-call
        // override beats both. language/consent ride as extra fields.
        let config = json!({"tts": {
            "provider": "openai",
            "speed": 0.8,
            "openai": {"speed": 1.25, "language": "fr", "consent_attestation": "attested"}
        }});
        let transport = Arc::new(CatalogTransport::answering(vec![
            audio_response(),
            audio_response(),
        ]));
        let resolved = resolve_ok(home.path(), &config, &keys, &transport).await;
        assert_eq!(resolved.speed, Some(1.25));
        assert_eq!(resolved.request_speed(None), Some(1.25));
        assert_eq!(resolved.request_speed(Some(2.0)), Some(2.0));
        let mut request = TtsRequest::new("Hello");
        request.speed = resolved.request_speed(None);
        let (_, body) = wire_body(&resolved, &transport, request).await;
        assert_eq!(body["speed"], json!(1.25));
        assert_eq!(body["model"], "gpt-4o-mini-tts");
        assert_eq!(body["voice"], "alloy");
        assert_eq!(body["lang_code"], "fr");
        assert_eq!(body["consent_attestation"], "attested");
        let mut request = TtsRequest::new("Hello");
        request.speed = resolved.request_speed(Some(2.0));
        let (_, body) = wire_body(&resolved, &transport, request).await;
        assert_eq!(body["speed"], json!(2.0));

        // The global speed applies when the provider sets none; invalid
        // numbers fall back to the vendor default rather than erroring.
        let transport = Arc::new(CatalogTransport::answering(Vec::new()));
        let global = json!({"tts": {"provider": "openai", "speed": "0.8"}});
        let resolved = resolve_ok(home.path(), &global, &keys, &transport).await;
        assert_eq!(resolved.speed, Some(0.8));
        for invalid in [json!("fast"), json!(-1.0), json!(0), json!(true)] {
            let config = json!({"tts": {
                "provider": "openai", "speed": 0.8, "openai": {"speed": invalid}
            }});
            let resolved = resolve_ok(home.path(), &config, &keys, &transport).await;
            assert_eq!(resolved.speed, None, "{config}");
        }

        // MiniMax uses its own configured speed, never the global or a
        // per-call one; invalid numbers take vendor defaults; the group
        // id comes from config, else the profile secret.
        let config = json!({"tts": {
            "provider": "minimax",
            "speed": 0.8,
            "minimax": {"speed": 1.5, "vol": "loud", "pitch": 2, "sample_rate": -5}
        }});
        let transport = Arc::new(CatalogTransport::answering(vec![json_response(
            200,
            &json!({"base_resp": {"status_code": 0}, "data": {"audio": "616263"}}),
        )]));
        let resolved = resolve_ok(home.path(), &config, &keys, &transport).await;
        assert_eq!(resolved.speed, None);
        let mut request = TtsRequest::new("Hello");
        request.speed = Some(3.0);
        let (req, body) = wire_body(&resolved, &transport, request).await;
        assert_eq!(body["voice_setting"]["speed"], json!(1.5));
        assert_eq!(body["voice_setting"]["vol"], json!(1.0));
        assert_eq!(body["voice_setting"]["pitch"], json!(2));
        assert_eq!(body["audio_setting"]["sample_rate"], json!(32000));
        assert!(req.url.contains("GroupId=g-42"), "{}", req.url);
        let configured_group = json!({"tts": {
            "provider": "minimax", "minimax": {"group_id": "cfg-7"}
        }});
        let transport = Arc::new(CatalogTransport::answering(vec![json_response(
            200,
            &json!({"base_resp": {"status_code": 0}, "data": {"audio": "616263"}}),
        )]));
        let resolved = resolve_ok(home.path(), &configured_group, &keys, &transport).await;
        let (req, _) = wire_body(&resolved, &transport, TtsRequest::new("Hello")).await;
        assert!(req.url.contains("GroupId=cfg-7"), "{}", req.url);
        assert!(!req.url.contains("g-42"), "{}", req.url);

        // Gemini persona from a fixture under the profile root.
        write(
            &home.path().join("voice/persona.md"),
            b"  Speak warmly.  \n",
        );
        let config = json!({"tts": {
            "provider": "gemini",
            "gemini": {"persona_prompt_file": "voice/persona.md"}
        }});
        let transport = Arc::new(CatalogTransport::answering(vec![gemini_response()]));
        let resolved = resolve_ok(home.path(), &config, &keys, &transport).await;
        assert!(resolved.wants_native_opus);
        assert_eq!(resolved.speed, None);
        assert_eq!(
            resolved.prompt_overhead,
            hermes_media::tts_gemini::compose_gemini_prompt("", "Speak warmly.")
                .chars()
                .count()
        );
        assert_eq!(resolved.prompt_overhead, "Speak warmly.\n\n".len());
        let (_, body) = wire_body(&resolved, &transport, TtsRequest::new("Hello")).await;
        assert_eq!(
            body["contents"][0]["parts"][0]["text"],
            "Speak warmly.\n\nHello"
        );

        // An absolute path inside the same profile root is allowed.
        let absolute = home.path().join("voice/persona.md");
        let config = json!({"tts": {
            "provider": "gemini",
            "gemini": {"persona_prompt_file": absolute.to_string_lossy()}
        }});
        let transport = Arc::new(CatalogTransport::answering(Vec::new()));
        let resolved = resolve_ok(home.path(), &config, &keys, &transport).await;
        assert_eq!(resolved.prompt_overhead, "Speak warmly.\n\n".len());

        // A missing persona file means no persona: empty overhead and
        // the text goes out verbatim.
        let config = json!({"tts": {
            "provider": "gemini",
            "gemini": {"persona_prompt_file": "voice/absent.md"}
        }});
        let transport = Arc::new(CatalogTransport::answering(vec![gemini_response()]));
        let resolved = resolve_ok(home.path(), &config, &keys, &transport).await;
        assert_eq!(resolved.prompt_overhead, 0);
        let (_, body) = wire_body(&resolved, &transport, TtsRequest::new("Hello")).await;
        assert_eq!(body["contents"][0]["parts"][0]["text"], "Hello");
    }

    #[tokio::test]
    async fn gemini_persona_never_leaves_the_profile() {
        let home = tempdir();
        let outside = tempdir();
        let keys = profile(&[("GEMINI_API_KEY", "gemini-key")]);
        let secret_file = outside.path().join("secret.md");
        write(&secret_file, b"Outside the profile.");
        write(&home.path().join("big.md"), &vec![b'a'; 16 * 1024 + 1]);
        write(&home.path().join("binary.md"), &[0xff, 0xfe, 0x00, 0x41]);
        write(&home.path().join("blank.md"), b"   \n");
        let escape = format!(
            "../{}/secret.md",
            outside
                .path()
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default()
        );
        let mut cases = vec![
            secret_file.to_string_lossy().into_owned(),
            escape,
            "big.md".to_owned(),
            "binary.md".to_owned(),
            "blank.md".to_owned(),
            ".".to_owned(),
        ];
        #[cfg(unix)]
        {
            let link = home.path().join("link.md");
            if let Err(e) = std::os::unix::fs::symlink(&secret_file, &link) {
                panic!("symlink: {e}");
            }
            cases.push("link.md".to_owned());
        }
        for file in cases {
            let config = json!({"tts": {
                "provider": "gemini",
                "gemini": {"persona_prompt_file": file}
            }});
            let transport = Arc::new(CatalogTransport::answering(vec![gemini_response()]));
            let resolved = resolve_ok(home.path(), &config, &keys, &transport).await;
            assert_eq!(resolved.prompt_overhead, 0, "{file}");
            let (_, body) = wire_body(&resolved, &transport, TtsRequest::new("Hello")).await;
            assert_eq!(body["contents"][0]["parts"][0]["text"], "Hello", "{file}");
        }
    }

    #[tokio::test]
    async fn neutts_requires_configured_reference_pair() {
        // Plan 07 S17b: NeuTTS clones a voice from a configured
        // reference audio file plus its transcript file. Either
        // setting missing is a named error before anything launches;
        // no upstream sample is bundled or substituted.
        let home = tempdir();
        let transport = Arc::new(CatalogTransport::answering(Vec::new()));
        let no_keys = profile(&[]);
        for config in [
            json!({"tts": {"provider": "neutts"}}),
            json!({"tts": {"provider": "neutts", "neutts": {"ref_audio": "refs/jo.wav"}}}),
            json!({"tts": {"provider": "neutts", "neutts": {"ref_text": "refs/jo.txt"}}}),
            json!({"tts": {"provider": "neutts", "neutts": {"ref_audio": "  ", "ref_text": "refs/jo.txt"}}}),
        ] {
            let message = resolve_err(home.path(), &config, &no_keys, &transport).await;
            assert!(message.contains("tts.neutts.ref_audio"), "{message}");
            assert!(message.contains("tts.neutts.ref_text"), "{message}");
            assert!(
                transport.captured().is_empty(),
                "resolution must not launch or call out: {message}"
            );
        }

        // Both configured but the files are absent: still a named
        // error naming the setting, before any launch.
        let configured = json!({"tts": {"provider": "neutts", "neutts": {
            "ref_audio": "refs/jo.wav", "ref_text": "refs/jo.txt"
        }}});
        let message = resolve_err(home.path(), &configured, &no_keys, &transport).await;
        assert!(message.contains("tts.neutts.ref_"), "{message}");

        // With both reference files present under the profile, the
        // selection resolves to the NeuTTS client asking for WAV and
        // making no HTTP call.
        write(&home.path().join("refs/jo.wav"), b"RIFFfixture");
        write(&home.path().join("refs/jo.txt"), b"Reference transcript.");
        let resolved = resolve_ok(home.path(), &configured, &no_keys, &transport).await;
        assert_eq!(resolved.provider.name(), "neutts");
        assert_eq!(resolved.preferred_format.as_deref(), Some("wav"));
        assert!(!resolved.wants_native_opus);
        assert!(transport.captured().is_empty(), "no HTTP at resolve");

        // KittenTTS needs no reference pair and resolves directly.
        let kitten = json!({"tts": {"provider": "kittentts"}});
        let resolved = resolve_ok(home.path(), &kitten, &no_keys, &transport).await;
        assert_eq!(resolved.provider.name(), "kittentts");
        assert_eq!(resolved.preferred_format.as_deref(), Some("wav"));
        assert!(transport.captured().is_empty(), "no HTTP at resolve");
    }

    async fn resolve_stt_ok(
        home: &Path,
        config: &serde_json::Value,
        secrets: &ProfileSecrets,
        transport: &Arc<CatalogTransport>,
    ) -> ResolvedStt {
        let shared: Arc<dyn HttpTransport> = transport.clone();
        match resolve_stt(home, config, Some(secrets), shared).await {
            Ok(resolved) => resolved,
            Err(e) => panic!("expected an STT provider, got error: {e}"),
        }
    }

    async fn resolve_stt_err(
        home: &Path,
        config: &serde_json::Value,
        secrets: &ProfileSecrets,
        transport: &Arc<CatalogTransport>,
    ) -> String {
        let shared: Arc<dyn HttpTransport> = transport.clone();
        match resolve_stt(home, config, Some(secrets), shared).await {
            Ok(resolved) => panic!(
                "expected an error, got provider {}",
                resolved.provider.name()
            ),
            Err(e) => e,
        }
    }

    fn transcript_response() -> HttpResponse {
        json_response(200, &json!({"text": "hello there"}))
    }

    fn stt_upload() -> AudioUpload {
        match AudioUpload::new(b"RIFF\0\0\0\0WAVEfmt ".to_vec(), "clip.wav", "audio/wav") {
            Ok(upload) => upload,
            Err(e) => panic!("upload: {e}"),
        }
    }

    /// Transcribe once with the resolved options; return the request
    /// that went on the wire and its text fields by name.
    async fn stt_wire(
        resolved: &ResolvedStt,
        transport: &CatalogTransport,
    ) -> (HttpRequest, Vec<(String, String)>) {
        let before = transport.captured().len();
        if let Err(e) = resolved
            .provider
            .transcribe(&stt_upload(), &resolved.options)
            .await
        {
            panic!("transcription failed: {e}");
        }
        let captured = transport.captured();
        assert_eq!(captured.len(), before + 1, "one transcription request");
        let (req, _) = captured[before].clone();
        let fields = match &req.body {
            HttpBody::Multipart(parts) => parts
                .iter()
                .filter(|part| part.filename.is_none())
                .map(|part| {
                    (
                        part.name.clone(),
                        String::from_utf8_lossy(&part.data).into_owned(),
                    )
                })
                .collect(),
            _ => panic!("transcription body must be multipart"),
        };
        (req, fields)
    }

    fn field<'a>(fields: &'a [(String, String)], name: &str) -> Option<&'a str> {
        fields
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    fn header<'a>(req: &'a HttpRequest, name: &str) -> Vec<&'a str> {
        req.headers
            .iter()
            .filter(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
            .collect()
    }

    #[tokio::test]
    async fn stt_explicit_missing_credentials_never_falls_through() {
        let home = tempdir();
        let groq_only = profile(&[("GROQ_API_KEY", "groq-key")]);

        // xAI selected, only a Groq key: the xAI key error, never Groq.
        for selection in ["xai", " XAI "] {
            let config = json!({"stt": {"provider": selection}});
            let transport = Arc::new(CatalogTransport::answering(vec![transcript_response()]));
            let message = resolve_stt_err(home.path(), &config, &groq_only, &transport).await;
            assert!(message.contains("XAI_API_KEY"), "{message}");
            assert!(!message.contains("groq-key"), "{message}");
            assert!(!message.to_ascii_lowercase().contains("groq"), "{message}");
            assert!(transport.captured().is_empty(), "no HTTP for a refusal");
        }

        // Every other explicit cloud selection behaves the same way.
        for (selection, key) in [
            ("openai", "OPENAI_API_KEY"),
            ("mistral", "MISTRAL_API_KEY"),
            ("elevenlabs", "ELEVENLABS_API_KEY"),
            ("deepinfra", "DEEPINFRA_API_KEY"),
        ] {
            let config = json!({"stt": {"provider": selection}});
            let transport = Arc::new(CatalogTransport::answering(Vec::new()));
            let message = resolve_stt_err(home.path(), &config, &groq_only, &transport).await;
            assert!(message.contains(key), "{selection}: {message}");
            assert!(transport.captured().is_empty(), "{selection}: no HTTP");
        }

        // Explicit unregistered names identify the chosen value; nous
        // never borrows a direct key.
        for (selection, name) in [("WhisperX", "whisperx"), ("gemini", "gemini")] {
            let config = json!({"stt": {"provider": selection}});
            let transport = Arc::new(CatalogTransport::answering(Vec::new()));
            let message = resolve_stt_err(home.path(), &config, &groq_only, &transport).await;
            assert_eq!(message, format!("STT provider '{name}' is not available"));
        }

        // Explicit local names with nothing installed are named
        // how-to-configure errors (plan 07 S18b), never a fallthrough
        // to the usable Groq key.
        for (selection, setting) in [
            ("local", "stt.local.model_path"),
            ("local_command", "stt.local.command"),
        ] {
            let config = json!({"stt": {"provider": selection}});
            let transport = Arc::new(CatalogTransport::answering(Vec::new()));
            let message = resolve_stt_err(home.path(), &config, &groq_only, &transport).await;
            assert!(
                message.contains(&format!("STT provider '{selection}' is not available")),
                "{message}"
            );
            assert!(message.contains(setting), "{message}");
            assert!(transport.captured().is_empty(), "{selection}: no HTTP");
        }
        let transport = Arc::new(CatalogTransport::answering(Vec::new()));
        let message = resolve_stt_err(
            home.path(),
            &json!({"stt": {"provider": "nous"}}),
            &groq_only,
            &transport,
        )
        .await;
        assert_eq!(message, NOUS_GATEWAY_UNAVAILABLE);

        // An explicit provider with a malformed endpoint fails validation.
        let config = json!({"stt": {
            "provider": "groq",
            "groq": {"base_url": "http://speech.example/v1"}
        }});
        let message = resolve_stt_err(home.path(), &config, &groq_only, &transport).await;
        assert!(message.contains("stt.groq.base_url"), "{message}");
        assert!(!message.contains("speech.example"), "{message}");

        // Auto-detect: a configured but malformed endpoint fails instead
        // of falling through to a later cloud candidate that has a key.
        let mistral_only = profile(&[("MISTRAL_API_KEY", "mistral-key")]);
        let config = json!({"stt": {"openai": {"base_url": "http://speech.example/v1"}}});
        let message = resolve_stt_err(home.path(), &config, &mistral_only, &transport).await;
        assert!(message.contains("stt.openai.base_url"), "{message}");
        assert!(!message.contains("speech.example"), "{message}");
        let env_endpoint = profile(&[
            ("ELEVENLABS_API_KEY", "el-key"),
            ("XAI_STT_BASE_URL", "ftp://stt.example/v1"),
        ]);
        let message = resolve_stt_err(home.path(), &json!({}), &env_endpoint, &transport).await;
        assert!(message.contains("XAI_STT_BASE_URL"), "{message}");

        // A selected provider's own unresolved reference fails closed too.
        let config = json!({"stt": {"provider": "openai", "openai": {"api_key": "${MISSING}"}}});
        let message = resolve_stt_err(home.path(), &config, &groq_only, &transport).await;
        assert!(message.contains("stt.openai.api_key"), "{message}");
        assert!(transport.captured().is_empty(), "no HTTP for any refusal");

        // No usable provider at all: upstream's prefix, the key settings named.
        let message = resolve_stt_err(home.path(), &json!({}), &profile(&[]), &transport).await;
        assert!(
            message.starts_with("No STT provider available."),
            "{message}"
        );
        for setting in [
            "GROQ_API_KEY",
            "OPENAI_API_KEY",
            "VOICE_TOOLS_OPENAI_KEY",
            "MISTRAL_API_KEY",
            "XAI_API_KEY",
            "ELEVENLABS_API_KEY",
            "DEEPINFRA_API_KEY",
            "stt.provider",
        ] {
            assert!(message.contains(setting), "{setting}: {message}");
        }
        // A well-formed remote endpoint without its key is not usable, so
        // auto-detect moves on rather than failing.
        let remote = json!({"stt": {"groq": {"base_url": "https://groq.example/v1"}}});
        let message = resolve_stt_err(home.path(), &remote, &profile(&[]), &transport).await;
        assert!(
            message.starts_with("No STT provider available."),
            "{message}"
        );
    }

    #[tokio::test]
    async fn stt_autodetect_and_language_priority() {
        let home = tempdir();
        let keys = profile(&[
            ("GROQ_API_KEY", "groq-key"),
            ("OPENAI_API_KEY", "openai-key"),
            ("HERMES_LOCAL_STT_LANGUAGE", "es"),
        ]);

        // No provider configured, Groq and OpenAI keys: Groq, its own key,
        // and the per-vendor language over the global and the environment.
        let config = json!({"stt": {"language": "fr", "groq": {"language": " de "}}});
        let transport = Arc::new(CatalogTransport::answering(vec![transcript_response()]));
        let resolved = resolve_stt_ok(home.path(), &config, &keys, &transport).await;
        assert_eq!(resolved.provider.name(), "groq");
        assert!(transport.captured().is_empty(), "no HTTP at resolve time");
        assert_eq!(resolved.options.language.as_deref(), Some("de"));
        assert_eq!(
            resolved.options.model.as_deref(),
            Some("whisper-large-v3-turbo")
        );
        assert_eq!(resolved.options.prompt, None, "no cloud prompt default");
        let (req, fields) = stt_wire(&resolved, &transport).await;
        assert_eq!(
            req.url,
            "https://api.groq.com/openai/v1/audio/transcriptions"
        );
        assert_eq!(bearer(&req), vec!["Bearer groq-key"]);
        assert_eq!(field(&fields, "language"), Some("de"));
        assert_eq!(field(&fields, "model"), Some("whisper-large-v3-turbo"));

        // Global language beats the injected environment hint...
        let config = json!({"stt": {"language": "fr"}});
        let transport = Arc::new(CatalogTransport::answering(Vec::new()));
        let resolved = resolve_stt_ok(home.path(), &config, &keys, &transport).await;
        assert_eq!(resolved.options.language.as_deref(), Some("fr"));
        // ...which applies only when neither is set.
        let resolved = resolve_stt_ok(home.path(), &json!({}), &keys, &transport).await;
        assert_eq!(resolved.options.language.as_deref(), Some("es"));
        let resolved = resolve_stt_ok(
            home.path(),
            &json!({}),
            &profile(&[("GROQ_API_KEY", "groq-key")]),
            &transport,
        )
        .await;
        assert_eq!(resolved.options.language, None);

        // Without Groq, the next usable candidate in upstream order.
        let resolved = resolve_stt_ok(
            home.path(),
            &json!({}),
            &profile(&[("OPENAI_API_KEY", "openai-key"), ("XAI_API_KEY", "xai-key")]),
            &transport,
        )
        .await;
        assert_eq!(resolved.provider.name(), "openai");
        assert_eq!(resolved.options.model.as_deref(), Some("whisper-1"));
        let resolved = resolve_stt_ok(
            home.path(),
            &json!({}),
            &profile(&[("ELEVENLABS_API_KEY", "el-key"), ("XAI_API_KEY", "xai-key")]),
            &transport,
        )
        .await;
        assert_eq!(resolved.provider.name(), "xai");
        // A keyless operator-run local OpenAI server is usable on its own.
        let local = json!({"stt": {"openai": {"base_url": "http://127.0.0.1:8000/v1"}}});
        let resolved = resolve_stt_ok(
            home.path(),
            &local,
            &profile(&[("MISTRAL_API_KEY", "mistral-key")]),
            &transport,
        )
        .await;
        assert_eq!(resolved.provider.name(), "openai");
        assert!(transport.captured().is_empty(), "no readiness probes");

        // Disabled wins over everything, with the exact message and no HTTP.
        for enabled in [json!(false), json!("off"), json!(0)] {
            let config = json!({"stt": {"enabled": enabled, "provider": "groq"}});
            let transport = Arc::new(CatalogTransport::answering(vec![transcript_response()]));
            let message = resolve_stt_err(home.path(), &config, &keys, &transport).await;
            assert_eq!(
                message,
                "STT is disabled in config.yaml (stt.enabled: false)."
            );
            assert!(
                transport.captured().is_empty(),
                "disabled makes no HTTP call"
            );
        }
    }

    #[tokio::test]
    async fn stt_models_dialects_and_prep_settings() {
        use hermes_media::stt_prepare::{DEFAULT_TRIM_KEEP_MS, DEFAULT_TRIM_THRESHOLD_DB};

        let home = tempdir();
        let groq = profile(&[
            ("GROQ_API_KEY", "groq-key"),
            ("STT_GROQ_MODEL", " whisper-large-v3 "),
        ]);

        // Shipped defaults merged underneath: the environment override is
        // not shadowed by the default JSON value.
        let merged = hermes_config::merge_with_defaults_under(&json!({}));
        let transport = Arc::new(CatalogTransport::answering(Vec::new()));
        let resolved = resolve_stt_ok(home.path(), &merged, &groq, &transport).await;
        assert_eq!(resolved.provider.name(), "groq");
        assert_eq!(resolved.options.model.as_deref(), Some("whisper-large-v3"));
        assert_eq!(resolved.options.language.as_deref(), Some("en"));
        // The same value written in the profile's own config.yaml is the
        // operator's choice and beats the environment.
        write(
            &home.path().join("config.yaml"),
            b"stt:\n  groq:\n    model: whisper-large-v3-turbo\n",
        );
        let resolved = resolve_stt_ok(home.path(), &merged, &groq, &transport).await;
        assert_eq!(
            resolved.options.model.as_deref(),
            Some("whisper-large-v3-turbo")
        );
        // A non-default configured value is the operator's in any case.
        let custom = json!({"stt": {"groq": {"model": "whisper-large-v3"}}});
        let env_turbo = profile(&[
            ("GROQ_API_KEY", "groq-key"),
            ("STT_GROQ_MODEL", "whisper-large-v3-turbo"),
        ]);
        let other_home = tempdir();
        let resolved = resolve_stt_ok(other_home.path(), &custom, &env_turbo, &transport).await;
        assert_eq!(resolved.options.model.as_deref(), Some("whisper-large-v3"));
        // An OpenAI-catalog model is remapped for Groq, as the client does.
        let foreign = json!({"stt": {"groq": {"model": "whisper-1"}}});
        let resolved = resolve_stt_ok(other_home.path(), &foreign, &groq, &transport).await;
        assert_eq!(
            resolved.options.model.as_deref(),
            Some("whisper-large-v3-turbo")
        );

        // ElevenLabs reads model_id, language_code and its explicit booleans.
        let config = json!({"stt": {"provider": "elevenlabs", "elevenlabs": {
            "model_id": "scribe_v1",
            "language_code": "it",
            "diarize": true
        }}});
        let keys = profile(&[
            ("ELEVENLABS_API_KEY", "el-key"),
            ("STT_ELEVENLABS_MODEL", "scribe_v9"),
        ]);
        let transport = Arc::new(CatalogTransport::answering(vec![transcript_response()]));
        let resolved = resolve_stt_ok(other_home.path(), &config, &keys, &transport).await;
        assert_eq!(resolved.options.model.as_deref(), Some("scribe_v1"));
        let (req, fields) = stt_wire(&resolved, &transport).await;
        assert_eq!(req.url, "https://api.elevenlabs.io/v1/speech-to-text");
        assert_eq!(header(&req, "xi-api-key"), vec!["el-key"]);
        assert!(bearer(&req).is_empty(), "ElevenLabs never sends a bearer");
        assert_eq!(field(&fields, "model_id"), Some("scribe_v1"));
        assert_eq!(field(&fields, "language_code"), Some("it"));
        assert_eq!(field(&fields, "diarize"), Some("true"));
        assert_eq!(field(&fields, "tag_audio_events"), Some("false"));
        // Blank model_id takes the environment, then the task default.
        let config = json!({"stt": {"provider": "elevenlabs"}});
        let resolved = resolve_stt_ok(other_home.path(), &config, &keys, &transport).await;
        assert_eq!(resolved.options.model.as_deref(), Some("scribe_v9"));
        let resolved = resolve_stt_ok(
            other_home.path(),
            &config,
            &profile(&[("ELEVENLABS_API_KEY", "el-key")]),
            &transport,
        )
        .await;
        assert_eq!(resolved.options.model.as_deref(), Some("scribe_v2"));

        // xAI: legacy model normalized, format only with a language.
        let config = json!({"stt": {"provider": "xai", "language": "en",
            "xai": {"model": "grok-stt", "diarize": true}}});
        let transport = Arc::new(CatalogTransport::answering(vec![transcript_response()]));
        let resolved = resolve_stt_ok(
            other_home.path(),
            &config,
            &profile(&[("XAI_API_KEY", "xai-key")]),
            &transport,
        )
        .await;
        assert_eq!(
            resolved.options.model.as_deref(),
            Some("grok-voice-transcribe-2.0")
        );
        let (req, fields) = stt_wire(&resolved, &transport).await;
        assert_eq!(req.url, "https://api.x.ai/v1/stt");
        assert_eq!(bearer(&req), vec!["Bearer xai-key"]);
        assert_eq!(field(&fields, "format"), Some("true"));
        assert_eq!(field(&fields, "diarize"), Some("true"));

        // Mistral speaks its REST dialect with its own default model.
        let transport = Arc::new(CatalogTransport::answering(vec![transcript_response()]));
        let resolved = resolve_stt_ok(
            other_home.path(),
            &json!({"stt": {"provider": "mistral"}}),
            &profile(&[("MISTRAL_API_KEY", "mistral-key")]),
            &transport,
        )
        .await;
        assert_eq!(
            resolved.options.model.as_deref(),
            Some("voxtral-mini-latest")
        );
        let (req, _) = stt_wire(&resolved, &transport).await;
        assert_eq!(req.url, "https://api.mistral.ai/v1/audio/transcriptions");

        // DeepInfra with no pin asks the catalog once for an stt model.
        let transport = Arc::new(CatalogTransport::answering(vec![
            json_response(200, &catalog_fixture()),
            transcript_response(),
        ]));
        let resolved = resolve_stt_ok(
            other_home.path(),
            &json!({"stt": {"provider": "deepinfra", "deepinfra": {"model": ""}}}),
            &profile(&[("DEEPINFRA_API_KEY", "di-key")]),
            &transport,
        )
        .await;
        assert_eq!(transport.captured().len(), 1, "one catalog GET");
        assert_eq!(resolved.options.model.as_deref(), Some("acme/first-stt"));
        let (req, fields) = stt_wire(&resolved, &transport).await;
        assert_eq!(
            req.url,
            "https://api.deepinfra.com/v1/openai/audio/transcriptions"
        );
        assert_eq!(field(&fields, "model"), Some("acme/first-stt"));

        // OpenAI: max_retries defaults to one transient retry...
        let openai = profile(&[("OPENAI_API_KEY", "openai-key")]);
        let failing = || {
            vec![
                json_response(503, &json!({"error": "busy"})),
                json_response(503, &json!({"error": "busy"})),
                json_response(503, &json!({"error": "busy"})),
            ]
        };
        let config = json!({"stt": {"provider": "openai"}});
        let transport = Arc::new(CatalogTransport::answering(failing()));
        let resolved = resolve_stt_ok(other_home.path(), &config, &openai, &transport).await;
        assert!(
            resolved
                .provider
                .transcribe(&stt_upload(), &resolved.options)
                .await
                .is_err()
        );
        assert_eq!(transport.captured().len(), 2, "one retry by default");
        // ...and an explicit zero sends exactly once.
        let config = json!({"stt": {"provider": "openai", "openai": {"max_retries": 0}}});
        let transport = Arc::new(CatalogTransport::answering(failing()));
        let resolved = resolve_stt_ok(other_home.path(), &config, &openai, &transport).await;
        assert!(
            resolved
                .provider
                .transcribe(&stt_upload(), &resolved.options)
                .await
                .is_err()
        );
        assert_eq!(transport.captured().len(), 1, "no retry when set to zero");
        // stt.openai.timeout bounds each request.
        let config = json!({"stt": {"provider": "openai", "openai": {"timeout": 0.05}}});
        let transport = Arc::new(CatalogTransport::hanging());
        let resolved = resolve_stt_ok(other_home.path(), &config, &openai, &transport).await;
        let outcome = tokio::time::timeout(
            Duration::from_secs(5),
            resolved
                .provider
                .transcribe(&stt_upload(), &resolved.options),
        )
        .await;
        match outcome {
            Ok(Err(e)) => assert!(e.to_string().contains("timed out"), "{e}"),
            Ok(Ok(_)) => panic!("a hanging transport cannot transcribe"),
            Err(_) => panic!("stt.openai.timeout was not applied"),
        }

        // Prep settings: shipped defaults, then the operator's values.
        let transport = Arc::new(CatalogTransport::answering(Vec::new()));
        let resolved = resolve_stt_ok(other_home.path(), &json!({}), &openai, &transport).await;
        assert!(resolved.prep.trim_silence);
        assert_eq!(resolved.prep.threshold_db, DEFAULT_TRIM_THRESHOLD_DB);
        assert_eq!(resolved.prep.keep_ms, DEFAULT_TRIM_KEEP_MS);
        assert_eq!(resolved.prep.silk_decoder, None);
        let decoder = other_home.path().join("bin").join("silk-decoder");
        let config = json!({"stt": {
            "cloud_trim_silence": false,
            "cloud_trim_threshold_db": -55,
            "cloud_trim_keep_ms": 120,
            "silk": {"decoder": decoder.to_string_lossy()}
        }});
        let resolved = resolve_stt_ok(other_home.path(), &config, &openai, &transport).await;
        assert!(!resolved.prep.trim_silence);
        assert_eq!(resolved.prep.threshold_db, -55);
        assert_eq!(resolved.prep.keep_ms, 120);
        assert_eq!(
            resolved.prep.silk_decoder.as_deref(),
            Some(decoder.as_path())
        );
        // Invalid trim numbers take the defaults.
        let config = json!({"stt": {
            "cloud_trim_threshold_db": 6,
            "cloud_trim_keep_ms": -1
        }});
        let resolved = resolve_stt_ok(other_home.path(), &config, &openai, &transport).await;
        assert_eq!(resolved.prep.threshold_db, DEFAULT_TRIM_THRESHOLD_DB);
        assert_eq!(resolved.prep.keep_ms, DEFAULT_TRIM_KEEP_MS);
        // A relative decoder path is refused without echoing it.
        let config = json!({"stt": {"silk": {"decoder": "bin/secret-decoder"}}});
        let message = resolve_stt_err(other_home.path(), &config, &openai, &transport).await;
        assert!(message.contains("stt.silk.decoder"), "{message}");
        assert!(!message.contains("secret-decoder"), "{message}");
    }

    /// Fake local STT command: appends one line to `capture` per call
    /// and writes a fixed transcript to the output path (`$2`, the
    /// `{output_path}` expansion of its second argv item).
    #[cfg(unix)]
    fn fake_stt_command(home: &Path, capture: &Path) -> std::path::PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let binary = home.join("fake-stt");
        let body = format!(
            "#!/bin/sh\nprintf 'call\\n' >> {}\nprintf 'local transcript' > \"$2\"\n",
            capture.display()
        );
        write(&binary, body.as_bytes());
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755)).unwrap();
        binary
    }

    /// Plan 07 S18b: on implicit selection a ready local/command STT
    /// wins over a usable cloud key; explicit selections stay exact
    /// (Groq stays Groq, an unavailable named command or local errors
    /// by name and uploads nothing); built-in names cannot be shadowed
    /// by a same-named command provider.
    #[cfg(unix)]
    #[tokio::test]
    async fn stt_implicit_uses_configured_local_before_cloud() {
        let home = tempdir();
        let capture = home.path().join("stt-calls.txt");
        let script = fake_stt_command(home.path(), &capture);
        let script_text = script.to_string_lossy().into_owned();
        let groq = profile(&[("GROQ_API_KEY", "groq-key")]);
        let calls = || {
            std::fs::read_to_string(&capture)
                .map(|text| text.lines().count())
                .unwrap_or(0)
        };

        // Implicit: the installed configured command wins over Groq,
        // skips cloud preparation, sends no HTTP at resolve time, and
        // transcribes locally with nothing uploaded.
        let config = json!({"stt": {"providers": {"myear": {
            "type": "command",
            "command": [script_text, "{input_path}", "{output_path}"]
        }}}});
        let transport = Arc::new(CatalogTransport::answering(vec![transcript_response()]));
        let resolved = resolve_stt_ok(home.path(), &config, &groq, &transport).await;
        assert_eq!(resolved.provider.name(), "myear");
        assert!(!resolved.prep.cloud, "command STT skips cloud preparation");
        assert!(transport.captured().is_empty(), "no HTTP at resolve time");
        let transcript = resolved
            .provider
            .transcribe(&stt_upload(), &resolved.options)
            .await
            .unwrap();
        assert_eq!(transcript.text, "local transcript");
        assert!(transport.captured().is_empty(), "nothing uploaded to Groq");
        assert_eq!(calls(), 1, "the local command ran once");

        // The public local resolver behind implicit selection and the
        // gateway's passive fallback returns the same ready engine.
        let direct = resolve_local_stt(home.path(), &config, Some(&groq))
            .unwrap()
            .unwrap();
        assert_eq!(direct.provider.name(), "myear");
        assert!(!direct.prep.cloud);

        // Explicit Groq stays Groq with the installed command present.
        let config = json!({"stt": {"provider": "groq", "providers": {"myear": {
            "type": "command",
            "command": [script_text, "{input_path}", "{output_path}"]
        }}}});
        let transport = Arc::new(CatalogTransport::answering(Vec::new()));
        let resolved = resolve_stt_ok(home.path(), &config, &groq, &transport).await;
        assert_eq!(resolved.provider.name(), "groq");
        assert!(resolved.prep.cloud, "cloud STT keeps cloud preparation");

        // The reserved local_command reads stt.local.command argv and
        // also wins implicitly over the Groq key.
        let config = json!({"stt": {"local": {
            "command": [script_text, "{input_path}", "{output_path}"]
        }}});
        let resolved = resolve_stt_ok(home.path(), &config, &groq, &transport).await;
        assert_eq!(resolved.provider.name(), "local_command");
        assert!(!resolved.prep.cloud);
        let transcript = resolved
            .provider
            .transcribe(&stt_upload(), &resolved.options)
            .await
            .unwrap();
        assert_eq!(transcript.text, "local transcript");
        assert_eq!(calls(), 2);

        // HERMES_LOCAL_STT_COMMAND names one executable (input and
        // output args, no shell) for the reserved provider.
        let env_command = profile(&[
            ("GROQ_API_KEY", "groq-key"),
            ("HERMES_LOCAL_STT_COMMAND", script_text.as_str()),
        ]);
        let resolved = resolve_stt_ok(home.path(), &json!({}), &env_command, &transport).await;
        assert_eq!(resolved.provider.name(), "local_command");
        assert!(!resolved.prep.cloud);

        // Explicit local with no installed model is a named
        // how-to-configure error, never a cloud upload.
        let transport = Arc::new(CatalogTransport::answering(vec![transcript_response()]));
        let config = json!({"stt": {"provider": "local"}});
        let message = resolve_stt_err(home.path(), &config, &groq, &transport).await;
        assert!(message.contains("'local'"), "{message}");
        assert!(
            message.contains("stt.local.model_path") || message.contains("cache/whisper"),
            "how to configure a model: {message}"
        );
        assert!(
            transport.captured().is_empty(),
            "no upload after explicit-local failure"
        );
        assert_eq!(calls(), 2, "the fake command did not run");

        // Explicit named unavailable command errors by name without
        // uploading, even though a Groq key is usable.
        let missing = home.path().join("no-such-stt-command");
        let config = json!({"stt": {"provider": "missingear", "providers": {"missingear": {
            "type": "command",
            "command": [missing.to_string_lossy(), "{input_path}", "{output_path}"]
        }}}});
        let message = resolve_stt_err(home.path(), &config, &groq, &transport).await;
        assert!(message.contains("missingear"), "{message}");
        assert!(
            transport.captured().is_empty(),
            "no upload after explicit named failure"
        );

        // A shell-string env command is refused by name (one executable
        // only, no shell expansion), again with no upload.
        let shell_env = profile(&[("HERMES_LOCAL_STT_COMMAND", "fake-stt --all-of-it")]);
        let config = json!({"stt": {"provider": "local_command"}});
        let message = resolve_stt_err(home.path(), &config, &shell_env, &transport).await;
        assert!(message.contains("HERMES_LOCAL_STT_COMMAND"), "{message}");
        assert!(transport.captured().is_empty());

        // A shell scalar command argv is refused as not an argv list.
        let config = json!({"stt": {"provider": "badshell", "providers": {"badshell": {
            "type": "command",
            "command": format!("{script_text} {{input_path}}")
        }}}});
        let message = resolve_stt_err(home.path(), &config, &groq, &transport).await;
        assert!(message.contains("argv"), "{message}");
        assert!(transport.captured().is_empty());

        // A named command cannot shadow a built-in: providers.groq is
        // ignored and implicit selection still lands on cloud Groq.
        let config = json!({"stt": {"providers": {"groq": {
            "type": "command",
            "command": [script_text, "{input_path}", "{output_path}"]
        }}}});
        let resolved = resolve_stt_ok(home.path(), &config, &groq, &transport).await;
        assert_eq!(resolved.provider.name(), "groq");
        assert!(resolved.prep.cloud);
        assert!(transport.captured().is_empty(), "no HTTP at resolve time");

        // With nothing local configured or installed, the public
        // resolver reports no ready local engine.
        let none = resolve_local_stt(home.path(), &json!({}), Some(&groq)).unwrap();
        assert!(none.is_none(), "nothing local is ready");
    }

    /// Plan 07 S18b: in the default (native-off) build a Whisper model
    /// file under `cache/whisper` alone never makes `local` ready —
    /// the native engine needs the `local-stt` feature. Nothing is
    /// downloaded or installed either way.
    #[cfg(not(feature = "local-stt"))]
    #[test]
    fn whisper_model_without_feature_is_not_ready() {
        let home = tempdir();
        write(
            &home.path().join("cache/whisper/ggml-base.bin"),
            b"not a real model",
        );
        let resolved = resolve_local_stt(home.path(), &json!({}), Some(&profile(&[]))).unwrap();
        assert!(
            resolved.is_none(),
            "native-off build never resolves Whisper"
        );
    }

    /// Fake `piper` binary: records argv to `capture` and writes a WAV
    /// fixture to the `--output_file` target.
    #[cfg(unix)]
    fn fake_piper(home: &Path, capture: &Path) -> std::path::PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let binary = home.join("fake-piper");
        let body = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > {}\n\
             while [ $# -gt 0 ]; do if [ \"$1\" = --output_file ]; then \
             printf 'RIFFxxxxWAVEfixture' > \"$2\"; fi; shift; done\n",
            capture.display()
        );
        write(&binary, body.as_bytes());
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755)).unwrap();
        binary
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn piper_resolver_requests_wav_and_keeps_speaker() {
        let home = tempdir();
        // An installed local voice under the profile cache, with its
        // adjacent JSON config.
        let model = home.path().join("cache/piper/en_US-lessac-medium.onnx");
        write(&model, b"fake-onnx");
        let voice_json = model.with_extension("json");
        write(&voice_json, b"{}");
        let capture = home.path().join("piper-argv.txt");
        let binary = fake_piper(home.path(), &capture);

        let config = json!({"tts": {"provider": "piper", "piper": {
            "binary": binary.to_string_lossy(),
            "speaker_id": 4
        }}});
        let transport = Arc::new(CatalogTransport::answering(vec![]));
        let resolved = resolve_ok(home.path(), &config, &profile(&[]), &transport).await;
        assert_eq!(resolved.provider.name(), "piper");
        assert_eq!(resolved.preferred_format.as_deref(), Some("wav"));
        assert!(!resolved.wants_native_opus);
        assert!(transport.captured().is_empty(), "piper makes no HTTP call");

        let mut req = TtsRequest::new("hello piper");
        req.format = "wav".to_owned();
        let out = resolved.provider.synthesize(&req).await.unwrap();
        assert_eq!(out.format, "wav");
        assert!(!out.audio.is_empty());
        let argv = std::fs::read_to_string(&capture).unwrap();
        let lines: Vec<&str> = argv.lines().collect();
        let has_pair = |flag: &str, value: String| {
            lines
                .windows(2)
                .any(|pair| pair[0] == flag && pair[1] == value.as_str())
        };
        assert!(
            has_pair("--model", model.to_string_lossy().into_owned()),
            "{argv}"
        );
        assert!(
            has_pair("--config", voice_json.to_string_lossy().into_owned()),
            "{argv}"
        );
        assert!(has_pair("--speaker", "4".to_owned()), "{argv}");

        // Without an explicit speaker the resolver keeps the default 0.
        let config = json!({"tts": {"provider": "piper", "piper": {
            "binary": binary.to_string_lossy()
        }}});
        let resolved = resolve_ok(home.path(), &config, &profile(&[]), &transport).await;
        resolved.provider.synthesize(&req).await.unwrap();
        let argv = std::fs::read_to_string(&capture).unwrap();
        assert!(argv.contains("--speaker\n0\n"), "{argv}");

        // A voice with no installed model is a named error: the voice
        // name and the local-install requirement, never a download.
        let empty_home = tempdir();
        let missing = json!({"tts": {"provider": "piper", "piper": {
            "voice": "en_US-absent-medium"
        }}});
        let message = resolve_err(empty_home.path(), &missing, &profile(&[]), &transport).await;
        assert!(message.contains("en_US-absent-medium"), "{message}");
        assert!(message.contains("install"), "{message}");
    }
}
