//! `text_to_speech` tool: speak text through the configured TTS
//! provider and publish delivery-ready audio files (plan 07 S12).
//!
//! Reconstruction note: the Python references this task names
//! (`tools/tts_tool.py::TTS_SCHEMA` / `_tts_schema_overrides` /
//! `text_to_speech_tool` / `_find_voices`) are not present in this
//! repository, so the schema field names, types and handler
//! behaviour are ported from the plan text and the landed Rust seams
//! (`speech_text` cleanup/chunking, `speech_artifact` publication,
//! `hermes_media::tts_delivery` staging/packing). The provider is
//! never selectable through tool arguments: the registering layer
//! resolves it into [`TtsToolConfig`].

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;

use hermes_contracts::{ContractsResult, ToolSpec};
use hermes_media::ffmpeg::Ffmpeg;
use hermes_media::tts::{TtsProvider, TtsRequest, clamp_speed, normalize_format};
use hermes_media::tts_delivery::{
    delivery_profile, pack_speech_audio, sniff_audio, stage_speech_audio,
};
use serde_json::{Map, Value, json};

use crate::registry::{HermesToolRegistry, ToolHandler, handler_fn};
use crate::speech_artifact::{artifact_media_tag, publish_speech_audio, speech_output_base};
use crate::speech_text::{prepare_spoken_text, split_tts_text, tts_text_limit};

/// Maximum raw `text` input size (256 KiB of UTF-8).
const MAX_INPUT_BYTES: usize = 256 * 1024;
/// Maximum synthesized chunks per call.
const MAX_CHUNKS: usize = 64;
/// Platforms that receive voice-note (Ogg Opus) delivery.
const VOICE_PLATFORMS: [&str; 4] = ["telegram", "matrix", "whatsapp", "signal"];
/// Most speech attachments one chat turn may pend in its outbox.
pub const MAX_SPEECH_ATTACHMENTS_PER_TURN: usize = 64;
/// Most speech bytes one chat turn may pend in its outbox (64 MiB).
pub const MAX_SPEECH_BYTES_PER_TURN: usize = 64 * 1024 * 1024;

/// One synthesized speech file exported to a chat turn's typed
/// outbox (plan 07 S14a). `path` and `name` come from the verified
/// published artifacts of this invocation, never from result text
/// or tool arguments; `bytes` are the published file's bytes,
/// captured from the verified owned scratch before publication;
/// `voice` is true only for verified Ogg Opus audio.
pub struct SpeechAttachment {
    /// Published file basename.
    pub name: String,
    /// Published file path under the profile audio root.
    pub path: PathBuf,
    /// Published file bytes.
    pub bytes: Vec<u8>,
    /// Verified Ogg Opus voice audio.
    pub voice: bool,
}

/// Destination for one turn's speech attachments. The registering
/// layer binds it per turn; returning `Err` rejects the invoking
/// `text_to_speech` call and reverts its just-created artifacts.
pub type SpeechSink = Arc<dyn Fn(Vec<SpeechAttachment>) -> Result<(), String> + Send + Sync>;

/// Future returned by the [`TtsToolConfig::resolve`] callback.
pub type TtsResolveFuture = Pin<Box<dyn Future<Output = Result<TtsEngine, String>> + Send>>;

/// One synthesis engine resolved for the active profile by the
/// registering layer (stage-2 `turn_factory::speech` adapts its
/// `ResolvedTts` into this shape; crates stay cycle-free). Mirrors
/// `ResolvedTts` fields, plus `preferred_format` for WAV-only or
/// command clients (`None` for every HTTP engine).
pub struct TtsEngine {
    /// The configured vendor's client; carries only that vendor's route.
    pub provider: Arc<dyn TtsProvider>,
    /// Default per-call speed when the caller gives none.
    pub speed: Option<f32>,
    /// The vendor can return Opus itself (native voice delivery).
    pub wants_native_opus: bool,
    /// The engine may attempt voice-note delivery where supported.
    pub voice_opt_in: bool,
    /// Characters the engine adds around the spoken text (the Gemini
    /// persona header), subtracted from the chunking cap.
    pub prompt_overhead: usize,
    /// Container a WAV-only or command engine must be asked for on the
    /// wire; `None` for HTTP engines (the caller picks the format).
    pub preferred_format: Option<String>,
}

impl TtsEngine {
    /// The speed one request should carry: the caller's override when
    /// given, else the resolved default.
    pub fn request_speed(&self, override_speed: Option<f32>) -> Option<f32> {
        override_speed.or(self.speed)
    }
}

/// Resolved `text_to_speech` configuration: the profile audio root,
/// the platform delivery context, the `tts` config section, and the
/// lazy engine resolver. No env/config reads happen here; keys never
/// appear in this crate.
#[derive(Clone)]
pub struct TtsToolConfig {
    /// Active profile `cache/audio` directory confining all writes.
    pub audio_root: PathBuf,
    /// Delivery platform (`telegram`, `matrix`, `cli`, ...).
    pub platform: String,
    /// The `tts` config section (caps, delivery profiles).
    pub tts: Value,
    /// Whether the configured provider is ElevenLabs (schema and
    /// `voice_id` override gate).
    pub elevenlabs: bool,
    /// Lazily resolve the synthesis engine; called only after all
    /// local argument/path validation passes.
    pub resolve: Arc<dyn Fn() -> TtsResolveFuture + Send + Sync>,
    /// ElevenLabs `find_voices` search callback; `None` unless the
    /// configured provider is ElevenLabs.
    pub find_voices: Option<ToolHandler>,
    /// Per-turn typed speech destination (plan 07 S14a); `None` on
    /// composed configs without a chat destination, where
    /// synthesized files are only handed back as paths.
    pub speech_sink: Option<SpeechSink>,
}

/// Tool schema for `text_to_speech`. The standard schema requires
/// `text`; the ElevenLabs schema requires nothing and additionally
/// advertises `find_voices` (the S03b object schema) and `voice_id`.
pub fn text_to_speech_spec(elevenlabs: bool, root: &Path) -> ToolSpec {
    let mut properties = Map::new();
    properties.insert(
        "text".into(),
        json!({
            "type": "string",
            "description": "The text to convert to speech."
        }),
    );
    properties.insert(
        "output_path".into(),
        json!({
            "type": "string",
            "description": format!(
                "Optional output filename under the active profile audio cache ({}). \
                 Defaults to a generated name there.",
                root.display()
            )
        }),
    );
    properties.insert(
        "speed".into(),
        json!({
            "type": "number",
            "minimum": 0.25,
            "maximum": 4.0,
            "description": "Optional speech speed multiplier (0.25 to 4.0)."
        }),
    );
    properties.insert(
        "instructions".into(),
        json!({
            "type": "string",
            "description": "Optional synthesis instructions for providers that accept them."
        }),
    );
    properties.insert(
        "format".into(),
        json!({
            "type": "string",
            "enum": ["mp3", "wav", "ogg", "opus", "flac"],
            "description": "Optional output audio format; defaults to MP3 (Ogg on voice-note platforms)."
        }),
    );
    if elevenlabs {
        properties.insert(
            "voice_id".into(),
            json!({
                "type": "string",
                "description": "Optional ElevenLabs voice id override (8-64 ASCII alphanumeric characters)."
            }),
        );
        properties.insert(
            "find_voices".into(),
            hermes_media::elevenlabs_voices::find_voices_schema(),
        );
    }
    ToolSpec {
        name: "text_to_speech".to_string(),
        description: format!(
            "Convert text to speech with the configured provider. \
             Audio is saved under the active profile audio cache ({}) \
             and the result lists the saved file paths.",
            root.display()
        ),
        parameters: json!({
            "type": "object",
            "properties": Value::Object(properties),
            "required": if elevenlabs { json!([]) } else { json!(["text"]) }
        }),
    }
}

/// Build the `text_to_speech` handler.
pub fn text_to_speech_handler(cfg: TtsToolConfig) -> ToolHandler {
    handler_fn(move |args: Value| {
        let cfg = cfg.clone();
        async move { Ok(text_to_speech_payload(&cfg, &args).await) }
    })
}

/// `{"success": false, "error": message}` error payload.
fn tts_error(message: impl Into<String>) -> Value {
    json!({"success": false, "error": message.into()})
}

/// Remove exactly `files` (this invocation's just-published
/// artifacts), then return `message` with any removal failure
/// appended, never swallowed. Mirrors the S11c publish rollback.
fn rollback_artifacts(files: &[PathBuf], message: String) -> String {
    let mut notes = Vec::new();
    for path in files {
        match std::fs::remove_file(path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => notes.push(format!(
                "could not remove {} ({})",
                path.display(),
                e.kind()
            )),
        }
    }
    if notes.is_empty() {
        message
    } else {
        format!("{message}; {}", notes.join("; "))
    }
}

/// One `text_to_speech` invocation: validate locally (search gate,
/// text, cleanup, size, output path, voice override) before
/// resolving the engine, then synthesize sequentially, stage, pack
/// and publish. The synthesis scratch is a private tempdir under the
/// audio root whose drop cleans up partial failures.
async fn text_to_speech_payload(cfg: &TtsToolConfig, args: &Value) -> Value {
    if let Some(find) = args.get("find_voices") {
        if !find.is_object() {
            return tts_error("find_voices arguments must be a JSON object");
        }
        let Some(callback) = &cfg.find_voices else {
            return tts_error("find_voices needs tts.provider: elevenlabs");
        };
        return match callback(find.clone()).await {
            Ok(payload) | Err(payload) => payload,
        };
    }

    let raw = args.get("text").and_then(Value::as_str).unwrap_or("");
    if raw.trim().is_empty() {
        return tts_error("Text is required");
    }
    if raw.len() > MAX_INPUT_BYTES {
        return tts_error("TTS text exceeds the tool limit");
    }
    let cleaned = prepare_spoken_text(raw);
    if cleaned.is_empty() {
        return tts_error("Text is empty after TTS cleanup");
    }

    let explicit_format: Option<String> = match args.get("format") {
        None | Some(Value::Null) => None,
        Some(Value::String(value)) if value.trim().is_empty() => None,
        Some(Value::String(value)) => match normalize_format(value) {
            Ok(format) => Some(format),
            Err(_) => return tts_error("invalid TTS output format"),
        },
        Some(_) => return tts_error("invalid TTS output format"),
    };

    // Output path validated before resolving the engine or any I/O.
    let requested_path = args.get("output_path").and_then(Value::as_str);
    let provisional_ext = explicit_format.as_deref().unwrap_or("mp3");
    let base = match speech_output_base(&cfg.audio_root, requested_path, provisional_ext) {
        Ok(base) => base,
        Err(error) => return tts_error(error),
    };

    // ElevenLabs-only voice override; ignored for other providers.
    // Refused values are never echoed in the error.
    let voice_override: Option<String> = if cfg.elevenlabs {
        match args.get("voice_id") {
            None | Some(Value::Null) => None,
            Some(Value::String(value)) => {
                let trimmed = value.trim();
                let valid = (8..=64).contains(&trimmed.len())
                    && trimmed.bytes().all(|b| b.is_ascii_alphanumeric());
                if !valid {
                    return tts_error(
                        "invalid ElevenLabs voice id: must be 8-64 ASCII alphanumeric characters",
                    );
                }
                Some(trimmed.to_string())
            }
            Some(_) => {
                return tts_error(
                    "invalid ElevenLabs voice id: must be 8-64 ASCII alphanumeric characters",
                );
            }
        }
    } else {
        None
    };

    let engine = match (cfg.resolve)().await {
        Ok(engine) => engine,
        Err(error) => return tts_error(error),
    };

    let cap = tts_text_limit(engine.provider.name(), &cfg.tts);
    let effective_cap = cap.saturating_sub(engine.prompt_overhead).max(1);
    let chunks = split_tts_text(&cleaned, effective_cap);
    if chunks.is_empty() {
        return tts_error("Text is empty after TTS cleanup");
    }
    if chunks.len() > MAX_CHUNKS {
        return tts_error("TTS text exceeds the tool limit");
    }

    let platform = cfg.platform.trim().to_ascii_lowercase();
    let want_voice = engine.voice_opt_in
        && engine.wants_native_opus
        && VOICE_PLATFORMS.contains(&platform.as_str());
    let wire_format = if want_voice {
        "ogg".to_string()
    } else if let Some(preferred) = &engine.preferred_format {
        preferred.clone()
    } else {
        explicit_format.clone().unwrap_or_else(|| "mp3".to_string())
    };
    let stage_format = if want_voice {
        "ogg".to_string()
    } else {
        explicit_format.clone().unwrap_or_else(|| "mp3".to_string())
    };

    let explicit_speed = args
        .get("speed")
        .and_then(Value::as_f64)
        .filter(|speed| speed.is_finite())
        .map(|speed| clamp_speed(speed as f32));
    let speed = engine.request_speed(explicit_speed);
    let instructions = args
        .get("instructions")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .map(str::to_string);

    if let Err(error) = std::fs::create_dir_all(&cfg.audio_root) {
        return tts_error(format!(
            "create speech audio dir {}: {}",
            cfg.audio_root.display(),
            error.kind()
        ));
    }
    let scratch = match tempfile::Builder::new()
        .prefix("tts-scratch-")
        .tempdir_in(&cfg.audio_root)
    {
        Ok(scratch) => scratch,
        Err(error) => {
            return tts_error(format!(
                "create speech scratch dir {}: {}",
                cfg.audio_root.display(),
                error.kind()
            ));
        }
    };

    let ffmpeg = Ffmpeg::default();
    let mut staged = Vec::with_capacity(chunks.len());
    for chunk in &chunks {
        let request = TtsRequest {
            text: chunk.clone(),
            voice: voice_override.clone(),
            model: None,
            speed,
            format: wire_format.clone(),
            instructions: instructions.clone(),
        };
        let result = match engine.provider.synthesize(&request).await {
            Ok(result) => result,
            Err(error) => return tts_error(error.to_string()),
        };
        match stage_speech_audio(scratch.path(), result, want_voice, &stage_format, &ffmpeg).await {
            Ok(staged_audio) => staged.push(staged_audio),
            Err(error) => return tts_error(error.to_string()),
        }
    }

    let profile = delivery_profile(&cfg.platform, &cfg.tts);
    let (packed, combined) =
        match pack_speech_audio(scratch.path(), staged, &profile, &ffmpeg).await {
            Ok(packed) => packed,
            Err(error) => return tts_error(error.to_string()),
        };
    // Capture attachment bytes from the verified owned scratch
    // before publication hands any path back. The sink is invoked
    // only after successful publication, with paths typed from the
    // published artifacts — never from JSON or result text.
    let mut captured: Vec<(Vec<u8>, bool)> = Vec::with_capacity(packed.len());
    if cfg.speech_sink.is_some() {
        for chunk in &packed {
            let meta = match std::fs::symlink_metadata(&chunk.path) {
                Ok(meta) => meta,
                Err(error) => {
                    return tts_error(format!(
                        "read staged speech audio {}: {}",
                        chunk.path.display(),
                        error.kind()
                    ));
                }
            };
            if meta.file_type().is_symlink() || !meta.is_file() {
                return tts_error(format!(
                    "staged speech audio {} is not a regular file",
                    chunk.path.display()
                ));
            }
            let bytes = match std::fs::read(&chunk.path) {
                Ok(bytes) => bytes,
                Err(error) => {
                    return tts_error(format!(
                        "read staged speech audio {}: {}",
                        chunk.path.display(),
                        error.kind()
                    ));
                }
            };
            let voice = chunk.voice && sniff_audio(&bytes).is_voice_opus();
            captured.push((bytes, voice));
        }
    }

    let artifacts = match publish_speech_audio(&base, packed) {
        Ok(artifacts) => artifacts,
        Err(error) => return tts_error(error),
    };

    if let Some(sink) = &cfg.speech_sink {
        if artifacts.files.len() != captured.len() {
            return tts_error(rollback_artifacts(
                &artifacts.files,
                "published speech artifacts do not match the captured attachments".to_string(),
            ));
        }
        let mut attachments: Vec<SpeechAttachment> = Vec::with_capacity(captured.len());
        for (path, (bytes, voice)) in artifacts.files.iter().zip(captured) {
            let Some(name) = path.file_name().map(|n| n.to_string_lossy().into_owned()) else {
                return tts_error(rollback_artifacts(
                    &artifacts.files,
                    "published speech artifact has no file name".to_string(),
                ));
            };
            attachments.push(SpeechAttachment {
                name,
                path: path.clone(),
                bytes,
                voice,
            });
        }
        // Per-batch bound here; the per-turn sink enforces the
        // cumulative pending bound across invocations.
        let batch_bytes = attachments
            .iter()
            .try_fold(0usize, |total, item| total.checked_add(item.bytes.len()));
        let over_limit = batch_bytes.is_none_or(|total| {
            attachments.len() > MAX_SPEECH_ATTACHMENTS_PER_TURN || total > MAX_SPEECH_BYTES_PER_TURN
        });
        if over_limit {
            return tts_error(rollback_artifacts(
                &artifacts.files,
                "speech attachments exceed the per-turn outbox limits".to_string(),
            ));
        }
        if let Err(error) = sink(attachments) {
            return tts_error(rollback_artifacts(&artifacts.files, error));
        }
    }

    let chunk_count = chunks.len();
    let delivery_file_count = artifacts.files.len();
    let combined_chunks = if combined {
        chunk_count - delivery_file_count
    } else {
        0
    };
    let media_tag = artifact_media_tag(&artifacts);
    json!({
        "success": true,
        "file_path": artifacts.files[0].display().to_string(),
        "file_paths": artifacts
            .files
            .iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>(),
        "media_tag": media_tag,
        "provider": engine.provider.name().to_string(),
        "voice_compatible": artifacts.voice_compatible,
        "chunk_count": chunk_count,
        "delivery_file_count": delivery_file_count,
        "combined_chunks": combined_chunks,
        "delivery_profile": {
            "platform": profile.platform,
            "max_file_bytes": profile.max_file_bytes,
            "target_file_bytes": profile.target_file_bytes,
        },
    })
}

impl HermesToolRegistry {
    /// Register `text_to_speech` over resolved `cfg` (sequential).
    pub fn register_text_to_speech(&self, cfg: TtsToolConfig) -> ContractsResult<()> {
        let spec = text_to_speech_spec(cfg.elevenlabs, &cfg.audio_root);
        self.register_with_handler(spec, text_to_speech_handler(cfg))
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use hermes_media::{TtsProvider, TtsRequest, TtsResult};
    use serde_json::json;

    use super::{
        TtsEngine, TtsResolveFuture, TtsToolConfig, text_to_speech_handler, text_to_speech_spec,
    };
    use crate::speech_text::{prepare_spoken_text, split_tts_text};

    /// Minimal RIFF/WAVE bytes the container sniffer accepts.
    fn fake_wav() -> Vec<u8> {
        let mut bytes = Vec::with_capacity(44);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&36u32.to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
        bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
        bytes.extend_from_slice(&8000u32.to_le_bytes());
        bytes.extend_from_slice(&16000u32.to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes
    }

    #[derive(Default)]
    struct FakeTts {
        requests: Arc<Mutex<Vec<TtsRequest>>>,
    }

    #[async_trait::async_trait]
    impl TtsProvider for FakeTts {
        fn name(&self) -> &str {
            "fake"
        }

        fn default_voice(&self) -> Option<&str> {
            Some("fake-voice")
        }

        async fn synthesize(&self, req: &TtsRequest) -> hermes_media::Result<TtsResult> {
            self.requests
                .lock()
                .expect("fake request log lock poisoned")
                .push(req.clone());
            Ok(TtsResult {
                audio: fake_wav(),
                format: "wav".to_string(),
                provider: "fake".to_string(),
                model: "fake-model".to_string(),
            })
        }
    }

    fn engine_for(fake: Arc<FakeTts>) -> TtsEngine {
        TtsEngine {
            provider: fake,
            speed: None,
            wants_native_opus: false,
            voice_opt_in: true,
            prompt_overhead: 0,
            preferred_format: None,
        }
    }

    #[test]
    fn speech_schema_varies_only_for_elevenlabs() {
        let root = Path::new("/tmp/profile/cache/audio");
        let standard = text_to_speech_spec(false, root);
        assert_eq!(standard.name, "text_to_speech");
        assert_eq!(standard.parameters["required"], json!(["text"]));
        let speed = &standard.parameters["properties"]["speed"];
        assert_eq!(speed["minimum"], json!(0.25));
        assert_eq!(speed["maximum"], json!(4.0));
        assert!(
            standard.parameters["properties"]
                .get("find_voices")
                .is_none(),
            "standard schema must not advertise find_voices: {standard:?}"
        );

        let elevenlabs = text_to_speech_spec(true, root);
        assert_eq!(elevenlabs.name, "text_to_speech");
        assert_eq!(elevenlabs.parameters["required"], json!([]));
        assert_eq!(
            elevenlabs.parameters["properties"]["find_voices"],
            hermes_media::elevenlabs_voices::find_voices_schema()
        );
        assert_eq!(
            elevenlabs.parameters["properties"]["voice_id"]["type"],
            json!("string")
        );
    }

    #[tokio::test]
    async fn speech_tool_dispatch_writes_audio_and_returns_paths() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("cache").join("audio");
        let fake = Arc::new(FakeTts::default());
        let requests = fake.requests.clone();
        let resolve = {
            let fake = fake.clone();
            Arc::new(move || -> TtsResolveFuture {
                let fake = fake.clone();
                Box::pin(async move { Ok(engine_for(fake)) })
            })
        };
        let cfg = TtsToolConfig {
            audio_root: root,
            platform: "cli".to_string(),
            tts: json!({"fake": {"max_text_length": 8}}),
            elevenlabs: false,
            resolve,
            find_voices: None,
            speech_sink: None,
        };
        let text = "One two. Three four five.";
        let handler = text_to_speech_handler(cfg);
        let out = handler(json!({"text": text}))
            .await
            .expect("handler payload");
        assert_eq!(out["success"], json!(true), "dispatch failed: {out}");

        let expected = split_tts_text(&prepare_spoken_text(text), 8);
        assert!(
            expected.len() >= 2,
            "script must split at cap 8: {expected:?}"
        );
        let recorded: Vec<String> = {
            let guard = requests.lock().expect("fake request log lock poisoned");
            guard.iter().map(|req| req.text.clone()).collect()
        };
        assert_eq!(recorded, expected, "requests must be ordered chunks");

        assert_eq!(out["provider"], json!("fake"));
        assert_eq!(out["chunk_count"], json!(expected.len()));
        let file_paths = out["file_paths"]
            .as_array()
            .expect("file_paths array")
            .clone();
        assert!(
            !file_paths.is_empty(),
            "file_paths must be non-empty: {out}"
        );
        assert_eq!(out["file_path"], file_paths[0]);
        assert_eq!(
            out["delivery_file_count"],
            json!(file_paths.len()),
            "delivery_file_count must match file_paths: {out}"
        );
        let combined = out["combined_chunks"].as_u64().expect("combined_chunks");
        assert_eq!(
            combined as usize + file_paths.len(),
            expected.len(),
            "combined_chunks + delivery_file_count must equal chunk_count when combined: {out}"
        );
        let profile = &out["delivery_profile"];
        assert_eq!(profile["platform"], json!("cli"));
        assert_eq!(profile["max_file_bytes"], json!(10 * 1024 * 1024));
        let target = profile["target_file_bytes"].as_u64().expect("target");
        assert!(target > 0 && target <= 10 * 1024 * 1024, "target {target}");
        let media_tag = out["media_tag"].as_str().expect("media_tag");
        assert!(media_tag.contains("MEDIA:"), "media_tag: {media_tag}");
        for entry in &file_paths {
            let path = entry.as_str().expect("file path string");
            assert!(
                Path::new(path).is_file(),
                "returned path must exist as a file: {path}"
            );
            assert!(media_tag.contains(path), "media_tag must list {path}");
        }
    }

    #[tokio::test]
    async fn speech_tool_refuses_blank_and_search_without_elevenlabs() {
        let dir = tempfile::tempdir().expect("tempdir");
        let calls = Arc::new(AtomicUsize::new(0));
        let resolve = {
            let calls = calls.clone();
            Arc::new(move || -> TtsResolveFuture {
                calls.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move { Err("resolver must not be called".to_string()) })
            })
        };
        let cfg = TtsToolConfig {
            audio_root: dir.path().join("audio"),
            platform: "cli".to_string(),
            tts: json!({}),
            elevenlabs: false,
            resolve,
            find_voices: None,
            speech_sink: None,
        };
        let handler = text_to_speech_handler(cfg);

        let blank = handler(json!({"text": "   "}))
            .await
            .expect("handler payload");
        assert_eq!(blank["success"], json!(false), "{blank}");
        assert_eq!(blank["error"], json!("Text is required"), "{blank}");

        let cleaned_empty = handler(json!({"text": "<think>hidden</think>"}))
            .await
            .expect("handler payload");
        assert_eq!(cleaned_empty["success"], json!(false), "{cleaned_empty}");
        assert_eq!(
            cleaned_empty["error"],
            json!("Text is empty after TTS cleanup"),
            "{cleaned_empty}"
        );

        let search = handler(json!({"find_voices": {}}))
            .await
            .expect("handler payload");
        assert_eq!(search["success"], json!(false), "{search}");
        assert_eq!(
            search["error"],
            json!("find_voices needs tts.provider: elevenlabs"),
            "{search}"
        );

        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "resolver must never be called for refused calls"
        );
    }

    struct FailingTts;

    #[async_trait::async_trait]
    impl TtsProvider for FailingTts {
        fn name(&self) -> &str {
            "failing"
        }

        fn default_voice(&self) -> Option<&str> {
            Some("fake-voice")
        }

        async fn synthesize(&self, _req: &TtsRequest) -> hermes_media::Result<TtsResult> {
            Err(hermes_media::MediaError::InvalidArgument(
                "synthesis unavailable".into(),
            ))
        }
    }

    #[tokio::test]
    async fn speech_outbox_comes_only_from_successful_tool_result() {
        use hermes_contracts::{ToolCall, ToolRegistry as _};

        use super::{SpeechAttachment, SpeechSink};
        use crate::registry::HermesToolRegistry;

        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("cache").join("audio");
        let recorded: Arc<Mutex<Vec<SpeechAttachment>>> = Arc::new(Mutex::new(Vec::new()));
        let sink: SpeechSink = {
            let recorded = recorded.clone();
            Arc::new(move |items: Vec<SpeechAttachment>| {
                recorded
                    .lock()
                    .expect("speech sink log lock poisoned")
                    .extend(items);
                Ok(())
            })
        };
        let engine = |provider: Arc<dyn TtsProvider>| {
            Arc::new(move || -> TtsResolveFuture {
                let provider = provider.clone();
                Box::pin(async move {
                    Ok(TtsEngine {
                        provider,
                        speed: None,
                        wants_native_opus: false,
                        voice_opt_in: true,
                        prompt_overhead: 0,
                        preferred_format: None,
                    })
                })
            })
        };
        let cfg = |provider: Arc<dyn TtsProvider>, sink: Option<SpeechSink>| TtsToolConfig {
            audio_root: root.clone(),
            platform: "cli".to_string(),
            tts: json!({}),
            elevenlabs: false,
            resolve: engine(provider),
            find_voices: None,
            speech_sink: sink,
        };

        let fake: Arc<dyn TtsProvider> = Arc::new(FakeTts::default());
        let registry = HermesToolRegistry::new();
        registry
            .register_text_to_speech(cfg(fake.clone(), Some(sink.clone())))
            .expect("register text_to_speech");
        registry.register_file_read().expect("register file_read");

        // Successful synthesis exports exactly one typed item, whose
        // bytes are the published file's bytes.
        let unwrap_envelope =
            |value: serde_json::Value| value.get("content").cloned().unwrap_or(value);
        let out = unwrap_envelope(
            registry
                .dispatch(ToolCall {
                    name: "text_to_speech".to_string(),
                    arguments: json!({"text": "Hello outbox"}),
                })
                .await
                .expect("dispatch text_to_speech"),
        );
        assert_eq!(out["success"], json!(true), "dispatch failed: {out}");
        let published = Path::new(out["file_path"].as_str().expect("file_path")).to_path_buf();
        {
            let items = recorded.lock().expect("speech sink log lock poisoned");
            assert_eq!(items.len(), 1, "one successful synthesis exports one item");
            let item = &items[0];
            assert_eq!(item.path, published);
            assert_eq!(
                item.name,
                published
                    .file_name()
                    .expect("published basename")
                    .to_string_lossy()
                    .into_owned()
            );
            assert_eq!(
                item.bytes,
                std::fs::read(&published).expect("read published file"),
                "attachment bytes must be the published file's bytes"
            );
            assert!(!item.voice, "cli mp3 delivery is not voice audio");
        }

        // A file-tool result over the published path exports nothing:
        // only the text_to_speech handler owns the sink.
        let read_out = registry
            .dispatch(ToolCall {
                name: "read_file".to_string(),
                arguments: json!({"path": published.display().to_string()}),
            })
            .await
            .expect("dispatch read_file");
        let _ = read_out;
        assert_eq!(
            recorded
                .lock()
                .expect("speech sink log lock poisoned")
                .len(),
            1,
            "a file-tool result must not add a speech item"
        );

        // Failed synthesis exports nothing, even when the spoken text
        // carries a copied MEDIA tag naming the published file.
        let failing = text_to_speech_handler(cfg(Arc::new(FailingTts), Some(sink.clone())));
        let failed = failing(json!({
            "text": format!("Please read MEDIA:{} aloud", published.display())
        }))
        .await
        .expect("handler payload");
        assert_eq!(failed["success"], json!(false), "{failed}");
        assert_eq!(
            recorded
                .lock()
                .expect("speech sink log lock poisoned")
                .len(),
            1,
            "failed synthesis with a copied MEDIA tag must not add an item"
        );

        // A copied MEDIA tag inside otherwise successful speech adds
        // no item for the tagged path: the exported item is the newly
        // published synthesis, typed from owned artifacts only.
        let copied = root.join("copied.mp3");
        std::fs::create_dir_all(&root).expect("create audio root");
        std::fs::write(&copied, b"copied-bytes").expect("write copied file");
        let tagged = unwrap_envelope(
            registry
                .dispatch(ToolCall {
                    name: "text_to_speech".to_string(),
                    arguments: json!({
                        "text": format!("Say the words MEDIA:{} now please", copied.display())
                    }),
                })
                .await
                .expect("dispatch tagged text_to_speech"),
        );
        assert_eq!(tagged["success"], json!(true), "dispatch failed: {tagged}");
        {
            let items = recorded.lock().expect("speech sink log lock poisoned");
            assert_eq!(items.len(), 2, "second synthesis exports its own item");
            let item = &items[1];
            assert_ne!(item.path, copied, "the copied tag must not become an item");
            assert_ne!(item.bytes, b"copied-bytes".to_vec());
            assert_eq!(
                item.bytes,
                std::fs::read(&item.path).expect("read second published file")
            );
        }

        // A refusing sink rejects the invocation and reverts only the
        // artifacts this invocation just created.
        let refusing: SpeechSink =
            Arc::new(|_items: Vec<SpeechAttachment>| Err("speech outbox is closed".to_string()));
        let refused = text_to_speech_handler(cfg(fake, Some(refusing)));
        let refused_out = refused(json!({"text": "Hello refusal", "output_path": "memo.mp3"}))
            .await
            .expect("handler payload");
        assert_eq!(refused_out["success"], json!(false), "{refused_out}");
        let remaining_files = std::fs::read_dir(&root)
            .expect("read audio root")
            .filter_map(Result::ok)
            .filter(|entry| entry.path().is_file())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        assert!(
            remaining_files.iter().all(|name| !name.starts_with("memo")),
            "sink refusal must revert the just-created artifacts: {remaining_files:?}"
        );
        assert!(
            remaining_files.contains(&"copied.mp3".to_string()),
            "pre-existing files must survive a sink refusal: {remaining_files:?}"
        );
        assert_eq!(
            remaining_files.len(),
            3,
            "only the refused invocation's artifacts are reverted: {remaining_files:?}"
        );
    }
}
