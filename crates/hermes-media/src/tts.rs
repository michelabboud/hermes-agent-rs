//! Text-to-speech providers: HTTP (OpenAI-shaped `/audio/speech`) and the
//! Piper local sidecar.
//!
//! Python semantics carried over: valid output formats are
//! mp3/wav/ogg/opus/flac; per-call speed is clamped to 0.25..=4.0 rather
//! than rejected; empty text is an error. Piper runs as a fixed-argv
//! `Command` with text on stdin (never argv, never shell); a missing piper
//! binary is [`MediaError::SidecarMissing`]. Piper emits WAV only.

use crate::error::{MediaError, Result};
use crate::ffmpeg::validate_argv_path;
use crate::speech_command::{SpeechCommandRunner, SystemSpeechCommandRunner};
use crate::transport::{
    HttpBody, HttpRequest, HttpResponse, HttpTransport, auth_header, join_url, validate_base_url,
};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// Python `VALID_OUTPUT_FORMATS`.
pub const VALID_FORMATS: [&str; 5] = ["mp3", "wav", "ogg", "opus", "flac"];
/// Python default output format.
pub const DEFAULT_FORMAT: &str = "mp3";
/// Speed clamp bounds (Python per-call clamp).
pub const MIN_SPEED: f32 = 0.25;
/// Speed clamp upper bound.
pub const MAX_SPEED: f32 = 4.0;
/// Per-response body cap for HTTP synthesis (16 MiB, plan Interfaces).
pub const MAX_TTS_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
/// Per-request timeout for HTTP synthesis attempts (plan Interfaces).
pub const TTS_REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
/// Wire `response_format` for `ogg`/`opus` requests.
pub const OPUS_WIRE_FORMAT: &str = "opus";
/// Wire `response_format` for the single Opus-rejection retry.
pub const OPUS_RETRY_FORMAT: &str = "mp3";
/// Default `tts.piper.binary` (plan 07 S17).
pub const DEFAULT_PIPER_BINARY: &str = "piper";
/// Default `tts.piper.voice` (plan 07 S17).
pub const DEFAULT_PIPER_VOICE: &str = "en_US-lessac-medium";

/// Clamp a requested speed multiplier into 0.25..=4.0; NaN maps to 1.0.
pub fn clamp_speed(speed: f32) -> f32 {
    if speed.is_nan() {
        1.0
    } else {
        speed.clamp(MIN_SPEED, MAX_SPEED)
    }
}

/// Validate/normalize an output format (case-insensitive).
pub fn normalize_format(format: &str) -> Result<String> {
    let f = format.trim().to_ascii_lowercase();
    if VALID_FORMATS.contains(&f.as_str()) {
        Ok(f)
    } else {
        Err(MediaError::InvalidArgument(format!(
            "invalid TTS format {format:?}; valid: {}",
            VALID_FORMATS.join("/")
        )))
    }
}

/// TTS synthesis request. `speed: None` sends no speed field.
#[derive(Debug, Clone)]
pub struct TtsRequest {
    /// Text to speak (non-empty after trim; sent verbatim).
    pub text: String,
    /// Voice id; falls back to the client's default voice.
    pub voice: Option<String>,
    /// Model id; falls back to the client's default model.
    pub model: Option<String>,
    /// Rate multiplier; clamped to 0.25..=4.0 on the wire.
    pub speed: Option<f32>,
    /// Output format; default mp3.
    pub format: String,
    /// Optional synthesis instructions (OpenAI-family only; HTTP client
    /// sends it only when nonblank).
    pub instructions: Option<String>,
}

impl TtsRequest {
    /// New request with default format.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            voice: None,
            model: None,
            speed: None,
            format: DEFAULT_FORMAT.to_string(),
            instructions: None,
        }
    }
}

/// Successful synthesis: encoded audio bytes (container per request format).
#[derive(Debug, Clone, PartialEq)]
pub struct TtsResult {
    /// Audio bytes.
    pub audio: Vec<u8>,
    /// Normalized format of `audio`.
    pub format: String,
    /// Provider name.
    pub provider: String,
    /// Model used (empty for Piper).
    pub model: String,
}

/// TTS provider trait (Python `TTSProvider.synthesize`).
#[async_trait::async_trait]
pub trait TtsProvider: Send + Sync {
    /// Stable provider name.
    fn name(&self) -> &str;
    /// Default voice id, if any.
    fn default_voice(&self) -> Option<&str> {
        None
    }
    /// Synthesize speech for `req`.
    async fn synthesize(&self, req: &TtsRequest) -> Result<TtsResult>;
}

fn check_text(text: &str) -> Result<()> {
    if text.trim().is_empty() {
        return Err(MediaError::InvalidArgument("TTS text is empty".into()));
    }
    Ok(())
}

/// HTTP TTS client (OpenAI-shaped POST `/audio/speech` -> audio bytes).
pub struct HttpTtsClient {
    name: String,
    base_url: String,
    api_key: Option<String>,
    default_model: String,
    default_voice: Option<String>,
    transport: std::sync::Arc<dyn HttpTransport>,
    language: Option<String>,
    consent_attestation: Option<String>,
}

impl HttpTtsClient {
    /// Construct (validates name + base URL eagerly).
    pub fn new(
        name: impl Into<String>,
        base_url: &str,
        api_key: Option<String>,
        default_model: impl Into<String>,
        default_voice: Option<String>,
        transport: std::sync::Arc<dyn HttpTransport>,
    ) -> Result<Self> {
        let name = name.into();
        crate::error::validate_provider_name(&name)?;
        Ok(Self {
            name,
            base_url: validate_base_url(base_url)?,
            api_key,
            default_model: default_model.into(),
            default_voice,
            transport,
            language: None,
            consent_attestation: None,
        })
    }

    /// Attach the optional OpenAI-compatible extra fields (Python
    /// `_openai_extra_body`): `language` is sent as `lang_code` and
    /// `consent_attestation` verbatim, each only when nonblank.
    pub fn with_openai_options(
        mut self,
        language: Option<String>,
        consent_attestation: Option<String>,
    ) -> Self {
        self.language = language;
        self.consent_attestation = consent_attestation;
        self
    }

    /// Wire `response_format` for a normalized requested format:
    /// `ogg` and `opus` both go on the wire as `opus`.
    fn wire_format(requested: &str) -> String {
        match requested {
            "ogg" | "opus" => OPUS_WIRE_FORMAT.to_string(),
            other => other.to_string(),
        }
    }

    /// Build the JSON body for one request at an explicit wire format
    /// (pure; tested via [`Self::build_body`]).
    fn build_body_for_wire(
        &self,
        req: &TtsRequest,
        wire_format: &str,
    ) -> Result<(serde_json::Value, String)> {
        check_text(&req.text)?;
        let model = req
            .model
            .clone()
            .unwrap_or_else(|| self.default_model.clone());
        if model.trim().is_empty() {
            return Err(MediaError::InvalidArgument("TTS model is empty".into()));
        }
        let voice = req.voice.clone().or_else(|| self.default_voice.clone());
        let mut body = serde_json::json!({
            "model": model,
            "input": req.text,
            "response_format": wire_format,
        });
        if let Some(v) = voice {
            body["voice"] = serde_json::Value::String(v);
        }
        if let Some(s) = req.speed {
            let clamped = clamp_speed(s);
            if clamped != 1.0 {
                body["speed"] = serde_json::json!(f64::from(clamped));
            }
        }
        if let Some(instructions) = nonblank(&req.instructions) {
            body["instructions"] = serde_json::Value::String(instructions.to_string());
        }
        if let Some(language) = nonblank(&self.language) {
            body["lang_code"] = serde_json::Value::String(language.to_string());
        }
        if let Some(consent) = nonblank(&self.consent_attestation) {
            body["consent_attestation"] = serde_json::Value::String(consent.to_string());
        }
        Ok((body, model))
    }

    /// Build the JSON body for one request (pure; tested directly).
    /// The returned format is the wire `response_format` (so an `ogg`
    /// request reports `opus` here; [`TtsProvider::synthesize`] maps a
    /// successful Opus response back to the requested format).
    pub fn build_body(&self, req: &TtsRequest) -> Result<(serde_json::Value, String, String)> {
        check_text(&req.text)?;
        let requested = normalize_format(&req.format)?;
        let wire = Self::wire_format(&requested);
        let (body, model) = self.build_body_for_wire(req, &wire)?;
        Ok((body, model, wire))
    }

    /// POST one speech body with Bearer auth and a fresh idempotency
    /// key, under the response cap and per-request timeout.
    async fn post_speech(&self, body: serde_json::Value) -> Result<HttpResponse> {
        let mut headers = auth_header(&self.api_key);
        headers.push((
            "x-idempotency-key".to_string(),
            uuid::Uuid::new_v4().to_string(),
        ));
        let http_req = HttpRequest {
            method: "POST".into(),
            url: join_url(&self.base_url, "/audio/speech"),
            headers,
            body: HttpBody::Json(body),
        };
        tokio::time::timeout(
            TTS_REQUEST_TIMEOUT,
            self.transport
                .execute_limited(&http_req, MAX_TTS_RESPONSE_BYTES),
        )
        .await
        .map_err(|_| MediaError::Transport {
            provider: self.name.clone(),
            detail: format!("timed out after {}s", TTS_REQUEST_TIMEOUT.as_secs()),
        })?
    }

    /// Turn a successful response into a result, rejecting empty audio.
    fn audio_result(
        &self,
        resp: HttpResponse,
        result_format: &str,
        model: &str,
    ) -> Result<TtsResult> {
        resp.require_success(&self.name)?;
        if resp.body.is_empty() {
            return Err(MediaError::invalid_response(&self.name, "empty audio body"));
        }
        Ok(TtsResult {
            audio: resp.body,
            format: result_format.to_string(),
            provider: self.name.clone(),
            model: model.to_string(),
        })
    }
}

/// The value when present and nonblank after trimming (sent verbatim).
fn nonblank(value: &Option<String>) -> Option<&str> {
    value.as_deref().filter(|v| !v.trim().is_empty())
}

/// True only for a 400/422 Opus rejection that explicitly names
/// `response_format` (Python `_is_response_format_rejection`). The
/// vendor body is used only for this classification, never in errors.
fn is_opus_response_format_rejection(resp: &HttpResponse, wire_format: &str) -> bool {
    wire_format == OPUS_WIRE_FORMAT
        && matches!(resp.status, 400 | 422)
        && String::from_utf8_lossy(&resp.body).contains("response_format")
}

#[async_trait::async_trait]
impl TtsProvider for HttpTtsClient {
    fn name(&self) -> &str {
        &self.name
    }
    fn default_voice(&self) -> Option<&str> {
        self.default_voice.as_deref()
    }
    async fn synthesize(&self, req: &TtsRequest) -> Result<TtsResult> {
        let (body, model, wire_format) = self.build_body(req)?;
        let requested_format = normalize_format(&req.format)?;
        let resp = self.post_speech(body.clone()).await?;
        if is_opus_response_format_rejection(&resp, &wire_format) {
            // Backend rejected Opus outright: retry exactly once as MP3
            // (fresh idempotency key inside post_speech) and report the
            // actual MP3 result format.
            let mut retry_body = body;
            retry_body["response_format"] =
                serde_json::Value::String(OPUS_RETRY_FORMAT.to_string());
            let retry_resp = self.post_speech(retry_body).await?;
            return self.audio_result(retry_resp, OPUS_RETRY_FORMAT, &model);
        }
        // Opus wire bytes map back to the requested container format
        // (ogg stays ogg); every other wire format is the result format.
        let result_format = if wire_format == OPUS_WIRE_FORMAT {
            requested_format.as_str()
        } else {
            wire_format.as_str()
        };
        self.audio_result(resp, result_format, &model)
    }
}

/// Piper local TTS sidecar. Fixed argv:
/// `piper --model <model_path> [--config <config>] [--speaker <id>]
/// [--length-scale <n>] [--noise-scale <n>] [--noise-w-scale <n>]
/// [--sentence-silence <n>] --output_file <output>`
/// with the text written to stdin, executed through the S16 bounded
/// speech-command runner (plan 07 S17). Piper writes WAV; other
/// requested formats are rejected (the caller converts via ffmpeg).
pub struct PiperTts {
    name: String,
    binary: PathBuf,
    model_path: PathBuf,
    config_path: Option<PathBuf>,
    speaker_id: Option<i64>,
    length_scale: Option<f32>,
    noise_scale: Option<f32>,
    noise_w_scale: Option<f32>,
    sentence_silence: Option<f32>,
    timeout: Duration,
    runner: Arc<dyn SpeechCommandRunner>,
}

impl PiperTts {
    /// Construct with explicit binary + model paths (both validated).
    pub fn new(
        name: impl Into<String>,
        binary: impl AsRef<Path>,
        model_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let name = name.into();
        crate::error::validate_provider_name(&name)?;
        validate_argv_path(binary.as_ref(), "piper binary")?;
        validate_argv_path(model_path.as_ref(), "piper model")?;
        Ok(Self {
            name,
            binary: binary.as_ref().to_path_buf(),
            model_path: model_path.as_ref().to_path_buf(),
            config_path: None,
            speaker_id: None,
            length_scale: None,
            noise_scale: None,
            noise_w_scale: None,
            sentence_silence: None,
            timeout: Duration::from_secs(120),
            runner: Arc::new(SystemSpeechCommandRunner),
        })
    }

    /// Optional piper voice-config JSON path (`--config`).
    pub fn with_config(mut self, config: impl AsRef<Path>) -> Result<Self> {
        validate_argv_path(config.as_ref(), "piper config")?;
        self.config_path = Some(config.as_ref().to_path_buf());
        Ok(self)
    }

    /// Optional speaker id (`--speaker`). Mirrors Python: only a real
    /// integer is honoured; callers pass `None` for bad values.
    pub fn with_speaker_id(mut self, speaker_id: i64) -> Self {
        self.speaker_id = Some(speaker_id);
        self
    }

    /// Override the per-call timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Inject the process runner (tests; custom sidecar harnesses).
    pub fn with_runner(mut self, runner: Arc<dyn SpeechCommandRunner>) -> Self {
        self.runner = runner;
        self
    }

    /// Speech-rate knob (`--length-scale`); validated in [`Self::piper_args`].
    pub fn with_length_scale(mut self, length_scale: f32) -> Self {
        self.length_scale = Some(length_scale);
        self
    }

    /// Noise knob (`--noise-scale`); validated in [`Self::piper_args`].
    pub fn with_noise_scale(mut self, noise_scale: f32) -> Self {
        self.noise_scale = Some(noise_scale);
        self
    }

    /// Noise-width knob (`--noise-w-scale`); validated in [`Self::piper_args`].
    pub fn with_noise_w_scale(mut self, noise_w_scale: f32) -> Self {
        self.noise_w_scale = Some(noise_w_scale);
        self
    }

    /// Sentence-silence knob (`--sentence-silence`); validated in
    /// [`Self::piper_args`].
    pub fn with_sentence_silence(mut self, sentence_silence: f32) -> Self {
        self.sentence_silence = Some(sentence_silence);
        self
    }

    /// Configured speaker id, when one was set.
    pub fn speaker_id(&self) -> Option<i64> {
        self.speaker_id
    }

    /// Resolved ONNX model path.
    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    /// Configured voice-config JSON path, when one was set.
    pub fn config_path(&self) -> Option<&Path> {
        self.config_path.as_deref()
    }

    /// Fixed argv for one synthesis into `output_path` (pure).
    pub fn piper_args(&self, output_path: &Path) -> Result<Vec<String>> {
        validate_argv_path(output_path, "piper output")?;
        let mut args = vec![
            "--model".to_string(),
            self.model_path.to_string_lossy().into_owned(),
        ];
        if let Some(c) = &self.config_path {
            args.push("--config".into());
            args.push(c.to_string_lossy().into_owned());
        }
        if let Some(id) = self.speaker_id {
            args.push("--speaker".into());
            args.push(id.to_string());
        }
        for (flag, knob) in [
            ("--length-scale", self.length_scale),
            ("--noise-scale", self.noise_scale),
            ("--noise-w-scale", self.noise_w_scale),
            ("--sentence-silence", self.sentence_silence),
        ] {
            if let Some(value) = knob {
                if !value.is_finite() || value < 0.0 {
                    return Err(MediaError::InvalidArgument(format!(
                        "piper knob {flag} must be a finite non-negative number"
                    )));
                }
                args.push(flag.into());
                args.push(value.to_string());
            }
        }
        args.push("--output_file".into());
        args.push(output_path.to_string_lossy().into_owned());
        Ok(args)
    }
}

#[async_trait::async_trait]
impl TtsProvider for PiperTts {
    fn name(&self) -> &str {
        &self.name
    }

    async fn synthesize(&self, req: &TtsRequest) -> Result<TtsResult> {
        check_text(&req.text)?;
        let format = normalize_format(&req.format)?;
        if format != "wav" {
            return Err(MediaError::Unsupported(format!(
                "piper sidecar emits WAV only, not {format} (convert via ffmpeg)"
            )));
        }
        // Output goes to a private temp file owned by this call; bytes
        // are read back under the response cap and the file removed.
        // Text travels on stdin. Execution runs through the S16 bounded
        // runner: direct argv, cleared environment, discarded stderr.
        let dir = tempfile::tempdir().map_err(|e| MediaError::Io(format!("piper tempdir: {e}")))?;
        let output = dir.path().join("piper-output.wav");
        let args: Vec<OsString> = self
            .piper_args(&output)?
            .into_iter()
            .map(OsString::from)
            .collect();
        let outcome = self
            .runner
            .run(
                &self.binary,
                &args,
                Some(req.text.as_bytes()),
                dir.path(),
                self.timeout,
                &[],
            )
            .await?;
        if !outcome.success {
            return Err(MediaError::SidecarFailed {
                program: self.binary.to_string_lossy().into_owned(),
                detail: format!("exit {:?}", outcome.exit_code),
            });
        }
        let meta = match tokio::fs::symlink_metadata(&output).await {
            Ok(meta) if meta.file_type().is_file() => meta,
            _ => {
                return Err(MediaError::invalid_response(
                    &self.name,
                    "piper produced no audio",
                ));
            }
        };
        if meta.len() == 0 {
            return Err(MediaError::invalid_response(
                &self.name,
                "piper produced no audio",
            ));
        }
        if meta.len() > MAX_TTS_RESPONSE_BYTES as u64 {
            return Err(MediaError::SidecarFailed {
                program: self.binary.to_string_lossy().into_owned(),
                detail: format!("piper output exceeded {MAX_TTS_RESPONSE_BYTES} bytes"),
            });
        }
        use tokio::io::AsyncReadExt;
        let file = tokio::fs::File::open(&output)
            .await
            .map_err(|e| MediaError::Io(format!("piper output read: {}", e.kind())))?;
        let mut audio = Vec::new();
        file.take(MAX_TTS_RESPONSE_BYTES as u64 + 1)
            .read_to_end(&mut audio)
            .await
            .map_err(|e| MediaError::Io(format!("piper output read: {}", e.kind())))?;
        if audio.is_empty() {
            return Err(MediaError::invalid_response(
                &self.name,
                "piper produced no audio",
            ));
        }
        if audio.len() > MAX_TTS_RESPONSE_BYTES {
            return Err(MediaError::SidecarFailed {
                program: self.binary.to_string_lossy().into_owned(),
                detail: format!("piper output exceeded {MAX_TTS_RESPONSE_BYTES} bytes"),
            });
        }
        Ok(TtsResult {
            audio,
            format: "wav".into(),
            provider: self.name.clone(),
            model: self.model_path.to_string_lossy().into_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::fake::FakeTransport;

    #[test]
    fn speed_and_format_rules() {
        assert_eq!(clamp_speed(1.0), 1.0);
        assert_eq!(clamp_speed(0.1), MIN_SPEED);
        assert_eq!(clamp_speed(99.0), MAX_SPEED);
        assert_eq!(clamp_speed(f32::NAN), 1.0);
        assert_eq!(normalize_format("MP3").unwrap(), "mp3");
        assert!(normalize_format("aac").is_err());
        assert!(normalize_format("").is_err());
    }

    #[tokio::test]
    async fn http_tts_builds_and_returns_bytes() {
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            b"ID3fake".to_vec(),
        )]));
        let client = HttpTtsClient::new(
            "tts-http",
            "https://api.example.test/v1",
            None,
            "tts-1",
            Some("alloy".into()),
            fake.clone(),
        )
        .unwrap();
        let mut req = TtsRequest::new("hello world");
        req.speed = Some(99.0); // clamped to 4.0 on the wire
        let out = client.synthesize(&req).await.unwrap();
        assert_eq!(out.audio, b"ID3fake");
        assert_eq!(out.format, "mp3");
        let captured = fake.captured();
        assert_eq!(captured[0].url, "https://api.example.test/v1/audio/speech");
        match &captured[0].body {
            HttpBody::Json(v) => {
                assert_eq!(v["input"], "hello world");
                assert_eq!(v["voice"], "alloy");
                assert_eq!(v["speed"], 4.0);
                assert_eq!(v["response_format"], "mp3");
            }
            other => panic!("expected JSON, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn http_tts_rejects_bad_input_before_transport() {
        let fake = std::sync::Arc::new(FakeTransport::new(vec![]));
        let client = HttpTtsClient::new("t", "https://h", None, "m", None, fake.clone()).unwrap();
        assert!(client.synthesize(&TtsRequest::new("  ")).await.is_err());
        let mut bad = TtsRequest::new("hi");
        bad.format = "aac".into();
        assert!(client.synthesize(&bad).await.is_err());
        assert!(fake.captured().is_empty());
        // Empty audio body from provider is an error, not success.
        let fake2 = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            vec![],
        )]));
        let client2 = HttpTtsClient::new("t", "https://h", None, "m", None, fake2).unwrap();
        assert!(matches!(
            client2.synthesize(&TtsRequest::new("hi")).await,
            Err(MediaError::InvalidResponse { .. })
        ));
    }

    fn header_value<'a>(req: &'a HttpRequest, name: &str) -> Option<&'a str> {
        req.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    #[tokio::test]
    async fn openai_speech_omits_defaults_and_maps_ogg() {
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            b"OggSfake".to_vec(),
        )]));
        let client = HttpTtsClient::new(
            "openai",
            "https://api.openai.com/v1",
            Some("test-key".into()),
            "gpt-4o-mini-tts",
            Some("alloy".into()),
            fake.clone(),
        )
        .unwrap();
        let mut req = TtsRequest::new("hello world");
        req.format = "ogg".into();
        req.speed = Some(1.0);
        req.instructions = Some("slowly".into());
        let out = client.synthesize(&req).await.unwrap();
        assert_eq!(out.audio, b"OggSfake");
        assert_eq!(out.format, "ogg");
        assert_eq!(out.provider, "openai");
        assert_eq!(out.model, "gpt-4o-mini-tts");
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "POST");
        assert_eq!(captured[0].url, "https://api.openai.com/v1/audio/speech");
        assert_eq!(
            header_value(&captured[0], "authorization"),
            Some("Bearer test-key")
        );
        let idem = header_value(&captured[0], "x-idempotency-key").expect("idempotency key");
        assert!(!idem.trim().is_empty());
        match &captured[0].body {
            HttpBody::Json(v) => {
                assert_eq!(v["model"], "gpt-4o-mini-tts");
                assert_eq!(v["input"], "hello world");
                assert_eq!(v["voice"], "alloy");
                assert_eq!(v["response_format"], "opus");
                assert_eq!(v["instructions"], "slowly");
                assert!(
                    v.get("speed").is_none(),
                    "default speed must be omitted: {v}"
                );
            }
            other => panic!("expected JSON, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn openai_speech_retries_only_explicit_opus_rejection() {
        // 400 explicitly rejecting response_format for opus -> one mp3 retry.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::bytes_response(
                400,
                br#"{"error":{"message":"response_format opus is not supported"}}"#.to_vec(),
            ),
            FakeTransport::bytes_response(200, b"ID3fake".to_vec()),
        ]));
        let client = HttpTtsClient::new(
            "openai",
            "https://api.openai.com/v1",
            Some("test-key".into()),
            "gpt-4o-mini-tts",
            Some("alloy".into()),
            fake.clone(),
        )
        .unwrap();
        let mut req = TtsRequest::new("hello world");
        req.format = "ogg".into();
        let out = client.synthesize(&req).await.unwrap();
        assert_eq!(out.audio, b"ID3fake");
        assert_eq!(out.format, "mp3");
        let captured = fake.captured();
        assert_eq!(captured.len(), 2);
        let first_key = header_value(&captured[0], "x-idempotency-key").unwrap();
        let second_key = header_value(&captured[1], "x-idempotency-key").unwrap();
        assert!(!first_key.is_empty() && !second_key.is_empty());
        assert_ne!(
            first_key, second_key,
            "retry must carry a fresh idempotency key"
        );
        match (&captured[0].body, &captured[1].body) {
            (HttpBody::Json(a), HttpBody::Json(b)) => {
                assert_eq!(a["response_format"], "opus");
                assert_eq!(b["response_format"], "mp3");
            }
            other => panic!("expected JSON bodies, got {other:?}"),
        }

        // 401 mentioning response_format -> no retry, typed HttpStatus.
        let fake401 = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::bytes_response(
                401,
                br#"{"error":{"message":"bad key for response_format"}}"#.to_vec(),
            ),
            FakeTransport::bytes_response(200, b"ID3fake".to_vec()),
        ]));
        let client401 = HttpTtsClient::new(
            "openai",
            "https://api.openai.com/v1",
            Some("test-key".into()),
            "gpt-4o-mini-tts",
            Some("alloy".into()),
            fake401.clone(),
        )
        .unwrap();
        let err = client401.synthesize(&req).await.unwrap_err();
        assert!(
            matches!(err, MediaError::HttpStatus { status: 401, .. }),
            "expected HttpStatus 401, got {err:?}"
        );
        assert_eq!(fake401.captured().len(), 1, "401 must not be retried");

        // 400 without a response_format rejection -> no retry.
        let fake400 = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::bytes_response(400, br#"{"error":{"message":"bad input"}}"#.to_vec()),
            FakeTransport::bytes_response(200, b"ID3fake".to_vec()),
        ]));
        let client400 = HttpTtsClient::new(
            "openai",
            "https://api.openai.com/v1",
            Some("test-key".into()),
            "gpt-4o-mini-tts",
            Some("alloy".into()),
            fake400.clone(),
        )
        .unwrap();
        let err = client400.synthesize(&req).await.unwrap_err();
        assert!(
            matches!(err, MediaError::HttpStatus { status: 400, .. }),
            "expected HttpStatus 400, got {err:?}"
        );
        assert_eq!(
            fake400.captured().len(),
            1,
            "unrelated 400 must not be retried"
        );
    }

    #[test]
    fn piper_args_fixed_and_injection_safe() {
        let piper = PiperTts::new("piper", "piper", "/models/en.onnx")
            .unwrap()
            .with_config("/models/en.json")
            .unwrap()
            .with_speaker_id(2);
        let args = piper.piper_args(Path::new("/tmp/out.wav")).unwrap();
        assert_eq!(
            args,
            vec![
                "--model",
                "/models/en.onnx",
                "--config",
                "/models/en.json",
                "--speaker",
                "2",
                "--output_file",
                "/tmp/out.wav"
            ]
        );
        // Injection attempts in the output path are refused.
        assert!(piper.piper_args(Path::new("-o.wav")).is_err());
        assert!(PiperTts::new("piper", "-evil", "/m.onnx").is_err());
    }

    #[tokio::test]
    async fn piper_missing_binary_is_typed_and_mp3_unsupported() {
        let piper =
            PiperTts::new("piper", "piper-definitely-missing-xyz", "/models/en.onnx").unwrap();
        let mut req = TtsRequest::new("hi");
        req.format = "wav".into();
        match piper.synthesize(&req).await {
            Err(MediaError::SidecarMissing { program }) => assert!(program.contains("piper")),
            other => panic!("expected SidecarMissing, got {other:?}"),
        }
        // MP3 through piper is unsupported (WAV-only sidecar), checked first.
        match piper.synthesize(&TtsRequest::new("hi")).await {
            Err(MediaError::Unsupported(_)) => {}
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }
}
