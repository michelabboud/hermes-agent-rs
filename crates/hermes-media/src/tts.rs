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
use crate::transport::{
    HttpBody, HttpRequest, HttpTransport, auth_header, join_url, validate_base_url,
};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

/// Python `VALID_OUTPUT_FORMATS`.
pub const VALID_FORMATS: [&str; 5] = ["mp3", "wav", "ogg", "opus", "flac"];
/// Python default output format.
pub const DEFAULT_FORMAT: &str = "mp3";
/// Speed clamp bounds (Python per-call clamp).
pub const MIN_SPEED: f32 = 0.25;
/// Speed clamp upper bound.
pub const MAX_SPEED: f32 = 4.0;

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
        })
    }

    /// Build the JSON body for one request (pure; tested directly).
    pub fn build_body(&self, req: &TtsRequest) -> Result<(serde_json::Value, String, String)> {
        check_text(&req.text)?;
        let format = normalize_format(&req.format)?;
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
            "response_format": format,
        });
        if let Some(v) = voice {
            body["voice"] = serde_json::Value::String(v);
        }
        if let Some(s) = req.speed {
            body["speed"] = serde_json::json!(f64::from(clamp_speed(s)));
        }
        Ok((body, model, format))
    }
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
        let (body, model, format) = self.build_body(req)?;
        let http_req = HttpRequest {
            method: "POST".into(),
            url: join_url(&self.base_url, "/audio/speech"),
            headers: auth_header(&self.api_key),
            body: HttpBody::Json(body),
        };
        let resp = self.transport.execute(&http_req).await?;
        resp.require_success(&self.name)?;
        if resp.body.is_empty() {
            return Err(MediaError::invalid_response(&self.name, "empty audio body"));
        }
        Ok(TtsResult {
            audio: resp.body,
            format,
            provider: self.name.clone(),
            model,
        })
    }
}

/// Piper local TTS sidecar. Fixed argv:
/// `piper --model <model_path> [--config <config>] [--speaker <id>] --output_file <output>`
/// with the text written to stdin. Piper writes WAV; other requested
/// formats are rejected (the caller converts via ffmpeg if needed).
pub struct PiperTts {
    name: String,
    binary: PathBuf,
    model_path: PathBuf,
    config_path: Option<PathBuf>,
    speaker_id: Option<i64>,
    timeout: Duration,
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
            timeout: Duration::from_secs(120),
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
        // Output goes to a caller-configless temp file owned by this call;
        // bytes are read back and the file removed. Text travels on stdin.
        let dir = tempfile::tempdir().map_err(|e| MediaError::Io(format!("piper tempdir: {e}")))?;
        let output = dir.path().join("piper-output.wav");
        let args = self.piper_args(&output)?;
        let program = self.binary.to_string_lossy().into_owned();
        let mut cmd = tokio::process::Command::new(&self.binary);
        cmd.args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                MediaError::SidecarMissing {
                    program: program.clone(),
                }
            } else {
                MediaError::SidecarFailed {
                    program: program.clone(),
                    detail: format!("spawn: {e}"),
                }
            }
        })?;
        if let Some(mut stdin) = child.stdin.take() {
            use tokio::io::AsyncWriteExt as _;
            stdin
                .write_all(req.text.as_bytes())
                .await
                .map_err(|e| MediaError::SidecarFailed {
                    program: program.clone(),
                    detail: format!("stdin: {e}"),
                })?;
        }
        let output_obj = tokio::time::timeout(self.timeout, child.wait_with_output())
            .await
            .map_err(|_| MediaError::SidecarFailed {
                program: program.clone(),
                detail: format!("timed out after {:?}", self.timeout),
            })
            .and_then(|r| {
                r.map_err(|e| MediaError::SidecarFailed {
                    program: program.clone(),
                    detail: format!("wait: {e}"),
                })
            })?;
        if !output_obj.status.success() {
            let stderr: String = String::from_utf8_lossy(&output_obj.stderr)
                .chars()
                .take(500)
                .collect();
            return Err(MediaError::SidecarFailed {
                program,
                detail: format!("exit {:?}: {}", output_obj.status.code(), stderr.trim()),
            });
        }
        let audio = tokio::fs::read(&output)
            .await
            .map_err(|e| MediaError::Io(format!("piper output read: {e}")))?;
        if audio.is_empty() {
            return Err(MediaError::invalid_response(
                &self.name,
                "piper produced no audio",
            ));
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
