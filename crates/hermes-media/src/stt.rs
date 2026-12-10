//! Speech-to-text providers: HTTP multipart transcription and the local
//! whisper seam.
//!
//! HTTP shape mirrors the Python cloud backends: multipart POST to
//! `/audio/transcriptions` with `file`, `model`, and optional
//! `language`/`prompt` fields (the format flag is dropped entirely when
//! no language is given, per the Python xAI note). Responses are
//! `{text}`-shaped; structured error payloads raise a typed error instead
//! of leaking into a transcript.
//!
//! [`LocalStt`] is the offline seam. Its whisper-rs implementation lives
//! behind the `local-stt` feature (native build risk isolated there) and
//! always resamples input to 16 kHz mono f32 first.

use crate::audio::{STT_SAMPLE_RATE, downmix_to_mono, i16_to_f32, resample_linear_f32};
use crate::error::{MediaError, Result};
use crate::transport::{
    HttpBody, HttpRequest, HttpTransport, MultipartPart, auth_header, join_url, validate_base_url,
};

/// Transcription options shared by HTTP and local paths.
#[derive(Debug, Clone, Default)]
pub struct SttOptions {
    /// Model id hint; falls back to the provider default.
    pub model: Option<String>,
    /// BCP-47 language hint.
    pub language: Option<String>,
    /// Vocabulary prompt hint (whisper-family prompt; provider may cap it).
    pub prompt: Option<String>,
}

/// One audio input for HTTP transcription: bytes in memory (the caller
/// owns file reading + confinement, mirroring Python's validated path).
#[derive(Debug, Clone)]
pub struct AudioUpload {
    /// Audio bytes (non-empty).
    pub data: Vec<u8>,
    /// File name sent in the multipart part (basename only; sanitised).
    pub filename: String,
    /// MIME type of the audio.
    pub content_type: String,
}

impl AudioUpload {
    /// New upload; an empty filename defaults to `audio.wav`.
    pub fn new(
        data: Vec<u8>,
        filename: impl Into<String>,
        content_type: impl Into<String>,
    ) -> Result<Self> {
        if data.is_empty() {
            return Err(MediaError::InvalidArgument("audio upload is empty".into()));
        }
        let raw = filename.into();
        // Basename only: strip any directory components the caller left in.
        let base = raw.rsplit(['/', '\\']).next().unwrap_or("").trim();
        if base.contains(char::is_control) {
            return Err(MediaError::InvalidArgument(
                "audio filename has control characters".into(),
            ));
        }
        Ok(Self {
            data,
            filename: if base.is_empty() {
                "audio.wav".into()
            } else {
                base.to_string()
            },
            content_type: content_type.into(),
        })
    }
}

/// Successful transcription.
#[derive(Debug, Clone, PartialEq)]
pub struct Transcript {
    /// Recognised text (trimmed).
    pub text: String,
    /// Language reported by the provider, if any.
    pub language: Option<String>,
    /// Provider name.
    pub provider: String,
    /// Model used (empty when the provider does not report one).
    pub model: String,
}

/// File-based STT provider trait (Python `TranscriptionProvider.transcribe`).
#[async_trait::async_trait]
pub trait SttProvider: Send + Sync {
    /// Stable provider name.
    fn name(&self) -> &str;
    /// Transcribe one in-memory audio upload.
    async fn transcribe(&self, audio: &AudioUpload, opts: &SttOptions) -> Result<Transcript>;
}

/// Offline local STT seam: mono-or-multichannel i16 PCM in, text out.
/// Implementations must not panic on empty/short input.
pub trait LocalStt: Send + Sync {
    /// Stable provider name.
    fn name(&self) -> &str;
    /// Transcribe interleaved i16 PCM at `sample_rate`.
    fn transcribe_pcm16(
        &self,
        samples: &[i16],
        channels: usize,
        sample_rate: u32,
        opts: &SttOptions,
    ) -> Result<Transcript>;
}

/// Canonicalise PCM to 16 kHz mono f32 for local engines (whisper input).
pub fn pcm16_to_whisper_f32(
    samples: &[i16],
    channels: usize,
    sample_rate: u32,
) -> Result<Vec<f32>> {
    if samples.is_empty() {
        return Err(MediaError::InvalidArgument("no audio samples".into()));
    }
    let mono = downmix_to_mono(samples, channels)?;
    let f32_mono: Vec<f32> = mono.iter().map(|&s| i16_to_f32(s)).collect();
    resample_linear_f32(&f32_mono, sample_rate, STT_SAMPLE_RATE)
}

/// HTTP STT client (multipart `/audio/transcriptions`).
pub struct HttpSttClient {
    name: String,
    base_url: String,
    api_key: Option<String>,
    default_model: String,
    transport: std::sync::Arc<dyn HttpTransport>,
}

impl HttpSttClient {
    /// Construct (validates name + base URL eagerly).
    pub fn new(
        name: impl Into<String>,
        base_url: &str,
        api_key: Option<String>,
        default_model: impl Into<String>,
        transport: std::sync::Arc<dyn HttpTransport>,
    ) -> Result<Self> {
        let name = name.into();
        crate::error::validate_provider_name(&name)?;
        Ok(Self {
            name,
            base_url: validate_base_url(base_url)?,
            api_key,
            default_model: default_model.into(),
            transport,
        })
    }

    /// Multipart parts for one transcription (pure).
    pub fn build_parts(&self, audio: &AudioUpload, opts: &SttOptions) -> Vec<MultipartPart> {
        let model = opts
            .model
            .clone()
            .unwrap_or_else(|| self.default_model.clone());
        let mut parts = vec![
            MultipartPart::file(
                "file",
                audio.filename.clone(),
                audio.content_type.clone(),
                audio.data.clone(),
            ),
            MultipartPart::field("model", model),
        ];
        // Python xAI note: drop optional flags entirely when unset rather
        // than sending empty values a strict provider would reject.
        if let Some(lang) = &opts.language
            && !lang.trim().is_empty()
        {
            parts.push(MultipartPart::field("language", lang.clone()));
        }
        if let Some(prompt) = &opts.prompt
            && !prompt.trim().is_empty()
        {
            parts.push(MultipartPart::field("prompt", prompt.clone()));
        }
        parts
    }

    /// Parse a `{text, language?}` response; error-shaped payloads are errors.
    pub fn parse_response(&self, body: &[u8], model: &str) -> Result<Transcript> {
        let v: serde_json::Value = serde_json::from_slice(body)
            .map_err(|e| MediaError::invalid_response(&self.name, format!("not JSON: {e}")))?;
        if let Some(err) = v.get("error") {
            let detail = err
                .get("message")
                .and_then(|m| m.as_str())
                .unwrap_or("provider error envelope");
            return Err(MediaError::invalid_response(&self.name, detail.to_string()));
        }
        let text = v
            .get("text")
            .and_then(|t| t.as_str())
            .ok_or_else(|| MediaError::invalid_response(&self.name, "missing text"))?
            .trim()
            .to_string();
        Ok(Transcript {
            text,
            language: v
                .get("language")
                .and_then(|l| l.as_str())
                .map(str::to_string),
            provider: self.name.clone(),
            model: model.to_string(),
        })
    }
}

#[async_trait::async_trait]
impl SttProvider for HttpSttClient {
    fn name(&self) -> &str {
        &self.name
    }

    async fn transcribe(&self, audio: &AudioUpload, opts: &SttOptions) -> Result<Transcript> {
        if audio.data.is_empty() {
            return Err(MediaError::InvalidArgument("audio upload is empty".into()));
        }
        let model = opts
            .model
            .clone()
            .unwrap_or_else(|| self.default_model.clone());
        let http_req = HttpRequest {
            method: "POST".into(),
            url: join_url(&self.base_url, "/audio/transcriptions"),
            headers: auth_header(&self.api_key),
            body: HttpBody::Multipart(self.build_parts(audio, opts)),
        };
        let resp = self.transport.execute(&http_req).await?;
        resp.require_success(&self.name)?;
        self.parse_response(&resp.body, &model)
    }
}

/// whisper-rs local backend (feature `local-stt`).
///
/// Risk note: whisper-rs 0.16 builds whisper.cpp C++ via whisper-rs-sys;
/// hosts without a C++ toolchain or cmake-free build support can fail to
/// compile. That is exactly why it is default-off: the default build and
/// its tests never invoke it. With the feature on, a missing model file
/// is a typed `InvalidArgument`, and an empty PCM buffer is rejected
/// before any native call (whisper.cpp segfaults on empty input).
#[cfg(feature = "local-stt")]
pub struct WhisperLocalStt {
    name: String,
    model_path: std::path::PathBuf,
}

#[cfg(feature = "local-stt")]
impl WhisperLocalStt {
    /// Construct with an explicit GGML model path (existence checked lazily
    /// at first use so construction stays cheap and infallible-ish).
    pub fn new(name: impl Into<String>, model_path: impl AsRef<std::path::Path>) -> Result<Self> {
        let name = name.into();
        crate::error::validate_provider_name(&name)?;
        Ok(Self {
            name,
            model_path: model_path.as_ref().to_path_buf(),
        })
    }

    fn load_context(&self) -> Result<whisper_rs::WhisperContext> {
        if !self.model_path.is_file() {
            return Err(MediaError::InvalidArgument(format!(
                "whisper model file not found: {}",
                self.model_path.display()
            )));
        }
        let params = whisper_rs::WhisperContextParameters::new();
        whisper_rs::WhisperContext::new_with_params(&self.model_path, params)
            .map_err(|e| MediaError::InvalidArgument(format!("whisper model load failed: {e}")))
    }
}

#[cfg(feature = "local-stt")]
impl LocalStt for WhisperLocalStt {
    fn name(&self) -> &str {
        &self.name
    }

    fn transcribe_pcm16(
        &self,
        samples: &[i16],
        channels: usize,
        sample_rate: u32,
        opts: &SttOptions,
    ) -> Result<Transcript> {
        let pcm = pcm16_to_whisper_f32(samples, channels, sample_rate)?;
        let ctx = self.load_context()?;
        let mut state = ctx
            .create_state()
            .map_err(|e| MediaError::InvalidArgument(format!("whisper state: {e}")))?;
        let mut params =
            whisper_rs::FullParams::new(whisper_rs::SamplingStrategy::Greedy { best_of: 1 });
        if let Some(lang) = &opts.language
            && !lang.trim().is_empty()
        {
            params.set_language(Some(lang.trim()));
        }
        if let Some(prompt) = &opts.prompt
            && !prompt.trim().is_empty()
        {
            params.set_initial_prompt(prompt.trim());
        }
        state
            .full(params, &pcm)
            .map_err(|e| MediaError::InvalidArgument(format!("whisper decode: {e}")))?;
        let n = state.full_n_segments();
        let mut text = String::new();
        for i in 0..n {
            if let Some(seg) = state.get_segment(i)
                && let Ok(s) = seg.to_str_lossy()
            {
                text.push_str(&s);
            }
        }
        Ok(Transcript {
            text: text.trim().to_string(),
            language: opts.language.clone(),
            provider: self.name.clone(),
            model: opts.model.clone().unwrap_or_default(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::fake::FakeTransport;

    fn upload() -> AudioUpload {
        AudioUpload::new(b"fake-audio".to_vec(), "clip.ogg", "audio/ogg").unwrap()
    }

    #[test]
    fn upload_sanitises_filename() {
        let a = AudioUpload::new(b"x".to_vec(), "/etc/passwd.wav", "audio/wav").unwrap();
        assert_eq!(a.filename, "passwd.wav");
        let b = AudioUpload::new(b"x".to_vec(), "", "audio/wav").unwrap();
        assert_eq!(b.filename, "audio.wav");
        assert!(AudioUpload::new(vec![], "a.wav", "audio/wav").is_err());
        assert!(AudioUpload::new(b"x".to_vec(), "a\nb.wav", "audio/wav").is_err());
    }

    #[test]
    fn pcm_canonicalisation() {
        // 48k stereo -> 16k mono f32: frame means decimated, /32768 scaled.
        let mut s = Vec::new();
        for i in 0..6i16 {
            s.push(i * 3276);
            s.push(i * 3276);
        }
        let f = pcm16_to_whisper_f32(&s, 2, 48_000).unwrap();
        assert_eq!(f.len(), 2);
        assert!((f[0] - 0.0).abs() < 1e-6);
        assert!((f[1] - 3.0 * 3276.0 / 32768.0).abs() < 1e-6, "f={f:?}");
        assert!(pcm16_to_whisper_f32(&[], 1, 16_000).is_err());
        assert!(pcm16_to_whisper_f32(&[1, 2, 3], 2, 16_000).is_err());
    }

    #[tokio::test]
    async fn http_stt_multipart_and_parse() {
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"text":"  hello there  ","language":"en"}),
        )]));
        let client = HttpSttClient::new(
            "stt-http",
            "https://api.example.test/v1",
            None,
            "whisper-1",
            fake.clone(),
        )
        .unwrap();
        let opts = SttOptions {
            model: None,
            language: Some("en".into()),
            prompt: None,
        };
        let out = client.transcribe(&upload(), &opts).await.unwrap();
        assert_eq!(out.text, "hello there");
        assert_eq!(out.language.as_deref(), Some("en"));
        assert_eq!(out.model, "whisper-1");
        let captured = fake.captured();
        assert_eq!(
            captured[0].url,
            "https://api.example.test/v1/audio/transcriptions"
        );
        match &captured[0].body {
            HttpBody::Multipart(parts) => {
                assert_eq!(parts.len(), 3); // file + model + language (no prompt, no format)
                assert_eq!(parts[0].filename.as_deref(), Some("clip.ogg"));
                assert_eq!(String::from_utf8_lossy(&parts[1].data), "whisper-1");
                assert_eq!(String::from_utf8_lossy(&parts[2].data), "en");
            }
            other => panic!("expected multipart, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn http_stt_error_shapes_never_become_transcripts() {
        for (status, body) in [
            (200u16, br#"{"error":{"message":"bad audio"}}"#.to_vec()),
            (200, br#"{"nope":1}"#.to_vec()),
            (200, b"not json".to_vec()),
            (401, br#"{"error":{"message":"unauthorized"}}"#.to_vec()),
        ] {
            let fake =
                std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
                    status, body,
                )]));
            let client = HttpSttClient::new("s", "https://h", None, "m", fake).unwrap();
            let r = client.transcribe(&upload(), &SttOptions::default()).await;
            assert!(r.is_err(), "status={status} got {r:?}");
        }
    }

    #[cfg(feature = "local-stt")]
    #[test]
    fn whisper_missing_model_is_typed_not_panic() {
        let local = WhisperLocalStt::new("local", "/definitely/missing/ggml-tiny.bin").unwrap();
        let r = local.transcribe_pcm16(&[0i16; 1600], 1, 16_000, &SttOptions::default());
        assert!(
            matches!(r, Err(MediaError::InvalidArgument(_))),
            "got {r:?}"
        );
        // Empty PCM rejected before any native call.
        assert!(
            local
                .transcribe_pcm16(&[], 1, 16_000, &SttOptions::default())
                .is_err()
        );
    }
}
