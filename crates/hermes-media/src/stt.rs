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

use std::time::Duration;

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

/// OpenAI model catalog (Python `STT_MODEL_CATALOG["openai"]`).
const OPENAI_STT_MODELS: [&str; 4] = [
    "whisper-1",
    "gpt-4o-mini-transcribe",
    "gpt-4o-transcribe",
    "gpt-transcribe",
];
/// Groq model catalog (Python `STT_MODEL_CATALOG["groq"]`).
const GROQ_STT_MODELS: [&str; 2] = ["whisper-large-v3-turbo", "whisper-large-v3"];
/// Groq model shut down upstream (Python `RETIRED_GROQ_MODELS`); remapped on both dialects.
const RETIRED_GROQ_STT_MODELS: [&str; 1] = ["distil-whisper-large-v3-en"];
/// Native OpenAI default model (Python `DEFAULT_STT_MODEL`).
const OPENAI_DEFAULT_STT_MODEL: &str = "whisper-1";
/// Groq default model (Python `DEFAULT_GROQ_STT_MODEL`).
const GROQ_DEFAULT_STT_MODEL: &str = "whisper-large-v3-turbo";
/// Whisper-family prompt cap upstream: 224 tokens at ~4 chars/token, keeping the tail
/// (Python `command.py::_enforce_prompt_length_limit`).
const WHISPER_PROMPT_MAX_CHARS: usize = 896;
/// Largest dialect response body accepted (1 MiB), enforced during the read.
const MAX_OPENAI_STT_RESPONSE_BYTES: usize = 1024 * 1024;

/// OpenAI-compatible transcription dialect for [`HttpSttClient`].
///
/// Select with [`HttpSttClient::with_openai_dialect`]; plain
/// [`HttpSttClient::new`] clients keep the generic wire contract. The
/// model always comes from the client configuration (per-request
/// `model` option, else the constructor default): OpenAI and Groq
/// fall back to their catalog defaults when it is blank, while
/// DeepInfra passes the resolver-supplied catalog id through
/// unchanged (it has no static default).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenAiSttDialect {
    /// Native OpenAI `/audio/transcriptions`.
    OpenAi,
    /// Groq's OpenAI-compatible Whisper endpoint.
    Groq,
    /// DeepInfra's OpenAI-compatible endpoint (model passes through).
    DeepInfra,
}

/// Keep the last [`WHISPER_PROMPT_MAX_CHARS`] Unicode characters of `prompt`.
fn capped_prompt_tail(prompt: &str) -> String {
    let count = prompt.chars().count();
    if count <= WHISPER_PROMPT_MAX_CHARS {
        prompt.to_string()
    } else {
        prompt
            .chars()
            .skip(count - WHISPER_PROMPT_MAX_CHARS)
            .collect()
    }
}

/// HTTP STT client (multipart `/audio/transcriptions`).
pub struct HttpSttClient {
    name: String,
    base_url: String,
    api_key: Option<String>,
    default_model: String,
    transport: std::sync::Arc<dyn HttpTransport>,
    openai_dialect: Option<OpenAiSttDialect>,
    openai_timeout: Option<Duration>,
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
            openai_dialect: None,
            openai_timeout: None,
        })
    }

    /// Speak the OpenAI-compatible dialect for `dialect` (OpenAI, Groq,
    /// or DeepInfra) with a per-request `timeout`. Changes the wire
    /// shape: `response_format` is sent (always `text` for Groq and
    /// `whisper-1`, else `json`), `gpt-transcribe` takes `languages[]`
    /// instead of `language`, nonblank prompts are capped to their
    /// last 896 Unicode characters, foreign-catalog and retired model
    /// ids are remapped to the dialect default, and responses are
    /// read under a 1 MiB cap within `timeout`. Clients that never
    /// call this keep the generic wire contract exactly.
    pub fn with_openai_dialect(mut self, dialect: OpenAiSttDialect, timeout: Duration) -> Self {
        self.openai_dialect = Some(dialect);
        self.openai_timeout = Some(timeout);
        self
    }

    /// Resolved model id for the dialect, or `None` on a generic client.
    /// Blank configured models fall back to the dialect default
    /// (DeepInfra has none and resolves to empty, which
    /// [`SttProvider::transcribe`] refuses).
    fn openai_model(&self, opts: &SttOptions) -> Option<String> {
        let dialect = self.openai_dialect?;
        let raw = opts
            .model
            .clone()
            .unwrap_or_else(|| self.default_model.clone());
        let trimmed = raw.trim();
        let candidate = if trimmed.is_empty() {
            match dialect {
                OpenAiSttDialect::OpenAi => OPENAI_DEFAULT_STT_MODEL,
                OpenAiSttDialect::Groq => GROQ_DEFAULT_STT_MODEL,
                OpenAiSttDialect::DeepInfra => "",
            }
        } else {
            trimmed
        };
        let resolved = match dialect {
            // Groq cannot serve OpenAI-catalog or retired models.
            OpenAiSttDialect::Groq
                if OPENAI_STT_MODELS.contains(&candidate)
                    || RETIRED_GROQ_STT_MODELS.contains(&candidate) =>
            {
                GROQ_DEFAULT_STT_MODEL
            }
            // Native OpenAI cannot serve Groq-catalog or retired models.
            OpenAiSttDialect::OpenAi
                if GROQ_STT_MODELS.contains(&candidate)
                    || RETIRED_GROQ_STT_MODELS.contains(&candidate) =>
            {
                OPENAI_DEFAULT_STT_MODEL
            }
            _ => candidate,
        };
        Some(resolved.to_string())
    }

    /// Whether this dialect request asks for `response_format=text`:
    /// always for Groq, and for `whisper-1` on the other dialects.
    fn openai_text_format(&self, resolved_model: &str) -> bool {
        matches!(self.openai_dialect, Some(OpenAiSttDialect::Groq))
            || resolved_model == OPENAI_DEFAULT_STT_MODEL
    }

    fn transcript(&self, text: String, language: Option<String>, model: &str) -> Transcript {
        Transcript {
            text,
            language,
            provider: self.name.clone(),
            model: model.to_string(),
        }
    }

    /// Multipart parts for one transcription (pure).
    pub fn build_parts(&self, audio: &AudioUpload, opts: &SttOptions) -> Vec<MultipartPart> {
        if self.openai_dialect.is_some() {
            let model = self.openai_model(opts).unwrap_or_default();
            let mut parts = vec![
                MultipartPart::file(
                    "file",
                    audio.filename.clone(),
                    audio.content_type.clone(),
                    audio.data.clone(),
                ),
                MultipartPart::field("model", model.clone()),
                MultipartPart::field(
                    "response_format",
                    if self.openai_text_format(&model) {
                        "text"
                    } else {
                        "json"
                    },
                ),
            ];
            if let Some(lang) = &opts.language
                && !lang.trim().is_empty()
            {
                // gpt-transcribe rejects the legacy singular field; it
                // takes a `languages` list (brackets array format).
                if model == "gpt-transcribe" {
                    parts.push(MultipartPart::field("languages[]", lang.clone()));
                } else {
                    parts.push(MultipartPart::field("language", lang.clone()));
                }
            }
            if let Some(prompt) = &opts.prompt
                && !prompt.trim().is_empty()
            {
                parts.push(MultipartPart::field("prompt", capped_prompt_tail(prompt)));
            }
            return parts;
        }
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

    /// Parse a dialect response under the caller's 1 MiB cap. JSON
    /// objects carry `text` plus optional `language`; a bare JSON
    /// string is itself the transcript. Plain UTF-8 is accepted only
    /// when the request asked for `response_format=text`, and a
    /// JSON-shaped error is rejected even then — provider error
    /// detail never reaches the returned text or the error detail.
    fn parse_openai_response(
        &self,
        body: &[u8],
        model: &str,
        text_format: bool,
    ) -> Result<Transcript> {
        let rejected = |detail: &str| MediaError::invalid_response(&self.name, detail.to_string());
        match serde_json::from_slice::<serde_json::Value>(body) {
            Ok(serde_json::Value::String(text)) => {
                return Ok(self.transcript(text.trim().to_string(), None, model));
            }
            Ok(serde_json::Value::Object(object)) => {
                if let Some(text) = object.get("text").and_then(serde_json::Value::as_str) {
                    let language = object
                        .get("language")
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_string);
                    return Ok(self.transcript(text.trim().to_string(), language, model));
                }
                if object.get("error").is_some_and(|error| !error.is_null()) {
                    return Err(rejected("provider error envelope"));
                }
                return Err(rejected("missing text"));
            }
            Ok(_) => {
                if !text_format {
                    return Err(rejected("response is not a JSON object"));
                }
                // Other JSON scalars fall through to the plain-text read.
            }
            Err(_) => {
                if !text_format {
                    return Err(rejected("not JSON"));
                }
            }
        }
        let text =
            std::str::from_utf8(body).map_err(|_| rejected("response is not valid UTF-8"))?;
        Ok(self.transcript(text.trim().to_string(), None, model))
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
        if self.openai_dialect.is_some() {
            let model = self.openai_model(opts).unwrap_or_default();
            if model.is_empty() {
                return Err(MediaError::InvalidArgument(
                    "no STT model configured for OpenAI-compatible dialect".into(),
                ));
            }
            let text_format = self.openai_text_format(&model);
            let http_req = HttpRequest {
                method: "POST".into(),
                url: join_url(&self.base_url, "/audio/transcriptions"),
                headers: auth_header(&self.api_key),
                body: HttpBody::Multipart(self.build_parts(audio, opts)),
            };
            let timeout = self.openai_timeout.unwrap_or(Duration::from_secs(60));
            let resp = match tokio::time::timeout(
                timeout,
                self.transport
                    .execute_limited(&http_req, MAX_OPENAI_STT_RESPONSE_BYTES),
            )
            .await
            {
                Ok(result) => result?,
                Err(_) => {
                    return Err(MediaError::Transport {
                        provider: self.name.clone(),
                        detail: format!("request timed out after {timeout:?}"),
                    });
                }
            };
            resp.require_success(&self.name)?;
            return self.parse_openai_response(&resp.body, &model, text_format);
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

    fn field_value(parts: &[MultipartPart], name: &str) -> Option<String> {
        parts
            .iter()
            .find(|p| p.name == name)
            .map(|p| String::from_utf8_lossy(&p.data).into_owned())
    }

    #[tokio::test]
    async fn groq_text_response_and_model_remap() {
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            b"  hello  ".to_vec(),
        )]));
        let client = HttpSttClient::new(
            "groq",
            "https://api.groq.com/openai/v1",
            Some("groq-key".into()),
            "whisper-large-v3-turbo",
            fake.clone(),
        )
        .unwrap()
        .with_openai_dialect(OpenAiSttDialect::Groq, std::time::Duration::from_secs(30));
        // 1000 Unicode chars: 200 ASCII + 800 multi-byte; cap keeps last 896 chars.
        let prompt = format!("{}{}", "x".repeat(200), "é".repeat(800));
        let opts = SttOptions {
            model: Some("whisper-1".into()),
            language: Some("en".into()),
            prompt: Some(prompt),
        };
        let out = client.transcribe(&upload(), &opts).await.unwrap();
        assert_eq!(out.text, "hello");
        assert_eq!(out.model, "whisper-large-v3-turbo");
        let captured = fake.captured();
        assert_eq!(
            captured[0].url,
            "https://api.groq.com/openai/v1/audio/transcriptions"
        );
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v == "Bearer groq-key"),
            "headers: {:?}",
            captured[0].headers
        );
        match &captured[0].body {
            HttpBody::Multipart(parts) => {
                assert_eq!(parts[0].name, "file");
                assert_eq!(
                    field_value(parts, "model").as_deref(),
                    Some("whisper-large-v3-turbo")
                );
                assert_eq!(
                    field_value(parts, "response_format").as_deref(),
                    Some("text")
                );
                assert_eq!(field_value(parts, "language").as_deref(), Some("en"));
                assert_eq!(field_value(parts, "languages[]"), None);
                let sent_prompt = field_value(parts, "prompt").unwrap();
                assert_eq!(
                    sent_prompt,
                    format!("{}{}", "x".repeat(96), "é".repeat(800))
                );
                assert_eq!(sent_prompt.chars().count(), 896);
            }
            other => panic!("expected multipart, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn openai_gpt_transcribe_uses_languages() {
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"text":"  hi  ","language":"en"}),
        )]));
        let client = HttpSttClient::new(
            "openai",
            "https://api.openai.com/v1",
            Some("openai-key".into()),
            "whisper-1",
            fake.clone(),
        )
        .unwrap()
        .with_openai_dialect(OpenAiSttDialect::OpenAi, std::time::Duration::from_secs(30));
        let opts = SttOptions {
            model: Some("gpt-transcribe".into()),
            language: Some("en".into()),
            prompt: None,
        };
        let out = client.transcribe(&upload(), &opts).await.unwrap();
        assert_eq!(out.text, "hi");
        assert_eq!(out.language.as_deref(), Some("en"));
        assert_eq!(out.model, "gpt-transcribe");
        let captured = fake.captured();
        match &captured[0].body {
            HttpBody::Multipart(parts) => {
                assert_eq!(parts.iter().filter(|p| p.name == "languages[]").count(), 1);
                assert_eq!(field_value(parts, "languages[]").as_deref(), Some("en"));
                assert_eq!(field_value(parts, "language"), None);
                assert_eq!(
                    field_value(parts, "response_format").as_deref(),
                    Some("json")
                );
                assert_eq!(
                    field_value(parts, "model").as_deref(),
                    Some("gpt-transcribe")
                );
            }
            other => panic!("expected multipart, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn compatible_json_error_is_never_text() {
        let mut resp = FakeTransport::bytes_response(
            200,
            br#"{"error":{"message":"secret provider detail"}}"#.to_vec(),
        );
        resp.headers = vec![("content-type".into(), "text/plain".into())];
        let fake = std::sync::Arc::new(FakeTransport::new(vec![resp]));
        let client = HttpSttClient::new(
            "groq",
            "https://api.groq.com/openai/v1",
            Some("groq-key".into()),
            "whisper-large-v3-turbo",
            fake,
        )
        .unwrap()
        .with_openai_dialect(OpenAiSttDialect::Groq, std::time::Duration::from_secs(30));
        let r = client.transcribe(&upload(), &SttOptions::default()).await;
        let err = r.unwrap_err();
        assert!(
            !err.to_string().contains("secret provider detail"),
            "provider detail leaked into error text: {err}"
        );
    }

    #[tokio::test]
    async fn openai_dialect_remaps_groq_catalog_and_retired() {
        for requested in ["whisper-large-v3", "distil-whisper-large-v3-en"] {
            let fake =
                std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
                    200,
                    b"  hello  ".to_vec(),
                )]));
            let client = HttpSttClient::new(
                "openai",
                "https://api.openai.com/v1",
                None,
                "whisper-1",
                fake.clone(),
            )
            .unwrap()
            .with_openai_dialect(OpenAiSttDialect::OpenAi, std::time::Duration::from_secs(30));
            let opts = SttOptions {
                model: Some(requested.into()),
                ..Default::default()
            };
            let out = client.transcribe(&upload(), &opts).await.unwrap();
            assert_eq!(out.text, "hello", "requested={requested}");
            assert_eq!(out.model, "whisper-1", "requested={requested}");
            match &fake.captured()[0].body {
                HttpBody::Multipart(parts) => {
                    assert_eq!(field_value(parts, "model").as_deref(), Some("whisper-1"));
                    // Resolved whisper-1 is a text-format request upstream.
                    assert_eq!(
                        field_value(parts, "response_format").as_deref(),
                        Some("text")
                    );
                }
                other => panic!("expected multipart, got {other:?}"),
            }
        }
        // Groq likewise remaps the retired distil model to its default.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            b"hello".to_vec(),
        )]));
        let client = HttpSttClient::new(
            "groq",
            "https://api.groq.com/openai/v1",
            None,
            "whisper-large-v3-turbo",
            fake.clone(),
        )
        .unwrap()
        .with_openai_dialect(OpenAiSttDialect::Groq, std::time::Duration::from_secs(30));
        let opts = SttOptions {
            model: Some("distil-whisper-large-v3-en".into()),
            ..Default::default()
        };
        client.transcribe(&upload(), &opts).await.unwrap();
        match &fake.captured()[0].body {
            HttpBody::Multipart(parts) => {
                assert_eq!(
                    field_value(parts, "model").as_deref(),
                    Some("whisper-large-v3-turbo")
                );
            }
            other => panic!("expected multipart, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn deepinfra_passes_model_through_and_reads_json_string() {
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            br#""  padded  ""#.to_vec(),
        )]));
        let client = HttpSttClient::new(
            "deepinfra",
            "https://api.deepinfra.com/v1/openai",
            Some("di-key".into()),
            "openai/whisper-large-v3-turbo",
            fake.clone(),
        )
        .unwrap()
        .with_openai_dialect(
            OpenAiSttDialect::DeepInfra,
            std::time::Duration::from_secs(30),
        );
        let out = client
            .transcribe(&upload(), &SttOptions::default())
            .await
            .unwrap();
        assert_eq!(out.text, "padded");
        assert_eq!(out.model, "openai/whisper-large-v3-turbo");
        match &fake.captured()[0].body {
            HttpBody::Multipart(parts) => {
                assert_eq!(
                    field_value(parts, "model").as_deref(),
                    Some("openai/whisper-large-v3-turbo")
                );
                assert_eq!(
                    field_value(parts, "response_format").as_deref(),
                    Some("json")
                );
            }
            other => panic!("expected multipart, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn dialect_plain_text_rejected_on_json_format_and_over_cap_refused() {
        // Plain UTF-8 is accepted only on text-format requests.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            b"hello".to_vec(),
        )]));
        let client = HttpSttClient::new(
            "openai",
            "https://api.openai.com/v1",
            None,
            "gpt-4o-transcribe",
            fake,
        )
        .unwrap()
        .with_openai_dialect(OpenAiSttDialect::OpenAi, std::time::Duration::from_secs(30));
        assert!(
            client
                .transcribe(&upload(), &SttOptions::default())
                .await
                .is_err()
        );

        // Bodies over the 1 MiB cap are refused, never parsed as transcripts.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            vec![b'a'; 1024 * 1024 + 1],
        )]));
        let client = HttpSttClient::new(
            "groq",
            "https://api.groq.com/openai/v1",
            None,
            "whisper-large-v3-turbo",
            fake,
        )
        .unwrap()
        .with_openai_dialect(OpenAiSttDialect::Groq, std::time::Duration::from_secs(30));
        assert!(
            client
                .transcribe(&upload(), &SttOptions::default())
                .await
                .is_err()
        );
    }

    struct SlowTransport;

    #[async_trait::async_trait]
    impl HttpTransport for SlowTransport {
        async fn execute(
            &self,
            _req: &HttpRequest,
        ) -> crate::error::Result<crate::transport::HttpResponse> {
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
            Ok(crate::transport::HttpResponse {
                status: 200,
                headers: Vec::new(),
                body: br#"{"text":"late"}"#.to_vec(),
            })
        }
    }

    #[tokio::test]
    async fn dialect_request_times_out() {
        let client = HttpSttClient::new(
            "openai",
            "https://api.openai.com/v1",
            None,
            "whisper-1",
            std::sync::Arc::new(SlowTransport),
        )
        .unwrap()
        .with_openai_dialect(
            OpenAiSttDialect::OpenAi,
            std::time::Duration::from_millis(20),
        );
        let r = client.transcribe(&upload(), &SttOptions::default()).await;
        assert!(matches!(r, Err(MediaError::Transport { .. })), "got {r:?}");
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
