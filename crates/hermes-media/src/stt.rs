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
use crate::ffmpeg::{Ffmpeg, STT_M4A_ENCODE_ARGS};
use crate::speech_audio::{
    SUPPORTED_AUDIO_EXTENSIONS, read_audio_upload, upload_limit, validate_audio,
};
use crate::transport::{
    HttpBody, HttpRequest, HttpResponse, HttpTransport, MultipartPart, auth_header, join_url,
    validate_base_url,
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
/// Mistral default model (Python `DEFAULT_MISTRAL_STT_MODEL`).
const MISTRAL_DEFAULT_STT_MODEL: &str = "voxtral-mini-latest";
/// xAI current model (Python settings normalize the legacy id to this).
const XAI_DEFAULT_STT_MODEL: &str = "grok-voice-transcribe-2.0";
/// Legacy xAI model id remapped to [`XAI_DEFAULT_STT_MODEL`].
const XAI_LEGACY_STT_MODEL: &str = "grok-stt";
/// ElevenLabs default model id.
const ELEVENLABS_DEFAULT_STT_MODEL: &str = "scribe_v2";
/// Most transient retries a client may configure.
const MAX_TRANSIENT_RETRIES: u8 = 2;
/// Fallback request timeout for REST dialects without an explicit one.
const REST_STT_DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);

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

/// Non-OpenAI REST transcription dialect for [`HttpSttClient`].
///
/// Select with [`HttpSttClient::with_rest_dialect`]; the client keeps
/// its configured base URL (operator configuration or the vendor
/// default the caller supplies) and only the path, headers, and
/// multipart fields change. Responses reuse the OpenAI-dialect safe
/// JSON parse: a `text` field plus optional `language`, with
/// error-shaped payloads rejected without leaking provider detail.
/// Vendor extras such as word arrays or timestamps are ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestSttDialect {
    /// Mistral Voxtral: Bearer auth, `/audio/transcriptions`,
    /// `file`/`model`/`language`/`prompt` fields.
    Mistral,
    /// xAI: Bearer auth, POST `/stt`, `file`/`model` plus optional
    /// `language`, `format`, and `diarize`. Prompt is ignored.
    Xai {
        /// Send `format:"true"` (only together with a language).
        format: bool,
        /// Send `diarize:"true"` when set.
        diarize: bool,
    },
    /// ElevenLabs Scribe: `xi-api-key` header (never Bearer), POST
    /// `/speech-to-text`, `file`/`model_id` plus optional
    /// `language_code` and explicit lower-case `diarize` /
    /// `tag_audio_events` booleans. Prompt is ignored.
    ElevenLabs {
        /// Sent explicitly as `"true"`/`"false"`.
        diarize: bool,
        /// Sent explicitly as `"true"`/`"false"`.
        tag_audio_events: bool,
    },
}

/// ElevenLabs `xi-api-key` header when a key is configured.
fn elevenlabs_header(api_key: &Option<String>) -> Vec<(String, String)> {
    match api_key {
        Some(key) if !key.trim().is_empty() => vec![("xi-api-key".into(), key.clone())],
        _ => Vec::new(),
    }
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

/// Exact upstream substrings (Python `cloud.py::_transcribe_openai`) that
/// mark a provider's refusal of the audio container. Matched
/// case-sensitively against the raw error body of a 400 or 5xx.
const CONTAINER_REJECTION_MARKERS: [&str; 3] = ["unsupported", "corrupted", "invalid file"];
/// Backoff before the first and second transient retry.
const TRANSIENT_RETRY_DELAYS: [Duration; MAX_TRANSIENT_RETRIES as usize] =
    [Duration::from_millis(250), Duration::from_millis(500)];
/// File name of the converted upload inside the private workspace (and in
/// the multipart part the provider sees).
const CONVERTED_UPLOAD_NAME: &str = "audio.m4a";
/// Stem of the staged original inside the private workspace.
const STAGED_SOURCE_STEM: &str = "source";

/// Whether `status` plus `body` is a container rejection: a 400 or 5xx
/// whose body contains one of [`CONTAINER_REJECTION_MARKERS`].
fn is_container_rejection(status: u16, body: &[u8]) -> bool {
    if status != 400 && !(500..600).contains(&status) {
        return false;
    }
    let body = String::from_utf8_lossy(body);
    CONTAINER_REJECTION_MARKERS
        .iter()
        .any(|marker| body.contains(marker))
}

/// Statuses a transient retry may resend: 429 and 5xx. Never 401/403.
fn is_transient_status(status: u16) -> bool {
    status == 429 || (500..600).contains(&status)
}

/// Sleep the backoff for the next transient retry and count it.
async fn transient_backoff(used: &mut u8) {
    let delay = TRANSIENT_RETRY_DELAYS
        .get(usize::from(*used))
        .or(TRANSIENT_RETRY_DELAYS.last())
        .copied()
        .unwrap_or_default();
    tokio::time::sleep(delay).await;
    *used = used.saturating_add(1);
}

/// Fresh owner-only (`0700`) temporary directory for one conversion. The
/// S06 converter refuses inputs and outputs anywhere less private, and
/// `tempfile::tempdir()` follows the umask (typically `0755`).
fn private_workspace() -> Result<tempfile::TempDir> {
    let mut builder = tempfile::Builder::new();
    builder.prefix("hermes-stt-retry-");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o700));
    }
    builder.tempdir().map_err(|e| {
        MediaError::Io(format!(
            "cannot create private speech workspace: {}",
            e.kind()
        ))
    })
}

/// Staged name for the original upload: a fixed stem plus the upload's
/// suffix when it is an accepted speech suffix (ffmpeg probes content, so
/// the suffix is only a hint). The caller's file name never becomes a path.
fn staged_source_name(filename: &str) -> String {
    let ext = std::path::Path::new(filename)
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .filter(|e| SUPPORTED_AUDIO_EXTENSIONS.contains(&e.as_str()));
    match ext {
        Some(ext) => format!("{STAGED_SOURCE_STEM}.{ext}"),
        None => format!("{STAGED_SOURCE_STEM}.audio"),
    }
}

/// Create `path` (owner-only, must not already exist) holding `data`.
async fn write_private_file(path: &std::path::Path, data: &[u8]) -> Result<()> {
    use tokio::io::AsyncWriteExt;
    let mut options = tokio::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    options.mode(0o600);
    let io_err = |what: &str, e: std::io::Error| {
        MediaError::Io(format!("cannot {what} staged audio: {}", e.kind()))
    };
    let mut file = options.open(path).await.map_err(|e| io_err("create", e))?;
    file.write_all(data).await.map_err(|e| io_err("write", e))?;
    file.flush().await.map_err(|e| io_err("flush", e))?;
    Ok(())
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
    rest_dialect: Option<RestSttDialect>,
    rest_timeout: Option<Duration>,
    max_retries: u8,
    ffmpeg: Ffmpeg,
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
            rest_dialect: None,
            rest_timeout: None,
            max_retries: 0,
            ffmpeg: Ffmpeg::default(),
        })
    }

    /// Allow up to `max_retries` transient retries on the native OpenAI
    /// dialect, capped at 2 (default zero). A transport failure, a 429, or
    /// a 5xx that is not a container rejection is resent after 250 ms,
    /// then 500 ms. 401 and 403 are never retried. Other dialects and the
    /// generic client keep their one-request contract; container recovery
    /// (see [`Self::with_openai_dialect`]) is independent of this budget.
    pub fn with_max_retries(mut self, max_retries: u8) -> Self {
        self.max_retries = max_retries.min(MAX_TRANSIENT_RETRIES);
        self
    }

    /// Use `ffmpeg` (binary paths and timeout) for the OpenAI/DeepInfra
    /// container-recovery conversion instead of [`Ffmpeg::default`].
    pub fn with_ffmpeg(mut self, ffmpeg: Ffmpeg) -> Self {
        self.ffmpeg = ffmpeg;
        self
    }

    /// Speak the OpenAI-compatible dialect for `dialect` (OpenAI, Groq,
    /// or DeepInfra) with a per-request `timeout`. Changes the wire
    /// shape: `response_format` is sent (always `text` for Groq and
    /// `whisper-1`, else `json`), `gpt-transcribe` takes `languages[]`
    /// instead of `language`, nonblank prompts are capped to their
    /// last 896 Unicode characters, foreign-catalog and retired model
    /// ids are remapped to the dialect default, and responses are
    /// read under a 1 MiB cap within `timeout`. On OpenAI and DeepInfra
    /// a 400 or 5xx that rejects the audio container is retried once
    /// with the upload converted to M4A (see [`Self::with_ffmpeg`]).
    /// Clients that never call this keep the generic wire contract
    /// exactly.
    pub fn with_openai_dialect(mut self, dialect: OpenAiSttDialect, timeout: Duration) -> Self {
        self.openai_dialect = Some(dialect);
        self.openai_timeout = Some(timeout);
        self.rest_dialect = None;
        self
    }

    /// Speak the REST dialect for `dialect` (Mistral, xAI, or
    /// ElevenLabs) on this client's configured base URL. Changes the
    /// wire shape per dialect: path, auth header (Bearer, or
    /// `xi-api-key` for ElevenLabs), and multipart fields (see
    /// [`RestSttDialect`]). Requests run under a timeout (60 s unless
    /// [`Self::with_rest_timeout`] or an earlier
    /// [`Self::with_openai_dialect`] set one) and the same 1 MiB
    /// response cap as the OpenAI dialects. The last dialect builder
    /// called wins.
    pub fn with_rest_dialect(mut self, dialect: RestSttDialect) -> Self {
        self.rest_dialect = Some(dialect);
        self.openai_dialect = None;
        self
    }

    /// Set the per-request timeout for the REST dialect path.
    pub fn with_rest_timeout(mut self, timeout: Duration) -> Self {
        self.rest_timeout = Some(timeout);
        self
    }

    /// Resolved model id for the REST dialect, or `None` on a client
    /// without one. Blank configured models fall back to the dialect
    /// default (`voxtral-mini-latest`, `grok-voice-transcribe-2.0`,
    /// or `scribe_v2`); the legacy xAI id `grok-stt` also resolves to
    /// the current xAI model. Other explicit names pass through.
    fn rest_model(&self, opts: &SttOptions) -> Option<String> {
        let dialect = self.rest_dialect?;
        let raw = opts
            .model
            .clone()
            .unwrap_or_else(|| self.default_model.clone());
        let trimmed = raw.trim();
        let resolved = match dialect {
            RestSttDialect::Mistral if trimmed.is_empty() => MISTRAL_DEFAULT_STT_MODEL,
            RestSttDialect::Mistral => trimmed,
            RestSttDialect::Xai { .. } if trimmed.is_empty() || trimmed == XAI_LEGACY_STT_MODEL => {
                XAI_DEFAULT_STT_MODEL
            }
            RestSttDialect::Xai { .. } => trimmed,
            RestSttDialect::ElevenLabs { .. } if trimmed.is_empty() => ELEVENLABS_DEFAULT_STT_MODEL,
            RestSttDialect::ElevenLabs { .. } => trimmed,
        };
        Some(resolved.to_string())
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
        if let Some(dialect) = self.rest_dialect {
            let model = self.rest_model(opts).unwrap_or_default();
            let mut parts = vec![MultipartPart::file(
                "file",
                audio.filename.clone(),
                audio.content_type.clone(),
                audio.data.clone(),
            )];
            let language = opts
                .language
                .as_deref()
                .filter(|lang| !lang.trim().is_empty());
            match dialect {
                RestSttDialect::Mistral => {
                    parts.push(MultipartPart::field("model", model));
                    if let Some(lang) = language {
                        parts.push(MultipartPart::field("language", lang.to_string()));
                    }
                    if let Some(prompt) = &opts.prompt
                        && !prompt.trim().is_empty()
                    {
                        parts.push(MultipartPart::field("prompt", prompt.clone()));
                    }
                }
                RestSttDialect::Xai { format, diarize } => {
                    parts.push(MultipartPart::field("model", model));
                    if let Some(lang) = language {
                        parts.push(MultipartPart::field("language", lang.to_string()));
                        // Auto-language requests omit format entirely: the
                        // flag is only meaningful with an explicit language.
                        if format {
                            parts.push(MultipartPart::field("format", "true"));
                        }
                    }
                    if diarize {
                        parts.push(MultipartPart::field("diarize", "true"));
                    }
                }
                RestSttDialect::ElevenLabs {
                    diarize,
                    tag_audio_events,
                } => {
                    parts.push(MultipartPart::field("model_id", model));
                    if let Some(lang) = language {
                        parts.push(MultipartPart::field("language_code", lang.to_string()));
                    }
                    parts.push(MultipartPart::field("diarize", diarize.to_string()));
                    parts.push(MultipartPart::field(
                        "tag_audio_events",
                        tag_audio_events.to_string(),
                    ));
                }
            }
            return parts;
        }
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

    /// One OpenAI-dialect request under the dialect timeout and 1 MiB
    /// response cap. A non-2xx status is returned as a response so the
    /// caller can classify it.
    async fn send_openai(
        &self,
        audio: &AudioUpload,
        opts: &SttOptions,
        timeout: Duration,
    ) -> Result<HttpResponse> {
        let http_req = HttpRequest {
            method: "POST".into(),
            url: join_url(&self.base_url, "/audio/transcriptions"),
            headers: auth_header(&self.api_key),
            body: HttpBody::Multipart(self.build_parts(audio, opts)),
        };
        match tokio::time::timeout(
            timeout,
            self.transport
                .execute_limited(&http_req, MAX_OPENAI_STT_RESPONSE_BYTES),
        )
        .await
        {
            Ok(result) => result,
            Err(_) => Err(MediaError::Transport {
                provider: self.name.clone(),
                detail: format!("request timed out after {timeout:?}"),
            }),
        }
    }

    /// OpenAI-compatible transcription with upstream's two recoveries:
    ///
    /// - **Container recovery** (OpenAI and DeepInfra only): a 400 or 5xx
    ///   whose body carries one of [`CONTAINER_REJECTION_MARKERS`] means the
    ///   provider refused the audio container. The original upload is
    ///   converted once to 16 kHz mono AAC/M4A and sent again with the same
    ///   options and model. A converted upload that is refused again ends
    ///   the call; nothing is converted twice and no other provider is
    ///   tried. Without a converter, a 5xx keeps its original status error
    ///   (the server may simply be failing) while a 400 surfaces the typed
    ///   conversion error (the file really was refused).
    /// - **Transient retries** (native OpenAI only, [`Self::with_max_retries`],
    ///   default zero, at most [`MAX_TRANSIENT_RETRIES`]): a transport
    ///   failure, a 429, or a 5xx that is not a container rejection waits
    ///   [`TRANSIENT_RETRY_DELAYS`] and is sent again. 401 and 403 are never
    ///   retried.
    ///
    /// Provider error bodies are inspected for the markers only; they never
    /// reach the returned error.
    async fn transcribe_openai(
        &self,
        dialect: OpenAiSttDialect,
        audio: &AudioUpload,
        opts: &SttOptions,
    ) -> Result<Transcript> {
        let model = self.openai_model(opts).unwrap_or_default();
        if model.is_empty() {
            return Err(MediaError::InvalidArgument(
                "no STT model configured for OpenAI-compatible dialect".into(),
            ));
        }
        let text_format = self.openai_text_format(&model);
        let timeout = self.openai_timeout.unwrap_or(Duration::from_secs(60));
        let recovers_containers = matches!(
            dialect,
            OpenAiSttDialect::OpenAi | OpenAiSttDialect::DeepInfra
        );
        let transient_budget = if dialect == OpenAiSttDialect::OpenAi {
            self.max_retries.min(MAX_TRANSIENT_RETRIES)
        } else {
            0
        };
        let mut transient_used: u8 = 0;
        let mut converted: Option<AudioUpload> = None;
        loop {
            let current = converted.as_ref().unwrap_or(audio);
            let resp = match self.send_openai(current, opts, timeout).await {
                Ok(resp) => resp,
                Err(MediaError::Transport { .. }) if transient_used < transient_budget => {
                    transient_backoff(&mut transient_used).await;
                    continue;
                }
                Err(err) => return Err(err),
            };
            if (200..300).contains(&resp.status) {
                return self.parse_openai_response(&resp.body, &model, text_format);
            }
            let status_error = MediaError::HttpStatus {
                provider: self.name.clone(),
                status: resp.status,
            };
            if recovers_containers && is_container_rejection(resp.status, &resp.body) {
                if converted.is_some() {
                    // The converted upload was refused too: one recovery only.
                    return Err(status_error);
                }
                match self.convert_for_retry(audio, &model).await {
                    Ok(upload) => {
                        converted = Some(upload);
                        continue;
                    }
                    Err(MediaError::SidecarMissing { .. }) if resp.status >= 500 => {
                        return Err(status_error);
                    }
                    Err(err) => return Err(err),
                }
            }
            if is_transient_status(resp.status) && transient_used < transient_budget {
                transient_backoff(&mut transient_used).await;
                continue;
            }
            return Err(status_error);
        }
    }

    /// Convert `audio` to a bounded M4A upload for the container retry.
    ///
    /// The original bytes are staged in a fresh owner-only (`0700`)
    /// directory, converted through the S06 speech boundary with
    /// [`STT_M4A_ENCODE_ARGS`] and an output cap one byte over the
    /// provider's upload limit, then validated and read back under that
    /// limit by the S06 reader. The directory and everything in it is
    /// removed on every exit (explicitly on success, so a failed removal is
    /// reported; by drop on every error path).
    async fn convert_for_retry(&self, audio: &AudioUpload, model: &str) -> Result<AudioUpload> {
        let (max_bytes, _) = upload_limit(&self.name, model);
        let workspace = private_workspace()?;
        let source = workspace.path().join(staged_source_name(&audio.filename));
        write_private_file(&source, &audio.data).await?;
        let output = workspace.path().join(CONVERTED_UPLOAD_NAME);
        let mut args: Vec<String> = STT_M4A_ENCODE_ARGS.iter().map(|a| a.to_string()).collect();
        args.push(output.to_string_lossy().into_owned());
        self.ffmpeg
            .run_speech_ffmpeg_capped(&source, &args, (max_bytes as u64).saturating_add(1))
            .await?;
        validate_audio(&output).await?;
        let upload = read_audio_upload(&output, max_bytes).await?;
        workspace.close().map_err(|e| {
            MediaError::Io(format!(
                "cannot remove private speech workspace: {}",
                e.kind()
            ))
        })?;
        Ok(upload)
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
        if let Some(dialect) = self.rest_dialect {
            let model = self.rest_model(opts).unwrap_or_default();
            let (path, headers) = match dialect {
                RestSttDialect::Mistral => ("/audio/transcriptions", auth_header(&self.api_key)),
                RestSttDialect::Xai { .. } => ("/stt", auth_header(&self.api_key)),
                RestSttDialect::ElevenLabs { .. } => {
                    ("/speech-to-text", elevenlabs_header(&self.api_key))
                }
            };
            let http_req = HttpRequest {
                method: "POST".into(),
                url: join_url(&self.base_url, path),
                headers,
                body: HttpBody::Multipart(self.build_parts(audio, opts)),
            };
            let timeout = self
                .rest_timeout
                .or(self.openai_timeout)
                .unwrap_or(REST_STT_DEFAULT_TIMEOUT);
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
            return self.parse_openai_response(&resp.body, &model, false);
        }
        if let Some(dialect) = self.openai_dialect {
            return self.transcribe_openai(dialect, audio, opts).await;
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

    #[tokio::test]
    async fn xai_stt_auto_language_omits_format() {
        // Old model `grok-stt`, no language but format=true configured:
        // POST /stt with the normalized model and no format/prompt fields.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"text":"  hello  ","language":"auto"}),
        )]));
        let client = HttpSttClient::new(
            "xai",
            "https://api.x.ai/v1",
            Some("xai-key".into()),
            "grok-stt",
            fake.clone(),
        )
        .unwrap()
        .with_rest_dialect(RestSttDialect::Xai {
            format: true,
            diarize: false,
        });
        let opts = SttOptions {
            model: Some("grok-stt".into()),
            language: None,
            prompt: Some("ignored prompt".into()),
        };
        let out = client.transcribe(&upload(), &opts).await.unwrap();
        assert_eq!(out.text, "hello");
        assert_eq!(out.model, "grok-voice-transcribe-2.0");
        let captured = fake.captured();
        assert_eq!(captured[0].url, "https://api.x.ai/v1/stt");
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v == "Bearer xai-key"),
            "headers: {:?}",
            captured[0].headers
        );
        match &captured[0].body {
            HttpBody::Multipart(parts) => {
                assert_eq!(parts[0].name, "file");
                assert_eq!(
                    field_value(parts, "model").as_deref(),
                    Some("grok-voice-transcribe-2.0")
                );
                assert_eq!(field_value(parts, "language"), None);
                assert_eq!(field_value(parts, "format"), None);
                assert_eq!(field_value(parts, "prompt"), None);
                assert_eq!(field_value(parts, "diarize"), None);
            }
            other => panic!("expected multipart, got {other:?}"),
        }

        // With an explicit language, format:true goes out as a multipart string.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"text":"hi","language":"en"}),
        )]));
        let client = HttpSttClient::new(
            "xai",
            "https://api.x.ai/v1",
            Some("xai-key".into()),
            "grok-stt",
            fake.clone(),
        )
        .unwrap()
        .with_rest_dialect(RestSttDialect::Xai {
            format: true,
            diarize: false,
        });
        let opts = SttOptions {
            model: None,
            language: Some("en".into()),
            prompt: None,
        };
        let out = client.transcribe(&upload(), &opts).await.unwrap();
        assert_eq!(out.text, "hi");
        assert_eq!(out.model, "grok-voice-transcribe-2.0");
        match &fake.captured()[0].body {
            HttpBody::Multipart(parts) => {
                assert_eq!(field_value(parts, "language").as_deref(), Some("en"));
                assert_eq!(field_value(parts, "format").as_deref(), Some("true"));
                assert_eq!(field_value(parts, "prompt"), None);
            }
            other => panic!("expected multipart, got {other:?}"),
        }

        // Blank explicit model falls back to the current xAI model, while an
        // explicit non-legacy model passes through unchanged.
        for (requested, expected) in [
            ("  ", "grok-voice-transcribe-2.0"),
            ("grok-voice-transcribe-2.0", "grok-voice-transcribe-2.0"),
            ("custom-xai-model", "custom-xai-model"),
        ] {
            let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
                200,
                serde_json::json!({"text":"hi"}),
            )]));
            let client = HttpSttClient::new("xai", "https://api.x.ai/v1", None, "", fake.clone())
                .unwrap()
                .with_rest_dialect(RestSttDialect::Xai {
                    format: true,
                    diarize: true,
                });
            let opts = SttOptions {
                model: Some(requested.into()),
                language: Some("en".into()),
                prompt: None,
            };
            let out = client.transcribe(&upload(), &opts).await.unwrap();
            assert_eq!(out.model, expected, "requested={requested:?}");
            match &fake.captured()[0].body {
                HttpBody::Multipart(parts) => {
                    assert_eq!(
                        field_value(parts, "model").as_deref(),
                        Some(expected),
                        "requested={requested:?}"
                    );
                    assert_eq!(field_value(parts, "diarize").as_deref(), Some("true"));
                }
                other => panic!("expected multipart, got {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn scribe_stt_uses_scribe_headers_and_fields() {
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"text":"  hello scribe  ","language":"en"}),
        )]));
        let client = HttpSttClient::new(
            "elevenlabs",
            "https://api.elevenlabs.io/v1",
            Some("el-key".into()),
            "scribe_v2",
            fake.clone(),
        )
        .unwrap()
        .with_rest_dialect(RestSttDialect::ElevenLabs {
            diarize: true,
            tag_audio_events: false,
        });
        let opts = SttOptions {
            model: None,
            language: Some("en".into()),
            prompt: Some("ignored prompt".into()),
        };
        let out = client.transcribe(&upload(), &opts).await.unwrap();
        assert_eq!(out.text, "hello scribe");
        assert_eq!(out.language.as_deref(), Some("en"));
        assert_eq!(out.model, "scribe_v2");
        let captured = fake.captured();
        assert_eq!(
            captured[0].url,
            "https://api.elevenlabs.io/v1/speech-to-text"
        );
        // Exact xi-api-key header, and no Authorization Bearer at all.
        assert_eq!(
            captured[0]
                .headers
                .iter()
                .filter(|(k, _)| k == "xi-api-key")
                .map(|(_, v)| v.as_str())
                .collect::<Vec<_>>(),
            vec!["el-key"]
        );
        assert!(
            !captured[0]
                .headers
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("authorization")),
            "headers: {:?}",
            captured[0].headers
        );
        match &captured[0].body {
            HttpBody::Multipart(parts) => {
                assert_eq!(parts.iter().filter(|p| p.name == "file").count(), 1);
                assert_eq!(parts[0].filename.as_deref(), Some("clip.ogg"));
                assert_eq!(field_value(parts, "model_id").as_deref(), Some("scribe_v2"));
                assert_eq!(field_value(parts, "model"), None);
                assert_eq!(field_value(parts, "language_code").as_deref(), Some("en"));
                assert_eq!(field_value(parts, "language"), None);
                assert_eq!(field_value(parts, "diarize").as_deref(), Some("true"));
                // Booleans are explicit even when false.
                assert_eq!(
                    field_value(parts, "tag_audio_events").as_deref(),
                    Some("false")
                );
                assert_eq!(field_value(parts, "prompt"), None);
            }
            other => panic!("expected multipart, got {other:?}"),
        }

        // diarize=false is still sent explicitly as "false".
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"text":"hi"}),
        )]));
        let client = HttpSttClient::new(
            "elevenlabs",
            "https://api.elevenlabs.io/v1",
            Some("el-key".into()),
            "",
            fake.clone(),
        )
        .unwrap()
        .with_rest_dialect(RestSttDialect::ElevenLabs {
            diarize: false,
            tag_audio_events: false,
        });
        let out = client
            .transcribe(&upload(), &SttOptions::default())
            .await
            .unwrap();
        assert_eq!(out.model, "scribe_v2");
        match &fake.captured()[0].body {
            HttpBody::Multipart(parts) => {
                assert_eq!(parts.iter().filter(|p| p.name == "file").count(), 1);
                assert_eq!(field_value(parts, "diarize").as_deref(), Some("false"));
                assert_eq!(
                    field_value(parts, "tag_audio_events").as_deref(),
                    Some("false")
                );
                assert_eq!(field_value(parts, "language_code"), None);
            }
            other => panic!("expected multipart, got {other:?}"),
        }
    }

    /// True when both ffmpeg and ffprobe run on this host. Media tests that
    /// need them say so and skip (with a note) where they are absent.
    fn ffmpeg_present() -> bool {
        ["ffmpeg", "ffprobe"].iter().all(|bin| {
            std::process::Command::new(bin)
                .arg("-version")
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .is_ok_and(|s| s.success())
        })
    }

    /// A real one-second Opus-in-Ogg voice note, made by the host ffmpeg.
    fn ogg_fixture() -> Vec<u8> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("note.ogg");
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1",
                "-c:a",
                "libopus",
                "-b:a",
                "32k",
            ])
            .arg(&path)
            .status()
            .unwrap();
        assert!(status.success(), "fixture encode failed: {status:?}");
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..4], b"OggS", "fixture is not an Ogg stream");
        bytes
    }

    fn openai_client(fake: std::sync::Arc<FakeTransport>, model: &str) -> HttpSttClient {
        HttpSttClient::new(
            "openai",
            "https://api.openai.com/v1",
            Some("openai-key".into()),
            model,
            fake,
        )
        .unwrap()
        .with_openai_dialect(OpenAiSttDialect::OpenAi, Duration::from_secs(30))
    }

    /// An ffmpeg runner whose binaries do not exist on any host.
    fn missing_ffmpeg() -> Ffmpeg {
        Ffmpeg {
            ffmpeg_bin: "/nonexistent/hermes-test/ffmpeg".into(),
            ffprobe_bin: "/nonexistent/hermes-test/ffprobe".into(),
            timeout: Duration::from_secs(5),
        }
    }

    fn file_part(req: &HttpRequest) -> MultipartPart {
        match &req.body {
            HttpBody::Multipart(parts) => parts
                .iter()
                .find(|p| p.name == "file")
                .cloned()
                .expect("file part"),
            other => panic!("expected multipart, got {other:?}"),
        }
    }

    fn request_field(req: &HttpRequest, name: &str) -> Option<String> {
        match &req.body {
            HttpBody::Multipart(parts) => field_value(parts, name),
            other => panic!("expected multipart, got {other:?}"),
        }
    }

    // The 401 half runs on every host; the conversion half needs ffmpeg and
    // ffprobe and skips with a note where they are absent.
    #[tokio::test]
    async fn openai_retries_rejected_container_as_m4a_once() {
        // A plain 401 is never a container rejection, even when its body
        // carries a marker: one request, the status surfaces as-is.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::bytes_response(401, b"unsupported".to_vec()),
            FakeTransport::bytes_response(200, b"never sent".to_vec()),
        ]));
        let client = openai_client(fake.clone(), "whisper-1");
        let ogg =
            AudioUpload::new(b"OggS-not-converted".to_vec(), "note.ogg", "audio/ogg").unwrap();
        let err = client
            .transcribe(&ogg, &SttOptions::default())
            .await
            .unwrap_err();
        assert!(
            matches!(err, MediaError::HttpStatus { status: 401, .. }),
            "{err:?}"
        );
        assert_eq!(fake.captured().len(), 1);

        if !ffmpeg_present() {
            eprintln!("ffmpeg/ffprobe absent on host; container retry media half skipped");
            return;
        }
        let ogg = AudioUpload::new(ogg_fixture(), "note.ogg", "audio/ogg").unwrap();
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::bytes_response(
                400,
                br#"{"error":{"message":"Audio file might be corrupted or unsupported"}}"#.to_vec(),
            ),
            FakeTransport::bytes_response(200, b"  hello again  ".to_vec()),
        ]));
        let client = openai_client(fake.clone(), "whisper-1");
        let opts = SttOptions {
            model: None,
            language: Some("en".into()),
            prompt: Some("names".into()),
        };
        let out = client.transcribe(&ogg, &opts).await.unwrap();
        assert_eq!(out.text, "hello again");
        assert_eq!(out.model, "whisper-1");

        let captured = fake.captured();
        assert_eq!(captured.len(), 2, "exactly one container retry");
        let first = file_part(&captured[0]);
        assert_eq!(first.data, ogg.data, "first upload is the original");
        let second = file_part(&captured[1]);
        assert!(
            second
                .filename
                .as_deref()
                .is_some_and(|f| f.ends_with(".m4a")),
            "second upload name: {:?}",
            second.filename
        );
        assert_eq!(second.content_type.as_deref(), Some("audio/mp4"));
        assert_eq!(&second.data[4..8], b"ftyp", "second upload is an MP4/M4A");
        assert_ne!(second.data, ogg.data);
        // Same options on the retry: model, format, language and prompt.
        for name in ["model", "response_format", "language", "prompt"] {
            assert_eq!(
                request_field(&captured[0], name),
                request_field(&captured[1], name),
                "field {name} changed on retry"
            );
        }
        assert_eq!(
            request_field(&captured[1], "model").as_deref(),
            Some("whisper-1")
        );

        // A converted upload that is rejected again ends the call: no second
        // conversion, no recursion.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::bytes_response(400, b"invalid file format".to_vec()),
            FakeTransport::bytes_response(400, b"invalid file format".to_vec()),
            FakeTransport::bytes_response(200, b"never sent".to_vec()),
        ]));
        let client = openai_client(fake.clone(), "whisper-1").with_max_retries(2);
        let err = client
            .transcribe(&ogg, &SttOptions::default())
            .await
            .unwrap_err();
        assert!(
            matches!(err, MediaError::HttpStatus { status: 400, .. }),
            "{err:?}"
        );
        assert_eq!(fake.captured().len(), 2);

        // DeepInfra recovers too; a 5xx container rejection takes the
        // container path, not a transient retry.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::bytes_response(500, b"corrupted upload".to_vec()),
            FakeTransport::json_response(200, serde_json::json!({"text":"ok"})),
        ]));
        let client = HttpSttClient::new(
            "deepinfra",
            "https://api.deepinfra.com/v1/openai",
            None,
            "openai/whisper-large-v3-turbo",
            fake.clone(),
        )
        .unwrap()
        .with_openai_dialect(OpenAiSttDialect::DeepInfra, Duration::from_secs(30));
        let out = client
            .transcribe(&ogg, &SttOptions::default())
            .await
            .unwrap();
        assert_eq!(out.text, "ok");
        let captured = fake.captured();
        assert_eq!(captured.len(), 2);
        assert_eq!(&file_part(&captured[1]).data[4..8], b"ftyp");
        assert_eq!(
            request_field(&captured[1], "model").as_deref(),
            Some("openai/whisper-large-v3-turbo")
        );
    }

    #[tokio::test]
    async fn openai_container_classification_is_narrow() {
        // 401/403/429 with marker bodies, a 400 without a marker, a marker
        // in another case, and a 404: none is a container rejection.
        for (status, body) in [
            (401u16, &b"invalid file"[..]),
            (403, b"corrupted"),
            (429, b"unsupported"),
            (400, b"bad request"),
            (400, b"Unsupported file"),
            (404, b"unsupported"),
        ] {
            let fake = std::sync::Arc::new(FakeTransport::new(vec![
                FakeTransport::bytes_response(status, body.to_vec()),
                FakeTransport::bytes_response(200, b"never sent".to_vec()),
            ]));
            let client = openai_client(fake.clone(), "whisper-1").with_ffmpeg(missing_ffmpeg());
            let err = client
                .transcribe(&upload(), &SttOptions::default())
                .await
                .unwrap_err();
            assert!(
                matches!(err, MediaError::HttpStatus { status: s, .. } if s == status),
                "status={status}: {err:?}"
            );
            assert_eq!(fake.captured().len(), 1, "status={status}");
        }

        // Groq never recovers containers, and its error body stays private.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::bytes_response(400, b"unsupported secret detail".to_vec()),
            FakeTransport::bytes_response(200, b"never sent".to_vec()),
        ]));
        let client = HttpSttClient::new(
            "groq",
            "https://api.groq.com/openai/v1",
            None,
            "whisper-large-v3-turbo",
            fake.clone(),
        )
        .unwrap()
        .with_openai_dialect(OpenAiSttDialect::Groq, Duration::from_secs(30))
        .with_max_retries(2)
        .with_ffmpeg(missing_ffmpeg());
        let err = client
            .transcribe(&upload(), &SttOptions::default())
            .await
            .unwrap_err();
        assert!(
            matches!(err, MediaError::HttpStatus { status: 400, .. }),
            "{err:?}"
        );
        assert!(!err.to_string().contains("secret detail"));
        assert_eq!(fake.captured().len(), 1);
    }

    // ffmpeg-independent: the converter is pointed at a missing binary.
    #[tokio::test]
    async fn openai_missing_converter_keeps_5xx_and_types_400() {
        // 5xx container rejection without a converter: the original status.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::bytes_response(502, b"corrupted".to_vec()),
            FakeTransport::bytes_response(200, b"never sent".to_vec()),
        ]));
        let client = openai_client(fake.clone(), "whisper-1")
            .with_max_retries(2)
            .with_ffmpeg(missing_ffmpeg());
        let err = client
            .transcribe(&upload(), &SttOptions::default())
            .await
            .unwrap_err();
        assert!(
            matches!(err, MediaError::HttpStatus { status: 502, .. }),
            "{err:?}"
        );
        assert_eq!(
            fake.captured().len(),
            1,
            "no transient retry on 5xx container"
        );

        // 400 container rejection without a converter: a typed conversion
        // error, and no second request.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::bytes_response(400, b"unsupported".to_vec()),
            FakeTransport::bytes_response(200, b"never sent".to_vec()),
        ]));
        let client = openai_client(fake.clone(), "whisper-1").with_ffmpeg(missing_ffmpeg());
        let err = client
            .transcribe(&upload(), &SttOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(err, MediaError::SidecarMissing { .. }), "{err:?}");
        assert_eq!(fake.captured().len(), 1);
    }

    #[tokio::test]
    async fn openai_transient_retries_are_bounded() {
        // 429, 429, 200 with one retry configured: two requests, the second
        // 429 surfaces as a typed status after the 250 ms backoff.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::bytes_response(429, b"slow down".to_vec()),
            FakeTransport::bytes_response(429, b"slow down".to_vec()),
            FakeTransport::bytes_response(200, b"never sent".to_vec()),
        ]));
        let client = openai_client(fake.clone(), "whisper-1").with_max_retries(1);
        let started = std::time::Instant::now();
        let err = client
            .transcribe(&upload(), &SttOptions::default())
            .await
            .unwrap_err();
        assert!(
            matches!(err, MediaError::HttpStatus { status: 429, .. }),
            "{err:?}"
        );
        assert_eq!(fake.captured().len(), 2);
        assert!(started.elapsed() >= Duration::from_millis(250));

        // A request above the cap is held to two retries (250 ms + 500 ms).
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::bytes_response(503, b"busy".to_vec()),
            FakeTransport::bytes_response(503, b"busy".to_vec()),
            FakeTransport::bytes_response(503, b"busy".to_vec()),
            FakeTransport::bytes_response(200, b"never sent".to_vec()),
        ]));
        let client = openai_client(fake.clone(), "whisper-1").with_max_retries(9);
        let started = std::time::Instant::now();
        let err = client
            .transcribe(&upload(), &SttOptions::default())
            .await
            .unwrap_err();
        assert!(
            matches!(err, MediaError::HttpStatus { status: 503, .. }),
            "{err:?}"
        );
        assert_eq!(fake.captured().len(), 3);
        assert!(started.elapsed() >= Duration::from_millis(750));

        // A transient failure followed by success returns the transcript, and
        // a transport failure counts as transient.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::bytes_response(429, b"slow down".to_vec()),
            FakeTransport::bytes_response(200, b"  recovered  ".to_vec()),
        ]));
        let client = openai_client(fake.clone(), "whisper-1").with_max_retries(1);
        let out = client
            .transcribe(&upload(), &SttOptions::default())
            .await
            .unwrap();
        assert_eq!(out.text, "recovered");
        assert_eq!(fake.captured().len(), 2);
        let empty = std::sync::Arc::new(FakeTransport::new(Vec::new()));
        let client = openai_client(empty.clone(), "whisper-1").with_max_retries(2);
        let err = client
            .transcribe(&upload(), &SttOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(err, MediaError::Transport { .. }), "{err:?}");
        assert_eq!(empty.captured().len(), 3);

        // Default is zero retries, and only native OpenAI retries at all.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::bytes_response(429, b"slow down".to_vec()),
            FakeTransport::bytes_response(200, b"never sent".to_vec()),
        ]));
        let client = openai_client(fake.clone(), "whisper-1");
        assert!(
            client
                .transcribe(&upload(), &SttOptions::default())
                .await
                .is_err()
        );
        assert_eq!(fake.captured().len(), 1);
        for dialect in [OpenAiSttDialect::Groq, OpenAiSttDialect::DeepInfra] {
            let fake = std::sync::Arc::new(FakeTransport::new(vec![
                FakeTransport::bytes_response(429, b"slow down".to_vec()),
                FakeTransport::bytes_response(200, b"never sent".to_vec()),
            ]));
            let client = HttpSttClient::new("compat", "https://h.test/v1", None, "m", fake.clone())
                .unwrap()
                .with_openai_dialect(dialect, Duration::from_secs(30))
                .with_max_retries(2);
            assert!(
                client
                    .transcribe(&upload(), &SttOptions::default())
                    .await
                    .is_err()
            );
            assert_eq!(fake.captured().len(), 1, "{dialect:?}");
        }
        // The generic client keeps its one-shot contract.
        let fake = std::sync::Arc::new(FakeTransport::new(vec![
            FakeTransport::bytes_response(429, b"slow down".to_vec()),
            FakeTransport::bytes_response(200, br#"{"text":"never"}"#.to_vec()),
        ]));
        let client = HttpSttClient::new("generic", "https://h.test/v1", None, "m", fake.clone())
            .unwrap()
            .with_max_retries(2);
        assert!(
            client
                .transcribe(&upload(), &SttOptions::default())
                .await
                .is_err()
        );
        assert_eq!(fake.captured().len(), 1);
    }

    #[tokio::test]
    async fn voxtral_stt_uses_model_language_prompt() {
        let fake = std::sync::Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"text":"  bonjour  ","language":"fr"}),
        )]));
        let client = HttpSttClient::new(
            "mistral",
            "https://api.mistral.ai/v1",
            Some("mistral-key".into()),
            "voxtral-mini-latest",
            fake.clone(),
        )
        .unwrap()
        .with_rest_dialect(RestSttDialect::Mistral);
        let opts = SttOptions {
            model: None,
            language: Some("fr".into()),
            prompt: Some("technical vocabulary".into()),
        };
        let out = client.transcribe(&upload(), &opts).await.unwrap();
        assert_eq!(out.text, "bonjour");
        assert_eq!(out.language.as_deref(), Some("fr"));
        assert_eq!(out.model, "voxtral-mini-latest");
        let captured = fake.captured();
        assert_eq!(
            captured[0].url,
            "https://api.mistral.ai/v1/audio/transcriptions"
        );
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v == "Bearer mistral-key"),
            "headers: {:?}",
            captured[0].headers
        );
        match &captured[0].body {
            HttpBody::Multipart(parts) => {
                assert_eq!(parts[0].name, "file");
                assert_eq!(
                    field_value(parts, "model").as_deref(),
                    Some("voxtral-mini-latest")
                );
                assert_eq!(field_value(parts, "language").as_deref(), Some("fr"));
                assert_eq!(
                    field_value(parts, "prompt").as_deref(),
                    Some("technical vocabulary")
                );
            }
            other => panic!("expected multipart, got {other:?}"),
        }
    }
}
