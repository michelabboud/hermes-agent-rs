//! Gemini text-to-speech provider (HTTP POST
//! `/models/{model}:generateContent` with `x-goog-api-key` auth).
//!
//! Python semantics carried over (`speech/synthesis/providers.py`
//! `_generate_gemini_tts`, `_compose_gemini_tts_prompt`,
//! `_read_gemini_persona_prompt`, `agent/gemini_urls.py`
//! `normalize_gemini_base_url`, `speech/synthesis/delivery.py`
//! `_wrap_pcm_as_wav`):
//! - The API key travels only in the `x-goog-api-key` request header:
//!   never in URLs, errors, or logs. Vendor error bodies are never
//!   echoed; failures name only the HTTP status or a fixed detail.
//! - The persona text comes only from operator-owned configuration
//!   (the factory reads the persona file under the profile root; this
//!   client just composes it). The composed prompt is length-checked
//!   against `max_chars` before any transport call.
//! - The reply's first candidate's first inline audio part (either
//!   `inlineData` or `inline_data`) is base64-decoded to raw PCM,
//!   which is wrapped in a WAV container at a fixed 24 kHz / mono /
//!   16-bit. A declared MIME rate or codec that conflicts with that
//!   shape rejects the reply instead of stamping an invalid WAV.
//! - Automatic Gemini audio-tag rewriting is deferred with the other
//!   auxiliary speech features; the text goes out as composed.
//!
//! The result always reports format `wav`: delivery selects the
//! target container (plan Interfaces).

use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;

use crate::audio::{pcm16le_bytes, pcm16le_from_bytes};
use crate::error::{MediaError, Result};
use crate::transport::{HttpBody, HttpRequest, HttpTransport, join_url, validate_base_url};
use crate::tts::{MAX_TTS_RESPONSE_BYTES, TTS_REQUEST_TIMEOUT, TtsProvider, TtsRequest, TtsResult};

/// Stable provider name reported in results and errors.
pub const PROVIDER_NAME: &str = "gemini";
/// Default Gemini API base URL (native REST, versioned).
pub const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
/// Default Gemini TTS model id.
pub const DEFAULT_MODEL: &str = "gemini-2.5-flash-preview-tts";
/// Default Gemini TTS voice name.
pub const DEFAULT_VOICE: &str = "Kore";
/// Default composed-prompt character cap.
pub const DEFAULT_MAX_CHARS: usize = 32_000;
/// Fixed PCM sample rate (Hz) of Gemini TTS replies.
pub const SAMPLE_RATE: u32 = 24_000;
/// Fixed PCM channel count of Gemini TTS replies.
pub const CHANNELS: u16 = 1;
/// Fixed PCM bits per sample of Gemini TTS replies.
pub const BITS_PER_SAMPLE: u16 = 16;

/// Compose the Gemini prompt from operator persona text and the text
/// to speak (Python `_compose_gemini_tts_prompt`): a nonblank persona
/// (trimmed) precedes the text separated by a blank line; without a
/// persona the text is sent verbatim.
pub fn compose_gemini_prompt(text: &str, persona: &str) -> String {
    let persona = persona.trim();
    if persona.is_empty() {
        text.to_string()
    } else {
        format!("{persona}\n\n{text}")
    }
}

/// The trimmed value, or `default` when blank.
fn nonblank_or_default(value: &str, default: &str) -> String {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        default.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Normalize an operator base URL (Python
/// `normalize_gemini_base_url`): a blank base falls back to
/// [`DEFAULT_BASE_URL`]; the value is validated, an OpenAI-compat
/// `/openai` suffix is dropped so native `generateContent` paths
/// resolve, and a bare `generativelanguage.googleapis.com` host (or
/// its `/v1` form) gains the `/v1beta` version segment. Any other
/// operator base is preserved verbatim (minus trailing slashes).
fn normalize_base_url(base: &str) -> Result<String> {
    let effective = if base.trim().is_empty() {
        DEFAULT_BASE_URL
    } else {
        base
    };
    let validated = validate_base_url(effective)?;
    let stripped: String = validated
        .strip_suffix("/openai")
        .map_or_else(|| validated.clone(), str::to_string);
    if stripped == "https://generativelanguage.googleapis.com"
        || stripped == "http://generativelanguage.googleapis.com"
    {
        return Ok(format!("{stripped}/v1beta"));
    }
    if stripped.ends_with("/v1") && stripped.contains("generativelanguage.googleapis.com") {
        let origin = stripped.strip_suffix("/v1").unwrap_or(&stripped);
        return Ok(format!("{origin}/v1beta"));
    }
    Ok(stripped.to_string())
}

/// Percent-encode one URL path segment: RFC 3986 unreserved bytes
/// pass through, everything else becomes uppercase `%XX` of its
/// UTF-8 bytes (so a configured model id can never alter the path).
fn percent_encode_segment(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(char::from(byte));
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// Reject a declared PCM MIME type that conflicts with the fixed
/// 24 kHz / mono / 16-bit shape (plan footer: never stamp an invalid
/// WAV). An absent or blank MIME type is accepted. Error details are
/// fixed strings — vendor text never reaches an error.
fn validate_pcm_mime(mime: Option<&str>) -> Result<()> {
    let Some(mime) = mime.map(str::trim).filter(|m| !m.is_empty()) else {
        return Ok(());
    };
    let mut parts = mime.split(';');
    let essence = parts.next().unwrap_or("").trim().to_ascii_lowercase();
    if !essence.is_empty()
        && !matches!(
            essence.as_str(),
            "audio/l16" | "audio/pcm" | "audio/x-pcm" | "audio/raw"
        )
    {
        return Err(MediaError::invalid_response(
            PROVIDER_NAME,
            "Gemini TTS returned a non-PCM audio MIME type",
        ));
    }
    for param in parts {
        let Some((name, value)) = param.split_once('=') else {
            continue;
        };
        let name = name.trim().to_ascii_lowercase();
        let value = value.trim();
        match name.as_str() {
            "rate" => {
                if value.parse::<u32>().ok() != Some(SAMPLE_RATE) {
                    return Err(MediaError::invalid_response(
                        PROVIDER_NAME,
                        "Gemini TTS returned a conflicting PCM sample rate",
                    ));
                }
            }
            "codec" => {
                let codec = value.to_ascii_lowercase();
                if !matches!(
                    codec.as_str(),
                    "pcm" | "l16" | "pcm_s16le" | "s16le" | "raw" | "linear16"
                ) {
                    return Err(MediaError::invalid_response(
                        PROVIDER_NAME,
                        "Gemini TTS returned a conflicting PCM codec",
                    ));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Extract `(mime type, base64 data)` from the first candidate's
/// first inline audio part, accepting both `inlineData`/`mimeType`
/// and `inline_data`/`mime_type` spellings. Text parts before the
/// audio part are skipped. Details are fixed strings.
fn extract_inline_audio(payload: &serde_json::Value) -> Result<(Option<String>, String)> {
    let candidates = payload
        .get("candidates")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| {
            MediaError::invalid_response(PROVIDER_NAME, "Gemini TTS returned no candidates")
        })?;
    let first = candidates.first().ok_or_else(|| {
        MediaError::invalid_response(PROVIDER_NAME, "Gemini TTS returned no candidates")
    })?;
    let parts = first
        .get("content")
        .and_then(|content| content.get("parts"))
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| {
            MediaError::invalid_response(PROVIDER_NAME, "Gemini TTS returned no content parts")
        })?;
    for part in parts {
        let Some(inline) = part.get("inlineData").or_else(|| part.get("inline_data")) else {
            continue;
        };
        let mime = inline
            .get("mimeType")
            .or_else(|| inline.get("mime_type"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        let data = inline
            .get("data")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|data| !data.is_empty())
            .ok_or_else(|| {
                MediaError::invalid_response(
                    PROVIDER_NAME,
                    "Gemini TTS inline audio part has no data",
                )
            })?;
        return Ok((mime, data.to_string()));
    }
    Err(MediaError::invalid_response(
        PROVIDER_NAME,
        "Gemini TTS returned no inline audio data",
    ))
}

/// Wrap raw little-endian PCM in a canonical 44-byte WAV header
/// (Python `_wrap_pcm_as_wav`): fixed 24,000 Hz, 1 channel, 16 bits.
fn wrap_pcm_as_wav(pcm: &[u8]) -> Vec<u8> {
    let data_len = u32::try_from(pcm.len()).unwrap_or(u32::MAX);
    let byte_rate = SAMPLE_RATE * u32::from(CHANNELS) * u32::from(BITS_PER_SAMPLE) / 8;
    let block_align = CHANNELS * BITS_PER_SAMPLE / 8;
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36u32.wrapping_add(data_len)).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&CHANNELS.to_le_bytes());
    out.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&BITS_PER_SAMPLE.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm);
    out
}

/// Gemini HTTP TTS client. Constructors do zero I/O; the API key is
/// held privately and sent only as the `x-goog-api-key` header. Blank
/// base/model/voice fall back to the documented defaults and a zero
/// `max_chars` falls back to [`DEFAULT_MAX_CHARS`]; the persona is
/// stored verbatim (composition trims it) and is expected to come
/// only from operator-owned configuration.
pub struct GeminiTts {
    base_url: String,
    api_key: String,
    model: String,
    voice: String,
    persona: String,
    max_chars: usize,
    transport: Arc<dyn HttpTransport>,
}

impl GeminiTts {
    /// Construct with the base URL, API key, model, voice, persona,
    /// composed-prompt character cap and injected transport.
    pub fn new(
        base: &str,
        key: String,
        model: String,
        voice: String,
        persona: String,
        max_chars: usize,
        transport: Arc<dyn HttpTransport>,
    ) -> Result<Self> {
        Ok(Self {
            base_url: normalize_base_url(base)?,
            api_key: key.trim().to_string(),
            model: nonblank_or_default(&model, DEFAULT_MODEL),
            voice: nonblank_or_default(&voice, DEFAULT_VOICE),
            persona,
            max_chars: if max_chars == 0 {
                DEFAULT_MAX_CHARS
            } else {
                max_chars
            },
            transport,
        })
    }
}

#[async_trait::async_trait]
impl TtsProvider for GeminiTts {
    fn name(&self) -> &str {
        PROVIDER_NAME
    }

    fn default_voice(&self) -> Option<&str> {
        Some(&self.voice)
    }

    async fn synthesize(&self, req: &TtsRequest) -> Result<TtsResult> {
        if req.text.trim().is_empty() {
            return Err(MediaError::InvalidArgument("TTS text is empty".into()));
        }
        let composed = compose_gemini_prompt(&req.text, &self.persona);
        let char_count = composed.chars().count();
        if char_count > self.max_chars {
            return Err(MediaError::InvalidArgument(format!(
                "Gemini TTS prompt has {char_count} characters, exceeding the {} character limit",
                self.max_chars
            )));
        }
        let path = format!(
            "/models/{}:generateContent",
            percent_encode_segment(&self.model)
        );
        let mut headers = Vec::new();
        if !self.api_key.is_empty() {
            headers.push(("x-goog-api-key".to_string(), self.api_key.clone()));
        }
        let http_req = HttpRequest {
            method: "POST".to_string(),
            url: join_url(&self.base_url, &path),
            headers,
            body: HttpBody::Json(serde_json::json!({
                "contents": [{"parts": [{"text": composed}]}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {
                        "voiceConfig": {
                            "prebuiltVoiceConfig": {"voiceName": self.voice},
                        },
                    },
                },
            })),
        };
        let resp = tokio::time::timeout(
            TTS_REQUEST_TIMEOUT,
            self.transport
                .execute_limited(&http_req, MAX_TTS_RESPONSE_BYTES),
        )
        .await
        .map_err(|_| MediaError::Transport {
            provider: PROVIDER_NAME.to_string(),
            detail: format!("timed out after {}s", TTS_REQUEST_TIMEOUT.as_secs()),
        })??;
        if resp.status != 200 {
            return Err(MediaError::HttpStatus {
                provider: PROVIDER_NAME.to_string(),
                status: resp.status,
            });
        }
        let payload = resp.json(PROVIDER_NAME)?;
        let (mime, data) = extract_inline_audio(&payload)?;
        validate_pcm_mime(mime.as_deref())?;
        let pcm_raw = BASE64.decode(data.as_bytes()).map_err(|_| {
            MediaError::invalid_response(PROVIDER_NAME, "Gemini TTS returned bad base64 audio")
        })?;
        if pcm_raw.is_empty() {
            return Err(MediaError::invalid_response(
                PROVIDER_NAME,
                "Gemini TTS returned empty audio data",
            ));
        }
        let samples = pcm16le_from_bytes(&pcm_raw).map_err(|_| {
            MediaError::invalid_response(PROVIDER_NAME, "Gemini TTS returned odd-length PCM audio")
        })?;
        let pcm = pcm16le_bytes(&samples);
        Ok(TtsResult {
            audio: wrap_pcm_as_wav(&pcm),
            format: "wav".to_string(),
            provider: PROVIDER_NAME.to_string(),
            model: self.model.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::HttpBody;
    use crate::transport::fake::FakeTransport;
    use crate::tts::TtsProvider;
    use std::sync::Arc;

    fn test_client(fake: Arc<FakeTransport>) -> GeminiTts {
        GeminiTts::new(
            "https://generativelanguage.googleapis.com/v1beta",
            "test-key-secret".to_string(),
            String::new(),
            String::new(),
            String::new(),
            DEFAULT_MAX_CHARS,
            fake,
        )
        .unwrap()
    }

    fn u16_at(bytes: &[u8], offset: usize) -> u16 {
        u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
    }

    fn u32_at(bytes: &[u8], offset: usize) -> u32 {
        u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ])
    }

    #[tokio::test]
    async fn gemini_pcm_is_wrapped_and_key_is_header_only() {
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({
                "candidates": [{
                    "content": {"parts": [
                        {"text": "spoken"},
                        {"inlineData": {
                            "mimeType": "audio/L16;rate=24000",
                            "data": "AQI=",
                        }},
                    ]},
                }],
            }),
        )]));
        let client = test_client(fake.clone());
        let out = client
            .synthesize(&TtsRequest::new("Say hello"))
            .await
            .unwrap();
        assert_eq!(out.format, "wav");
        assert_eq!(out.provider, "gemini");
        assert_eq!(out.model, DEFAULT_MODEL);
        // 44-byte WAV header + the two PCM bytes 01 02.
        assert_eq!(out.audio.len(), 46);
        assert_eq!(&out.audio[0..4], b"RIFF");
        assert_eq!(&out.audio[8..12], b"WAVE");
        assert_eq!(u16_at(&out.audio, 20), 1, "audio format must be PCM");
        assert_eq!(u16_at(&out.audio, 22), 1, "channels must be mono");
        assert_eq!(u32_at(&out.audio, 24), 24_000, "sample rate must be 24 kHz");
        assert_eq!(u16_at(&out.audio, 34), 16, "bits per sample must be 16");
        assert_eq!(&out.audio[44..46], [1u8, 2u8]);
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "POST");
        assert_eq!(
            captured[0].url,
            format!(
                "https://generativelanguage.googleapis.com/v1beta/models/{DEFAULT_MODEL}:generateContent"
            )
        );
        assert!(
            !captured[0].url.contains("test-key-secret"),
            "key must never appear in the URL"
        );
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(n, v)| n == "x-goog-api-key" && v == "test-key-secret"),
            "missing x-goog-api-key header: {:?}",
            captured[0].headers
        );
        match &captured[0].body {
            HttpBody::Json(body) => {
                assert_eq!(body["contents"][0]["parts"][0]["text"], "Say hello");
                assert_eq!(body["generationConfig"]["responseModalities"][0], "AUDIO");
                assert_eq!(
                    body["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]
                        ["voiceName"],
                    "Kore"
                );
            }
            other => panic!("expected JSON body, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn gemini_handles_snake_case_and_rejects_bad_pcm() {
        // Snake-case `inline_data`/`mime_type` is accepted.
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({
                "candidates": [{
                    "content": {"parts": [
                        {"inline_data": {
                            "mime_type": "audio/L16;rate=24000",
                            "data": "AQI=",
                        }},
                    ]},
                }],
            }),
        )]));
        let client = test_client(fake);
        let out = client.synthesize(&TtsRequest::new("hi")).await.unwrap();
        assert_eq!(out.format, "wav");
        assert_eq!(&out.audio[44..46], [1u8, 2u8]);

        // Odd-length PCM (three bytes) is rejected.
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({
                "candidates": [{
                    "content": {"parts": [
                        {"inlineData": {
                            "mimeType": "audio/L16;rate=24000",
                            "data": "AQID",
                        }},
                    ]},
                }],
            }),
        )]));
        let client = test_client(fake);
        assert!(matches!(
            client.synthesize(&TtsRequest::new("hi")).await,
            Err(MediaError::InvalidResponse { .. })
        ));

        // An inline part without data is rejected.
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({
                "candidates": [{
                    "content": {"parts": [
                        {"inlineData": {"mimeType": "audio/L16;rate=24000"}},
                    ]},
                }],
            }),
        )]));
        let client = test_client(fake);
        assert!(matches!(
            client.synthesize(&TtsRequest::new("hi")).await,
            Err(MediaError::InvalidResponse { .. })
        ));

        // No inline audio part at all is rejected.
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({
                "candidates": [{
                    "content": {"parts": [{"text": "only text"}]},
                }],
            }),
        )]));
        let client = test_client(fake);
        assert!(matches!(
            client.synthesize(&TtsRequest::new("hi")).await,
            Err(MediaError::InvalidResponse { .. })
        ));

        // A conflicting declared PCM rate is rejected, not stamped.
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({
                "candidates": [{
                    "content": {"parts": [
                        {"inlineData": {
                            "mimeType": "audio/L16;rate=16000",
                            "data": "AQI=",
                        }},
                    ]},
                }],
            }),
        )]));
        let client = test_client(fake);
        assert!(matches!(
            client.synthesize(&TtsRequest::new("hi")).await,
            Err(MediaError::InvalidResponse { .. })
        ));

        // The composed-character cap is checked before transport.
        let fake = Arc::new(FakeTransport::new(vec![]));
        let client = GeminiTts::new(
            "https://generativelanguage.googleapis.com/v1beta",
            "test-key-secret".to_string(),
            String::new(),
            String::new(),
            String::new(),
            2,
            fake.clone(),
        )
        .unwrap();
        assert!(matches!(
            client.synthesize(&TtsRequest::new("hello")).await,
            Err(MediaError::InvalidArgument(_))
        ));
        assert!(fake.captured().is_empty());
    }
}
