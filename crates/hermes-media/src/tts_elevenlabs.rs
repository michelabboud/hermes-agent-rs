//! ElevenLabs text-to-speech provider (HTTP POST
//! `/v1/text-to-speech/{voice_id}` with `xi-api-key` auth).
//!
//! Python semantics carried over (`speech/synthesis/providers.py`
//! `_generate_elevenlabs`, `tools/tts_tool.py::_apply_voice_override`):
//! a per-request voice override is trimmed and must be 8–64 ASCII
//! alphanumerics; Ogg/Opus requests use the `opus_48000_64` output
//! format and everything else uses `mp3_44100_128`; speed and
//! instructions are ignored. The configured voice is validated by the
//! same rule at construction so it is always URL-safe.

use std::sync::Arc;

use crate::error::{MediaError, Result};
use crate::transport::{HttpBody, HttpRequest, HttpTransport, join_url, validate_base_url};
use crate::tts::{TtsProvider, TtsRequest, TtsResult, normalize_format};

/// Stable provider name reported in results and errors.
pub const PROVIDER_NAME: &str = "elevenlabs";
/// Default ElevenLabs API base URL (no trailing `/v1`).
pub const DEFAULT_BASE_URL: &str = "https://api.elevenlabs.io";
/// Default ElevenLabs model id.
pub const DEFAULT_MODEL: &str = "eleven_multilingual_v2";
/// Default ElevenLabs voice id.
pub const DEFAULT_VOICE_ID: &str = "pNInz6obpgDQGcFmaJgB";
/// Wire `output_format` for Ogg/Opus requests.
pub const OPUS_OUTPUT_FORMAT: &str = "opus_48000_64";
/// Wire `output_format` for all other requests.
pub const MP3_OUTPUT_FORMAT: &str = "mp3_44100_128";
/// Minimum ElevenLabs voice id length.
pub const MIN_VOICE_ID_LEN: usize = 8;
/// Maximum ElevenLabs voice id length.
pub const MAX_VOICE_ID_LEN: usize = 64;
/// Per-response body cap for synthesis (16 MiB, per plan Interfaces).
pub const MAX_TTS_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

/// ElevenLabs HTTP TTS client. Constructors do zero I/O; the API key is
/// held privately and sent only as the `xi-api-key` header.
pub struct ElevenLabsTts {
    base_url: String,
    api_key: String,
    model: String,
    voice_id: String,
    transport: Arc<dyn HttpTransport>,
}

/// Validate one ElevenLabs voice id (8–64 ASCII alphanumerics).
/// Returns the trimmed id on success.
fn validate_voice_id(voice: &str) -> Result<String> {
    let trimmed = voice.trim();
    let valid = (MIN_VOICE_ID_LEN..=MAX_VOICE_ID_LEN).contains(&trimmed.len())
        && trimmed.bytes().all(|b| b.is_ascii_alphanumeric());
    if valid {
        Ok(trimmed.to_string())
    } else {
        Err(MediaError::InvalidArgument(format!(
            "invalid ElevenLabs voice id {voice:?}: must be {MIN_VOICE_ID_LEN}–{MAX_VOICE_ID_LEN} ASCII alphanumeric characters"
        )))
    }
}

/// Normalize an operator base URL: validate, then strip one trailing
/// `/v1` component so joining `/v1/text-to-speech/...` never doubles it.
/// A blank base falls back to [`DEFAULT_BASE_URL`].
fn normalize_base_url(base: &str) -> Result<String> {
    let effective = if base.trim().is_empty() {
        DEFAULT_BASE_URL
    } else {
        base
    };
    let validated = validate_base_url(effective)?;
    Ok(validated
        .strip_suffix("/v1")
        .map_or(validated.clone(), str::to_string))
}

impl ElevenLabsTts {
    /// Construct with explicit base URL, API key, model, default voice
    /// and injected transport. Blank base/model/voice fall back to the
    /// documented defaults; the configured voice is validated by the
    /// same rule as a per-request override.
    pub fn new(
        base: &str,
        key: String,
        model: String,
        voice: String,
        transport: Arc<dyn HttpTransport>,
    ) -> Result<Self> {
        let model = {
            let trimmed = model.trim();
            if trimmed.is_empty() {
                DEFAULT_MODEL.to_string()
            } else {
                trimmed.to_string()
            }
        };
        let voice_id = if voice.trim().is_empty() {
            DEFAULT_VOICE_ID.to_string()
        } else {
            validate_voice_id(&voice)?
        };
        Ok(Self {
            base_url: normalize_base_url(base)?,
            api_key: key.trim().to_string(),
            model,
            voice_id,
            transport,
        })
    }

    /// Resolve the voice for one request: the trimmed per-request
    /// override when supplied (validated before any HTTP), otherwise
    /// the configured voice.
    fn resolve_voice(&self, req: &TtsRequest) -> Result<String> {
        match &req.voice {
            Some(voice) => validate_voice_id(voice),
            None => Ok(self.voice_id.clone()),
        }
    }

    /// Resolve the model for one request: a nonblank per-request model
    /// when supplied, otherwise the configured model.
    fn resolve_model(&self, req: &TtsRequest) -> String {
        req.model
            .as_deref()
            .map(str::trim)
            .filter(|model| !model.is_empty())
            .map_or_else(|| self.model.clone(), str::to_string)
    }
}

#[async_trait::async_trait]
impl TtsProvider for ElevenLabsTts {
    fn name(&self) -> &str {
        PROVIDER_NAME
    }

    fn default_voice(&self) -> Option<&str> {
        Some(&self.voice_id)
    }

    async fn synthesize(&self, req: &TtsRequest) -> Result<TtsResult> {
        if req.text.trim().is_empty() {
            return Err(MediaError::InvalidArgument("TTS text is empty".into()));
        }
        let voice_id = self.resolve_voice(req)?;
        let format = normalize_format(&req.format)?;
        let (output_format, result_format) = if format == "ogg" || format == "opus" {
            (OPUS_OUTPUT_FORMAT, "ogg")
        } else {
            (MP3_OUTPUT_FORMAT, "mp3")
        };
        let model = self.resolve_model(req);
        let path = format!("/v1/text-to-speech/{voice_id}?output_format={output_format}");
        let mut headers = Vec::new();
        if !self.api_key.is_empty() {
            headers.push(("xi-api-key".to_string(), self.api_key.clone()));
        }
        let http_req = HttpRequest {
            method: "POST".to_string(),
            url: join_url(&self.base_url, &path),
            headers,
            body: HttpBody::Json(serde_json::json!({
                "text": req.text,
                "model_id": model,
            })),
        };
        let resp = self
            .transport
            .execute_limited(&http_req, MAX_TTS_RESPONSE_BYTES)
            .await?;
        resp.require_success(PROVIDER_NAME)?;
        if resp.body.is_empty() {
            return Err(MediaError::invalid_response(
                PROVIDER_NAME,
                "empty audio body",
            ));
        }
        Ok(TtsResult {
            audio: resp.body,
            format: result_format.to_string(),
            provider: PROVIDER_NAME.to_string(),
            model,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::fake::FakeTransport;
    use crate::tts::{TtsProvider, TtsRequest};
    use std::sync::Arc;

    fn test_client(fake: Arc<FakeTransport>) -> ElevenLabsTts {
        ElevenLabsTts::new(
            "https://api.elevenlabs.io",
            "test-key-secret".to_string(),
            "eleven_multilingual_v2".to_string(),
            "pNInz6obpgDQGcFmaJgB".to_string(),
            fake,
        )
        .unwrap()
    }

    #[tokio::test]
    async fn elevenlabs_opus_and_voice_override() {
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            b"OggSfake".to_vec(),
        )]));
        let client = test_client(fake.clone());
        let mut req = TtsRequest::new("hello from elevenlabs");
        req.format = "ogg".to_string();
        req.voice = Some("ABCDEFGH".to_string());
        req.speed = Some(2.0);
        let out = client.synthesize(&req).await.unwrap();
        assert_eq!(out.audio, b"OggSfake");
        assert_eq!(out.format, "ogg");
        assert_eq!(out.provider, "elevenlabs");
        assert_eq!(out.model, "eleven_multilingual_v2");
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "POST");
        assert_eq!(
            captured[0].url,
            "https://api.elevenlabs.io/v1/text-to-speech/ABCDEFGH?output_format=opus_48000_64"
        );
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(n, v)| n == "xi-api-key" && v == "test-key-secret"),
            "missing xi-api-key header: {:?}",
            captured[0].headers
        );
        match &captured[0].body {
            crate::transport::HttpBody::Json(v) => {
                assert_eq!(v["text"], "hello from elevenlabs");
                assert_eq!(v["model_id"], "eleven_multilingual_v2");
                assert!(v.get("speed").is_none(), "speed must be ignored");
            }
            other => panic!("expected JSON body, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn elevenlabs_rejects_invalid_voice_id_before_http() {
        let fake = Arc::new(FakeTransport::new(vec![]));
        let client = test_client(fake.clone());
        let mut req = TtsRequest::new("hello");
        req.voice = Some("bad/voice".to_string());
        let err = client.synthesize(&req).await.unwrap_err();
        assert!(
            matches!(err, crate::error::MediaError::InvalidArgument(_)),
            "expected InvalidArgument, got {err:?}"
        );
        assert!(fake.captured().is_empty());
    }

    #[tokio::test]
    async fn elevenlabs_mp3_uses_configured_voice_and_strips_v1_base() {
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            b"ID3fake".to_vec(),
        )]));
        let client = ElevenLabsTts::new(
            "https://api.elevenlabs.io/v1/",
            "k".to_string(),
            String::new(),
            String::new(),
            fake.clone(),
        )
        .unwrap();
        assert_eq!(client.default_voice(), Some(DEFAULT_VOICE_ID));
        let out = client.synthesize(&TtsRequest::new("hi")).await.unwrap();
        assert_eq!(out.format, "mp3");
        assert_eq!(out.model, DEFAULT_MODEL);
        let captured = fake.captured();
        assert_eq!(
            captured[0].url,
            format!(
                "https://api.elevenlabs.io/v1/text-to-speech/{DEFAULT_VOICE_ID}?output_format=mp3_44100_128"
            )
        );
    }

    #[test]
    fn elevenlabs_rejects_invalid_configured_voice_and_bad_base() {
        let fake = Arc::new(FakeTransport::new(vec![]));
        assert!(matches!(
            ElevenLabsTts::new(
                "https://api.elevenlabs.io",
                "k".to_string(),
                "m".to_string(),
                "bad/voice".to_string(),
                fake.clone(),
            ),
            Err(MediaError::InvalidArgument(_))
        ));
        assert!(matches!(
            ElevenLabsTts::new(
                "ftp://api.elevenlabs.io",
                "k".to_string(),
                "m".to_string(),
                "ABCDEFGH".to_string(),
                fake,
            ),
            Err(MediaError::InvalidArgument(_))
        ));
    }

    #[tokio::test]
    async fn elevenlabs_rejects_non_success_and_empty_audio() {
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            401,
            b"no".to_vec(),
        )]));
        let client = test_client(fake);
        assert!(matches!(
            client.synthesize(&TtsRequest::new("hi")).await,
            Err(MediaError::HttpStatus { status: 401, .. })
        ));
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            Vec::new(),
        )]));
        let client = test_client(fake);
        assert!(matches!(
            client.synthesize(&TtsRequest::new("hi")).await,
            Err(MediaError::InvalidResponse { .. })
        ));
    }
}
