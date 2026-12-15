//! MiniMax text-to-speech provider (HTTP POST to the complete
//! endpoint URL with Bearer auth).
//!
//! Python semantics carried over (`speech/synthesis/providers.py`
//! `_generate_minimax_tts`, `_resolve_minimax_tts_runtime`,
//! `_raise_minimax_api_error`):
//! - The endpoint includes the complete path and may carry a query.
//!   Region/key selection is the resolver's job (S09); the global
//!   default is `https://api.minimax.io/v1/t2a_v2` and the CN default
//!   is `https://api.minimaxi.com/v1/t2a_v2`.
//! - A URL containing `t2a_v2` takes the nested v2 payload and a JSON
//!   reply whose `data.audio` is hex-encoded MP3; `base_resp` must
//!   report `status_code == 0`.
//! - Any other URL takes the flat legacy payload and raw `audio/*`
//!   bytes, accepted only on a 2xx status.
//! - A configured `GroupId` is appended (percent-encoded) only when
//!   the URL does not already carry one.
//! - Speed comes from the MiniMax configuration, never the per-call
//!   request (per-call speed applies to OpenAI-family and xAI).
//!
//! Vendor error bodies are never echoed: failures name the numeric
//! MiniMax `status_code` (or the HTTP status) only. Both paths share
//! the 16 MiB response cap and 60-second timeout (plan Interfaces).

use std::sync::Arc;

use crate::error::{MediaError, Result};
use crate::transport::{
    HttpBody, HttpRequest, HttpResponse, HttpTransport, auth_header, validate_base_url,
};
use crate::tts::{
    MAX_TTS_RESPONSE_BYTES, TTS_REQUEST_TIMEOUT, TtsProvider, TtsRequest, TtsResult,
    normalize_format,
};

/// Stable provider name reported in results and errors.
pub const PROVIDER_NAME: &str = "minimax";
/// Default global MiniMax TTS endpoint (complete path).
pub const DEFAULT_ENDPOINT: &str = "https://api.minimax.io/v1/t2a_v2";
/// Default CN-region MiniMax TTS endpoint (complete path).
pub const DEFAULT_CN_ENDPOINT: &str = "https://api.minimaxi.com/v1/t2a_v2";
/// Default MiniMax model id.
pub const DEFAULT_MODEL: &str = "speech-02-hd";
/// Default MiniMax voice id.
pub const DEFAULT_VOICE_ID: &str = "English_expressive_narrator";
/// Default voice speed multiplier.
pub const DEFAULT_SPEED: f32 = 1.0;
/// Default voice volume.
pub const DEFAULT_VOL: f32 = 1.0;
/// Default voice pitch.
pub const DEFAULT_PITCH: i32 = 0;
/// Default voice emotion.
pub const DEFAULT_EMOTION: &str = "neutral";
/// Default sample rate (Hz).
pub const DEFAULT_SAMPLE_RATE: u32 = 32000;
/// Default MP3 bit rate (bit/s).
pub const DEFAULT_BITRATE: u32 = 128000;
/// Wire audio format for the v2 payload (always MP3).
pub const V2_WIRE_FORMAT: &str = "mp3";
/// Result format reported for v2 audio.
pub const V2_RESULT_FORMAT: &str = "mp3";

/// MiniMax synthesis options (Python `tts.minimax` section). The
/// configured speed is used as-is; per-call `TtsRequest.speed` is
/// ignored for this provider, as upstream does.
#[derive(Debug, Clone, PartialEq)]
pub struct MiniMaxTtsOptions {
    /// Model id (default `speech-02-hd`).
    pub model: String,
    /// Voice id (default `English_expressive_narrator`).
    pub voice_id: String,
    /// Optional `GroupId` scoping value, appended to the endpoint
    /// query only when the endpoint carries none.
    pub group_id: Option<String>,
    /// Voice speed multiplier (default 1.0; non-finite falls back).
    pub speed: f32,
    /// Voice volume (default 1.0; non-finite falls back).
    pub vol: f32,
    /// Voice pitch (default 0).
    pub pitch: i32,
    /// Voice emotion (default `neutral`).
    pub emotion: String,
    /// Sample rate in Hz (default 32000).
    pub sample_rate: u32,
    /// MP3 bit rate in bit/s (default 128000).
    pub bitrate: u32,
}

impl Default for MiniMaxTtsOptions {
    fn default() -> Self {
        Self {
            model: DEFAULT_MODEL.to_string(),
            voice_id: DEFAULT_VOICE_ID.to_string(),
            group_id: None,
            speed: DEFAULT_SPEED,
            vol: DEFAULT_VOL,
            pitch: DEFAULT_PITCH,
            emotion: DEFAULT_EMOTION.to_string(),
            sample_rate: DEFAULT_SAMPLE_RATE,
            bitrate: DEFAULT_BITRATE,
        }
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

/// The trimmed value when nonblank.
fn nonblank(value: &str) -> Option<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// A finite speed/volume, or the vendor default for NaN/infinities
/// (which have no valid JSON representation).
fn finite_or_default(value: f32, default: f32) -> f32 {
    if value.is_finite() { value } else { default }
}

/// Reject empty/whitespace-only synthesis text before any HTTP call.
fn check_text(text: &str) -> Result<()> {
    if text.trim().is_empty() {
        return Err(MediaError::InvalidArgument("TTS text is empty".into()));
    }
    Ok(())
}

/// Percent-encode one query value: RFC 3986 unreserved bytes pass
/// through, everything else becomes uppercase `%XX` of its UTF-8 bytes.
fn percent_encode(value: &str) -> String {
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

/// Append the encoded `GroupId` query parameter when configured and
/// the endpoint does not already carry one (Python checks the raw
/// `GroupId=` substring, so an existing value always survives).
fn append_group_id(endpoint: String, group_id: Option<&str>) -> String {
    let Some(group_id) = group_id.and_then(nonblank) else {
        return endpoint;
    };
    if endpoint.contains("GroupId=") {
        return endpoint;
    }
    let separator = if endpoint.contains('?') { '&' } else { '?' };
    format!("{endpoint}{separator}GroupId={}", percent_encode(&group_id))
}

/// Numeric value of one hex digit.
fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Decode even-length nonempty hex audio (Python `bytes.fromhex`
/// without its whitespace tolerance) into bytes.
fn decode_hex_audio(hex: &str) -> Result<Vec<u8>> {
    let trimmed = hex.trim();
    if trimmed.is_empty() {
        return Err(MediaError::invalid_response(
            PROVIDER_NAME,
            "MiniMax TTS returned empty audio data",
        ));
    }
    if !trimmed.len().is_multiple_of(2) {
        return Err(MediaError::invalid_response(
            PROVIDER_NAME,
            "MiniMax TTS returned odd-length hex audio",
        ));
    }
    let bytes = trimmed.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let mut i = 0;
    while i < bytes.len() {
        let (hi, lo) = (bytes[i], bytes[i + 1]);
        match (hex_value(hi), hex_value(lo)) {
            (Some(hi), Some(lo)) => out.push((hi << 4) | lo),
            _ => {
                return Err(MediaError::invalid_response(
                    PROVIDER_NAME,
                    "MiniMax TTS returned malformed hex audio",
                ));
            }
        }
        i += 2;
    }
    Ok(out)
}

/// The integer `base_resp.status_code` of a MiniMax payload, when it
/// is present as an integer (Python defaults a missing code to -1).
fn minimax_status_code(payload: &serde_json::Value) -> Option<i64> {
    let code = payload.get("base_resp")?.get("status_code")?;
    if let Some(value) = code.as_i64() {
        return Some(value);
    }
    if let Some(value) = code.as_u64() {
        return i64::try_from(value).ok();
    }
    let value = code.as_f64()?;
    if value.fract() == 0.0 && value >= f64::from(i32::MIN) && value <= f64::from(i32::MAX) {
        return Some(value as i64);
    }
    None
}

/// Require `base_resp.status_code == 0` (Python
/// `_raise_minimax_api_error`), naming only the numeric code in the
/// error — never the vendor message or body.
fn check_minimax_api_error(payload: &serde_json::Value) -> Result<()> {
    match minimax_status_code(payload) {
        Some(0) => Ok(()),
        Some(code) => Err(MediaError::invalid_response(
            PROVIDER_NAME,
            format!("MiniMax TTS API error (code {code})"),
        )),
        None => Err(MediaError::invalid_response(
            PROVIDER_NAME,
            "MiniMax TTS API error (code -1): missing base_resp.status_code",
        )),
    }
}

/// Detected result format for a legacy `audio/*` reply: known MIME
/// subtypes map to their container name, anything else falls back
/// to the (already validated) requested format.
fn legacy_result_format(content_type: &str, requested: &str) -> String {
    let mime = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match mime.strip_prefix("audio/") {
        Some("mpeg" | "mp3") => "mp3".to_string(),
        Some("wav" | "wave" | "x-wav" | "vnd.wave") => "wav".to_string(),
        Some("ogg") => "ogg".to_string(),
        Some("opus") => "opus".to_string(),
        Some("flac" | "x-flac") => "flac".to_string(),
        _ => requested.to_string(),
    }
}

/// True when the content type's essence is an `audio/*` type with a
/// nonempty subtype (parameters ignored).
fn is_audio_content_type(content_type: &str) -> bool {
    let mime = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    mime.strip_prefix("audio/")
        .is_some_and(|subtype| !subtype.is_empty())
}

/// MiniMax HTTP TTS client. Constructors do zero I/O; the API key is
/// held privately and sent only as the `Authorization` header. The
/// endpoint is the complete URL (path and query preserved); a blank
/// endpoint falls back to [`DEFAULT_ENDPOINT`].
pub struct MiniMaxTts {
    endpoint: String,
    is_v2: bool,
    api_key: String,
    options: MiniMaxTtsOptions,
    transport: Arc<dyn HttpTransport>,
}

impl MiniMaxTts {
    /// Construct with the complete endpoint URL, API key, options and
    /// injected transport. Blank model/voice/emotion fall back to
    /// their defaults, blank `group_id` becomes `None`, and
    /// non-finite speed/volume fall back to 1.0. A configured
    /// `GroupId` is appended to the endpoint query only when absent.
    pub fn new(
        endpoint: &str,
        key: String,
        mut options: MiniMaxTtsOptions,
        transport: Arc<dyn HttpTransport>,
    ) -> Result<Self> {
        options.model = nonblank_or_default(&options.model, DEFAULT_MODEL);
        options.voice_id = nonblank_or_default(&options.voice_id, DEFAULT_VOICE_ID);
        options.emotion = nonblank_or_default(&options.emotion, DEFAULT_EMOTION);
        options.group_id = options.group_id.as_deref().and_then(nonblank);
        options.speed = finite_or_default(options.speed, DEFAULT_SPEED);
        options.vol = finite_or_default(options.vol, DEFAULT_VOL);
        let effective = if endpoint.trim().is_empty() {
            DEFAULT_ENDPOINT
        } else {
            endpoint
        };
        let validated = validate_base_url(effective)?;
        let endpoint = append_group_id(validated, options.group_id.as_deref());
        let is_v2 = endpoint.contains("t2a_v2");
        Ok(Self {
            endpoint,
            is_v2,
            api_key: key.trim().to_string(),
            options,
            transport,
        })
    }

    /// Build the JSON body for one request (pure): the nested v2
    /// payload on `t2a_v2` URLs, the flat legacy payload elsewhere.
    /// Speed/volume always come from the configured options.
    fn build_body(&self, text: &str) -> serde_json::Value {
        if self.is_v2 {
            serde_json::json!({
                "model": self.options.model,
                "text": text,
                "voice_setting": {
                    "voice_id": self.options.voice_id,
                    "speed": f64::from(self.options.speed),
                    "vol": f64::from(self.options.vol),
                    "pitch": self.options.pitch,
                    "emotion": self.options.emotion,
                },
                "audio_setting": {
                    "sample_rate": self.options.sample_rate,
                    "bitrate": self.options.bitrate,
                    "format": V2_WIRE_FORMAT,
                    "channel": 1,
                },
            })
        } else {
            serde_json::json!({
                "model": self.options.model,
                "text": text,
                "voice_id": self.options.voice_id,
            })
        }
    }

    /// POST under the shared 16 MiB response cap and 60-second timeout.
    async fn post(&self, body: serde_json::Value) -> Result<HttpResponse> {
        let http_req = HttpRequest {
            method: "POST".to_string(),
            url: self.endpoint.clone(),
            headers: auth_header(&Some(self.api_key.clone())),
            body: HttpBody::Json(body),
        };
        tokio::time::timeout(
            TTS_REQUEST_TIMEOUT,
            self.transport
                .execute_limited(&http_req, MAX_TTS_RESPONSE_BYTES),
        )
        .await
        .map_err(|_| MediaError::Transport {
            provider: PROVIDER_NAME.to_string(),
            detail: format!("timed out after {}s", TTS_REQUEST_TIMEOUT.as_secs()),
        })?
    }

    /// Turn a legacy response into a result: nonempty `audio/*`
    /// bytes on 2xx only, with the format detected from the MIME
    /// subtype. A non-audio 2xx answer names the vendor code when
    /// the body is a MiniMax JSON error, and otherwise reports the
    /// unexpected content type — the raw body is never echoed.
    fn legacy_result(&self, resp: HttpResponse, requested: &str) -> Result<TtsResult> {
        let content_type = resp.header("content-type").unwrap_or("").to_string();
        if is_audio_content_type(&content_type) {
            if resp.body.is_empty() {
                return Err(MediaError::invalid_response(
                    PROVIDER_NAME,
                    "empty audio body",
                ));
            }
            return Ok(TtsResult {
                audio: resp.body,
                format: legacy_result_format(&content_type, requested),
                provider: PROVIDER_NAME.to_string(),
                model: self.options.model.clone(),
            });
        }
        if let Ok(payload) = resp.json(PROVIDER_NAME) {
            match minimax_status_code(&payload) {
                Some(0) => {
                    return Err(MediaError::invalid_response(
                        PROVIDER_NAME,
                        "MiniMax TTS returned no audio data",
                    ));
                }
                Some(code) => {
                    return Err(MediaError::invalid_response(
                        PROVIDER_NAME,
                        format!("MiniMax TTS API error (code {code})"),
                    ));
                }
                None => {}
            }
        }
        Err(MediaError::invalid_response(
            PROVIDER_NAME,
            format!(
                "MiniMax TTS returned unexpected Content-Type '{content_type}' ({} bytes)",
                resp.body.len()
            ),
        ))
    }
}

#[async_trait::async_trait]
impl TtsProvider for MiniMaxTts {
    fn name(&self) -> &str {
        PROVIDER_NAME
    }

    fn default_voice(&self) -> Option<&str> {
        Some(&self.options.voice_id)
    }

    async fn synthesize(&self, req: &TtsRequest) -> Result<TtsResult> {
        check_text(&req.text)?;
        let requested = normalize_format(&req.format)?;
        let resp = self.post(self.build_body(&req.text)).await?;
        // Both paths require a 2xx status first: a 401 carrying an
        // audio MIME type is a typed HTTP status error, not audio.
        resp.require_success(PROVIDER_NAME)?;
        if self.is_v2 {
            let payload = resp.json(PROVIDER_NAME)?;
            check_minimax_api_error(&payload)?;
            let hex_audio = payload
                .get("data")
                .and_then(|data| data.get("audio"))
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| {
                    MediaError::invalid_response(
                        PROVIDER_NAME,
                        "MiniMax TTS returned no audio data",
                    )
                })?;
            let audio = decode_hex_audio(hex_audio)?;
            Ok(TtsResult {
                audio,
                format: V2_RESULT_FORMAT.to_string(),
                provider: PROVIDER_NAME.to_string(),
                model: self.options.model.clone(),
            })
        } else {
            self.legacy_result(resp, &requested)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::fake::FakeTransport;
    use crate::transport::{HttpBody, HttpResponse};
    use crate::tts::{TtsProvider, TtsRequest};
    use std::sync::Arc;

    fn resp(status: u16, content_type: &str, body: Vec<u8>) -> HttpResponse {
        HttpResponse {
            status,
            headers: vec![("content-type".to_string(), content_type.to_string())],
            body,
        }
    }

    fn test_client(
        endpoint: &str,
        options: MiniMaxTtsOptions,
        fake: Arc<FakeTransport>,
    ) -> MiniMaxTts {
        MiniMaxTts::new(endpoint, "test-key-secret".to_string(), options, fake).unwrap()
    }

    #[tokio::test]
    async fn minimax_v2_decodes_hex() {
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({
                "base_resp": {"status_code": 0, "status_msg": "ok"},
                "data": {"audio": "616263"},
            }),
        )]));
        let options = MiniMaxTtsOptions {
            group_id: Some("distinct-configured".to_string()),
            ..MiniMaxTtsOptions::default()
        };
        let client = test_client(
            "https://api.minimax.io/v1/t2a_v2?GroupId=existing-group",
            options,
            fake.clone(),
        );
        let mut req = TtsRequest::new("hello minimax");
        // Per-call speed must not override the configured MiniMax speed.
        req.speed = Some(2.0);
        let out = client.synthesize(&req).await.unwrap();
        assert_eq!(out.audio, b"abc");
        assert_eq!(out.format, "mp3");
        assert_eq!(out.provider, "minimax");
        assert_eq!(out.model, "speech-02-hd");

        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "POST");
        // The existing GroupId survives; the distinct configured one is not appended.
        assert_eq!(
            captured[0].url,
            "https://api.minimax.io/v1/t2a_v2?GroupId=existing-group"
        );
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(n, v)| n == "authorization" && v == "Bearer test-key-secret"),
            "missing bearer header: {:?}",
            captured[0].headers
        );
        match &captured[0].body {
            HttpBody::Json(v) => {
                assert_eq!(v["model"], "speech-02-hd");
                assert_eq!(v["text"], "hello minimax");
                assert_eq!(
                    v["voice_setting"]["voice_id"],
                    "English_expressive_narrator"
                );
                assert_eq!(v["voice_setting"]["speed"], 1.0);
                assert_eq!(v["voice_setting"]["vol"], 1.0);
                assert_eq!(v["voice_setting"]["pitch"], 0);
                assert_eq!(v["voice_setting"]["emotion"], "neutral");
                assert_eq!(v["audio_setting"]["sample_rate"], 32000);
                assert_eq!(v["audio_setting"]["bitrate"], 128000);
                assert_eq!(v["audio_setting"]["format"], "mp3");
                assert_eq!(v["audio_setting"]["channel"], 1);
            }
            other => panic!("expected JSON body, got {other:?}"),
        }

        // A configured GroupId is percent-encoded and appended when absent.
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({
                "base_resp": {"status_code": 0},
                "data": {"audio": "616263"},
            }),
        )]));
        let options = MiniMaxTtsOptions {
            group_id: Some("g 1&x".to_string()),
            ..MiniMaxTtsOptions::default()
        };
        let client = test_client("https://api.minimax.io/v1/t2a_v2", options, fake.clone());
        let out = client.synthesize(&TtsRequest::new("hi")).await.unwrap();
        assert_eq!(out.audio, b"abc");
        assert_eq!(
            fake.captured()[0].url,
            "https://api.minimax.io/v1/t2a_v2?GroupId=g%201%26x"
        );
    }

    #[tokio::test]
    async fn minimax_legacy_requires_audio_success() {
        // Legacy endpoint: 200 + audio/mpeg gives the raw bytes as mp3.
        let fake = Arc::new(FakeTransport::new(vec![resp(
            200,
            "audio/mpeg",
            b"ID3legacy".to_vec(),
        )]));
        let client = test_client(
            "https://api.minimax.io/v1/text_to_speech",
            MiniMaxTtsOptions::default(),
            fake.clone(),
        );
        let out = client
            .synthesize(&TtsRequest::new("hello legacy"))
            .await
            .unwrap();
        assert_eq!(out.audio, b"ID3legacy");
        assert_eq!(out.format, "mp3");
        assert_eq!(out.provider, "minimax");
        assert_eq!(out.model, "speech-02-hd");
        match &fake.captured()[0].body {
            HttpBody::Json(v) => {
                assert_eq!(v["model"], "speech-02-hd");
                assert_eq!(v["text"], "hello legacy");
                assert_eq!(v["voice_id"], "English_expressive_narrator");
                assert!(v.get("voice_setting").is_none(), "legacy body is flat");
            }
            other => panic!("expected JSON body, got {other:?}"),
        }

        // Legacy 401 with the same audio MIME is a typed HTTP status error.
        let fake = Arc::new(FakeTransport::new(vec![resp(
            401,
            "audio/mpeg",
            b"ID3legacy".to_vec(),
        )]));
        let client = test_client(
            "https://api.minimax.io/v1/text_to_speech",
            MiniMaxTtsOptions::default(),
            fake,
        );
        assert!(matches!(
            client.synthesize(&TtsRequest::new("hello")).await,
            Err(crate::error::MediaError::HttpStatus { status: 401, .. })
        ));

        // v2 with a nonzero base_resp code errors and names the numeric code
        // without leaking the vendor message.
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({
                "base_resp": {"status_code": 1001, "status_msg": "vendor-secret-detail"},
                "data": {"audio": "616263"},
            }),
        )]));
        let client = test_client(
            "https://api.minimax.io/v1/t2a_v2",
            MiniMaxTtsOptions::default(),
            fake,
        );
        let err = client
            .synthesize(&TtsRequest::new("hello"))
            .await
            .unwrap_err();
        let detail = err.to_string();
        assert!(detail.contains("1001"), "error names code: {detail}");
        assert!(
            !detail.contains("vendor-secret-detail"),
            "error must not leak vendor body: {detail}"
        );
        assert!(matches!(
            err,
            crate::error::MediaError::InvalidResponse { .. }
        ));

        // v2 with malformed (odd-length / non-hex) audio errors.
        for bad in ["abc", "zz12"] {
            let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
                200,
                serde_json::json!({
                    "base_resp": {"status_code": 0},
                    "data": {"audio": bad},
                }),
            )]));
            let client = test_client(
                "https://api.minimax.io/v1/t2a_v2",
                MiniMaxTtsOptions::default(),
                fake,
            );
            assert!(
                matches!(
                    client.synthesize(&TtsRequest::new("hello")).await,
                    Err(crate::error::MediaError::InvalidResponse { .. })
                ),
                "malformed hex {bad} must be InvalidResponse"
            );
        }

        // Legacy JSON answer on 200 is a typed error naming the code only.
        let fake = Arc::new(FakeTransport::new(vec![resp(
            200,
            "application/json",
            serde_json::to_vec(&serde_json::json!({
                "base_resp": {"status_code": 1002, "status_msg": "vendor-secret-detail"},
            }))
            .unwrap(),
        )]));
        let client = test_client(
            "https://api.minimax.io/v1/text_to_speech",
            MiniMaxTtsOptions::default(),
            fake,
        );
        let err = client
            .synthesize(&TtsRequest::new("hello"))
            .await
            .unwrap_err();
        let detail = err.to_string();
        assert!(detail.contains("1002"), "error names code: {detail}");
        assert!(
            !detail.contains("vendor-secret-detail"),
            "error must not leak vendor body: {detail}"
        );
    }

    #[tokio::test]
    async fn minimax_defaults_and_validation() {
        let defaults = MiniMaxTtsOptions::default();
        assert_eq!(defaults.model, "speech-02-hd");
        assert_eq!(defaults.voice_id, "English_expressive_narrator");
        assert_eq!(defaults.group_id, None);
        assert_eq!(defaults.speed, 1.0);
        assert_eq!(defaults.vol, 1.0);
        assert_eq!(defaults.pitch, 0);
        assert_eq!(defaults.emotion, "neutral");
        assert_eq!(defaults.sample_rate, 32000);
        assert_eq!(defaults.bitrate, 128000);

        // Blank endpoint falls back to the global v2 endpoint; no GroupId.
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({
                "base_resp": {"status_code": 0},
                "data": {"audio": "616263"},
            }),
        )]));
        let client = test_client("", MiniMaxTtsOptions::default(), fake.clone());
        assert_eq!(client.default_voice(), Some("English_expressive_narrator"));
        client.synthesize(&TtsRequest::new("hi")).await.unwrap();
        assert_eq!(fake.captured()[0].url, "https://api.minimax.io/v1/t2a_v2");

        // Bad scheme is refused at construction; empty text before any HTTP.
        let fake = Arc::new(FakeTransport::new(vec![]));
        assert!(matches!(
            MiniMaxTts::new(
                "ftp://api.minimax.io/v1/t2a_v2",
                "k".to_string(),
                MiniMaxTtsOptions::default(),
                fake.clone(),
            ),
            Err(crate::error::MediaError::InvalidArgument(_))
        ));
        let client = test_client(
            "https://api.minimax.io/v1/t2a_v2",
            MiniMaxTtsOptions::default(),
            fake.clone(),
        );
        assert!(matches!(
            client.synthesize(&TtsRequest::new("  ")).await,
            Err(crate::error::MediaError::InvalidArgument(_))
        ));
        assert!(fake.captured().is_empty());
    }
}
