//! Mistral (Voxtral) and xAI text-to-speech providers.
//!
//! Python semantics carried over (`speech/synthesis/providers.py`):
//! - Mistral `_generate_mistral_tts`: POST `/audio/speech` with
//!   `{"model","input","voice_id","response_format"}`; the JSON reply
//!   carries base64 `audio_data`. The wire format follows
//!   `_tts_response_format_from_path` (ogg -> opus, wav, flac, else mp3)
//!   and wire Opus maps back to an `ogg` result format.
//! - xAI `_generate_xai_tts`: POST `/tts` with the minimal
//!   `{"text","voice_id","language"}` body, adding `output_format`,
//!   `speed`, `optimize_streaming_latency` and `text_normalization` only
//!   when they differ from the defaults. Speed/latency are clamped into
//!   the Python bands (`_clamped_number`); a per-request speed overrides
//!   the configured one.
//! - xAI `_apply_xai_auto_speech_tags`: only the deterministic local pass
//!   is ported (`[pause]` between paragraphs and after the first
//!   sentence, whitespace collapsed, text that already carries speech
//!   tags preserved). The Python auxiliary-model rewrite is an
//!   agent-layer concern and is not ported into this media crate; the
//!   local pass is the fallback the Python code itself uses when the
//!   rewrite fails.
//!
//! Both clients share the 16 MiB response cap and 60-second per-request
//! timeout (plan Interfaces) and reject empty audio.

use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;

use crate::error::{MediaError, Result};
use crate::transport::{
    HttpBody, HttpRequest, HttpResponse, HttpTransport, auth_header, join_url, validate_base_url,
};
use crate::tts::{
    MAX_TTS_RESPONSE_BYTES, TTS_REQUEST_TIMEOUT, TtsProvider, TtsRequest, TtsResult,
    normalize_format,
};

/// Stable provider name for Mistral results and errors.
pub const MISTRAL_PROVIDER_NAME: &str = "mistral";
/// Default Mistral API base URL.
pub const DEFAULT_MISTRAL_BASE_URL: &str = "https://api.mistral.ai/v1";
/// Default Mistral Voxtral TTS model id.
pub const DEFAULT_MISTRAL_MODEL: &str = "voxtral-mini-tts-2603";
/// Default Mistral voice id (Paul - Neutral).
pub const DEFAULT_MISTRAL_VOICE_ID: &str = "c69964a6-ab8b-4f8a-9465-ec0925096ec8";
/// Stable provider name for xAI results and errors.
pub const XAI_PROVIDER_NAME: &str = "xai";
/// Default xAI API base URL.
pub const DEFAULT_XAI_BASE_URL: &str = "https://api.x.ai/v1";
/// Default xAI voice id.
pub const DEFAULT_XAI_VOICE_ID: &str = "eve";
/// Default xAI language.
pub const DEFAULT_XAI_LANGUAGE: &str = "en";
/// Default xAI sample rate (Hz).
pub const DEFAULT_XAI_SAMPLE_RATE: u32 = 24000;
/// Default xAI MP3 bit rate (bit/s).
pub const DEFAULT_XAI_BIT_RATE: u32 = 128000;
/// xAI speed clamp lower bound (Python band).
pub const XAI_SPEED_MIN: f32 = 0.7;
/// xAI speed clamp upper bound (Python band).
pub const XAI_SPEED_MAX: f32 = 1.5;
/// xAI speed value omitted from the wire (the API default).
pub const XAI_SPEED_DEFAULT: f32 = 1.0;
/// xAI `optimize_streaming_latency` clamp upper bound (Python band 0..=2).
pub const XAI_MAX_STREAMING_LATENCY: u8 = 2;

/// The trimmed value, or `default` when blank.
fn nonblank_or_default(value: &str, default: &str) -> String {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        default.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Resolve an operator base URL: blank falls back to `default`, then the
/// shared validation (trailing slashes stripped) applies.
fn resolve_base_url(base: &str, default: &str) -> Result<String> {
    validate_base_url(if base.trim().is_empty() {
        default
    } else {
        base
    })
}

/// Reject empty/whitespace-only synthesis text before any HTTP call.
fn check_text(text: &str) -> Result<()> {
    if text.trim().is_empty() {
        return Err(MediaError::InvalidArgument("TTS text is empty".into()));
    }
    Ok(())
}

/// POST under the shared 16 MiB response cap and 60-second timeout.
async fn post_limited(
    provider: &str,
    transport: &Arc<dyn HttpTransport>,
    req: &HttpRequest,
) -> Result<HttpResponse> {
    tokio::time::timeout(
        TTS_REQUEST_TIMEOUT,
        transport.execute_limited(req, MAX_TTS_RESPONSE_BYTES),
    )
    .await
    .map_err(|_| MediaError::Transport {
        provider: provider.to_string(),
        detail: format!("timed out after {}s", TTS_REQUEST_TIMEOUT.as_secs()),
    })?
}

/// Mistral (Voxtral) HTTP TTS client. Constructors do zero I/O; the API
/// key is held privately and sent only as the `Authorization` header.
pub struct MistralTts {
    base_url: String,
    api_key: String,
    model: String,
    voice_id: String,
    transport: Arc<dyn HttpTransport>,
}

impl MistralTts {
    /// Construct with explicit base URL, API key, model, voice and
    /// injected transport. Blank base/model/voice fall back to the
    /// documented defaults.
    pub fn new(
        base: &str,
        key: String,
        model: String,
        voice: String,
        transport: Arc<dyn HttpTransport>,
    ) -> Result<Self> {
        Ok(Self {
            base_url: resolve_base_url(base, DEFAULT_MISTRAL_BASE_URL)?,
            api_key: key.trim().to_string(),
            model: nonblank_or_default(&model, DEFAULT_MISTRAL_MODEL),
            voice_id: nonblank_or_default(&voice, DEFAULT_MISTRAL_VOICE_ID),
            transport,
        })
    }

    /// Wire `response_format` for a normalized requested format
    /// (Python `_tts_response_format_from_path`): ogg/opus -> opus.
    fn wire_format(requested: &str) -> &str {
        match requested {
            "ogg" | "opus" => "opus",
            other => other,
        }
    }
}

#[async_trait::async_trait]
impl TtsProvider for MistralTts {
    fn name(&self) -> &str {
        MISTRAL_PROVIDER_NAME
    }

    fn default_voice(&self) -> Option<&str> {
        Some(&self.voice_id)
    }

    async fn synthesize(&self, req: &TtsRequest) -> Result<TtsResult> {
        check_text(&req.text)?;
        let requested = normalize_format(&req.format)?;
        let wire_format = Self::wire_format(&requested);
        // Wire Opus audio is Ogg-container bytes: report `ogg` back.
        let result_format = if wire_format == "opus" {
            "ogg"
        } else {
            wire_format
        };
        let http_req = HttpRequest {
            method: "POST".to_string(),
            url: join_url(&self.base_url, "/audio/speech"),
            headers: auth_header(&Some(self.api_key.clone())),
            body: HttpBody::Json(serde_json::json!({
                "model": self.model,
                "input": req.text,
                "voice_id": self.voice_id,
                "response_format": wire_format,
            })),
        };
        let resp = post_limited(MISTRAL_PROVIDER_NAME, &self.transport, &http_req).await?;
        resp.require_success(MISTRAL_PROVIDER_NAME)?;
        let payload = resp.json(MISTRAL_PROVIDER_NAME)?;
        let audio_data = payload
            .get("audio_data")
            .and_then(serde_json::Value::as_str)
            .filter(|data| !data.trim().is_empty())
            .ok_or_else(|| {
                MediaError::invalid_response(MISTRAL_PROVIDER_NAME, "empty audio_data")
            })?;
        let audio = BASE64.decode(audio_data).map_err(|e| {
            MediaError::invalid_response(
                MISTRAL_PROVIDER_NAME,
                format!("bad base64 audio_data: {e}"),
            )
        })?;
        if audio.is_empty() {
            return Err(MediaError::invalid_response(
                MISTRAL_PROVIDER_NAME,
                "empty audio body",
            ));
        }
        Ok(TtsResult {
            audio,
            format: result_format.to_string(),
            provider: MISTRAL_PROVIDER_NAME.to_string(),
            model: self.model.clone(),
        })
    }
}

/// xAI synthesis options (Python `tts.xai` section). `speed: None` sends
/// no speed unless a per-request speed overrides it; zero sample/bit
/// rates are omitted from `output_format`.
#[derive(Debug, Clone, PartialEq)]
pub struct XaiTtsOptions {
    /// Voice id (default `eve`).
    pub voice_id: String,
    /// Language code (default `en`).
    pub language: String,
    /// Sample rate in Hz (default 24000).
    pub sample_rate: u32,
    /// MP3 bit rate in bit/s (default 128000; WAV never sends it).
    pub bit_rate: u32,
    /// Configured speed multiplier, clamped to 0.7..=1.5 on the wire.
    pub speed: Option<f32>,
    /// Streaming-latency optimization level, clamped to 0..=2.
    pub optimize_streaming_latency: u8,
    /// Send `text_normalization: true` only when enabled.
    pub text_normalization: bool,
    /// Apply the deterministic local speech-tag pass before sending.
    pub auto_speech_tags: bool,
}

impl Default for XaiTtsOptions {
    fn default() -> Self {
        Self {
            voice_id: DEFAULT_XAI_VOICE_ID.to_string(),
            language: DEFAULT_XAI_LANGUAGE.to_string(),
            sample_rate: DEFAULT_XAI_SAMPLE_RATE,
            bit_rate: DEFAULT_XAI_BIT_RATE,
            speed: None,
            optimize_streaming_latency: 0,
            text_normalization: false,
            auto_speech_tags: false,
        }
    }
}

/// Clamp one optional speed into the xAI band (Python `_clamped_number`
/// with float cast): `None` and NaN stay unset, everything else clamps.
fn clamped_xai_speed(speed: Option<f32>) -> Option<f32> {
    match speed {
        Some(s) if !s.is_nan() => Some(s.clamp(XAI_SPEED_MIN, XAI_SPEED_MAX)),
        _ => None,
    }
}

/// JSON number for a clamped xAI speed. The value round-trips through
/// the shortest f32 decimal so the wire carries `0.7` rather than the
/// f64 widening `0.699999988079071`, which would fall below the API
/// band edge. Clamped speeds are finite, so the parse cannot fail; the
/// widened fallback only guards the theoretical unreachable case.
fn xai_speed_value(speed: f32) -> serde_json::Value {
    let parsed = speed
        .to_string()
        .parse::<f64>()
        .ok()
        .and_then(serde_json::Number::from_f64);
    match parsed {
        Some(number) => serde_json::Value::Number(number),
        None => serde_json::json!(f64::from(speed)),
    }
}

/// xAI HTTP TTS client (`POST /tts`). Constructors do zero I/O; the
/// endpoint has no model knob, so results report an empty model.
pub struct XaiTts {
    base_url: String,
    api_key: String,
    options: XaiTtsOptions,
    transport: Arc<dyn HttpTransport>,
}

impl XaiTts {
    /// Construct with explicit base URL, API key, options and injected
    /// transport. A blank base, voice id or language falls back to the
    /// documented defaults.
    pub fn new(
        base: &str,
        key: String,
        mut options: XaiTtsOptions,
        transport: Arc<dyn HttpTransport>,
    ) -> Result<Self> {
        options.voice_id = nonblank_or_default(&options.voice_id, DEFAULT_XAI_VOICE_ID);
        options.language = nonblank_or_default(&options.language, DEFAULT_XAI_LANGUAGE);
        Ok(Self {
            base_url: resolve_base_url(base, DEFAULT_XAI_BASE_URL)?,
            api_key: key.trim().to_string(),
            options,
            transport,
        })
    }

    /// Build the `/tts` JSON body for one request (pure). Returns the
    /// body plus the result codec (`wav` or `mp3`).
    fn build_body(&self, req: &TtsRequest) -> Result<(serde_json::Value, &'static str)> {
        let requested = normalize_format(&req.format)?;
        let codec = if requested == "wav" { "wav" } else { "mp3" };
        let text = if self.options.auto_speech_tags {
            apply_xai_auto_speech_tags(&req.text)
        } else {
            req.text.clone()
        };
        let mut body = serde_json::json!({
            "text": text,
            "voice_id": self.options.voice_id,
            "language": self.options.language,
        });
        let sample_rate = self.options.sample_rate;
        let bit_rate = self.options.bit_rate;
        if codec != "mp3"
            || sample_rate != DEFAULT_XAI_SAMPLE_RATE
            || bit_rate != DEFAULT_XAI_BIT_RATE
        {
            let mut output_format = serde_json::json!({ "codec": codec });
            if sample_rate != 0 {
                output_format["sample_rate"] = serde_json::json!(sample_rate);
            }
            if codec == "mp3" && bit_rate != 0 {
                output_format["bit_rate"] = serde_json::json!(bit_rate);
            }
            body["output_format"] = output_format;
        }
        // A per-request speed overrides the configured speed.
        let speed = clamped_xai_speed(req.speed.or(self.options.speed));
        if let Some(speed) = speed
            && speed != XAI_SPEED_DEFAULT
        {
            body["speed"] = xai_speed_value(speed);
        }
        let latency = self
            .options
            .optimize_streaming_latency
            .min(XAI_MAX_STREAMING_LATENCY);
        if latency != 0 {
            body["optimize_streaming_latency"] = serde_json::json!(latency);
        }
        if self.options.text_normalization {
            body["text_normalization"] = serde_json::Value::Bool(true);
        }
        Ok((body, codec))
    }
}

#[async_trait::async_trait]
impl TtsProvider for XaiTts {
    fn name(&self) -> &str {
        XAI_PROVIDER_NAME
    }

    fn default_voice(&self) -> Option<&str> {
        Some(&self.options.voice_id)
    }

    async fn synthesize(&self, req: &TtsRequest) -> Result<TtsResult> {
        check_text(&req.text)?;
        let (body, codec) = self.build_body(req)?;
        let http_req = HttpRequest {
            method: "POST".to_string(),
            url: join_url(&self.base_url, "/tts"),
            headers: auth_header(&Some(self.api_key.clone())),
            body: HttpBody::Json(body),
        };
        let resp = post_limited(XAI_PROVIDER_NAME, &self.transport, &http_req).await?;
        resp.require_success(XAI_PROVIDER_NAME)?;
        if resp.body.is_empty() {
            return Err(MediaError::invalid_response(
                XAI_PROVIDER_NAME,
                "empty audio body",
            ));
        }
        Ok(TtsResult {
            audio: resp.body,
            format: codec.to_string(),
            provider: XAI_PROVIDER_NAME.to_string(),
            model: String::new(),
        })
    }
}

/// xAI inline speech tags (Python `_XAI_INLINE_SPEECH_TAGS`).
const XAI_INLINE_SPEECH_TAGS: [&str; 14] = [
    "pause",
    "long-pause",
    "hum-tune",
    "laugh",
    "chuckle",
    "giggle",
    "cry",
    "tsk",
    "tongue-click",
    "lip-smack",
    "breath",
    "inhale",
    "exhale",
    "sigh",
];
/// xAI wrapping speech tags (Python `_XAI_WRAPPING_SPEECH_TAGS`).
const XAI_WRAPPING_SPEECH_TAGS: [&str; 13] = [
    "soft",
    "whisper",
    "loud",
    "build-intensity",
    "decrease-intensity",
    "higher-pitch",
    "lower-pitch",
    "slow",
    "fast",
    "sing-song",
    "singing",
    "laugh-speak",
    "emphasis",
];

/// True when `text` already carries an xAI speech tag: an inline
/// `[tag]` or a wrapping `<tag>`/`</tag>` (case-insensitive, mirroring
/// the Python `_XAI_SPEECH_TAG_RE`).
fn has_xai_speech_tag(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '[' => {
                if let Some(end) = chars[i + 1..].iter().position(|&c| c == ']') {
                    let inner: String = chars[i + 1..i + 1 + end].iter().collect();
                    if XAI_INLINE_SPEECH_TAGS
                        .iter()
                        .any(|tag| tag.eq_ignore_ascii_case(&inner))
                    {
                        return true;
                    }
                }
            }
            '<' => {
                let mut j = i + 1;
                if j < chars.len() && chars[j] == '/' {
                    j += 1;
                }
                let start = j;
                while j < chars.len() && chars[j] != '>' {
                    j += 1;
                }
                if j < chars.len() {
                    let inner: String = chars[start..j].iter().collect();
                    if XAI_WRAPPING_SPEECH_TAGS
                        .iter()
                        .any(|tag| tag.eq_ignore_ascii_case(&inner))
                    {
                        return true;
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    false
}

/// First pass of the Python local tagger: a whitespace run holding at
/// least two newlines (a paragraph break) becomes `" [pause] "`, a run
/// with exactly one newline becomes one space, newline-free runs pass
/// through verbatim.
fn collapse_newline_runs(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_whitespace() {
            let start = i;
            let mut newlines = 0;
            while i < chars.len() && chars[i].is_whitespace() {
                if chars[i] == '\n' {
                    newlines += 1;
                }
                i += 1;
            }
            if newlines >= 2 {
                out.push_str(" [pause] ");
            } else if newlines == 1 {
                out.push(' ');
            } else {
                out.extend(&chars[start..i]);
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

/// Insert `" [pause] "` after the first sentence, mirroring the Python
/// `_XAI_FIRST_SENTENCE_RE` (`^(.{12,120}?[.!?…])\s+(?=\S)`, DOTALL):
/// the shortest prefix of 13..=121 chars ending in `.`/`!`/`?`/`…`
/// that is followed by whitespace and then a non-whitespace char.
fn insert_first_sentence_pause(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let max_prefix = 121.min(chars.len());
    for prefix_len in 13..=max_prefix {
        if !matches!(chars[prefix_len - 1], '.' | '!' | '?' | '…') {
            continue;
        }
        let mut j = prefix_len;
        if j >= chars.len() || !chars[j].is_whitespace() {
            continue;
        }
        while j < chars.len() && chars[j].is_whitespace() {
            j += 1;
        }
        if j >= chars.len() {
            continue;
        }
        let mut out: String = chars[..prefix_len].iter().collect();
        out.push_str(" [pause] ");
        out.extend(&chars[j..]);
        return out;
    }
    text.to_string()
}

/// Collapse every whitespace run of two or more chars to one space and
/// trim the ends (Python `\s{2,}` -> `" "` then `strip()`).
fn collapse_whitespace_runs(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_whitespace() {
            let start = i;
            while i < chars.len() && chars[i].is_whitespace() {
                i += 1;
            }
            if i - start >= 2 {
                out.push(' ');
            } else {
                out.push(chars[start]);
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out.trim().to_string()
}

/// Deterministic local xAI speech tagging (the local pass of Python
/// `_apply_xai_auto_speech_tags`): `[pause]` between paragraphs and,
/// when the text carries no speech tags yet, after the first sentence.
/// Text that already carries tags keeps them (only whitespace
/// normalization and the paragraph pass apply). Blank text is returned
/// unchanged. The Python auxiliary-model rewrite is not ported; this
/// local result is its fallback.
pub fn apply_xai_auto_speech_tags(text: &str) -> String {
    let clean = text.trim();
    if clean.is_empty() {
        return text.to_string();
    }
    let mut local = collapse_newline_runs(clean);
    if !has_xai_speech_tag(&local) {
        local = insert_first_sentence_pause(&local);
    }
    collapse_whitespace_runs(&local)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::fake::FakeTransport;
    use crate::tts::{TtsProvider, TtsRequest};
    use std::sync::Arc;

    fn json_body(resp: &crate::transport::HttpRequest) -> &serde_json::Value {
        match &resp.body {
            crate::transport::HttpBody::Json(v) => v,
            other => panic!("expected JSON body, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn mistral_decodes_audio_data() {
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            br#"{"audio_data":"YXVkaW8="}"#.to_vec(),
        )]));
        let client = MistralTts::new(
            "https://api.mistral.ai/v1",
            "test-key-secret".to_string(),
            String::new(),
            String::new(),
            fake.clone(),
        )
        .unwrap();
        let mut req = TtsRequest::new("hello from mistral");
        req.format = "ogg".to_string();
        let out = client.synthesize(&req).await.unwrap();
        assert_eq!(out.audio, b"audio");
        assert_eq!(out.format, "ogg");
        assert_eq!(out.provider, "mistral");
        assert_eq!(out.model, "voxtral-mini-tts-2603");
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "POST");
        assert_eq!(captured[0].url, "https://api.mistral.ai/v1/audio/speech");
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(n, v)| n.eq_ignore_ascii_case("authorization")
                    && v == "Bearer test-key-secret"),
            "missing bearer header: {:?}",
            captured[0].headers
        );
        let v = json_body(&captured[0]);
        assert_eq!(v["model"], "voxtral-mini-tts-2603");
        assert_eq!(v["input"], "hello from mistral");
        assert_eq!(v["voice_id"], "c69964a6-ab8b-4f8a-9465-ec0925096ec8");
        assert_eq!(v["response_format"], "opus");
        assert!(v.get("instructions").is_none(), "no instructions field");
    }

    #[tokio::test]
    async fn xai_minimal_and_optional_fields() {
        // Minimal default MP3: body is precisely text/voice_id/language.
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            b"ID3fake".to_vec(),
        )]));
        let client = XaiTts::new(
            "https://api.x.ai/v1",
            "test-key-secret".to_string(),
            XaiTtsOptions::default(),
            fake.clone(),
        )
        .unwrap();
        let out = client
            .synthesize(&TtsRequest::new("hello from xai"))
            .await
            .unwrap();
        assert_eq!(out.audio, b"ID3fake");
        assert_eq!(out.format, "mp3");
        assert_eq!(out.provider, "xai");
        let captured = fake.captured();
        assert_eq!(captured[0].url, "https://api.x.ai/v1/tts");
        let v = json_body(&captured[0]);
        let obj = v.as_object().unwrap();
        assert_eq!(obj.len(), 3, "minimal body keys: {obj:?}");
        assert_eq!(v["text"], "hello from xai");
        assert_eq!(v["voice_id"], "eve");
        assert_eq!(v["language"], "en");

        // WAV with overspeed/latency: WAV + 24000 sample rate, speed/latency
        // clamped into the Python bands, and no WAV bit_rate.
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            b"RIFFfake".to_vec(),
        )]));
        let options = XaiTtsOptions {
            speed: Some(0.9),
            optimize_streaming_latency: 5,
            ..XaiTtsOptions::default()
        };
        let client = XaiTts::new(
            "https://api.x.ai/v1",
            "test-key-secret".to_string(),
            options,
            fake.clone(),
        )
        .unwrap();
        let mut req = TtsRequest::new("hello from xai");
        req.format = "wav".to_string();
        req.speed = Some(9.0);
        let out = client.synthesize(&req).await.unwrap();
        assert_eq!(out.format, "wav");
        let captured = fake.captured();
        let v = json_body(&captured[0]);
        assert_eq!(v["output_format"]["codec"], "wav");
        assert_eq!(v["output_format"]["sample_rate"], 24000);
        assert!(
            v["output_format"].get("bit_rate").is_none(),
            "WAV must not carry bit_rate: {v}"
        );
        assert_eq!(v["speed"], 1.5);
        assert_eq!(v["optimize_streaming_latency"], 2);
    }

    #[tokio::test]
    async fn mistral_defaults_and_format_mapping() {
        // Blank base/model/voice -> documented defaults; MP3 stays MP3.
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            br#"{"audio_data":"YXVkaW8="}"#.to_vec(),
        )]));
        let client = MistralTts::new(
            "",
            "k".to_string(),
            String::new(),
            String::new(),
            fake.clone(),
        )
        .unwrap();
        assert_eq!(client.default_voice(), Some(DEFAULT_MISTRAL_VOICE_ID));
        let out = client.synthesize(&TtsRequest::new("hi")).await.unwrap();
        assert_eq!(out.format, "mp3");
        let captured = fake.captured();
        assert_eq!(captured[0].url, "https://api.mistral.ai/v1/audio/speech");
        assert_eq!(json_body(&captured[0])["response_format"], "mp3");

        // FLAC passes through; requested opus reports the ogg container.
        let fake = Arc::new(FakeTransport::new(vec![
            FakeTransport::bytes_response(200, br#"{"audio_data":"YXVkaW8="}"#.to_vec()),
            FakeTransport::bytes_response(200, br#"{"audio_data":"YXVkaW8="}"#.to_vec()),
        ]));
        let client = MistralTts::new(
            "https://api.mistral.ai/v1",
            "k".to_string(),
            "m".to_string(),
            "v".to_string(),
            fake.clone(),
        )
        .unwrap();
        let mut req = TtsRequest::new("hi");
        req.format = "flac".to_string();
        assert_eq!(client.synthesize(&req).await.unwrap().format, "flac");
        req.format = "opus".to_string();
        assert_eq!(client.synthesize(&req).await.unwrap().format, "ogg");
        let captured = fake.captured();
        assert_eq!(json_body(&captured[0])["response_format"], "flac");
        assert_eq!(json_body(&captured[1])["response_format"], "opus");
    }

    #[tokio::test]
    async fn mistral_rejects_bad_payloads_and_status() {
        for body in [
            br"{}".to_vec(),
            br#"{"audio_data":""}"#.to_vec(),
            br#"{"audio_data":"@@not-base64@@"}"#.to_vec(),
            br#"{"audio_data":42}"#.to_vec(),
            b"not json".to_vec(),
        ] {
            let fake = Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
                200, body,
            )]));
            let client = MistralTts::new(
                "https://api.mistral.ai/v1",
                "k".to_string(),
                "m".to_string(),
                "v".to_string(),
                fake,
            )
            .unwrap();
            assert!(
                matches!(
                    client.synthesize(&TtsRequest::new("hi")).await,
                    Err(MediaError::InvalidResponse { .. })
                ),
                "body case should be InvalidResponse"
            );
        }
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            401,
            b"no".to_vec(),
        )]));
        let client = MistralTts::new(
            "https://api.mistral.ai/v1",
            "k".to_string(),
            "m".to_string(),
            "v".to_string(),
            fake,
        )
        .unwrap();
        assert!(matches!(
            client.synthesize(&TtsRequest::new("hi")).await,
            Err(MediaError::HttpStatus { status: 401, .. })
        ));
    }

    #[tokio::test]
    async fn xai_output_format_and_speed_rules() {
        // Non-default MP3 rates are included; config speed is used when
        // the request carries none; text_normalization passes through.
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            b"ID3fake".to_vec(),
        )]));
        let options = XaiTtsOptions {
            sample_rate: 44100,
            bit_rate: 64000,
            speed: Some(0.1),
            text_normalization: true,
            ..XaiTtsOptions::default()
        };
        let client = XaiTts::new("https://api.x.ai/v1", "k".into(), options, fake.clone()).unwrap();
        client.synthesize(&TtsRequest::new("hi")).await.unwrap();
        let v = json_body(&fake.captured()[0]).clone();
        assert_eq!(v["output_format"]["codec"], "mp3");
        assert_eq!(v["output_format"]["sample_rate"], 44100);
        assert_eq!(v["output_format"]["bit_rate"], 64000);
        assert_eq!(v["speed"], 0.7);
        assert_eq!(v["text_normalization"], true);

        // Zero rates are omitted inside output_format.
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            b"RIFFfake".to_vec(),
        )]));
        let options = XaiTtsOptions {
            sample_rate: 0,
            bit_rate: 0,
            ..XaiTtsOptions::default()
        };
        let client = XaiTts::new("https://api.x.ai/v1", "k".into(), options, fake.clone()).unwrap();
        let mut req = TtsRequest::new("hi");
        req.format = "wav".to_string();
        client.synthesize(&req).await.unwrap();
        let v = json_body(&fake.captured()[0]).clone();
        assert_eq!(v["output_format"]["codec"], "wav");
        assert!(v["output_format"].get("sample_rate").is_none());
        assert!(v["output_format"].get("bit_rate").is_none());

        // Speed 1.0 (after clamping) is omitted entirely.
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            b"ID3fake".to_vec(),
        )]));
        let options = XaiTtsOptions {
            speed: Some(1.0),
            ..XaiTtsOptions::default()
        };
        let client = XaiTts::new("https://api.x.ai/v1", "k".into(), options, fake.clone()).unwrap();
        client.synthesize(&TtsRequest::new("hi")).await.unwrap();
        assert!(json_body(&fake.captured()[0]).get("speed").is_none());
    }

    #[tokio::test]
    async fn xai_auto_speech_tags_applied_only_when_enabled() {
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            b"ID3fake".to_vec(),
        )]));
        let options = XaiTtsOptions {
            auto_speech_tags: true,
            ..XaiTtsOptions::default()
        };
        let client = XaiTts::new("https://api.x.ai/v1", "k".into(), options, fake.clone()).unwrap();
        client
            .synthesize(&TtsRequest::new(
                "Welcome to the demo of our new product line. It has many features.",
            ))
            .await
            .unwrap();
        assert_eq!(
            json_body(&fake.captured()[0])["text"],
            "Welcome to the demo of our new product line. [pause] It has many features."
        );

        // Disabled: text goes verbatim, newlines included.
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            b"ID3fake".to_vec(),
        )]));
        let client = XaiTts::new(
            "https://api.x.ai/v1",
            "k".into(),
            XaiTtsOptions::default(),
            fake.clone(),
        )
        .unwrap();
        client
            .synthesize(&TtsRequest::new("One line.\n\nNext paragraph here."))
            .await
            .unwrap();
        assert_eq!(
            json_body(&fake.captured()[0])["text"],
            "One line.\n\nNext paragraph here."
        );
    }

    #[test]
    fn xai_local_speech_tags_match_python() {
        // First-sentence pause (Python test_tts_xai_speech_tags).
        assert_eq!(
            apply_xai_auto_speech_tags(
                "Bonjour Monsieur Talbot. Ceci est un test de réponse vocale."
            ),
            "Bonjour Monsieur Talbot. [pause] Ceci est un test de réponse vocale."
        );
        // Explicit tags are preserved.
        assert_eq!(
            apply_xai_auto_speech_tags("Bonjour. [pause] <whisper>Déjà balisé.</whisper>"),
            "Bonjour. [pause] <whisper>Déjà balisé.</whisper>"
        );
        // Multi-paragraph input gets exactly one pause (regression #29417).
        assert_eq!(
            apply_xai_auto_speech_tags(
                "Welcome to the demo of our new product line.\n\nIt has many features."
            ),
            "Welcome to the demo of our new product line. [pause] It has many features."
        );
        // Single-paragraph input still gets the first-sentence pause.
        assert_eq!(
            apply_xai_auto_speech_tags(
                "Welcome to the demo of our new product line. It has many features."
            ),
            "Welcome to the demo of our new product line. [pause] It has many features."
        );
        // Blank text is returned unchanged; short text gets no pause.
        assert_eq!(apply_xai_auto_speech_tags("  \n "), "  \n ");
        assert_eq!(
            apply_xai_auto_speech_tags("Hi there. You."),
            "Hi there. You."
        );
        // Case-insensitive tag detection suppresses the first-sentence pass.
        assert_eq!(
            apply_xai_auto_speech_tags("Welcome to the demo. [PAUSE] More text here now."),
            "Welcome to the demo. [PAUSE] More text here now."
        );
    }

    #[tokio::test]
    async fn cloud_clients_reject_errors_before_and_after_http() {
        // Empty text is rejected before any HTTP call.
        let fake = Arc::new(FakeTransport::new(vec![]));
        let mistral = MistralTts::new(
            "https://api.mistral.ai/v1",
            "k".into(),
            "m".into(),
            "v".into(),
            fake.clone(),
        )
        .unwrap();
        assert!(matches!(
            mistral.synthesize(&TtsRequest::new("   ")).await,
            Err(MediaError::InvalidArgument(_))
        ));
        let xai = XaiTts::new(
            "https://api.x.ai/v1",
            "k".into(),
            XaiTtsOptions::default(),
            fake.clone(),
        )
        .unwrap();
        assert!(matches!(
            xai.synthesize(&TtsRequest::new("")).await,
            Err(MediaError::InvalidArgument(_))
        ));
        assert!(fake.captured().is_empty());

        // Non-success status and empty audio are typed errors.
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            429,
            b"slow down".to_vec(),
        )]));
        let xai = XaiTts::new(
            "https://api.x.ai/v1",
            "k".into(),
            XaiTtsOptions::default(),
            fake,
        )
        .unwrap();
        assert!(matches!(
            xai.synthesize(&TtsRequest::new("hi")).await,
            Err(MediaError::HttpStatus { status: 429, .. })
        ));
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::bytes_response(
            200,
            Vec::new(),
        )]));
        let xai = XaiTts::new(
            "https://api.x.ai/v1",
            "k".into(),
            XaiTtsOptions::default(),
            fake,
        )
        .unwrap();
        assert!(matches!(
            xai.synthesize(&TtsRequest::new("hi")).await,
            Err(MediaError::InvalidResponse { .. })
        ));

        // Bad base URLs are refused at construction (zero I/O).
        let fake = Arc::new(FakeTransport::new(vec![]));
        assert!(matches!(
            MistralTts::new(
                "ftp://api.mistral.ai/v1",
                "k".into(),
                "m".into(),
                "v".into(),
                fake.clone()
            ),
            Err(MediaError::InvalidArgument(_))
        ));
        assert!(matches!(
            XaiTts::new(
                "ftp://api.x.ai/v1",
                "k".into(),
                XaiTtsOptions::default(),
                fake
            ),
            Err(MediaError::InvalidArgument(_))
        ));
    }
}
