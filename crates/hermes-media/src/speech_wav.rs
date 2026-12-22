//! Offline PCM file helpers and the local Whisper file adapter (S18).
//!
//! [`encode_mono_wav`] / [`decode_mono_wav`] are the canonical mono
//! 16-bit PCM WAV pair shared by playback, push-to-talk and the local
//! STT path. [`LocalFileStt`] adapts any [`LocalStt`] engine to the
//! file-based [`SttProvider`] trait: compatible WAV uploads decode
//! directly, everything else is staged in a private workspace and
//! converted to 16 kHz mono WAV through the S06 speech boundary first.

use std::sync::Arc;

use crate::audio::{STT_SAMPLE_RATE, pcm16le_from_bytes, to_stt_pcm16};
use crate::error::{MediaError, Result};
use crate::ffmpeg::Ffmpeg;
use crate::speech_audio::{MAX_SPEECH_SOURCE_BYTES, SUPPORTED_AUDIO_EXTENSIONS, read_audio_upload};
use crate::stt::{AudioUpload, LocalStt, SttOptions, SttProvider, Transcript};

/// Provider name of [`LocalFileStt`].
pub const LOCAL_FILE_STT_NAME: &str = "local";

/// Whisper-family prompt cap upstream: keep the final 896 characters
/// (Python `command.py::_enforce_prompt_length_limit`).
const LOCAL_PROMPT_MAX_CHARS: usize = 896;

/// Encode mono i16 samples as a standard 44-byte PCM WAV header plus data.
///
/// Sizes are checked: a rate of zero, or data that cannot fit the
/// 32-bit RIFF size fields, is an error rather than a wrapped header.
pub fn encode_mono_wav(samples: &[i16], rate: u32) -> Result<Vec<u8>> {
    if rate == 0 {
        return Err(MediaError::InvalidArgument(
            "sample rate must be >= 1".into(),
        ));
    }
    let overflow =
        || MediaError::InvalidArgument("mono WAV size overflows the RIFF size fields".into());
    let data_len = samples.len().checked_mul(2).ok_or_else(overflow)?;
    let data_len_u32 = u32::try_from(data_len).map_err(|_| overflow())?;
    let riff_size = 36u32.checked_add(data_len_u32).ok_or_else(overflow)?;
    let byte_rate = rate.checked_mul(2).ok_or_else(overflow)?;

    let mut out = Vec::with_capacity(44 + data_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len_u32.to_le_bytes());
    for s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    Ok(out)
}

/// [`MediaError`] for a WAV that is not mono 16-bit PCM.
fn invalid_wav(detail: impl Into<String>) -> MediaError {
    MediaError::InvalidArgument(format!("invalid WAV: {}", detail.into()))
}

/// Decode a mono 16-bit PCM WAV, walking RIFF chunks with checked sizes.
///
/// Only PCM format 1, one channel, 16 bits and a positive sample rate
/// are accepted. Chunk lengths are bounds-checked against the input
/// (overflow, truncation and odd-sized data all refuse), odd-sized
/// chunks are skipped with their pad byte, and a file with no data
/// chunk (metadata only) is refused rather than decoded as silence.
pub fn decode_mono_wav(bytes: &[u8]) -> Result<(u32, Vec<i16>)> {
    if bytes.len() < 12 {
        return Err(invalid_wav("shorter than a RIFF/WAVE header"));
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(invalid_wav("not a RIFF/WAVE file"));
    }

    // (audio format, channels, sample rate, bits per sample)
    let mut format: Option<(u16, u16, u32, u16)> = None;
    let mut offset = 12usize;
    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let body_start = offset
            .checked_add(8)
            .ok_or_else(|| invalid_wav("chunk offset overflows"))?;
        let body_end = body_start
            .checked_add(size)
            .ok_or_else(|| invalid_wav("chunk length overflows"))?;
        if body_end > bytes.len() {
            return Err(invalid_wav("chunk extends past the end of the file"));
        }
        match id {
            b"fmt " => {
                if size < 16 {
                    return Err(invalid_wav("fmt chunk shorter than 16 bytes"));
                }
                let body = &bytes[body_start..body_start + 16];
                format = Some((
                    u16::from_le_bytes([body[0], body[1]]),
                    u16::from_le_bytes([body[2], body[3]]),
                    u32::from_le_bytes([body[4], body[5], body[6], body[7]]),
                    u16::from_le_bytes([body[14], body[15]]),
                ));
            }
            b"data" => {
                let (tag, channels, rate, bits) =
                    format.ok_or_else(|| invalid_wav("data chunk before the fmt chunk"))?;
                if tag != 1 || channels != 1 || bits != 16 || rate == 0 {
                    return Err(invalid_wav(format!(
                        "expected mono 16-bit PCM (format 1), got format {tag}, \
                         {channels} channel(s), {bits} bits at {rate} Hz"
                    )));
                }
                if size % 2 == 1 {
                    return Err(invalid_wav(
                        "data chunk has an odd length for 16-bit samples",
                    ));
                }
                let samples = pcm16le_from_bytes(&bytes[body_start..body_end])?;
                return Ok((rate, samples));
            }
            _ => {}
        }
        // Chunks are padded to an even length.
        offset = body_end
            .checked_add(size & 1)
            .ok_or_else(|| invalid_wav("chunk offset overflows"))?;
    }
    if format.is_none() {
        return Err(invalid_wav("missing fmt chunk"));
    }
    Err(invalid_wav("missing data chunk"))
}

/// Normalize a language hint the way Python `_normalize_local_stt_language`
/// does for local Whisper (reconstructed, the Python tree is absent):
/// trim, lowercase, keep the primary subtag (`en-US` and `en_US` both
/// become `en`), and map blank or `auto` to `None` (auto-detect).
fn normalize_local_language(language: &Option<String>) -> Option<String> {
    let raw = language.as_deref()?.trim().to_ascii_lowercase();
    if raw.is_empty() {
        return None;
    }
    let primary = raw.split(['-', '_']).next().unwrap_or("");
    if primary.is_empty() || primary == "auto" {
        None
    } else {
        Some(primary.to_string())
    }
}

/// Keep the last [`LOCAL_PROMPT_MAX_CHARS`] Unicode characters of `prompt`.
fn capped_prompt_tail(prompt: &str) -> String {
    let count = prompt.chars().count();
    if count <= LOCAL_PROMPT_MAX_CHARS {
        prompt.to_string()
    } else {
        prompt
            .chars()
            .skip(count - LOCAL_PROMPT_MAX_CHARS)
            .collect()
    }
}

/// Options as the engine sees them: normalized language, prompt capped
/// to its final 896 characters (a blank prompt drops to `None`).
fn engine_options(opts: &SttOptions) -> SttOptions {
    SttOptions {
        model: opts.model.clone(),
        language: normalize_local_language(&opts.language),
        prompt: opts
            .prompt
            .as_deref()
            .filter(|p| !p.trim().is_empty())
            .map(capped_prompt_tail),
    }
}

/// Basename of an upload filename for messages (never a directory).
fn upload_display_name(filename: &str) -> String {
    std::path::Path::new(filename)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "audio".to_string())
}

/// True when the upload filename carries a `.silk` suffix. Silk is not
/// on the S06 demuxer whitelist, so it cannot be converted here; it
/// must go through `stt_prepare` with `stt.silk.decoder` configured.
fn has_silk_suffix(filename: &str) -> bool {
    std::path::Path::new(filename)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("silk"))
}

/// Refusal for Silk handed straight to the local adapter.
const SILK_NEEDS_DECODER: &str = "Unsupported format: .silk. Silk audio needs an \
     external decoder: route it through stt_prepare with stt.silk.decoder configured.";

/// Output options for 16 kHz mono 16-bit PCM WAV through the S06 boundary
/// (the same shape `stt_prepare` uses for CAF normalization).
const WAV_16K_MONO_ARGS: [&str; 8] = [
    "-ac",
    "1",
    "-ar",
    "16000",
    "-c:a",
    "pcm_s16le",
    "-map_metadata",
    "-1",
];

/// Fresh owner-only (`0700`) temporary directory for one conversion.
fn private_workspace() -> Result<tempfile::TempDir> {
    let mut builder = tempfile::Builder::new();
    builder.prefix("hermes-local-stt-");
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

/// Staged name for the upload: a fixed stem plus the filename suffix
/// when it is an accepted speech suffix (ffmpeg probes content, so the
/// suffix is only a hint). The caller's file name never becomes a path.
fn staged_source_name(filename: &str) -> String {
    let ext = std::path::Path::new(filename)
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .filter(|e| SUPPORTED_AUDIO_EXTENSIONS.contains(&e.as_str()));
    match ext {
        Some(ext) => format!("source.{ext}"),
        None => "source.audio".to_string(),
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

/// File-based local STT adapter over one [`LocalStt`] engine.
///
/// Compatible mono 16-bit PCM WAV uploads decode directly; anything
/// else is staged in a private workspace, converted to 16 kHz mono WAV
/// through the S06 speech boundary, and decoded. Only owned scratch is
/// touched, and the source is capped at [`MAX_SPEECH_SOURCE_BYTES`].
///
/// The engine runs on the blocking pool behind a one-worker gate held
/// *inside* the blocking closure, so a caller that times out and drops
/// its future cannot let a second call start a concurrent native model
/// load: the queued call waits for the still-running worker.
pub struct LocalFileStt {
    engine: Arc<dyn LocalStt>,
    ffmpeg: Ffmpeg,
    gate: Arc<std::sync::Mutex<()>>,
}

impl LocalFileStt {
    /// Wrap `engine`; `ffmpeg` handles non-WAV conversion through S06.
    pub fn new(engine: Arc<dyn LocalStt>, ffmpeg: Ffmpeg) -> Self {
        Self {
            engine,
            ffmpeg,
            gate: Arc::new(std::sync::Mutex::new(())),
        }
    }

    /// Canonical 16 kHz mono samples for one upload: direct decode for
    /// compatible WAV, S06 conversion for everything else.
    async fn canonical_samples(&self, audio: &AudioUpload) -> Result<Vec<i16>> {
        match decode_mono_wav(&audio.data) {
            Ok((rate, samples)) => to_stt_pcm16(&samples, 1, rate),
            Err(_) => {
                if has_silk_suffix(&audio.filename) {
                    return Err(MediaError::InvalidArgument(SILK_NEEDS_DECODER.into()));
                }
                let wav = self.convert_to_wav(audio).await?;
                let (rate, samples) = decode_mono_wav(&wav)?;
                to_stt_pcm16(&samples, 1, rate)
            }
        }
    }

    /// Stage the upload in a private workspace and convert it to
    /// 16 kHz mono WAV bytes through the S06 boundary.
    async fn convert_to_wav(&self, audio: &AudioUpload) -> Result<Vec<u8>> {
        let workspace = private_workspace()?;
        let staged = workspace.path().join(staged_source_name(&audio.filename));
        write_private_file(&staged, &audio.data).await?;
        let out = workspace.path().join("converted.wav");
        let mut args: Vec<String> = WAV_16K_MONO_ARGS.iter().map(|s| s.to_string()).collect();
        args.push(out.to_string_lossy().into_owned());
        self.ffmpeg.run_speech_ffmpeg(&staged, &args).await?;
        let upload = read_audio_upload(&out, MAX_SPEECH_SOURCE_BYTES).await?;
        Ok(upload.data)
    }
}

#[async_trait::async_trait]
impl SttProvider for LocalFileStt {
    fn name(&self) -> &str {
        LOCAL_FILE_STT_NAME
    }

    async fn transcribe(&self, audio: &AudioUpload, opts: &SttOptions) -> Result<Transcript> {
        if audio.data.is_empty() {
            return Err(MediaError::InvalidArgument("audio upload is empty".into()));
        }
        if audio.data.len() > MAX_SPEECH_SOURCE_BYTES {
            return Err(MediaError::InvalidArgument(format!(
                "File too large: {} is {} bytes; the limit is {MAX_SPEECH_SOURCE_BYTES} bytes",
                upload_display_name(&audio.filename),
                audio.data.len()
            )));
        }
        let samples = self.canonical_samples(audio).await?;
        if samples.is_empty() {
            return Err(MediaError::InvalidArgument("no audio samples".into()));
        }
        let engine_opts = engine_options(opts);
        let engine = self.engine.clone();
        let gate = self.gate.clone();
        tokio::task::spawn_blocking(move || {
            let _guard = gate.lock().unwrap_or_else(|e| e.into_inner());
            engine.transcribe_pcm16(&samples, 1, STT_SAMPLE_RATE, &engine_opts)
        })
        .await
        .map_err(|e| {
            MediaError::invalid_response(
                LOCAL_FILE_STT_NAME,
                format!("transcription worker failed: {e}"),
            )
        })?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stt::{AudioUpload, LocalStt, SttOptions, Transcript};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex};

    /// One RIFF chunk: id, little-endian size, body, even-size pad byte.
    fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len() + 1);
        out.extend_from_slice(id);
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
        if body.len() % 2 == 1 {
            out.push(0);
        }
        out
    }

    /// 16-byte PCM fmt body for the given shape fields.
    fn fmt_body(format: u16, channels: u16, rate: u32, bits: u16) -> Vec<u8> {
        let mut body = Vec::with_capacity(16);
        body.extend_from_slice(&format.to_le_bytes());
        body.extend_from_slice(&channels.to_le_bytes());
        body.extend_from_slice(&rate.to_le_bytes());
        body.extend_from_slice(&(rate * u32::from(channels) * u32::from(bits) / 8).to_le_bytes());
        body.extend_from_slice(&(channels * bits / 8).to_le_bytes());
        body.extend_from_slice(&bits.to_le_bytes());
        body
    }

    /// RIFF/WAVE file from fmt shape fields and raw data bytes.
    fn wav_with(format: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        riff(&[
            chunk(b"fmt ", &fmt_body(format, channels, rate, bits)),
            chunk(b"data", data),
        ])
    }

    /// Wrap already-built chunks in a RIFF/WAVE envelope.
    fn riff(chunks: &[Vec<u8>]) -> Vec<u8> {
        let body_len: usize = chunks.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(12 + body_len);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((4 + body_len) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        for c in chunks {
            out.extend_from_slice(c);
        }
        out
    }

    #[test]
    fn mono_wav_roundtrips_and_rejects_truncated_chunks() {
        let samples = [0i16, -10, 200];
        let encoded = encode_mono_wav(&samples, 16_000).unwrap();
        assert_eq!(encoded.len(), 44 + 6, "44-byte header plus 3 samples");
        assert_eq!(&encoded[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(encoded[4..8].try_into().unwrap()), 42);
        assert_eq!(&encoded[8..12], b"WAVE");
        assert_eq!(
            u32::from_le_bytes(encoded[24..28].try_into().unwrap()),
            16_000
        );
        assert_eq!(
            u32::from_le_bytes(encoded[28..32].try_into().unwrap()),
            32_000
        );
        assert_eq!(u16::from_le_bytes(encoded[32..34].try_into().unwrap()), 2);

        let (rate, decoded) = decode_mono_wav(&encoded).unwrap();
        assert_eq!(rate, 16_000);
        assert_eq!(decoded, samples);

        // Empty audio still roundtrips as a header with a zero data chunk.
        let empty = encode_mono_wav(&[], 8_000).unwrap();
        assert_eq!(decode_mono_wav(&empty).unwrap(), (8_000, Vec::new()));
        assert!(encode_mono_wav(&samples, 0).is_err(), "rate 0 refused");

        // Wrong channel count, format, bit depth and rate all refuse.
        for bad in [
            wav_with(1, 2, 16_000, 16, &[0, 0, 0, 0]),
            wav_with(1, 0, 16_000, 16, &[0, 0]),
            wav_with(3, 1, 16_000, 16, &[0, 0]),
            wav_with(1, 1, 16_000, 8, &[0, 0]),
            wav_with(1, 1, 0, 16, &[0, 0]),
        ] {
            assert!(decode_mono_wav(&bad).is_err(), "bad shape accepted");
        }

        // Length overflow: the data chunk claims far more than the file holds.
        let mut overflow = chunk(b"data", &[0, 0]);
        overflow[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        let overflow = riff(&[chunk(b"fmt ", &fmt_body(1, 1, 16_000, 16)), overflow]);
        assert!(
            decode_mono_wav(&overflow).is_err(),
            "overflowing length accepted"
        );

        // Truncated fmt chunk and odd data length refuse.
        let mut truncated = encoded[..20].to_vec();
        assert!(
            decode_mono_wav(&truncated).is_err(),
            "truncated fmt accepted"
        );
        truncated.truncate(44 + 3);
        assert!(
            decode_mono_wav(&truncated).is_err(),
            "truncated data accepted"
        );
        assert!(
            decode_mono_wav(&wav_with(1, 1, 16_000, 16, &[0, 0, 0])).is_err(),
            "odd data length accepted"
        );

        // Metadata-only files (no data chunk) and non-WAV bytes refuse.
        let metadata_only = riff(&[chunk(b"fmt ", &fmt_body(1, 1, 16_000, 16))]);
        assert!(
            decode_mono_wav(&metadata_only).is_err(),
            "metadata-only accepted"
        );
        assert!(decode_mono_wav(b"RIFF\0\0\0\0WAVE").is_err());
        assert!(decode_mono_wav(b"").is_err());
        assert!(decode_mono_wav(b"not a wav file at all").is_err());
        // Data before fmt refuses: the parser must not guess the shape.
        let reordered = riff(&[
            chunk(b"data", &[0, 0]),
            chunk(b"fmt ", &fmt_body(1, 1, 16_000, 16)),
        ]);
        assert!(
            decode_mono_wav(&reordered).is_err(),
            "data before fmt accepted"
        );

        // An odd-sized unknown chunk before fmt is skipped with its pad byte.
        let with_junk = riff(&[
            chunk(b"JUNK", &[1, 2, 3]),
            chunk(b"fmt ", &fmt_body(1, 1, 16_000, 16)),
            chunk(b"data", &[7, 0, 8, 0]),
        ]);
        assert_eq!(decode_mono_wav(&with_junk).unwrap(), (16_000, vec![7, 8]));
    }

    /// Recorded engine call.
    #[derive(Debug, Clone, PartialEq)]
    struct Recorded {
        samples: Vec<i16>,
        channels: usize,
        sample_rate: u32,
        language: Option<String>,
        prompt: Option<String>,
    }

    /// Fake local engine: records every call, answers fixed text.
    struct FakeLocalStt {
        name: String,
        reply: String,
        calls: Mutex<Vec<Recorded>>,
    }

    impl FakeLocalStt {
        fn new(name: &str, reply: &str) -> Arc<Self> {
            Arc::new(Self {
                name: name.to_string(),
                reply: reply.to_string(),
                calls: Mutex::new(Vec::new()),
            })
        }

        fn calls(&self) -> Vec<Recorded> {
            self.calls.lock().unwrap().clone()
        }
    }

    impl LocalStt for FakeLocalStt {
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
            self.calls.lock().unwrap().push(Recorded {
                samples: samples.to_vec(),
                channels,
                sample_rate,
                language: opts.language.clone(),
                prompt: opts.prompt.clone(),
            });
            Ok(Transcript {
                text: self.reply.clone(),
                language: opts.language.clone(),
                provider: self.name.clone(),
                model: "fake-whisper".into(),
            })
        }
    }

    fn adapter(fake: &Arc<FakeLocalStt>) -> LocalFileStt {
        LocalFileStt::new(fake.clone() as Arc<dyn LocalStt>, Ffmpeg::default())
    }

    #[tokio::test]
    async fn local_file_stt_never_uses_cloud_preparation() {
        let fake = FakeLocalStt::new("fake-local", "hello ears");
        let stt = adapter(&fake);
        assert_eq!(stt.name(), "local");

        let wav = encode_mono_wav(&[0, -10, 200], 16_000).unwrap();
        let upload = AudioUpload::new(wav, "clip.wav", "audio/wav").unwrap();
        let prompt = format!("{}tail", "x".repeat(900));
        let opts = SttOptions {
            model: None,
            language: Some("EN-US".into()),
            prompt: Some(prompt),
        };

        let transcript = stt.transcribe(&upload, &opts).await.unwrap();
        assert_eq!(transcript.text, "hello ears");

        let calls = fake.calls();
        assert_eq!(calls.len(), 1, "exactly one engine call, no chunking");
        let seen = &calls[0];
        assert_eq!(
            seen.samples,
            vec![0, -10, 200],
            "canonical mono samples unchanged"
        );
        assert_eq!(seen.channels, 1);
        assert_eq!(seen.sample_rate, 16_000);
        assert_eq!(
            seen.language.as_deref(),
            Some("en"),
            "primary subtag, lowered"
        );
        let seen_prompt = seen.prompt.clone().expect("prompt passed once");
        assert_eq!(
            seen_prompt.chars().count(),
            896,
            "prompt capped to final 896 chars"
        );
        assert!(
            seen_prompt.ends_with("tail"),
            "the tail is kept: {seen_prompt:?}"
        );
        assert!(seen_prompt.chars().all(|c| c == 'x' || "tail".contains(c)));

        // Auto-detect language and a blank prompt reach the engine as None.
        let auto = SttOptions {
            model: None,
            language: Some("auto".into()),
            prompt: Some("   ".into()),
        };
        stt.transcribe(&upload, &auto).await.unwrap();
        let calls = fake.calls();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].language, None);
        assert_eq!(calls[1].prompt, None);
    }

    #[tokio::test]
    async fn local_file_stt_refuses_empty_oversized_and_silk() {
        let fake = FakeLocalStt::new("fake-local", "never");
        let stt = adapter(&fake);

        let empty = AudioUpload {
            data: Vec::new(),
            filename: "clip.wav".into(),
            content_type: "audio/wav".into(),
        };
        assert!(
            stt.transcribe(&empty, &SttOptions::default())
                .await
                .is_err()
        );

        let mut silk = b"\x02#!SILK_V3".to_vec();
        silk.extend([0u8; 64]);
        let silk = AudioUpload::new(silk, "voice.silk", "audio/silk").unwrap();
        let err = stt
            .transcribe(&silk, &SttOptions::default())
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("silk"), "{err}");

        let big = AudioUpload::new(
            vec![0u8; MAX_SPEECH_SOURCE_BYTES + 1],
            "big.wav",
            "audio/wav",
        )
        .unwrap();
        let err = stt
            .transcribe(&big, &SttOptions::default())
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("File too large"), "{err}");

        assert!(fake.calls().is_empty(), "engine never invoked");
    }

    /// Engine that blocks until released, tracking entry overlap.
    struct BlockingFake {
        entered: AtomicUsize,
        active: AtomicUsize,
        max_active: AtomicUsize,
        released: Mutex<bool>,
        cond: Condvar,
    }

    impl BlockingFake {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                entered: AtomicUsize::new(0),
                active: AtomicUsize::new(0),
                max_active: AtomicUsize::new(0),
                released: Mutex::new(false),
                cond: Condvar::new(),
            })
        }

        fn release(&self) {
            *self.released.lock().unwrap() = true;
            self.cond.notify_all();
        }
    }

    impl LocalStt for BlockingFake {
        fn name(&self) -> &str {
            "blocking-fake"
        }

        fn transcribe_pcm16(
            &self,
            _samples: &[i16],
            _channels: usize,
            _sample_rate: u32,
            _opts: &SttOptions,
        ) -> Result<Transcript> {
            self.entered.fetch_add(1, Ordering::SeqCst);
            let now = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_active.fetch_max(now, Ordering::SeqCst);
            let mut released = self.released.lock().unwrap();
            while !*released {
                released = self.cond.wait(released).unwrap();
            }
            drop(released);
            self.active.fetch_sub(1, Ordering::SeqCst);
            Ok(Transcript {
                text: "done".into(),
                language: None,
                provider: self.name().into(),
                model: "blocking".into(),
            })
        }
    }

    #[tokio::test]
    async fn local_file_stt_serializes_workers_past_caller_timeout() {
        let fake = BlockingFake::new();
        let stt = Arc::new(LocalFileStt::new(
            fake.clone() as Arc<dyn LocalStt>,
            Ffmpeg::default(),
        ));
        let upload = AudioUpload::new(
            encode_mono_wav(&[1, 2, 3], 16_000).unwrap(),
            "clip.wav",
            "audio/wav",
        )
        .unwrap();

        // First caller times out while the engine is still blocked.
        let first = Arc::clone(&stt);
        let first_upload = upload.clone();
        let timed_out = tokio::time::timeout(std::time::Duration::from_millis(200), async move {
            first
                .transcribe(&first_upload, &SttOptions::default())
                .await
        })
        .await;
        assert!(timed_out.is_err(), "first caller must time out");
        assert_eq!(
            fake.entered.load(Ordering::SeqCst),
            1,
            "engine entered once"
        );

        // A second caller queues behind the still-running first worker:
        // dropping the timed-out future must not multiply native loads.
        let second = Arc::clone(&stt);
        let second_upload = upload.clone();
        let handle = tokio::spawn(async move {
            second
                .transcribe(&second_upload, &SttOptions::default())
                .await
        });
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert_eq!(
            fake.entered.load(Ordering::SeqCst),
            1,
            "second call still queued behind the first worker"
        );

        fake.release();
        let transcript = handle.await.unwrap().unwrap();
        assert_eq!(transcript.text, "done");
        assert_eq!(
            fake.max_active.load(Ordering::SeqCst),
            1,
            "workers never overlap"
        );
    }

    /// True when both ffmpeg and ffprobe run on this host.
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

    // ffmpeg-dependent: needs ffmpeg and ffprobe on the host.
    #[tokio::test]
    async fn local_file_stt_converts_non_wav_via_ffmpeg() {
        if !ffmpeg_present() {
            eprintln!("ffmpeg/ffprobe absent on host; conversion test skipped");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let samples: Vec<i16> = (0..8_000)
            .map(|i| (0.5 * (i as f64 / 16.0).sin() * f64::from(i16::MAX)) as i16)
            .collect();
        let wav_path = dir.path().join("tone.wav");
        std::fs::write(&wav_path, encode_mono_wav(&samples, 16_000).unwrap()).unwrap();
        let ogg_path = dir.path().join("tone.ogg");
        let status = std::process::Command::new("ffmpeg")
            .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
            .arg(&wav_path)
            .args(["-c:a", "libvorbis"])
            .arg(&ogg_path)
            .status()
            .unwrap();
        assert!(status.success(), "ffmpeg could not write the ogg fixture");
        let ogg = std::fs::read(&ogg_path).unwrap();

        let fake = FakeLocalStt::new("fake-local", "converted");
        let stt = adapter(&fake);
        let upload = AudioUpload::new(ogg, "tone.ogg", "audio/ogg").unwrap();
        let transcript = stt
            .transcribe(&upload, &SttOptions::default())
            .await
            .unwrap();
        assert_eq!(transcript.text, "converted");

        let calls = fake.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].channels, 1);
        assert_eq!(calls[0].sample_rate, 16_000);
        assert!(
            (7_000..=9_000).contains(&calls[0].samples.len()),
            "0.5 s converted to 16 kHz mono: {} samples",
            calls[0].samples.len()
        );
    }
}
