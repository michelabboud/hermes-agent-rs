//! Speech delivery staging (plan 07 S11): verify a synthesis result's real
//! container by magic bytes, stage it under an honest extension inside a
//! caller-owned private scratch directory, and convert it to voice-ready
//! Ogg Opus (or to a requested format) through the constrained speech
//! ffmpeg boundary when wanted. Plan 07 S11b adds platform delivery
//! profiles and packing of the final staged parts under those caps.
//!
//! Reconstruction note: the Python references this task names
//! (`speech/audio_container.py::sniff_container`,
//! `speech/synthesis/delivery.py::_repair_ogg_container` /
//! `_OPUS_VOICE_ARGS` / `_finalize_wav_output`,
//! `tools/tts_tool.py::_finalize_voice_delivery`) are not present in this
//! repository, so the behaviour is ported from the plan text and the Rust
//! seams (`Ffmpeg::run_speech_ffmpeg`, `media_files::generated_path`,
//! `TtsResult`). The provider-reported `TtsResult.format` is never trusted:
//! the container is decided by magic bytes alone, an Ogg stream counts as
//! voice only when its beginning-of-stream packet is an OpusHead packet,
//! and unknown or empty audio fails closed.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::Value;
use tokio::io::AsyncReadExt;

use crate::error::{MediaError, Result, reject_foreign_db_path};
use crate::ffmpeg::Ffmpeg;
use crate::media_files::generated_path;
use crate::tts::TtsResult;

/// Audio container detected by magic bytes (plan 07 S11).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioContainer {
    /// Ogg stream whose first packet is an OpusHead packet.
    OggOpus,
    /// Ogg stream whose first packet is a Vorbis identification header.
    OggVorbis,
    /// Ogg stream whose codec could not be verified from the first packet.
    Ogg,
    /// RIFF/WAVE audio.
    Wav,
    /// MP3: an ID3 tag or an MPEG audio frame sync.
    Mp3,
    /// FLAC stream.
    Flac,
    /// ISO-BMFF (MP4/M4A) audio.
    Mp4,
    /// ADTS AAC stream.
    Aac,
    /// AMR (narrowband or wideband) stream.
    Amr,
    /// No recognised audio magic.
    Unknown,
}

impl AudioContainer {
    /// Honest file extension for this container, or `None` for `Unknown`.
    pub fn extension(&self) -> Option<&'static str> {
        match self {
            AudioContainer::OggOpus | AudioContainer::OggVorbis | AudioContainer::Ogg => {
                Some("ogg")
            }
            AudioContainer::Wav => Some("wav"),
            AudioContainer::Mp3 => Some("mp3"),
            AudioContainer::Flac => Some("flac"),
            AudioContainer::Mp4 => Some("mp4"),
            AudioContainer::Aac => Some("aac"),
            AudioContainer::Amr => Some("amr"),
            AudioContainer::Unknown => None,
        }
    }

    /// Whether this container is verified Ogg Opus (voice-note ready).
    pub fn is_voice_opus(&self) -> bool {
        matches!(self, AudioContainer::OggOpus)
    }
}

/// One staged speech audio file. `voice` is true only when the file at
/// `path` was verified as Ogg Opus by magic bytes (OpusHead on the
/// beginning-of-stream packet) — never from a reported format or suffix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedAudio {
    /// Staged file inside the caller's scratch directory.
    pub path: PathBuf,
    /// Verified Ogg Opus suitable for voice delivery.
    pub voice: bool,
}

/// Per-platform size budget for final speech delivery (plan 07 S11b):
/// no delivered file may exceed `max_file_bytes`, and packing groups
/// parts only up to `target_file_bytes`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioDeliveryProfile {
    /// Normalized platform name (`telegram`, `discord`, `default`, ...).
    pub platform: String,
    /// Hard per-file delivery limit in bytes.
    pub max_file_bytes: usize,
    /// Packing target in bytes (a fraction of the hard limit).
    pub target_file_bytes: usize,
}

const MIB: usize = 1024 * 1024;
/// Telegram delivery default (plan Interfaces).
const TELEGRAM_MAX_FILE_BYTES: usize = 50 * MIB;
/// Discord and every other platform's delivery default.
const DEFAULT_MAX_FILE_BYTES: usize = 10 * MIB;
/// Default packing ratio of the hard limit.
const DEFAULT_SAFETY_RATIO: f64 = 0.85;

/// Resolve the delivery profile for `platform` from the `tts` config
/// section (plan 07 S11b). Defaults: Telegram 50 MiB, Discord and
/// everything else 10 MiB, target ratio 0.85. An override at
/// `tts.delivery_profiles.<platform>.{max_file_bytes,safety_ratio}`
/// (falling back to a `default` entry) is accepted field by field: the
/// cap must be a positive integer and the ratio finite in (0, 1];
/// anything else is ignored. A configured cap is clamped to the
/// platform default ceiling — no adapter upload maximum lives in this
/// crate, so the platform default itself is the ceiling an override
/// may not exceed.
pub fn delivery_profile(platform: &str, tts: &Value) -> AudioDeliveryProfile {
    let normalized = platform.trim().to_ascii_lowercase();
    let platform_name = if normalized.is_empty() {
        "default".to_string()
    } else {
        normalized
    };
    let ceiling = if platform_name == "telegram" {
        TELEGRAM_MAX_FILE_BYTES
    } else {
        DEFAULT_MAX_FILE_BYTES
    };
    let mut max_file_bytes = ceiling;
    let mut ratio = DEFAULT_SAFETY_RATIO;
    if let Some(section) = delivery_section(tts, &platform_name) {
        if let Some(configured) = positive_int(section.get("max_file_bytes")) {
            max_file_bytes = configured.min(ceiling);
        }
        if let Some(configured) = valid_ratio(section.get("safety_ratio")) {
            ratio = configured;
        }
    }
    let target_file_bytes = delivery_target(max_file_bytes, ratio);
    AudioDeliveryProfile {
        platform: platform_name,
        max_file_bytes,
        target_file_bytes,
    }
}

/// The `delivery_profiles.<platform>` object (exact key, then a trimmed
/// case-insensitive match, then the same for `default`), if present.
fn delivery_section<'a>(
    tts: &'a Value,
    platform: &str,
) -> Option<&'a serde_json::Map<String, Value>> {
    let profiles = tts.get("delivery_profiles")?.as_object()?;
    for key in [platform, "default"] {
        if let Some(section) = get_ci(profiles, key).and_then(Value::as_object) {
            return Some(section);
        }
    }
    None
}

fn get_ci<'a>(object: &'a serde_json::Map<String, Value>, key: &str) -> Option<&'a Value> {
    object.get(key).or_else(|| {
        object
            .iter()
            .find(|(candidate, _)| candidate.trim().eq_ignore_ascii_case(key))
            .map(|(_, value)| value)
    })
}

/// A positive JSON integer as `usize` (floats, strings, bools, zero and
/// negatives are not accepted).
fn positive_int(value: Option<&Value>) -> Option<usize> {
    let number = value?.as_u64()?;
    if number == 0 {
        return None;
    }
    usize::try_from(number).ok()
}

/// A finite JSON number in (0, 1].
fn valid_ratio(value: Option<&Value>) -> Option<f64> {
    let ratio = value?.as_f64()?;
    if ratio.is_finite() && ratio > 0.0 && ratio <= 1.0 {
        Some(ratio)
    } else {
        None
    }
}

fn delivery_target(max_file_bytes: usize, ratio: f64) -> usize {
    let target = (max_file_bytes as f64 * ratio) as usize;
    if max_file_bytes == 0 {
        0
    } else if target == 0 {
        1
    } else {
        target.min(max_file_bytes)
    }
}

/// Bytes read from the head of a staged file for revalidation. An OpusHead
/// packet sits in the first Ogg page, far below this bound; a head that
/// cannot prove OpusHead never verifies as voice (fail closed).
const HEAD_BYTES: u64 = 128 * 1024;
/// Timeout for the voice conversion itself (plan 07 S11: 30s), independent
/// of the caller's general ffmpeg timeout.
const VOICE_TIMEOUT: Duration = Duration::from_secs(30);

/// Detect an audio container from its leading magic bytes. An Ogg stream
/// is `OggOpus` only when the first packet (assembled from the first page's
/// segment table) starts with `OpusHead`; a Vorbis identification header
/// gives `OggVorbis`; any truncated or other Ogg page gives plain `Ogg`.
pub fn sniff_audio(bytes: &[u8]) -> AudioContainer {
    if bytes.is_empty() {
        return AudioContainer::Unknown;
    }
    if bytes.starts_with(b"OggS") {
        return ogg_container(bytes);
    }
    if is_wav(bytes) {
        return AudioContainer::Wav;
    }
    if bytes.starts_with(b"fLaC") {
        return AudioContainer::Flac;
    }
    if is_mp4(bytes) {
        return AudioContainer::Mp4;
    }
    if bytes.starts_with(b"#!AMR\n") || bytes.starts_with(b"#!AMR-WB\n") {
        return AudioContainer::Amr;
    }
    if is_aac_adts(bytes) {
        return AudioContainer::Aac;
    }
    if is_mp3(bytes) {
        return AudioContainer::Mp3;
    }
    AudioContainer::Unknown
}

fn ogg_container(bytes: &[u8]) -> AudioContainer {
    let Some(&segment_count) = bytes.get(26) else {
        return AudioContainer::Ogg;
    };
    let mut offset = 27usize;
    let mut packet: Vec<u8> = Vec::new();
    let mut complete = false;
    for _ in 0..segment_count {
        let Some(&segment_len) = bytes.get(offset) else {
            return AudioContainer::Ogg;
        };
        offset += 1;
        let end = offset + usize::from(segment_len);
        let Some(segment) = bytes.get(offset..end) else {
            return AudioContainer::Ogg;
        };
        packet.extend_from_slice(segment);
        offset = end;
        if segment_len < 255 {
            complete = true;
            break;
        }
    }
    if !complete {
        return AudioContainer::Ogg;
    }
    if packet.starts_with(b"OpusHead") {
        AudioContainer::OggOpus
    } else if packet.first() == Some(&0x01) && packet.get(1..7) == Some(b"vorbis".as_slice()) {
        AudioContainer::OggVorbis
    } else {
        AudioContainer::Ogg
    }
}

fn is_wav(bytes: &[u8]) -> bool {
    (bytes.starts_with(b"RIFF") || bytes.starts_with(b"RIFX"))
        && bytes.get(8..12) == Some(b"WAVE".as_slice())
}

fn is_mp4(bytes: &[u8]) -> bool {
    // First box: a plausible size followed by the `ftyp` box type.
    let Some(size_bytes) = bytes.get(0..4) else {
        return false;
    };
    let size = u32::from_be_bytes([size_bytes[0], size_bytes[1], size_bytes[2], size_bytes[3]]);
    size >= 8 && bytes.get(4..8) == Some(b"ftyp".as_slice())
}

fn is_aac_adts(bytes: &[u8]) -> bool {
    // 12-bit syncword 0xFFF with the reserved layer bits (00) clear.
    match (bytes.first(), bytes.get(1)) {
        (Some(0xFF), Some(second)) => second & 0xF6 == 0xF0,
        _ => false,
    }
}

fn is_mp3(bytes: &[u8]) -> bool {
    if bytes.starts_with(b"ID3") {
        return true;
    }
    // MPEG audio frame sync: 11 sync bits, a non-reserved version, and a
    // non-reserved layer. ADTS headers share the syncword but carry layer
    // bits 00, and are tested before this check.
    match (bytes.first(), bytes.get(1)) {
        (Some(0xFF), Some(second)) => {
            second & 0xE0 == 0xE0 && (second >> 3) & 0x03 != 0x01 && (second >> 1) & 0x03 != 0x00
        }
        _ => false,
    }
}

/// Requested delivery formats this module can convert to with fixed,
/// allowlisted encoder arguments. Anything else is not attempted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TargetFormat {
    Mp3,
    Wav,
    Flac,
    Ogg,
    Opus,
    M4a,
    Mp4,
    Aac,
}

impl TargetFormat {
    fn from_requested(requested: &str) -> Option<TargetFormat> {
        let normalized = requested
            .trim()
            .trim_start_matches('.')
            .to_ascii_lowercase();
        match normalized.as_str() {
            "mp3" => Some(TargetFormat::Mp3),
            "wav" => Some(TargetFormat::Wav),
            "flac" => Some(TargetFormat::Flac),
            "ogg" => Some(TargetFormat::Ogg),
            "opus" => Some(TargetFormat::Opus),
            "m4a" => Some(TargetFormat::M4a),
            "mp4" => Some(TargetFormat::Mp4),
            "aac" => Some(TargetFormat::Aac),
            _ => None,
        }
    }

    fn extension(&self) -> &'static str {
        match self {
            TargetFormat::Mp3 => "mp3",
            TargetFormat::Wav => "wav",
            TargetFormat::Flac => "flac",
            TargetFormat::Ogg => "ogg",
            TargetFormat::Opus => "opus",
            TargetFormat::M4a => "m4a",
            TargetFormat::Mp4 => "mp4",
            TargetFormat::Aac => "aac",
        }
    }

    /// Container the converted output must sniff as before it is accepted.
    fn expected_container(&self) -> AudioContainer {
        match self {
            TargetFormat::Mp3 => AudioContainer::Mp3,
            TargetFormat::Wav => AudioContainer::Wav,
            TargetFormat::Flac => AudioContainer::Flac,
            TargetFormat::Ogg => AudioContainer::OggVorbis,
            TargetFormat::Opus => AudioContainer::OggOpus,
            TargetFormat::M4a | TargetFormat::Mp4 => AudioContainer::Mp4,
            TargetFormat::Aac => AudioContainer::Aac,
        }
    }

    /// Whether a source already in this container needs no conversion.
    fn matches(&self, container: AudioContainer) -> bool {
        match self {
            TargetFormat::Mp3 => container == AudioContainer::Mp3,
            TargetFormat::Wav => container == AudioContainer::Wav,
            TargetFormat::Flac => container == AudioContainer::Flac,
            // Both Ogg codecs already carry the requested `.ogg` container.
            TargetFormat::Ogg => matches!(
                container,
                AudioContainer::Ogg | AudioContainer::OggVorbis | AudioContainer::OggOpus
            ),
            TargetFormat::Opus => container == AudioContainer::OggOpus,
            TargetFormat::M4a | TargetFormat::Mp4 => container == AudioContainer::Mp4,
            TargetFormat::Aac => container == AudioContainer::Aac,
        }
    }

    /// Fixed conversion options (no caller-supplied encoder, filter, or
    /// argv): every option is on the speech boundary allowlist in
    /// `crate::ffmpeg`, and the output path is appended by the caller.
    fn options(&self) -> Vec<String> {
        let base: &[&str] = &["-map_metadata", "-1"];
        let specific: &[&str] = match self {
            TargetFormat::Mp3 => &["-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3"],
            TargetFormat::Wav => &["-c:a", "pcm_s16le", "-f", "wav"],
            TargetFormat::Flac => &["-c:a", "flac", "-f", "flac"],
            TargetFormat::Ogg => &["-c:a", "libvorbis", "-q:a", "5", "-f", "ogg"],
            TargetFormat::Opus => &["-c:a", "libopus", "-b:a", "48k", "-vbr", "on", "-f", "ogg"],
            TargetFormat::M4a => &["-c:a", "aac", "-b:a", "128k", "-f", "ipod"],
            TargetFormat::Mp4 => &["-c:a", "aac", "-b:a", "128k", "-f", "mp4"],
            TargetFormat::Aac => &["-c:a", "aac", "-b:a", "128k", "-f", "adts"],
        };
        base.iter()
            .chain(specific.iter())
            .map(|s| s.to_string())
            .collect()
    }
}

/// Voice conversion options (plan 07 S11): libopus, mono, 48 kHz, 48k
/// bitrate, VBR on, voip application, compression level 10, Ogg muxer.
fn voice_options() -> Vec<String> {
    [
        "-map_metadata",
        "-1",
        "-c:a",
        "libopus",
        "-ac",
        "1",
        "-ar",
        "48000",
        "-b:a",
        "48k",
        "-vbr",
        "on",
        "-application",
        "voip",
        "-compression_level",
        "10",
        "-f",
        "ogg",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

fn display_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "audio".to_string())
}

/// Ensure the caller-owned scratch directory exists (created owner-only on
/// Unix when missing). An existing non-directory is refused.
async fn ensure_scratch(scratch: &Path) -> Result<()> {
    reject_foreign_db_path(scratch)?;
    match tokio::fs::symlink_metadata(scratch).await {
        Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => Ok(()),
        Ok(_) => Err(MediaError::InvalidArgument(format!(
            "speech scratch is not a directory: {}",
            display_name(scratch)
        ))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                let mut builder = std::fs::DirBuilder::new();
                builder.recursive(true).mode(0o700);
                builder.create(scratch).map_err(|e| {
                    MediaError::Io(format!(
                        "create speech scratch {}: {}",
                        display_name(scratch),
                        e.kind()
                    ))
                })?;
            }
            #[cfg(not(unix))]
            {
                tokio::fs::create_dir_all(scratch).await.map_err(|e| {
                    MediaError::Io(format!(
                        "create speech scratch {}: {}",
                        display_name(scratch),
                        e.kind()
                    ))
                })?;
            }
            Ok(())
        }
        Err(e) => Err(MediaError::Io(format!(
            "inspect speech scratch {}: {}",
            display_name(scratch),
            e.kind()
        ))),
    }
}

async fn read_head(path: &Path) -> Result<Vec<u8>> {
    let file = tokio::fs::File::open(path).await.map_err(|e| {
        MediaError::Io(format!(
            "open staged audio {}: {}",
            display_name(path),
            e.kind()
        ))
    })?;
    let mut head = Vec::new();
    file.take(HEAD_BYTES)
        .read_to_end(&mut head)
        .await
        .map_err(|e| {
            MediaError::Io(format!(
                "read staged audio {}: {}",
                display_name(path),
                e.kind()
            ))
        })?;
    Ok(head)
}

/// Remove a file this module staged. The scratch directory belongs to the
/// caller, which sweeps it; a failed removal here cannot mislabel audio.
async fn remove_staged(path: &Path) {
    let _ = tokio::fs::remove_file(path).await;
}

/// Attempt one constrained conversion. On success the converted path is
/// returned after re-sniffing its head as `expected`; on any failure
/// (missing or failed converter, unusable output) `Err(())` is returned
/// and the caller keeps the original file with its honest extension. The
/// fallback is the surfaced handling, never a hidden pass: the returned
/// `StagedAudio` reports the original container and `voice=false` unless
/// the original itself verified as Ogg Opus.
async fn try_convert(
    ffmpeg: &Ffmpeg,
    input: &Path,
    scratch: &Path,
    extension: &str,
    options: &[String],
    expected: AudioContainer,
) -> std::result::Result<PathBuf, ()> {
    let output = generated_path(scratch, "speech", extension).map_err(|_| ())?;
    let mut args: Vec<String> = options.to_vec();
    args.push(output.to_string_lossy().into_owned());
    if ffmpeg.run_speech_ffmpeg(input, &args).await.is_err() {
        remove_staged(&output).await;
        return Err(());
    }
    let verified = match read_head(&output).await {
        Ok(head) => !head.is_empty() && sniff_audio(&head) == expected,
        Err(_) => false,
    };
    if verified {
        Ok(output)
    } else {
        remove_staged(&output).await;
        Err(())
    }
}

/// Stage one synthesis result for delivery (plan 07 S11).
///
/// The container is detected by magic bytes only; the provider-reported
/// format and any suffix are ignored. Empty or unrecognised audio fails
/// closed. The file is written under a unique name inside `scratch`
/// (created owner-only when missing) with the honest extension.
///
/// When `want_voice` is set, a verified Ogg Opus source is retained as
/// voice; any other container is converted with libopus (mono, 48 kHz,
/// 48k, VBR on, voip, compression level 10, 30s timeout) and revalidated
/// before `voice=true`. A missing or failed converter keeps the original
/// file with `voice=false`.
///
/// Otherwise the audio is converted to `requested_format` when that
/// format is a supported target and differs from the detected container;
/// a failed conversion keeps the original playable file. No encoder name,
/// filter, or argv is ever taken from the arguments.
pub async fn stage_speech_audio(
    scratch: &Path,
    audio: TtsResult,
    want_voice: bool,
    requested_format: &str,
    ffmpeg: &Ffmpeg,
) -> Result<StagedAudio> {
    if audio.audio.is_empty() {
        return Err(MediaError::InvalidArgument("speech audio is empty".into()));
    }
    let container = sniff_audio(&audio.audio);
    let Some(extension) = container.extension() else {
        return Err(MediaError::InvalidArgument(
            "unrecognized speech audio container".into(),
        ));
    };
    ensure_scratch(scratch).await?;
    let original = generated_path(scratch, "speech", extension)?;
    tokio::fs::write(&original, &audio.audio)
        .await
        .map_err(|e| {
            MediaError::Io(format!(
                "write staged speech audio {}: {}",
                display_name(&original),
                e.kind()
            ))
        })?;
    let verified_voice = container.is_voice_opus();

    if want_voice {
        if verified_voice {
            return Ok(StagedAudio {
                path: original,
                voice: true,
            });
        }
        let mut voice_ffmpeg = ffmpeg.clone();
        voice_ffmpeg.timeout = VOICE_TIMEOUT;
        return Ok(
            match try_convert(
                &voice_ffmpeg,
                &original,
                scratch,
                "ogg",
                &voice_options(),
                AudioContainer::OggOpus,
            )
            .await
            {
                Ok(converted) => {
                    remove_staged(&original).await;
                    StagedAudio {
                        path: converted,
                        voice: true,
                    }
                }
                Err(()) => StagedAudio {
                    path: original,
                    voice: false,
                },
            },
        );
    }

    let Some(target) = TargetFormat::from_requested(requested_format) else {
        return Ok(StagedAudio {
            path: original,
            voice: verified_voice,
        });
    };
    if target.matches(container) {
        return Ok(StagedAudio {
            path: original,
            voice: verified_voice,
        });
    }
    Ok(
        match try_convert(
            ffmpeg,
            &original,
            scratch,
            target.extension(),
            &target.options(),
            target.expected_container(),
        )
        .await
        {
            Ok(converted) => {
                let voice = target.expected_container().is_voice_opus();
                remove_staged(&original).await;
                StagedAudio {
                    path: converted,
                    voice,
                }
            }
            Err(()) => StagedAudio {
                path: original,
                voice: verified_voice,
            },
        },
    )
}

/// Outcome of one packing attempt over a same-suffix, same-voice group.
enum PackOutcome {
    /// Members combined into one verified file within the target.
    Combined(StagedAudio),
    /// Concat verified but the output exceeds the target: split the
    /// group in half and retry each half.
    Oversize,
    /// Concat unavailable, ineligible, or unverifiable: keep members.
    Keep,
}

/// Pack final staged speech parts under a delivery profile (plan 07 S11b).
///
/// Empty input is refused, and every part is measured before any
/// concatenation: a part above the hard limit stops the whole invocation
/// with a `Final-encoded TTS chunk exceeds ... delivery limit` error and
/// delivers no paths. Adjacent parts with the same suffix and voice flag
/// are greedily grouped under the target; a group is concatenated through
/// [`Ffmpeg::concat_speech_audio`] (owned scratch files only) and the
/// output is rechecked by magic bytes and size before it replaces its
/// members. A failed or unverifiable concat keeps the members; a verified
/// but oversize concat splits the group in half and retries each half
/// through a work queue, preserving order. The returned flag is true
/// only when at least one group actually combined. Consumed member files
/// are removed from `scratch` on a successful combine; `scratch` itself
/// stays caller-owned.
pub async fn pack_speech_audio(
    scratch: &Path,
    chunks: Vec<StagedAudio>,
    profile: &AudioDeliveryProfile,
    ffmpeg: &Ffmpeg,
) -> Result<(Vec<StagedAudio>, bool)> {
    if chunks.is_empty() {
        return Err(MediaError::InvalidArgument(
            "no staged speech audio to pack".into(),
        ));
    }
    if profile.max_file_bytes == 0 {
        return Err(MediaError::InvalidArgument(
            "speech delivery limit must be at least 1 byte".into(),
        ));
    }
    let hard = profile.max_file_bytes as u64;
    let target = if profile.target_file_bytes == 0 {
        hard
    } else {
        (profile.target_file_bytes as u64).min(hard)
    };
    ensure_scratch(scratch).await?;

    // Measure and reject over-limit parts before any concatenation, so a
    // failed invocation delivers no paths at all.
    let mut sized: Vec<(StagedAudio, u64)> = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let meta = tokio::fs::metadata(&chunk.path).await.map_err(|e| {
            MediaError::Io(format!(
                "inspect staged speech audio {}: {}",
                display_name(&chunk.path),
                e.kind()
            ))
        })?;
        if !meta.is_file() {
            return Err(MediaError::InvalidArgument(format!(
                "staged speech audio is not a regular file: {}",
                display_name(&chunk.path)
            )));
        }
        if meta.len() > hard {
            return Err(MediaError::InvalidArgument(format!(
                "Final-encoded TTS chunk exceeds the delivery limit: {} is {} bytes (limit {} bytes)",
                display_name(&chunk.path),
                meta.len(),
                hard
            )));
        }
        if meta.len() == 0 {
            return Err(MediaError::InvalidArgument(format!(
                "staged speech audio is empty: {}",
                display_name(&chunk.path)
            )));
        }
        sized.push((chunk, meta.len()));
    }

    // Greedy adjacent grouping by (suffix, voice) under the target.
    let mut queue: VecDeque<Vec<(StagedAudio, u64)>> = VecDeque::new();
    let mut iter = sized.into_iter();
    if let Some(first) = iter.next() {
        let mut group = vec![first];
        let mut total = group[0].1;
        for part in iter {
            let same_kind = suffix_key(&part.0.path) == suffix_key(&group[0].0.path)
                && part.0.voice == group[0].0.voice;
            if same_kind && total.saturating_add(part.1) <= target {
                total = total.saturating_add(part.1);
                group.push(part);
            } else {
                queue.push_back(std::mem::take(&mut group));
                total = part.1;
                group = vec![part];
            }
        }
        queue.push_back(group);
    }

    let mut packed: Vec<StagedAudio> = Vec::new();
    let mut combined_any = false;
    while let Some(group) = queue.pop_front() {
        if group.len() == 1 {
            if let Some((staged, _)) = group.into_iter().next() {
                packed.push(staged);
            }
            continue;
        }
        match try_pack_group(scratch, &group, hard, target, ffmpeg).await {
            PackOutcome::Combined(staged) => {
                combined_any = true;
                packed.push(staged);
            }
            PackOutcome::Oversize => {
                let mid = group.len() / 2;
                let (left, right) = group.split_at(mid);
                queue.push_front(right.to_vec());
                queue.push_front(left.to_vec());
            }
            PackOutcome::Keep => {
                packed.extend(group.into_iter().map(|(staged, _)| staged));
            }
        }
    }
    Ok((packed, combined_any))
}

fn suffix_key(path: &Path) -> Option<String> {
    path.extension()
        .map(|ext| ext.to_string_lossy().to_ascii_lowercase())
}

/// Attempt to combine one group through the owned-scratch concat
/// boundary, then verify the output by container magic and size.
async fn try_pack_group(
    scratch: &Path,
    group: &[(StagedAudio, u64)],
    hard: u64,
    target: u64,
    ffmpeg: &Ffmpeg,
) -> PackOutcome {
    let Some(suffix) = suffix_key(&group[0].0.path) else {
        return PackOutcome::Keep;
    };
    let first_head = match read_head(&group[0].0.path).await {
        Ok(head) if !head.is_empty() => head,
        _ => return PackOutcome::Keep,
    };
    let expected = sniff_audio(&first_head);
    if expected == AudioContainer::Unknown {
        return PackOutcome::Keep;
    }
    for (staged, _) in &group[1..] {
        match read_head(&staged.path).await {
            Ok(head) if sniff_audio(&head) == expected => {}
            _ => return PackOutcome::Keep,
        }
    }
    let output = match generated_path(scratch, "speech", &suffix) {
        Ok(path) => path,
        Err(_) => return PackOutcome::Keep,
    };
    let inputs: Vec<PathBuf> = group
        .iter()
        .map(|(staged, _)| staged.path.clone())
        .collect();
    if ffmpeg
        .concat_speech_audio(scratch, &inputs, &output, hard)
        .await
        .is_err()
    {
        remove_staged(&output).await;
        return PackOutcome::Keep;
    }
    let verified = match tokio::fs::metadata(&output).await {
        Ok(meta) if meta.is_file() && meta.len() > 0 && meta.len() <= hard => {
            match read_head(&output).await {
                Ok(head) => {
                    (!head.is_empty() && sniff_audio(&head) == expected).then_some(meta.len())
                }
                Err(_) => None,
            }
        }
        _ => None,
    };
    let Some(output_len) = verified else {
        remove_staged(&output).await;
        return PackOutcome::Keep;
    };
    if output_len > target {
        remove_staged(&output).await;
        return PackOutcome::Oversize;
    }
    for staged_path in &inputs {
        remove_staged(staged_path).await;
    }
    PackOutcome::Combined(StagedAudio {
        path: output,
        voice: group[0].0.voice,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffmpeg::Ffmpeg;
    use crate::tts::TtsResult;
    use std::path::PathBuf;
    use std::time::Duration;

    /// Owner-only staging directory, as the speech boundary requires.
    fn private_tempdir() -> tempfile::TempDir {
        let mut builder = tempfile::Builder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(std::fs::Permissions::from_mode(0o700));
        }
        builder.tempdir().unwrap()
    }

    fn missing_ffmpeg() -> Ffmpeg {
        Ffmpeg {
            ffmpeg_bin: PathBuf::from("ffmpeg-definitely-missing-xyz"),
            ffprobe_bin: PathBuf::from("ffprobe-definitely-missing-xyz"),
            timeout: Duration::from_secs(5),
        }
    }

    fn result(audio: Vec<u8>, format: &str) -> TtsResult {
        TtsResult {
            audio,
            format: format.into(),
            provider: "test".into(),
            model: String::new(),
        }
    }

    fn extension_of(path: &std::path::Path) -> String {
        path.extension()
            .map(|e| e.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    /// One Ogg page carrying `packet` as its first (BOS) packet. CRC is
    /// zeroed: the sniffer verifies container and codec magic, not checksums.
    fn ogg_page(packet: &[u8]) -> Vec<u8> {
        let mut segments: Vec<u8> = Vec::new();
        let mut rest = packet;
        loop {
            let take = rest.len().min(255);
            segments.push(take as u8);
            rest = &rest[take..];
            if take < 255 {
                break;
            }
        }
        let mut page = Vec::new();
        page.extend_from_slice(b"OggS\x00\x02");
        page.extend_from_slice(&[0u8; 8]); // granule position
        page.extend_from_slice(&1u32.to_le_bytes()); // serial
        page.extend_from_slice(&0u32.to_le_bytes()); // sequence
        page.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder
        page.push(segments.len() as u8);
        page.extend_from_slice(&segments);
        page.extend_from_slice(packet);
        page
    }

    fn opus_head_packet() -> Vec<u8> {
        let mut p = b"OpusHead".to_vec();
        p.push(1); // version
        p.push(1); // channels
        p.extend_from_slice(&0u16.to_le_bytes()); // pre-skip
        p.extend_from_slice(&48_000u32.to_le_bytes()); // input sample rate
        p.extend_from_slice(&0i16.to_le_bytes()); // output gain
        p.push(0); // channel mapping family
        p
    }

    fn tiny_wav() -> Vec<u8> {
        // Mono 8 kHz 16-bit PCM, 2000 samples of a deterministic pattern.
        let samples: Vec<u8> = (0..2000i32)
            .flat_map(|i| (((i * 7) % 2000 - 1000) as i16).to_le_bytes())
            .collect();
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&((36 + samples.len()) as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // channels
        wav.extend_from_slice(&8000u32.to_le_bytes());
        wav.extend_from_slice(&16000u32.to_le_bytes()); // byte rate
        wav.extend_from_slice(&2u16.to_le_bytes()); // block align
        wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(samples.len() as u32).to_le_bytes());
        wav.extend_from_slice(&samples);
        wav
    }

    /// Whether the host ffmpeg offers `encoder`; `None` when ffmpeg is absent.
    fn host_encoder(name: &str) -> Option<bool> {
        let out = std::process::Command::new("ffmpeg")
            .args(["-hide_banner", "-encoders"])
            .stdin(std::process::Stdio::null())
            .output()
            .ok()?;
        let text = String::from_utf8_lossy(&out.stdout);
        Some(text.contains(name))
    }

    #[tokio::test]
    async fn mp3_mislabeled_ogg_is_never_voice_on_converter_failure() {
        let dir = private_tempdir();
        let mut mp3 = b"ID3\x03\x00\x00\x00\x00\x00\x00".to_vec();
        mp3.extend_from_slice(&[0xFF, 0xFB, 0x90, 0x00].repeat(64));
        // Provider claims "ogg" (format field and requested format); the
        // bytes are MP3, and no converter exists, so the honest MP3 file
        // must come back with voice=false.
        let staged = stage_speech_audio(
            dir.path(),
            result(mp3.clone(), "ogg"),
            true,
            "ogg",
            &missing_ffmpeg(),
        )
        .await
        .unwrap();
        assert!(!staged.voice, "mislabeled MP3 must never be voice");
        assert_eq!(extension_of(&staged.path), "mp3");
        assert!(staged.path.starts_with(dir.path()));
        assert_eq!(std::fs::read(&staged.path).unwrap(), mp3);
    }

    #[tokio::test]
    async fn true_ogg_opushead_is_verified_voice() {
        let dir = private_tempdir();
        let ogg = ogg_page(&opus_head_packet());
        let staged = stage_speech_audio(
            dir.path(),
            result(ogg, "ogg"),
            true,
            "ogg",
            &missing_ffmpeg(),
        )
        .await
        .unwrap();
        assert!(staged.voice, "verified OpusHead must be voice");
        assert_eq!(extension_of(&staged.path), "ogg");
        let bytes = std::fs::read(&staged.path).unwrap();
        assert!(bytes.starts_with(b"OggS"), "bytes={bytes:?}");
    }

    #[tokio::test]
    async fn ogg_vorbis_is_not_native_voice() {
        let dir = private_tempdir();
        let mut packet = vec![0x01u8];
        packet.extend_from_slice(b"vorbis");
        packet.extend_from_slice(&[0u8; 27]);
        let ogg = ogg_page(&packet);
        let staged = stage_speech_audio(
            dir.path(),
            result(ogg, "ogg"),
            true,
            "ogg",
            &missing_ffmpeg(),
        )
        .await
        .unwrap();
        assert!(!staged.voice, "Ogg Vorbis is not verified Opus voice");
        assert_eq!(extension_of(&staged.path), "ogg");
    }

    #[tokio::test]
    async fn wav_to_ogg_uses_voice_encoder() {
        let dir = private_tempdir();
        match host_encoder("libopus") {
            Some(true) => {
                let staged = stage_speech_audio(
                    dir.path(),
                    result(tiny_wav(), "wav"),
                    true,
                    "ogg",
                    &Ffmpeg::default(),
                )
                .await
                .unwrap();
                assert!(staged.voice, "converted Ogg Opus must verify as voice");
                assert_eq!(extension_of(&staged.path), "ogg");
                let bytes = std::fs::read(&staged.path).unwrap();
                assert!(bytes.starts_with(b"OggS"), "output must be Ogg");
                assert_eq!(sniff_audio(&bytes), AudioContainer::OggOpus);
            }
            other => {
                // No ffmpeg or no libopus on this host: the honest fallback
                // is the original WAV with voice=false. Never a fake pass.
                eprintln!("libopus unavailable on host ({other:?}); fallback asserted");
                let staged = stage_speech_audio(
                    dir.path(),
                    result(tiny_wav(), "wav"),
                    true,
                    "ogg",
                    &Ffmpeg::default(),
                )
                .await
                .unwrap();
                assert!(!staged.voice);
                assert_eq!(extension_of(&staged.path), "wav");
            }
        }
    }

    #[tokio::test]
    async fn non_voice_wav_converts_to_requested_mp3() {
        let dir = private_tempdir();
        match host_encoder("libmp3lame") {
            Some(true) => {
                let staged = stage_speech_audio(
                    dir.path(),
                    result(tiny_wav(), "wav"),
                    false,
                    "mp3",
                    &Ffmpeg::default(),
                )
                .await
                .unwrap();
                assert!(!staged.voice);
                assert_eq!(extension_of(&staged.path), "mp3");
                let bytes = std::fs::read(&staged.path).unwrap();
                assert_eq!(sniff_audio(&bytes), AudioContainer::Mp3);
            }
            other => {
                eprintln!("libmp3lame unavailable on host ({other:?}); fallback asserted");
                let staged = stage_speech_audio(
                    dir.path(),
                    result(tiny_wav(), "wav"),
                    false,
                    "mp3",
                    &missing_ffmpeg(),
                )
                .await
                .unwrap();
                assert!(!staged.voice);
                assert_eq!(extension_of(&staged.path), "wav");
            }
        }
    }

    #[tokio::test]
    async fn unknown_and_empty_audio_fail_closed() {
        let dir = private_tempdir();
        let err = stage_speech_audio(
            dir.path(),
            result(b"definitely not audio".to_vec(), "ogg"),
            true,
            "ogg",
            &missing_ffmpeg(),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("container"), "{err}");
        assert!(
            stage_speech_audio(
                dir.path(),
                result(Vec::new(), "mp3"),
                false,
                "mp3",
                &missing_ffmpeg(),
            )
            .await
            .is_err()
        );
    }

    #[test]
    fn sniff_detects_containers_by_magic() {
        assert_eq!(sniff_audio(b""), AudioContainer::Unknown);
        assert_eq!(
            sniff_audio(&ogg_page(&opus_head_packet())),
            AudioContainer::OggOpus
        );
        let mut vorbis = vec![0x01u8];
        vorbis.extend_from_slice(b"vorbis");
        vorbis.extend_from_slice(&[0u8; 10]);
        assert_eq!(sniff_audio(&ogg_page(&vorbis)), AudioContainer::OggVorbis);
        assert_eq!(sniff_audio(b"OggS\x00"), AudioContainer::Ogg);
        assert_eq!(sniff_audio(&tiny_wav()), AudioContainer::Wav);
        assert_eq!(sniff_audio(b"ID3\x03\x00\x00"), AudioContainer::Mp3);
        assert_eq!(
            sniff_audio(&[0xFF, 0xFB, 0x90, 0x00, 1, 2, 3]),
            AudioContainer::Mp3
        );
        assert_eq!(sniff_audio(b"fLaC\x00\x00\x00"), AudioContainer::Flac);
        assert_eq!(
            sniff_audio(b"\x00\x00\x00\x18ftypM4A "),
            AudioContainer::Mp4
        );
        assert_eq!(sniff_audio(&[0xFF, 0xF1, 0x50, 0x80]), AudioContainer::Aac);
        assert_eq!(sniff_audio(b"#!AMR\n\x00"), AudioContainer::Amr);
        assert_eq!(sniff_audio(b"#!AMR-WB\n\x00"), AudioContainer::Amr);
        assert_eq!(sniff_audio(b"plain text"), AudioContainer::Unknown);
        // Truncated Ogg page claiming OpusHead never verifies as Opus.
        assert_ne!(
            sniff_audio(b"OggS\x00\x02OpusHead"),
            AudioContainer::OggOpus
        );
    }

    fn pack_profile(max_file_bytes: usize, target_file_bytes: usize) -> AudioDeliveryProfile {
        AudioDeliveryProfile {
            platform: "discord".to_string(),
            max_file_bytes,
            target_file_bytes,
        }
    }

    fn fixture(dir: &Path, name: &str, bytes: &[u8]) -> StagedAudio {
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        StagedAudio { path, voice: false }
    }

    fn host_ffmpeg() -> bool {
        std::process::Command::new("ffmpeg")
            .arg("-version")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }

    #[tokio::test]
    async fn speech_rejects_hard_cap_and_packs_in_order() {
        let dir = private_tempdir();
        let profile = pack_profile(10, 8);

        // An 11-byte singleton over the 10-byte hard cap stops the whole
        // invocation: the error names the delivery limit and no paths are
        // delivered from the failed call.
        let big = fixture(dir.path(), "big.wav", &[0u8; 11]);
        let small = fixture(dir.path(), "small.wav", b"RIFF");
        let err = pack_speech_audio(
            dir.path(),
            vec![big.clone(), small.clone()],
            &profile,
            &missing_ffmpeg(),
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("Final-encoded TTS chunk exceeds"),
            "{err}"
        );
        assert!(err.to_string().contains("delivery limit"), "{err}");

        // Empty input is refused outright.
        assert!(
            pack_speech_audio(dir.path(), Vec::new(), &profile, &missing_ffmpeg())
                .await
                .is_err()
        );

        // Three tiny parts in order: two same-suffix parts that fit the
        // target group together, a mixed-suffix part never joins them.
        // With no converter the group keeps its members, in order.
        let a = fixture(dir.path(), "part_a.wav", b"RIFF");
        let b = fixture(dir.path(), "part_b.wav", b"RIFF");
        let c = fixture(dir.path(), "part_c.mp3", b"ID3\x00");
        let inputs = vec![a.clone(), b.clone(), c.clone()];
        let (packed, combined) =
            pack_speech_audio(dir.path(), inputs.clone(), &profile, &missing_ffmpeg())
                .await
                .unwrap();
        assert!(!combined, "no converter means nothing combined");
        let got: Vec<PathBuf> = packed.iter().map(|s| s.path.clone()).collect();
        let want: Vec<PathBuf> = inputs.iter().map(|s| s.path.clone()).collect();
        assert_eq!(got, want, "order and membership preserved on failure");

        // When the host ffmpeg can really concat, two same-format parts
        // combine into one verified file; mixed suffixes never combine.
        if host_ffmpeg() {
            for name in ["tone1.wav", "tone2.wav"] {
                let out = dir.path().join(name);
                Ffmpeg::default()
                    .run_ffmpeg(&[
                        "-y".into(),
                        "-f".into(),
                        "lavfi".into(),
                        "-i".into(),
                        "sine=frequency=440:duration=0.1".into(),
                        "-ar".into(),
                        "8000".into(),
                        "-ac".into(),
                        "1".into(),
                        out.to_string_lossy().into_owned(),
                    ])
                    .await
                    .unwrap();
            }
            let t1 = StagedAudio {
                path: dir.path().join("tone1.wav"),
                voice: false,
            };
            let t2 = StagedAudio {
                path: dir.path().join("tone2.wav"),
                voice: false,
            };
            let total = std::fs::metadata(&t1.path).unwrap().len() as usize
                + std::fs::metadata(&t2.path).unwrap().len() as usize;
            let roomy = pack_profile(total + 1024, total);
            let (packed, combined) = pack_speech_audio(
                dir.path(),
                vec![t1.clone(), t2.clone()],
                &roomy,
                &Ffmpeg::default(),
            )
            .await
            .unwrap();
            assert!(combined, "same-format parts must combine when possible");
            assert_eq!(packed.len(), 1);
            let bytes = std::fs::read(&packed[0].path).unwrap();
            assert_eq!(sniff_audio(&bytes), AudioContainer::Wav);
            assert!((bytes.len() as usize) <= total, "combined output bounded");

            // Mixed suffixes stay separate even with a working converter.
            // (The successful combine above consumed tone1.wav; remake it.)
            if host_encoder("libmp3lame") == Some(true) {
                Ffmpeg::default()
                    .run_ffmpeg(&[
                        "-y".into(),
                        "-f".into(),
                        "lavfi".into(),
                        "-i".into(),
                        "sine=frequency=440:duration=0.1".into(),
                        "-ar".into(),
                        "8000".into(),
                        "-ac".into(),
                        "1".into(),
                        t1.path.to_string_lossy().into_owned(),
                    ])
                    .await
                    .unwrap();
                let mp3_out = dir.path().join("tone3.mp3");
                Ffmpeg::default()
                    .run_ffmpeg(&[
                        "-y".into(),
                        "-f".into(),
                        "lavfi".into(),
                        "-i".into(),
                        "sine=frequency=440:duration=0.1".into(),
                        "-ar".into(),
                        "8000".into(),
                        "-ac".into(),
                        "1".into(),
                        "-c:a".into(),
                        "libmp3lame".into(),
                        mp3_out.to_string_lossy().into_owned(),
                    ])
                    .await
                    .unwrap();
                let t3 = StagedAudio {
                    path: mp3_out,
                    voice: false,
                };
                let mixed_total = std::fs::metadata(&t1.path).unwrap().len() as usize
                    + std::fs::metadata(&t3.path).unwrap().len() as usize;
                let mixed_profile = pack_profile(mixed_total + 1024, mixed_total);
                let (packed, combined) = pack_speech_audio(
                    dir.path(),
                    vec![t1.clone(), t3.clone()],
                    &mixed_profile,
                    &Ffmpeg::default(),
                )
                .await
                .unwrap();
                assert!(!combined, "mixed suffixes must never combine");
                assert_eq!(packed.len(), 2);
                assert_eq!(packed[0].path, t1.path);
                assert_eq!(packed[1].path, t3.path);
            }
        } else {
            eprintln!("host ffmpeg absent; real-concat assertions skipped");
        }
    }

    #[tokio::test]
    async fn speech_concat_failure_returns_parts() {
        let dir = private_tempdir();
        let profile = pack_profile(10, 8);
        let a = fixture(dir.path(), "chunk_a.wav", b"RIFF");
        let b = fixture(dir.path(), "chunk_b.wav", b"RIFF");
        let inputs = vec![a, b];
        let (packed, combined) =
            pack_speech_audio(dir.path(), inputs.clone(), &profile, &missing_ffmpeg())
                .await
                .unwrap();
        assert!(!combined);
        assert_eq!(packed, inputs, "returned paths equal input ordered paths");
        for staged in &packed {
            assert!(staged.path.is_file(), "member kept: {:?}", staged.path);
        }
    }

    #[test]
    fn delivery_profile_defaults_clamps_and_overrides() {
        use serde_json::json;
        let telegram = delivery_profile("telegram", &json!({}));
        assert_eq!(telegram.platform, "telegram");
        assert_eq!(telegram.max_file_bytes, 50 * 1024 * 1024);
        assert_eq!(
            telegram.target_file_bytes,
            (50.0 * 1024.0 * 1024.0 * 0.85) as usize
        );

        let discord = delivery_profile("Discord", &json!({}));
        assert_eq!(discord.platform, "discord");
        assert_eq!(discord.max_file_bytes, 10 * 1024 * 1024);
        assert_eq!(
            discord.target_file_bytes,
            (10.0 * 1024.0 * 1024.0 * 0.85) as usize
        );
        assert_eq!(
            delivery_profile("unknown-platform", &json!({})).max_file_bytes,
            10 * 1024 * 1024
        );

        // Valid overrides: smaller positive-integer cap, ratio in (0, 1].
        let tts = json!({
            "delivery_profiles": {
                "telegram": {"max_file_bytes": 20 * 1024 * 1024, "safety_ratio": 0.5}
            }
        });
        let custom = delivery_profile("telegram", &tts);
        assert_eq!(custom.max_file_bytes, 20 * 1024 * 1024);
        assert_eq!(custom.target_file_bytes, 10 * 1024 * 1024);

        // A configured cap above the adapter ceiling clamps to the default.
        let tts = json!({
            "delivery_profiles": {
                "telegram": {"max_file_bytes": 500 * 1024 * 1024}
            }
        });
        assert_eq!(
            delivery_profile("telegram", &tts).max_file_bytes,
            50 * 1024 * 1024
        );

        // Invalid overrides are ignored field by field.
        for bad in [
            json!({"delivery_profiles": {"discord": {"max_file_bytes": 0}}}),
            json!({"delivery_profiles": {"discord": {"max_file_bytes": -5}}}),
            json!({"delivery_profiles": {"discord": {"max_file_bytes": 1.5}}}),
            json!({"delivery_profiles": {"discord": {"max_file_bytes": "100"}}}),
        ] {
            assert_eq!(
                delivery_profile("discord", &bad).max_file_bytes,
                10 * 1024 * 1024,
                "{bad}"
            );
        }
        for bad_ratio in [0.0, -0.5, 1.5] {
            let tts = json!({
                "delivery_profiles": {"discord": {"safety_ratio": bad_ratio}}
            });
            assert_eq!(
                delivery_profile("discord", &tts).target_file_bytes,
                (10.0 * 1024.0 * 1024.0 * 0.85) as usize,
                "ratio {bad_ratio} must be ignored"
            );
        }
        let tts = json!({"delivery_profiles": {"discord": {"safety_ratio": 1}}});
        assert_eq!(
            delivery_profile("discord", &tts).target_file_bytes,
            10 * 1024 * 1024,
            "ratio 1 is valid and targets the full cap"
        );
    }
}
