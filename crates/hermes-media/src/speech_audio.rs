//! Speech audio input boundary: provider upload limits, source validation,
//! and a bounded reader that turns one caller-owned staging file into an
//! [`AudioUpload`].
//!
//! Upstream reference: Python `speech/transcription/audio.py`
//! (`_validate_audio_source_file`, `_validate_audio_file`),
//! `speech/transcription/chunking.py::upload_limit` and
//! `speech/transcription/settings.py::SUPPORTED_FORMATS`. Error messages keep
//! the upstream prefixes (`File not found:`, `Unsupported format:`,
//! `File too large:`) and name the file by basename only, so a caller's
//! directory layout never reaches a transcript, a log line or a chat reply.
//!
//! Everything cheap is decided before any byte is read: the suffix, then
//! the link-free metadata (symlinks, directories, devices and empty files
//! are refused). The file is then opened exactly once, the opened handle's
//! metadata is checked again (and, on Unix, matched against the pre-open
//! inode so a swapped path is caught), and at most `limit + 1` bytes are
//! read through an async `take`, so a file that grows after the size check
//! still cannot push the read past the cap.

use std::path::Path;

use tokio::io::AsyncReadExt;

use crate::error::{MediaError, Result};
use crate::stt::AudioUpload;

/// Hard cap on how many source bytes the Rust speech path ingests from one
/// file, whatever a provider would accept. A provider limit above this
/// (ElevenLabs allows ~5 GiB) is clamped to it, because the upload is held
/// in memory.
pub const MAX_SPEECH_SOURCE_BYTES: usize = 128 * 1024 * 1024;

/// Accepted source suffixes (lowercase, no dot), matched case-insensitively.
/// Mirrors upstream `SUPPORTED_FORMATS`.
pub const SUPPORTED_AUDIO_EXTENSIONS: [&str; 16] = [
    "mp3", "mp4", "mpeg", "mpga", "m4a", "wav", "webm", "ogg", "oga", "opus", "aac", "flac", "caf",
    "silk", "aif", "aiff",
];

/// Default per-request upload cap (OpenAI, Groq and unknown providers), MiB.
const DEFAULT_UPLOAD_LIMIT_MIB: u64 = 25;
/// Mistral and xAI per-request upload cap, MiB.
const LARGE_UPLOAD_LIMIT_MIB: u64 = 500;
/// ElevenLabs per-request upload cap, MiB; the effective cap is one byte
/// under this (the vendor limit is "less than 5 GiB").
const ELEVENLABS_UPLOAD_LIMIT_MIB: u64 = 5120;
/// Mistral per-request duration cap, seconds.
const MISTRAL_MAX_DURATION_SECS: f64 = 3600.0;
/// OpenAI `whisper-1` per-request duration cap, seconds.
const WHISPER_1_MAX_DURATION_SECS: f64 = 600.0;
/// OpenAI `gpt-4o-transcribe` / `gpt-4o-mini-transcribe` duration cap, seconds.
const GPT_4O_TRANSCRIBE_MAX_DURATION_SECS: f64 = 450.0;

const BYTES_PER_MIB: u64 = 1024 * 1024;

/// `mib` MiB as a `usize`, clamped to `usize::MAX` where the address space
/// is smaller than the value (32-bit hosts).
fn mib_to_usize(mib: u64) -> usize {
    usize::try_from(mib.saturating_mul(BYTES_PER_MIB)).unwrap_or(usize::MAX)
}

/// Per-request provider limits: `(max_bytes, max_duration_secs)`.
///
/// Provider and model are matched case-insensitively after trimming. Byte
/// caps: 25 MiB for OpenAI, Groq and any provider not listed; 500 MiB for
/// Mistral and xAI; 5120 MiB minus one byte for ElevenLabs. Duration caps:
/// 3600 s for every Mistral model, 600 s for `whisper-1`, 450 s for
/// `gpt-4o-transcribe` and `gpt-4o-mini-transcribe`; other models have none.
///
/// These are vendor limits. What the Rust path actually reads into memory is
/// further bounded by [`MAX_SPEECH_SOURCE_BYTES`] in [`read_audio_upload`].
pub fn upload_limit(provider: &str, model: &str) -> (usize, Option<f64>) {
    let provider = provider.trim().to_ascii_lowercase();
    let model = model.trim().to_ascii_lowercase();
    let max_bytes = match provider.as_str() {
        "mistral" | "xai" => mib_to_usize(LARGE_UPLOAD_LIMIT_MIB),
        "elevenlabs" => mib_to_usize(ELEVENLABS_UPLOAD_LIMIT_MIB).saturating_sub(1),
        _ => mib_to_usize(DEFAULT_UPLOAD_LIMIT_MIB),
    };
    let max_duration = if provider == "mistral" {
        Some(MISTRAL_MAX_DURATION_SECS)
    } else {
        match model.as_str() {
            "whisper-1" => Some(WHISPER_1_MAX_DURATION_SECS),
            "gpt-4o-transcribe" | "gpt-4o-mini-transcribe" => {
                Some(GPT_4O_TRANSCRIBE_MAX_DURATION_SECS)
            }
            _ => None,
        }
    };
    (max_bytes, max_duration)
}

/// Basename of `path` for error messages (never the directory).
fn display_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "audio".to_string())
}

/// Lowercased accepted suffix of `path`, or the upstream-shaped error.
fn supported_extension(path: &Path) -> Result<String> {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase());
    match ext {
        Some(ext) if SUPPORTED_AUDIO_EXTENSIONS.contains(&ext.as_str()) => Ok(ext),
        Some(ext) => Err(MediaError::InvalidArgument(format!(
            "Unsupported format: .{ext}. Supported: {}",
            SUPPORTED_AUDIO_EXTENSIONS.join(", ")
        ))),
        None => Err(MediaError::InvalidArgument(format!(
            "Unsupported format: {} has no file extension. Supported: {}",
            display_name(path),
            SUPPORTED_AUDIO_EXTENSIONS.join(", ")
        ))),
    }
}

/// Audio MIME type for an accepted (lowercase) suffix.
fn mime_for_extension(ext: &str) -> &'static str {
    match ext {
        "mp3" | "mpeg" | "mpga" => "audio/mpeg",
        "mp4" | "m4a" => "audio/mp4",
        "wav" => "audio/wav",
        "webm" => "audio/webm",
        // `.opus` files are Opus in an Ogg container.
        "ogg" | "oga" | "opus" => "audio/ogg",
        "aac" => "audio/aac",
        "flac" => "audio/flac",
        "caf" => "audio/x-caf",
        "silk" => "audio/silk",
        "aif" | "aiff" => "audio/aiff",
        // Unreachable for validated suffixes; a generic binary type keeps
        // this total without claiming a wrong audio subtype.
        _ => "application/octet-stream",
    }
}

/// Link-free checks: exists, is a regular file (not a symlink, directory,
/// FIFO or device), non-empty. Returns the link-free metadata.
async fn regular_file_metadata(path: &Path) -> Result<std::fs::Metadata> {
    let name = display_name(path);
    let meta = match tokio::fs::symlink_metadata(path).await {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(MediaError::InvalidArgument(format!(
                "File not found: {name}"
            )));
        }
        Err(e) => {
            return Err(MediaError::Io(format!(
                "cannot inspect audio file {name}: {}",
                e.kind()
            )));
        }
    };
    if meta.file_type().is_symlink() {
        return Err(MediaError::InvalidArgument(format!(
            "Audio file must not be a symlink: {name}"
        )));
    }
    if !meta.is_file() {
        return Err(MediaError::InvalidArgument(format!(
            "Audio path is not a regular file: {name}"
        )));
    }
    if meta.len() == 0 {
        return Err(MediaError::InvalidArgument(format!(
            "Audio file is empty: {name}"
        )));
    }
    Ok(meta)
}

fn too_large(name: &str, size: u64, max: u64) -> MediaError {
    MediaError::InvalidArgument(format!(
        "File too large: {name} is {size} bytes; the limit is {max} bytes"
    ))
}

/// Validate one caller-owned staging file as a speech source without reading
/// its contents. Returns its size in bytes.
///
/// Refuses, in order: an unsupported suffix, a missing path, a symlink or
/// non-regular file, an empty file, and a file above
/// [`MAX_SPEECH_SOURCE_BYTES`].
pub async fn validate_audio(path: &Path) -> Result<u64> {
    supported_extension(path)?;
    let meta = regular_file_metadata(path).await?;
    let max = MAX_SPEECH_SOURCE_BYTES as u64;
    if meta.len() > max {
        return Err(too_large(&display_name(path), meta.len(), max));
    }
    Ok(meta.len())
}

/// Read one caller-owned staging file into an [`AudioUpload`], reading at
/// most `min(max_bytes, MAX_SPEECH_SOURCE_BYTES)` bytes.
///
/// The upload's filename is the basename and its MIME type follows the
/// suffix. A file over the cap, or one that grows over it between the size
/// check and the read, is refused with `File too large:` and no upload.
pub async fn read_audio_upload(path: &Path, max_bytes: usize) -> Result<AudioUpload> {
    if max_bytes == 0 {
        return Err(MediaError::InvalidArgument(
            "audio upload limit must be at least 1 byte".into(),
        ));
    }
    let ext = supported_extension(path)?;
    let name = display_name(path);
    let limit = max_bytes.min(MAX_SPEECH_SOURCE_BYTES) as u64;
    let before = regular_file_metadata(path).await?;
    if before.len() > limit {
        return Err(too_large(&name, before.len(), limit));
    }

    let file = tokio::fs::File::open(path).await.map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            MediaError::InvalidArgument(format!("File not found: {name}"))
        } else {
            MediaError::Io(format!("cannot open audio file {name}: {}", e.kind()))
        }
    })?;
    let opened = file
        .metadata()
        .await
        .map_err(|e| MediaError::Io(format!("cannot inspect audio file {name}: {}", e.kind())))?;
    if !opened.is_file() {
        return Err(MediaError::InvalidArgument(format!(
            "Audio path is not a regular file: {name}"
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if (opened.dev(), opened.ino()) != (before.dev(), before.ino()) {
            return Err(MediaError::InvalidArgument(format!(
                "Audio file changed while it was being opened: {name}"
            )));
        }
    }
    if opened.len() > limit {
        return Err(too_large(&name, opened.len(), limit));
    }

    // Read at most limit + 1 bytes: one byte over the cap proves the file
    // grew past it, without ever buffering more than that.
    let capacity = usize::try_from(opened.len()).unwrap_or(0);
    let mut data = Vec::with_capacity(capacity);
    file.take(limit.saturating_add(1))
        .read_to_end(&mut data)
        .await
        .map_err(|e| MediaError::Io(format!("cannot read audio file {name}: {}", e.kind())))?;
    if data.len() as u64 > limit {
        return Err(MediaError::InvalidArgument(format!(
            "File too large: {name} exceeds the limit of {limit} bytes"
        )));
    }
    if data.is_empty() {
        return Err(MediaError::InvalidArgument(format!(
            "Audio file is empty: {name}"
        )));
    }
    AudioUpload::new(data, name, mime_for_extension(&ext))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(err: MediaError) -> String {
        err.to_string()
    }

    #[tokio::test]
    async fn audio_upload_rejects_empty_unknown_and_over_limit() {
        let dir = tempfile::tempdir().unwrap();

        let empty_wav = dir.path().join("empty.wav");
        std::fs::write(&empty_wav, b"").unwrap();
        assert!(read_audio_upload(&empty_wav, 1024).await.is_err());

        let text = dir.path().join("notes.txt");
        std::fs::write(&text, b"hello").unwrap();
        let err = message(read_audio_upload(&text, 1024).await.unwrap_err());
        assert!(err.contains("Unsupported format: .txt"), "{err}");

        let ogg = dir.path().join("clip.ogg");
        std::fs::write(&ogg, b"OggS!").unwrap();
        let err = message(read_audio_upload(&ogg, 4).await.unwrap_err());
        assert!(err.contains("File too large: clip.ogg"), "{err}");

        // Uppercase suffix is accepted and the full five bytes fit a cap of 5.
        let upper = dir.path().join("CLIP.OGG");
        std::fs::write(&upper, b"OggS!").unwrap();
        let upload = read_audio_upload(&upper, 5).await.unwrap();
        assert_eq!(upload.content_type, "audio/ogg");
        assert_eq!(upload.data, b"OggS!");
        assert_eq!(upload.filename, "CLIP.OGG");
    }

    #[tokio::test]
    async fn missing_symlink_and_directory_sources_are_refused_by_basename() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("secret-dir").join("gone.wav");
        let err = message(validate_audio(&missing).await.unwrap_err());
        assert!(err.contains("File not found: gone.wav"), "{err}");
        assert!(!err.contains("secret-dir"), "directory leaked: {err}");

        let as_dir = dir.path().join("folder.wav");
        std::fs::create_dir(&as_dir).unwrap();
        assert!(validate_audio(&as_dir).await.is_err());
        assert!(read_audio_upload(&as_dir, 1024).await.is_err());

        #[cfg(unix)]
        {
            let target = dir.path().join("real.wav");
            std::fs::write(&target, b"RIFF").unwrap();
            let link = dir.path().join("link.wav");
            std::os::unix::fs::symlink(&target, &link).unwrap();
            let err = message(validate_audio(&link).await.unwrap_err());
            assert!(err.contains("symlink"), "{err}");
            assert!(read_audio_upload(&link, 1024).await.is_err());
            assert_eq!(validate_audio(&target).await.unwrap(), 4);
        }

        let no_ext = dir.path().join("recording");
        std::fs::write(&no_ext, b"data").unwrap();
        let err = message(validate_audio(&no_ext).await.unwrap_err());
        assert!(err.contains("Unsupported format:"), "{err}");

        let ok = dir.path().join("voice.M4A");
        std::fs::write(&ok, b"1234567").unwrap();
        assert_eq!(validate_audio(&ok).await.unwrap(), 7);
        let upload = read_audio_upload(&ok, usize::MAX).await.unwrap();
        assert_eq!(upload.content_type, "audio/mp4");
        assert!(read_audio_upload(&ok, 0).await.is_err());
    }

    #[test]
    fn upload_limits_follow_provider_and_model() {
        let mib = 1024 * 1024;
        assert_eq!(upload_limit("openai", "whisper-1"), (25 * mib, Some(600.0)));
        assert_eq!(
            upload_limit("OpenAI", " gpt-4o-mini-transcribe "),
            (25 * mib, Some(450.0))
        );
        assert_eq!(
            upload_limit("openai", "gpt-4o-transcribe"),
            (25 * mib, Some(450.0))
        );
        assert_eq!(
            upload_limit("groq", "whisper-large-v3-turbo"),
            (25 * mib, None)
        );
        assert_eq!(
            upload_limit("mistral", "voxtral-mini-latest"),
            (500 * mib, Some(3600.0))
        );
        assert_eq!(upload_limit("xai", "grok-stt"), (500 * mib, None));
        let (eleven, dur) = upload_limit("elevenlabs", "scribe_v1");
        assert_eq!(dur, None);
        assert_eq!(eleven as u64, 5120 * 1024 * 1024 - 1);
        assert_eq!(upload_limit("someone-else", ""), (25 * mib, None));
        assert_eq!(MAX_SPEECH_SOURCE_BYTES, 128 * mib);
    }

    #[test]
    fn every_supported_suffix_maps_to_an_audio_mime() {
        for ext in SUPPORTED_AUDIO_EXTENSIONS {
            assert!(
                mime_for_extension(ext).starts_with("audio/"),
                "{ext} has no audio MIME"
            );
        }
        assert_eq!(mime_for_extension("mp3"), "audio/mpeg");
        assert_eq!(mime_for_extension("wav"), "audio/wav");
        assert_eq!(mime_for_extension("flac"), "audio/flac");
    }
}
