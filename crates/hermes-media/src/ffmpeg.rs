//! ffmpeg/ffprobe sidecars driven through `std::process::Command` argv
//! templates — never shell strings. File paths are single argv elements;
//! names that would parse as options (leading `-`) or carry control
//! characters are rejected before any spawn, so a hostile filename like
//! `"; rm -rf /` is either one inert argv element or a typed error.
//!
//! A missing binary is a clean [`MediaError::SidecarMissing`], never a panic.

use crate::error::{MediaError, Result};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

/// Verbatim Python STT encode args (`speech/transcription/audio.py`):
/// 16 kHz mono 32 kbps AAC with faststart. One owner so codec/bitrate
/// never drift.
pub const STT_M4A_ENCODE_ARGS: [&str; 11] = [
    "-vn",
    "-ac",
    "1",
    "-ar",
    "16000",
    "-c:a",
    "aac",
    "-b:a",
    "32k",
    "-movflags",
    "+faststart",
];

/// Validate one path argument destined for an argv slot. Rejects empty,
/// NUL/control/newline characters, and a leading `-` (option injection).
pub fn validate_argv_path(path: &Path, what: &str) -> Result<()> {
    let s = path.to_str().ok_or_else(|| {
        MediaError::InvalidArgument(format!("{what} path is not valid UTF-8: {path:?}"))
    })?;
    if s.is_empty() {
        return Err(MediaError::InvalidArgument(format!("{what} path is empty")));
    }
    if s.starts_with('-') {
        return Err(MediaError::InvalidArgument(format!(
            "{what} path looks like an option (leading '-'): {s:?}"
        )));
    }
    if s.contains(char::is_control) {
        return Err(MediaError::InvalidArgument(format!(
            "{what} path contains control characters: {s:?}"
        )));
    }
    Ok(())
}

fn argv_path(path: &Path, what: &str) -> Result<String> {
    validate_argv_path(path, what)?;
    Ok(path.to_string_lossy().into_owned())
}

/// Parsed ffprobe output (subset: what the media paths need).
#[derive(Debug, Clone, PartialEq)]
pub struct Probe {
    /// Container duration in seconds (`format.duration`), if reported.
    pub duration_secs: Option<f64>,
    /// Streams found.
    pub streams: Vec<ProbeStream>,
}

/// One probed stream.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeStream {
    /// `codec_type` (video/audio/...), empty when absent.
    pub codec_type: String,
    /// Pixel width (video only).
    pub width: Option<u64>,
    /// Pixel height (video only).
    pub height: Option<u64>,
    /// Sample rate (audio only).
    pub sample_rate: Option<u32>,
    /// Channel count (audio only).
    pub channels: Option<u32>,
}

impl Probe {
    /// Parse ffprobe JSON (compact or pretty). Malformed input is a typed
    /// `InvalidResponse`, never a panic.
    pub fn parse_json(bytes: &[u8], provider: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_slice(bytes).map_err(|e| {
            MediaError::invalid_response(provider, format!("ffprobe not JSON: {e}"))
        })?;
        let duration_secs = v
            .get("format")
            .and_then(|f| f.get("duration"))
            .and_then(|d| d.as_str())
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|d| d.is_finite() && *d >= 0.0);
        let mut streams = Vec::new();
        if let Some(arr) = v.get("streams").and_then(|s| s.as_array()) {
            for s in arr {
                streams.push(ProbeStream {
                    codec_type: s
                        .get("codec_type")
                        .and_then(|c| c.as_str())
                        .unwrap_or("")
                        .to_string(),
                    width: s.get("width").and_then(|w| w.as_u64()),
                    height: s.get("height").and_then(|w| w.as_u64()),
                    sample_rate: s
                        .get("sample_rate")
                        .and_then(|r| r.as_str())
                        .and_then(|r| r.parse().ok()),
                    channels: s
                        .get("channels")
                        .and_then(|c| c.as_u64())
                        .and_then(|c| u32::try_from(c).ok()),
                });
            }
        }
        Ok(Self {
            duration_secs,
            streams,
        })
    }

    /// First audio stream, if any.
    pub fn audio_stream(&self) -> Option<&ProbeStream> {
        self.streams.iter().find(|s| s.codec_type == "audio")
    }

    /// First video stream, if any.
    pub fn video_stream(&self) -> Option<&ProbeStream> {
        self.streams.iter().find(|s| s.codec_type == "video")
    }
}

/// ffmpeg/ffprobe runner with binary paths and a spawn timeout injected
/// by the caller (defaults `ffmpeg`/`ffprobe`, 300s like the Python path).
#[derive(Debug, Clone)]
pub struct Ffmpeg {
    /// ffmpeg binary (name or path).
    pub ffmpeg_bin: PathBuf,
    /// ffprobe binary (name or path).
    pub ffprobe_bin: PathBuf,
    /// Per-invocation timeout.
    pub timeout: Duration,
}

impl Default for Ffmpeg {
    fn default() -> Self {
        Self {
            ffmpeg_bin: PathBuf::from("ffmpeg"),
            ffprobe_bin: PathBuf::from("ffprobe"),
            timeout: Duration::from_secs(300),
        }
    }
}

impl Ffmpeg {
    /// ffprobe argv: JSON duration + stream shape for one input file.
    pub fn probe_args(input: &Path) -> Result<Vec<String>> {
        Ok(vec![
            "-v".into(),
            "error".into(),
            "-show_entries".into(),
            "format=duration:stream=codec_type,width,height,sample_rate,channels".into(),
            "-of".into(),
            "json".into(),
            argv_path(input, "input")?,
        ])
    }

    /// STT transcode argv (verbatim Python encode args).
    pub fn transcode_for_stt_args(input: &Path, output: &Path) -> Result<Vec<String>> {
        let mut args = vec![
            "-y".to_string(),
            "-i".to_string(),
            argv_path(input, "input")?,
        ];
        args.extend(STT_M4A_ENCODE_ARGS.iter().map(|s| s.to_string()));
        args.push(argv_path(output, "output")?);
        Ok(args)
    }

    /// Extract-audio argv: WAV at the target sample rate, mono.
    pub fn extract_audio_args(
        input: &Path,
        output: &Path,
        sample_rate: u32,
    ) -> Result<Vec<String>> {
        if sample_rate == 0 {
            return Err(MediaError::InvalidArgument(
                "sample rate must be >= 1".into(),
            ));
        }
        Ok(vec![
            "-y".into(),
            "-i".into(),
            argv_path(input, "input")?,
            "-vn".into(),
            "-ac".into(),
            "1".into(),
            "-ar".into(),
            sample_rate.to_string(),
            argv_path(output, "output")?,
        ])
    }

    /// Single-frame thumbnail argv at `at_secs` seconds.
    pub fn thumbnail_args(input: &Path, output: &Path, at_secs: f64) -> Result<Vec<String>> {
        if !at_secs.is_finite() || at_secs < 0.0 {
            return Err(MediaError::InvalidArgument(format!(
                "thumbnail timestamp invalid: {at_secs}"
            )));
        }
        Ok(vec![
            "-y".into(),
            "-ss".into(),
            format!("{at_secs:.3}"),
            "-i".into(),
            argv_path(input, "input")?,
            "-frames:v".into(),
            "1".into(),
            "-q:v".into(),
            "2".into(),
            argv_path(output, "output")?,
        ])
    }

    /// Run ffprobe and parse its JSON.
    pub async fn probe(&self, input: &Path) -> Result<Probe> {
        let args = Self::probe_args(input)?;
        let out = self.run(&self.ffprobe_bin, &args).await?;
        Probe::parse_json(&out, "ffprobe")
    }

    /// Run an ffmpeg argv template (from the builders above).
    pub async fn run_ffmpeg(&self, args: &[String]) -> Result<()> {
        self.run(&self.ffmpeg_bin, args).await?;
        Ok(())
    }

    /// Transcode one file to the STT m4a form.
    pub async fn transcode_for_stt(&self, input: &Path, output: &Path) -> Result<()> {
        let args = Self::transcode_for_stt_args(input, output)?;
        self.run_ffmpeg(&args).await
    }

    async fn run(&self, program: &Path, args: &[String]) -> Result<Vec<u8>> {
        let program_name = program.to_string_lossy().into_owned();
        let mut cmd = tokio::process::Command::new(program);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let child = cmd.spawn().map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                MediaError::SidecarMissing {
                    program: program_name.clone(),
                }
            } else {
                MediaError::SidecarFailed {
                    program: program_name.clone(),
                    detail: format!("spawn: {e}"),
                }
            }
        })?;
        let output = tokio::time::timeout(self.timeout, child.wait_with_output())
            .await
            .map_err(|_| MediaError::SidecarFailed {
                program: program_name.clone(),
                detail: format!("timed out after {:?}", self.timeout),
            })
            .and_then(|r| {
                r.map_err(|e| MediaError::SidecarFailed {
                    program: program_name.clone(),
                    detail: format!("wait: {e}"),
                })
            })?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let capped: String = stderr.chars().take(500).collect();
            return Err(MediaError::SidecarFailed {
                program: program_name,
                detail: format!("exit {:?}: {}", output.status.code(), capped.trim()),
            });
        }
        Ok(output.stdout)
    }
}

// ---------------------------------------------------------------------------
// Speech boundary
//
// The generic builders above serve trusted local media. The speech path
// handles audio that arrived from outside (a chat attachment, a voice
// note), so it is narrower on every axis:
//
// - input: one private staging file, opened through the `file:` protocol
//   only, through a demuxer for an accepted speech format only. Playlist and
//   reference demuxers (hls, dash, concat, image2, ...) are not on the list,
//   so a file cannot make the sidecar open a second resource; the mov
//   demuxer's external data references stay at their default (disabled).
// - output: an allowlist of audio options with validated values, an `-fs`
//   cap, video/subtitle/data streams dropped, and one `file:` output path in
//   a private directory. No stdin, no stdout path, no filter that reads or
//   writes files.
// - process: `-nostdin`, null stdin and stderr, bounded stdout, timeout with
//   kill-on-drop.
// - result: a capped, empty or unprobeable output is a failed conversion.
//
// No codec on the accepted list performs I/O while decoding, so the decoder
// set needs no isolation once demuxing is confined to the input file.
// ---------------------------------------------------------------------------

/// Protocols the speech boundary lets ffmpeg/ffprobe open: local files.
pub const SPEECH_PROTOCOL_WHITELIST: &str = "file";

/// Demuxers for the accepted speech suffixes
/// ([`crate::speech_audio::SUPPORTED_AUDIO_EXTENSIONS`]): mp3/mpga (`mp3`),
/// mpeg (`mpeg`, `mp3`), mp4/m4a (`mov`), wav, webm (`matroska`),
/// ogg/oga/opus (`ogg`), aac (ADTS), flac, caf and aif/aiff (`aiff`). Silk
/// has no ffmpeg demuxer; it goes through its own decoder.
pub const SPEECH_DEMUXER_WHITELIST: &str = "mp3,mpeg,mov,wav,matroska,ogg,aac,flac,caf,aiff";

/// Default `-fs` cap on converter output: the same bound as speech source
/// ingestion, so converted output can always be read back. Disk use is
/// bounded by this plus at most one ffmpeg write buffer of overshoot.
pub const SPEECH_OUTPUT_MAX_BYTES: u64 = crate::speech_audio::MAX_SPEECH_SOURCE_BYTES as u64;

/// Largest ffprobe JSON accepted on stdout (the speech probe asks for a
/// handful of fields; anything bigger is malformed).
const SPEECH_PROBE_MAX_STDOUT_BYTES: usize = 1024 * 1024;

/// ffprobe fields the speech probe asks for (same as [`Ffmpeg::probe_args`]).
const PROBE_ENTRIES: &str = "format=duration:stream=codec_type,width,height,sample_rate,channels";

/// Encoders a speech conversion may select.
const SPEECH_CODECS: &[&str] = &[
    "aac",
    "alac",
    "copy",
    "flac",
    "libmp3lame",
    "libopus",
    "libvorbis",
    "opus",
    "pcm_s16be",
    "pcm_s16le",
    "vorbis",
];

/// Muxers a speech conversion may write; each one's output is readable by a
/// demuxer on [`SPEECH_DEMUXER_WHITELIST`]. Multi-file and fan-out muxers
/// (segment, hls, tee, image2) are absent.
const SPEECH_MUXERS: &[&str] = &[
    "adts", "aiff", "caf", "flac", "ipod", "matroska", "mp3", "mp4", "ogg", "opus", "wav", "webm",
];

/// Audio filters a speech conversion may use. None of them reads or writes a
/// file or a socket (unlike movie/amovie, ametadata=file, sendcmd, arnndn).
const SPEECH_FILTERS: &[&str] = &[
    "afade",
    "aformat",
    "anull",
    "apad",
    "aresample",
    "asetpts",
    "atrim",
    "dynaudnorm",
    "highpass",
    "loudnorm",
    "lowpass",
    "silenceremove",
    "volume",
];

const SPEECH_SAMPLE_FORMATS: &[&str] = &["dbl", "flt", "fltp", "s16", "s16p", "s32", "s32p", "u8"];

/// How the value after one allowlisted output option is validated.
#[derive(Clone, Copy)]
enum SpeechValue {
    /// Flag without a value.
    Flag,
    /// Unsigned integer.
    Integer,
    /// Non-negative decimal seconds or quality.
    Decimal,
    /// Bitrate such as `32k` or `64000`.
    Bitrate,
    /// One of a fixed set of words.
    OneOf(&'static [&'static str]),
    /// Audio filter chain built from [`SPEECH_FILTERS`].
    Filter,
    /// Audio stream selector from input 0.
    AudioMap,
}

/// Output options a speech conversion may carry. Anything else — a second
/// `-i`, `-filter_complex`, `-fs`, protocol options, `-y`/`-n` (the boundary
/// sets them) — is refused.
const SPEECH_OUTPUT_OPTIONS: &[(&str, SpeechValue)] = &[
    ("-vn", SpeechValue::Flag),
    ("-sn", SpeechValue::Flag),
    ("-dn", SpeechValue::Flag),
    ("-ac", SpeechValue::Integer),
    ("-ar", SpeechValue::Integer),
    ("-c:a", SpeechValue::OneOf(SPEECH_CODECS)),
    ("-codec:a", SpeechValue::OneOf(SPEECH_CODECS)),
    ("-acodec", SpeechValue::OneOf(SPEECH_CODECS)),
    ("-b:a", SpeechValue::Bitrate),
    ("-q:a", SpeechValue::Decimal),
    ("-af", SpeechValue::Filter),
    ("-filter:a", SpeechValue::Filter),
    ("-ss", SpeechValue::Decimal),
    ("-t", SpeechValue::Decimal),
    ("-to", SpeechValue::Decimal),
    ("-f", SpeechValue::OneOf(SPEECH_MUXERS)),
    (
        "-movflags",
        SpeechValue::OneOf(&["+faststart", "faststart"]),
    ),
    (
        "-application",
        SpeechValue::OneOf(&["voip", "audio", "lowdelay"]),
    ),
    ("-vbr", SpeechValue::OneOf(&["on", "off", "constrained"])),
    ("-compression_level", SpeechValue::Integer),
    ("-frame_duration", SpeechValue::Decimal),
    ("-map", SpeechValue::AudioMap),
    ("-map_metadata", SpeechValue::OneOf(&["-1"])),
    ("-sample_fmt", SpeechValue::OneOf(SPEECH_SAMPLE_FORMATS)),
];

fn is_integer(v: &str) -> bool {
    !v.is_empty() && v.len() <= 12 && v.bytes().all(|b| b.is_ascii_digit())
}

fn is_decimal(v: &str) -> bool {
    match v.split_once('.') {
        Some((whole, frac)) => is_integer(whole) && is_integer(frac),
        None => is_integer(v),
    }
}

fn is_bitrate(v: &str) -> bool {
    is_integer(v.strip_suffix(['k', 'K']).unwrap_or(v))
}

fn is_audio_map(v: &str) -> bool {
    let v = v.strip_suffix('?').unwrap_or(v);
    match v.strip_prefix("0:a") {
        Some("") => true,
        Some(rest) => rest.strip_prefix(':').is_some_and(is_integer),
        None => false,
    }
}

/// A filter chain of allowlisted audio filters. Quotes, escapes, labels,
/// graph separators and path characters are refused outright, so the only
/// structure left is `name[=k=v:k=v],name...`.
fn is_speech_filter(v: &str) -> bool {
    let charset_ok = !v.is_empty()
        && v.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_=:.,+-".contains(&b));
    charset_ok
        && v.split(',').all(|stage| {
            let name = stage.split_once('=').map_or(stage, |(name, _)| name);
            SPEECH_FILTERS.contains(&name)
        })
}

fn speech_value_ok(kind: SpeechValue, v: &str) -> bool {
    match kind {
        SpeechValue::Flag => true,
        SpeechValue::Integer => is_integer(v),
        SpeechValue::Decimal => is_decimal(v),
        SpeechValue::Bitrate => is_bitrate(v),
        SpeechValue::OneOf(words) => words.contains(&v),
        SpeechValue::Filter => is_speech_filter(v),
        SpeechValue::AudioMap => is_audio_map(v),
    }
}

/// Basename of a path for errors (never the directory).
fn speech_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".to_string())
}

/// Path as one `file:` argv element. Validated like every other argv path;
/// the explicit `file:` prefix keeps a `name:with:colons.wav` from being
/// parsed as a protocol.
fn speech_file_arg(path: &Path, what: &str) -> Result<String> {
    validate_argv_path(path, what).map_err(|_| {
        MediaError::InvalidArgument(format!(
            "speech {what} path is not a safe file name: {}",
            speech_name(path)
        ))
    })?;
    Ok(format!("file:{}", path.to_string_lossy()))
}

/// Refuse an output path that names a protocol, stdout, or a pattern.
fn check_speech_output_path(raw: &str) -> Result<&Path> {
    let path = Path::new(raw);
    let first = raw.split('/').next().unwrap_or("");
    if raw == "-" || first.contains(':') || raw.contains('%') {
        return Err(MediaError::InvalidArgument(
            "speech output must be one plain local file path".into(),
        ));
    }
    if path.file_name().is_none() {
        return Err(MediaError::InvalidArgument(
            "speech output path has no file name".into(),
        ));
    }
    Ok(path)
}

/// Directory that holds `path` must be a real (non-symlink) directory with
/// no group or other permissions (Unix) — a private staging directory.
/// Note that `tempfile::tempdir()` honours the umask (typically 0755); a
/// caller creates its staging directory with
/// `tempfile::Builder::new().permissions(0o700)` instead.
async fn require_private_parent(path: &Path, what: &str) -> Result<()> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let meta = tokio::fs::symlink_metadata(parent).await.map_err(|e| {
        MediaError::InvalidArgument(format!(
            "speech {what} directory for {} is not accessible: {}",
            speech_name(path),
            e.kind()
        ))
    })?;
    if !meta.is_dir() {
        return Err(MediaError::InvalidArgument(format!(
            "speech {what} directory for {} is not a real directory",
            speech_name(path)
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o077 != 0 {
            return Err(MediaError::InvalidArgument(format!(
                "speech {what} directory for {} is not private",
                speech_name(path)
            )));
        }
    }
    Ok(())
}

/// Input must be a non-empty regular file (not a symlink) within the speech
/// ingestion cap, inside a private directory.
async fn check_speech_input(input: &Path) -> Result<()> {
    let name = speech_name(input);
    let meta = tokio::fs::symlink_metadata(input).await.map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            MediaError::InvalidArgument(format!("File not found: {name}"))
        } else {
            MediaError::InvalidArgument(format!("cannot inspect speech input {name}: {}", e.kind()))
        }
    })?;
    if !meta.file_type().is_file() {
        return Err(MediaError::InvalidArgument(format!(
            "speech input is not a regular file: {name}"
        )));
    }
    if meta.len() == 0 {
        return Err(MediaError::InvalidArgument(format!(
            "speech input is empty: {name}"
        )));
    }
    if meta.len() > SPEECH_OUTPUT_MAX_BYTES {
        return Err(MediaError::InvalidArgument(format!(
            "File too large: {name} is {} bytes; the limit is {SPEECH_OUTPUT_MAX_BYTES} bytes",
            meta.len()
        )));
    }
    require_private_parent(input, "input").await
}

/// Output must sit in a private directory and, if it already exists, be a
/// regular file (ffmpeg would otherwise write through a symlink).
async fn check_speech_output(output: &Path) -> Result<()> {
    match tokio::fs::symlink_metadata(output).await {
        Ok(meta) if !meta.file_type().is_file() => {
            return Err(MediaError::InvalidArgument(format!(
                "speech output exists and is not a regular file: {}",
                speech_name(output)
            )));
        }
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(MediaError::InvalidArgument(format!(
                "cannot inspect speech output {}: {}",
                speech_name(output),
                e.kind()
            )));
        }
    }
    require_private_parent(output, "output").await
}

/// Basename allowed in a speech concat list: a generated ASCII name
/// (`[A-Za-z0-9._-]`, never leading `.`/`-`, never `..`, with a non-empty
/// alphanumeric extension). Anything else — a caller path, a remote name,
/// a name with quotes or controls — is refused before a list is written,
/// so list lines are always `file '<basename>'` with nothing to escape.
fn concat_list_basename(path: &Path) -> Result<String> {
    let name = speech_name(path);
    let invalid = || {
        MediaError::InvalidArgument(format!(
            "speech concat file is not a generated scratch file: {name}"
        ))
    };
    let raw = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(invalid)?;
    let charset_ok = raw.is_ascii()
        && raw.len() <= 128
        && !raw.is_empty()
        && raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        && !raw.starts_with('.')
        && !raw.starts_with('-')
        && !raw.contains("..");
    let (stem, ext) = raw.rsplit_once('.').unwrap_or(("", ""));
    let suffix_ok =
        !stem.is_empty() && !ext.is_empty() && ext.bytes().all(|b| b.is_ascii_alphanumeric());
    if charset_ok && suffix_ok {
        Ok(raw.to_string())
    } else {
        Err(invalid())
    }
}

impl Ffmpeg {
    /// ffprobe argv for the speech boundary: local `file:` protocol and the
    /// speech demuxer list set before the single `-i` input.
    pub fn speech_probe_args(input: &Path) -> Result<Vec<String>> {
        Ok(vec![
            "-hide_banner".into(),
            "-v".into(),
            "error".into(),
            "-protocol_whitelist".into(),
            SPEECH_PROTOCOL_WHITELIST.into(),
            "-format_whitelist".into(),
            SPEECH_DEMUXER_WHITELIST.into(),
            "-show_entries".into(),
            PROBE_ENTRIES.into(),
            "-of".into(),
            "json".into(),
            "-i".into(),
            speech_file_arg(input, "input")?,
        ])
    }

    /// ffmpeg argv for the speech boundary. `output_args` is a sequence of
    /// allowlisted audio output options followed by exactly one output path
    /// (last element). The boundary adds `-nostdin`, `-y`, the input guards,
    /// `-vn -sn -dn` and the `-fs` cap.
    pub fn speech_ffmpeg_args(
        input: &Path,
        output_args: &[String],
        max_output_bytes: u64,
    ) -> Result<Vec<String>> {
        if max_output_bytes == 0 {
            return Err(MediaError::InvalidArgument(
                "speech output cap must be at least 1 byte".into(),
            ));
        }
        let (output_raw, options) = output_args.split_last().ok_or_else(|| {
            MediaError::InvalidArgument("speech conversion needs an output path".into())
        })?;
        let output = check_speech_output_path(output_raw)?;
        if output == input {
            return Err(MediaError::InvalidArgument(
                "speech output must differ from its input".into(),
            ));
        }

        let mut args: Vec<String> = vec![
            "-nostdin".into(),
            "-hide_banner".into(),
            "-loglevel".into(),
            "error".into(),
            "-y".into(),
            "-protocol_whitelist".into(),
            SPEECH_PROTOCOL_WHITELIST.into(),
            "-format_whitelist".into(),
            SPEECH_DEMUXER_WHITELIST.into(),
            "-i".into(),
            speech_file_arg(input, "input")?,
        ];
        let mut i = 0;
        while i < options.len() {
            let flag = options[i].as_str();
            let kind = SPEECH_OUTPUT_OPTIONS
                .iter()
                .find(|(name, _)| *name == flag)
                .map(|(_, kind)| *kind)
                .ok_or_else(|| {
                    MediaError::InvalidArgument(format!(
                        "speech output option not allowed: {flag:?}"
                    ))
                })?;
            args.push(flag.to_string());
            if matches!(kind, SpeechValue::Flag) {
                i += 1;
                continue;
            }
            let value = options.get(i + 1).ok_or_else(|| {
                MediaError::InvalidArgument(format!("speech output option {flag} needs a value"))
            })?;
            if !speech_value_ok(kind, value) {
                return Err(MediaError::InvalidArgument(format!(
                    "speech output option {flag} has a disallowed value"
                )));
            }
            args.push(value.clone());
            i += 2;
        }
        args.extend([
            "-vn".to_string(),
            "-sn".to_string(),
            "-dn".to_string(),
            "-fs".to_string(),
            max_output_bytes.to_string(),
            speech_file_arg(output, "output")?,
        ]);
        Ok(args)
    }

    /// Probe one private staging file through the speech boundary. A probe
    /// with no audio stream is an error: it is not speech input.
    pub async fn speech_probe(&self, input: &Path) -> Result<Probe> {
        check_speech_input(input).await?;
        let args = Self::speech_probe_args(input)?;
        let stdout = self
            .run_bounded(
                &self.ffprobe_bin,
                &args,
                Some(SPEECH_PROBE_MAX_STDOUT_BYTES),
            )
            .await?;
        let probe = Probe::parse_json(&stdout, "ffprobe")?;
        if probe.audio_stream().is_none() {
            return Err(MediaError::invalid_response(
                "ffprobe",
                format!("no audio stream in {}", speech_name(input)),
            ));
        }
        Ok(probe)
    }

    /// Convert one private staging file through the speech boundary, with
    /// output capped at [`SPEECH_OUTPUT_MAX_BYTES`]. See
    /// [`Ffmpeg::speech_ffmpeg_args`] for the shape of `output_args`.
    ///
    /// Success means the output exists, is a non-empty regular file under
    /// the cap, and probes as audio through [`Ffmpeg::speech_probe`]. A
    /// failed conversion may leave a partial output in the caller's private
    /// directory; the caller owns that directory and its cleanup.
    pub async fn run_speech_ffmpeg(&self, input: &Path, output_args: &[String]) -> Result<()> {
        self.run_speech_ffmpeg_capped(input, output_args, SPEECH_OUTPUT_MAX_BYTES)
            .await
    }

    /// [`Ffmpeg::run_speech_ffmpeg`] with an explicit output cap in bytes
    /// (at most [`SPEECH_OUTPUT_MAX_BYTES`]).
    pub async fn run_speech_ffmpeg_capped(
        &self,
        input: &Path,
        output_args: &[String],
        max_output_bytes: u64,
    ) -> Result<()> {
        let cap = max_output_bytes.min(SPEECH_OUTPUT_MAX_BYTES);
        let args = Self::speech_ffmpeg_args(input, output_args, cap)?;
        // speech_ffmpeg_args proved the last element is a plain output path.
        let output = Path::new(output_args.last().map(String::as_str).unwrap_or_default());
        check_speech_input(input).await?;
        check_speech_output(output).await?;
        self.run_bounded(&self.ffmpeg_bin, &args, None).await?;

        let program = self.ffmpeg_bin.to_string_lossy().into_owned();
        let name = speech_name(output);
        let meta =
            tokio::fs::symlink_metadata(output)
                .await
                .map_err(|e| MediaError::SidecarFailed {
                    program: program.clone(),
                    detail: format!("no output {name}: {}", e.kind()),
                })?;
        if !meta.file_type().is_file() || meta.len() == 0 {
            return Err(MediaError::SidecarFailed {
                program,
                detail: format!("empty or invalid output {name}"),
            });
        }
        // ffmpeg stops muxing once the output crosses -fs (it can overshoot
        // by one write buffer: -fs 2048 measured 8270 bytes on ffmpeg 9.1)
        // and still exits 0, so an output at or past the cap is truncated,
        // not converted.
        if meta.len() >= cap {
            return Err(MediaError::SidecarFailed {
                program,
                detail: format!("output {name} reached the {cap}-byte cap"),
            });
        }
        self.speech_probe(output)
            .await
            .map_err(|e| MediaError::SidecarFailed {
                program,
                detail: format!("output {name} is not valid audio: {e}"),
            })?;
        Ok(())
    }

    /// ffmpeg argv for speech concatenation of owned scratch files: the
    /// concat demuxer over one generated list file, safe mode on, local
    /// `file:` protocol only, stream copy, `-fs` output cap. The demuxer
    /// allowlist is the speech list plus `concat` alone; the list itself
    /// is written by [`Ffmpeg::concat_speech_audio`] from validated
    /// basenames, never from caller-supplied paths.
    pub fn speech_concat_args(
        list_file: &Path,
        output: &Path,
        max_output_bytes: u64,
    ) -> Result<Vec<String>> {
        if max_output_bytes == 0 {
            return Err(MediaError::InvalidArgument(
                "speech concat output cap must be at least 1 byte".into(),
            ));
        }
        if output == list_file {
            return Err(MediaError::InvalidArgument(
                "speech concat output must differ from its list file".into(),
            ));
        }
        let formats = format!("{SPEECH_DEMUXER_WHITELIST},concat");
        Ok(vec![
            "-nostdin".into(),
            "-hide_banner".into(),
            "-loglevel".into(),
            "error".into(),
            "-y".into(),
            "-protocol_whitelist".into(),
            SPEECH_PROTOCOL_WHITELIST.into(),
            "-format_whitelist".into(),
            formats,
            "-f".into(),
            "concat".into(),
            "-safe".into(),
            "1".into(),
            "-i".into(),
            speech_file_arg(list_file, "input")?,
            "-c:a".into(),
            "copy".into(),
            "-map_metadata".into(),
            "-1".into(),
            "-vn".into(),
            "-sn".into(),
            "-dn".into(),
            "-fs".into(),
            max_output_bytes.to_string(),
            speech_file_arg(output, "output")?,
        ])
    }

    /// Concatenate owned speech files already staged under `scratch`
    /// (plan 07 S11b). Every input and the output must be a direct child
    /// of `scratch` with a generated ASCII basename
    /// ([`concat_list_basename`]); anything else is refused before any
    /// spawn. The relative concat list is generated in `scratch`, used
    /// once, and removed; a failed run also removes the partial output.
    /// Output is stream-copied under `max_output_bytes` (at most
    /// [`SPEECH_OUTPUT_MAX_BYTES`]); success means the output exists as a
    /// non-empty regular file under the cap. Verifying the container
    /// still matches the inputs is the caller's job (`pack_speech_audio`
    /// re-sniffs before marking anything combined).
    pub async fn concat_speech_audio(
        &self,
        scratch: &Path,
        inputs: &[PathBuf],
        output: &Path,
        max_output_bytes: u64,
    ) -> Result<()> {
        if max_output_bytes == 0 {
            return Err(MediaError::InvalidArgument(
                "speech concat output cap must be at least 1 byte".into(),
            ));
        }
        let cap = max_output_bytes.min(SPEECH_OUTPUT_MAX_BYTES);
        if inputs.len() < 2 {
            return Err(MediaError::InvalidArgument(
                "speech concat needs at least two inputs".into(),
            ));
        }
        if output.parent() != Some(scratch) {
            return Err(MediaError::InvalidArgument(format!(
                "speech concat output is not in the scratch directory: {}",
                speech_name(output)
            )));
        }
        concat_list_basename(output)?;
        let mut names: Vec<String> = Vec::with_capacity(inputs.len());
        for input in inputs {
            if input == output || input.parent() != Some(scratch) {
                return Err(MediaError::InvalidArgument(format!(
                    "speech concat input is not a scratch file: {}",
                    speech_name(input)
                )));
            }
            names.push(concat_list_basename(input)?);
            check_speech_input(input).await?;
        }
        check_speech_output(output).await?;

        let list_file = crate::media_files::generated_path(scratch, "concat", "txt")?;
        let mut list = String::new();
        for name in &names {
            list.push_str(&format!("file '{name}'\n"));
        }
        tokio::fs::write(&list_file, &list).await.map_err(|e| {
            MediaError::Io(format!(
                "write speech concat list {}: {}",
                speech_name(&list_file),
                e.kind()
            ))
        })?;

        let program = self.ffmpeg_bin.to_string_lossy().into_owned();
        let name = speech_name(output);
        let mut outcome: Result<()> = match Self::speech_concat_args(&list_file, output, cap) {
            Ok(args) => self
                .run_bounded(&self.ffmpeg_bin, &args, None)
                .await
                .map(|_| ()),
            Err(e) => Err(e),
        };
        if outcome.is_ok() {
            outcome = match tokio::fs::symlink_metadata(output).await {
                Ok(meta) if meta.file_type().is_file() && meta.len() > 0 && meta.len() < cap => {
                    Ok(())
                }
                Ok(meta) => Err(MediaError::SidecarFailed {
                    program: program.clone(),
                    detail: format!(
                        "output {name} is empty, invalid, or reached the {cap}-byte cap ({} bytes)",
                        meta.len()
                    ),
                }),
                Err(e) => Err(MediaError::SidecarFailed {
                    program: program.clone(),
                    detail: format!("no output {name}: {}", e.kind()),
                }),
            };
        }
        let _ = tokio::fs::remove_file(&list_file).await;
        if outcome.is_err() {
            let _ = tokio::fs::remove_file(output).await;
        }
        outcome
    }

    /// Spawn with null stdin and stderr, optionally capture at most
    /// `stdout_limit` bytes of stdout, and kill the child if the timeout
    /// fires or the future is dropped. Errors carry the exit code only, never
    /// stderr (which echoes input paths).
    async fn run_bounded(
        &self,
        program: &Path,
        args: &[String],
        stdout_limit: Option<usize>,
    ) -> Result<Vec<u8>> {
        let program_name = program.to_string_lossy().into_owned();
        let mut cmd = tokio::process::Command::new(program);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(if stdout_limit.is_some() {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stderr(Stdio::null())
            .kill_on_drop(true);
        let mut child = cmd.spawn().map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                MediaError::SidecarMissing {
                    program: program_name.clone(),
                }
            } else {
                MediaError::SidecarFailed {
                    program: program_name.clone(),
                    detail: format!("spawn: {}", e.kind()),
                }
            }
        })?;
        let stdout = child.stdout.take();
        let work = async {
            let mut buf = Vec::new();
            if let (Some(pipe), Some(limit)) = (stdout, stdout_limit) {
                use tokio::io::AsyncReadExt;
                pipe.take(limit as u64 + 1)
                    .read_to_end(&mut buf)
                    .await
                    .map_err(|e| format!("read stdout: {}", e.kind()))?;
                if buf.len() > limit {
                    return Err(format!("stdout exceeded {limit} bytes"));
                }
            }
            let status = child
                .wait()
                .await
                .map_err(|e| format!("wait: {}", e.kind()))?;
            if status.success() {
                Ok(buf)
            } else {
                Err(format!("exit {:?}", status.code()))
            }
        };
        // On timeout or an oversized stdout, dropping `work` drops `child`,
        // and kill_on_drop terminates the process.
        match tokio::time::timeout(self.timeout, work).await {
            Ok(Ok(buf)) => Ok(buf),
            Ok(Err(detail)) => Err(MediaError::SidecarFailed {
                program: program_name,
                detail,
            }),
            Err(_) => Err(MediaError::SidecarFailed {
                program: program_name,
                detail: format!("timed out after {:?}", self.timeout),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argv_templates_are_fixed_and_exact() {
        let args =
            Ffmpeg::transcode_for_stt_args(Path::new("in.webm"), Path::new("out.m4a")).unwrap();
        assert_eq!(
            args,
            vec![
                "-y",
                "-i",
                "in.webm",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "aac",
                "-b:a",
                "32k",
                "-movflags",
                "+faststart",
                "out.m4a"
            ]
        );
        let probe = Ffmpeg::probe_args(Path::new("clip.mp4")).unwrap();
        assert_eq!(probe.last().unwrap(), "clip.mp4");
        assert!(probe.contains(&"json".to_string()));
        let thumb = Ffmpeg::thumbnail_args(Path::new("v.mp4"), Path::new("t.jpg"), 1.5).unwrap();
        assert!(thumb.contains(&"1.500".to_string()));
        assert!(Ffmpeg::thumbnail_args(Path::new("v.mp4"), Path::new("t.jpg"), -1.0).is_err());
        assert!(Ffmpeg::extract_audio_args(Path::new("v.mp4"), Path::new("a.wav"), 0).is_err());
    }

    #[test]
    fn injection_filenames_rejected_or_single_argv() {
        // Shell metachars are inert: exactly one argv element, verbatim.
        let evil = Path::new("x\"; rm -rf / #.wav");
        let args = Ffmpeg::probe_args(evil).unwrap();
        assert_eq!(args.last().unwrap(), evil.to_str().unwrap());
        assert_eq!(
            args.iter().filter(|a| *a == evil.to_str().unwrap()).count(),
            1
        );
        // Option injection and control chars are refused outright.
        assert!(Ffmpeg::probe_args(Path::new("-i")).is_err());
        assert!(Ffmpeg::probe_args(Path::new("--output")).is_err());
        assert!(Ffmpeg::probe_args(Path::new("a\nb.wav")).is_err());
        assert!(Ffmpeg::transcode_for_stt_args(Path::new("-x"), Path::new("o.m4a")).is_err());
        assert!(Ffmpeg::transcode_for_stt_args(Path::new("i.wav"), Path::new("-o")).is_err());
    }

    #[test]
    fn probe_parsing_tolerant_and_typed() {
        let json = br#"{"format":{"duration":"2.500000"},"streams":[
            {"codec_type":"video","width":640,"height":360},
            {"codec_type":"audio","sample_rate":"44100","channels":2}]}"#;
        let p = Probe::parse_json(json, "ffprobe").unwrap();
        assert_eq!(p.duration_secs, Some(2.5));
        assert_eq!(p.video_stream().unwrap().width, Some(640));
        let a = p.audio_stream().unwrap();
        assert_eq!((a.sample_rate, a.channels), (Some(44100), Some(2)));
        // Malformed variants error, never panic.
        for bad in [
            &b"not json"[..],
            b"{}",
            b"{\"streams\":[{}]}",
            b"{\"format\":{\"duration\":\"N/A\"}}",
        ] {
            let _ = Probe::parse_json(bad, "ffprobe").unwrap_or_else(|_| Probe {
                duration_secs: None,
                streams: vec![],
            });
        }
        assert!(Probe::parse_json(b"not json", "ffprobe").is_err());
        let empty = Probe::parse_json(b"{}", "ffprobe").unwrap();
        assert!(empty.duration_secs.is_none() && empty.streams.is_empty());
        let na = Probe::parse_json(br#"{"format":{"duration":"N/A"}}"#, "ffprobe").unwrap();
        assert!(na.duration_secs.is_none());
    }

    #[tokio::test]
    async fn missing_binary_is_typed_error() {
        let ff = Ffmpeg {
            ffmpeg_bin: PathBuf::from("ffmpeg-definitely-missing-xyz"),
            ffprobe_bin: PathBuf::from("ffprobe-definitely-missing-xyz"),
            timeout: Duration::from_secs(5),
        };
        match ff.probe(Path::new("whatever.wav")).await {
            Err(MediaError::SidecarMissing { program }) => assert!(program.contains("ffprobe")),
            other => panic!("expected SidecarMissing, got {other:?}"),
        }
        match ff
            .transcode_for_stt(Path::new("a.wav"), Path::new("b.m4a"))
            .await
        {
            Err(MediaError::SidecarMissing { .. }) => {}
            other => panic!("expected SidecarMissing, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn real_ffmpeg_roundtrip_when_present() {
        let ff = Ffmpeg::default();
        // Clean typed error if the host lacks ffmpeg entirely.
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("tone.wav");
        let built = Ffmpeg::probe_args(&wav).unwrap(); // builds fine regardless
        assert!(!built.is_empty());
        let make = ff
            .run_ffmpeg(&[
                "-y".into(),
                "-f".into(),
                "lavfi".into(),
                "-i".into(),
                "sine=frequency=440:duration=1".into(),
                "-ar".into(),
                "44100".into(),
                wav.to_string_lossy().into_owned(),
            ])
            .await;
        if matches!(make, Err(MediaError::SidecarMissing { .. })) {
            eprintln!("ffmpeg absent on host; roundtrip skipped (typed error asserted)");
            return;
        }
        make.unwrap();
        let probe = ff.probe(&wav).await.unwrap();
        assert!(probe.duration_secs.unwrap_or(0.0) > 0.9, "probe={probe:?}");
        assert_eq!(probe.audio_stream().unwrap().sample_rate, Some(44100));
        let m4a = dir.path().join("tone.m4a");
        ff.transcode_for_stt(&wav, &m4a).await.unwrap();
        assert!(m4a.metadata().unwrap().len() > 0);
        let p2 = ff.probe(&m4a).await.unwrap();
        assert_eq!(p2.audio_stream().unwrap().sample_rate, Some(16000));
        assert_eq!(p2.audio_stream().unwrap().channels, Some(1));
    }

    /// Owner-only staging directory, as the speech boundary requires.
    /// (`tempfile::tempdir()` alone uses the umask default, e.g. 0755.)
    fn private_tempdir() -> tempfile::TempDir {
        let mut builder = tempfile::Builder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(std::fs::Permissions::from_mode(0o700));
        }
        builder.tempdir().unwrap()
    }

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| s.to_string()).collect()
    }

    /// Value following `flag` in `args`, asserting the flag sits before `-i`.
    fn value_before_input<'a>(args: &'a [String], flag: &str) -> &'a str {
        let at = args
            .iter()
            .position(|a| a == flag)
            .unwrap_or_else(|| panic!("{flag} missing from {args:?}"));
        let input_at = args.iter().position(|a| a == "-i").expect("-i missing");
        assert!(at < input_at, "{flag} must precede -i: {args:?}");
        &args[at + 1]
    }

    #[test]
    fn speech_probe_disables_external_input() {
        let input = Path::new("/private/stage/clip.ogg");
        let args = Ffmpeg::speech_probe_args(input).unwrap();
        assert_eq!(value_before_input(&args, "-protocol_whitelist"), "file");
        let demuxers = value_before_input(&args, "-format_whitelist");
        for needed in ["ogg", "wav", "mp3", "mov", "matroska", "flac"] {
            assert!(demuxers.split(',').any(|d| d == needed), "{demuxers}");
        }
        for banned in ["hls", "concat", "dash", "image2", "lavfi", "tee", "data"] {
            assert!(!demuxers.split(',').any(|d| d == banned), "{demuxers}");
        }
        // Exactly one input, forced onto the file protocol, and last.
        assert_eq!(args.iter().filter(|a| *a == "-i").count(), 1);
        assert_eq!(args.last().unwrap(), "file:/private/stage/clip.ogg");
        assert_eq!(
            args.iter().filter(|a| a.contains("clip.ogg")).count(),
            1,
            "{args:?}"
        );
        // No stdout/stdin path and no protocol other than the forced file:.
        assert!(!args.iter().any(|a| a == "-" || a.starts_with("pipe:")));

        // The converter argv carries the same input guard plus -nostdin, an
        // -fs cap, and a single file: output with no stdout path.
        let run = Ffmpeg::speech_ffmpeg_args(
            input,
            &strings(&["-c:a", "aac", "-b:a", "32k", "/private/stage/out.m4a"]),
            4096,
        )
        .unwrap();
        assert_eq!(run[0], "-nostdin");
        assert_eq!(value_before_input(&run, "-protocol_whitelist"), "file");
        assert_eq!(value_before_input(&run, "-format_whitelist"), demuxers);
        assert_eq!(run.iter().filter(|a| *a == "-i").count(), 1);
        let fs_at = run.iter().position(|a| a == "-fs").expect("-fs missing");
        assert_eq!(run[fs_at + 1], "4096");
        assert_eq!(run.last().unwrap(), "file:/private/stage/out.m4a");
        assert!(!run.iter().any(|a| a == "-" || a.starts_with("pipe:")));
        assert!(run.contains(&"-vn".to_string()));
        assert!(Ffmpeg::speech_probe_args(Path::new("-i")).is_err());
    }

    #[test]
    fn speech_output_args_are_allowlisted() {
        let input = Path::new("in.wav");
        let ok = |args: &[&str]| Ffmpeg::speech_ffmpeg_args(input, &strings(args), 1024);
        // Shapes the speech callers need.
        ok(&[
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "aac",
            "-b:a",
            "32k",
            "-movflags",
            "+faststart",
            "out.m4a",
        ])
        .unwrap();
        ok(&[
            "-af",
            "silenceremove=start_periods=1:start_threshold=-40dB:start_silence=0.3:stop_periods=-1:stop_threshold=-40dB:stop_silence=0.3",
            "out.wav",
        ])
        .unwrap();
        ok(&[
            "-ss",
            "12.5",
            "-t",
            "30",
            "-map",
            "0:a:0",
            "-c:a",
            "copy",
            "part-001.m4a",
        ])
        .unwrap();
        ok(&[
            "-c:a",
            "libopus",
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
            "-map_metadata",
            "-1",
            "voice.ogg",
        ])
        .unwrap();

        // Every way out of the boundary is refused before any spawn.
        for bad in [
            &["-"][..],
            &["pipe:1"],
            &["http://example.invalid/out.wav"],
            &["-c:a", "aac", "-"],
            &["-i", "/etc/passwd", "out.wav"],
            &["-af", "amovie=/etc/passwd", "out.wav"],
            &["-af", "aresample=16000;[x]anull", "out.wav"],
            &["-af", "ametadata=mode=print:file=leak.txt", "out.wav"],
            &["-filter_complex", "anull", "out.wav"],
            &["-f", "segment", "out%03d.wav"],
            &["-f", "tee", "out.wav"],
            &["-fs", "99999999999", "out.wav"],
            &["-protocol_whitelist", "file,http", "out.wav"],
            &["-c:a", "aac; rm -rf /", "out.wav"],
            &["-ss", "1e9", "out.wav"],
            &["-map", "0:v", "out.wav"],
            &["-ac"],
            &[],
            &["-c:a", "aac", "-b:a"],
            &["-y", "out.wav"],
        ] {
            assert!(ok(bad).is_err(), "accepted unsafe output args {bad:?}");
        }
        // Output must not be the input.
        assert!(ok(&["in.wav"]).is_err());
        assert!(Ffmpeg::speech_ffmpeg_args(input, &strings(&["out.wav"]), 0).is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn speech_inputs_must_be_private_regular_files() {
        use std::os::unix::fs::PermissionsExt;
        let ff = Ffmpeg {
            ffmpeg_bin: PathBuf::from("ffmpeg-definitely-missing-xyz"),
            ffprobe_bin: PathBuf::from("ffprobe-definitely-missing-xyz"),
            timeout: Duration::from_secs(5),
        };
        let dir = private_tempdir();
        let wav = dir.path().join("a.wav");
        std::fs::write(&wav, b"RIFF....WAVE").unwrap();
        let out = vec![dir.path().join("b.m4a").to_string_lossy().into_owned()];

        // Valid private input reaches the spawn: the binary is missing.
        assert!(matches!(
            ff.speech_probe(&wav).await,
            Err(MediaError::SidecarMissing { .. })
        ));
        assert!(matches!(
            ff.run_speech_ffmpeg(&wav, &out).await,
            Err(MediaError::SidecarMissing { .. })
        ));

        // A symlink, a missing file, a directory and an empty file are
        // refused before any spawn (InvalidArgument, not SidecarMissing).
        let link = dir.path().join("link.wav");
        std::os::unix::fs::symlink(&wav, &link).unwrap();
        let empty = dir.path().join("empty.wav");
        std::fs::write(&empty, b"").unwrap();
        let folder = dir.path().join("folder.wav");
        std::fs::create_dir(&folder).unwrap();
        for bad in [&link, &dir.path().join("missing.wav"), &empty, &folder] {
            let err = ff.speech_probe(bad).await.unwrap_err();
            assert!(matches!(err, MediaError::InvalidArgument(_)), "{err:?}");
            let err = ff.run_speech_ffmpeg(bad, &out).await.unwrap_err();
            assert!(matches!(err, MediaError::InvalidArgument(_)), "{err:?}");
        }

        // A group/world-accessible directory is not a private staging dir,
        // and the error names only the basename.
        let shared = dir.path().join("shared-secret-dir");
        std::fs::create_dir(&shared).unwrap();
        std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o755)).unwrap();
        let exposed = shared.join("c.wav");
        std::fs::write(&exposed, b"RIFF....WAVE").unwrap();
        let err = ff.speech_probe(&exposed).await.unwrap_err();
        assert!(matches!(err, MediaError::InvalidArgument(_)), "{err:?}");
        assert!(!err.to_string().contains("shared-secret-dir"), "{err}");
        // An output in a shared directory, or an existing symlink output, is
        // refused as well.
        let shared_out = vec![shared.join("d.m4a").to_string_lossy().into_owned()];
        assert!(matches!(
            ff.run_speech_ffmpeg(&wav, &shared_out).await,
            Err(MediaError::InvalidArgument(_))
        ));
        let out_link = dir.path().join("out-link.m4a");
        std::os::unix::fs::symlink(&exposed, &out_link).unwrap();
        let link_out = vec![out_link.to_string_lossy().into_owned()];
        assert!(matches!(
            ff.run_speech_ffmpeg(&wav, &link_out).await,
            Err(MediaError::InvalidArgument(_))
        ));
    }

    #[tokio::test]
    async fn real_speech_ffmpeg_bounded_when_present() {
        let ff = Ffmpeg::default();
        let dir = private_tempdir();
        let wav = dir.path().join("tone.wav");
        let make = ff
            .run_ffmpeg(&[
                "-y".into(),
                "-f".into(),
                "lavfi".into(),
                "-i".into(),
                "sine=frequency=440:duration=1".into(),
                "-ar".into(),
                "44100".into(),
                wav.to_string_lossy().into_owned(),
            ])
            .await;
        if matches!(make, Err(MediaError::SidecarMissing { .. })) {
            eprintln!("ffmpeg absent on host; speech roundtrip skipped (typed error asserted)");
            return;
        }
        make.unwrap();

        let probe = ff.speech_probe(&wav).await.unwrap();
        assert!(probe.duration_secs.unwrap_or(0.0) > 0.9, "probe={probe:?}");
        assert_eq!(probe.audio_stream().unwrap().sample_rate, Some(44100));

        let m4a = dir.path().join("tone.m4a");
        let mut out: Vec<String> = STT_M4A_ENCODE_ARGS.iter().map(|s| s.to_string()).collect();
        out.push(m4a.to_string_lossy().into_owned());
        ff.run_speech_ffmpeg(&wav, &out).await.unwrap();
        let p2 = ff.speech_probe(&m4a).await.unwrap();
        assert_eq!(p2.audio_stream().unwrap().sample_rate, Some(16000));
        assert_eq!(p2.audio_stream().unwrap().channels, Some(1));

        // An output that hits the -fs cap is a failed conversion.
        let capped = dir.path().join("capped.wav");
        let err = ff
            .run_speech_ffmpeg_capped(&wav, &strings(&[capped.to_str().unwrap()]), 2048)
            .await
            .unwrap_err();
        assert!(matches!(err, MediaError::SidecarFailed { .. }), "{err:?}");

        // Reference/playlist demuxers are off: an HLS playlist or an ffconcat
        // script dressed as audio cannot make the sidecar open another file.
        // (Recent ffmpeg already refuses HLS under a non-playlist suffix; the
        // concat script is the case only the demuxer allowlist stops.)
        let hls = dir.path().join("playlist.ogg");
        std::fs::write(
            &hls,
            format!(
                "#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\n{}\n#EXT-X-ENDLIST\n",
                wav.display()
            ),
        )
        .unwrap();
        let concat = dir.path().join("script.wav");
        std::fs::write(&concat, "ffconcat version 1.0\nfile 'tone.wav'\n").unwrap();
        // The generic probe follows the script into tone.wav; the speech
        // probe refuses to open it at all.
        assert!(ff.probe(&concat).await.is_ok());
        for disguised in [&hls, &concat] {
            assert!(
                ff.speech_probe(disguised).await.is_err(),
                "{disguised:?} probed"
            );
            let out = dir.path().join("never.wav");
            assert!(
                ff.run_speech_ffmpeg(disguised, &[out.to_string_lossy().into_owned()])
                    .await
                    .is_err()
            );
        }

        // A malformed file with an accepted suffix fails the probe.
        let junk = dir.path().join("junk.mp3");
        std::fs::write(&junk, b"definitely not audio at all").unwrap();
        assert!(ff.speech_probe(&junk).await.is_err());
    }
}
