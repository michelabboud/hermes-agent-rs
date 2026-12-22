//! Cloud STT preparation: one audio file in, one transcript out.
//!
//! [`transcribe_file`] is the file-to-provider orchestration for cloud
//! speech-to-text. It ports the upstream Python flow of
//! `speech/transcription/audio.py::_trim_silence_for_cloud_stt` and
//! `speech/transcription/chunking.py::transcribe_oversized`
//! (`_cut_points`, `_split`) on top of the S06 boundary
//! ([`crate::speech_audio`] and the `speech_*` entry points of
//! [`crate::ffmpeg`]):
//!
//! 0. Formats vendors do not take are normalized first
//!    (`_prepare_audio_for_transcription`): CAF is converted to 16 kHz mono
//!    WAV through the S06 converter, and Silk is decoded to WAV by the
//!    operator's `stt.silk.decoder` program ([`SttPrepOptions::silk_decoder`])
//!    or refused when none is configured. The WAV, uploaded as
//!    `<stem>.wav`, is then "the original" below; a failed conversion is an
//!    error, never an upload of the CAF or Silk bytes.
//! 1. The source is validated by [`validate_audio`] and read once, bounded,
//!    into memory. That in-memory copy is "the original": whenever trimming
//!    is skipped, fails or is not worth it, exactly those bytes are uploaded
//!    under the original basename.
//! 2. When ffmpeg work may be needed, the bytes are staged in one private
//!    (`0700`) [`tempfile::TempDir`] — the S06 converter only accepts files in
//!    owner-only directories — and probed for duration.
//! 3. Audio of at least [`CLOUD_TRIM_MIN_SECS`] is best-effort trimmed with
//!    `silenceremove`. The trimmed file replaces the original only when it is
//!    non-empty, smaller, and still at least `max(0.3, 2 * keep)` seconds
//!    long; any failure, including a missing ffmpeg, keeps the original.
//! 4. Each request is bounded by the lesser of the provider byte limit and
//!    [`MAX_SEGMENT_BYTES`], plus the provider duration limit. Audio over
//!    either is transcoded to 16 kHz mono AAC ([`STT_M4A_ENCODE_ARGS`]); if
//!    that still does not fit, it is cut into sequential clips at pauses,
//!    with 90 % headroom under the limits, a lookback of at most 60 s for a
//!    pause before each cut, and at most [`MAX_SEGMENTS`] clips. Every clip's
//!    size and duration are measured before the first upload; if any clip is
//!    over a limit nothing is sent.
//! 5. Clips are transcribed in order with the caller's hints unchanged, the
//!    non-blank texts are joined with one space, and the first provider error
//!    is returned as the result — never a partial transcript.
//!
//! Local providers (`local`, `local_command`) and any provider prepared
//! with [`SttPrepOptions::cloud`] false skip steps 2–5 entirely: the
//! validated original (CAF/Silk normalized to WAV as in step 0) is
//! transcribed in one call, with no trim, transcode, split or
//! per-request limits. Remote providers still use the configured caps.
//!
//! All temporary files live under the one `TempDir`, which is removed when it
//! drops, on success and on every error path.
//!
//! Pause detection: the S06 boundary discards ffmpeg's stderr and does not
//! admit `silencedetect`, so instead of parsing ffmpeg logs (as upstream
//! does) the clip source is decoded through the same boundary to a mono
//! 16-bit PCM WAV and quiet stretches are found here, by RMS level against
//! the trim threshold. If that analysis cannot run, cuts fall back to the
//! hard targets, which honour the same limits and the same pre-upload checks.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use tempfile::TempDir;
use tokio::io::AsyncWriteExt;

use crate::error::{MediaError, Result};
use crate::ffmpeg::{Ffmpeg, SPEECH_OUTPUT_MAX_BYTES, STT_M4A_ENCODE_ARGS, validate_argv_path};
use crate::speech_audio::{
    MAX_SPEECH_SOURCE_BYTES, read_audio_upload, upload_limit, validate_audio,
};
use crate::stt::{AudioUpload, SttOptions, SttProvider, Transcript};

/// Cloud audio shorter than this is never trimmed (upstream threshold).
pub const CLOUD_TRIM_MIN_SECS: f64 = 12.0;

/// Largest single upload held in memory, whatever the provider accepts.
pub const MAX_SEGMENT_BYTES: usize = 25 * 1024 * 1024;

/// Most clips one recording may be cut into.
pub const MAX_SEGMENTS: usize = 64;

/// Default `silenceremove` threshold, dBFS.
pub const DEFAULT_TRIM_THRESHOLD_DB: i32 = -40;

/// Default silence kept at each trimmed edge, milliseconds.
pub const DEFAULT_TRIM_KEEP_MS: u32 = 300;

/// A trimmed result shorter than this is never used, whatever `keep_ms` is.
const MIN_TRIMMED_SECS: f64 = 0.3;

/// Fraction of each limit a planned clip may use, so encoder padding and
/// container overhead still fit (upstream headroom).
const SPLIT_HEADROOM: f64 = 0.9;

/// Furthest a cut looks back from its target for a pause (upstream cap).
const PAUSE_LOOKBACK_MAX_SECS: f64 = 60.0;

/// Shortest quiet stretch treated as a pause worth cutting in.
const MIN_PAUSE_SECS: f64 = 0.3;

/// Window over which the analysis computes one RMS level.
const ANALYSIS_FRAME_SECS: f64 = 0.02;

/// Analysis sample-rate bounds: 16 kHz where the decoded WAV fits the
/// converter cap, down to 1 kHz for very long recordings (pauses are still
/// visible at that rate; below it the analysis is skipped).
const ANALYSIS_MAX_RATE: u32 = 16_000;
const ANALYSIS_MIN_RATE: u32 = 1_000;

/// Silence trimming applied to cloud transcription input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SttPrepOptions {
    /// Whether the provider is a cloud (HTTP) provider (default `true`).
    /// `false` marks a local or named command provider: preparation
    /// then routes the validated original upload straight to one
    /// transcription call, with no cloud trim, transcode or chunk
    /// split. Providers named `local` or `local_command` always take
    /// that branch, whatever this flag says.
    pub cloud: bool,
    /// Trim leading and trailing silence from audio of at least
    /// [`CLOUD_TRIM_MIN_SECS`] before upload.
    pub trim_silence: bool,
    /// Level below which audio counts as silence, dBFS (at most 0).
    pub threshold_db: i32,
    /// Silence kept at each trimmed edge, milliseconds.
    pub keep_ms: u32,
    /// Operator-only `stt.silk.decoder`: absolute path of a program that
    /// decodes Silk voice notes, run as `<decoder> <input> <output.wav>`.
    /// `None` (the default) refuses Silk input.
    pub silk_decoder: Option<PathBuf>,
}

impl Default for SttPrepOptions {
    fn default() -> Self {
        Self {
            cloud: true,
            trim_silence: true,
            threshold_db: DEFAULT_TRIM_THRESHOLD_DB,
            keep_ms: DEFAULT_TRIM_KEEP_MS,
            silk_decoder: None,
        }
    }
}

/// Per-request limits for one provider call.
#[derive(Debug, Clone, Copy, PartialEq)]
struct UploadLimits {
    /// Largest upload, bytes.
    max_bytes: usize,
    /// Longest upload, seconds, where the model has a cap.
    max_duration: Option<f64>,
}

impl UploadLimits {
    /// Provider limits for `provider` and the requested model, with the byte
    /// limit lowered to [`MAX_SEGMENT_BYTES`].
    fn for_provider(provider: &dyn SttProvider, opts: &SttOptions) -> Self {
        let model = opts.model.as_deref().unwrap_or("");
        let (max_bytes, max_duration) = upload_limit(provider.name(), model);
        Self {
            max_bytes: max_bytes.min(MAX_SEGMENT_BYTES),
            max_duration,
        }
    }

    /// Whether `bytes` of audio lasting `duration` fit one request. An
    /// unmeasured duration fits (upstream sends it and lets the vendor
    /// decide), as long as the bytes fit.
    fn fits(&self, bytes: u64, duration: Option<f64>) -> bool {
        let bytes_ok = bytes <= self.max_bytes as u64;
        let duration_ok = match (self.max_duration, duration) {
            (Some(cap), Some(secs)) => secs <= cap,
            _ => true,
        };
        bytes_ok && duration_ok
    }

    fn describe(&self) -> String {
        match self.max_duration {
            Some(cap) => format!("{} bytes or {cap} seconds", self.max_bytes),
            None => format!("{} bytes", self.max_bytes),
        }
    }
}

/// Transcribe one audio file with a cloud provider, trimming silence and
/// splitting recordings over the provider's per-request limits.
///
/// `path` is a caller-owned file; it is validated with [`validate_audio`]
/// and never modified. Limits come from
/// [`upload_limit`]`(provider.name(), opts.model)`, with bytes capped at
/// [`MAX_SEGMENT_BYTES`]; when `opts.model` is `None` no model-specific
/// duration cap applies. Errors keep the upstream prefixes (`File not
/// found:`, `Unsupported format:`, `File too large:`) and name the file by
/// basename only.
pub async fn transcribe_file(
    provider: &dyn SttProvider,
    path: &Path,
    opts: &SttOptions,
    prep: &SttPrepOptions,
    ffmpeg: &Ffmpeg,
) -> Result<Transcript> {
    let limits = UploadLimits::for_provider(provider, opts);
    transcribe_with_limits(provider, path, opts, prep, ffmpeg, limits).await
}

/// [`transcribe_file`] with explicit limits.
async fn transcribe_with_limits(
    provider: &dyn SttProvider,
    path: &Path,
    opts: &SttOptions,
    prep: &SttPrepOptions,
    ffmpeg: &Ffmpeg,
    limits: UploadLimits,
) -> Result<Transcript> {
    let size = validate_audio(path).await?;
    let name = display_name(path);
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .ok_or_else(|| {
            MediaError::InvalidArgument(format!("Unsupported format: {name} has no extension"))
        })?;

    // Local providers, and named command providers prepared with
    // `cloud: false`, transcribe the validated original directly: no
    // cloud trim, transcode, chunk split or per-request upload limits.
    if !prep.cloud || is_local_provider_name(provider.name()) {
        return transcribe_local_direct(provider, path, &ext, opts, prep, ffmpeg).await;
    }

    // CAF and Silk are converted to WAV first; no vendor sees either.
    let normalized = normalize_voice_input(path, &ext, prep, ffmpeg).await?;
    let source_size = normalized
        .as_ref()
        .map_or(size, |input| input.upload.data.len() as u64);
    let needs_media =
        prep.trim_silence || limits.max_duration.is_some() || !limits.fits(source_size, None);

    let (workspace, staged, original, ext) = match normalized {
        Some(input) => {
            if !needs_media {
                return transcribe_clips(provider, opts, &[Clip::Memory(input.upload)]).await;
            }
            (input.workspace, input.wav, input.upload, "wav".to_string())
        }
        None => {
            if !needs_media {
                let upload = read_audio_upload(path, limits.max_bytes).await?;
                return transcribe_clips(provider, opts, &[Clip::Memory(upload)]).await;
            }
            let original = read_audio_upload(path, MAX_SPEECH_SOURCE_BYTES).await?;
            let workspace = Workspace::new()?;
            let staged = workspace
                .write_new(&format!("source.{ext}"), &original.data)
                .await?;
            (workspace, staged, original, ext)
        }
    };
    let duration = measure_duration(ffmpeg, &staged).await;
    let mut current = Prepared {
        path: staged,
        upload: original,
        duration,
    };

    if prep.trim_silence && duration.is_some_and(|secs| secs >= CLOUD_TRIM_MIN_SECS) {
        // Best effort by design: any trim failure keeps the original.
        if let Ok(Some(trimmed)) = trim_silence(ffmpeg, &workspace, &current, prep, &ext).await {
            current = trimmed;
        }
    }

    if limits.fits(current.upload.data.len() as u64, current.duration) {
        return transcribe_clips(provider, opts, &[Clip::Memory(current.upload)]).await;
    }

    let parts = split_for_upload(ffmpeg, &workspace, &current, prep, limits, &name).await?;
    let clips: Vec<Clip> = parts
        .into_iter()
        .map(|path| Clip::File {
            path,
            max_bytes: limits.max_bytes,
        })
        .collect();
    // `workspace` (and every clip file) is removed when it drops after this.
    transcribe_clips(provider, opts, &clips).await
}

/// The audio that will be uploaded if it fits: a staged file, its bytes as
/// an upload (original basename), and its measured duration.
struct Prepared {
    path: PathBuf,
    upload: AudioUpload,
    duration: Option<f64>,
}

/// One owner-only temporary directory for every file this call creates.
struct Workspace {
    dir: TempDir,
}

impl Workspace {
    fn new() -> Result<Self> {
        let mut builder = tempfile::Builder::new();
        builder.prefix("hermes-stt-");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(std::fs::Permissions::from_mode(0o700));
        }
        let dir = builder.tempdir().map_err(|e| {
            MediaError::Io(format!(
                "cannot create private speech workspace: {}",
                e.kind()
            ))
        })?;
        Ok(Self { dir })
    }

    fn path(&self, file_name: &str) -> PathBuf {
        self.dir.path().join(file_name)
    }

    /// Create `file_name` (owner-only, must not exist) holding `data`.
    async fn write_new(&self, file_name: &str, data: &[u8]) -> Result<PathBuf> {
        let path = self.path(file_name);
        let mut options = tokio::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        options.mode(0o600);
        let io_err = |what: &str, e: std::io::Error| {
            MediaError::Io(format!(
                "cannot {what} staged audio {file_name}: {}",
                e.kind()
            ))
        };
        let mut file = options.open(&path).await.map_err(|e| io_err("create", e))?;
        file.write_all(data).await.map_err(|e| io_err("write", e))?;
        file.flush().await.map_err(|e| io_err("flush", e))?;
        Ok(path)
    }
}

/// A CAF or Silk source converted to WAV: the workspace that holds it, the
/// staged WAV, and its bytes as an upload named `<original stem>.wav`.
struct NormalizedInput {
    workspace: Workspace,
    wav: PathBuf,
    upload: AudioUpload,
}

/// True for the reserved local provider names, which always take the
/// local preparation branch (the `local` file adapter and the reserved
/// `local_command` command provider).
fn is_local_provider_name(name: &str) -> bool {
    matches!(name.trim(), "local" | "local_command")
}

/// Transcribe one validated source with a local (or non-cloud command)
/// provider in a single call, with the caller's hints unchanged.
///
/// CAF and Silk are first normalized to WAV exactly as on the cloud
/// path (a failed conversion is an error, never the original bytes).
/// Every other format goes up as the validated original, read under
/// [`MAX_SPEECH_SOURCE_BYTES`]; there is no silence trim, no
/// transcode, no chunk split and no per-request provider limit.
async fn transcribe_local_direct(
    provider: &dyn SttProvider,
    path: &Path,
    ext: &str,
    opts: &SttOptions,
    prep: &SttPrepOptions,
    ffmpeg: &Ffmpeg,
) -> Result<Transcript> {
    let upload = match normalize_voice_input(path, ext, prep, ffmpeg).await? {
        Some(input) => input.upload,
        None => read_audio_upload(path, MAX_SPEECH_SOURCE_BYTES).await?,
    };
    provider.transcribe(&upload, opts).await
}

/// Convert formats that cloud vendors do not take to 16 kHz mono WAV before
/// any trim, split or upload (upstream `_prepare_audio_for_transcription`).
/// CAF goes through the S06 converter; Silk goes through the operator's
/// [`SttPrepOptions::silk_decoder`] and is refused without one. Every other
/// format passes through unchanged (`Ok(None)`). A failed conversion is an
/// error: the original is never uploaded in its place.
async fn normalize_voice_input(
    path: &Path,
    ext: &str,
    prep: &SttPrepOptions,
    ffmpeg: &Ffmpeg,
) -> Result<Option<NormalizedInput>> {
    match ext {
        "caf" => convert_caf_to_wav(path, ffmpeg).await.map(Some),
        "silk" => match prep.silk_decoder.as_deref() {
            Some(decoder) => decode_silk_to_wav(path, decoder).await.map(Some),
            None => Err(MediaError::InvalidArgument(SILK_DECODER_REQUIRED.into())),
        },
        _ => Ok(None),
    }
}

/// Exact refusal for a CAF source that cannot become a WAV, whatever the
/// cause (missing converter, failed run, invalid output).
const CAF_CONVERSION_FAILED: &str = "CAF audio could not be converted to WAV.";

/// Refusal for Silk input when no decoder is configured. Keeps upstream's
/// `Unsupported format: .silk.` prefix and names the Rust setting.
const SILK_DECODER_REQUIRED: &str = "Unsupported format: .silk. Silk audio needs an \
     external decoder: set stt.silk.decoder to the absolute path of a program run as \
     `<decoder> <input> <output.wav>`.";

/// Output options for 16 kHz mono 16-bit PCM WAV through the S06 boundary
/// (the boundary-safe form of [`Ffmpeg::extract_audio_args`] at 16 kHz, which
/// itself carries `-y -i` and so cannot pass the speech allowlist).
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

/// Largest Silk source handed to the decoder (upstream's 25 MiB cloud cap).
pub const SILK_MAX_SOURCE_BYTES: usize = 25 * 1024 * 1024;

/// Longest a Silk decoder may run (the sidecar timeout used everywhere).
const SILK_DECODER_TIMEOUT: Duration = Duration::from_secs(300);

/// Largest WAV a Silk decoder may write: the converter cap, so the decoded
/// audio can still be trimmed and split through S06.
const SILK_OUTPUT_MAX_BYTES: u64 = SPEECH_OUTPUT_MAX_BYTES;

/// How often the decoder's output size is checked against the cap while it
/// runs, so a runaway decoder cannot fill the disk.
const SILK_OUTPUT_POLL: Duration = Duration::from_millis(100);

/// Name the decoder goes by in errors: the setting, never its path.
const SILK_DECODER_NAME: &str = "stt.silk.decoder";

/// `<stem of path>.wav`, the name a converted upload carries.
fn wav_name(path: &Path) -> String {
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "audio".to_string());
    format!("{stem}.wav")
}

/// True when `data` starts with a RIFF/WAVE header.
fn is_wav(data: &[u8]) -> bool {
    data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"WAVE"
}

/// CAF → 16 kHz mono WAV through the S06 converter in a private workspace.
/// Any failure is [`CAF_CONVERSION_FAILED`].
async fn convert_caf_to_wav(path: &Path, ffmpeg: &Ffmpeg) -> Result<NormalizedInput> {
    let failed = |_: MediaError| MediaError::InvalidArgument(CAF_CONVERSION_FAILED.into());
    let original = read_audio_upload(path, MAX_SPEECH_SOURCE_BYTES).await?;
    let workspace = Workspace::new()?;
    let staged = workspace.write_new("source.caf", &original.data).await?;
    drop(original);
    let wav = workspace.path("converted.wav");
    let mut args: Vec<String> = WAV_16K_MONO_ARGS.iter().map(|s| s.to_string()).collect();
    args.push(wav.to_string_lossy().into_owned());
    // run_speech_ffmpeg proves the output is non-empty, under the cap and
    // probes as audio; the header check proves it is the WAV asked for.
    ffmpeg
        .run_speech_ffmpeg(&staged, &args)
        .await
        .map_err(failed)?;
    validate_audio(&wav).await.map_err(failed)?;
    let mut upload = read_audio_upload(&wav, MAX_SPEECH_SOURCE_BYTES)
        .await
        .map_err(failed)?;
    if !is_wav(&upload.data) {
        return Err(MediaError::InvalidArgument(CAF_CONVERSION_FAILED.into()));
    }
    upload.filename = wav_name(path);
    Ok(NormalizedInput {
        workspace,
        wav,
        upload,
    })
}

/// Silk → WAV through the operator's decoder. The source is capped at
/// [`SILK_MAX_SOURCE_BYTES`] before anything launches; the decoder runs on a
/// private staged copy and its output is validated and capped.
async fn decode_silk_to_wav(path: &Path, decoder: &Path) -> Result<NormalizedInput> {
    if !decoder.is_absolute() {
        return Err(MediaError::InvalidArgument(format!(
            "{SILK_DECODER_NAME} must be an absolute path"
        )));
    }
    let original = read_audio_upload(path, SILK_MAX_SOURCE_BYTES).await?;
    let workspace = Workspace::new()?;
    let staged = workspace.write_new("source.silk", &original.data).await?;
    drop(original);
    let wav = workspace.path("decoded.wav");
    run_silk_decoder(
        decoder,
        &staged,
        &wav,
        workspace.dir.path(),
        SILK_DECODER_TIMEOUT,
        SILK_OUTPUT_MAX_BYTES,
    )
    .await?;

    let invalid = |detail: String| MediaError::SidecarFailed {
        program: SILK_DECODER_NAME.into(),
        detail,
    };
    validate_audio(&wav)
        .await
        .map_err(|e| invalid(format!("output is not usable audio: {e}")))?;
    let mut upload = read_audio_upload(&wav, SILK_OUTPUT_MAX_BYTES as usize)
        .await
        .map_err(|e| invalid(format!("output is not usable audio: {e}")))?;
    if !is_wav(&upload.data) {
        return Err(invalid("output is not a WAV file".into()));
    }
    upload.filename = wav_name(path);
    Ok(NormalizedInput {
        workspace,
        wav,
        upload,
    })
}

/// Run `decoder input output` directly (no shell) with an empty environment,
/// `workdir` as its working directory, null stdio and kill-on-drop. The run
/// fails on a non-zero exit, on `timeout`, or as soon as `output` reaches
/// `max_output_bytes`; the decoder is killed and reaped in the last two cases.
async fn run_silk_decoder(
    decoder: &Path,
    input: &Path,
    output: &Path,
    workdir: &Path,
    timeout: Duration,
    max_output_bytes: u64,
) -> Result<()> {
    validate_argv_path(input, "silk input")?;
    validate_argv_path(output, "silk output")?;
    let failed = |detail: String| MediaError::SidecarFailed {
        program: SILK_DECODER_NAME.into(),
        detail,
    };
    let mut child = tokio::process::Command::new(decoder)
        .arg(input)
        .arg(output)
        .env_clear()
        .current_dir(workdir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                MediaError::SidecarMissing {
                    program: SILK_DECODER_NAME.into(),
                }
            } else {
                failed(format!("spawn: {}", e.kind()))
            }
        })?;

    let deadline = tokio::time::sleep(timeout);
    tokio::pin!(deadline);
    let mut poll = tokio::time::interval(SILK_OUTPUT_POLL);
    let stop_reason = loop {
        tokio::select! {
            status = child.wait() => {
                let status = status.map_err(|e| failed(format!("wait: {}", e.kind())))?;
                if !status.success() {
                    return Err(failed(format!("exit {:?}", status.code())));
                }
                break None;
            }
            () = &mut deadline => break Some(format!("timed out after {timeout:?}")),
            _ = poll.tick() => {
                if output_len(output).await? >= max_output_bytes {
                    break Some(format!("output reached the {max_output_bytes}-byte cap"));
                }
            }
        }
    };
    if let Some(reason) = stop_reason {
        let kill = match child.kill().await {
            Ok(()) => String::new(),
            Err(e) => format!("; kill failed: {}", e.kind()),
        };
        return Err(failed(format!("{reason}{kill}")));
    }
    // Checked once more after exit: a fast decoder can finish between polls.
    if output_len(output).await? >= max_output_bytes {
        return Err(failed(format!(
            "output reached the {max_output_bytes}-byte cap"
        )));
    }
    Ok(())
}

/// Current size of a decoder output that may not exist yet (0 when absent).
async fn output_len(path: &Path) -> Result<u64> {
    match tokio::fs::symlink_metadata(path).await {
        Ok(meta) => Ok(meta.len()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(e) => Err(MediaError::SidecarFailed {
            program: SILK_DECODER_NAME.into(),
            detail: format!("cannot inspect output: {}", e.kind()),
        }),
    }
}

/// Measured duration in seconds, or `None` when ffprobe is missing, fails
/// or reports none. Upstream treats an unmeasurable file the same way: it is
/// still sent when its bytes fit.
async fn measure_duration(ffmpeg: &Ffmpeg, path: &Path) -> Option<f64> {
    ffmpeg
        .speech_probe(path)
        .await
        .ok()
        .and_then(|probe| probe.duration_secs)
        .filter(|secs| secs.is_finite() && *secs >= 0.0)
}

/// `keep_ms` as decimal seconds (`300` → `0.300`), exact for any value.
fn millis_as_secs(ms: u32) -> String {
    format!("{}.{:03}", ms / 1000, ms % 1000)
}

/// Upstream `silenceremove` filter for the trim.
fn trim_filter(threshold_db: i32, keep_ms: u32) -> String {
    let s = millis_as_secs(keep_ms);
    format!(
        "silenceremove=start_periods=1:start_threshold={threshold_db}dB:start_silence={s}:\
         stop_periods=-1:stop_threshold={threshold_db}dB:stop_silence={s}"
    )
}

/// Trim leading and trailing silence. `Ok(None)` means the result is not
/// worth using (empty, not smaller, or too short); `Err` means the trim
/// could not run. The caller keeps the original in both cases.
async fn trim_silence(
    ffmpeg: &Ffmpeg,
    workspace: &Workspace,
    current: &Prepared,
    prep: &SttPrepOptions,
    ext: &str,
) -> Result<Option<Prepared>> {
    if prep.threshold_db > 0 {
        return Err(MediaError::InvalidArgument(format!(
            "silence threshold must be at most 0 dBFS, got {}",
            prep.threshold_db
        )));
    }
    let out = workspace.path(&format!("trimmed.{ext}"));
    let args = vec![
        "-af".to_string(),
        trim_filter(prep.threshold_db, prep.keep_ms),
        out.to_string_lossy().into_owned(),
    ];
    ffmpeg.run_speech_ffmpeg(&current.path, &args).await?;

    let trimmed_len = tokio::fs::symlink_metadata(&out)
        .await
        .map_err(|e| MediaError::Io(format!("cannot inspect trimmed audio: {}", e.kind())))?
        .len();
    if trimmed_len == 0 || trimmed_len >= current.upload.data.len() as u64 {
        return Ok(None);
    }
    let min_secs = MIN_TRIMMED_SECS.max(2.0 * f64::from(prep.keep_ms) / 1000.0);
    let Some(duration) = measure_duration(ffmpeg, &out).await else {
        return Ok(None);
    };
    if duration < min_secs {
        return Ok(None);
    }
    let mut upload = read_audio_upload(&out, MAX_SPEECH_SOURCE_BYTES).await?;
    upload.filename = current.upload.filename.clone();
    Ok(Some(Prepared {
        path: out,
        upload,
        duration: Some(duration),
    }))
}

/// Upstream-shaped refusal for audio that is over the limits and cannot be
/// cut into clips that fit.
fn could_not_split(name: &str, current: &Prepared, limits: UploadLimits, why: &str) -> MediaError {
    let duration = current
        .duration
        .map(|secs| format!(", {secs:.1} seconds"))
        .unwrap_or_default();
    MediaError::InvalidArgument(format!(
        "File too large: {name} ({} bytes{duration}) exceeds the per-request limit of {} \
         and it could not be split: {why}",
        current.upload.data.len(),
        limits.describe()
    ))
}

/// Transcode `current` to compact AAC and, if that still does not fit, cut
/// it into clips. Returns clip files in order, every one already measured
/// within `limits`.
async fn split_for_upload(
    ffmpeg: &Ffmpeg,
    workspace: &Workspace,
    current: &Prepared,
    prep: &SttPrepOptions,
    limits: UploadLimits,
    name: &str,
) -> Result<Vec<PathBuf>> {
    let refuse = |why: &str| could_not_split(name, current, limits, why);
    let Some(duration) = current.duration else {
        return Err(refuse("its duration could not be measured"));
    };

    let compact = workspace.path("compact.m4a");
    let mut args: Vec<String> = STT_M4A_ENCODE_ARGS.iter().map(|s| s.to_string()).collect();
    args.push(compact.to_string_lossy().into_owned());
    ffmpeg
        .run_speech_ffmpeg(&current.path, &args)
        .await
        .map_err(|e| refuse(&format!("transcoding to AAC failed ({e})")))?;
    let (compact_len, compact_secs) = measure_part(ffmpeg, &compact)
        .await
        .map_err(|why| refuse(&why))?;
    if limits.fits(compact_len, Some(compact_secs)) {
        return Ok(vec![compact]);
    }

    let bytes_per_sec = compact_len as f64 / compact_secs.max(f64::MIN_POSITIVE);
    let by_bytes = limits.max_bytes as f64 / bytes_per_sec;
    let longest = limits
        .max_duration
        .map_or(by_bytes, |cap| cap.min(by_bytes));
    let segment_secs = longest * SPLIT_HEADROOM;

    // Best effort: without pause data the cuts land on their hard targets,
    // which satisfy the same limits and the same checks below.
    let pauses = find_pauses_in_file(
        ffmpeg,
        workspace,
        &current.path,
        duration,
        prep.threshold_db,
    )
    .await
    .unwrap_or_default();
    let bounds = plan_cuts(duration, segment_secs, &pauses).map_err(|why| refuse(&why))?;

    let mut parts = Vec::with_capacity(bounds.len() - 1);
    let last = bounds.len() - 2;
    for (index, pair) in bounds.windows(2).enumerate() {
        let (start, end) = (pair[0], pair[1]);
        let part = workspace.path(&format!("part-{index:03}.m4a"));
        let mut args = vec!["-ss".to_string(), format!("{start:.3}")];
        if index < last {
            args.extend(["-t".to_string(), format!("{:.3}", end - start)]);
        }
        args.extend(STT_M4A_ENCODE_ARGS.iter().map(|s| s.to_string()));
        args.push(part.to_string_lossy().into_owned());
        ffmpeg
            .run_speech_ffmpeg(&current.path, &args)
            .await
            .map_err(|e| refuse(&format!("cutting clip {} failed ({e})", index + 1)))?;
        parts.push(part);
    }

    // Every clip is measured before the first upload: one over a limit means
    // nothing is sent.
    for (index, part) in parts.iter().enumerate() {
        let (len, secs) = measure_part(ffmpeg, part)
            .await
            .map_err(|why| refuse(&why))?;
        if !limits.fits(len, Some(secs)) {
            return Err(refuse(&format!(
                "clip {} measured {len} bytes and {secs:.1} seconds",
                index + 1
            )));
        }
    }
    Ok(parts)
}

/// Size and measured duration of a converter output.
async fn measure_part(ffmpeg: &Ffmpeg, path: &Path) -> std::result::Result<(u64, f64), String> {
    let file = display_name(path);
    let len = tokio::fs::symlink_metadata(path)
        .await
        .map_err(|e| format!("cannot inspect {file}: {}", e.kind()))?
        .len();
    let secs = measure_duration(ffmpeg, path)
        .await
        .ok_or_else(|| format!("the duration of {file} could not be measured"))?;
    if len == 0 || secs <= 0.0 {
        return Err(format!("{file} is empty"));
    }
    Ok((len, secs))
}

/// Clip boundaries `[0, c1, ..., duration]` with every clip at most
/// `segment_secs` long. Each cut goes in the middle of the latest pause whose
/// middle lies within the lookback window before its target — at most
/// [`PAUSE_LOOKBACK_MAX_SECS`] and at most half a clip, so every clip is at
/// least half the maximum — or on the target itself when there is none.
fn plan_cuts(
    duration: f64,
    segment_secs: f64,
    pauses: &[(f64, f64)],
) -> std::result::Result<Vec<f64>, String> {
    if !(segment_secs.is_finite() && segment_secs > 0.0) {
        return Err("the per-request limit leaves no room for a clip".into());
    }
    if !(duration.is_finite() && duration > 0.0) {
        return Err("the recording has no measurable length".into());
    }
    let lookback = (segment_secs / 2.0).min(PAUSE_LOOKBACK_MAX_SECS);
    let mut bounds = vec![0.0];
    let mut start = 0.0;
    while duration - start > segment_secs {
        if bounds.len() >= MAX_SEGMENTS {
            return Err(format!("it would need more than {MAX_SEGMENTS} clips"));
        }
        let target = start + segment_secs;
        let window_start = target - lookback;
        let cut = pauses
            .iter()
            .map(|&(a, b)| (a + b) / 2.0)
            .filter(|mid| *mid >= window_start && *mid <= target)
            .fold(None, |best: Option<f64>, mid| {
                Some(best.map_or(mid, |b| b.max(mid)))
            })
            .unwrap_or(target);
        bounds.push(cut);
        start = cut;
    }
    bounds.push(duration);
    Ok(bounds)
}

/// Decode `input` to mono 16-bit PCM through the speech boundary and find
/// its pauses, as `(start, end)` seconds.
async fn find_pauses_in_file(
    ffmpeg: &Ffmpeg,
    workspace: &Workspace,
    input: &Path,
    duration: f64,
    threshold_db: i32,
) -> Result<Vec<(f64, f64)>> {
    // Keep the decoded WAV well under the converter cap.
    let budget = SPEECH_OUTPUT_MAX_BYTES as f64 * SPLIT_HEADROOM;
    let fitting = (budget / (2.0 * duration.max(1.0))).floor();
    let rate = fitting.min(f64::from(ANALYSIS_MAX_RATE));
    if rate < f64::from(ANALYSIS_MIN_RATE) {
        return Err(MediaError::InvalidArgument(
            "recording too long for pause analysis".into(),
        ));
    }
    let out = workspace.path("analysis.wav");
    let args = vec![
        "-ac".to_string(),
        "1".to_string(),
        "-ar".to_string(),
        format!("{rate:.0}"),
        "-c:a".to_string(),
        "pcm_s16le".to_string(),
        "-map_metadata".to_string(),
        "-1".to_string(),
        out.to_string_lossy().into_owned(),
    ];
    ffmpeg.run_speech_ffmpeg(input, &args).await?;
    // run_speech_ffmpeg proved the file is under the converter cap.
    let wav = tokio::fs::read(&out)
        .await
        .map_err(|e| MediaError::Io(format!("cannot read pause analysis: {}", e.kind())))?;
    find_pauses(&wav, threshold_db)
}

/// Pauses in a mono 16-bit PCM WAV: stretches of at least
/// [`MIN_PAUSE_SECS`] whose RMS level stays below `threshold_db` dBFS.
fn find_pauses(wav: &[u8], threshold_db: i32) -> Result<Vec<(f64, f64)>> {
    let (rate, pcm) = mono_pcm16(wav)?;
    let frame = ((f64::from(rate) * ANALYSIS_FRAME_SECS).round() as usize).max(1);
    let frame_secs = frame as f64 / f64::from(rate);
    // RMS threshold as a sample amplitude: 32768 * 10^(dB/20).
    let threshold = 32768.0 * 10f64.powf(f64::from(threshold_db) / 20.0);
    let threshold_sq = threshold * threshold;

    let mut pauses = Vec::new();
    let mut quiet_from: Option<usize> = None;
    let mut frames = 0;
    for (index, chunk) in pcm.chunks(frame * 2).enumerate() {
        let (samples, _) = chunk.as_chunks::<2>();
        let count = samples.len();
        if count == 0 {
            break;
        }
        let sum_sq: f64 = samples
            .iter()
            .map(|&bytes| {
                let s = f64::from(i16::from_le_bytes(bytes));
                s * s
            })
            .sum();
        let quiet = sum_sq / count as f64 <= threshold_sq;
        match (quiet, quiet_from) {
            (true, None) => quiet_from = Some(index),
            (false, Some(from)) => {
                push_pause(&mut pauses, from, index, frame_secs);
                quiet_from = None;
            }
            _ => {}
        }
        frames = index + 1;
    }
    if let Some(from) = quiet_from {
        push_pause(&mut pauses, from, frames, frame_secs);
    }
    Ok(pauses)
}

fn push_pause(pauses: &mut Vec<(f64, f64)>, from: usize, to: usize, frame_secs: f64) {
    let (start, end) = (from as f64 * frame_secs, to as f64 * frame_secs);
    if end - start >= MIN_PAUSE_SECS {
        pauses.push((start, end));
    }
}

/// Sample rate and sample bytes of a mono 16-bit PCM WAV.
fn mono_pcm16(wav: &[u8]) -> Result<(u32, &[u8])> {
    let bad = |why: &str| MediaError::invalid_response("ffmpeg", format!("pause analysis: {why}"));
    if wav.len() < 12 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err(bad("not a WAV file"));
    }
    let mut format: Option<(u16, u16, u32, u16)> = None;
    let mut offset = 12;
    while offset + 8 <= wav.len() {
        let id = &wav[offset..offset + 4];
        let len = u32::from_le_bytes([
            wav[offset + 4],
            wav[offset + 5],
            wav[offset + 6],
            wav[offset + 7],
        ]) as usize;
        let body_start = offset + 8;
        match id {
            b"fmt " => {
                let body = wav
                    .get(body_start..body_start + 16)
                    .ok_or_else(|| bad("short fmt chunk"))?;
                format = Some((
                    u16::from_le_bytes([body[0], body[1]]),
                    u16::from_le_bytes([body[2], body[3]]),
                    u32::from_le_bytes([body[4], body[5], body[6], body[7]]),
                    u16::from_le_bytes([body[14], body[15]]),
                ));
            }
            b"data" => {
                let (tag, channels, rate, bits) = format.ok_or_else(|| bad("data before fmt"))?;
                // 1 = PCM; 0xFFFE = WAVE_FORMAT_EXTENSIBLE (PCM subformat).
                if !(tag == 1 || tag == 0xFFFE) || channels != 1 || bits != 16 || rate == 0 {
                    return Err(bad("not mono 16-bit PCM"));
                }
                // A streamed WAV may declare a length past the end.
                let end = body_start.saturating_add(len).min(wav.len());
                return Ok((rate, &wav[body_start..end]));
            }
            _ => {}
        }
        // Chunks are padded to an even length.
        offset = body_start.saturating_add(len).saturating_add(len & 1);
    }
    Err(bad("no data chunk"))
}

/// One request's audio: already in memory, or a clip file read (bounded)
/// just before its upload.
enum Clip {
    Memory(AudioUpload),
    File { path: PathBuf, max_bytes: usize },
}

/// Transcribe clips in order with unchanged hints and join the non-blank
/// texts with one space. The first error is the result.
async fn transcribe_clips(
    provider: &dyn SttProvider,
    opts: &SttOptions,
    clips: &[Clip],
) -> Result<Transcript> {
    let mut texts: Vec<String> = Vec::with_capacity(clips.len());
    let mut first: Option<Transcript> = None;
    for clip in clips {
        let transcript = match clip {
            Clip::Memory(upload) => provider.transcribe(upload, opts).await?,
            Clip::File { path, max_bytes } => {
                let upload = read_audio_upload(path, *max_bytes).await?;
                provider.transcribe(&upload, opts).await?
            }
        };
        let text = transcript.text.trim();
        if !text.is_empty() {
            texts.push(text.to_string());
        }
        match first.as_mut() {
            None => first = Some(transcript),
            Some(head) if head.language.is_none() => head.language = transcript.language,
            Some(_) => {}
        }
    }
    let head = first.ok_or_else(|| MediaError::InvalidArgument("no audio to transcribe".into()))?;
    Ok(Transcript {
        text: texts.join(" "),
        ..head
    })
}

/// Basename of `path` for messages (never the directory).
fn display_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "audio".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::MediaError;
    use crate::ffmpeg::Ffmpeg;
    use crate::stt::{AudioUpload, SttOptions, SttProvider, Transcript};
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    /// Fake cloud provider: records every upload and the options it saw,
    /// answers with `replies` in call order, and fails a call whose reply is
    /// `None`.
    struct FakeStt {
        name: String,
        replies: Vec<Option<&'static str>>,
        calls: Mutex<Vec<(AudioUpload, SttOptions)>>,
    }

    impl FakeStt {
        fn new(name: &str, replies: Vec<Option<&'static str>>) -> Self {
            Self {
                name: name.to_string(),
                replies,
                calls: Mutex::new(Vec::new()),
            }
        }

        fn calls(&self) -> Vec<(AudioUpload, SttOptions)> {
            self.calls.lock().unwrap().clone()
        }
    }

    #[async_trait::async_trait]
    impl SttProvider for FakeStt {
        fn name(&self) -> &str {
            &self.name
        }

        async fn transcribe(&self, audio: &AudioUpload, opts: &SttOptions) -> Result<Transcript> {
            let mut calls = self.calls.lock().unwrap();
            let index = calls.len();
            calls.push((audio.clone(), opts.clone()));
            match self.replies.get(index).copied().flatten() {
                Some(text) => Ok(Transcript {
                    text: text.to_string(),
                    language: Some("en".into()),
                    provider: self.name.clone(),
                    model: "fake-model".into(),
                }),
                None => Err(MediaError::HttpStatus {
                    provider: self.name.clone(),
                    status: 500,
                }),
            }
        }
    }

    /// True when both ffmpeg and ffprobe run on this host. Tests that need
    /// them say so and skip (with a note) where they are absent.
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

    const TEST_RATE: u32 = 16_000;

    /// 16 kHz mono 16-bit PCM WAV from (seconds, tone?) spans: a 440 Hz tone
    /// at half scale, or digital silence.
    fn wav_bytes(spans: &[(f64, bool)]) -> Vec<u8> {
        let mut samples: Vec<i16> = Vec::new();
        for &(secs, tone) in spans {
            let n = (secs * TEST_RATE as f64).round() as usize;
            for i in 0..n {
                let t = i as f64 / TEST_RATE as f64;
                let v = if tone {
                    (0.5 * (2.0 * std::f64::consts::PI * 440.0 * t).sin() * i16::MAX as f64) as i16
                } else {
                    0
                };
                samples.push(v);
            }
        }
        let data_len = (samples.len() * 2) as u32;
        let mut out = Vec::with_capacity(44 + data_len as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_len).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&TEST_RATE.to_le_bytes());
        out.extend_from_slice(&(TEST_RATE * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    /// Write `bytes` as `name` in an ordinary (not owner-only) temp dir, the
    /// way a caller's staging area might look.
    fn source_file(dir: &tempfile::TempDir, name: &str, bytes: &[u8]) -> PathBuf {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn private_dir() -> tempfile::TempDir {
        let mut builder = tempfile::Builder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(std::fs::Permissions::from_mode(0o700));
        }
        builder.tempdir().unwrap()
    }

    /// Measured duration of uploaded bytes, through the speech probe.
    async fn uploaded_duration(upload: &AudioUpload) -> f64 {
        let dir = private_dir();
        let path: &Path = &dir.path().join(&upload.filename);
        std::fs::write(path, &upload.data).unwrap();
        Ffmpeg::default()
            .speech_probe(path)
            .await
            .unwrap()
            .duration_secs
            .expect("uploaded part has a measurable duration")
    }

    // ffmpeg-dependent: needs ffmpeg and ffprobe on the host.
    #[tokio::test]
    async fn oversized_duration_splits_and_preserves_order() {
        if !ffmpeg_present() {
            eprintln!("ffmpeg/ffprobe absent on host; split test skipped");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        // 1.5 s tone, 1 s pause, 1.5 s tone: 4 s, over a 3 s duration cap.
        let src = source_file(
            &dir,
            "memo.wav",
            &wav_bytes(&[(1.5, true), (1.0, false), (1.5, true)]),
        );
        let limits = UploadLimits {
            max_bytes: 64 * 1024,
            max_duration: Some(3.0),
        };
        let provider = FakeStt::new("openai", vec![Some("first"), Some("second")]);
        let opts = SttOptions {
            model: Some("whisper-1".into()),
            language: Some("en".into()),
            prompt: Some("Hermes, Muse".into()),
        };

        let transcript = transcribe_with_limits(
            &provider,
            &src,
            &opts,
            &SttPrepOptions::default(),
            &Ffmpeg::default(),
            limits,
        )
        .await
        .unwrap();

        assert_eq!(transcript.text, "first second");
        assert_eq!(transcript.provider, "openai");
        let calls = provider.calls();
        assert_eq!(calls.len(), 2, "one upload per segment");
        let mut durations = Vec::new();
        for (upload, seen) in &calls {
            assert!(upload.data.len() <= limits.max_bytes, "part over byte cap");
            let secs = uploaded_duration(upload).await;
            assert!(secs <= 3.0, "part over duration cap: {secs}");
            durations.push(secs);
            assert_eq!(seen.model, opts.model);
            assert_eq!(seen.language, opts.language);
            assert_eq!(seen.prompt, opts.prompt);
            assert_eq!(upload.content_type, "audio/mp4");
        }
        assert_eq!(calls[0].0.filename, "part-000.m4a");
        assert_eq!(calls[1].0.filename, "part-001.m4a");
        // Cut in the pause (around 2 s), so both halves carry their tone.
        let total: f64 = durations.iter().sum();
        assert!(
            (3.8..=4.4).contains(&total),
            "parts cover the audio: {total}"
        );
        for secs in durations {
            assert!((1.6..=2.6).contains(&secs), "cut not in the pause: {secs}");
        }
    }

    // ffmpeg-dependent: needs ffmpeg and ffprobe on the host.
    #[tokio::test]
    async fn trim_retains_original_when_result_is_all_silence() {
        if !ffmpeg_present() {
            eprintln!("ffmpeg/ffprobe absent on host; trim test skipped");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let original = wav_bytes(&[(13.0, false)]);
        let src = source_file(&dir, "Voice Note.wav", &original);
        let provider = FakeStt::new("openai", vec![Some("  ")]);

        let transcript = transcribe_file(
            &provider,
            &src,
            &SttOptions::default(),
            &SttPrepOptions::default(),
            &Ffmpeg::default(),
        )
        .await
        .unwrap();

        assert_eq!(transcript.text, "");
        let calls = provider.calls();
        assert_eq!(calls.len(), 1);
        let upload = &calls[0].0;
        assert_eq!(upload.filename, "Voice Note.wav");
        assert_eq!(upload.content_type, "audio/wav");
        assert!(upload.data == original, "original bytes uploaded unchanged");
    }

    // ffmpeg-dependent: needs ffmpeg and ffprobe on the host.
    #[tokio::test]
    async fn trim_drops_edge_silence_and_keeps_filename() {
        if !ffmpeg_present() {
            eprintln!("ffmpeg/ffprobe absent on host; positive trim test skipped");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let original = wav_bytes(&[(5.0, false), (4.0, true), (5.0, false)]);
        let src = source_file(&dir, "Padded.wav", &original);
        let provider = FakeStt::new("openai", vec![Some("words")]);

        let transcript = transcribe_file(
            &provider,
            &src,
            &SttOptions::default(),
            &SttPrepOptions::default(),
            &Ffmpeg::default(),
        )
        .await
        .unwrap();

        assert_eq!(transcript.text, "words");
        let calls = provider.calls();
        assert_eq!(calls.len(), 1);
        let upload = &calls[0].0;
        assert_eq!(upload.filename, "Padded.wav");
        assert!(upload.data.len() < original.len() / 2, "edges trimmed");
        let secs = uploaded_duration(upload).await;
        assert!((4.0..=5.0).contains(&secs), "tone kept with edges: {secs}");

        // Trimming off: the original goes up untouched.
        let provider = FakeStt::new("openai", vec![Some("words")]);
        let no_trim = SttPrepOptions {
            trim_silence: false,
            ..SttPrepOptions::default()
        };
        transcribe_file(
            &provider,
            &src,
            &SttOptions::default(),
            &no_trim,
            &Ffmpeg::default(),
        )
        .await
        .unwrap();
        assert!(provider.calls()[0].0.data == original);
    }

    #[tokio::test]
    async fn missing_ffmpeg_passes_original_when_it_fits() {
        let dir = tempfile::tempdir().unwrap();
        let original = wav_bytes(&[(0.5, true)]);
        let src = source_file(&dir, "clip.wav", &original);
        let provider = FakeStt::new("openai", vec![Some(" hello ")]);
        let absent = Ffmpeg {
            ffmpeg_bin: PathBuf::from("hermes-test-no-such-ffmpeg"),
            ffprobe_bin: PathBuf::from("hermes-test-no-such-ffprobe"),
            ..Ffmpeg::default()
        };
        let limits = UploadLimits {
            max_bytes: 1024 * 1024,
            max_duration: Some(0.1),
        };

        let transcript = transcribe_with_limits(
            &provider,
            &src,
            &SttOptions::default(),
            &SttPrepOptions::default(),
            &absent,
            limits,
        )
        .await
        .unwrap();

        assert_eq!(transcript.text, "hello");
        let calls = provider.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0.filename, "clip.wav");
        assert!(calls[0].0.data == original);
    }

    #[tokio::test]
    async fn local_provider_bypasses_cloud_preparation() {
        let dir = tempfile::tempdir().unwrap();
        // 14 s with long silent edges: the cloud path would trim it.
        let original = wav_bytes(&[(5.0, false), (4.0, true), (5.0, false)]);
        let src = source_file(&dir, "Padded.wav", &original);
        assert!(SttPrepOptions::default().cloud, "cloud is the default");

        for provider_name in ["local", "local_command"] {
            let provider = FakeStt::new(provider_name, vec![Some("words")]);
            let transcript = transcribe_file(
                &provider,
                &src,
                &SttOptions::default(),
                &SttPrepOptions::default(),
                &Ffmpeg::default(),
            )
            .await
            .unwrap();
            assert_eq!(transcript.text, "words");
            let calls = provider.calls();
            assert_eq!(calls.len(), 1, "{provider_name}: one direct call");
            assert_eq!(calls[0].0.filename, "Padded.wav");
            assert!(
                calls[0].0.data == original,
                "{provider_name}: original bytes, no trim or transcode"
            );
        }

        // Per-request limits do not apply on the local branch either.
        let provider = FakeStt::new("local", vec![Some("words")]);
        let limits = UploadLimits {
            max_bytes: 1024,
            max_duration: Some(0.1),
        };
        transcribe_with_limits(
            &provider,
            &src,
            &SttOptions::default(),
            &SttPrepOptions::default(),
            &Ffmpeg::default(),
            limits,
        )
        .await
        .unwrap();
        let calls = provider.calls();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].0.data == original, "limits ignored locally");
    }

    #[tokio::test]
    async fn noncloud_prep_bypasses_cloud_preparation_for_named_provider() {
        let dir = tempfile::tempdir().unwrap();
        let original = wav_bytes(&[(5.0, false), (4.0, true), (5.0, false)]);
        let src = source_file(&dir, "Padded.wav", &original);
        let provider = FakeStt::new("my-command", vec![Some("words")]);
        let prep = SttPrepOptions {
            cloud: false,
            ..SttPrepOptions::default()
        };

        let transcript = transcribe_file(
            &provider,
            &src,
            &SttOptions::default(),
            &prep,
            &Ffmpeg::default(),
        )
        .await
        .unwrap();
        assert_eq!(transcript.text, "words");
        let calls = provider.calls();
        assert_eq!(calls.len(), 1, "one direct call, no chunking");
        assert!(calls[0].0.data == original, "original bytes unchanged");
    }

    #[tokio::test]
    async fn split_with_unknown_duration_refuses_without_upload() {
        let dir = tempfile::tempdir().unwrap();
        let src = source_file(&dir, "long.wav", &wav_bytes(&[(0.5, true)]));
        let provider = FakeStt::new("openai", vec![Some("never")]);
        let absent = Ffmpeg {
            ffmpeg_bin: PathBuf::from("hermes-test-no-such-ffmpeg"),
            ffprobe_bin: PathBuf::from("hermes-test-no-such-ffprobe"),
            ..Ffmpeg::default()
        };
        let limits = UploadLimits {
            max_bytes: 1024,
            max_duration: None,
        };

        let err = transcribe_with_limits(
            &provider,
            &src,
            &SttOptions::default(),
            &SttPrepOptions::default(),
            &absent,
            limits,
        )
        .await
        .unwrap_err()
        .to_string();

        assert!(err.contains("File too large: long.wav"), "{err}");
        assert!(err.contains("and it could not be split"), "{err}");
        assert!(!err.contains(&dir.path().to_string_lossy().to_string()));
        assert!(provider.calls().is_empty(), "nothing over the cap is sent");
    }

    // ffmpeg-dependent: needs ffmpeg and ffprobe on the host.
    #[tokio::test]
    async fn segment_error_propagates_without_partial_transcript() {
        if !ffmpeg_present() {
            eprintln!("ffmpeg/ffprobe absent on host; error propagation test skipped");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let src = source_file(
            &dir,
            "memo.wav",
            &wav_bytes(&[(1.5, true), (1.0, false), (1.5, true)]),
        );
        let limits = UploadLimits {
            max_bytes: 64 * 1024,
            max_duration: Some(3.0),
        };
        let provider = FakeStt::new("openai", vec![Some("first"), None, Some("third")]);

        let err = transcribe_with_limits(
            &provider,
            &src,
            &SttOptions::default(),
            &SttPrepOptions::default(),
            &Ffmpeg::default(),
            limits,
        )
        .await
        .unwrap_err();

        assert!(matches!(err, MediaError::HttpStatus { status: 500, .. }));
        assert_eq!(provider.calls().len(), 2, "stops at the first error");
    }

    #[test]
    fn cut_plan_prefers_pauses_and_bounds_segments() {
        // A pause near the target wins over a hard cut.
        let cuts = plan_cuts(10.0, 6.0, &[(4.0, 5.0)]).unwrap();
        assert_eq!(cuts, vec![0.0, 4.5, 10.0]);
        // No pause inside the lookback window: hard cut at the target.
        let cuts = plan_cuts(10.0, 6.0, &[(0.5, 1.0)]).unwrap();
        assert_eq!(cuts, vec![0.0, 6.0, 10.0]);
        // Of several pauses in the window, the latest one is used.
        let cuts = plan_cuts(10.0, 6.0, &[(3.2, 3.4), (5.0, 5.4)]).unwrap();
        assert_eq!(cuts, vec![0.0, 5.2, 10.0]);
        // Already short enough: one segment.
        assert_eq!(plan_cuts(5.0, 6.0, &[]).unwrap(), vec![0.0, 5.0]);
        // The lookback never reaches back more than 60 s.
        let cuts = plan_cuts(500.0, 300.0, &[(100.0, 101.0)]).unwrap();
        assert_eq!(cuts, vec![0.0, 300.0, 500.0]);
        // More than 64 segments is refused, as is a degenerate cap.
        assert!(plan_cuts(65.5, 1.0, &[]).is_err());
        assert_eq!(plan_cuts(64.0, 1.0, &[]).unwrap().len(), 65);
        assert!(plan_cuts(10.0, 0.0, &[]).is_err());
        assert!(plan_cuts(10.0, f64::NAN, &[]).is_err());
    }

    #[test]
    fn pauses_found_in_pcm_wav() {
        let wav = wav_bytes(&[(1.0, true), (0.6, false), (1.0, true), (0.1, false)]);
        let pauses = find_pauses(&wav, -40).unwrap();
        assert_eq!(pauses.len(), 1, "{pauses:?}");
        let (start, end) = pauses[0];
        assert!((0.95..=1.05).contains(&start), "{start}");
        assert!((1.55..=1.65).contains(&end), "{end}");
        assert!(find_pauses(b"RIFF\0\0\0\0WAVE", -40).is_err());
    }

    /// Small stand-in for a Silk v3 voice note: the real magic, then noise.
    fn silk_bytes() -> Vec<u8> {
        let mut bytes = b"\x02#!SILK_V3".to_vec();
        bytes.extend((0u8..200).map(|i| i.wrapping_mul(37)));
        bytes
    }

    /// CAF file produced by the host ffmpeg from a test WAV.
    fn caf_fixture(dir: &tempfile::TempDir, name: &str, spans: &[(f64, bool)]) -> PathBuf {
        let wav = source_file(dir, "fixture-source.wav", &wav_bytes(spans));
        let caf = dir.path().join(name);
        let status = std::process::Command::new("ffmpeg")
            .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
            .arg(&wav)
            .args(["-c:a", "pcm_s16le"])
            .arg(&caf)
            .status()
            .unwrap();
        assert!(status.success(), "ffmpeg could not write the CAF fixture");
        std::fs::remove_file(&wav).unwrap();
        caf
    }

    // ffmpeg-dependent: needs ffmpeg and ffprobe on the host.
    #[tokio::test]
    async fn caf_converts_before_upload() {
        if !ffmpeg_present() {
            eprintln!("ffmpeg/ffprobe absent on host; CAF conversion test skipped");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let src = caf_fixture(&dir, "Voice Note.caf", &[(1.0, true)]);
        let original = std::fs::read(&src).unwrap();
        assert_eq!(&original[0..4], b"caff", "fixture is a CAF file");

        // Default preparation (trim on, duration measured).
        let provider = FakeStt::new("openai", vec![Some("hello")]);
        let transcript = transcribe_file(
            &provider,
            &src,
            &SttOptions::default(),
            &SttPrepOptions::default(),
            &Ffmpeg::default(),
        )
        .await
        .unwrap();
        assert_eq!(transcript.text, "hello");
        let calls = provider.calls();
        assert_eq!(calls.len(), 1);
        let upload = &calls[0].0;
        assert_eq!(&upload.data[0..4], b"RIFF", "provider receives a WAV");
        assert_eq!(&upload.data[8..12], b"WAVE");
        assert_eq!(upload.filename, "Voice Note.wav");
        assert_eq!(upload.content_type, "audio/wav");
        let (rate, _) = mono_pcm16(&upload.data).expect("16-bit mono PCM");
        assert_eq!(rate, 16_000);

        // The no-media fast path converts too: CAF never reaches a vendor.
        let provider = FakeStt::new("openai", vec![Some("hello")]);
        let plain = SttPrepOptions {
            trim_silence: false,
            ..SttPrepOptions::default()
        };
        let limits = UploadLimits {
            max_bytes: 1024 * 1024,
            max_duration: None,
        };
        transcribe_with_limits(
            &provider,
            &src,
            &SttOptions::default(),
            &plain,
            &Ffmpeg::default(),
            limits,
        )
        .await
        .unwrap();
        let upload = &provider.calls()[0].0;
        assert_eq!(&upload.data[0..4], b"RIFF");
        assert_eq!(upload.filename, "Voice Note.wav");
        assert!(std::fs::read(&src).unwrap() == original, "source untouched");
    }

    #[tokio::test]
    async fn silk_refuses_without_opt_in_decoder() {
        let dir = tempfile::tempdir().unwrap();
        let src = source_file(&dir, "voice.silk", &silk_bytes());
        let provider = FakeStt::new("openai", vec![Some("never")]);
        let limits = UploadLimits {
            max_bytes: 1024 * 1024,
            max_duration: None,
        };
        let plain = SttPrepOptions {
            trim_silence: false,
            ..SttPrepOptions::default()
        };
        assert_eq!(plain.silk_decoder, None, "no decoder unless configured");

        for prep in [SttPrepOptions::default(), plain] {
            let err = transcribe_with_limits(
                &provider,
                &src,
                &SttOptions::default(),
                &prep,
                &Ffmpeg::default(),
                limits,
            )
            .await
            .unwrap_err();
            let MediaError::InvalidArgument(message) = &err else {
                panic!("unexpected error kind: {err}");
            };
            assert!(
                message.starts_with("Unsupported format: .silk."),
                "{message}"
            );
            assert!(message.contains("stt.silk.decoder"), "{message}");
            assert!(!message.contains(&dir.path().to_string_lossy().to_string()));
        }
        assert!(provider.calls().is_empty(), "nothing is sent");
    }

    #[tokio::test]
    async fn caf_conversion_failure_is_exact_and_sends_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let src = source_file(&dir, "note.caf", b"caff\0\x01not really audio");
        let absent = Ffmpeg {
            ffmpeg_bin: PathBuf::from("hermes-test-no-such-ffmpeg"),
            ffprobe_bin: PathBuf::from("hermes-test-no-such-ffprobe"),
            ..Ffmpeg::default()
        };
        let mut converters = vec![absent];
        if ffmpeg_present() {
            // A present converter fed an invalid CAF fails the same way.
            converters.push(Ffmpeg::default());
        }
        let plain = SttPrepOptions {
            trim_silence: false,
            ..SttPrepOptions::default()
        };
        let provider = FakeStt::new("openai", vec![Some("never")]);
        for ffmpeg in &converters {
            let err = transcribe_file(&provider, &src, &SttOptions::default(), &plain, ffmpeg)
                .await
                .unwrap_err();
            assert!(
                matches!(&err, MediaError::InvalidArgument(m) if m == CAF_CONVERSION_FAILED),
                "{err}"
            );
        }
        assert!(provider.calls().is_empty(), "no CAF upload fallback");
    }

    /// Executable `#!/bin/sh` fake decoder named `name` in `dir`.
    ///
    /// A child forked by a concurrent test while the script's write handle
    /// was open holds that handle until its own exec, and exec'ing the
    /// script meanwhile fails with ETXTBSY. So the script answers `--probe`
    /// with a no-op, and is probed until it executes once; after that no
    /// write handle can exist.
    #[cfg(unix)]
    fn decoder_script(dir: &tempfile::TempDir, name: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.path().join(name);
        std::fs::write(
            &path,
            format!("#!/bin/sh\n[ \"$1\" = --probe ] && exit 0\n{body}\n"),
        )
        .unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        for _ in 0..200 {
            match std::process::Command::new(&path).arg("--probe").status() {
                Ok(status) => {
                    assert!(status.success(), "fake decoder probe failed");
                    return path;
                }
                Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(e) => panic!("fake decoder probe: {e}"),
            }
        }
        panic!("fake decoder stayed busy");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn silk_decoder_runs_with_argv_contract_and_cleans_up() {
        let dir = tempfile::tempdir().unwrap();
        let fixture = source_file(&dir, "decoded-fixture.wav", &wav_bytes(&[(0.5, true)]));
        let log = dir.path().join("decoder.log");
        let env_log = dir.path().join("decoder.env");
        // `/usr/bin/env` lists what the decoder's process exports; /bin/sh
        // adds only PWD of its own.
        let decoder = decoder_script(
            &dir,
            "fake-silk-decoder",
            &format!(
                "printf '%s|%s|%s|%s|%s\\n' \"$#\" \"$1\" \"$2\" \"${{HOME-unset}}\" \"$PWD\" > '{}'\n\
                 /usr/bin/env > '{}'\n\
                 exec /bin/cp '{}' \"$2\"",
                log.display(),
                env_log.display(),
                fixture.display()
            ),
        );
        let src = source_file(&dir, "Voice.silk", &silk_bytes());
        let prep = SttPrepOptions {
            trim_silence: false,
            silk_decoder: Some(decoder),
            ..SttPrepOptions::default()
        };
        let limits = UploadLimits {
            max_bytes: 1024 * 1024,
            max_duration: None,
        };
        let provider = FakeStt::new("openai", vec![Some("decoded")]);

        let transcript = transcribe_with_limits(
            &provider,
            &src,
            &SttOptions::default(),
            &prep,
            &Ffmpeg::default(),
            limits,
        )
        .await
        .unwrap();

        assert_eq!(transcript.text, "decoded");
        let calls = provider.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0.filename, "Voice.wav");
        assert_eq!(calls[0].0.content_type, "audio/wav");
        assert!(calls[0].0.data == std::fs::read(&fixture).unwrap());

        let logged = std::fs::read_to_string(&log).unwrap();
        let fields: Vec<&str> = logged.trim_end().split('|').collect();
        assert_eq!(fields.len(), 5, "{logged}");
        assert_eq!(fields[0], "2", "argv is exactly [input, output]");
        let (input, output) = (Path::new(fields[1]), Path::new(fields[2]));
        assert_eq!(input.file_name().unwrap(), "source.silk");
        assert_eq!(output.file_name().unwrap(), "decoded.wav");
        assert_eq!(input.parent(), output.parent());
        assert_eq!(fields[3], "unset", "clean environment: no HOME");
        assert_eq!(
            Path::new(fields[4]),
            input.parent().unwrap(),
            "runs in workspace"
        );
        let exported = std::fs::read_to_string(&env_log).unwrap();
        let inherited: Vec<&str> = exported
            .lines()
            .filter(|line| !line.starts_with("PWD="))
            .collect();
        assert!(inherited.is_empty(), "clean environment: {inherited:?}");
        assert!(!input.parent().unwrap().exists(), "temp removed on exit");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn silk_decoder_failures_refuse_without_upload() {
        let dir = tempfile::tempdir().unwrap();
        let src = source_file(&dir, "voice.silk", &silk_bytes());
        let marker = dir.path().join("launched");
        let limits = UploadLimits {
            max_bytes: 1024 * 1024,
            max_duration: None,
        };
        let provider = FakeStt::new("openai", vec![Some("never")]);
        let run = |decoder: PathBuf, src: PathBuf| {
            let provider = &provider;
            async move {
                let prep = SttPrepOptions {
                    trim_silence: false,
                    silk_decoder: Some(decoder),
                    ..SttPrepOptions::default()
                };
                transcribe_with_limits(
                    provider,
                    &src,
                    &SttOptions::default(),
                    &prep,
                    &Ffmpeg::default(),
                    limits,
                )
                .await
                .unwrap_err()
                .to_string()
            }
        };

        let exits = decoder_script(&dir, "exits", "exit 3");
        let err = run(exits, src.clone()).await;
        assert!(
            err.contains("stt.silk.decoder") && err.contains("exit Some(3)"),
            "{err}"
        );

        let garbage = decoder_script(&dir, "garbage", "printf 'not audio' > \"$2\"");
        let err = run(garbage, src.clone()).await;
        assert!(err.contains("not a WAV file"), "{err}");

        let silent = decoder_script(&dir, "silent", "exit 0");
        let err = run(silent, src.clone()).await;
        assert!(err.contains("output is not usable audio"), "{err}");

        let err = run(PathBuf::from("relative-decoder"), src.clone()).await;
        assert!(err.contains("must be an absolute path"), "{err}");

        let err = run(dir.path().join("no-such-decoder"), src.clone()).await;
        assert!(err.contains("not found: stt.silk.decoder"), "{err}");
        assert!(!err.contains(&dir.path().to_string_lossy().to_string()));

        // Over 25 MiB: refused before the decoder launches (sparse file).
        let big = dir.path().join("big.silk");
        let file = std::fs::File::create(&big).unwrap();
        file.set_len(SILK_MAX_SOURCE_BYTES as u64 + 1).unwrap();
        drop(file);
        let marks = decoder_script(&dir, "marks", &format!("printf x > '{}'", marker.display()));
        let err = run(marks, big).await;
        assert!(err.contains("File too large: big.silk"), "{err}");
        assert!(!marker.exists(), "decoder never launched");

        assert!(provider.calls().is_empty(), "nothing is sent");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn silk_decoder_is_killed_on_timeout_and_output_cap() {
        let scripts = tempfile::tempdir().unwrap();
        let work = private_dir();
        let input = work.path().join("source.silk");
        std::fs::write(&input, silk_bytes()).unwrap();
        let output = work.path().join("decoded.wav");

        let sleeper = decoder_script(&scripts, "sleeper", "exec /bin/sleep 30");
        let started = std::time::Instant::now();
        let err = run_silk_decoder(
            &sleeper,
            &input,
            &output,
            work.path(),
            Duration::from_millis(300),
            SILK_OUTPUT_MAX_BYTES,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("timed out"), "{err}");
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "not left running"
        );

        let flood = decoder_script(
            &scripts,
            "flood",
            "exec /bin/dd if=/dev/zero of=\"$2\" bs=1024 count=8192",
        );
        let err = run_silk_decoder(
            &flood,
            &input,
            &output,
            work.path(),
            Duration::from_secs(60),
            4096,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("4096-byte cap"), "{err}");
    }
}
