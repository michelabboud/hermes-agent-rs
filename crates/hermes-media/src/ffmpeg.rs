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
}
