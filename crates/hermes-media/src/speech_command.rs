//! Bounded speech sidecar runner and the Edge TTS synthesis provider
//! (plan 07 S16).
//!
//! [`run_speech_command`] executes one trusted sidecar directly from
//! argv — never through a shell — with the environment cleared except
//! necessary OS system variables and the caller's explicit passthrough,
//! a private working directory, kill-on-drop set before spawn, and one
//! deadline covering the stdin write, the stdout drain and the wait.
//! Stdout is capped at [`MAX_SPEECH_COMMAND_STDOUT_BYTES`]; stderr goes
//! to null (discarded by the OS, never returned). Errors carry the
//! program name and an exit or size detail only — never argv, stdin or
//! stderr content. Callers cap any file the child writes separately.
//! Opted-in operator wrappers are trusted programs and must exec or
//! reap their own descendants.
//!
//! [`EdgeTts`] runs the configured Python interpreter with `-I -c` and
//! a constant script; the text travels on stdin and only the voice,
//! the signed rate percent and the output path travel in argv. The
//! script writes MP3 to a private staging file, whose bytes (non-empty,
//! at most [`EDGE_MAX_OUTPUT_BYTES`]) are returned. A missing `edge_tts`
//! package is a named dependency error: packages are never installed
//! automatically and no other provider is substituted.
//!
//! [`CommandTts`] (plan 07 S17) runs an operator-configured argv program
//! over staged `input.txt` / `output.<format>` files in a private
//! scratch directory, expanding `{input_path}`-style placeholders inside
//! argv items only. Output must be non-empty, at most 16 MiB, and sniff
//! (S11) as the declared container.
//!
//! [`LocalNeuralTts`] (plan 07 S17b) runs the static NeuTTS /
//! KittenTTS dispatcher (`sidecars/local_synthesis.py`, embedded via
//! `include_str!`) under the configured Python interpreter with
//! `-I -c`: the provider name and `key=value` settings travel in
//! argv, the text on stdin, and a 24 kHz WAV lands in a private
//! staging file under the same 120 s deadline and 16 MiB cap as
//! [`CommandTts`]. Missing optional packages are named dependency
//! errors; nothing is installed or fetched. NeuTTS additionally
//! requires both configured reference settings.
//!
//! [`CommandStt`] (plan 07 S18a) runs an operator-configured argv
//! program over a privately staged copy of the upload — optionally
//! normalized to 16 kHz mono AAC/M4A through the S06 converter first,
//! with any normalization failure fatal before the command runs —
//! expanding `{input_path}`-style placeholders inside argv items only,
//! never injecting the caller's prompt. The trimmed output file (BOM
//! stripped, at most 1 MiB) wins, then trimmed stdout; JSON/SRT/VTT
//! formats return their text verbatim as the transcript.

use crate::error::{MediaError, Result};
use crate::ffmpeg::{Ffmpeg, STT_M4A_ENCODE_ARGS, validate_argv_path};
use crate::stt::{AudioUpload, SttOptions, SttProvider, Transcript};
use crate::tts::{TtsProvider, TtsRequest, TtsResult, clamp_speed, normalize_format};
use crate::tts_delivery::{AudioContainer, sniff_audio};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

/// Largest stdout [`run_speech_command`] returns (1 MiB).
pub const MAX_SPEECH_COMMAND_STDOUT_BYTES: usize = 1024 * 1024;

/// Default `tts.edge.python`.
pub const DEFAULT_EDGE_PYTHON: &str = "python3";
/// Default `tts.edge.voice`.
pub const DEFAULT_EDGE_VOICE: &str = "en-US-AriaNeural";
/// Largest staged Edge MP3 accepted (16 MiB, the TTS response cap).
pub const EDGE_MAX_OUTPUT_BYTES: usize = 16 * 1024 * 1024;
/// Edge synthesis deadline (60 s).
pub const EDGE_DEADLINE: Duration = Duration::from_secs(60);

/// Constant Edge script run as `python3 -I -c <script> <voice> <rate>
/// <output>`. Text is read as UTF-8 from stdin. A missing `edge_tts`
/// package writes [`EDGE_MISSING_MARKER`] to stdout and exits with
/// [`EDGE_MISSING_EXIT_CODE`], so the caller can name the dependency
/// without ever exposing stderr.
pub const EDGE_SCRIPT: &str = concat!(
    "import asyncio\n",
    "import sys\n",
    "try:\n",
    "    import edge_tts\n",
    "except ImportError as exc:\n",
    "    if getattr(exc, 'name', None) != 'edge_tts':\n",
    "        raise\n",
    "    sys.stdout.write('hermes-edge-tts-missing\\n')\n",
    "    sys.stdout.flush()\n",
    "    raise SystemExit(43)\n",
    "voice = sys.argv[1]\n",
    "rate = sys.argv[2]\n",
    "output = sys.argv[3]\n",
    "text = sys.stdin.buffer.read().decode('utf-8')\n",
    "asyncio.run(edge_tts.Communicate(text, voice, rate=rate).save(output))\n",
);

/// Stdout marker the constant script emits when `edge_tts` is absent.
const EDGE_MISSING_MARKER: &str = "hermes-edge-tts-missing\n";
/// Exit code paired with [`EDGE_MISSING_MARKER`].
const EDGE_MISSING_EXIT_CODE: i32 = 43;

/// OS system variables a sidecar may need to start at all. Everything
/// else in the parent environment is cleared; the caller's explicit
/// passthrough entries are applied on top.
const SYSTEM_ENV_VARS: &[&str] = &[
    "PATH",
    "PATHEXT",
    "SystemRoot",
    "TEMP",
    "TMP",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "HOME",
];

/// Signed Edge rate for a speed multiplier: the Python `round()` /
/// round-half-even percent, e.g. 1.25 -> `+25%`, 1.0 -> `+0%`. The
/// speed is clamped to 0.25..=4.0 first, like every other engine.
pub fn edge_rate(speed: f32) -> String {
    let percent = ((f64::from(clamp_speed(speed)) - 1.0) * 100.0).round_ties_even();
    format!("{:+}%", percent as i64)
}

/// Outcome of one [`SpeechCommandRunner::run`] call. Stderr is never
/// captured, so it cannot appear here.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechCommandOutcome {
    /// Bounded stdout (at most [`MAX_SPEECH_COMMAND_STDOUT_BYTES`]).
    pub stdout: Vec<u8>,
    /// Whether the child exited successfully.
    pub success: bool,
    /// Exit code, when the platform reports one.
    pub exit_code: Option<i32>,
}

/// The seam between a speech provider and process execution. The
/// production implementation is [`SystemSpeechCommandRunner`]; tests
/// inject a fake that records argv, stdin and env without spawning.
#[async_trait::async_trait]
pub trait SpeechCommandRunner: Send + Sync {
    /// Run `program` with `args` (direct argv, never a shell), optional
    /// stdin bytes, in `cwd`, under `timeout`, with `env` as the only
    /// passthrough beyond cleared system variables.
    async fn run(
        &self,
        program: &Path,
        args: &[OsString],
        stdin: Option<&[u8]>,
        cwd: &Path,
        timeout: Duration,
        env: &[(OsString, OsString)],
    ) -> Result<SpeechCommandOutcome>;
}

/// The production runner: direct `tokio::process::Command` execution.
pub struct SystemSpeechCommandRunner;

#[async_trait::async_trait]
impl SpeechCommandRunner for SystemSpeechCommandRunner {
    async fn run(
        &self,
        program: &Path,
        args: &[OsString],
        stdin: Option<&[u8]>,
        cwd: &Path,
        timeout: Duration,
        env: &[(OsString, OsString)],
    ) -> Result<SpeechCommandOutcome> {
        run_captured(program, args, stdin, cwd, timeout, env).await
    }
}

/// Cleared-environment view: the necessary OS system variables found in
/// the current process, with the caller's passthrough applied on top.
fn scrubbed_env(extra: &[(OsString, OsString)]) -> Vec<(OsString, OsString)> {
    let mut out: Vec<(OsString, OsString)> = SYSTEM_ENV_VARS
        .iter()
        .filter_map(|name| std::env::var_os(name).map(|value| (OsString::from(name), value)))
        .collect();
    for (key, value) in extra {
        match out.iter_mut().find(|(existing, _)| existing == key) {
            Some(slot) => slot.1 = value.clone(),
            None => out.push((key.clone(), value.clone())),
        }
    }
    out
}

async fn run_captured(
    program: &Path,
    args: &[OsString],
    stdin: Option<&[u8]>,
    cwd: &Path,
    timeout: Duration,
    env: &[(OsString, OsString)],
) -> Result<SpeechCommandOutcome> {
    let program_name = program.to_string_lossy().into_owned();
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args)
        .current_dir(cwd)
        .stdin(if stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        // Discarded by the OS: bounded by construction and never read
        // back into an error.
        .stderr(Stdio::null())
        .env_clear()
        .envs(scrubbed_env(env))
        // Set before spawn: dropping the future at any point after this
        // kills the child, including during the stdin/stdout work.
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
    let mut stdin_handle = child.stdin.take();
    let mut stdout_handle = child.stdout.take();
    let stdin_data: Option<Vec<u8>> = stdin.map(<[u8]>::to_vec);
    // The child moves into `work`: on timeout or oversized stdout,
    // dropping `work` drops the child and kill-on-drop terminates it.
    let work = async move {
        let write_stdin = async {
            if let Some(bytes) = &stdin_data
                && let Some(mut pipe) = stdin_handle.take()
            {
                use tokio::io::AsyncWriteExt;
                match pipe.write_all(bytes).await {
                    Ok(()) => {}
                    // The child exited before reading: its exit status,
                    // awaited below, is the real outcome.
                    Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => {}
                    Err(e) => return Err(format!("write stdin: {}", e.kind())),
                }
            }
            Ok::<(), String>(())
        };
        let read_stdout = async {
            let mut buf = Vec::new();
            if let Some(pipe) = stdout_handle.take() {
                use tokio::io::AsyncReadExt;
                pipe.take(MAX_SPEECH_COMMAND_STDOUT_BYTES as u64 + 1)
                    .read_to_end(&mut buf)
                    .await
                    .map_err(|e| format!("read stdout: {}", e.kind()))?;
                if buf.len() > MAX_SPEECH_COMMAND_STDOUT_BYTES {
                    return Err(format!(
                        "stdout exceeded {MAX_SPEECH_COMMAND_STDOUT_BYTES} bytes"
                    ));
                }
            }
            Ok(buf)
        };
        let ((), stdout) = tokio::try_join!(write_stdin, read_stdout)?;
        let status = child
            .wait()
            .await
            .map_err(|e| format!("wait: {}", e.kind()))?;
        Ok(SpeechCommandOutcome {
            stdout,
            success: status.success(),
            exit_code: status.code(),
        })
    };
    match tokio::time::timeout(timeout, work).await {
        Ok(Ok(outcome)) => Ok(outcome),
        Ok(Err(detail)) => Err(MediaError::SidecarFailed {
            program: program_name,
            detail,
        }),
        Err(_) => Err(MediaError::SidecarFailed {
            program: program_name,
            detail: format!("timed out after {}s", timeout.as_secs()),
        }),
    }
}

/// Run one speech sidecar to completion and return its bounded stdout.
///
/// Direct argv execution with a cleared environment (necessary OS
/// system variables plus `env`), a private `cwd`, kill-on-drop, and
/// `timeout` covering the stdin write, the drain and the wait. Stdout
/// past [`MAX_SPEECH_COMMAND_STDOUT_BYTES`] is a size error; stderr is
/// discarded. Failure errors carry only the program name and the exit
/// code — never argv, stdin or stderr content. Callers cap any file
/// output separately.
pub async fn run_speech_command(
    program: &Path,
    args: &[OsString],
    stdin: Option<&[u8]>,
    cwd: &Path,
    timeout: Duration,
    env: &[(OsString, OsString)],
) -> Result<Vec<u8>> {
    let outcome = run_captured(program, args, stdin, cwd, timeout, env).await?;
    if outcome.success {
        Ok(outcome.stdout)
    } else {
        Err(MediaError::SidecarFailed {
            program: program.to_string_lossy().into_owned(),
            detail: format!("exit {:?}", outcome.exit_code),
        })
    }
}

/// Owner-only staging directory for one Edge synthesis.
fn private_tempdir() -> Result<tempfile::TempDir> {
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o700));
    }
    builder
        .tempdir()
        .map_err(|e| MediaError::Io(format!("edge tempdir: {}", e.kind())))
}

/// Edge TTS through the configured Python interpreter's `edge_tts`
/// package (the free Microsoft Edge voices; no API key).
pub struct EdgeTts {
    python: PathBuf,
    voice: String,
    speed: f32,
    runner: Arc<dyn SpeechCommandRunner>,
}

impl EdgeTts {
    /// Construct with the interpreter, voice and default speed. The
    /// speed is clamped to 0.25..=4.0 like every other engine; the
    /// configured default is `python3` / `en-US-AriaNeural` / 1.0
    /// ([`DEFAULT_EDGE_PYTHON`], [`DEFAULT_EDGE_VOICE`]).
    pub fn new(python: PathBuf, voice: String, speed: f32) -> Result<Self> {
        validate_argv_path(&python, "edge python")?;
        let voice = voice.trim().to_owned();
        if voice.is_empty() || voice.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return Err(MediaError::InvalidArgument(
                "edge voice must be a non-empty id without whitespace or control characters".into(),
            ));
        }
        Ok(Self {
            python,
            voice,
            speed: clamp_speed(speed),
            runner: Arc::new(SystemSpeechCommandRunner),
        })
    }

    /// Inject the process runner (tests; custom sidecar harnesses).
    pub fn with_runner(mut self, runner: Arc<dyn SpeechCommandRunner>) -> Self {
        self.runner = runner;
        self
    }

    /// argv for one synthesis into `output` at the configured speed:
    /// `-I -c <constant script> <voice> <rate> <output>` (pure).
    pub fn edge_args(&self, output: &Path) -> Result<Vec<OsString>> {
        self.args_for(self.speed, output)
    }

    fn args_for(&self, speed: f32, output: &Path) -> Result<Vec<OsString>> {
        validate_argv_path(output, "edge output")?;
        Ok(vec![
            OsString::from("-I"),
            OsString::from("-c"),
            OsString::from(EDGE_SCRIPT),
            OsString::from(&self.voice),
            OsString::from(edge_rate(speed)),
            output.as_os_str().to_owned(),
        ])
    }
}

#[async_trait::async_trait]
impl TtsProvider for EdgeTts {
    fn name(&self) -> &str {
        "edge"
    }

    fn default_voice(&self) -> Option<&str> {
        Some(&self.voice)
    }

    async fn synthesize(&self, req: &TtsRequest) -> Result<TtsResult> {
        if req.text.trim().is_empty() {
            return Err(MediaError::InvalidArgument("TTS text is empty".into()));
        }
        let format = normalize_format(&req.format)?;
        if format != "mp3" {
            return Err(MediaError::Unsupported(format!(
                "edge sidecar emits MP3 only, not {format} (convert via ffmpeg)"
            )));
        }
        let speed = clamp_speed(req.speed.unwrap_or(self.speed));
        // The script saves MP3 to a path argv inside this call's
        // private staging directory; the bytes are read back under the
        // 16 MiB cap and the directory is removed with the call.
        let dir = private_tempdir()?;
        let output = dir.path().join("edge-output.mp3");
        let args = self.args_for(speed, &output)?;
        let outcome = self
            .runner
            .run(
                &self.python,
                &args,
                Some(req.text.as_bytes()),
                dir.path(),
                EDGE_DEADLINE,
                &[],
            )
            .await?;
        if !outcome.success {
            let stdout = String::from_utf8_lossy(&outcome.stdout);
            if outcome.exit_code == Some(EDGE_MISSING_EXIT_CODE)
                || stdout.trim() == EDGE_MISSING_MARKER.trim()
            {
                return Err(MediaError::SidecarFailed {
                    program: "edge-tts".to_owned(),
                    detail: "optional Python package 'edge-tts' is not installed for the \
                             configured interpreter; install edge-tts (packages are never \
                             installed automatically)"
                        .to_owned(),
                });
            }
            return Err(MediaError::SidecarFailed {
                program: self.python.to_string_lossy().into_owned(),
                detail: format!("exit {:?}", outcome.exit_code),
            });
        }
        let meta = match tokio::fs::symlink_metadata(&output).await {
            Ok(meta) if meta.file_type().is_file() => meta,
            _ => {
                return Err(MediaError::invalid_response(
                    "edge",
                    "edge produced no audio",
                ));
            }
        };
        if meta.len() == 0 {
            return Err(MediaError::invalid_response(
                "edge",
                "edge produced no audio",
            ));
        }
        if meta.len() > EDGE_MAX_OUTPUT_BYTES as u64 {
            return Err(MediaError::SidecarFailed {
                program: self.python.to_string_lossy().into_owned(),
                detail: format!("edge output exceeded {EDGE_MAX_OUTPUT_BYTES} bytes"),
            });
        }
        use tokio::io::AsyncReadExt;
        let file = tokio::fs::File::open(&output)
            .await
            .map_err(|e| MediaError::Io(format!("edge output read: {}", e.kind())))?;
        let mut audio = Vec::new();
        file.take(EDGE_MAX_OUTPUT_BYTES as u64 + 1)
            .read_to_end(&mut audio)
            .await
            .map_err(|e| MediaError::Io(format!("edge output read: {}", e.kind())))?;
        if audio.is_empty() {
            return Err(MediaError::invalid_response(
                "edge",
                "edge produced no audio",
            ));
        }
        if audio.len() > EDGE_MAX_OUTPUT_BYTES {
            return Err(MediaError::SidecarFailed {
                program: self.python.to_string_lossy().into_owned(),
                detail: format!("edge output exceeded {EDGE_MAX_OUTPUT_BYTES} bytes"),
            });
        }
        Ok(TtsResult {
            audio,
            format: "mp3".into(),
            provider: "edge".into(),
            model: self.voice.clone(),
        })
    }
}

/// Default declared format for a command provider (plan 07 S17).
pub const DEFAULT_COMMAND_TTS_FORMAT: &str = "mp3";
/// Default command deadline (120 s, plan 07 S17).
pub const COMMAND_TTS_DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);
/// Largest staged command output accepted (16 MiB, plan 07 S17).
pub const COMMAND_MAX_OUTPUT_BYTES: usize = 16 * 1024 * 1024;
/// Chunking cap for command providers (plan 07 S10b; the text splitter
/// in hermes-tools owns enforcement, this names the same default).
pub const COMMAND_TTS_MAX_TEXT_LENGTH: usize = 5000;
/// Containers a command provider may declare (plan 07 S17).
pub const COMMAND_FORMATS: [&str; 8] = ["mp3", "wav", "ogg", "flac", "m4a", "aac", "amr", "opus"];

/// Validate/normalize a declared command format (case-insensitive).
pub fn normalize_command_format(format: &str) -> Result<String> {
    let normalized = format.trim().to_ascii_lowercase();
    if COMMAND_FORMATS.contains(&normalized.as_str()) {
        Ok(normalized)
    } else {
        Err(MediaError::InvalidArgument(format!(
            "invalid command TTS format {format:?}; valid: {}",
            COMMAND_FORMATS.join("/")
        )))
    }
}

/// Whether a sniffed container matches a declared command format. An
/// `ogg` declaration accepts any verified Ogg stream; `opus` requires
/// verified Ogg Opus (the only voice-capable container).
fn container_matches_declared(container: AudioContainer, declared: &str) -> bool {
    match declared {
        "mp3" => container == AudioContainer::Mp3,
        "wav" => container == AudioContainer::Wav,
        "ogg" => matches!(
            container,
            AudioContainer::Ogg | AudioContainer::OggVorbis | AudioContainer::OggOpus
        ),
        "opus" => container == AudioContainer::OggOpus,
        "flac" => container == AudioContainer::Flac,
        "m4a" => container == AudioContainer::Mp4,
        "aac" => container == AudioContainer::Aac,
        "amr" => container == AudioContainer::Amr,
        _ => false,
    }
}

/// Placeholder names expanded inside command argv items (plan 07 S17).
const COMMAND_PLACEHOLDERS: [&str; 7] = [
    "input_path",
    "text_path",
    "output_path",
    "format",
    "voice",
    "model",
    "speed",
];

/// Expand `{name}` placeholders in one argv item. Doubled braces
/// (`{{` / `}}`) are literal braces; unknown placeholders and unmatched
/// braces are refused.
fn expand_template_arg(arg: &str, values: &[(&str, &str)]) -> Result<String> {
    let bytes = arg.as_bytes();
    let mut out = String::with_capacity(arg.len());
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'{' if bytes.get(index + 1) == Some(&b'{') => {
                out.push('{');
                index += 2;
            }
            b'{' => {
                let Some(close) = bytes[index + 1..].iter().position(|&b| b == b'}') else {
                    return Err(MediaError::InvalidArgument(
                        "unclosed placeholder in speech command argument".into(),
                    ));
                };
                let name = &arg[index + 1..index + 1 + close];
                let Some((_, value)) = values.iter().find(|(key, _)| *key == name) else {
                    return Err(MediaError::InvalidArgument(format!(
                        "unknown speech command placeholder {{{name}}}"
                    )));
                };
                out.push_str(value);
                index += 1 + close + 1;
            }
            b'}' if bytes.get(index + 1) == Some(&b'}') => {
                out.push('}');
                index += 2;
            }
            b'}' => {
                return Err(MediaError::InvalidArgument(
                    "unmatched '}' in speech command argument".into(),
                ));
            }
            _ => {
                // Copy one full UTF-8 char (only ASCII braces are special).
                let start = index;
                index += 1;
                while index < bytes.len() && !bytes[index].is_ascii() {
                    index += 1;
                }
                out.push_str(&arg[start..index]);
            }
        }
    }
    Ok(out)
}

/// Validate extra environment entries for a speech command: keys must
/// be non-empty without `=` or NUL, values must not contain NUL.
fn validate_command_env(env: &[(OsString, OsString)]) -> Result<()> {
    for (key, value) in env {
        let key_text = key.to_string_lossy();
        if key_text.is_empty() || key_text.contains('=') || key_text.contains('\0') {
            return Err(MediaError::InvalidArgument(
                "speech command env keys must be non-empty without '=' or NUL".into(),
            ));
        }
        if value.to_string_lossy().contains('\0') {
            return Err(MediaError::InvalidArgument(
                "speech command env values must not contain NUL".into(),
            ));
        }
    }
    Ok(())
}

/// Options for [`CommandTts`] (plan 07 S17). `Default` is MP3, a 120 s
/// deadline, no voice/model/speed pin and no extra environment.
#[derive(Debug, Clone, PartialEq)]
pub struct CommandTtsOptions {
    /// Declared output format (see [`COMMAND_FORMATS`]).
    pub format: String,
    /// Per-call deadline.
    pub timeout: Duration,
    /// Default `{voice}` substitution (a request voice wins).
    pub voice: String,
    /// Default `{model}` substitution (a request model wins).
    pub model: String,
    /// Default speed for `{speed}` (a request speed wins); clamped to
    /// 0.25..=4.0 like every other engine.
    pub speed: Option<f32>,
    /// Extra environment entries passed to the child (on top of the
    /// runner's cleared system variables).
    pub env: Vec<(OsString, OsString)>,
}

impl Default for CommandTtsOptions {
    fn default() -> Self {
        Self {
            format: DEFAULT_COMMAND_TTS_FORMAT.to_owned(),
            timeout: COMMAND_TTS_DEFAULT_TIMEOUT,
            voice: String::new(),
            model: String::new(),
            speed: None,
            env: Vec::new(),
        }
    }
}

/// Operator-configured command TTS (plan 07 S17): a trusted argv program
/// that reads the staged `input.txt` and writes `output.<format>` in a
/// private scratch directory. Placeholders `{input_path}`, `{text_path}`,
/// `{output_path}`, `{format}`, `{voice}`, `{model}` and `{speed}` expand
/// inside argv items only — never in the program element. `{speed}` uses
/// the S16 signed-percent convention ([`edge_rate`]).
pub struct CommandTts {
    name: String,
    program: PathBuf,
    arg_templates: Vec<String>,
    format: String,
    timeout: Duration,
    voice: String,
    model: String,
    speed: Option<f32>,
    env: Vec<(OsString, OsString)>,
    runner: Arc<dyn SpeechCommandRunner>,
}

impl CommandTts {
    /// Construct from the full argv (`command[0]` is the program,
    /// verbatim, never placeholder-expanded) and `options`.
    pub fn new(name: String, command: Vec<String>, options: CommandTtsOptions) -> Result<Self> {
        crate::error::validate_provider_name(&name)?;
        let Some((program, arg_templates)) = command.split_first() else {
            return Err(MediaError::InvalidArgument(
                "speech command must be an argv list: program is missing".into(),
            ));
        };
        validate_argv_path(Path::new(program), "speech command program")?;
        // Reject unknown placeholders and unmatched braces up front;
        // expansion values do not affect syntax.
        let dummy: Vec<(&str, &str)> = COMMAND_PLACEHOLDERS
            .iter()
            .map(|name| (*name, ""))
            .collect();
        for arg in arg_templates {
            expand_template_arg(arg, &dummy)?;
        }
        let format = normalize_command_format(&options.format)?;
        if options.timeout.is_zero() {
            return Err(MediaError::InvalidArgument(
                "speech command timeout must be positive".into(),
            ));
        }
        validate_command_env(&options.env)?;
        Ok(Self {
            name,
            program: PathBuf::from(program),
            arg_templates: arg_templates.to_vec(),
            format,
            timeout: options.timeout,
            voice: options.voice.trim().to_owned(),
            model: options.model.trim().to_owned(),
            speed: options.speed.map(clamp_speed),
            env: options.env,
            runner: Arc::new(SystemSpeechCommandRunner),
        })
    }

    /// Inject the process runner (tests; custom sidecar harnesses).
    pub fn with_runner(mut self, runner: Arc<dyn SpeechCommandRunner>) -> Self {
        self.runner = runner;
        self
    }

    /// Declared output format this command produces.
    pub fn declared_format(&self) -> &str {
        &self.format
    }

    /// Expanded argv for one synthesis (pure apart from validation).
    fn expanded_args(
        &self,
        input: &Path,
        output: &Path,
        voice: &str,
        model: &str,
        speed: f32,
    ) -> Result<Vec<OsString>> {
        let input_text = input.to_string_lossy().into_owned();
        let output_text = output.to_string_lossy().into_owned();
        let speed_text = edge_rate(speed);
        let values: [(&str, &str); 7] = [
            ("input_path", &input_text),
            ("text_path", &input_text),
            ("output_path", &output_text),
            ("format", &self.format),
            ("voice", voice),
            ("model", model),
            ("speed", &speed_text),
        ];
        self.arg_templates
            .iter()
            .map(|arg| expand_template_arg(arg, &values).map(OsString::from))
            .collect()
    }
}

#[async_trait::async_trait]
impl TtsProvider for CommandTts {
    fn name(&self) -> &str {
        &self.name
    }

    fn default_voice(&self) -> Option<&str> {
        (!self.voice.is_empty()).then_some(self.voice.as_str())
    }

    async fn synthesize(&self, req: &TtsRequest) -> Result<TtsResult> {
        if req.text.trim().is_empty() {
            return Err(MediaError::InvalidArgument("TTS text is empty".into()));
        }
        let requested = normalize_command_format(&req.format)?;
        if requested != self.format {
            return Err(MediaError::Unsupported(format!(
                "command TTS '{}' emits {} only, not {requested} (convert via ffmpeg)",
                self.name, self.format
            )));
        }
        let voice = req
            .voice
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or(self.voice.as_str())
            .to_owned();
        let model = req
            .model
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or(self.model.as_str())
            .to_owned();
        let speed = clamp_speed(req.speed.or(self.speed).unwrap_or(1.0));
        // Stage input and output inside this call's private scratch
        // directory: a caller- or operator-chosen output path is never
        // used as the destination.
        let dir = private_tempdir()?;
        let input = dir.path().join("input.txt");
        let output = dir.path().join(format!("output.{}", self.format));
        tokio::fs::write(&input, req.text.as_bytes())
            .await
            .map_err(|e| MediaError::Io(format!("command TTS input write: {}", e.kind())))?;
        let args = self.expanded_args(&input, &output, &voice, &model, speed)?;
        let outcome = self
            .runner
            .run(
                &self.program,
                &args,
                None,
                dir.path(),
                self.timeout,
                &self.env,
            )
            .await?;
        if !outcome.success {
            return Err(MediaError::SidecarFailed {
                program: self.program.to_string_lossy().into_owned(),
                detail: format!("exit {:?}", outcome.exit_code),
            });
        }
        let meta = match tokio::fs::symlink_metadata(&output).await {
            Ok(meta) if meta.file_type().is_file() => meta,
            _ => {
                return Err(MediaError::invalid_response(
                    &self.name,
                    "command produced no audio",
                ));
            }
        };
        if meta.len() == 0 {
            return Err(MediaError::invalid_response(
                &self.name,
                "command produced no audio",
            ));
        }
        if meta.len() > COMMAND_MAX_OUTPUT_BYTES as u64 {
            return Err(MediaError::SidecarFailed {
                program: self.program.to_string_lossy().into_owned(),
                detail: format!("command output exceeded {COMMAND_MAX_OUTPUT_BYTES} bytes"),
            });
        }
        use tokio::io::AsyncReadExt;
        let file = tokio::fs::File::open(&output)
            .await
            .map_err(|e| MediaError::Io(format!("command output read: {}", e.kind())))?;
        let mut audio = Vec::new();
        file.take(COMMAND_MAX_OUTPUT_BYTES as u64 + 1)
            .read_to_end(&mut audio)
            .await
            .map_err(|e| MediaError::Io(format!("command output read: {}", e.kind())))?;
        if audio.is_empty() {
            return Err(MediaError::invalid_response(
                &self.name,
                "command produced no audio",
            ));
        }
        if audio.len() > COMMAND_MAX_OUTPUT_BYTES {
            return Err(MediaError::SidecarFailed {
                program: self.program.to_string_lossy().into_owned(),
                detail: format!("command output exceeded {COMMAND_MAX_OUTPUT_BYTES} bytes"),
            });
        }
        // The declared format is honored only when the real container
        // (S11 magic sniff) agrees; voice delivery still requires the
        // verified Opus check in delivery staging.
        let container = sniff_audio(&audio);
        if container == AudioContainer::Unknown {
            return Err(MediaError::invalid_response(
                &self.name,
                "command produced audio in an unrecognised container",
            ));
        }
        if !container_matches_declared(container, &self.format) {
            return Err(MediaError::invalid_response(
                &self.name,
                format!(
                    "command declared format {} but produced {:?}",
                    self.format, container
                ),
            ));
        }
        Ok(TtsResult {
            audio,
            format: self.format.clone(),
            provider: self.name.clone(),
            model,
        })
    }
}

/// Static NeuTTS/KittenTTS dispatcher script (plan 07 S17b), run as
/// `python3 -I -c <script> <provider> [key=value ...] <output.wav>`
/// with the text on stdin. The bytes are pinned at compile time via
/// `include_str!`; see `sidecars/local_synthesis.py` for the tested
/// upstream API assumptions.
pub const LOCAL_NEURAL_SCRIPT: &str = include_str!("../sidecars/local_synthesis.py");
/// Default `tts.neutts.model` (plan 07 S17b).
pub const DEFAULT_NEUTTS_MODEL: &str = "neuphonic/neutts-air-q4-gguf";
/// Default `tts.neutts.device` (plan 07 S17b).
pub const DEFAULT_NEUTTS_DEVICE: &str = "cpu";
/// Default `tts.kittentts.model` (plan 07 S17b).
pub const DEFAULT_KITTENTTS_MODEL: &str = "KittenML/kitten-tts-nano-0.8-int8";
/// Default `tts.kittentts.voice` (plan 07 S17b).
pub const DEFAULT_KITTENTTS_VOICE: &str = "Jasper";
/// Stdout marker the dispatcher emits when the `neutts` package is absent.
const NEUTTS_MISSING_MARKER: &str = "hermes-neutts-missing\n";
/// Stdout marker the dispatcher emits when the `kitten_tts` package is absent.
const KITTENTTS_MISSING_MARKER: &str = "hermes-kittentts-missing\n";
/// Exit code paired with the missing-package markers.
const LOCAL_NEURAL_MISSING_EXIT_CODE: i32 = 44;

/// Value of the first non-empty `key=value` entry in `settings`
/// (exact key match).
fn local_neural_setting(settings: &[OsString], key: &str) -> Option<String> {
    settings
        .iter()
        .filter_map(|setting| {
            let (name, value) = setting.to_str()?.split_once('=')?;
            (name == key && !value.is_empty()).then(|| value.to_owned())
        })
        .next()
}

/// Local neural TTS (plan 07 S17b): the NeuTTS or KittenTTS Python
/// dispatcher under an operator-configured interpreter. Binds only
/// `neutts` or `kittentts`; NeuTTS requires both `ref_audio=` and
/// `ref_text=` settings (no bundled upstream samples). Execution
/// mirrors [`CommandTts`]: private staging, the 120 s command
/// deadline, the 16 MiB output cap, and a sniffed-WAV requirement.
/// Central voice conversion of the WAV stays the delivery layer's
/// job (plan 07 S11).
pub struct LocalNeuralTts {
    python: PathBuf,
    provider: String,
    settings: Vec<OsString>,
    voice: Option<String>,
    runner: Arc<dyn SpeechCommandRunner>,
}

impl LocalNeuralTts {
    /// Construct for `provider` (`neutts` or `kittentts` only) with
    /// the interpreter path and `key=value` settings argv (for
    /// NeuTTS: `model=`, `device=`, `ref_audio=`, `ref_text=`; for
    /// KittenTTS: `model=`, `voice=`, `speed=`, `clean_text=`).
    pub fn new(python: PathBuf, provider: String, settings: Vec<OsString>) -> Result<Self> {
        validate_argv_path(&python, "local neural TTS python")?;
        let provider = provider.trim().to_ascii_lowercase();
        if provider != "neutts" && provider != "kittentts" {
            return Err(MediaError::InvalidArgument(format!(
                "local neural TTS provider '{provider}' is not supported; \
                 only 'neutts' and 'kittentts' bind"
            )));
        }
        for setting in &settings {
            let text = setting.to_str().ok_or_else(|| {
                MediaError::InvalidArgument(
                    "local neural TTS settings must be UTF-8 key=value strings".into(),
                )
            })?;
            if text.is_empty() || text.contains('\0') {
                return Err(MediaError::InvalidArgument(
                    "local neural TTS settings must be non-empty without NUL".into(),
                ));
            }
        }
        if provider == "neutts" {
            let missing: Vec<&str> = ["ref_audio", "ref_text"]
                .into_iter()
                .filter(|key| local_neural_setting(&settings, key).is_none())
                .collect();
            if !missing.is_empty() {
                return Err(MediaError::InvalidArgument(format!(
                    "NeuTTS requires configured {} references \
                     (tts.neutts.{}); no reference samples are bundled",
                    missing.join(" and "),
                    missing.join(" and tts.neutts.")
                )));
            }
        }
        let voice = (provider == "kittentts").then(|| {
            local_neural_setting(&settings, "voice")
                .unwrap_or_else(|| DEFAULT_KITTENTTS_VOICE.to_owned())
        });
        Ok(Self {
            python,
            provider,
            settings,
            voice,
            runner: Arc::new(SystemSpeechCommandRunner),
        })
    }

    /// Inject the process runner (tests; custom sidecar harnesses).
    pub fn with_runner(mut self, runner: Arc<dyn SpeechCommandRunner>) -> Self {
        self.runner = runner;
        self
    }

    /// Bound provider name (`neutts` or `kittentts`).
    pub fn provider(&self) -> &str {
        &self.provider
    }

    /// Default model id for results when no `model=` setting is set.
    fn default_model(&self) -> String {
        if self.provider == "neutts" {
            DEFAULT_NEUTTS_MODEL.to_owned()
        } else {
            DEFAULT_KITTENTTS_MODEL.to_owned()
        }
    }

    /// Settings for one synthesis: the configured `key=value` argv,
    /// with `model=` (both engines), `voice=` and `speed=` (KittenTTS)
    /// replaced when the request supplies them.
    fn effective_settings(&self, req: &TtsRequest) -> Vec<OsString> {
        let mut settings = self.settings.clone();
        let replace = |settings: &mut Vec<OsString>, key: &str, value: String| {
            let entry = format!("{key}={value}");
            let prefix = format!("{key}=");
            match settings.iter_mut().find(|existing| {
                existing
                    .to_str()
                    .is_some_and(|text| text.starts_with(&prefix))
            }) {
                Some(slot) => *slot = OsString::from(entry),
                None => settings.push(OsString::from(entry)),
            }
        };
        if let Some(model) = req
            .model
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            replace(&mut settings, "model", model.to_owned());
        }
        if self.provider == "kittentts" {
            if let Some(voice) = req
                .voice
                .as_deref()
                .map(str::trim)
                .filter(|value| !value.is_empty())
            {
                replace(&mut settings, "voice", voice.to_owned());
            }
            if let Some(speed) = req.speed {
                replace(&mut settings, "speed", clamp_speed(speed).to_string());
            }
        }
        settings
    }

    /// argv for one synthesis into `output`: `-I -c <static script>
    /// <provider> [settings...] <output>` (pure apart from validation).
    fn args_for(&self, settings: &[OsString], output: &Path) -> Result<Vec<OsString>> {
        validate_argv_path(output, "local neural TTS output")?;
        let mut args = vec![
            OsString::from("-I"),
            OsString::from("-c"),
            OsString::from(LOCAL_NEURAL_SCRIPT),
            OsString::from(&self.provider),
        ];
        args.extend(settings.iter().cloned());
        args.push(output.as_os_str().to_owned());
        Ok(args)
    }
}

#[async_trait::async_trait]
impl TtsProvider for LocalNeuralTts {
    fn name(&self) -> &str {
        &self.provider
    }

    fn default_voice(&self) -> Option<&str> {
        self.voice.as_deref()
    }

    async fn synthesize(&self, req: &TtsRequest) -> Result<TtsResult> {
        if req.text.trim().is_empty() {
            return Err(MediaError::InvalidArgument("TTS text is empty".into()));
        }
        let format = normalize_format(&req.format)?;
        if format != "wav" {
            return Err(MediaError::Unsupported(format!(
                "{} sidecar emits WAV only, not {format} (convert via ffmpeg)",
                self.provider
            )));
        }
        let settings = self.effective_settings(req);
        let model =
            local_neural_setting(&settings, "model").unwrap_or_else(|| self.default_model());
        // Stage the output inside this call's private scratch
        // directory: an operator-chosen path is never the destination.
        let dir = private_tempdir()?;
        let output = dir.path().join("local-neural-output.wav");
        let args = self.args_for(&settings, &output)?;
        let outcome = self
            .runner
            .run(
                &self.python,
                &args,
                Some(req.text.as_bytes()),
                dir.path(),
                COMMAND_TTS_DEFAULT_TIMEOUT,
                &[],
            )
            .await?;
        if !outcome.success {
            let stdout = String::from_utf8_lossy(&outcome.stdout);
            let (marker, package) = if self.provider == "neutts" {
                (NEUTTS_MISSING_MARKER, "neutts")
            } else {
                (KITTENTTS_MISSING_MARKER, "kitten-tts")
            };
            if outcome.exit_code == Some(LOCAL_NEURAL_MISSING_EXIT_CODE)
                || stdout.trim() == marker.trim()
            {
                return Err(MediaError::SidecarFailed {
                    program: self.provider.clone(),
                    detail: format!(
                        "optional Python package '{package}' is not installed for the \
                         configured interpreter; install {package} (packages are never \
                         installed automatically)"
                    ),
                });
            }
            return Err(MediaError::SidecarFailed {
                program: self.python.to_string_lossy().into_owned(),
                detail: format!("exit {:?}", outcome.exit_code),
            });
        }
        let meta = match tokio::fs::symlink_metadata(&output).await {
            Ok(meta) if meta.file_type().is_file() => meta,
            _ => {
                return Err(MediaError::invalid_response(
                    &self.provider,
                    "local neural TTS produced no audio",
                ));
            }
        };
        if meta.len() == 0 {
            return Err(MediaError::invalid_response(
                &self.provider,
                "local neural TTS produced no audio",
            ));
        }
        if meta.len() > COMMAND_MAX_OUTPUT_BYTES as u64 {
            return Err(MediaError::SidecarFailed {
                program: self.python.to_string_lossy().into_owned(),
                detail: format!(
                    "local neural TTS output exceeded {COMMAND_MAX_OUTPUT_BYTES} bytes"
                ),
            });
        }
        use tokio::io::AsyncReadExt;
        let file = tokio::fs::File::open(&output)
            .await
            .map_err(|e| MediaError::Io(format!("local neural TTS output read: {}", e.kind())))?;
        let mut audio = Vec::new();
        file.take(COMMAND_MAX_OUTPUT_BYTES as u64 + 1)
            .read_to_end(&mut audio)
            .await
            .map_err(|e| MediaError::Io(format!("local neural TTS output read: {}", e.kind())))?;
        if audio.is_empty() {
            return Err(MediaError::invalid_response(
                &self.provider,
                "local neural TTS produced no audio",
            ));
        }
        if audio.len() > COMMAND_MAX_OUTPUT_BYTES {
            return Err(MediaError::SidecarFailed {
                program: self.python.to_string_lossy().into_owned(),
                detail: format!(
                    "local neural TTS output exceeded {COMMAND_MAX_OUTPUT_BYTES} bytes"
                ),
            });
        }
        if sniff_audio(&audio) != AudioContainer::Wav {
            return Err(MediaError::invalid_response(
                &self.provider,
                "local neural TTS produced audio in an unrecognised WAV container",
            ));
        }
        Ok(TtsResult {
            audio,
            format: "wav".into(),
            provider: self.provider.clone(),
            model,
        })
    }
}

/// Default declared format for a command STT provider (plan 07 S18a).
pub const DEFAULT_COMMAND_STT_FORMAT: &str = "txt";
/// Default command STT deadline (300 s, plan 07 S18a).
pub const COMMAND_STT_DEFAULT_TIMEOUT: Duration = Duration::from_secs(300);
/// Default command STT language when neither a request override nor a
/// configured language is present (`en`, plan 07 S18a).
pub const DEFAULT_COMMAND_STT_LANGUAGE: &str = "en";
/// Formats a command STT provider may declare (plan 07 S18a).
pub const COMMAND_STT_FORMATS: [&str; 4] = ["txt", "json", "srt", "vtt"];
/// Largest staged command STT output file accepted (1 MiB, plan 07 S18a).
pub const COMMAND_STT_MAX_OUTPUT_BYTES: usize = 1024 * 1024;

/// Placeholder names expanded inside command STT argv items (plan 07 S18a).
const COMMAND_STT_PLACEHOLDERS: [&str; 6] = [
    "input_path",
    "output_path",
    "output_dir",
    "format",
    "language",
    "model",
];

/// Validate/normalize a declared command STT format (case-insensitive).
pub fn normalize_command_stt_format(format: &str) -> Result<String> {
    let normalized = format.trim().to_ascii_lowercase();
    if COMMAND_STT_FORMATS.contains(&normalized.as_str()) {
        Ok(normalized)
    } else {
        Err(MediaError::InvalidArgument(format!(
            "invalid command STT format {format:?}; valid: {}",
            COMMAND_STT_FORMATS.join("/")
        )))
    }
}

/// Refusal for a shell-string command configuration: the argv list is
/// the only accepted shape and a scalar is never auto-rewritten.
const COMMAND_STT_ARGV_REQUIRED: &str = "speech command must be an argv list \
    [program, args...]; shell command strings are refused and never auto-rewritten \
    (migrate the setting to an argv list)";

/// Options for [`CommandStt`] (plan 07 S18a). `Default` is plain text,
/// a 300 s deadline, language `en`, no input normalization and no
/// extra environment.
#[derive(Debug, Clone, PartialEq)]
pub struct CommandSttOptions {
    /// Declared output format: `txt`, `json`, `srt` or `vtt`.
    pub format: String,
    /// Per-call deadline.
    pub timeout: Duration,
    /// Default `{language}` substitution (a request language wins).
    pub language: String,
    /// Normalize the staged input to 16 kHz mono AAC/M4A through the
    /// S06 converter before the command runs. A normalization failure
    /// is fatal for the invocation.
    pub normalize: bool,
    /// Extra environment entries passed to the child (on top of the
    /// runner's cleared system variables).
    pub env: Vec<(OsString, OsString)>,
}

impl Default for CommandSttOptions {
    fn default() -> Self {
        Self {
            format: DEFAULT_COMMAND_STT_FORMAT.to_owned(),
            timeout: COMMAND_STT_DEFAULT_TIMEOUT,
            language: DEFAULT_COMMAND_STT_LANGUAGE.to_owned(),
            normalize: false,
            env: Vec::new(),
        }
    }
}

/// Operator-configured command STT (plan 07 S18a): a trusted argv
/// program that reads a privately staged copy of the upload and writes
/// `output.<format>` (or prints the transcript to stdout). Placeholders
/// `{input_path}`, `{output_path}`, `{output_dir}`, `{format}`,
/// `{language}` and `{model}` expand inside argv items only — never in
/// the program element, and never through a shell. The caller's vocabulary
/// prompt is never injected.
pub struct CommandStt {
    name: String,
    program: PathBuf,
    arg_templates: Vec<String>,
    format: String,
    timeout: Duration,
    language: String,
    normalize: bool,
    env: Vec<(OsString, OsString)>,
    ffmpeg: Ffmpeg,
    runner: Arc<dyn SpeechCommandRunner>,
}

impl CommandStt {
    /// Construct from the full argv (`command[0]` is the program,
    /// verbatim, never placeholder-expanded), `options` and the `ffmpeg`
    /// converter used when `options.normalize` is set. An empty argv or
    /// a single whitespace-bearing element is refused as a shell-string
    /// configuration ([`COMMAND_STT_ARGV_REQUIRED`]) — never rewritten.
    pub fn new(
        name: String,
        command: Vec<String>,
        options: CommandSttOptions,
        ffmpeg: Ffmpeg,
    ) -> Result<Self> {
        crate::error::validate_provider_name(&name)?;
        let Some((program, arg_templates)) = command.split_first() else {
            return Err(MediaError::InvalidArgument(
                COMMAND_STT_ARGV_REQUIRED.into(),
            ));
        };
        if command.len() == 1 && program.chars().any(char::is_whitespace) {
            return Err(MediaError::InvalidArgument(
                COMMAND_STT_ARGV_REQUIRED.into(),
            ));
        }
        validate_argv_path(Path::new(program), "speech command program")?;
        // Reject unknown placeholders and unmatched braces up front;
        // expansion values do not affect syntax.
        let dummy: Vec<(&str, &str)> = COMMAND_STT_PLACEHOLDERS
            .iter()
            .map(|name| (*name, ""))
            .collect();
        for arg in arg_templates {
            expand_template_arg(arg, &dummy)?;
        }
        let format = normalize_command_stt_format(&options.format)?;
        if options.timeout.is_zero() {
            return Err(MediaError::InvalidArgument(
                "speech command timeout must be positive".into(),
            ));
        }
        let language = options.language.trim().to_owned();
        let language = if language.is_empty() {
            DEFAULT_COMMAND_STT_LANGUAGE.to_owned()
        } else {
            language
        };
        if language
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
        {
            return Err(MediaError::InvalidArgument(
                "speech command STT language must be a non-empty id without whitespace \
                 or control characters"
                    .into(),
            ));
        }
        validate_command_env(&options.env)?;
        Ok(Self {
            name,
            program: PathBuf::from(program),
            arg_templates: arg_templates.to_vec(),
            format,
            timeout: options.timeout,
            language,
            normalize: options.normalize,
            env: options.env,
            ffmpeg,
            runner: Arc::new(SystemSpeechCommandRunner),
        })
    }

    /// Inject the process runner (tests; custom sidecar harnesses).
    pub fn with_runner(mut self, runner: Arc<dyn SpeechCommandRunner>) -> Self {
        self.runner = runner;
        self
    }

    /// Declared output format this command produces.
    pub fn declared_format(&self) -> &str {
        &self.format
    }

    /// Selected language for one call: the request override wins, then
    /// the configured language, then `en` (already the stored default).
    fn select_language(&self, opts: &SttOptions) -> Result<String> {
        let override_lang = opts
            .language
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty());
        match override_lang {
            Some(lang) if lang.chars().any(|c| c.is_whitespace() || c.is_control()) => {
                Err(MediaError::InvalidArgument(format!(
                    "invalid language hint for command STT '{}'",
                    self.name
                )))
            }
            Some(lang) => Ok(lang.to_owned()),
            None => Ok(self.language.clone()),
        }
    }

    /// Expanded argv for one transcription (pure apart from validation).
    fn expanded_args(
        &self,
        input: &Path,
        output: &Path,
        output_dir: &Path,
        language: &str,
        model: &str,
    ) -> Result<Vec<OsString>> {
        let input_text = input.to_string_lossy().into_owned();
        let output_text = output.to_string_lossy().into_owned();
        let output_dir_text = output_dir.to_string_lossy().into_owned();
        let values: [(&str, &str); 6] = [
            ("input_path", &input_text),
            ("output_path", &output_text),
            ("output_dir", &output_dir_text),
            ("format", &self.format),
            ("language", language),
            ("model", model),
        ];
        self.arg_templates
            .iter()
            .map(|arg| expand_template_arg(arg, &values).map(OsString::from))
            .collect()
    }
}

/// Privately named staged input for one upload: `input.<ext>` keeping
/// only a short alphanumeric extension from the upload filename, so no
/// raw user path or media filename reaches argv.
fn staged_stt_input_name(filename: &str) -> String {
    let ext = Path::new(filename)
        .extension()
        .map(|ext| ext.to_string_lossy().to_ascii_lowercase());
    match ext {
        Some(ext)
            if !ext.is_empty()
                && ext.len() <= 8
                && ext.chars().all(|c| c.is_ascii_alphanumeric()) =>
        {
            format!("input.{ext}")
        }
        _ => "input.audio".to_owned(),
    }
}

/// The named normalization failure for one command STT invocation: the
/// provider name plus a safe reason (a missing converter, the S06
/// boundary's basename-only detail, or a generic conversion failure).
/// Never carries audio, paths beyond basenames, or transcript content.
fn command_stt_normalization_error(name: &str, err: &MediaError) -> MediaError {
    let reason = match err {
        MediaError::SidecarMissing { .. } => "converter missing".to_owned(),
        MediaError::SidecarFailed { detail, .. } => detail.clone(),
        _ => "conversion failed".to_owned(),
    };
    MediaError::SidecarFailed {
        program: name.to_owned(),
        detail: format!("input normalization failed: {reason}"),
    }
}

/// Rewrap a runner failure under the provider name with its safe status
/// detail preserved; never echoes argv, stdin, stderr or transcript.
fn wrap_command_stt_error(name: &str, err: MediaError) -> MediaError {
    match err {
        MediaError::SidecarMissing { .. } => MediaError::SidecarMissing {
            program: name.to_owned(),
        },
        MediaError::SidecarFailed { detail, .. } => MediaError::SidecarFailed {
            program: name.to_owned(),
            detail,
        },
        _ => MediaError::SidecarFailed {
            program: name.to_owned(),
            detail: "command failed".to_owned(),
        },
    }
}

/// UTF-8-lossy text with a leading BOM stripped and edges trimmed.
fn lossy_trimmed(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(&text);
    text.trim().to_owned()
}

/// Transcript text from one command STT call: the nonempty trimmed
/// output file (at most [`COMMAND_STT_MAX_OUTPUT_BYTES`], BOM stripped)
/// wins, then trimmed stdout. Both missing or blank is an error.
async fn command_stt_output_text(output: &Path, stdout: &[u8], name: &str) -> Result<String> {
    let meta = tokio::fs::symlink_metadata(output).await;
    if let Ok(meta) = meta
        && meta.file_type().is_file()
    {
        if meta.len() > COMMAND_STT_MAX_OUTPUT_BYTES as u64 {
            return Err(MediaError::SidecarFailed {
                program: name.to_owned(),
                detail: format!("command output exceeded {COMMAND_STT_MAX_OUTPUT_BYTES} bytes"),
            });
        }
        use tokio::io::AsyncReadExt;
        let file = tokio::fs::File::open(output)
            .await
            .map_err(|e| MediaError::Io(format!("command STT output read: {}", e.kind())))?;
        let mut bytes = Vec::new();
        file.take(COMMAND_STT_MAX_OUTPUT_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .await
            .map_err(|e| MediaError::Io(format!("command STT output read: {}", e.kind())))?;
        if bytes.len() > COMMAND_STT_MAX_OUTPUT_BYTES {
            return Err(MediaError::SidecarFailed {
                program: name.to_owned(),
                detail: format!("command output exceeded {COMMAND_STT_MAX_OUTPUT_BYTES} bytes"),
            });
        }
        let text = lossy_trimmed(&bytes);
        if !text.is_empty() {
            return Ok(text);
        }
    }
    let text = lossy_trimmed(stdout);
    if text.is_empty() {
        return Err(MediaError::invalid_response(
            name,
            "command produced no transcript",
        ));
    }
    Ok(text)
}

#[async_trait::async_trait]
impl SttProvider for CommandStt {
    fn name(&self) -> &str {
        &self.name
    }

    async fn transcribe(&self, audio: &AudioUpload, opts: &SttOptions) -> Result<Transcript> {
        if audio.data.is_empty() {
            return Err(MediaError::InvalidArgument("audio upload is empty".into()));
        }
        let language = self.select_language(opts)?;
        let model = opts
            .model
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .to_owned();
        // The caller's prompt is deliberately never used: no {prompt}
        // placeholder exists and nothing is injected into argv or stdin.
        // Stage the upload privately; only owned staged paths reach argv.
        let dir = private_tempdir()?;
        let staged = dir.path().join(staged_stt_input_name(&audio.filename));
        tokio::fs::write(&staged, &audio.data)
            .await
            .map_err(|e| MediaError::Io(format!("command STT input write: {}", e.kind())))?;
        let input = if self.normalize {
            let normalized = dir.path().join("normalized.m4a");
            let mut args: Vec<String> = STT_M4A_ENCODE_ARGS.iter().map(|s| s.to_string()).collect();
            args.push(normalized.to_string_lossy().into_owned());
            self.ffmpeg
                .run_speech_ffmpeg(&staged, &args)
                .await
                .map_err(|e| command_stt_normalization_error(&self.name, &e))?;
            normalized
        } else {
            staged
        };
        let output = dir.path().join(format!("output.{}", self.format));
        let args = self.expanded_args(&input, &output, dir.path(), &language, &model)?;
        let outcome = self
            .runner
            .run(
                &self.program,
                &args,
                None,
                dir.path(),
                self.timeout,
                &self.env,
            )
            .await
            .map_err(|e| wrap_command_stt_error(&self.name, e))?;
        if !outcome.success {
            return Err(MediaError::SidecarFailed {
                program: self.name.clone(),
                detail: format!("exit {:?}", outcome.exit_code),
            });
        }
        let text = command_stt_output_text(&output, &outcome.stdout, &self.name).await?;
        Ok(Transcript {
            text,
            language: Some(language),
            provider: self.name.clone(),
            model,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::MediaError;
    use crate::tts::{TtsProvider, TtsRequest};
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    struct CapturedCall {
        program: PathBuf,
        args: Vec<OsString>,
        stdin: Option<Vec<u8>>,
        cwd: PathBuf,
        cwd_is_dir: bool,
        timeout: Duration,
        env: Vec<(OsString, OsString)>,
    }

    /// Fake runner: records the call, optionally writes fixture bytes to
    /// the output path (the final argv element), returns a canned outcome.
    struct FakeRunner {
        captured: Arc<Mutex<Option<CapturedCall>>>,
        outcome: SpeechCommandOutcome,
        fixture: Option<Vec<u8>>,
    }

    impl FakeRunner {
        fn succeeding(fixture: &[u8]) -> Self {
            Self {
                captured: Arc::new(Mutex::new(None)),
                outcome: SpeechCommandOutcome {
                    stdout: Vec::new(),
                    success: true,
                    exit_code: Some(0),
                },
                fixture: Some(fixture.to_vec()),
            }
        }
    }

    #[async_trait::async_trait]
    impl SpeechCommandRunner for FakeRunner {
        async fn run(
            &self,
            program: &Path,
            args: &[OsString],
            stdin: Option<&[u8]>,
            cwd: &Path,
            timeout: Duration,
            env: &[(OsString, OsString)],
        ) -> Result<SpeechCommandOutcome> {
            if let Some(fixture) = &self.fixture
                && let Some(output) = args.last()
            {
                std::fs::write(Path::new(output), fixture).unwrap();
            }
            *self.captured.lock().unwrap() = Some(CapturedCall {
                program: program.to_path_buf(),
                args: args.to_vec(),
                stdin: stdin.map(<[u8]>::to_vec),
                cwd: cwd.to_path_buf(),
                cwd_is_dir: cwd.is_dir(),
                timeout,
                env: env.to_vec(),
            });
            Ok(self.outcome.clone())
        }
    }

    #[tokio::test]
    async fn edge_preserves_text_and_rate_without_shell() {
        let fixture = b"fixture-mp3-bytes";
        let runner = Arc::new(FakeRunner::succeeding(fixture));
        let captured = runner.captured.clone();
        let edge = EdgeTts::new(
            PathBuf::from("python3"),
            "en-US-AriaNeural".to_owned(),
            1.25,
        )
        .unwrap()
        .with_runner(runner);

        // Shell metacharacters, quotes and a newline are literal text.
        let text = "Hello; rm -rf / $(touch pwned) \"quoted\" 'single'\nsecond líne";
        let result = edge.synthesize(&TtsRequest::new(text)).await.unwrap();
        assert_eq!(result.audio, fixture);
        assert_eq!(result.format, "mp3");
        assert_eq!(result.provider, "edge");

        let call = captured.lock().unwrap().take().expect("runner called");
        assert_eq!(call.program, PathBuf::from("python3"));
        // Text travels on stdin, byte for byte, never in argv.
        assert_eq!(call.stdin.as_deref(), Some(text.as_bytes()));
        assert!(
            !call
                .args
                .iter()
                .any(|arg| arg.to_str().is_some_and(|a| a.contains("Hello")))
        );
        // `python3 -I -c <constant script>`, then voice, rate and output
        // as plain argv elements: no shell anywhere.
        assert_eq!(call.args.first().map(|a| a.to_str()), Some(Some("-I")));
        assert_eq!(call.args.get(1).map(|a| a.to_str()), Some(Some("-c")));
        let script = call.args[2].to_str().unwrap();
        assert_eq!(script, EDGE_SCRIPT);
        assert!(script.contains("edge_tts.Communicate"));
        assert!(!script.contains(text));
        let argv: Vec<&str> = call.args.iter().filter_map(|a| a.to_str()).collect();
        assert!(argv.contains(&"en-US-AriaNeural"), "{argv:?}");
        assert!(argv.contains(&"+25%"), "{argv:?}");
        assert!(call.env.is_empty(), "edge passes no environment");
        // The private staging dir exists during the call; synthesis
        // removes it on return.
        assert!(call.cwd_is_dir);
        assert!(call.cwd.join("edge-output.mp3").is_absolute());
    }

    #[test]
    fn edge_rate_formats_signed_percent_round_half_even() {
        assert_eq!(edge_rate(1.0), "+0%");
        assert_eq!(edge_rate(1.25), "+25%");
        assert_eq!(edge_rate(0.9), "-10%");
        assert_eq!(edge_rate(0.5), "-50%");
        assert_eq!(edge_rate(2.0), "+100%");
        // Exact binary ties: 12.5 -> 12 and 37.5 -> 38 (round half even).
        assert_eq!(edge_rate(1.125), "+12%");
        assert_eq!(edge_rate(1.375), "+38%");
    }

    #[tokio::test]
    async fn edge_missing_package_is_a_named_dependency_error() {
        let mut runner = FakeRunner::succeeding(b"unused");
        runner.fixture = None;
        runner.outcome = SpeechCommandOutcome {
            stdout: b"hermes-edge-tts-missing\n".to_vec(),
            success: false,
            exit_code: Some(43),
        };
        let edge = EdgeTts::new(PathBuf::from("python3"), "en-US-AriaNeural".into(), 1.0)
            .unwrap()
            .with_runner(Arc::new(runner));
        let err = edge
            .synthesize(&TtsRequest::new("speak this secret text"))
            .await
            .unwrap_err();
        let message = err.to_string();
        assert!(message.contains("edge-tts"), "{message}");
        assert!(!message.contains("speak this secret text"), "{message}");
    }

    #[tokio::test]
    async fn local_neural_tts_config_selects_expected_sidecar() {
        // Sniffs as WAV (RIFF/WAVE) so the provider accepts it.
        let wav: &[u8] = b"RIFF\x24\x00\x00\x00WAVEfmt fixture-wav-bytes";

        // NeuTTS: model, device and the configured reference pair ride
        // as argv settings; the text travels on stdin; the deadline is
        // the command-TTS 120 s; the result is the staged WAV bytes.
        let runner = Arc::new(FakeRunner::succeeding(wav));
        let captured = runner.captured.clone();
        let neutts = LocalNeuralTts::new(
            PathBuf::from("python3"),
            "neutts".to_owned(),
            vec![
                OsString::from("model=neuphonic/neutts-air-q4-gguf"),
                OsString::from("device=cuda"),
                OsString::from("ref_audio=/operator/refs/jo.wav"),
                OsString::from("ref_text=/operator/refs/jo.txt"),
            ],
        )
        .unwrap()
        .with_runner(runner);
        assert_eq!(neutts.name(), "neutts");
        let mut request = TtsRequest::new("Hello from NeuTTS");
        request.format = "wav".to_owned();
        let result = neutts.synthesize(&request).await.unwrap();
        assert_eq!(result.audio, wav);
        assert_eq!(result.format, "wav");
        assert_eq!(result.provider, "neutts");
        assert_eq!(result.model, "neuphonic/neutts-air-q4-gguf");
        let call = captured.lock().unwrap().take().expect("runner called");
        assert_eq!(call.program, PathBuf::from("python3"));
        assert_eq!(call.stdin.as_deref(), Some(b"Hello from NeuTTS".as_slice()));
        assert_eq!(call.timeout, Duration::from_secs(120));
        assert_eq!(call.args.first().map(|a| a.to_str()), Some(Some("-I")));
        assert_eq!(call.args.get(1).map(|a| a.to_str()), Some(Some("-c")));
        assert_eq!(call.args[2].to_str().unwrap(), LOCAL_NEURAL_SCRIPT);
        let argv: Vec<String> = call
            .args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        for expected in [
            "neutts",
            "model=neuphonic/neutts-air-q4-gguf",
            "device=cuda",
            "ref_audio=/operator/refs/jo.wav",
            "ref_text=/operator/refs/jo.txt",
        ] {
            assert!(argv.iter().any(|arg| arg == expected), "{argv:?}");
        }
        assert!(call.cwd_is_dir);
        assert!(
            call.env.is_empty(),
            "local neural TTS passes no environment"
        );

        // KittenTTS: model, voice, speed and clean_text ride as argv
        // settings under the same execution shape.
        let runner = Arc::new(FakeRunner::succeeding(wav));
        let captured = runner.captured.clone();
        let kitten = LocalNeuralTts::new(
            PathBuf::from("python3"),
            "kittentts".to_owned(),
            vec![
                OsString::from("model=KittenML/kitten-tts-nano-0.8-int8"),
                OsString::from("voice=Jasper"),
                OsString::from("speed=1.0"),
                OsString::from("clean_text=true"),
            ],
        )
        .unwrap()
        .with_runner(runner);
        assert_eq!(kitten.name(), "kittentts");
        assert_eq!(kitten.default_voice(), Some("Jasper"));
        let mut request = TtsRequest::new("Hello from KittenTTS");
        request.format = "wav".to_owned();
        let result = kitten.synthesize(&request).await.unwrap();
        assert_eq!(result.audio, wav);
        assert_eq!(result.format, "wav");
        assert_eq!(result.provider, "kittentts");
        assert_eq!(result.model, "KittenML/kitten-tts-nano-0.8-int8");
        let call = captured.lock().unwrap().take().expect("runner called");
        assert_eq!(
            call.stdin.as_deref(),
            Some(b"Hello from KittenTTS".as_slice())
        );
        assert_eq!(call.timeout, Duration::from_secs(120));
        let argv: Vec<String> = call
            .args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        for expected in [
            "kittentts",
            "model=KittenML/kitten-tts-nano-0.8-int8",
            "voice=Jasper",
            "speed=1.0",
            "clean_text=true",
        ] {
            assert!(argv.iter().any(|arg| arg == expected), "{argv:?}");
        }

        // Only neutts/kittentts bind; NeuTTS also requires both
        // configured references at construction.
        let refused = LocalNeuralTts::new(PathBuf::from("python3"), "festival".into(), vec![]);
        assert!(refused.is_err(), "unknown provider must refuse");
        let refused = LocalNeuralTts::new(
            PathBuf::from("python3"),
            "neutts".into(),
            vec![OsString::from("model=neuphonic/neutts-air-q4-gguf")],
        );
        assert!(refused.is_err(), "missing reference pair must refuse");
    }

    /// Executable `#!/bin/sh` fake child named `name` in `dir` (the
    /// stt_prepare test pattern: probe until a concurrent exec succeeds).
    #[cfg(unix)]
    fn fake_program(dir: &tempfile::TempDir, name: &str, body: &str) -> PathBuf {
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
                    assert!(status.success(), "fake child probe failed");
                    return path;
                }
                Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => panic!("fake child probe: {e}"),
            }
        }
        panic!("fake child stayed busy");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn speech_command_times_out_and_bounds_output() {
        let dir = tempfile::tempdir().unwrap();
        // SAFETY (test): unique marker name, removed below before any
        // other assertion can observe a leak into this process.
        unsafe { std::env::set_var("HERMES_S16_SECRET_MARKER", "s16-secret-value") };

        // Sleeping child: the deadline kills it, and the marker secret
        // from the parent environment never reaches the child.
        let sleeper = fake_program(&dir, "fake-sleep", "/usr/bin/env > \"$1\"\nsleep 30");
        let env_dump = dir.path().join("child.env");
        let err = run_speech_command(
            &sleeper,
            &[env_dump.as_os_str().to_owned()],
            Some(b"literal stdin text"),
            dir.path(),
            Duration::from_secs(3),
            &[],
        )
        .await
        .unwrap_err();
        let dumped = std::fs::read_to_string(&env_dump).unwrap_or_default();
        // SAFETY (test): counterpart of the set_var above.
        unsafe { std::env::remove_var("HERMES_S16_SECRET_MARKER") };
        assert!(
            matches!(&err, MediaError::SidecarFailed { detail, .. } if detail.contains("timed out")),
            "{err:?}"
        );
        assert!(
            !dumped.contains("HERMES_S16_SECRET_MARKER"),
            "secret name leaked"
        );
        assert!(!dumped.contains("s16-secret-value"), "secret value leaked");
        assert!(!dumped.contains("literal stdin text"));
        assert!(
            dumped.contains("PATH="),
            "system PATH passthrough: {dumped}"
        );
        // Writing child: stdout past the 1 MiB cap is a size error whose
        // message carries no argv content.
        let writer = fake_program(&dir, "fake-writer", "head -c 2097152 /dev/zero");
        let err = run_speech_command(
            &writer,
            &[OsString::from("some-argv-marker")],
            None,
            dir.path(),
            Duration::from_secs(10),
            &[],
        )
        .await
        .unwrap_err();
        let message = err.to_string();
        assert!(
            matches!(&err, MediaError::SidecarFailed { detail, .. } if detail.contains("stdout exceeded")),
            "{err:?}"
        );
        assert!(!message.contains("some-argv-marker"), "{message}");
    }

    /// Minimal Ogg page whose first packet is an OpusHead packet.
    fn ogg_opus_fixture() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"OggS");
        bytes.push(0);
        bytes.push(2);
        bytes.extend_from_slice(&[0u8; 8]);
        bytes.extend_from_slice(&[0u8; 4]);
        bytes.extend_from_slice(&[0u8; 4]);
        bytes.extend_from_slice(&[0u8; 4]);
        bytes.push(1);
        bytes.push(8);
        bytes.extend_from_slice(b"OpusHead");
        bytes
    }

    /// Fake runner for command TTS: records the call and the staged
    /// input file's contents, then writes the fixture to the path
    /// following `--output`.
    struct CommandFakeRunner {
        captured: Arc<Mutex<Option<CapturedCall>>>,
        input_text: Arc<Mutex<Option<String>>>,
        fixture: Vec<u8>,
    }

    #[async_trait::async_trait]
    impl SpeechCommandRunner for CommandFakeRunner {
        async fn run(
            &self,
            program: &Path,
            args: &[OsString],
            stdin: Option<&[u8]>,
            cwd: &Path,
            _timeout: Duration,
            env: &[(OsString, OsString)],
        ) -> Result<SpeechCommandOutcome> {
            let argv: Vec<String> = args
                .iter()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            if let Some(position) = argv.iter().position(|arg| arg == "--output") {
                let input = Path::new(&argv[position - 1]);
                *self.input_text.lock().unwrap() =
                    Some(std::fs::read_to_string(input).unwrap_or_default());
                std::fs::write(Path::new(&argv[position + 1]), &self.fixture).unwrap();
            }
            *self.captured.lock().unwrap() = Some(CapturedCall {
                program: program.to_path_buf(),
                args: args.to_vec(),
                stdin: stdin.map(<[u8]>::to_vec),
                cwd: cwd.to_path_buf(),
                cwd_is_dir: cwd.is_dir(),
                timeout: _timeout,
                env: env.to_vec(),
            });
            Ok(SpeechCommandOutcome {
                stdout: Vec::new(),
                success: true,
                exit_code: Some(0),
            })
        }
    }

    #[tokio::test]
    async fn command_tts_uses_owned_paths_and_declared_format() {
        let fixture = ogg_opus_fixture();
        let runner = Arc::new(CommandFakeRunner {
            captured: Arc::new(Mutex::new(None)),
            input_text: Arc::new(Mutex::new(None)),
            fixture: fixture.clone(),
        });
        let captured = runner.captured.clone();
        let input_text = runner.input_text.clone();
        // A user-chosen output location must never be written: every
        // path the command sees lives in the private staging dir.
        let user_dir = tempfile::tempdir().unwrap();
        let user_output = user_dir.path().join("user-output.ogg");

        let options = CommandTtsOptions {
            format: "ogg".to_owned(),
            timeout: Duration::from_secs(30),
            voice: "v1".to_owned(),
            model: "m1".to_owned(),
            speed: Some(1.25),
            env: vec![(OsString::from("CMD_TOKEN"), OsString::from("x"))],
        };
        let tts = CommandTts::new(
            "my-tts".to_owned(),
            vec![
                "fake-tts-{text_path}".to_owned(),
                "--in".to_owned(),
                "{text_path}".to_owned(),
                "--also".to_owned(),
                "{input_path}".to_owned(),
                "--output".to_owned(),
                "{output_path}".to_owned(),
                "--format".to_owned(),
                "{format}".to_owned(),
                "--voice".to_owned(),
                "{voice}".to_owned(),
                "--model".to_owned(),
                "{model}".to_owned(),
                "--speed".to_owned(),
                "{speed}".to_owned(),
                "--literal".to_owned(),
                "{{text_path}}".to_owned(),
            ],
            options,
        )
        .unwrap()
        .with_runner(runner);

        let mut req = TtsRequest::new("spoken text");
        req.format = "ogg".to_owned();
        let result = tts.synthesize(&req).await.unwrap();
        assert_eq!(result.audio, fixture);
        assert_eq!(result.format, "ogg");
        assert_eq!(result.provider, "my-tts");

        let call = captured.lock().unwrap().take().expect("runner called");
        // No substitution in the program element.
        assert_eq!(call.program, PathBuf::from("fake-tts-{text_path}"));
        assert!(call.stdin.is_none(), "text travels in the staged file");
        let argv: Vec<String> = call
            .args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let owned_input = call.cwd.join("input.txt");
        let owned_output = call.cwd.join("output.ogg");
        assert!(owned_input.is_absolute() && owned_output.is_absolute());
        assert!(call.cwd_is_dir);
        assert_ne!(owned_output, user_output);
        assert!(!user_output.exists(), "user output path must stay unused");
        let owned_input_s = owned_input.to_string_lossy().into_owned();
        let owned_output_s = owned_output.to_string_lossy().into_owned();
        let want_argv = vec![
            "--in",
            owned_input_s.as_str(),
            "--also",
            owned_input_s.as_str(),
            "--output",
            owned_output_s.as_str(),
            "--format",
            "ogg",
            "--voice",
            "v1",
            "--model",
            "m1",
            "--speed",
            "+25%",
            "--literal",
            "{text_path}",
        ];
        let got_argv: Vec<&str> = argv.iter().map(String::as_str).collect();
        assert_eq!(got_argv, want_argv);
        assert_eq!(
            input_text.lock().unwrap().as_deref(),
            Some("spoken text"),
            "staged input.txt holds the request text"
        );
        assert_eq!(
            call.env,
            vec![(OsString::from("CMD_TOKEN"), OsString::from("x"))]
        );

        // Unknown placeholders are refused at construction.
        let err = match CommandTts::new(
            "my-tts".to_owned(),
            vec!["prog".to_owned(), "--x".to_owned(), "{bogus}".to_owned()],
            CommandTtsOptions::default(),
        ) {
            Ok(_) => panic!("expected construction refusal for unknown placeholder"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("bogus"), "{err}");
    }

    /// Staged input captured by the command STT fake runner.
    type SeenSttInput = Arc<Mutex<Option<(PathBuf, Vec<u8>)>>>;

    /// Fake runner for command STT: records every call, optionally writes
    /// fixture bytes to the path following `--output`, and captures the
    /// staged input file named after `--input`.
    struct CommandSttFakeRunner {
        calls: Arc<Mutex<Vec<CapturedCall>>>,
        input_seen: SeenSttInput,
        file_content: Option<Vec<u8>>,
        stdout: Vec<u8>,
        success: bool,
        exit_code: Option<i32>,
    }

    impl CommandSttFakeRunner {
        fn new(file_content: Option<Vec<u8>>, stdout: Vec<u8>) -> Self {
            Self {
                calls: Arc::new(Mutex::new(Vec::new())),
                input_seen: Arc::new(Mutex::new(None)),
                file_content,
                stdout,
                success: true,
                exit_code: Some(0),
            }
        }
    }

    #[async_trait::async_trait]
    impl SpeechCommandRunner for CommandSttFakeRunner {
        async fn run(
            &self,
            program: &Path,
            args: &[OsString],
            stdin: Option<&[u8]>,
            cwd: &Path,
            _timeout: Duration,
            env: &[(OsString, OsString)],
        ) -> Result<SpeechCommandOutcome> {
            let argv: Vec<String> = args
                .iter()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            if let Some(position) = argv.iter().position(|arg| arg == "--output")
                && let Some(content) = &self.file_content
            {
                std::fs::write(Path::new(&argv[position + 1]), content).unwrap();
            }
            if let Some(position) = argv.iter().position(|arg| arg == "--input") {
                let input = PathBuf::from(&argv[position + 1]);
                let bytes = std::fs::read(&input).unwrap_or_default();
                *self.input_seen.lock().unwrap() = Some((input, bytes));
            }
            self.calls.lock().unwrap().push(CapturedCall {
                program: program.to_path_buf(),
                args: args.to_vec(),
                stdin: stdin.map(<[u8]>::to_vec),
                cwd: cwd.to_path_buf(),
                cwd_is_dir: cwd.is_dir(),
                timeout: _timeout,
                env: env.to_vec(),
            });
            Ok(SpeechCommandOutcome {
                stdout: self.stdout.clone(),
                success: self.success,
                exit_code: self.exit_code,
            })
        }
    }

    fn command_stt_argv() -> Vec<String> {
        vec![
            "fake-stt".to_owned(),
            "--input".to_owned(),
            "{input_path}".to_owned(),
            "--output".to_owned(),
            "{output_path}".to_owned(),
            "--outdir".to_owned(),
            "{output_dir}".to_owned(),
            "--format".to_owned(),
            "{format}".to_owned(),
            "--lang".to_owned(),
            "{language}".to_owned(),
            "--model".to_owned(),
            "{model}".to_owned(),
            "--literal".to_owned(),
            "{{language}}".to_owned(),
        ]
    }

    #[tokio::test]
    async fn command_stt_prefers_file_then_stdout() {
        use crate::ffmpeg::Ffmpeg;
        use crate::stt::{AudioUpload, SttOptions, SttProvider};

        let options = CommandSttOptions {
            format: "txt".to_owned(),
            timeout: Duration::from_secs(30),
            language: "fr".to_owned(),
            normalize: false,
            env: vec![(OsString::from("CMD_TOKEN"), OsString::from("x"))],
        };
        let upload = AudioUpload::new(
            b"fake-audio-bytes".to_vec(),
            "/home/user/secret-memo.ogg",
            "audio/ogg",
        )
        .unwrap();

        // BOM-prefixed file wins over stdout; both are trimmed.
        let mut file_bytes = vec![0xEF, 0xBB, 0xBF];
        file_bytes.extend_from_slice(b"  hello from file  \n");
        let runner = Arc::new(CommandSttFakeRunner::new(
            Some(file_bytes),
            b" stdout loser ".to_vec(),
        ));
        let calls = runner.calls.clone();
        let input_seen = runner.input_seen.clone();
        let stt = CommandStt::new(
            "my-stt".to_owned(),
            command_stt_argv(),
            options.clone(),
            Ffmpeg::default(),
        )
        .unwrap()
        .with_runner(runner);
        let opts = SttOptions {
            model: Some("whisper-x".to_owned()),
            language: Some("es".to_owned()),
            prompt: Some("SECRET-PROMPT".to_owned()),
        };
        let transcript = stt.transcribe(&upload, &opts).await.unwrap();
        assert_eq!(transcript.text, "hello from file");
        assert_eq!(transcript.provider, "my-stt");
        assert_eq!(transcript.language.as_deref(), Some("es"), "override wins");
        assert_eq!(transcript.model, "whisper-x");

        // Clone the call out and drop the guard before any later await.
        let call = {
            let recorded = calls.lock().unwrap();
            assert_eq!(recorded.len(), 1);
            let first = &recorded[0];
            CapturedCall {
                program: first.program.clone(),
                args: first.args.clone(),
                stdin: first.stdin.clone(),
                cwd: first.cwd.clone(),
                cwd_is_dir: first.cwd_is_dir,
                timeout: first.timeout,
                env: first.env.clone(),
            }
        };
        assert_eq!(call.program, PathBuf::from("fake-stt"));
        assert!(call.stdin.is_none());
        assert!(call.cwd_is_dir);
        let argv: Vec<String> = call
            .args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let owned_input = call.cwd.join("input.ogg");
        let owned_output = call.cwd.join("output.txt");
        let want_argv = vec![
            "--input".to_owned(),
            owned_input.to_string_lossy().into_owned(),
            "--output".to_owned(),
            owned_output.to_string_lossy().into_owned(),
            "--outdir".to_owned(),
            call.cwd.to_string_lossy().into_owned(),
            "--format".to_owned(),
            "txt".to_owned(),
            "--lang".to_owned(),
            "es".to_owned(),
            "--model".to_owned(),
            "whisper-x".to_owned(),
            "--literal".to_owned(),
            "{language}".to_owned(),
        ];
        assert_eq!(argv, want_argv);
        // No raw user path, media filename or prompt reaches argv.
        assert!(
            !argv
                .iter()
                .any(|a| a.contains("/home/user") || a.contains("secret-memo")),
            "{argv:?}"
        );
        assert!(
            !argv.iter().any(|a| a.contains("SECRET-PROMPT")),
            "prompt must never be injected: {argv:?}"
        );
        assert_eq!(
            call.env,
            vec![(OsString::from("CMD_TOKEN"), OsString::from("x"))]
        );
        let (seen_path, seen_bytes) = input_seen.lock().unwrap().take().expect("input seen");
        assert_eq!(seen_path, owned_input);
        assert!(seen_path.is_absolute());
        assert_eq!(seen_bytes, b"fake-audio-bytes");

        // Blank file falls back to trimmed stdout; configured language applies.
        let runner = Arc::new(CommandSttFakeRunner::new(
            Some(b"  \n\t ".to_vec()),
            b"  spoken words  ".to_vec(),
        ));
        let stt = CommandStt::new(
            "my-stt".to_owned(),
            command_stt_argv(),
            options.clone(),
            Ffmpeg::default(),
        )
        .unwrap()
        .with_runner(runner);
        let transcript = stt
            .transcribe(&upload, &SttOptions::default())
            .await
            .unwrap();
        assert_eq!(transcript.text, "spoken words");
        assert_eq!(transcript.language.as_deref(), Some("fr"));

        // Missing file and blank stdout are an error naming the provider.
        let runner = Arc::new(CommandSttFakeRunner::new(None, b"   ".to_vec()));
        let stt = CommandStt::new(
            "my-stt".to_owned(),
            command_stt_argv(),
            options,
            Ffmpeg::default(),
        )
        .unwrap()
        .with_runner(runner);
        let err = stt
            .transcribe(&upload, &SttOptions::default())
            .await
            .unwrap_err();
        let message = err.to_string();
        assert!(message.contains("my-stt"), "{message}");
    }

    #[tokio::test]
    async fn command_stt_normalize_failure_stops_before_command() {
        use crate::ffmpeg::Ffmpeg;
        use crate::stt::{AudioUpload, SttOptions, SttProvider};

        let runner = Arc::new(CommandSttFakeRunner::new(
            Some(b"never".to_vec()),
            Vec::new(),
        ));
        let calls = runner.calls.clone();
        let missing = Ffmpeg {
            ffmpeg_bin: PathBuf::from("ffmpeg-definitely-missing-xyz"),
            ffprobe_bin: PathBuf::from("ffprobe-definitely-missing-xyz"),
            timeout: Duration::from_secs(300),
        };
        let options = CommandSttOptions {
            normalize: true,
            ..CommandSttOptions::default()
        };
        let stt = CommandStt::new(
            "my-stt".to_owned(),
            vec![
                "fake-stt".to_owned(),
                "--input".to_owned(),
                "{input_path}".to_owned(),
                "--output".to_owned(),
                "{output_path}".to_owned(),
            ],
            options,
            missing,
        )
        .unwrap()
        .with_runner(runner);
        let upload = AudioUpload::new(b"fake-wav-bytes".to_vec(), "memo.wav", "audio/wav").unwrap();
        let err = stt
            .transcribe(&upload, &SttOptions::default())
            .await
            .unwrap_err();
        let message = err.to_string();
        assert!(message.contains("normalization"), "{message}");
        assert!(message.contains("my-stt"), "{message}");
        assert!(
            calls.lock().unwrap().is_empty(),
            "the command must never run after a normalization failure"
        );
    }
}
