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

use crate::error::{MediaError, Result};
use crate::ffmpeg::validate_argv_path;
use crate::tts::{TtsProvider, TtsRequest, TtsResult, clamp_speed, normalize_format};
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
            _timeout: Duration,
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
}
