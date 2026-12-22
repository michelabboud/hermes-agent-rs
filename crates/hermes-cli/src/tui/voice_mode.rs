//! Terminal voice capture worker (plan 07 S20a): one blocking device
//! thread owns the microphone for exactly one take, feeds the S19
//! push-to-talk recorder, and hands accepted audio to STT off the UI
//! loop. Every event carries the capture generation so the UI (S20)
//! can drop stale results after disable or session switch. The
//! device is closed before transcription starts and before the
//! release event; a new arm always waits for the previous release,
//! so two owners never hold the microphone at once. Ports the Python
//! `CLIVoiceMixin` recording lifetime (`_voice_start_recording`,
//! `_voice_stop_and_transcribe`, `_disable_voice_mode`) onto the Rust
//! seams; the Python files were absent in this checkout, so the port
//! follows the plan text and the existing Rust wake-listener shape.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::thread::JoinHandle;
use std::time::Duration;

use hermes_agent::turn_factory::ProfileSecrets;
use hermes_voice::VadConfig;
use hermes_voice::recording::{CaptureResult, PttRecorder};
use hermes_voice::source::AudioSource;
use hermes_voice::stats::{FRAME_SAMPLES, SAMPLE_RATE};

/// Exact refusal shown when this build has no voice backend (feature
/// `voice` absent). Static on purpose: the terminal must never imply
/// a microphone or a provider was contacted.
pub(super) const UNAVAILABLE_MESSAGE: &str =
    "Voice is unavailable in this build. Rebuild with the voice feature.";

/// Bounded event channel capacity; one take emits at most four
/// events, so this absorbs a burst while the UI is mid-turn.
const CHANNEL_CAPACITY: usize = 16;
/// Pause between empty polls from a live device (flags are still
/// checked every iteration, so cancel stays prompt).
const POLL_PAUSE: Duration = Duration::from_millis(10);
/// Message a cancelled transcription reports (never emitted as a
/// `VoiceEvent::Error` once the generation has moved on).
const CANCELLED_MESSAGE: &str = "voice capture cancelled before transcription";

/// Generation-tagged capture lifecycle events for the UI loop.
/// Every variant carries the generation that produced it; anything
/// whose generation is no longer [`TuiVoice::current_generation`]
/// is stale and must be dropped by the consumer (S20).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum VoiceEvent {
    /// Device opened and recording started.
    Recording(u64),
    /// Take accepted, device closed, transcription running.
    Processing(u64),
    /// One nonempty transcript for the generation (emitted once).
    Transcript(u64, String),
    /// Take ended with no confirmed speech (or an empty result).
    NoSpeech(u64),
    /// Capture or transcription failed; the message names the cause.
    Error(u64, String),
    /// Device released; the worker thread is about to exit. Sent
    /// after the device closes, never before.
    Released(u64),
}

/// Active-profile inputs for STT resolution (plan 07 S09d/S18b):
/// the profile home plus its current config and secrets snapshot.
/// Cloned into the worker per take; secrets never enter logs,
/// globals, or the process environment from here.
#[derive(Clone)]
pub(super) struct SttContext {
    pub(super) home: PathBuf,
    pub(super) config: serde_json::Value,
    pub(super) secrets: ProfileSecrets,
}

/// Opens one capture source on the worker thread. The production
/// factory opens the cpal device (feature `voice`); tests inject
/// scripted fakes so the default build needs no hardware.
pub(super) type SourceFactory =
    Arc<dyn Fn() -> Result<Box<dyn AudioSource + Send>, String> + Send + Sync>;

/// Transcription seam for accepted takes. Implementations run off
/// the UI loop on the capture worker thread, stage nothing global,
/// and must refuse to upload once `cancelled` is set.
pub(super) trait VoiceSttDriver: Send + Sync {
    /// Probe whether voice can be enabled for this profile: in
    /// feature builds this resolves an STT engine for the current
    /// config and secrets without transcribing anything.
    fn probe(&self, ctx: &SttContext) -> Result<(), String>;
    /// Transcribe one privately staged WAV take. `wav_path` is the
    /// staged file (already written, 0600); `prompt` is an explicit
    /// speaking-prompt override applied only when configured.
    fn transcribe_take(
        &self,
        ctx: Option<&SttContext>,
        wav_path: &Path,
        wav: &[u8],
        prompt: Option<&str>,
        cancelled: &AtomicBool,
    ) -> Result<String, String>;
}

/// Production STT driver: resolves via S09d `resolve_stt` (which
/// prefers a ready S18b local engine on implicit selection) with
/// the active profile config and secrets, then uploads the staged
/// take. Runs on its own current-thread runtime inside the worker
/// thread and abandons the provider future when cancelled.
struct ProductionSttDriver;

fn production_factory() -> SourceFactory {
    #[cfg(feature = "voice")]
    {
        Arc::new(|| {
            hermes_voice::CpalSource::open(FRAME_SAMPLES)
                .map(|source| Box::new(source) as Box<dyn AudioSource + Send>)
                .map_err(|e| e.to_string())
        })
    }
    #[cfg(not(feature = "voice"))]
    {
        Arc::new(|| Err(UNAVAILABLE_MESSAGE.to_owned()))
    }
}

fn block_on_stt<F>(future: F) -> Result<F::Output, String>
where
    F: std::future::Future,
{
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("voice transcription runtime unavailable: {e}"))?;
    Ok(runtime.block_on(future))
}

impl VoiceSttDriver for ProductionSttDriver {
    fn probe(&self, ctx: &SttContext) -> Result<(), String> {
        #[cfg(not(feature = "voice"))]
        {
            let _ = ctx;
            Err(UNAVAILABLE_MESSAGE.to_owned())
        }
        #[cfg(feature = "voice")]
        {
            if let Some(_ready) = hermes_agent::turn_factory::speech::resolve_local_stt(
                &ctx.home,
                &ctx.config,
                Some(&ctx.secrets),
            )? {
                return Ok(());
            }
            let transport: Arc<dyn hermes_media::HttpTransport> =
                Arc::new(hermes_media::ReqwestTransport::new());
            block_on_stt(hermes_agent::turn_factory::speech::resolve_stt(
                &ctx.home,
                &ctx.config,
                Some(&ctx.secrets),
                transport,
            ))
            .map(|_| ())
            .map_err(|e| e.to_string())
        }
    }

    fn transcribe_take(
        &self,
        ctx: Option<&SttContext>,
        _wav_path: &Path,
        wav: &[u8],
        prompt: Option<&str>,
        cancelled: &AtomicBool,
    ) -> Result<String, String> {
        #[cfg(not(feature = "voice"))]
        {
            let _ = (ctx, wav, prompt, cancelled);
            Err(UNAVAILABLE_MESSAGE.to_owned())
        }
        #[cfg(feature = "voice")]
        {
            let Some(ctx) = ctx else {
                return Err(
                    "voice STT profile is not configured; enable voice with the active profile first"
                        .to_owned(),
                );
            };
            if cancelled.load(Ordering::SeqCst) {
                return Err(CANCELLED_MESSAGE.to_owned());
            }
            let prompt_override = prompt
                .map(str::trim)
                .filter(|p| !p.is_empty())
                .map(str::to_owned);
            let ctx = ctx.clone();
            let wav = wav.to_vec();
            block_on_stt(async move {
                let transport: Arc<dyn hermes_media::HttpTransport> =
                    Arc::new(hermes_media::ReqwestTransport::new());
                let resolved = hermes_agent::turn_factory::speech::resolve_stt(
                    &ctx.home,
                    &ctx.config,
                    Some(&ctx.secrets),
                    transport,
                )
                .await?;
                let mut options = resolved.options.clone();
                if let Some(prompt) = prompt_override {
                    options.prompt = Some(prompt);
                }
                let upload = hermes_media::AudioUpload::new(wav, "take.wav", "audio/wav")
                    .map_err(|e| e.to_string())?;
                let call = resolved.provider.transcribe(&upload, &options);
                tokio::pin!(call);
                loop {
                    tokio::select! {
                        result = &mut call => {
                            return result.map(|t| t.text.trim().to_owned()).map_err(|e| e.to_string());
                        }
                        () = tokio::time::sleep(Duration::from_millis(50)) => {
                            if cancelled.load(Ordering::SeqCst) {
                                return Err(CANCELLED_MESSAGE.to_owned());
                            }
                        }
                    }
                }
            })
        }
    }
}

/// One in-flight capture owned by [`TuiVoice`].
struct ActiveCapture {
    finish: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

/// Terminal voice state (S20a seam for S20 UI arbitration).
///
/// Owns the enabled/TTS flags, the generation counter, the single
/// active capture (stop + cancel flags and its device thread), and
/// the bounded event channel. Exclusive lifetime: `start_capture`
/// and `cancel` both wait for the previous worker's release before
/// returning, so the microphone never has two owners. Not wired
/// into the run loop yet; S20 consumes `event_receiver` and applies
/// the enabled/TTS policy.
pub(super) struct TuiVoice {
    enabled: bool,
    tts_enabled: bool,
    generation: u64,
    factory: SourceFactory,
    driver: Arc<dyn VoiceSttDriver>,
    vad_config: VadConfig,
    stt_context: Option<SttContext>,
    staging_dir: PathBuf,
    prompt_override: Option<String>,
    tx: SyncSender<VoiceEvent>,
    rx: Receiver<VoiceEvent>,
    active: Option<ActiveCapture>,
}

impl TuiVoice {
    /// Production voice: cpal device factory and the resolving STT
    /// driver when feature `voice` is on; without it every capture
    /// and probe refuses with [`UNAVAILABLE_MESSAGE`].
    pub(super) fn new() -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel(CHANNEL_CAPACITY);
        TuiVoice {
            enabled: false,
            tts_enabled: false,
            generation: 0,
            factory: production_factory(),
            driver: Arc::new(ProductionSttDriver),
            vad_config: VadConfig::default(),
            stt_context: None,
            staging_dir: default_staging_dir(),
            prompt_override: None,
            tx,
            rx,
            active: None,
        }
    }

    /// Injected-seam constructor for tests (and S20b fakes): the
    /// source factory and STT driver replace all hardware/provider
    /// I/O. Takes are staged privately under `staging_dir`.
    pub(super) fn with_seams(
        factory: SourceFactory,
        driver: Arc<dyn VoiceSttDriver>,
        vad_config: VadConfig,
        staging_dir: PathBuf,
    ) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel(CHANNEL_CAPACITY);
        TuiVoice {
            enabled: false,
            tts_enabled: false,
            generation: 0,
            factory,
            driver,
            vad_config,
            stt_context: None,
            staging_dir,
            prompt_override: None,
            tx,
            rx,
            active: None,
        }
    }

    /// Current generation. Events tagged with any other generation
    /// are stale and must be ignored by the consumer.
    pub(super) fn current_generation(&self) -> u64 {
        self.generation
    }

    pub(super) fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub(super) fn is_tts_enabled(&self) -> bool {
        self.tts_enabled
    }

    /// TTS only exists inside enabled voice mode (S20 policy); a
    /// request while disabled clears rather than sets the flag.
    pub(super) fn set_tts_enabled(&mut self, on: bool) {
        self.tts_enabled = on && self.enabled;
    }

    pub(super) fn is_capturing(&self) -> bool {
        self.active.is_some()
    }

    /// Event receiver for the UI loop (S20 bridges this into its
    /// select loop). Events arrive in worker order per generation.
    pub(super) fn event_receiver(&self) -> &Receiver<VoiceEvent> {
        &self.rx
    }

    /// Non-blocking poll for one event, for loops that already poll.
    pub(super) fn try_poll_event(&self) -> Option<VoiceEvent> {
        self.rx.try_recv().ok()
    }

    /// Optional speaking-prompt override, applied to transcription
    /// only when Some (non-blank). `None` leaves the resolver's
    /// configured prompt (or lack of one) untouched.
    pub(super) fn set_prompt_override(&mut self, prompt: Option<String>) {
        self.prompt_override = prompt
            .map(|p| p.trim().to_owned())
            .filter(|p| !p.is_empty());
    }

    /// Store the active-profile STT inputs and derive the recorder
    /// VAD from the `voice` config section (invalid values keep
    /// defaults). Takes are staged under `<home>/cache/voice-takes`.
    pub(super) fn configure(
        &mut self,
        home: PathBuf,
        config: serde_json::Value,
        secrets: ProfileSecrets,
    ) {
        self.vad_config = vad_config_from_config(&config);
        self.staging_dir = home.join("cache").join("voice-takes");
        self.stt_context = Some(SttContext {
            home,
            config,
            secrets,
        });
    }

    /// Probe the configured profile and set the enabled flag on
    /// success. Without feature `voice` this always refuses with
    /// [`UNAVAILABLE_MESSAGE`] and changes nothing.
    pub(super) fn enable(
        &mut self,
        home: PathBuf,
        config: serde_json::Value,
        secrets: ProfileSecrets,
    ) -> Result<(), String> {
        self.configure(home, config, secrets);
        match self.probe() {
            Ok(()) => {
                self.enabled = true;
                Ok(())
            }
            Err(e) => {
                self.enabled = false;
                Err(e)
            }
        }
    }

    /// Probe the stored profile without changing flags.
    pub(super) fn probe(&self) -> Result<(), String> {
        #[cfg(not(feature = "voice"))]
        {
            Err(UNAVAILABLE_MESSAGE.to_owned())
        }
        #[cfg(feature = "voice")]
        {
            match &self.stt_context {
                Some(ctx) => self.driver.probe(ctx),
                None => Err(
                    "voice STT profile is not configured; enable voice with the active profile first"
                        .to_owned(),
                ),
            }
        }
    }

    /// Turn voice off: clears both flags, invalidates the
    /// generation, and waits for any active capture to release the
    /// device before returning.
    pub(super) fn disable(&mut self) {
        self.enabled = false;
        self.tts_enabled = false;
        self.cancel();
    }

    /// Start one take on a new device thread and return its
    /// generation. If a capture is active it is cancelled and its
    /// release awaited first (exclusive lifetime). Device-open and
    /// transcription failures arrive as events, not here.
    pub(super) fn start_capture(&mut self) -> Result<u64, String> {
        if self.active.is_some() {
            self.cancel();
        }
        self.generation = self.generation.wrapping_add(1);
        let generation = self.generation;
        let finish = Arc::new(AtomicBool::new(false));
        let cancel = Arc::new(AtomicBool::new(false));
        let worker = CaptureWorker {
            generation,
            factory: Arc::clone(&self.factory),
            driver: Arc::clone(&self.driver),
            stt_context: self.stt_context.clone(),
            vad_config: self.vad_config.clone(),
            staging_dir: self.staging_dir.clone(),
            prompt_override: self.prompt_override.clone(),
            finish: Arc::clone(&finish),
            cancel: Arc::clone(&cancel),
            tx: self.tx.clone(),
        };
        let handle = std::thread::Builder::new()
            .name("hermes-voice-capture".to_string())
            .spawn(move || worker.run())
            .map_err(|e| format!("cannot start voice capture thread: {e}"))?;
        self.active = Some(ActiveCapture {
            finish,
            cancel,
            handle: Some(handle),
        });
        Ok(generation)
    }

    /// Graceful stop: the worker finishes the take (recorder
    /// finalize, device close, then transcription). No-op when idle.
    pub(super) fn finish_capture(&mut self) {
        if let Some(active) = &self.active {
            active.finish.store(true, Ordering::SeqCst);
        }
    }

    /// Cancel now: the generation invalidates immediately, the
    /// worker is signalled, and this waits for its release so the
    /// device is provably free before any rearm. Late results from
    /// the cancelled generation are dropped by the worker itself
    /// and filtered again by generation in the consumer.
    pub(super) fn cancel(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.stop_active();
    }

    /// Signal and join the active worker, if any. The join result
    /// is discarded because there is no channel to report a worker
    /// panic through here; the worker itself cannot block forever
    /// on cancel (flags are checked per frame and per empty poll,
    /// and the production driver races its provider against the
    /// cancel flag).
    fn stop_active(&mut self) {
        if let Some(mut active) = self.active.take() {
            active.cancel.store(true, Ordering::SeqCst);
            if let Some(handle) = active.handle.take() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for TuiVoice {
    /// A dropped voice state never leaks its device thread: signal
    /// cancel and join before the fields (and channel) go away.
    fn drop(&mut self) {
        self.stop_active();
    }
}

fn default_staging_dir() -> PathBuf {
    std::env::temp_dir().join("hermes-voice-takes")
}

/// Recorder VAD from the merged profile `voice` section: positive
/// finite numbers win, anything else keeps the S19 defaults
/// (threshold 200, silence 3 s, cap 120 s).
fn vad_config_from_config(config: &serde_json::Value) -> VadConfig {
    let mut vad = VadConfig::default();
    let Some(voice) = config.get("voice").and_then(serde_json::Value::as_object) else {
        return vad;
    };
    let number = |key: &str| -> Option<f64> {
        voice
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .and_then(|(_, v)| v.as_f64())
            .filter(|n| n.is_finite() && *n > 0.0)
    };
    if let Some(threshold) = number("silence_threshold") {
        vad.silence_rms_threshold = threshold;
    }
    if let Some(seconds) = number("silence_duration") {
        vad.silence_stop_ms = u32::try_from((seconds * 1000.0).round() as i64)
            .unwrap_or(u32::MAX)
            .max(1);
    }
    if let Some(seconds) = number("max_recording_seconds") {
        vad.max_recording_ms = u32::try_from((seconds * 1000.0).round() as i64)
            .unwrap_or(u32::MAX)
            .max(1);
    }
    vad
}

/// Write one encoded take to a private staging file (0600) and
/// return its path. The caller removes the file after transcription.
fn stage_private_take(dir: &Path, generation: u64, wav: &[u8]) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| {
        format!(
            "cannot create voice staging directory {}: {e}",
            dir.display()
        )
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).map_err(|e| {
            format!(
                "cannot secure voice staging directory {}: {e}",
                dir.display()
            )
        })?;
    }
    let path = dir.join(format!("take-{generation}.wav"));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(&path)
        .map_err(|e| format!("cannot stage voice take {}: {e}", path.display()))?;
    use std::io::Write;
    file.write_all(wav)
        .map_err(|e| format!("cannot write voice take {}: {e}", path.display()))?;
    Ok(path)
}

/// Blocking capture worker: owns the device for one take. Runs on
/// its own thread; the source is dropped (device closed) before
/// transcription and before the release event.
struct CaptureWorker {
    generation: u64,
    factory: SourceFactory,
    driver: Arc<dyn VoiceSttDriver>,
    stt_context: Option<SttContext>,
    vad_config: VadConfig,
    staging_dir: PathBuf,
    prompt_override: Option<String>,
    finish: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    tx: SyncSender<VoiceEvent>,
}

impl CaptureWorker {
    fn send(&self, event: VoiceEvent) -> bool {
        // Bounded channel: retry briefly on full so a momentarily
        // busy UI loop never loses the release event, but never
        // block the device thread indefinitely.
        for _ in 0..200 {
            match self.tx.try_send(event.clone()) {
                Ok(()) => return true,
                Err(TrySendError::Full(_)) => std::thread::sleep(Duration::from_millis(5)),
                Err(TrySendError::Disconnected(_)) => return false,
            }
        }
        false
    }

    fn run(self) {
        let generation = self.generation;
        let mut source = match (self.factory)() {
            Ok(source) => source,
            Err(e) => {
                self.send(VoiceEvent::Error(generation, e));
                self.send(VoiceEvent::Released(generation));
                return;
            }
        };
        if !self.send(VoiceEvent::Recording(generation)) {
            return; // receiver gone; dropping the source closes the device
        }
        let rate = source.sample_rate();
        let mut recorder = PttRecorder::new(self.vad_config.clone());
        let mut pending: Vec<i16> = Vec::new();
        let mut outcome: Option<CaptureResult> = None;
        let mut failure: Option<String> = None;
        let mut cancelled = false;
        'capture: loop {
            if self.cancel.load(Ordering::SeqCst) {
                cancelled = true;
                break;
            }
            if self.finish.load(Ordering::SeqCst) {
                break;
            }
            let Some(frame) = source.next_frame() else {
                break; // scripted source exhausted: finalize below
            };
            if frame.is_empty() {
                // Live device with nothing buffered yet: flags were
                // checked above and are rechecked next iteration.
                std::thread::sleep(POLL_PAUSE);
                continue;
            }
            if self.cancel.load(Ordering::SeqCst) {
                cancelled = true;
                break;
            }
            let canonical = if rate == 0 || rate == SAMPLE_RATE {
                frame
            } else {
                match hermes_media::audio::resample_linear_i16(&frame, rate, SAMPLE_RATE) {
                    Ok(resampled) => resampled,
                    Err(e) => {
                        failure = Some(format!("voice capture resample failed: {e}"));
                        break;
                    }
                }
            };
            pending.extend_from_slice(&canonical);
            while pending.len() >= FRAME_SAMPLES {
                if self.cancel.load(Ordering::SeqCst) {
                    cancelled = true;
                    break 'capture;
                }
                let chunk: Vec<i16> = pending.drain(..FRAME_SAMPLES).collect();
                if let Some(result) = recorder.feed(&chunk) {
                    outcome = Some(result);
                    break 'capture;
                }
            }
            if self.finish.load(Ordering::SeqCst) {
                break;
            }
        }
        if !cancelled && failure.is_none() && outcome.is_none() {
            if !pending.is_empty() {
                let tail = std::mem::take(&mut pending);
                outcome = recorder.feed(&tail);
            }
            if outcome.is_none() {
                outcome = recorder.finish();
            }
        }
        // Exclusive lifetime: the device closes here, before any
        // transcription work and before the release event.
        drop(source);
        if cancelled || self.cancel.load(Ordering::SeqCst) {
            self.send(VoiceEvent::Released(generation));
            return;
        }
        if let Some(message) = failure {
            self.send(VoiceEvent::Error(generation, message));
            self.send(VoiceEvent::Released(generation));
            return;
        }
        match outcome {
            None | Some(CaptureResult::NoSpeech) => {
                self.send(VoiceEvent::NoSpeech(generation));
                self.send(VoiceEvent::Released(generation));
            }
            Some(CaptureResult::Audio(pcm)) => {
                self.send(VoiceEvent::Processing(generation));
                if self.cancel.load(Ordering::SeqCst) {
                    self.send(VoiceEvent::Released(generation));
                    return;
                }
                let wav = match hermes_media::speech_wav::encode_mono_wav(&pcm, SAMPLE_RATE) {
                    Ok(wav) => wav,
                    Err(e) => {
                        self.send(VoiceEvent::Error(
                            generation,
                            format!("voice capture encoding failed: {e}"),
                        ));
                        self.send(VoiceEvent::Released(generation));
                        return;
                    }
                };
                let staged = match stage_private_take(&self.staging_dir, generation, &wav) {
                    Ok(path) => path,
                    Err(e) => {
                        self.send(VoiceEvent::Error(generation, e));
                        self.send(VoiceEvent::Released(generation));
                        return;
                    }
                };
                let result = self.driver.transcribe_take(
                    self.stt_context.as_ref(),
                    &staged,
                    &wav,
                    self.prompt_override.as_deref(),
                    &self.cancel,
                );
                if let Err(e) = std::fs::remove_file(&staged) {
                    eprintln!(
                        "warning: cannot remove staged voice take {}: {e}",
                        staged.display()
                    );
                }
                // Generation invalidated while the provider ran:
                // the late result is dropped, never emitted.
                if self.cancel.load(Ordering::SeqCst) {
                    self.send(VoiceEvent::Released(generation));
                    return;
                }
                match result {
                    Ok(text) => {
                        let text = text.trim().to_owned();
                        if text.is_empty() {
                            self.send(VoiceEvent::NoSpeech(generation));
                        } else {
                            self.send(VoiceEvent::Transcript(generation, text));
                        }
                    }
                    Err(e) => {
                        self.send(VoiceEvent::Error(generation, e));
                    }
                }
                self.send(VoiceEvent::Released(generation));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_voice::FakeSource;
    use std::collections::VecDeque;
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};

    /// Shared bookkeeping for scripted sources: how many are open,
    /// the peak concurrent count, and how many were dropped (closed).
    #[derive(Default)]
    struct Shared {
        live: AtomicUsize,
        peak: AtomicUsize,
        closed: AtomicUsize,
        fed: AtomicUsize,
        script: Mutex<VecDeque<Vec<Vec<i16>>>>,
    }

    impl Shared {
        fn with_scripts(scripts: Vec<Vec<Vec<i16>>>) -> Arc<Self> {
            Arc::new(Shared {
                script: Mutex::new(scripts.into()),
                ..Shared::default()
            })
        }
    }

    /// Fake device source whose drop marks the device closed.
    struct TrackedSource {
        inner: FakeSource,
        shared: Arc<Shared>,
    }

    impl AudioSource for TrackedSource {
        fn sample_rate(&self) -> u32 {
            self.inner.sample_rate()
        }
        fn next_frame(&mut self) -> Option<Vec<i16>> {
            let frame = self.inner.next_frame();
            if frame.as_ref().is_some_and(|f| !f.is_empty()) {
                self.shared.fed.fetch_add(1, Ordering::SeqCst);
            }
            frame
        }
    }

    impl Drop for TrackedSource {
        fn drop(&mut self) {
            self.shared.live.fetch_sub(1, Ordering::SeqCst);
            self.shared.closed.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn tracked_factory(shared: Arc<Shared>) -> SourceFactory {
        Arc::new(move || {
            let frames = shared
                .script
                .lock()
                .expect("script lock")
                .pop_front()
                .expect("scripted source");
            let live = shared.live.fetch_add(1, Ordering::SeqCst) + 1;
            shared.peak.fetch_max(live, Ordering::SeqCst);
            Ok(Box::new(TrackedSource {
                inner: FakeSource::new(frames, SAMPLE_RATE),
                shared: Arc::clone(&shared),
            }) as Box<dyn AudioSource + Send>)
        })
    }

    /// STT driver double: counts calls, checks the staged WAV header,
    /// and optionally blocks until the test releases it.
    struct FakeDriver {
        calls: AtomicUsize,
        wav_ok: Mutex<Vec<bool>>,
        text: String,
        gate: Option<Arc<(Mutex<bool>, Condvar)>>,
    }

    impl FakeDriver {
        fn new(text: &str) -> Arc<Self> {
            Arc::new(FakeDriver {
                calls: AtomicUsize::new(0),
                wav_ok: Mutex::new(Vec::new()),
                text: text.to_string(),
                gate: None,
            })
        }

        fn gated(text: &str) -> (Arc<Self>, Arc<(Mutex<bool>, Condvar)>) {
            let gate = Arc::new((Mutex::new(false), Condvar::new()));
            (
                Arc::new(FakeDriver {
                    calls: AtomicUsize::new(0),
                    wav_ok: Mutex::new(Vec::new()),
                    text: text.to_string(),
                    gate: Some(Arc::clone(&gate)),
                }),
                gate,
            )
        }
    }

    impl VoiceSttDriver for FakeDriver {
        fn probe(&self, _ctx: &SttContext) -> Result<(), String> {
            Ok(())
        }

        fn transcribe_take(
            &self,
            _ctx: Option<&SttContext>,
            wav_path: &Path,
            wav: &[u8],
            _prompt: Option<&str>,
            _cancelled: &AtomicBool,
        ) -> Result<String, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let staged = std::fs::read(wav_path).is_ok_and(|bytes| bytes == wav);
            self.wav_ok
                .lock()
                .expect("wav lock")
                .push(staged && wav.starts_with(b"RIFF"));
            if let Some(gate) = &self.gate {
                let (lock, cvar) = &**gate;
                let deadline = Instant::now() + Duration::from_secs(10);
                let mut released = lock.lock().expect("gate lock");
                while !*released {
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    let (guard, _) = cvar
                        .wait_timeout(released, deadline - now)
                        .expect("gate wait");
                    released = guard;
                }
            }
            Ok(self.text.clone())
        }
    }

    fn tone_frames(count: usize) -> Vec<Vec<i16>> {
        (0..count)
            .map(|_| {
                (0..FRAME_SAMPLES)
                    .map(|i| {
                        (8000.0 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 16_000.0).sin())
                            as i16
                    })
                    .collect()
            })
            .collect()
    }

    fn wait_for(voice: &TuiVoice, seen: &mut Vec<VoiceEvent>, pred: impl Fn(&VoiceEvent) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if seen.iter().any(&pred) {
                return;
            }
            match voice
                .event_receiver()
                .recv_timeout(Duration::from_millis(200))
            {
                Ok(event) => seen.push(event),
                Err(_) if Instant::now() >= deadline => {
                    panic!("timed out waiting for event; seen={seen:?}")
                }
                Err(_) => {}
            }
        }
    }

    /// Wait until the worker has consumed `count` frames, so the
    /// recorder has confirmed speech (300 ms) before a forced stop.
    fn wait_fed(shared: &Shared, count: usize) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while shared.fed.load(Ordering::SeqCst) < count {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for fed frames"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn drain_until_released(voice: &TuiVoice, seen: &mut Vec<VoiceEvent>, generation: u64) {
        wait_for(
            voice,
            seen,
            |e| matches!(e, VoiceEvent::Released(g) if *g == generation),
        );
    }

    #[test]
    fn voice_worker_drops_stale_generation_and_stops_source() {
        let shared = Shared::with_scripts(vec![tone_frames(200), tone_frames(200)]);
        let (driver, gate) = FakeDriver::gated("stale words");
        let dir = tempfile::tempdir().expect("tempdir");
        let mut voice = TuiVoice::with_seams(
            tracked_factory(Arc::clone(&shared)),
            Arc::clone(&driver) as Arc<dyn VoiceSttDriver>,
            VadConfig::default(),
            dir.path().to_path_buf(),
        );
        assert_eq!(voice.current_generation(), 0);
        let generation = voice.start_capture().expect("start capture");
        assert_eq!(generation, voice.current_generation());
        let mut seen: Vec<VoiceEvent> = Vec::new();
        wait_for(
            &voice,
            &mut seen,
            |e| matches!(e, VoiceEvent::Recording(g) if *g == generation),
        );
        wait_fed(&shared, 20);
        voice.finish_capture();
        wait_for(
            &voice,
            &mut seen,
            |e| matches!(e, VoiceEvent::Processing(g) if *g == generation),
        );
        // The device is closed before transcription starts.
        assert_eq!(
            shared.live.load(Ordering::SeqCst),
            0,
            "device closed before STT"
        );
        assert!(shared.closed.load(Ordering::SeqCst) >= 1);

        // Disable (cancel) while the worker is inside STT: the
        // generation invalidates immediately even though cancel waits
        // for the worker to unwind.
        let canceller = std::thread::spawn(move || {
            let mut voice = voice;
            voice.cancel();
            voice
        });
        std::thread::sleep(Duration::from_millis(200));
        let (lock, cvar) = &*gate;
        *lock.lock().expect("gate lock") = true;
        cvar.notify_all();
        let mut voice = canceller.join().expect("canceller thread");
        assert!(
            voice.current_generation() > generation,
            "cancel invalidates generation"
        );
        assert_eq!(driver.calls.load(Ordering::SeqCst), 1, "STT started once");
        drain_until_released(&voice, &mut seen, generation);
        assert!(
            !seen
                .iter()
                .any(|e| matches!(e, VoiceEvent::Transcript(g, _) if *g == generation)),
            "stale transcript dropped: {seen:?}"
        );
        assert_eq!(
            shared.live.load(Ordering::SeqCst),
            0,
            "source stopped on cancel"
        );

        // Immediate rearm waits for release: never two owners.
        let gen2 = voice.start_capture().expect("rearm");
        assert!(gen2 > generation);
        wait_for(
            &voice,
            &mut seen,
            |e| matches!(e, VoiceEvent::Recording(g) if *g == gen2),
        );
        assert_eq!(
            shared.peak.load(Ordering::SeqCst),
            1,
            "exclusive device lifetime"
        );
        voice.cancel();
        drain_until_released(&voice, &mut seen, gen2);
        assert_eq!(shared.live.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn voice_worker_transcribes_one_completed_take() {
        let shared = Shared::with_scripts(vec![tone_frames(200), tone_frames(200)]);
        let driver = FakeDriver::new("hello voice");
        let dir = tempfile::tempdir().expect("tempdir");
        let mut voice = TuiVoice::with_seams(
            tracked_factory(Arc::clone(&shared)),
            Arc::clone(&driver) as Arc<dyn VoiceSttDriver>,
            VadConfig::default(),
            dir.path().to_path_buf(),
        );
        let generation = voice.start_capture().expect("start capture");
        let mut seen: Vec<VoiceEvent> = Vec::new();
        wait_for(
            &voice,
            &mut seen,
            |e| matches!(e, VoiceEvent::Recording(g) if *g == generation),
        );
        wait_fed(&shared, 20);
        voice.finish_capture();
        drain_until_released(&voice, &mut seen, generation);
        let transcripts: Vec<&VoiceEvent> = seen
            .iter()
            .filter(|e| matches!(e, VoiceEvent::Transcript(_, _)))
            .collect();
        assert_eq!(transcripts.len(), 1, "exactly one transcript: {seen:?}");
        assert_eq!(
            transcripts[0],
            &VoiceEvent::Transcript(generation, "hello voice".to_string())
        );
        let processing_at = seen
            .iter()
            .position(|e| matches!(e, VoiceEvent::Processing(g) if *g == generation))
            .expect("processing event");
        let transcript_at = seen
            .iter()
            .position(|e| matches!(e, VoiceEvent::Transcript(g, _) if *g == generation))
            .expect("transcript event");
        assert!(
            processing_at < transcript_at,
            "processing precedes transcript"
        );
        assert_eq!(driver.calls.load(Ordering::SeqCst), 1);
        assert_eq!(driver.wav_ok.lock().expect("wav lock").as_slice(), [true]);
        assert_eq!(shared.live.load(Ordering::SeqCst), 0, "device released");

        // Cancel before upload: no vendor I/O at all.
        let driver2 = FakeDriver::new("never sent");
        let mut voice2 = TuiVoice::with_seams(
            tracked_factory(Arc::clone(&shared)),
            Arc::clone(&driver2) as Arc<dyn VoiceSttDriver>,
            VadConfig::default(),
            dir.path().to_path_buf(),
        );
        let gen2 = voice2.start_capture().expect("start second capture");
        let mut seen2: Vec<VoiceEvent> = Vec::new();
        wait_for(
            &voice2,
            &mut seen2,
            |e| matches!(e, VoiceEvent::Recording(g) if *g == gen2),
        );
        voice2.cancel();
        drain_until_released(&voice2, &mut seen2, gen2);
        assert_eq!(
            driver2.calls.load(Ordering::SeqCst),
            0,
            "no STT call when cancelled before upload"
        );
        assert!(
            !seen2
                .iter()
                .any(|e| matches!(e, VoiceEvent::Transcript(_, _) | VoiceEvent::Processing(_))),
            "cancelled take emits no processing or transcript: {seen2:?}"
        );
        assert_eq!(
            shared.live.load(Ordering::SeqCst),
            0,
            "source closed on cancel"
        );
        assert!(shared.closed.load(Ordering::SeqCst) >= 2);
    }

    #[cfg(not(feature = "voice"))]
    #[test]
    fn voice_unavailable_without_feature_returns_static_message() {
        let mut voice = TuiVoice::new();
        let err = voice
            .enable(
                PathBuf::from("/nonexistent-profile"),
                serde_json::json!({}),
                ProfileSecrets::default(),
            )
            .expect_err("feature-off enable must refuse");
        assert_eq!(
            err,
            "Voice is unavailable in this build. Rebuild with the voice feature."
        );
        assert!(!voice.is_enabled());
    }
}
