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

use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use hermes_agent::turn_factory::ProfileSecrets;
use hermes_voice::VadConfig;
use hermes_voice::barge::{BargeConfig, BargeDetector, BargePhase, canonical_frame_ms};
use hermes_voice::recording::{CaptureResult, PttRecorder};
use hermes_voice::source::AudioSource;
use hermes_voice::stats::{FRAME_SAMPLES, SAMPLE_RATE};

/// Exact refusal shown when this build has no voice backend (feature
/// `voice` absent). Static on purpose: the terminal must never imply
/// a microphone or a provider was contacted.
pub(super) const UNAVAILABLE_MESSAGE: &str =
    "Voice is unavailable in this build. Rebuild with the voice feature.";

/// Configured push-to-talk record key (`voice.record_key`).
/// Reconstruction of upstream `ui-tui/src/lib/platform.ts::
/// parseVoiceRecordKey` (absent in this checkout): accepts
/// `ctrl+<char>`, `alt+<char>`, `ctrl+alt+<char>`, `space`
/// (optionally with those modifiers), and modified `esc`/`escape`
/// (`alt+esc`, `ctrl+esc`, `ctrl+alt+esc`, never bare `esc`),
/// case-insensitively; anything else is malformed and the caller
/// falls back to the [`RecordKey::DEFAULT`] binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RecordKey {
    Ctrl(char),
    Alt(char),
    CtrlAlt(char),
    Space { ctrl: bool, alt: bool },
    Esc { ctrl: bool, alt: bool },
}

impl RecordKey {
    /// Shipped default binding (`voice.record_key: ctrl+b`).
    pub(super) const DEFAULT: RecordKey = RecordKey::Ctrl('b');

    pub(super) fn is_space(&self) -> bool {
        matches!(self, RecordKey::Space { .. })
    }

    /// Advertised spelling; the help catalog and `/voice status`
    /// show exactly this so the advertised key is the real binding.
    pub(super) fn label(&self) -> String {
        match self {
            RecordKey::Ctrl(ch) => format!("Ctrl+{}", ch.to_ascii_uppercase()),
            RecordKey::Alt(ch) => format!("Alt+{}", ch.to_ascii_uppercase()),
            RecordKey::CtrlAlt(ch) => format!("Ctrl+Alt+{}", ch.to_ascii_uppercase()),
            RecordKey::Space { ctrl, alt } => match (ctrl, alt) {
                (true, true) => "Ctrl+Alt+Space".to_owned(),
                (true, false) => "Ctrl+Space".to_owned(),
                (false, true) => "Alt+Space".to_owned(),
                (false, false) => "Space".to_owned(),
            },
            RecordKey::Esc { ctrl, alt } => match (ctrl, alt) {
                (true, true) => "Ctrl+Alt+Esc".to_owned(),
                (true, false) => "Ctrl+Esc".to_owned(),
                (false, true) => "Alt+Esc".to_owned(),
                (false, false) => "Esc".to_owned(),
            },
        }
    }

    /// True when `key` is a press of exactly this binding.
    /// Repeat and release events never match (press only);
    /// Shift is ignored so shifted letters still match.
    pub(super) fn matches(&self, key: &KeyEvent) -> bool {
        if key.kind != KeyEventKind::Press {
            return false;
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let (want_ctrl, want_alt, want_code) = match self {
            RecordKey::Ctrl(ch) => (true, false, KeyCode::Char(*ch)),
            RecordKey::Alt(ch) => (false, true, KeyCode::Char(*ch)),
            RecordKey::CtrlAlt(ch) => (true, true, KeyCode::Char(*ch)),
            RecordKey::Space { ctrl: c, alt: a } => (*c, *a, KeyCode::Char(' ')),
            RecordKey::Esc { ctrl: c, alt: a } => {
                if !(*c || *a) {
                    return false;
                }
                (*c, *a, KeyCode::Esc)
            }
        };
        let code_matches = match (want_code, key.code) {
            (KeyCode::Char(want), KeyCode::Char(got)) => got.eq_ignore_ascii_case(&want),
            (KeyCode::Esc, KeyCode::Esc) => true,
            _ => false,
        };
        code_matches && ctrl == want_ctrl && alt == want_alt
    }
}

/// Parse one `voice.record_key` value per the upstream helper
/// semantics in [`RecordKey`]; malformed input returns `None`.
pub(super) fn parse_voice_record_key(raw: &str) -> Option<RecordKey> {
    let text = raw.trim().to_ascii_lowercase();
    if text.is_empty() {
        return None;
    }
    let parts: Vec<&str> = text.split('+').collect();
    let (modifiers, key_token) = parts.split_at(parts.len() - 1);
    let mut ctrl = false;
    let mut alt = false;
    for modifier in modifiers {
        match *modifier {
            "ctrl" | "control" if !ctrl => ctrl = true,
            "alt" if !alt => alt = true,
            _ => return None,
        }
    }
    let token = key_token.first().copied()?;
    if token == "space" {
        return Some(RecordKey::Space { ctrl, alt });
    }
    if matches!(token, "esc" | "escape") {
        return (ctrl || alt).then_some(RecordKey::Esc { ctrl, alt });
    }
    let mut chars = token.chars();
    let ch = chars.next()?;
    if chars.next().is_some() || ch == '+' {
        return None;
    }
    match (ctrl, alt) {
        (true, true) => Some(RecordKey::CtrlAlt(ch)),
        (true, false) => Some(RecordKey::Ctrl(ch)),
        (false, true) => Some(RecordKey::Alt(ch)),
        (false, false) => None,
    }
}

/// Which completed turns get spoken replies while TTS is on
/// (`voice.auto_tts_mode`, plan 07 S20b): `all` (the shipped
/// default) speaks every completed unsuppressed turn;
/// `voice_only` speaks only voice-origin turns. Unknown values
/// keep `all`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AutoTtsMode {
    All,
    VoiceOnly,
}

/// Parsed `voice.*` terminal settings (plan 07 S20): the record
/// key binding, transcript routing, stop phrases, the
/// `auto_tts` default, and the recorder numeric knobs. Bogus or
/// nonfinite values keep the shipped defaults.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct VoiceConfig {
    pub(super) record_key: RecordKey,
    /// True appends transcripts to the draft; false (the shipped
    /// default, and every unknown value) submits them directly.
    pub(super) submit_mode_draft: bool,
    pub(super) stop_phrases: Vec<String>,
    /// `voice.auto_tts` under the S15b truthiness (see
    /// [`voice_auto_tts_truthy`]); shipped default false.
    pub(super) auto_tts: bool,
    /// Spoken-reply scope (`voice.auto_tts_mode`, S20b).
    pub(super) auto_tts_mode: AutoTtsMode,
    /// Synthetic capture tones (`voice.beep_enabled`, S20b);
    /// shipped default true, bogus values keep true.
    pub(super) beep_enabled: bool,
    /// Capture-tone loudness (`voice.beep_volume`, S20b), clamped
    /// to 0.0..=1.0; shipped default 0.3.
    pub(super) beep_volume: f32,
    /// Barge-in monitoring (`voice.barge_in`, S20c); shipped
    /// default true, bogus values keep true.
    pub(super) barge_in: bool,
    /// Barge trigger multiplier over the quiet floor
    /// (`voice.barge_in_threshold_multiplier`, S20c); shipped
    /// default 3.0.
    pub(super) barge_in_threshold_multiplier: f64,
    /// Barge grace after playback onset, seconds
    /// (`voice.barge_in_grace_seconds`, S20c); shipped default 0.5.
    pub(super) barge_in_grace_seconds: f64,
    pub(super) silence_threshold: f64,
    pub(super) silence_duration_s: f64,
    pub(super) max_recording_seconds: f64,
}

impl Default for VoiceConfig {
    fn default() -> Self {
        VoiceConfig {
            record_key: RecordKey::DEFAULT,
            submit_mode_draft: false,
            stop_phrases: vec!["stop".to_owned()],
            auto_tts: false,
            auto_tts_mode: AutoTtsMode::All,
            beep_enabled: true,
            beep_volume: 0.3,
            barge_in: true,
            barge_in_threshold_multiplier: 3.0,
            barge_in_grace_seconds: 0.5,
            silence_threshold: 200.0,
            silence_duration_s: 3.0,
            max_recording_seconds: 120.0,
        }
    }
}

/// `voice.auto_tts` truthiness mirrored from the daemon S15b
/// helper (`hermes-daemon::messaging::voice_auto_tts_config_enabled`,
/// `pub(crate)` there and unreachable from this crate): missing
/// or null is false (the shipped default), strings are true only
/// for 1/true/yes/on, numbers are true when nonzero.
fn voice_auto_tts_truthy(value: Option<&serde_json::Value>) -> bool {
    match value {
        None | Some(serde_json::Value::Null) | Some(serde_json::Value::Bool(false)) => false,
        Some(serde_json::Value::Bool(true)) => true,
        Some(serde_json::Value::String(text)) => matches!(
            text.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Some(serde_json::Value::Number(number)) => number.as_f64().is_some_and(|n| n != 0.0),
        Some(serde_json::Value::Array(items)) => !items.is_empty(),
        Some(serde_json::Value::Object(map)) => !map.is_empty(),
    }
}

/// Parse the merged profile config's `voice` section. Missing
/// section or keys keep defaults; the record key falls back to
/// Ctrl+B when malformed; nonfinite or non-numeric recorder
/// values keep their defaults.
pub(super) fn voice_config_from_config(config: &serde_json::Value) -> VoiceConfig {
    let mut parsed = VoiceConfig::default();
    let Some(voice) = config.get("voice").and_then(serde_json::Value::as_object) else {
        return parsed;
    };
    let get = |key: &str| -> Option<&serde_json::Value> {
        voice
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v)
    };
    if let Some(key) = get("record_key")
        .and_then(serde_json::Value::as_str)
        .and_then(parse_voice_record_key)
    {
        parsed.record_key = key;
    }
    parsed.submit_mode_draft = get("submit_mode")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|mode| mode.eq_ignore_ascii_case("draft"));
    match get("stop_phrases") {
        None | Some(serde_json::Value::Null) => {}
        Some(serde_json::Value::Array(items)) => {
            parsed.stop_phrases = items
                .iter()
                .filter_map(serde_json::Value::as_str)
                .map(|phrase| phrase.trim().to_owned())
                .filter(|phrase| !phrase.is_empty())
                .collect();
        }
        Some(_) => {}
    }
    parsed.auto_tts = voice_auto_tts_truthy(get("auto_tts"));
    if get("auto_tts_mode")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|mode| mode.eq_ignore_ascii_case("voice_only"))
    {
        parsed.auto_tts_mode = AutoTtsMode::VoiceOnly;
    }
    match get("beep_enabled") {
        None | Some(serde_json::Value::Null) => {}
        Some(value) => parsed.beep_enabled = voice_auto_tts_truthy(Some(value)),
    }
    if let Some(volume) = get("beep_volume")
        .and_then(serde_json::Value::as_f64)
        .filter(|n| n.is_finite())
    {
        parsed.beep_volume = (volume as f32).clamp(0.0, 1.0);
    }
    match get("barge_in") {
        None | Some(serde_json::Value::Null) => {}
        Some(value) => parsed.barge_in = voice_auto_tts_truthy(Some(value)),
    }
    let positive = |key: &str| -> Option<f64> {
        get(key)
            .and_then(serde_json::Value::as_f64)
            .filter(|n| n.is_finite() && *n > 0.0)
    };
    if let Some(threshold) = positive("silence_threshold") {
        parsed.silence_threshold = threshold;
    }
    if let Some(seconds) = positive("silence_duration") {
        parsed.silence_duration_s = seconds;
    }
    if let Some(seconds) = positive("max_recording_seconds") {
        parsed.max_recording_seconds = seconds;
    }
    if let Some(multiplier) = positive("barge_in_threshold_multiplier") {
        parsed.barge_in_threshold_multiplier = multiplier;
    }
    if let Some(seconds) = positive("barge_in_grace_seconds") {
        parsed.barge_in_grace_seconds = seconds;
    }
    parsed
}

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
    /// Spoken-reply playback started feeding the sink (S20b).
    /// This is the playback-phase signal S20c barge-in consumes;
    /// generation filtering applies exactly as for capture.
    Speaking(u64),
    /// Playback drained naturally (S20b): every queued frame was
    /// handed to the sink and `is_playing` reported idle. A
    /// voice-origin chained restart waits for this event.
    PlaybackDone(u64),
    /// Playback was cut before completion (off, PTT, quit, or a
    /// newer generation): queued audio was stopped, not drained.
    PlaybackStopped(u64),
    /// Barge-in trip (S20c): sustained speech over the quiet floor
    /// while the armed generation was generating or playing.
    /// Latched once per monitor episode; the worker keeps
    /// capturing the interrupting utterance afterwards.
    Barge(u64, BargePhase),
}

/// Normalized echo comparison (S20c): lowercase, punctuation to
/// spaces, whitespace collapsed. Reconstruction of upstream
/// `is_tts_echo` (absent in this checkout) from the plan text:
/// normalized similarity at least 0.6 against the spoken reply,
/// with a 10-character minimum fragment, means the capture is
/// the terminal hearing its own playback, not the user.
fn normalize_echo_text(text: &str) -> String {
    let lowered: String = text
        .chars()
        .map(|ch| {
            if ch.is_alphanumeric() {
                ch.to_lowercase().collect::<String>()
            } else {
                " ".to_owned()
            }
        })
        .collect();
    lowered.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// True when `capture` is an echo of the spoken reply: at least
/// 10 normalized characters and at least 0.6 of its tokens
/// present in the reply (a verbatim fragment scores 1.0).
pub(super) fn is_tts_echo(capture: &str, spoken: &str) -> bool {
    let capture_norm = normalize_echo_text(capture);
    if capture_norm.chars().count() < 10 {
        return false;
    }
    let spoken_norm = normalize_echo_text(spoken);
    if spoken_norm.is_empty() {
        return false;
    }
    if spoken_norm.contains(&capture_norm) {
        return true;
    }
    let capture_tokens: Vec<&str> = capture_norm.split_whitespace().collect();
    if capture_tokens.is_empty() {
        return false;
    }
    let spoken_tokens: HashSet<&str> = spoken_norm.split_whitespace().collect();
    let hits = capture_tokens
        .iter()
        .filter(|token| spoken_tokens.contains(**token))
        .count();
    (hits as f64 / capture_tokens.len() as f64) >= 0.6
}

/// S20b spoken-reply trigger (pure): TTS on, a nonempty raw
/// reply, the turn not failed/cancelled/suppressed (`blocked`),
/// and the `auto_tts_mode` scope satisfied (`all` speaks every
/// completed turn; `voice_only` only voice-origin turns).
pub(super) fn should_speak_reply(
    mode: AutoTtsMode,
    tts_enabled: bool,
    reply: Option<&str>,
    voice_origin: bool,
    turn_blocked: bool,
) -> bool {
    if turn_blocked || !tts_enabled {
        return false;
    }
    let Some(text) = reply else {
        return false;
    };
    if text.trim().is_empty() {
        return false;
    }
    match mode {
        AutoTtsMode::All => true,
        AutoTtsMode::VoiceOnly => voice_origin,
    }
}

/// Silent takes in a row that end the chained voice loop (plan
/// 07 S20): after a voice-origin turn completes the terminal
/// listens again, and this many consecutive no-speech takes stop
/// the loop (voice mode itself stays enabled).
pub(super) const VOICE_MAX_SILENT_TAKES: u32 = 3;

/// UI-side voice state fed by [`VoiceEvent`]s (the one S20 helper
/// living beside the config parser): live recording/processing
/// flags for status output, plus the chained-loop and S20b
/// playback slots (`speaking`, `restart_after_playback`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) struct VoiceUiState {
    pub(super) recording: bool,
    pub(super) processing: bool,
    pub(super) speaking: bool,
    pub(super) chained_active: bool,
    pub(super) silent_takes: u32,
    /// A voice-origin turn finished synthesis and its chained
    /// restart is deferred until playback completes (S20b).
    pub(super) restart_after_playback: bool,
}

impl VoiceUiState {
    pub(super) fn on_recording(&mut self) {
        self.recording = true;
        self.processing = false;
        // Starting a take cuts any playback and its pending
        // chained restart (PTT stops sound immediately).
        self.speaking = false;
        self.restart_after_playback = false;
    }

    /// Playback for a completed reply started (S20b).
    pub(super) fn on_speaking(&mut self) {
        self.speaking = true;
    }

    /// Arm the deferred chained restart behind playback.
    pub(super) fn arm_restart_after_playback(&mut self) {
        self.restart_after_playback = true;
    }

    /// Playback drained naturally: clear `speaking` and report
    /// whether a chained restart was waiting on it.
    pub(super) fn on_playback_done(&mut self) -> bool {
        self.speaking = false;
        std::mem::take(&mut self.restart_after_playback)
    }

    /// Playback was cut: clear `speaking` and drop any pending
    /// chained restart (a later take or completion re-arms).
    pub(super) fn on_playback_stopped(&mut self) {
        self.speaking = false;
        self.restart_after_playback = false;
    }

    pub(super) fn on_processing(&mut self) {
        self.recording = false;
        self.processing = true;
    }

    pub(super) fn on_released(&mut self) {
        self.recording = false;
        self.processing = false;
    }

    /// A direct-mode transcript was scheduled: the chained loop
    /// is active until it ends by silence, stop, or /voice off.
    pub(super) fn begin_chained(&mut self) {
        self.chained_active = true;
    }

    pub(super) fn end_chained(&mut self) {
        self.chained_active = false;
        self.silent_takes = 0;
    }

    /// Confirmed speech resets the silent-take counter.
    pub(super) fn note_speech(&mut self) {
        self.silent_takes = 0;
    }

    /// Count one no-speech take; counters pause while a turn is
    /// busy. Returns true when this take ended the chained loop.
    pub(super) fn note_no_speech(&mut self, busy: bool) -> bool {
        if busy {
            return false;
        }
        self.silent_takes = self.silent_takes.saturating_add(1);
        if self.silent_takes >= VOICE_MAX_SILENT_TAKES {
            self.silent_takes = 0;
            if self.chained_active {
                self.chained_active = false;
                return true;
            }
        }
        false
    }

    pub(super) fn clear(&mut self) {
        *self = VoiceUiState::default();
    }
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

/// Spoken-reply synthesis seam (plan 07 S20b). Implementations
/// synthesize `text` into audio files under the caller's private
/// per-playback directory (`audio_root`, already created) and
/// return their paths; the caller converts each file to 16 kHz
/// mono PCM and plays it locally. No ledger/outbox sink attaches:
/// files stay inside `audio_root` and are released after playback.
pub(super) trait VoiceTtsDriver: Send + Sync {
    fn synthesize_reply(
        &self,
        ctx: Option<&SttContext>,
        text: &str,
        audio_root: &Path,
        cancelled: &AtomicBool,
    ) -> Result<Vec<PathBuf>, String>;
}

/// Production TTS driver: runs the S12 `text_to_speech` handler
/// (via the S13 `tts_tool_config` for the active profile) with
/// the private per-playback directory as its audio root and no
/// speech sink, then hands the published file paths back. Runs
/// on its own current-thread runtime inside the caller thread;
/// cancellation is checked before and after the handler call
/// (the handler itself has no cancel seam). Artifact paths are
/// validated against `audio_root` and never included in errors.
struct ProductionTtsDriver;

impl VoiceTtsDriver for ProductionTtsDriver {
    fn synthesize_reply(
        &self,
        ctx: Option<&SttContext>,
        text: &str,
        audio_root: &Path,
        cancelled: &AtomicBool,
    ) -> Result<Vec<PathBuf>, String> {
        #[cfg(not(feature = "voice"))]
        {
            let _ = (ctx, text, audio_root, cancelled);
            Err(UNAVAILABLE_MESSAGE.to_owned())
        }
        #[cfg(feature = "voice")]
        {
            let Some(ctx) = ctx else {
                return Err(
                    "voice profile is not configured; enable voice with the active profile first"
                        .to_owned(),
                );
            };
            if cancelled.load(Ordering::SeqCst) {
                return Err("spoken reply cancelled before synthesis".to_owned());
            }
            let mut cfg = hermes_agent::turn_factory::speech::tts_tool_config(
                &ctx.home,
                &ctx.config,
                Some(&ctx.secrets),
                Arc::new(hermes_media::ReqwestTransport::new()),
                "cli",
            );
            cfg.audio_root = audio_root.to_path_buf();
            cfg.speech_sink = None;
            let handler = hermes_tools::text_to_speech::text_to_speech_handler(cfg);
            let result = block_on_stt(handler(serde_json::json!({ "text": text })))?;
            let value = result.map_err(|err| {
                err.get("error")
                    .and_then(serde_json::Value::as_str)
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| "text-to-speech failed".to_owned())
            })?;
            if cancelled.load(Ordering::SeqCst) {
                return Err("spoken reply cancelled during synthesis".to_owned());
            }
            let mut paths = Vec::new();
            if let Some(files) = value
                .get("file_paths")
                .and_then(serde_json::Value::as_array)
            {
                for file in files {
                    let Some(raw) = file.as_str() else {
                        continue;
                    };
                    let path = PathBuf::from(raw);
                    if !path.starts_with(audio_root) {
                        return Err(
                            "spoken reply audio is outside the playback directory".to_owned()
                        );
                    }
                    paths.push(path);
                }
            }
            if paths.is_empty() {
                let detail = value
                    .get("error")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("text-to-speech returned no audio files");
                return Err(detail.to_owned());
            }
            Ok(paths)
        }
    }
}

/// Opens one playback sink on the playback worker thread. The
/// production factory opens the rodio device (feature `voice`);
/// tests inject fakes so the default build needs no hardware.
pub(super) type SinkFactory =
    Arc<dyn Fn() -> Result<Box<dyn hermes_voice::Playback + Send>, String> + Send + Sync>;

fn production_sink_factory() -> SinkFactory {
    #[cfg(feature = "voice")]
    {
        Arc::new(|| {
            hermes_voice::RodioSink::open()
                .map(|sink| Box::new(sink) as Box<dyn hermes_voice::Playback + Send>)
                .map_err(|e| e.to_string())
        })
    }
    #[cfg(not(feature = "voice"))]
    {
        Arc::new(|| Err(UNAVAILABLE_MESSAGE.to_owned()))
    }
}

/// One playback-worker command (S20b). Reply playback and the
/// capture beeps serialize through this single queue, so a beep
/// can never overlap a reply or a second beep.
enum PlaybackCommand {
    /// Play one converted reply (16 kHz mono samples) for a
    /// capture generation; `done` is signalled on every exit.
    Play {
        generation: u64,
        play_id: u64,
        samples: Vec<i16>,
        stop: Arc<AtomicBool>,
        done: Arc<(Mutex<bool>, Condvar)>,
    },
    /// Short synthetic tone; `ack` is signalled when the tone
    /// finished (or was skipped: no backend, or a take became
    /// active first).
    Beep {
        samples: Vec<i16>,
        ack: Arc<(Mutex<bool>, Condvar)>,
    },
    Shutdown,
}

/// Handle to the single playback worker thread.
struct PlaybackHandle {
    tx: SyncSender<PlaybackCommand>,
    thread: Option<JoinHandle<()>>,
}

/// Send one generation-tagged event without losing it to a
/// momentarily full channel (same retry shape as the capture
/// worker); false when the receiver is gone or retries exhaust.
fn send_voice_event(tx: &SyncSender<VoiceEvent>, event: &VoiceEvent) -> bool {
    for _ in 0..200 {
        match tx.try_send(event.clone()) {
            Ok(()) => return true,
            Err(TrySendError::Full(_)) => std::thread::sleep(Duration::from_millis(5)),
            Err(TrySendError::Disconnected(_)) => return false,
        }
    }
    false
}

fn signal_done(done: &Arc<(Mutex<bool>, Condvar)>) {
    let (lock, cvar) = &**done;
    let mut finished = lock.lock().unwrap_or_else(|e| e.into_inner());
    *finished = true;
    cvar.notify_all();
}

/// Playback worker (S20b): owns the sink for the voice session,
/// feeds reply frames in bounded chunks, polls `is_playing` for
/// actual completion, and cuts immediately when the playback
/// stop flag is set (off, PTT, quit, stale generation). Beeps
/// ride the same queue and are skipped while a take is active.
fn playback_worker_run(
    factory: SinkFactory,
    rx: Receiver<PlaybackCommand>,
    tx: SyncSender<VoiceEvent>,
    speaking_token: Arc<AtomicU64>,
    capture_active: Arc<AtomicBool>,
) {
    let mut sink: Option<Box<dyn hermes_voice::Playback + Send>> = None;
    let mut sink_error: Option<String> = None;
    while let Ok(command) = rx.recv() {
        match command {
            PlaybackCommand::Shutdown => break,
            PlaybackCommand::Beep { samples, ack } => {
                if !capture_active.load(Ordering::SeqCst) {
                    if sink.is_none() && sink_error.is_none() {
                        match factory() {
                            Ok(opened) => sink = Some(opened),
                            Err(e) => sink_error = Some(e),
                        }
                    }
                    if let Some(sink) = sink.as_mut() {
                        for frame in samples.chunks(FRAME_SAMPLES) {
                            if sink.play_frame(frame).is_err() {
                                break;
                            }
                        }
                        while sink.is_playing() {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                    }
                }
                signal_done(&ack);
            }
            PlaybackCommand::Play {
                generation,
                play_id,
                samples,
                stop,
                done,
            } => {
                if sink.is_none() {
                    if let Some(message) = &sink_error {
                        send_voice_event(
                            &tx,
                            &VoiceEvent::Error(
                                generation,
                                format!("voice playback unavailable: {message}"),
                            ),
                        );
                        signal_done(&done);
                        continue;
                    }
                    match factory() {
                        Ok(opened) => sink = Some(opened),
                        Err(e) => {
                            sink_error = Some(e.clone());
                            send_voice_event(
                                &tx,
                                &VoiceEvent::Error(
                                    generation,
                                    format!("voice playback unavailable: {e}"),
                                ),
                            );
                            signal_done(&done);
                            continue;
                        }
                    }
                }
                let sink = sink.as_mut().expect("sink opened above");
                speaking_token.store(play_id, Ordering::SeqCst);
                send_voice_event(&tx, &VoiceEvent::Speaking(generation));
                let mut aborted = stop.load(Ordering::SeqCst);
                let mut failure: Option<String> = None;
                if !aborted {
                    for frame in samples.chunks(FRAME_SAMPLES) {
                        if stop.load(Ordering::SeqCst) {
                            aborted = true;
                            break;
                        }
                        if let Err(e) = sink.play_frame(frame) {
                            failure = Some(format!("voice playback failed: {e}"));
                            break;
                        }
                    }
                }
                if failure.is_none() && !aborted {
                    while sink.is_playing() {
                        if stop.load(Ordering::SeqCst) {
                            aborted = true;
                            break;
                        }
                        std::thread::sleep(POLL_PAUSE);
                    }
                }
                if let Some(message) = failure {
                    send_voice_event(&tx, &VoiceEvent::Error(generation, message));
                    aborted = true;
                }
                if aborted {
                    sink.stop();
                    send_voice_event(&tx, &VoiceEvent::PlaybackStopped(generation));
                } else {
                    send_voice_event(&tx, &VoiceEvent::PlaybackDone(generation));
                }
                let _ =
                    speaking_token.compare_exchange(play_id, 0, Ordering::SeqCst, Ordering::SeqCst);
                signal_done(&done);
            }
        }
    }
}

/// Sentinel `done`/`ack` cell for one command.
fn command_cell() -> Arc<(Mutex<bool>, Condvar)> {
    Arc::new((Mutex::new(false), Condvar::new()))
}

/// Wait for a playback command cell with a bound, so a wedged
/// sink can never hang capture start forever. Returns false on
/// timeout (callers treat the tone as skipped).
fn wait_command_cell(cell: &Arc<(Mutex<bool>, Condvar)>, timeout: Duration) -> bool {
    let (lock, cvar) = &**cell;
    let deadline = std::time::Instant::now() + timeout;
    let mut finished = lock.lock().unwrap_or_else(|e| e.into_inner());
    while !*finished {
        let now = std::time::Instant::now();
        if now >= deadline {
            return false;
        }
        let (guard, _) = cvar
            .wait_timeout(finished, deadline - now)
            .unwrap_or_else(|e| e.into_inner());
        finished = guard;
    }
    true
}

/// Synthetic tone samples at 16 kHz mono (S20b beeps).
fn tone_samples(freq_hz: f64, millis: u64, volume: f32) -> Vec<i16> {
    let count = (u64::from(SAMPLE_RATE) * millis / 1000) as usize;
    let amplitude = f64::from(f32::clamp(volume, 0.0, 1.0) * 0.5 * f32::from(i16::MAX));
    (0..count)
        .map(|i| {
            (amplitude
                * (2.0 * std::f64::consts::PI * freq_hz * i as f64 / f64::from(SAMPLE_RATE)).sin())
                as i16
        })
        .collect()
}

/// Start tone: one 880 Hz pulse before the microphone opens.
fn beep_start_samples(volume: f32) -> Vec<i16> {
    tone_samples(880.0, 120, volume)
}

/// Stop tones: two 660 Hz pulses after the device releases.
fn beep_stop_samples(volume: f32) -> Vec<i16> {
    let tone = tone_samples(660.0, 90, volume);
    let gap = vec![0_i16; (u64::from(SAMPLE_RATE) * 60 / 1000) as usize];
    let mut out = tone.clone();
    out.extend_from_slice(&gap);
    out.extend_from_slice(&tone);
    out
}

/// Strip a filesystem path (and its parent) out of an error
/// string: artifact paths never reach the UI (S20b).
fn sanitize_audio_error(message: &str, path: &Path) -> String {
    let mut cleaned = message.to_owned();
    let full = path.display().to_string();
    if !full.is_empty() {
        cleaned = cleaned.replace(&full, "audio file");
    }
    if let Some(parent) = path.parent().map(|p| p.display().to_string())
        && !parent.is_empty()
    {
        cleaned = cleaned.replace(&parent, "audio directory");
    }
    cleaned
}

/// Convert one synthesized audio file to canonical 16 kHz mono
/// PCM (S20b): direct decode for mono PCM WAV (resampled when
/// the rate differs), S06 ffmpeg conversion for everything else.
fn spoken_file_pcm(path: &Path, index: usize) -> Result<Vec<i16>, String> {
    let bytes =
        std::fs::read(path).map_err(|e| format!("spoken reply audio cannot be read: {e}"))?;
    match hermes_media::speech_wav::decode_mono_wav(&bytes) {
        Ok((rate, samples)) => {
            if rate == SAMPLE_RATE {
                Ok(samples)
            } else {
                hermes_media::audio::resample_linear_i16(&samples, rate, SAMPLE_RATE)
                    .map_err(|e| format!("spoken reply audio cannot be played: {e}"))
            }
        }
        Err(_) => {
            let converted = path
                .parent()
                .map(|p| p.join(format!("converted-{index}.wav")))
                .unwrap_or_else(|| PathBuf::from(format!("converted-{index}.wav")));
            let mut args: Vec<String> = [
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                "-map_metadata",
                "-1",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect();
            args.push(converted.to_string_lossy().into_owned());
            let ffmpeg = hermes_media::ffmpeg::Ffmpeg::default();
            block_on_stt(ffmpeg.run_speech_ffmpeg(path, &args))?.map_err(|e| {
                format!(
                    "spoken reply audio cannot be played: unsupported codec and ffmpeg \
                         conversion failed: {}",
                    sanitize_audio_error(&e.to_string(), path)
                )
            })?;
            let converted_bytes = std::fs::read(&converted).map_err(|e| {
                format!("spoken reply audio cannot be played: converted audio cannot be read: {e}")
            })?;
            let (rate, samples) = hermes_media::speech_wav::decode_mono_wav(&converted_bytes)
                .map_err(|e| format!("spoken reply audio cannot be played: {e}"))?;
            if rate == SAMPLE_RATE {
                Ok(samples)
            } else {
                hermes_media::audio::resample_linear_i16(&samples, rate, SAMPLE_RATE)
                    .map_err(|e| format!("spoken reply audio cannot be played: {e}"))
            }
        }
    }
}

/// Secure a fresh private per-playback directory (0700) under
/// the profile `cache/audio` root and return it.
fn create_playback_root(audio_cache: &Path, generation: u64) -> Result<PathBuf, String> {
    let root = audio_cache.join(format!("voice-playback-{generation}"));
    std::fs::create_dir_all(&root)
        .map_err(|_| "cannot create the private spoken-reply directory".to_owned())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700))
            .map_err(|e| format!("cannot secure the private spoken-reply directory: {e}"))?;
    }
    Ok(root)
}

/// Release a private playback root after playback; a removal
/// failure warns on stderr (the S20a staged-take pattern) but
/// never reaches the UI with a path.
fn release_playback_root(root: &Path) {
    if let Err(e) = std::fs::remove_dir_all(root) {
        eprintln!(
            "warning: cannot remove spoken-reply directory {}: {e}",
            root.display()
        );
    }
}

/// Synthesis + conversion thread body (S20b): synthesize into
/// the private root, convert to 16 kHz mono PCM, hand the
/// samples to the playback worker, and release the root once
/// playback finishes or is cut. Errors surface as voice
/// `Error` events (already rendered text is unaffected).
#[allow(clippy::too_many_arguments)]
fn speak_thread_run(
    generation: u64,
    play_id: u64,
    text: String,
    ctx: SttContext,
    driver: Arc<dyn VoiceTtsDriver>,
    playback_tx: SyncSender<PlaybackCommand>,
    stop: Arc<AtomicBool>,
    speaking_token: Arc<AtomicU64>,
    tx: SyncSender<VoiceEvent>,
) {
    let audio_cache = ctx.home.join("cache").join("audio");
    let root = match create_playback_root(&audio_cache, generation) {
        Ok(root) => root,
        Err(e) => {
            send_voice_event(&tx, &VoiceEvent::Error(generation, e));
            let _ = speaking_token.compare_exchange(play_id, 0, Ordering::SeqCst, Ordering::SeqCst);
            return;
        }
    };
    let files = match driver.synthesize_reply(Some(&ctx), &text, &root, &stop) {
        Ok(files) => files,
        Err(e) => {
            if stop.load(Ordering::SeqCst) {
                send_voice_event(&tx, &VoiceEvent::PlaybackStopped(generation));
            } else {
                send_voice_event(&tx, &VoiceEvent::Error(generation, e));
            }
            let _ = speaking_token.compare_exchange(play_id, 0, Ordering::SeqCst, Ordering::SeqCst);
            release_playback_root(&root);
            return;
        }
    };
    if stop.load(Ordering::SeqCst) {
        send_voice_event(&tx, &VoiceEvent::PlaybackStopped(generation));
        let _ = speaking_token.compare_exchange(play_id, 0, Ordering::SeqCst, Ordering::SeqCst);
        release_playback_root(&root);
        return;
    }
    let mut samples: Vec<i16> = Vec::new();
    for (index, file) in files.iter().enumerate() {
        match spoken_file_pcm(file, index) {
            Ok(mut pcm) => samples.append(&mut pcm),
            Err(e) => {
                send_voice_event(&tx, &VoiceEvent::Error(generation, e));
                let _ =
                    speaking_token.compare_exchange(play_id, 0, Ordering::SeqCst, Ordering::SeqCst);
                release_playback_root(&root);
                return;
            }
        }
        if stop.load(Ordering::SeqCst) {
            send_voice_event(&tx, &VoiceEvent::PlaybackStopped(generation));
            let _ = speaking_token.compare_exchange(play_id, 0, Ordering::SeqCst, Ordering::SeqCst);
            release_playback_root(&root);
            return;
        }
    }
    if samples.is_empty() {
        // Nothing audible: report completion so the speaking
        // phase and any deferred restart still settle.
        send_voice_event(&tx, &VoiceEvent::PlaybackDone(generation));
        let _ = speaking_token.compare_exchange(play_id, 0, Ordering::SeqCst, Ordering::SeqCst);
        release_playback_root(&root);
        return;
    }
    let done = command_cell();
    let sent = playback_tx.try_send(PlaybackCommand::Play {
        generation,
        play_id,
        samples,
        stop: Arc::clone(&stop),
        done: Arc::clone(&done),
    });
    match sent {
        Ok(()) => {
            let (lock, cvar) = &*done;
            let mut finished = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !*finished {
                finished = cvar.wait(finished).unwrap_or_else(|e| e.into_inner());
            }
        }
        Err(_) => {
            send_voice_event(
                &tx,
                &VoiceEvent::Error(
                    generation,
                    "voice playback worker is unavailable".to_owned(),
                ),
            );
            let _ = speaking_token.compare_exchange(play_id, 0, Ordering::SeqCst, Ordering::SeqCst);
        }
    }
    release_playback_root(&root);
}

/// One in-flight capture owned by [`TuiVoice`].
struct ActiveCapture {
    finish: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    /// True for a barge monitor worker (S20c) rather than a
    /// push-to-talk take; `retire_barge_monitor` only stops these.
    barge: bool,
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
    /// S20b spoken-reply synthesis driver (production: S12
    /// handler; tests inject fakes).
    tts_driver: Arc<dyn VoiceTtsDriver>,
    sink_factory: SinkFactory,
    /// S20b playback settings derived from the `voice` config
    /// section at `configure()` time.
    auto_tts_mode: AutoTtsMode,
    beep_enabled: bool,
    beep_volume: f32,
    playback: Option<PlaybackHandle>,
    /// Stop flag of the current playback (synthesis + worker);
    /// set by `stop_playback` on off/PTT/quit/stale.
    playback_stop: Option<Arc<AtomicBool>>,
    /// Nonzero while the playback worker feeds/drains a reply
    /// (the play id); the S20c playback-phase signal.
    speaking_token: Arc<AtomicU64>,
    play_counter: u64,
    /// True while a capture owns the microphone; beeps are
    /// skipped while this is set (S20b serialization guard).
    capture_active: Arc<AtomicBool>,
    /// Barge-in monitoring switch (`voice.barge_in`, S20c);
    /// derived at `configure()` time.
    barge_enabled: bool,
    /// Barge detector thresholds (S20c), derived at
    /// `configure()` time; defaults carry the calibrated
    /// 450 ms floor / 300 ms sustained window / 1200 ms pre-roll.
    barge_config: BargeConfig,
    /// Last reply handed to synthesis, for playback-echo
    /// rejection by the monitor worker (S20c).
    spoken_reply: Arc<Mutex<Option<String>>>,
    /// Set by the monitor worker when it trips; the interrupting
    /// capture must not be retired under the UI (S20c).
    barge_tripped: Arc<AtomicBool>,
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
            barge_enabled: true,
            barge_config: BargeConfig::default(),
            spoken_reply: Arc::new(Mutex::new(None)),
            barge_tripped: Arc::new(AtomicBool::new(false)),
            vad_config: VadConfig::default(),
            stt_context: None,
            staging_dir: default_staging_dir(),
            prompt_override: None,
            tx,
            rx,
            active: None,
            tts_driver: Arc::new(ProductionTtsDriver),
            sink_factory: production_sink_factory(),
            auto_tts_mode: AutoTtsMode::All,
            beep_enabled: true,
            beep_volume: 0.3,
            playback: None,
            playback_stop: None,
            speaking_token: Arc::new(AtomicU64::new(0)),
            play_counter: 0,
            capture_active: Arc::new(AtomicBool::new(false)),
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
            barge_enabled: true,
            barge_config: BargeConfig::default(),
            spoken_reply: Arc::new(Mutex::new(None)),
            barge_tripped: Arc::new(AtomicBool::new(false)),
            vad_config,
            stt_context: None,
            staging_dir,
            prompt_override: None,
            tx,
            rx,
            active: None,
            tts_driver: Arc::new(ProductionTtsDriver),
            sink_factory: production_sink_factory(),
            auto_tts_mode: AutoTtsMode::All,
            beep_enabled: true,
            beep_volume: 0.3,
            playback: None,
            playback_stop: None,
            speaking_token: Arc::new(AtomicU64::new(0)),
            play_counter: 0,
            capture_active: Arc::new(AtomicBool::new(false)),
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
        let parsed = voice_config_from_config(&config);
        self.auto_tts_mode = parsed.auto_tts_mode;
        self.beep_enabled = parsed.beep_enabled;
        self.beep_volume = parsed.beep_volume;
        self.barge_enabled = parsed.barge_in;
        self.barge_config = BargeConfig {
            multiplier: parsed.barge_in_threshold_multiplier,
            grace_ms: u32::try_from((parsed.barge_in_grace_seconds * 1000.0).round() as i64)
                .unwrap_or(500),
            ..BargeConfig::default()
        };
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

    /// Probe the stored profile without changing flags. The
    /// production driver refuses feature-off builds itself with
    /// [`UNAVAILABLE_MESSAGE`]; injected test drivers decide, so
    /// `with_seams` fakes can enable in the default-feature build.
    pub(super) fn probe(&self) -> Result<(), String> {
        match &self.stt_context {
            Some(ctx) => self.driver.probe(ctx),
            None => Err(
                "voice STT profile is not configured; enable voice with the active profile first"
                    .to_owned(),
            ),
        }
    }

    /// Turn voice off: clears both flags, cuts any spoken-reply
    /// playback, invalidates the generation, and waits for any
    /// active capture to release the device before returning.
    pub(super) fn disable(&mut self) {
        self.enabled = false;
        self.tts_enabled = false;
        self.cancel();
    }

    /// Install the S20b playback seams (tests): the TTS driver
    /// and sink factory replace all provider/hardware I/O. Any
    /// running playback worker is shut down so the new factory
    /// takes effect on the next command.
    pub(super) fn set_playback_seams(
        &mut self,
        tts_driver: Arc<dyn VoiceTtsDriver>,
        sink_factory: SinkFactory,
    ) {
        self.stop_playback();
        self.shutdown_playback();
        self.tts_driver = tts_driver;
        self.sink_factory = sink_factory;
    }

    /// True while the playback worker is feeding or draining a
    /// spoken reply (the S20c playback-phase signal; synthesis
    /// alone does not count until frames reach the sink).
    pub(super) fn is_speaking(&self) -> bool {
        self.speaking_token.load(Ordering::SeqCst) != 0
    }

    /// Cut the current spoken reply (if any) immediately: the
    /// synthesis thread and the playback worker both observe
    /// the stop flag, the sink stops, and the late completion
    /// is discarded under its now-stale generation. Idempotent.
    pub(super) fn stop_playback(&mut self) {
        if let Some(stop) = &self.playback_stop {
            stop.store(true, Ordering::SeqCst);
        }
        self.speaking_token.store(0, Ordering::SeqCst);
    }

    /// Queue one completed reply for spoken playback (S20b).
    /// Returns true when synthesis was started; the caller then
    /// sets `VoiceUiState::speaking` and defers any chained
    /// restart until `PlaybackDone`. Failed, cancelled, or
    /// suppressed turns (`reply: None` or `turn_blocked`) and
    /// out-of-scope origins queue nothing. A previous playback
    /// is cut first, so generations never overlap.
    pub(super) fn speak_reply(
        &mut self,
        reply: Option<&str>,
        voice_origin: bool,
        turn_blocked: bool,
    ) -> bool {
        if !should_speak_reply(
            self.auto_tts_mode,
            self.tts_enabled,
            reply,
            voice_origin,
            turn_blocked,
        ) {
            return false;
        }
        let text = reply
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .expect("should_speak_reply guarantees nonempty text")
            .to_owned();
        // S20c: remember what is being spoken so a playback-phase
        // barge capture can be rejected as echo of this reply.
        *self.spoken_reply.lock().unwrap_or_else(|e| e.into_inner()) = Some(text.clone());
        let generation = self.generation;
        let Some(ctx) = self.stt_context.clone() else {
            send_voice_event(
                &self.tx,
                &VoiceEvent::Error(
                    generation,
                    "voice profile is not configured; enable voice with the active profile first"
                        .to_owned(),
                ),
            );
            return false;
        };
        self.stop_playback();
        let Some(playback_tx) = self.ensure_playback() else {
            send_voice_event(
                &self.tx,
                &VoiceEvent::Error(generation, "voice playback worker unavailable".to_owned()),
            );
            return false;
        };
        self.play_counter = self.play_counter.wrapping_add(1).max(1);
        let play_id = self.play_counter;
        let stop = Arc::new(AtomicBool::new(false));
        self.playback_stop = Some(Arc::clone(&stop));
        let spawned = std::thread::Builder::new()
            .name("hermes-voice-speak".to_string())
            .spawn({
                let driver = Arc::clone(&self.tts_driver);
                let speaking_token = Arc::clone(&self.speaking_token);
                let tx = self.tx.clone();
                move || {
                    speak_thread_run(
                        generation,
                        play_id,
                        text,
                        ctx,
                        driver,
                        playback_tx,
                        stop,
                        speaking_token,
                        tx,
                    )
                }
            });
        match spawned {
            Ok(_) => true,
            Err(e) => {
                send_voice_event(
                    &self.tx,
                    &VoiceEvent::Error(
                        generation,
                        format!("cannot start spoken reply thread: {e}"),
                    ),
                );
                false
            }
        }
    }

    /// Lazily start the single playback worker and return its
    /// command sender. The sink opens on the worker thread at
    /// first use, so an unavailable backend surfaces as a voice
    /// error event (replies) or a skipped tone (beeps), never a
    /// panic or a hang.
    fn ensure_playback(&mut self) -> Option<SyncSender<PlaybackCommand>> {
        if let Some(handle) = &self.playback {
            return Some(handle.tx.clone());
        }
        let (tx, rx) = std::sync::mpsc::sync_channel(CHANNEL_CAPACITY);
        let spawned = std::thread::Builder::new()
            .name("hermes-voice-playback".to_string())
            .spawn({
                let factory = Arc::clone(&self.sink_factory);
                let ev_tx = self.tx.clone();
                let speaking_token = Arc::clone(&self.speaking_token);
                let capture_active = Arc::clone(&self.capture_active);
                move || playback_worker_run(factory, rx, ev_tx, speaking_token, capture_active)
            });
        match spawned {
            Ok(thread) => {
                self.playback = Some(PlaybackHandle {
                    tx: tx.clone(),
                    thread: Some(thread),
                });
                Some(tx)
            }
            Err(e) => {
                eprintln!("warning: cannot start voice playback thread: {e}");
                None
            }
        }
    }

    /// Shut the playback worker down and join it (Drop and seam
    /// replacement). An in-flight reply is cut first.
    fn shutdown_playback(&mut self) {
        self.stop_playback();
        if let Some(mut handle) = self.playback.take() {
            let _ = handle.tx.try_send(PlaybackCommand::Shutdown);
            if let Some(thread) = handle.thread.take() {
                let _ = thread.join();
            }
        }
    }

    /// Play the S20b start tone before the microphone opens.
    /// Serialized through the playback worker queue; skipped
    /// when beeps are off, no backend answers, or another
    /// playback is still active (the bounded wait plus the
    /// worker's capture-active guard keep tones and takes from
    /// ever overlapping).
    fn beep_start(&mut self) {
        if !self.beep_enabled || self.is_speaking() {
            return;
        }
        let Some(tx) = self.ensure_playback() else {
            return;
        };
        if self.capture_active.load(Ordering::SeqCst) {
            return;
        }
        let ack = command_cell();
        if tx
            .try_send(PlaybackCommand::Beep {
                samples: beep_start_samples(self.beep_volume),
                ack: Arc::clone(&ack),
            })
            .is_err()
        {
            return;
        }
        let _ = wait_command_cell(&ack, Duration::from_secs(3));
    }

    /// Start one take on a new device thread and return its
    /// generation. If a capture is active it is cancelled and its
    /// release awaited first (exclusive lifetime). Device-open and
    /// transcription failures arrive as events, not here.
    pub(super) fn start_capture(&mut self) -> Result<u64, String> {
        if self.active.is_some() {
            self.cancel();
        }
        // PTT cuts any spoken reply before the microphone opens
        // (S20b), then the start tone plays (when enabled and no
        // backend or playback generation blocks it).
        self.stop_playback();
        self.beep_start();
        self.capture_active.store(true, Ordering::SeqCst);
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
            playback_tx: if self.beep_enabled {
                self.ensure_playback()
            } else {
                None
            },
            beep_stop: if self.beep_enabled {
                Some(beep_stop_samples(self.beep_volume))
            } else {
                None
            },
            capture_active: Arc::clone(&self.capture_active),
            monitor: None,
        };
        let handle = std::thread::Builder::new()
            .name("hermes-voice-capture".to_string())
            .spawn(move || worker.run())
            .map_err(|e| format!("cannot start voice capture thread: {e}"))?;
        self.active = Some(ActiveCapture {
            finish,
            cancel,
            handle: Some(handle),
            barge: false,
        });
        Ok(generation)
    }

    /// Arm barge monitoring for a voice-origin turn (S20c): the
    /// single microphone owner opens in monitor mode under a
    /// fresh generation instead of a take. The worker feeds the
    /// calibrated [`BargeDetector`] from the same source frames;
    /// a trip latches once (`barge_tripped`), emits
    /// [`VoiceEvent::Barge`], and keeps capturing the interrupting
    /// utterance with the S19 recorder. Any previous owner is
    /// cancelled and joined first, so two device workers never
    /// coexist. Device-open failure arrives as a named
    /// device-busy `Error` event; push-to-talk is unaffected.
    pub(super) fn start_barge_monitor(&mut self) -> Result<u64, String> {
        if !self.enabled {
            return Err(
                "voice mode is off; barge monitoring needs voice on (/voice on)".to_owned(),
            );
        }
        if !self.barge_enabled {
            return Err("voice barge-in is disabled (voice.barge_in: false)".to_owned());
        }
        if self.active.is_some() {
            self.cancel();
        }
        self.barge_tripped.store(false, Ordering::SeqCst);
        self.capture_active.store(true, Ordering::SeqCst);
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
            playback_tx: if self.beep_enabled {
                self.ensure_playback()
            } else {
                None
            },
            beep_stop: if self.beep_enabled {
                Some(beep_stop_samples(self.beep_volume))
            } else {
                None
            },
            capture_active: Arc::clone(&self.capture_active),
            monitor: Some(BargeMonitorWorker {
                config: self.barge_config.clone(),
                speaking_token: Arc::clone(&self.speaking_token),
                spoken_reply: Arc::clone(&self.spoken_reply),
                tripped: Arc::clone(&self.barge_tripped),
            }),
        };
        let handle = std::thread::Builder::new()
            .name("hermes-voice-barge".to_string())
            .spawn(move || worker.run())
            .map_err(|e| format!("cannot start voice barge monitor thread: {e}"))?;
        self.active = Some(ActiveCapture {
            finish,
            cancel,
            handle: Some(handle),
            barge: true,
        });
        Ok(generation)
    }

    /// Retire the barge monitor and any playback before a rearm
    /// (S20c: off, explicit interrupt, session switch, quit,
    /// turn end without playback). A monitor that already tripped
    /// is capturing the interrupting utterance and is left alone;
    /// its take ends through the normal capture path. No
    /// generation bump: fencing is the caller's episode latch.
    pub(super) fn retire_barge_monitor(&mut self) {
        let armed = self.active.as_ref().is_some_and(|active| active.barge);
        if !armed || self.barge_tripped.load(Ordering::SeqCst) {
            return;
        }
        self.stop_playback();
        self.stop_active();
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
        // Cancel cuts spoken replies too (off, session switch,
        // quit): the generation bump below makes any late
        // playback completion stale.
        self.stop_playback();
        *self.spoken_reply.lock().unwrap_or_else(|e| e.into_inner()) = None;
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
        self.capture_active.store(false, Ordering::SeqCst);
    }
}

impl Drop for TuiVoice {
    /// A dropped voice state never leaks its device thread: signal
    /// cancel and join before the fields (and channel) go away.
    fn drop(&mut self) {
        self.shutdown_playback();
        self.stop_active();
    }
}

fn default_staging_dir() -> PathBuf {
    std::env::temp_dir().join("hermes-voice-takes")
}

/// Recorder VAD from the merged profile `voice` section: the
/// numbers parsed by [`voice_config_from_config`] (positive
/// finite numbers win, anything else keeps the S19 defaults:
/// threshold 200, silence 3 s, cap 120 s).
fn vad_config_from_config(config: &serde_json::Value) -> VadConfig {
    let parsed = voice_config_from_config(config);
    let to_ms = |seconds: f64| {
        u32::try_from((seconds * 1000.0).round() as i64)
            .unwrap_or(u32::MAX)
            .max(1)
    };
    VadConfig {
        silence_rms_threshold: parsed.silence_threshold,
        silence_stop_ms: to_ms(parsed.silence_duration_s),
        max_recording_ms: to_ms(parsed.max_recording_seconds),
        ..VadConfig::default()
    }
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
    /// Playback worker sender for the S20b stop tones; `None`
    /// when beeps are disabled.
    playback_tx: Option<SyncSender<PlaybackCommand>>,
    beep_stop: Option<Vec<i16>>,
    capture_active: Arc<AtomicBool>,
    /// Barge monitor mode (S20c); `None` for a plain take.
    monitor: Option<BargeMonitorWorker>,
}

/// Shared barge-monitor state for one [`CaptureWorker`] episode
/// (S20c): detector thresholds, the live playback flag, the last
/// spoken reply (echo rejection), and the once-only trip latch.
struct BargeMonitorWorker {
    config: BargeConfig,
    speaking_token: Arc<AtomicU64>,
    spoken_reply: Arc<Mutex<Option<String>>>,
    tripped: Arc<AtomicBool>,
}

/// What a barge trip handed to the capture tail (S20c).
struct BargeTrip {
    phase: BargePhase,
    /// Reply playing/synthesized at trip time, if any.
    spoken: Option<String>,
}

/// How the monitoring phase ended (S20c).
enum MonitorExit {
    /// Retired before any trip (cancel, finish, source end).
    Retired,
    /// Sustained speech tripped the detector; capture continues.
    Tripped(BargeTrip),
    /// Frame conversion failed before any trip.
    Failed(String),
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
                self.capture_active.store(false, Ordering::SeqCst);
                let message = if self.monitor.is_some() {
                    // S20c: monitoring could not take the device;
                    // name it busy and keep push-to-talk usable.
                    format!(
                        "voice barge monitoring unavailable (device busy): {e}. \
                         Push-to-talk recording remains available."
                    )
                } else {
                    e
                };
                self.send(VoiceEvent::Error(generation, message));
                self.send(VoiceEvent::Released(generation));
                return;
            }
        };
        let rate = source.sample_rate();
        let mut recorder = PttRecorder::new(self.vad_config.clone());
        let mut pending: Vec<i16> = Vec::new();
        let mut outcome: Option<CaptureResult> = None;
        let mut failure: Option<String> = None;
        let mut cancelled = false;
        // S20c barge episode state for the tail: the trip phase
        // and the reply speaking at trip time (echo rejection).
        let mut trip_phase: Option<BargePhase> = None;
        let mut trip_spoken: Option<String> = None;
        if let Some(monitor) = &self.monitor {
            match self.monitor_until_trip(
                &mut *source,
                rate,
                monitor,
                &mut recorder,
                &mut pending,
                &mut outcome,
            ) {
                MonitorExit::Retired => {
                    drop(source);
                    self.capture_active.store(false, Ordering::SeqCst);
                    self.send(VoiceEvent::Released(generation));
                    return;
                }
                MonitorExit::Tripped(trip) => {
                    trip_phase = Some(trip.phase);
                    trip_spoken = trip.spoken;
                }
                MonitorExit::Failed(message) => failure = Some(message),
            }
            if trip_phase.is_some() && outcome.is_none() && failure.is_none() {
                self.capture_loop(
                    &mut *source,
                    rate,
                    &mut recorder,
                    &mut pending,
                    &mut outcome,
                    &mut failure,
                    &mut cancelled,
                );
            }
        } else {
            if !self.send(VoiceEvent::Recording(generation)) {
                return; // receiver gone; dropping the source closes the device
            }
            self.capture_loop(
                &mut *source,
                rate,
                &mut recorder,
                &mut pending,
                &mut outcome,
                &mut failure,
                &mut cancelled,
            );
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
        self.capture_active.store(false, Ordering::SeqCst);
        // S20b stop tones ride the playback worker queue after
        // release (never over an active take or reply); a
        // cancelled take stays silent.
        if !cancelled && let (Some(tx), Some(samples)) = (&self.playback_tx, &self.beep_stop) {
            let _ = tx.try_send(PlaybackCommand::Beep {
                samples: samples.clone(),
                ack: command_cell(),
            });
        }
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
                        } else if matches!(trip_phase, Some(BargePhase::Playback))
                            && trip_spoken
                                .as_deref()
                                .is_some_and(|spoken| is_tts_echo(&text, spoken))
                        {
                            // S20c: the capture is the terminal
                            // hearing its own spoken reply, not
                            // the user. Discard it (release only,
                            // like a cancelled take).
                            self.send(VoiceEvent::Released(generation));
                            return;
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

    /// Feed source frames into the recorder until it ends the
    /// take, the source exhausts, or finish/cancel is signalled
    /// (the S20a take loop, shared by takes and post-trip barge
    /// captures).
    #[allow(clippy::too_many_arguments)]
    fn capture_loop(
        &self,
        source: &mut dyn AudioSource,
        rate: u32,
        recorder: &mut PttRecorder,
        pending: &mut Vec<i16>,
        outcome: &mut Option<CaptureResult>,
        failure: &mut Option<String>,
        cancelled: &mut bool,
    ) {
        loop {
            if self.cancel.load(Ordering::SeqCst) {
                *cancelled = true;
                return;
            }
            if self.finish.load(Ordering::SeqCst) {
                return;
            }
            let Some(frame) = source.next_frame() else {
                return; // scripted source exhausted: finalize in the caller
            };
            if frame.is_empty() {
                // Live device with nothing buffered yet: flags were
                // checked above and are rechecked next iteration.
                std::thread::sleep(POLL_PAUSE);
                continue;
            }
            if self.cancel.load(Ordering::SeqCst) {
                *cancelled = true;
                return;
            }
            let canonical = if rate == 0 || rate == SAMPLE_RATE {
                frame
            } else {
                match hermes_media::audio::resample_linear_i16(&frame, rate, SAMPLE_RATE) {
                    Ok(resampled) => resampled,
                    Err(e) => {
                        *failure = Some(format!("voice capture resample failed: {e}"));
                        return;
                    }
                }
            };
            pending.extend_from_slice(&canonical);
            while pending.len() >= FRAME_SAMPLES {
                if self.cancel.load(Ordering::SeqCst) {
                    *cancelled = true;
                    return;
                }
                let chunk: Vec<i16> = pending.drain(..FRAME_SAMPLES).collect();
                if let Some(result) = recorder.feed(&chunk) {
                    *outcome = Some(result);
                    return;
                }
            }
            if self.finish.load(Ordering::SeqCst) {
                return;
            }
        }
    }

    /// Monitoring phase (S20c): feed canonical frames to the
    /// calibrated barge detector (the speaking token is the
    /// transient playback flag) while keeping the configured
    /// pre-roll ring. On the first trip the detector is dropped
    /// (latch once), `Barge` then `Recording` are emitted, the
    /// recorder is seeded with the pre-roll, and the caller
    /// continues plain capture of the interrupting utterance.
    #[allow(clippy::too_many_arguments)]
    fn monitor_until_trip(
        &self,
        source: &mut dyn AudioSource,
        rate: u32,
        monitor: &BargeMonitorWorker,
        recorder: &mut PttRecorder,
        pending: &mut Vec<i16>,
        seed_outcome: &mut Option<CaptureResult>,
    ) -> MonitorExit {
        let generation = self.generation;
        let frame_ms = canonical_frame_ms();
        let mut detector = BargeDetector::new(monitor.config.clone(), frame_ms);
        let pre_roll_cap = (monitor.config.pre_roll_ms.div_ceil(frame_ms) as usize).max(1);
        let mut pre_roll: VecDeque<Vec<i16>> = VecDeque::new();
        loop {
            if self.cancel.load(Ordering::SeqCst) || self.finish.load(Ordering::SeqCst) {
                return MonitorExit::Retired;
            }
            let Some(frame) = source.next_frame() else {
                return MonitorExit::Retired;
            };
            if frame.is_empty() {
                std::thread::sleep(POLL_PAUSE);
                continue;
            }
            if self.cancel.load(Ordering::SeqCst) {
                return MonitorExit::Retired;
            }
            let canonical = if rate == 0 || rate == SAMPLE_RATE {
                frame
            } else {
                match hermes_media::audio::resample_linear_i16(&frame, rate, SAMPLE_RATE) {
                    Ok(resampled) => resampled,
                    Err(e) => {
                        return MonitorExit::Failed(format!("voice capture resample failed: {e}"));
                    }
                }
            };
            pending.extend_from_slice(&canonical);
            while pending.len() >= FRAME_SAMPLES {
                if self.cancel.load(Ordering::SeqCst) {
                    return MonitorExit::Retired;
                }
                let chunk: Vec<i16> = pending.drain(..FRAME_SAMPLES).collect();
                pre_roll.push_back(chunk.clone());
                while pre_roll.len() > pre_roll_cap {
                    pre_roll.pop_front();
                }
                let playing = monitor.speaking_token.load(Ordering::SeqCst) != 0;
                if let Some(phase) = detector.feed(&chunk, playing) {
                    monitor.tripped.store(true, Ordering::SeqCst);
                    let spoken = monitor
                        .spoken_reply
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone();
                    self.send(VoiceEvent::Barge(generation, phase));
                    self.send(VoiceEvent::Recording(generation));
                    for seed in pre_roll.iter() {
                        if let Some(result) = recorder.feed(seed) {
                            *seed_outcome = Some(result);
                            break;
                        }
                    }
                    return MonitorExit::Tripped(BargeTrip { phase, spoken });
                }
            }
            if self.finish.load(Ordering::SeqCst) {
                return MonitorExit::Retired;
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

    /// Playback sink double: delegates to a shared [`FakeSink`] so
    /// tests can inspect recorded samples, with a release gate
    /// controlling `is_playing` (the fake never drains on its own).
    struct SharedSink {
        inner: Arc<Mutex<hermes_voice::FakeSink>>,
        released: Arc<AtomicBool>,
        stops: Arc<AtomicUsize>,
    }

    impl hermes_voice::Playback for SharedSink {
        fn sample_rate(&self) -> u32 {
            self.inner.lock().expect("sink lock").sample_rate()
        }
        fn play_frame(&mut self, frame: &[i16]) -> hermes_voice::Result<()> {
            self.inner.lock().expect("sink lock").play_frame(frame)
        }
        fn stop(&mut self) {
            self.stops.fetch_add(1, Ordering::SeqCst);
            self.inner.lock().expect("sink lock").stop();
        }
        fn is_playing(&self) -> bool {
            self.inner.lock().expect("sink lock").is_playing()
                && !self.released.load(Ordering::SeqCst)
        }
    }

    /// TTS driver double: writes one PCM WAV reply under the
    /// private playback root, or fails when `fail` is set.
    struct FakeTtsDriver {
        calls: AtomicUsize,
        samples: Vec<i16>,
        fail: bool,
    }

    impl VoiceTtsDriver for FakeTtsDriver {
        fn synthesize_reply(
            &self,
            _ctx: Option<&SttContext>,
            _text: &str,
            audio_root: &Path,
            cancelled: &AtomicBool,
        ) -> Result<Vec<PathBuf>, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if cancelled.load(Ordering::SeqCst) {
                return Err("spoken reply cancelled".to_owned());
            }
            if self.fail {
                return Err("fake TTS provider unavailable".to_owned());
            }
            std::fs::create_dir_all(audio_root)
                .map_err(|e| format!("cannot create playback directory: {e}"))?;
            let wav = hermes_media::speech_wav::encode_mono_wav(&self.samples, SAMPLE_RATE)
                .map_err(|e| e.to_string())?;
            let path = audio_root.join("reply.wav");
            std::fs::write(&path, &wav)
                .map_err(|e| format!("cannot write spoken reply audio: {e}"))?;
            Ok(vec![path])
        }
    }

    fn wait_until(mut pred: impl FnMut() -> bool, what: &str) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !pred() {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn voice_completed_reply_plays_and_off_cuts_queue() {
        // Config parsing for the S20b knobs (defaults all/true/0.3).
        let defaults = voice_config_from_config(&serde_json::json!({}));
        assert_eq!(defaults.auto_tts_mode, AutoTtsMode::All);
        assert!(defaults.beep_enabled);
        assert_eq!(defaults.beep_volume, 0.3);
        let parsed = voice_config_from_config(&serde_json::json!({
            "voice": {"auto_tts_mode": "voice_only", "beep_enabled": false, "beep_volume": 0.7}
        }));
        assert_eq!(parsed.auto_tts_mode, AutoTtsMode::VoiceOnly);
        assert!(!parsed.beep_enabled);
        assert_eq!(parsed.beep_volume, 0.7);

        // Pure trigger table: failed/suppressed queue none; the
        // mode gates typed-origin turns.
        assert!(should_speak_reply(
            AutoTtsMode::All,
            true,
            Some("hi"),
            false,
            false
        ));
        assert!(should_speak_reply(
            AutoTtsMode::VoiceOnly,
            true,
            Some("hi"),
            true,
            false
        ));
        assert!(!should_speak_reply(
            AutoTtsMode::VoiceOnly,
            true,
            Some("hi"),
            false,
            false
        ));
        assert!(!should_speak_reply(
            AutoTtsMode::All,
            true,
            None,
            true,
            false
        ));
        assert!(!should_speak_reply(
            AutoTtsMode::All,
            true,
            Some("hi"),
            true,
            true
        ));
        assert!(!should_speak_reply(
            AutoTtsMode::All,
            false,
            Some("hi"),
            true,
            false
        ));
        assert!(!should_speak_reply(
            AutoTtsMode::All,
            true,
            Some("  "),
            true,
            false
        ));

        let samples: Vec<i16> = (0..480 * 4).map(|i| ((i % 7) as i16) * 100 - 300).collect();
        let shared = Shared::with_scripts(vec![tone_frames(10)]);
        let stt = FakeDriver::new("unused");
        let tts = Arc::new(FakeTtsDriver {
            calls: AtomicUsize::new(0),
            samples: samples.clone(),
            fail: false,
        });
        let sink_inner = Arc::new(Mutex::new(hermes_voice::FakeSink::new()));
        let released = Arc::new(AtomicBool::new(false));
        let stops = Arc::new(AtomicUsize::new(0));
        let sink_factory: SinkFactory = {
            let inner = Arc::clone(&sink_inner);
            let released = Arc::clone(&released);
            let stops = Arc::clone(&stops);
            Arc::new(move || {
                Ok(Box::new(SharedSink {
                    inner: Arc::clone(&inner),
                    released: Arc::clone(&released),
                    stops: Arc::clone(&stops),
                }) as Box<dyn hermes_voice::Playback + Send>)
            })
        };
        let home_dir = tempfile::tempdir().expect("tempdir");
        let home = home_dir.path().to_path_buf();
        let staging = tempfile::tempdir().expect("staging tempdir");
        let mut voice = TuiVoice::with_seams(
            tracked_factory(Arc::clone(&shared)),
            Arc::clone(&stt) as Arc<dyn VoiceSttDriver>,
            VadConfig::default(),
            staging.path().to_path_buf(),
        );
        voice.set_playback_seams(Arc::clone(&tts) as Arc<dyn VoiceTtsDriver>, sink_factory);
        voice
            .enable(
                home.clone(),
                serde_json::json!({"voice": {"auto_tts": true, "beep_enabled": false}}),
                ProfileSecrets::default(),
            )
            .expect("enable voice with fake drivers");
        voice.set_tts_enabled(true);
        assert!(voice.is_tts_enabled());
        let mut seen: Vec<VoiceEvent> = Vec::new();
        let played_suffix = |from: usize| -> Vec<i16> {
            sink_inner
                .lock()
                .expect("sink lock")
                .played_flat()
                .split_off(from)
        };

        // Failed and suppressed turns queue nothing.
        assert!(!voice.speak_reply(None, true, false));
        assert!(!voice.speak_reply(Some("reply"), true, true));
        assert_eq!(tts.calls.load(Ordering::SeqCst), 0, "no synthesis queued");

        // A completed unsuppressed typed-origin turn plays in
        // `all` mode: the fake PCM WAV reaches the sink verbatim.
        let gen_before = voice.current_generation();
        assert!(voice.speak_reply(Some("Hello from the terminal"), false, false));
        wait_until(
            || sink_inner.lock().expect("sink lock").played_flat() == samples,
            "reply samples played",
        );
        assert_eq!(tts.calls.load(Ordering::SeqCst), 1);
        assert!(voice.is_speaking(), "speaking while the sink holds audio");
        wait_for(
            &voice,
            &mut seen,
            |e| matches!(e, VoiceEvent::Speaking(g) if *g == gen_before),
        );
        // Natural completion once the sink drains.
        released.store(true, Ordering::SeqCst);
        wait_for(
            &voice,
            &mut seen,
            |e| matches!(e, VoiceEvent::PlaybackDone(g) if *g == gen_before),
        );
        wait_until(|| !voice.is_speaking(), "speaking clears after completion");
        // The private per-playback root is released afterwards.
        let audio_cache = home.join("cache").join("audio");
        wait_until(
            || {
                std::fs::read_dir(&audio_cache).is_ok_and(|mut entries| {
                    entries.all(|e| {
                        !e.expect("audio cache entry")
                            .file_name()
                            .to_string_lossy()
                            .starts_with("voice-playback-")
                    })
                })
            },
            "private playback root removed",
        );

        // `voice_only` mode: a typed-origin reply queues none, a
        // voice-origin reply still plays.
        voice.configure(
            home.clone(),
            serde_json::json!({"voice": {"auto_tts_mode": "voice_only", "beep_enabled": false}}),
            ProfileSecrets::default(),
        );
        let baseline = sink_inner.lock().expect("sink lock").played_flat().len();
        assert!(!voice.speak_reply(Some("typed reply"), false, false));
        assert_eq!(
            tts.calls.load(Ordering::SeqCst),
            1,
            "typed reply not synthesized"
        );
        assert_eq!(played_suffix(baseline), Vec::<i16>::new());

        // TTS failure surfaces as a voice error event and queues
        // no playback (rendered text is the caller's concern).
        let failing = Arc::new(FakeTtsDriver {
            calls: AtomicUsize::new(0),
            samples: Vec::new(),
            fail: true,
        });
        voice.set_playback_seams(Arc::clone(&failing) as Arc<dyn VoiceTtsDriver>, {
            let inner = Arc::clone(&sink_inner);
            let released = Arc::clone(&released);
            let stops = Arc::clone(&stops);
            Arc::new(move || {
                Ok(Box::new(SharedSink {
                    inner: Arc::clone(&inner),
                    released: Arc::clone(&released),
                    stops: Arc::clone(&stops),
                }) as Box<dyn hermes_voice::Playback + Send>)
            })
        });
        let gen_fail = voice.current_generation();
        assert!(voice.speak_reply(Some("voice reply"), true, false));
        wait_for(
            &voice,
            &mut seen,
            |e| matches!(e, VoiceEvent::Error(g, m) if *g == gen_fail && m.contains("fake TTS")),
        );
        assert!(!voice.is_speaking());

        // Mid-playback off: the sink is stopped at once and the
        // late completion is discarded (stale generation, no
        // PlaybackDone for it).
        voice.set_playback_seams(Arc::clone(&tts) as Arc<dyn VoiceTtsDriver>, {
            let inner = Arc::clone(&sink_inner);
            let released = Arc::clone(&released);
            let stops = Arc::clone(&stops);
            Arc::new(move || {
                Ok(Box::new(SharedSink {
                    inner: Arc::clone(&inner),
                    released: Arc::clone(&released),
                    stops: Arc::clone(&stops),
                }) as Box<dyn hermes_voice::Playback + Send>)
            })
        });
        voice.configure(
            home.clone(),
            serde_json::json!({"voice": {"auto_tts_mode": "all", "beep_enabled": false}}),
            ProfileSecrets::default(),
        );
        released.store(false, Ordering::SeqCst);
        let seen_before_off = seen.len();
        let gen_off = voice.current_generation();
        let baseline = sink_inner.lock().expect("sink lock").played_flat().len();
        assert!(voice.speak_reply(Some("long spoken reply"), true, false));
        wait_until(
            || sink_inner.lock().expect("sink lock").played_flat().len() > baseline,
            "playback started",
        );
        assert!(voice.is_speaking());
        let stops_before = stops.load(Ordering::SeqCst);
        voice.disable();
        assert!(
            voice.current_generation() > gen_off,
            "off invalidates generation"
        );
        wait_until(|| !voice.is_speaking(), "speaking clears on off");
        wait_until(
            || stops.load(Ordering::SeqCst) > stops_before,
            "off stops the sink immediately",
        );
        released.store(true, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(300));
        while let Ok(event) = voice
            .event_receiver()
            .recv_timeout(Duration::from_millis(50))
        {
            seen.push(event);
        }
        assert!(
            !seen[seen_before_off..]
                .iter()
                .any(|e| matches!(e, VoiceEvent::PlaybackDone(g) if *g == gen_off)),
            "late completion discarded after off: {seen:?}"
        );
        assert!(
            !voice.is_enabled() && !voice.is_tts_enabled(),
            "voice stays off after the cut"
        );
    }

    /// Source double that blocks at `gate_at` frames until the test
    /// opens the gate, so playback can start mid-stream (S20c).
    struct GatedSource {
        frames: Vec<Vec<i16>>,
        index: usize,
        gate_at: usize,
        open: Arc<AtomicBool>,
        shared: Arc<Shared>,
    }

    impl AudioSource for GatedSource {
        fn sample_rate(&self) -> u32 {
            SAMPLE_RATE
        }

        fn next_frame(&mut self) -> Option<Vec<i16>> {
            if self.index >= self.gate_at {
                let deadline = Instant::now() + Duration::from_secs(10);
                while !self.open.load(Ordering::SeqCst) && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
            let frame = self.frames.get(self.index).cloned();
            if frame.is_some() {
                self.index += 1;
            }
            if frame.as_ref().is_some_and(|f| !f.is_empty()) {
                self.shared.fed.fetch_add(1, Ordering::SeqCst);
            }
            frame
        }
    }

    impl Drop for GatedSource {
        fn drop(&mut self) {
            self.shared.live.fetch_sub(1, Ordering::SeqCst);
            self.shared.closed.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// One gated script: frames, gate index, gate flag.
    type GatedScript = (Vec<Vec<i16>>, usize, Arc<AtomicBool>);

    fn gated_factory(scripts: Vec<GatedScript>, shared: Arc<Shared>) -> SourceFactory {
        let queue: Arc<Mutex<VecDeque<GatedScript>>> = Arc::new(Mutex::new(scripts.into()));
        Arc::new(move || {
            let (frames, gate_at, open) = queue
                .lock()
                .expect("script lock")
                .pop_front()
                .expect("gated script");
            let live = shared.live.fetch_add(1, Ordering::SeqCst) + 1;
            shared.peak.fetch_max(live, Ordering::SeqCst);
            Ok(Box::new(GatedSource {
                frames,
                index: 0,
                gate_at,
                open,
                shared: Arc::clone(&shared),
            }) as Box<dyn AudioSource + Send>)
        })
    }

    /// STT double whose returned text the test switches between
    /// episodes (S20c echo vs distinct capture).
    struct MutableDriver {
        calls: AtomicUsize,
        text: Mutex<String>,
    }

    impl VoiceSttDriver for MutableDriver {
        fn probe(&self, _ctx: &SttContext) -> Result<(), String> {
            Ok(())
        }

        fn transcribe_take(
            &self,
            _ctx: Option<&SttContext>,
            _wav_path: &Path,
            _wav: &[u8],
            _prompt: Option<&str>,
            _cancelled: &AtomicBool,
        ) -> Result<String, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(self.text.lock().expect("text lock").clone())
        }
    }

    fn barge_script(quiet: usize, loud: usize, tail: usize) -> Vec<Vec<i16>> {
        let mut frames = vec![vec![0_i16; FRAME_SAMPLES]; quiet];
        frames.extend(tone_frames(loud));
        frames.extend(vec![vec![0_i16; FRAME_SAMPLES]; tail]);
        frames
    }

    fn fast_vad() -> VadConfig {
        VadConfig {
            silence_stop_ms: 300,
            ..VadConfig::default()
        }
    }

    /// One playback-phase barge episode (S20c tests): arm the
    /// monitor on a gated script, start spoken playback, open the
    /// gate on loud speech, and collect events to release. Returns
    /// the events, the monitor generation, and the generation
    /// afterwards (a playback trip must not bump it).
    fn run_barge_playback_episode(stt_text: &str, spoken: &str) -> (Vec<VoiceEvent>, u64, u64) {
        let shared = Arc::new(Shared::default());
        let open = Arc::new(AtomicBool::new(false));
        let factory = gated_factory(
            vec![(barge_script(20, 80, 30), 20, Arc::clone(&open))],
            Arc::clone(&shared),
        );
        let driver = Arc::new(MutableDriver {
            calls: AtomicUsize::new(0),
            text: Mutex::new(stt_text.to_owned()),
        });
        let samples: Vec<i16> = (0..480 * 4).map(|i| ((i % 7) as i16) * 100 - 300).collect();
        let tts = Arc::new(FakeTtsDriver {
            calls: AtomicUsize::new(0),
            samples,
            fail: false,
        });
        let sink_inner = Arc::new(Mutex::new(hermes_voice::FakeSink::new()));
        let released = Arc::new(AtomicBool::new(false));
        let stops = Arc::new(AtomicUsize::new(0));
        let sink_factory: SinkFactory = {
            let inner = Arc::clone(&sink_inner);
            let released = Arc::clone(&released);
            let stops = Arc::clone(&stops);
            Arc::new(move || {
                Ok(Box::new(SharedSink {
                    inner: Arc::clone(&inner),
                    released: Arc::clone(&released),
                    stops: Arc::clone(&stops),
                }) as Box<dyn hermes_voice::Playback + Send>)
            })
        };
        let home_dir = tempfile::tempdir().expect("tempdir");
        let home = home_dir.path().to_path_buf();
        let staging = tempfile::tempdir().expect("staging tempdir");
        let mut voice = TuiVoice::with_seams(
            factory,
            Arc::clone(&driver) as Arc<dyn VoiceSttDriver>,
            fast_vad(),
            staging.path().to_path_buf(),
        );
        voice.set_playback_seams(Arc::clone(&tts) as Arc<dyn VoiceTtsDriver>, sink_factory);
        voice
            .enable(
                home,
                serde_json::json!({"voice": {"auto_tts": true, "beep_enabled": false}}),
                ProfileSecrets::default(),
            )
            .expect("enable voice with fake drivers");
        voice.set_tts_enabled(true);
        let generation = voice.start_barge_monitor().expect("arm barge monitor");
        wait_fed(&shared, 20);
        assert!(
            voice.speak_reply(Some(spoken), true, false),
            "spoken reply queued"
        );
        wait_until(|| voice.is_speaking(), "playback speaking");
        open.store(true, Ordering::SeqCst);
        let mut seen: Vec<VoiceEvent> = Vec::new();
        drain_until_released(&voice, &mut seen, generation);
        let after = voice.current_generation();
        // Mirror the UI playback-phase handling: stop sound only.
        voice.stop_playback();
        assert!(!voice.is_speaking(), "playback stopped by barge");
        released.store(true, Ordering::SeqCst);
        (seen, generation, after)
    }

    #[test]
    fn barge_during_generation_cancels_only_owned_turn() {
        // Config parsing for the S20c knobs (defaults on/3.0/0.5).
        let defaults = voice_config_from_config(&serde_json::json!({}));
        assert!(defaults.barge_in);
        assert_eq!(defaults.barge_in_threshold_multiplier, 3.0);
        assert_eq!(defaults.barge_in_grace_seconds, 0.5);
        let parsed = voice_config_from_config(&serde_json::json!({
            "voice": {"barge_in": false, "barge_in_threshold_multiplier": 2.5, "barge_in_grace_seconds": 0.25}
        }));
        assert!(!parsed.barge_in);
        assert_eq!(parsed.barge_in_threshold_multiplier, 2.5);
        assert_eq!(parsed.barge_in_grace_seconds, 0.25);
        let bogus = voice_config_from_config(&serde_json::json!({
            "voice": {"barge_in_threshold_multiplier": "loud", "barge_in_grace_seconds": -1.0}
        }));
        assert!(bogus.barge_in);
        assert_eq!(bogus.barge_in_threshold_multiplier, 3.0);
        assert_eq!(bogus.barge_in_grace_seconds, 0.5);

        // Generation phase: quiet calibration, then sustained
        // speech trips exactly one barge for the armed generation;
        // the interrupting utterance is captured (with pre-roll)
        // and transcribed through the normal take path.
        let shared = Shared::with_scripts(vec![barge_script(20, 80, 40)]);
        let driver = Arc::new(MutableDriver {
            calls: AtomicUsize::new(0),
            text: Mutex::new("interrupt please".to_owned()),
        });
        let dir = tempfile::tempdir().expect("tempdir");
        let mut voice = TuiVoice::with_seams(
            tracked_factory(Arc::clone(&shared)),
            Arc::clone(&driver) as Arc<dyn VoiceSttDriver>,
            fast_vad(),
            dir.path().to_path_buf(),
        );
        voice
            .enable(
                dir.path().to_path_buf(),
                serde_json::json!({"voice": {"beep_enabled": false}}),
                ProfileSecrets::default(),
            )
            .expect("enable voice with fake drivers");
        let generation = voice.start_barge_monitor().expect("arm barge monitor");
        let mut seen: Vec<VoiceEvent> = Vec::new();
        drain_until_released(&voice, &mut seen, generation);
        let barges: Vec<&VoiceEvent> = seen
            .iter()
            .filter(|e| matches!(e, VoiceEvent::Barge(g, _) if *g == generation))
            .collect();
        assert_eq!(barges.len(), 1, "exactly one barge latch: {seen:?}");
        assert_eq!(
            barges[0],
            &VoiceEvent::Barge(generation, hermes_voice::BargePhase::Generation)
        );
        let transcripts: Vec<&VoiceEvent> = seen
            .iter()
            .filter(|e| matches!(e, VoiceEvent::Transcript(_, _)))
            .collect();
        assert_eq!(
            transcripts,
            vec![&VoiceEvent::Transcript(
                generation,
                "interrupt please".to_owned()
            )],
            "interrupting utterance transcribed once: {seen:?}"
        );
        assert_eq!(driver.calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            voice.current_generation(),
            generation,
            "worker never bumps the generation"
        );
        assert_eq!(shared.live.load(Ordering::SeqCst), 0, "device released");
        assert_eq!(shared.peak.load(Ordering::SeqCst), 1, "single mic owner");

        // Playback phase: stops sound only — the generation is
        // not bumped and no second barge fires for the episode.
        let (seen, generation, after) =
            run_barge_playback_episode("distinct words after playback", "a spoken reply");
        let barges: Vec<&VoiceEvent> = seen
            .iter()
            .filter(|e| matches!(e, VoiceEvent::Barge(g, _) if *g == generation))
            .collect();
        assert_eq!(barges.len(), 1, "exactly one playback barge: {seen:?}");
        assert_eq!(
            barges[0],
            &VoiceEvent::Barge(generation, hermes_voice::BargePhase::Playback)
        );
        assert_eq!(after, generation, "playback barge bumps no generation");
        assert!(
            seen.iter().any(|e| matches!(e, VoiceEvent::Transcript(g, t) if *g == generation && t == "distinct words after playback")),
            "interrupting utterance still transcribed: {seen:?}"
        );
    }

    #[test]
    fn barge_echo_does_not_submit() {
        // Pure echo policy (reconstruction of upstream similarity
        // 0.6 with a 10-character minimum fragment).
        let spoken = "the ferry leaves at nine in the morning";
        assert!(is_tts_echo(spoken, spoken), "verbatim echo");
        assert!(is_tts_echo("ferry leaves at nine", spoken), "fragment echo");
        assert!(
            is_tts_echo("The Ferry-Leaves at NINE in the morning!", spoken),
            "normalized echo"
        );
        assert!(
            !is_tts_echo("please book a taxi instead", spoken),
            "distinct capture"
        );
        assert!(!is_tts_echo("nine", spoken), "short fragment never echoes");
        assert!(!is_tts_echo(spoken, ""), "no spoken reply, no echo");

        // Playback capture matching the spoken reply is discarded:
        // the barge fires, but nothing is submitted.
        let (seen, generation, after) = run_barge_playback_episode(spoken, spoken);
        assert!(
            seen.iter().any(|e| matches!(e, VoiceEvent::Barge(g, hermes_voice::BargePhase::Playback) if *g == generation)),
            "playback barge fired: {seen:?}"
        );
        assert!(
            !seen
                .iter()
                .any(|e| matches!(e, VoiceEvent::Transcript(_, _))),
            "echo capture discarded, never submitted: {seen:?}"
        );
        assert_eq!(after, generation);

        // A distinct capture over playback submits normally.
        let (seen, generation, after) =
            run_barge_playback_episode("actually make it ten please", spoken);
        assert!(
            seen.iter().any(|e| matches!(e, VoiceEvent::Transcript(g, t) if *g == generation && t == "actually make it ten please")),
            "distinct capture submitted: {seen:?}"
        );
        assert_eq!(after, generation);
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

    #[test]
    fn voice_record_key_modified_esc_variants() {
        let cases = [
            ("alt+esc", "Alt+Esc", KeyModifiers::ALT),
            ("Alt+Escape", "Alt+Esc", KeyModifiers::ALT),
            ("ctrl+esc", "Ctrl+Esc", KeyModifiers::CONTROL),
            ("CONTROL+ESCAPE", "Ctrl+Esc", KeyModifiers::CONTROL),
            (
                "ctrl+alt+esc",
                "Ctrl+Alt+Esc",
                KeyModifiers::CONTROL | KeyModifiers::ALT,
            ),
            (
                "Alt+Ctrl+Escape",
                "Ctrl+Alt+Esc",
                KeyModifiers::CONTROL | KeyModifiers::ALT,
            ),
        ];
        for (raw, expected_label, mods) in cases {
            let parsed = parse_voice_record_key(raw)
                .unwrap_or_else(|| panic!("expected modified Esc to parse: {raw}"));
            assert_eq!(parsed.label(), expected_label, "label for {raw}");
            assert!(!parsed.is_space());
            let press = KeyEvent::new(KeyCode::Esc, mods);
            assert!(parsed.matches(&press), "press should match for {raw}");
            let mut repeat = press;
            repeat.kind = KeyEventKind::Repeat;
            assert!(!parsed.matches(&repeat), "repeat must not match for {raw}");
            let mut release = press;
            release.kind = KeyEventKind::Release;
            assert!(
                !parsed.matches(&release),
                "release must not match for {raw}"
            );
            assert!(
                !parsed.matches(&KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)),
                "bare Esc must never match {raw}"
            );
        }
        // Bare Esc / Escape and duplicate modifiers remain rejected.
        assert_eq!(parse_voice_record_key("esc"), None);
        assert_eq!(parse_voice_record_key("escape"), None);
        assert_eq!(parse_voice_record_key("ESC"), None);
        assert_eq!(parse_voice_record_key("alt+alt+esc"), None);
    }
}
