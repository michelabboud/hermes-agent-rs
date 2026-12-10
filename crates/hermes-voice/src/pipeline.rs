//! End-to-end chained voice pipeline over injected seams:
//! source → VAD + wake → (assistant turn) → playback + barge monitor.
//!
//! The pipeline is a pull-driven state machine — one `step()` consumes
//! one source frame — so tests drive synthetic streams deterministically
//! with no hardware, threads, or timers. The assistant turn itself
//! (STT/agent/TTS) is the caller's; the pipeline exposes the hooks the
//! Python CLI/gateway use:
//!
//! - `WakeWord` fires while `Idle` → `Listening` (wake turn start).
//! - VAD `SpeechStarted`/`UtteranceEnded` while listening are surfaced
//!   as events with the captured utterance frames (caller transcribes).
//! - `speak(frames)` plays assistant audio and arms the barge monitor
//!   for the whole turn; a barge trip stops playback, emits
//!   `Interrupted`, and returns the pipeline to `Listening` with the
//!   pre-roll capture (caller endpoints/transcribes it).

use crate::barge::{BargeConfig, BargeInterrupt, BargeMonitor};
use crate::error::Result;
use crate::playback::Playback;
use crate::source::AudioSource;
use crate::stats::{FRAME_SAMPLES, SAMPLE_RATE, frame_stats};
use crate::vad::{VadConfig, VadDetector, VadEvent};
use crate::wake::WakeWord;

/// Pipeline lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineState {
    /// Waiting for the wake word (or external `begin_listening`).
    Idle,
    /// Capturing an utterance (VAD endpointing active).
    Listening,
    /// Assistant turn running: playback + barge monitoring.
    Speaking,
}

/// Events emitted by [`VoicePipeline::step`].
#[derive(Debug, Clone, PartialEq)]
pub enum PipelineEvent {
    /// Wake word fired; an utterance capture follows.
    WakeDetected {
        /// Phrase/profile from the detector, when reported.
        phrase: Option<String>,
    },
    /// VAD confirmed speech.
    SpeechStarted {
        /// RMS of the confirming frame.
        rms: f64,
    },
    /// Utterance captured (endpointed). `frames` is every frame fed
    /// since listening began, flattened mono i16.
    UtteranceCaptured {
        /// Flattened utterance samples.
        samples: Vec<i16>,
        /// Peak frame RMS over the utterance.
        peak_rms: f64,
    },
    /// Listening timed out with no speech / cap hit without endpoint.
    ListeningEnded {
        /// VAD end reason spelling (`silence`, `no_speech`, `max`…).
        reason: String,
    },
    /// Barge-in tripped during speaking; playback was stopped and the
    /// pipeline is listening again with `captured` pre-roll.
    Interrupted {
        /// The barge interrupt detail.
        interrupt: BargeInterrupt,
    },
    /// Source exhausted while still active.
    SourceEnded,
}

/// Chained live-voice pipeline generic over source/wake/playback.
pub struct VoicePipeline<S: AudioSource, W: WakeWord, P: Playback> {
    source: S,
    wake: W,
    monitor: BargeMonitor<P>,
    vad: VadDetector,
    state: PipelineState,
    utterance: Vec<i16>,
    wake_armed: bool,
}

impl<S: AudioSource, W: WakeWord, P: Playback> VoicePipeline<S, W, P> {
    /// Pipeline at the canonical 30 ms frame size. `wake_armed` —
    /// whether the wake detector gates `Idle`; when false, call
    /// [`Self::begin_listening`] to capture directly (push-to-talk).
    pub fn new(
        source: S,
        wake: W,
        sink: P,
        vad_config: VadConfig,
        barge_config: BargeConfig,
        wake_armed: bool,
    ) -> Self {
        VoicePipeline {
            source,
            wake,
            monitor: BargeMonitor::new(barge_config, sink),
            vad: VadDetector::new(vad_config, 30),
            state: PipelineState::Idle,
            utterance: Vec::new(),
            wake_armed,
        }
    }

    /// Current state.
    pub fn state(&self) -> PipelineState {
        self.state
    }

    /// Borrow the source (tests inspect consumption).
    pub fn source(&self) -> &S {
        &self.source
    }

    /// Borrow the wake detector.
    pub fn wake(&self) -> &W {
        &self.wake
    }

    /// Borrow the playback sink inside the barge monitor.
    pub fn sink(&mut self) -> &mut P {
        self.monitor.sink()
    }

    /// Borrow the barge monitor (floor/trigger diagnostics).
    pub fn monitor(&self) -> &BargeMonitor<P> {
        &self.monitor
    }

    /// Enter listening directly (push-to-talk / post-wake capture):
    /// fresh VAD, empty utterance buffer.
    pub fn begin_listening(&mut self) {
        self.vad.reset();
        self.utterance.clear();
        self.state = PipelineState::Listening;
    }

    /// Go idle (wake word gates again when armed).
    pub fn go_idle(&mut self) {
        self.state = PipelineState::Idle;
        self.utterance.clear();
        if self.wake_armed {
            self.wake.reset();
        }
    }

    /// Play assistant frames and arm barge monitoring for the turn.
    /// Returns the frames queued (the sink decides pacing).
    pub fn speak(&mut self, frames: &[Vec<i16>]) -> Result<()> {
        self.monitor.sink().play_frames(frames)?;
        self.monitor.arm();
        self.state = PipelineState::Speaking;
        Ok(())
    }

    /// Playback finished normally: disarm barge, back to idle/listening.
    pub fn finish_speaking(&mut self) {
        self.monitor.disarm();
        self.state = PipelineState::Idle;
        self.utterance.clear();
    }

    /// Consume one source frame and advance the machine. Returns every
    /// event the frame produced (usually zero or one).
    pub fn step(&mut self) -> Vec<PipelineEvent> {
        let Some(frame) = self.source.next_frame() else {
            return vec![PipelineEvent::SourceEnded];
        };
        self.step_frame(&frame)
    }

    /// Advance with an explicit frame (same logic as [`Self::step`]
    /// without pulling the source).
    pub fn step_frame(&mut self, frame: &[i16]) -> Vec<PipelineEvent> {
        match self.state {
            PipelineState::Idle => {
                if self.wake_armed {
                    match self.wake.process(frame) {
                        Ok(true) => {
                            let phrase = self.wake.last_match().map(|(p, _)| p.to_string());
                            self.begin_listening();
                            vec![PipelineEvent::WakeDetected { phrase }]
                        }
                        Ok(false) => Vec::new(),
                        Err(_) => Vec::new(), // detector noise never panics the loop
                    }
                } else {
                    Vec::new()
                }
            }
            PipelineState::Listening => {
                self.utterance.extend_from_slice(frame);
                match self.vad.feed(frame) {
                    Some(VadEvent::SpeechStarted { rms, .. }) => {
                        vec![PipelineEvent::SpeechStarted { rms }]
                    }
                    Some(VadEvent::UtteranceEnded {
                        peak_rms,
                        reason,
                        frames,
                    }) => {
                        let _ = frames;
                        let samples = std::mem::take(&mut self.utterance);
                        self.state = PipelineState::Idle;
                        match reason {
                            crate::vad::UtteranceEnd::Silence if !samples.is_empty() => {
                                vec![PipelineEvent::UtteranceCaptured { samples, peak_rms }]
                            }
                            other => vec![PipelineEvent::ListeningEnded {
                                reason: format!("{other:?}"),
                            }],
                        }
                    }
                    None => Vec::new(),
                }
            }
            PipelineState::Speaking => {
                let playing = self.monitor.sink().is_playing();
                match self.monitor.feed(frame, playing) {
                    Some(interrupt) => {
                        // Back to listening with the pre-roll as the
                        // start of the interruption utterance.
                        self.vad.reset();
                        self.utterance = interrupt.captured.clone();
                        self.state = PipelineState::Listening;
                        vec![PipelineEvent::Interrupted { interrupt }]
                    }
                    None => Vec::new(),
                }
            }
        }
    }

    /// Drive until the source ends or `max_steps` frames were consumed;
    /// returns all events in order. Bounded — never loops forever on a
    /// live source.
    pub fn run(&mut self, max_steps: usize) -> Vec<PipelineEvent> {
        let mut events = Vec::new();
        for _ in 0..max_steps {
            let step_events = self.step();
            let ended = matches!(step_events.as_slice(), [PipelineEvent::SourceEnded]);
            events.extend(step_events);
            if ended {
                break;
            }
        }
        events
    }

    /// Source sample rate (frames are expected at this rate).
    pub fn source_rate(&self) -> u32 {
        self.source.sample_rate()
    }
}

/// Canonical frame sample count helper (480 at 16 kHz / 30 ms).
pub fn canonical_frame_samples() -> usize {
    FRAME_SAMPLES
}

/// RMS of a frame — re-exported convenience for pipeline callers.
pub fn frame_rms(frame: &[i16]) -> f64 {
    frame_stats(frame).rms
}

/// Whether the source rate is the canonical 16 kHz the pipeline maths
/// assumes (callers resample non-canonical sources upstream).
pub fn is_canonical_rate(rate: u32) -> bool {
    rate == SAMPLE_RATE
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::playback::FakeSink;
    use crate::source::FakeSource;
    use crate::synth;
    use crate::wake::FakeWakeWord;

    fn fast_vad() -> VadConfig {
        VadConfig {
            speech_confirm_ms: 90,
            dip_tolerance_ms: 90,
            silence_stop_ms: 150,
            max_wait_ms: 0,
            max_recording_ms: 0,
            ..VadConfig::default()
        }
    }

    fn fast_barge() -> BargeConfig {
        BargeConfig {
            calibration_ms: 150,
            sustained_ms: 150,
            grace_ms: 90,
            pre_roll_ms: 300,
            ..BargeConfig::default()
        }
    }

    fn pipe(
        frames: Vec<Vec<i16>>,
        wake_armed: bool,
    ) -> VoicePipeline<FakeSource, FakeWakeWord, FakeSink> {
        VoicePipeline::new(
            FakeSource::new(frames, 0),
            FakeWakeWord::new("hey hermes"),
            FakeSink::new(),
            fast_vad(),
            fast_barge(),
            wake_armed,
        )
    }

    #[test]
    fn wake_then_utterance_capture_flow() {
        let mut frames = synth::silence_run(3);
        frames.extend(synth::tone_run(440.0, 8000, 3)); // wake streak fires
        frames.extend(synth::tone_run(300.0, 9000, 4)); // utterance speech
        frames.extend(synth::silence_run(5)); // endpoint
        let mut p = pipe(frames, true);
        let events = p.run(100);
        // First event: wake detected (after 3 loud frames of 3+3... the
        // detector sees silence x3 then tone: fires on 3rd tone frame).
        assert!(
            matches!(events[0], PipelineEvent::WakeDetected { .. }),
            "{events:?}"
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, PipelineEvent::SpeechStarted { .. }))
        );
        let captured = events.iter().find_map(|e| match e {
            PipelineEvent::UtteranceCaptured { samples, peak_rms } => {
                Some((samples.clone(), *peak_rms))
            }
            _ => None,
        });
        let (samples, peak) = captured.expect("utterance captured");
        assert!(!samples.is_empty());
        assert!(peak > 5000.0);
        assert_eq!(p.state(), PipelineState::Idle);
    }

    #[test]
    fn push_to_talk_without_wake() {
        let mut frames = synth::tone_run(300.0, 9000, 4);
        frames.extend(synth::silence_run(5));
        let mut p = pipe(frames, false);
        p.begin_listening();
        let events = p.run(50);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, PipelineEvent::SpeechStarted { .. }))
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, PipelineEvent::UtteranceCaptured { .. }))
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, PipelineEvent::SourceEnded))
        );
    }

    #[test]
    fn barge_in_while_speaking_returns_to_listening() {
        // Script: calibration quiet, then user loud speech over playback.
        let mut frames = synth::dc_run(100, 5);
        frames.extend(synth::dc_run(6000, 12));
        frames.extend(synth::tone_run(300.0, 9000, 4));
        frames.extend(synth::silence_run(5));
        let mut p = pipe(frames, false);
        // Assistant speaks queued audio; monitor armed by speak().
        p.speak(&[synth::tone_frame(440.0, 4000)]).unwrap();
        assert_eq!(p.state(), PipelineState::Speaking);
        let mut interrupted = None;
        for _ in 0..30 {
            for e in p.step() {
                if let PipelineEvent::Interrupted { interrupt } = e {
                    interrupted = Some(interrupt);
                }
            }
            if interrupted.is_some() {
                break;
            }
        }
        let interrupt = interrupted.expect("barge-in must trip");
        assert_eq!(interrupt.phase, crate::barge::BargePhase::Playback);
        assert_eq!(p.state(), PipelineState::Listening);
        assert_eq!(p.sink().stop_calls, 1);
        assert!(!interrupt.captured.is_empty());
        // The following scripted speech+silence endpoints as utterance.
        let events = p.run(50);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, PipelineEvent::UtteranceCaptured { .. })),
            "{events:?}"
        );
    }

    #[test]
    fn speaking_without_barge_finishes_to_idle() {
        let mut frames = synth::dc_run(120, 5);
        frames.extend(synth::dc_run(1200, 10)); // bleed only
        let mut p = pipe(frames, false);
        p.speak(&[synth::tone_frame(440.0, 4000)]).unwrap();
        let events = p.run(100);
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, PipelineEvent::Interrupted { .. }))
        );
        p.finish_speaking();
        assert_eq!(p.state(), PipelineState::Idle);
        assert_eq!(p.monitor().state(), crate::barge::BargeState::Idle);
    }

    #[test]
    fn idle_silence_produces_no_events_until_source_ends() {
        let mut p = pipe(synth::silence_run(4), true);
        let events = p.run(100);
        assert_eq!(events, vec![PipelineEvent::SourceEnded]);
        assert_eq!(p.state(), PipelineState::Idle);
    }

    #[test]
    fn run_is_bounded_by_max_steps() {
        let mut p = pipe(synth::silence_run(1000), true);
        let events = p.run(7);
        // 7 steps consumed, no SourceEnded yet.
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, PipelineEvent::SourceEnded))
        );
        assert_eq!(p.source().remaining(), 993);
    }

    #[test]
    fn canonical_helpers() {
        assert_eq!(canonical_frame_samples(), 480);
        assert_eq!(frame_rms(&synth::dc_frame(250)), 250.0);
        assert!(is_canonical_rate(16_000));
        assert!(!is_canonical_rate(44_100));
    }

    #[test]
    fn step_frame_empty_frame_safe_in_listening() {
        let mut p = pipe(vec![], false);
        p.begin_listening();
        assert!(p.step_frame(&[]).is_empty());
        assert_eq!(p.state(), PipelineState::Listening);
    }
}
