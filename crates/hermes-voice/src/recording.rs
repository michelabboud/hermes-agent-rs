//! Push-to-talk recording policy over the shared VAD.
//!
//! Ports the Python `AudioRecorder` tracking (`speech/voice/mode.py`):
//! frames arrive as canonical 16 kHz 30 ms blocks, speech is confirmed
//! only after a sustained 300 ms streak (300 ms dip tolerance), the
//! take ends after 3 s of silence, after 15 s with no speech, or at
//! the configured duration cap (120 s by default). A rolling 300 ms
//! pre-roll is kept so the confirmed take starts at the onset instead
//! of the confirmation point. Takes shorter than 0.3 s or whose peak
//! RMS never reached the silence threshold are discarded as
//! [`CaptureResult::NoSpeech`], mirroring the Python `stop()` checks.
//! Recording is additionally bounded at 10 minutes even when the
//! caller disables the lower duration cap. No hardware lives here:
//! callers feed frames and read at most one result per take.

use std::collections::VecDeque;

use crate::stats::{FRAME_MS, SAMPLE_RATE, frame_stats};
use crate::vad::{VadConfig, VadDetector, VadEvent};

/// Pre-roll kept before confirmation (ms).
const PRE_ROLL_MS: usize = 300;
/// Hard recording bound (ms), applied even when the configured
/// duration cap is disabled or set higher.
const HARD_CAP_MS: u32 = 600_000;

/// Outcome of one push-to-talk take.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureResult {
    /// Confirmed speech as mono 16 kHz PCM samples.
    Audio(Vec<i16>),
    /// No confirmed speech (timeout, too short, or too quiet).
    NoSpeech,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Waiting for confirmed speech; only the pre-roll is retained.
    Waiting,
    /// Speech confirmed; frames accumulate into the take buffer.
    Speaking,
    /// Take finished; latched until the recorder is dropped.
    Done,
}

/// Stateful push-to-talk recorder. Feed canonical 30 ms frames with
/// [`Self::feed`]; the take ends with exactly one
/// [`CaptureResult`], after which further feeds yield `None`.
/// [`Self::finish`] forces the same one-shot ending.
#[derive(Debug, Clone)]
pub struct PttRecorder {
    config: VadConfig,
    vad: VadDetector,
    phase: Phase,
    /// Most recent pre-confirmation frames, capped at the pre-roll.
    pre_roll: VecDeque<Vec<i16>>,
    pre_roll_samples: usize,
    /// Confirmed take audio (pre-roll plus everything since).
    buffer: Vec<i16>,
    /// Loudest frame RMS seen this take.
    peak_rms: f64,
    frames_fed: u64,
}

impl PttRecorder {
    /// New recorder for one take. The VAD runs energy-only
    /// (`max_zcr = 1.0`) for Python recorder parity, leaving other
    /// VAD callers' defaults intact. The duration cap is clamped to
    /// the 10-minute hard bound when disabled or set above it.
    pub fn new(mut config: VadConfig) -> Self {
        config.max_zcr = 1.0;
        if config.max_recording_ms == 0 || config.max_recording_ms > HARD_CAP_MS {
            config.max_recording_ms = HARD_CAP_MS;
        }
        let vad = VadDetector::new(config.clone(), FRAME_MS);
        PttRecorder {
            config,
            vad,
            phase: Phase::Waiting,
            pre_roll: VecDeque::new(),
            pre_roll_samples: 0,
            buffer: Vec::new(),
            peak_rms: 0.0,
            frames_fed: 0,
        }
    }

    fn pre_roll_cap_samples(&self) -> usize {
        SAMPLE_RATE as usize * PRE_ROLL_MS / 1000
    }

    fn hard_cap_frames(&self) -> u64 {
        self.config.blocks(HARD_CAP_MS, FRAME_MS).max(1)
    }

    /// End the take once: confirmed, long-enough, loud-enough audio
    /// becomes [`CaptureResult::Audio`]; anything else is
    /// [`CaptureResult::NoSpeech`].
    fn finalize(&mut self) -> CaptureResult {
        self.phase = Phase::Done;
        self.pre_roll.clear();
        self.pre_roll_samples = 0;
        // 0.3 s of canonical 16 kHz audio; duration is checked in
        // samples so short non-canonical frames cannot sneak under.
        let min_samples = SAMPLE_RATE as usize * 300 / 1000;
        let confirmed = self.vad.is_speaking() || !self.buffer.is_empty();
        if confirmed
            && self.buffer.len() >= min_samples
            && self.peak_rms >= self.config.silence_rms_threshold
        {
            CaptureResult::Audio(std::mem::take(&mut self.buffer))
        } else {
            self.buffer.clear();
            CaptureResult::NoSpeech
        }
    }

    /// Feed one canonical frame. Returns the take result exactly
    /// once (on silence-stop, no-speech timeout, or cap) and `None`
    /// before that and on every call after.
    pub fn feed(&mut self, frame: &[i16]) -> Option<CaptureResult> {
        if self.phase == Phase::Done {
            return None;
        }
        self.frames_fed += 1;
        let rms = frame_stats(frame).rms;
        if rms > self.peak_rms {
            self.peak_rms = rms;
        }
        match self.phase {
            Phase::Waiting => {
                self.pre_roll.push_back(frame.to_vec());
                self.pre_roll_samples += frame.len();
                let cap = self.pre_roll_cap_samples();
                while self.pre_roll_samples > cap {
                    match self.pre_roll.pop_front() {
                        Some(old) => self.pre_roll_samples -= old.len(),
                        None => break,
                    }
                }
            }
            Phase::Speaking => self.buffer.extend_from_slice(frame),
            Phase::Done => return None,
        }
        match self.vad.feed(frame) {
            Some(VadEvent::SpeechStarted { .. }) => {
                self.phase = Phase::Speaking;
                for pre in self.pre_roll.drain(..) {
                    self.buffer.extend_from_slice(&pre);
                }
                self.pre_roll_samples = 0;
                if self.frames_fed >= self.hard_cap_frames() {
                    Some(self.finalize())
                } else {
                    None
                }
            }
            Some(VadEvent::UtteranceEnded { .. }) => Some(self.finalize()),
            None => {
                if self.frames_fed >= self.hard_cap_frames() {
                    Some(self.finalize())
                } else {
                    None
                }
            }
        }
    }

    /// Forced stop: returns the captured result once (confirmed
    /// speech as audio, otherwise no-speech), then no events.
    pub fn finish(&mut self) -> Option<CaptureResult> {
        if self.phase == Phase::Done {
            return None;
        }
        Some(self.finalize())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth;

    #[test]
    fn ptt_keeps_confirmed_audio_and_discards_silence() {
        // 15 s of quiet with no speech yields NoSpeech.
        let mut rec = PttRecorder::new(VadConfig::default());
        let mut result = None;
        for frame in synth::silence_run(500) {
            if let Some(r) = rec.feed(&frame) {
                assert!(result.is_none(), "only one result per take");
                result = Some(r);
            }
        }
        assert_eq!(result, Some(CaptureResult::NoSpeech));
        // Late frames after the take ended yield nothing.
        assert_eq!(rec.feed(&synth::tone_frame(440.0, 8000)), None);
        assert_eq!(rec.finish(), None);

        // 0.33 s of confirmed tone followed by 3 s of silence yields
        // exactly one PCM result carrying the tone.
        let mut rec = PttRecorder::new(VadConfig::default());
        let mut result = None;
        for frame in synth::tone_run(440.0, 8000, 11) {
            assert_eq!(rec.feed(&frame), None, "no result during the tone");
        }
        for frame in synth::silence_run(100) {
            if let Some(r) = rec.feed(&frame) {
                assert!(result.is_none(), "only one result per take");
                result = Some(r);
            }
        }
        match result {
            Some(CaptureResult::Audio(pcm)) => {
                assert!(
                    pcm.len() >= 4800,
                    "confirmed 0.33 s audio kept, len={}",
                    pcm.len()
                );
                assert!(pcm.iter().any(|s| s.abs() > 1000), "tone samples kept");
            }
            other => panic!("expected one PCM result, got {other:?}"),
        }
        // Late feed and forced stop after completion yield nothing.
        assert_eq!(rec.feed(&synth::silence_frame()), None);
        assert_eq!(rec.finish(), None);
    }

    #[test]
    fn ptt_finish_returns_captured_speech_once() {
        // Forced stop during confirmed speech returns the take once.
        let mut rec = PttRecorder::new(VadConfig::default());
        for frame in synth::tone_run(440.0, 8000, 11) {
            assert_eq!(rec.feed(&frame), None);
        }
        match rec.finish() {
            Some(CaptureResult::Audio(pcm)) => {
                assert!(pcm.len() >= 4800, "len={}", pcm.len());
            }
            other => panic!("expected captured speech, got {other:?}"),
        }
        assert_eq!(rec.finish(), None);
        assert_eq!(rec.feed(&synth::tone_frame(440.0, 8000)), None);

        // Forced stop before confirmation is too short: NoSpeech once.
        let mut rec = PttRecorder::new(VadConfig::default());
        for frame in synth::tone_run(440.0, 8000, 2) {
            assert_eq!(rec.feed(&frame), None);
        }
        assert_eq!(rec.finish(), Some(CaptureResult::NoSpeech));
        assert_eq!(rec.finish(), None);
    }
}
