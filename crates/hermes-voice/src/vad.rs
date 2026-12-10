//! Voice-activity detection over 30 ms mono 16 kHz frames.
//!
//! Ports the Python recorder speech tracking (`mode.py` `AudioRecorder`):
//! speech is *confirmed* only after sustained energy above the silence
//! threshold (default 0.3 s), tolerating short dips; once speaking, the
//! utterance ends after sustained quiet (default 3.0 s), and resumed
//! speech must again sustain briefly before it resets the silence timer.
//! A frame counts as voice when RMS energy exceeds the threshold **and**
//! its zero-crossing rate stays in the speech band — broadband noise
//! bursts (ZCR near 0.5) therefore never confirm speech by themselves.
//!
//! All durations are configured in milliseconds and converted to frame
//! counts against the actual frame length fed in, so any chunking works.
//! The detector is pure: feed frames, read events. Empty frames are
//! treated as quiet, never as errors or panics.

use crate::stats::{FrameStats, frame_stats};

/// Why an utterance ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UtteranceEnd {
    /// Sustained quiet after speech (the normal endpoint).
    Silence,
    /// No speech was confirmed within `max_wait_ms`.
    NoSpeechTimeout,
    /// Hard cap (`max_recording_ms`) elapsed.
    MaxDuration,
}

/// Events emitted by [`VadDetector::feed`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VadEvent {
    /// Speech confirmed (sustained voice energy after dip tolerance).
    SpeechStarted {
        /// Frame index (since detector start/reset) of confirmation.
        frame_index: u64,
        /// RMS of the confirming frame.
        rms: f64,
    },
    /// The utterance ended. `frames` counts fed frames since
    /// confirmation (including the confirming frame); `peak_rms` is the
    /// loudest frame RMS seen since confirmation.
    UtteranceEnded {
        /// Frames fed since speech was confirmed.
        frames: u64,
        /// Peak frame RMS since confirmation.
        peak_rms: f64,
        /// Why it ended.
        reason: UtteranceEnd,
    },
}

/// Tunables for [`VadDetector`]. Defaults mirror Python voice recording
/// (`silence_threshold=200`, confirm 0.3 s, dip tolerance 0.3 s,
/// silence stop 3.0 s, no-speech wait 15 s).
#[derive(Debug, Clone, PartialEq)]
pub struct VadConfig {
    /// RMS energy floor for a voice frame (Python default 200).
    pub silence_rms_threshold: f64,
    /// Max zero-crossing rate (per sample) for a voice frame. Speech at
    /// 16 kHz sits well below this; white noise (~0.5) is excluded.
    /// Set to 1.0 for energy-only detection.
    pub max_zcr: f64,
    /// Sustained voice (ms) required to confirm speech / reset the
    /// silence timer after a pause.
    pub speech_confirm_ms: u32,
    /// Dip (ms) tolerated while confirming speech before the streak resets.
    pub dip_tolerance_ms: u32,
    /// Sustained quiet (ms) after speech that ends the utterance.
    pub silence_stop_ms: u32,
    /// Max wait (ms) for confirmed speech; 0 disables.
    pub max_wait_ms: u32,
    /// Hard cap (ms) on a confirmed utterance; 0 disables.
    pub max_recording_ms: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        VadConfig {
            silence_rms_threshold: 200.0,
            max_zcr: 0.40,
            speech_confirm_ms: 300,
            dip_tolerance_ms: 300,
            silence_stop_ms: 3_000,
            max_wait_ms: 15_000,
            max_recording_ms: 120_000,
        }
    }
}

impl VadConfig {
    /// Frame count for a millisecond duration at `frame_ms` per frame.
    pub fn blocks(&self, ms: u32, frame_ms: u32) -> u64 {
        if frame_ms == 0 || ms == 0 {
            return 0;
        }
        u64::from(ms).div_ceil(u64::from(frame_ms)).max(1)
    }

    /// Whether a frame is voice: energy above threshold and ZCR in band.
    pub fn is_voice(&self, stats: &FrameStats) -> bool {
        stats.rms > self.silence_rms_threshold && stats.zcr <= self.max_zcr
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Waiting for confirmed speech.
    Waiting,
    /// Speech confirmed; tracking hangover/silence.
    Speaking,
    /// Utterance ended; latched until `reset`.
    Done,
}

/// Stateful VAD. One instance tracks one utterance.
#[derive(Debug, Clone)]
pub struct VadDetector {
    config: VadConfig,
    frame_ms: u32,
    phase: Phase,
    frame_index: u64,
    /// Consecutive-ish voice streak while waiting (dips tolerated).
    voice_streak: u64,
    /// Current dip length inside the confirming streak.
    dip_streak: u64,
    /// Quiet frames since speech (with resume-confirmation pending).
    quiet_streak: u64,
    /// Voice frames needed to reset `quiet_streak` once speaking.
    resume_streak: u64,
    /// Frames since confirmation (for max-duration cap).
    speaking_frames: u64,
    peak_rms: f64,
}

impl VadDetector {
    /// New detector. `frame_ms` is the duration of each fed frame
    /// (30 for canonical 480-sample frames); 0 falls back to 30.
    pub fn new(config: VadConfig, frame_ms: u32) -> Self {
        VadDetector {
            frame_ms: if frame_ms == 0 { 30 } else { frame_ms },
            config,
            phase: Phase::Waiting,
            frame_index: 0,
            voice_streak: 0,
            dip_streak: 0,
            quiet_streak: 0,
            resume_streak: 0,
            speaking_frames: 0,
            peak_rms: 0.0,
        }
    }

    /// The config this detector runs with.
    pub fn config(&self) -> &VadConfig {
        &self.config
    }

    /// True once speech has been confirmed and not yet ended.
    pub fn is_speaking(&self) -> bool {
        self.phase == Phase::Speaking
    }

    /// True after the utterance ended (latched until `reset`).
    pub fn is_done(&self) -> bool {
        self.phase == Phase::Done
    }

    /// Restart for a new utterance.
    pub fn reset(&mut self) {
        *self = VadDetector::new(self.config.clone(), self.frame_ms);
    }

    fn end(&mut self, reason: UtteranceEnd) -> VadEvent {
        self.phase = Phase::Done;
        VadEvent::UtteranceEnded {
            frames: self.speaking_frames,
            peak_rms: self.peak_rms,
            reason,
        }
    }

    /// Feed one frame; returns an event when speech starts or ends.
    pub fn feed(&mut self, samples: &[i16]) -> Option<VadEvent> {
        self.feed_stats(&frame_stats(samples))
    }

    /// Feed precomputed frame statistics (same logic as [`Self::feed`]).
    pub fn feed_stats(&mut self, stats: &FrameStats) -> Option<VadEvent> {
        if self.phase == Phase::Done {
            return None;
        }
        self.frame_index += 1;
        let cfg = &self.config;
        let fm = self.frame_ms;
        let voice = cfg.is_voice(stats);
        match self.phase {
            Phase::Waiting => {
                let confirm = cfg.blocks(cfg.speech_confirm_ms, fm).max(1);
                let dip_max = cfg.blocks(cfg.dip_tolerance_ms, fm);
                if voice {
                    self.voice_streak += 1;
                    self.dip_streak = 0;
                } else if self.voice_streak > 0 {
                    self.dip_streak += 1;
                    if self.dip_streak > dip_max {
                        self.voice_streak = 0;
                        self.dip_streak = 0;
                    }
                }
                if self.voice_streak >= confirm {
                    self.phase = Phase::Speaking;
                    self.speaking_frames = 1;
                    self.peak_rms = stats.rms;
                    self.quiet_streak = 0;
                    self.resume_streak = 0;
                    return Some(VadEvent::SpeechStarted {
                        frame_index: self.frame_index,
                        rms: stats.rms,
                    });
                }
                let max_wait = cfg.blocks(cfg.max_wait_ms, fm);
                if max_wait > 0 && self.frame_index >= max_wait {
                    return Some(self.end(UtteranceEnd::NoSpeechTimeout));
                }
                None
            }
            Phase::Speaking => {
                self.speaking_frames += 1;
                if stats.rms > self.peak_rms {
                    self.peak_rms = stats.rms;
                }
                let confirm = cfg.blocks(cfg.speech_confirm_ms, fm).max(1);
                if voice {
                    self.resume_streak += 1;
                    if self.quiet_streak > 0 && self.resume_streak >= confirm {
                        // Resumed speech sustained: reset the silence timer
                        // (mirrors the Python mirrored-dip logic).
                        self.quiet_streak = 0;
                        self.resume_streak = 0;
                    }
                } else {
                    self.quiet_streak += 1;
                    self.resume_streak = 0;
                }
                let max_rec = cfg.blocks(cfg.max_recording_ms, fm);
                if max_rec > 0 && self.speaking_frames >= max_rec {
                    return Some(self.end(UtteranceEnd::MaxDuration));
                }
                let stop = cfg.blocks(cfg.silence_stop_ms, fm).max(1);
                if self.quiet_streak >= stop {
                    return Some(self.end(UtteranceEnd::Silence));
                }
                None
            }
            Phase::Done => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth;

    fn fast_config() -> VadConfig {
        // 30 ms frames: confirm 3, dip 3, silence-stop 5, no max-wait.
        VadConfig {
            silence_rms_threshold: 200.0,
            max_zcr: 0.40,
            speech_confirm_ms: 90,
            dip_tolerance_ms: 90,
            silence_stop_ms: 150,
            max_wait_ms: 0,
            max_recording_ms: 0,
        }
    }

    #[test]
    fn silence_never_starts_speech() {
        let mut vad = VadDetector::new(fast_config(), 30);
        for _ in 0..50 {
            assert_eq!(vad.feed(&synth::silence_frame()), None);
        }
        assert!(!vad.is_speaking());
        assert!(!vad.is_done());
    }

    #[test]
    fn tone_confirms_after_sustained_streak() {
        let mut vad = VadDetector::new(fast_config(), 30);
        let tone = synth::tone_frame(440.0, 8000);
        assert_eq!(vad.feed(&tone), None);
        assert_eq!(vad.feed(&tone), None);
        match vad.feed(&tone) {
            Some(VadEvent::SpeechStarted { frame_index, rms }) => {
                assert_eq!(frame_index, 3);
                assert!(rms > 5000.0);
            }
            other => panic!("expected SpeechStarted, got {other:?}"),
        }
        assert!(vad.is_speaking());
    }

    #[test]
    fn short_no_announcement_burst_does_not_confirm() {
        // 2 loud frames then quiet: below the 3-frame confirm.
        let mut vad = VadDetector::new(fast_config(), 30);
        let tone = synth::tone_frame(440.0, 8000);
        assert_eq!(vad.feed(&tone), None);
        assert_eq!(vad.feed(&tone), None);
        for _ in 0..10 {
            assert_eq!(vad.feed(&synth::silence_frame()), None);
        }
        assert!(!vad.is_speaking());
    }

    #[test]
    fn dip_within_tolerance_still_confirms() {
        let mut vad = VadDetector::new(fast_config(), 30);
        let tone = synth::tone_frame(440.0, 8000);
        let quiet = synth::silence_frame();
        vad.feed(&tone);
        vad.feed(&quiet); // dip 1 of 3 tolerated
        vad.feed(&tone);
        match vad.feed(&tone) {
            Some(VadEvent::SpeechStarted { .. }) => {}
            other => panic!("expected SpeechStarted after dip, got {other:?}"),
        }
    }

    #[test]
    fn dip_beyond_tolerance_resets_streak() {
        let mut vad = VadDetector::new(fast_config(), 30);
        let tone = synth::tone_frame(440.0, 8000);
        let quiet = synth::silence_frame();
        vad.feed(&tone);
        vad.feed(&tone);
        for _ in 0..4 {
            vad.feed(&quiet); // exceeds dip tolerance (3)
        }
        // Streak was reset: need 3 fresh loud frames.
        assert_eq!(vad.feed(&tone), None);
        assert_eq!(vad.feed(&tone), None);
        assert!(matches!(
            vad.feed(&tone),
            Some(VadEvent::SpeechStarted { .. })
        ));
    }

    #[test]
    fn noise_burst_rejected_by_zcr() {
        let mut vad = VadDetector::new(fast_config(), 30);
        for frame in synth::noise_run(12000, 10, 7) {
            assert_eq!(vad.feed(&frame), None, "noise must not confirm speech");
        }
        assert!(!vad.is_speaking());
        // Energy-only mode (max_zcr=1) accepts the same noise energy.
        let mut cfg = fast_config();
        cfg.max_zcr = 1.0;
        let mut vad2 = VadDetector::new(cfg, 30);
        let mut started = false;
        for frame in synth::noise_run(12000, 10, 7) {
            if vad2.feed(&frame).is_some() {
                started = true;
            }
        }
        assert!(started);
    }

    #[test]
    fn edge_level_at_threshold_is_quiet() {
        // DC at exactly the threshold: rms == threshold is NOT > threshold.
        let mut vad = VadDetector::new(fast_config(), 30);
        for _ in 0..5 {
            assert_eq!(vad.feed(&synth::dc_frame(200)), None);
        }
        // Just above confirms.
        let mut vad2 = VadDetector::new(fast_config(), 30);
        vad2.feed(&synth::dc_frame(201));
        vad2.feed(&synth::dc_frame(201));
        assert!(matches!(
            vad2.feed(&synth::dc_frame(201)),
            Some(VadEvent::SpeechStarted { .. })
        ));
    }

    #[test]
    fn utterance_ends_after_sustained_silence() {
        let mut vad = VadDetector::new(fast_config(), 30);
        let tone = synth::tone_frame(300.0, 9000);
        for _ in 0..3 {
            vad.feed(&tone);
        }
        assert!(vad.is_speaking());
        let quiet = synth::silence_frame();
        for _ in 0..4 {
            assert_eq!(vad.feed(&quiet), None);
        }
        match vad.feed(&quiet) {
            Some(VadEvent::UtteranceEnded {
                frames,
                peak_rms,
                reason,
            }) => {
                assert_eq!(reason, UtteranceEnd::Silence);
                assert!(peak_rms > 5000.0);
                assert!(frames >= 3);
            }
            other => panic!("expected UtteranceEnded, got {other:?}"),
        }
        assert!(vad.is_done());
        // Latched: further frames emit nothing until reset.
        assert_eq!(vad.feed(&tone), None);
        vad.reset();
        assert!(!vad.is_done());
        assert!(!vad.is_speaking());
    }

    #[test]
    fn brief_pause_does_not_end_utterance() {
        let mut vad = VadDetector::new(fast_config(), 30);
        let tone = synth::tone_frame(300.0, 9000);
        let quiet = synth::silence_frame();
        for _ in 0..3 {
            vad.feed(&tone);
        }
        for _ in 0..4 {
            assert_eq!(vad.feed(&quiet), None); // 4 < silence_stop 5
        }
        // Resume speech sustained: silence timer resets.
        for _ in 0..3 {
            assert_eq!(vad.feed(&tone), None);
        }
        assert!(vad.is_speaking());
        for _ in 0..4 {
            assert_eq!(vad.feed(&quiet), None);
        }
        assert!(matches!(
            vad.feed(&quiet),
            Some(VadEvent::UtteranceEnded {
                reason: UtteranceEnd::Silence,
                ..
            })
        ));
    }

    #[test]
    fn no_speech_timeout_and_max_duration() {
        let mut cfg = fast_config();
        cfg.max_wait_ms = 150; // 5 frames
        let mut vad = VadDetector::new(cfg, 30);
        for _ in 0..4 {
            assert_eq!(vad.feed(&synth::silence_frame()), None);
        }
        assert!(matches!(
            vad.feed(&synth::silence_frame()),
            Some(VadEvent::UtteranceEnded {
                reason: UtteranceEnd::NoSpeechTimeout,
                ..
            })
        ));

        let mut cfg = fast_config();
        cfg.max_recording_ms = 180; // 6 speaking frames
        let mut vad = VadDetector::new(cfg, 30);
        let tone = synth::tone_frame(300.0, 9000);
        let mut end = None;
        for _ in 0..20 {
            if let Some(e @ VadEvent::UtteranceEnded { .. }) = vad.feed(&tone) {
                end = Some(e);
                break;
            }
        }
        assert!(matches!(
            end,
            Some(VadEvent::UtteranceEnded {
                reason: UtteranceEnd::MaxDuration,
                ..
            })
        ));
    }

    #[test]
    fn empty_frames_are_quiet_not_errors() {
        let mut vad = VadDetector::new(fast_config(), 30);
        for _ in 0..10 {
            assert_eq!(vad.feed(&[]), None);
        }
        assert!(!vad.is_speaking());
    }

    #[test]
    fn default_config_matches_python() {
        let cfg = VadConfig::default();
        assert_eq!(cfg.silence_rms_threshold, 200.0);
        assert_eq!(cfg.speech_confirm_ms, 300);
        assert_eq!(cfg.dip_tolerance_ms, 300);
        assert_eq!(cfg.silence_stop_ms, 3000);
        assert_eq!(cfg.max_wait_ms, 15_000);
        assert_eq!(cfg.max_recording_ms, 120_000);
        assert_eq!(cfg.blocks(300, 30), 10);
        assert_eq!(cfg.blocks(0, 30), 0);
        assert_eq!(cfg.blocks(300, 0), 0);
    }

    #[test]
    fn frame_ms_zero_falls_back() {
        let mut vad = VadDetector::new(fast_config(), 0);
        let tone = synth::tone_frame(440.0, 8000);
        vad.feed(&tone);
        vad.feed(&tone);
        assert!(matches!(
            vad.feed(&tone),
            Some(VadEvent::SpeechStarted { .. })
        ));
    }
}
