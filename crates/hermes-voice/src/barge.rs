//! Barge-in detection: the user speaking over assistant playback (or
//! during generation) trips an interrupt.
//!
//! Faithful port of Python `_BargeDetector` (`mode.py` full-duplex
//! path): the quiet-room floor is calibrated *before* any playback
//! (450 ms), then **held** through playback so speaker bleed is never
//! absorbed into the baseline. The trigger is `floor × multiplier`
//! phase-clamped to `[1500 playing / 400 generation, 4000]` RMS, with a
//! 500 ms grace window after playback starts following a ≥1 s gap.
//! A trip needs ≥80% of the last sustained window (300 ms) above the
//! trigger, so intra-word dips do not reset it.
//!
//! [`BargeMonitor`] wraps the detector with the speaking-state machine:
//! while armed and the user keeps talking over the floor for N frames
//! it emits one interrupt, invokes the playback-stop callback
//! (`sink.stop()` — playback phase only, mirroring the Python caller),
//! captures the pre-roll from the first syllable, and transitions to
//! the listening state.

use crate::playback::Playback;
use crate::stats::{FRAME_SAMPLES, frame_stats, percentile90};
use std::collections::VecDeque;

/// Which turn phase the trip happened in (Python phase strings).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BargePhase {
    /// Assistant audio was playing.
    Playback,
    /// Assistant was still generating (nothing playing yet).
    Generation,
}

impl BargePhase {
    /// Python spelling (`"playback"` / `"generation"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            BargePhase::Playback => "playback",
            BargePhase::Generation => "generation",
        }
    }
}

/// All barge thresholds in one struct. Defaults are the Python
/// `full_duplex_listen` constants.
#[derive(Debug, Clone, PartialEq)]
pub struct BargeConfig {
    /// Trigger = quiet floor × this (Python default 3.0).
    pub multiplier: f64,
    /// Minimum trigger while playing (Python 1500 RMS).
    pub playback_min_trigger: f64,
    /// Minimum trigger while generating (Python 2 × silence threshold).
    pub generation_min_trigger: f64,
    /// Hard trigger ceiling (Python 4000 RMS).
    pub trigger_ceiling: f64,
    /// Quiet-calibration window (Python 450 ms).
    pub calibration_ms: u32,
    /// Sustained window for the 80% trip vote (Python 300 ms).
    pub sustained_ms: u32,
    /// Grace after playback onset (Python 500 ms).
    pub grace_ms: u32,
    /// Pre-roll kept for the interruption capture (Python 1200 ms).
    pub pre_roll_ms: u32,
    /// Silence-floor lower clamp (Python `SILENCE_RMS_THRESHOLD` 200).
    pub silence_rms_threshold: f64,
}

impl Default for BargeConfig {
    fn default() -> Self {
        BargeConfig {
            multiplier: 3.0,
            playback_min_trigger: 1500.0,
            generation_min_trigger: 400.0,
            trigger_ceiling: 4000.0,
            calibration_ms: 450,
            sustained_ms: 300,
            grace_ms: 500,
            pre_roll_ms: 1200,
            silence_rms_threshold: 200.0,
        }
    }
}

impl BargeConfig {
    fn blocks(&self, ms: u32, frame_ms: u32) -> usize {
        if frame_ms == 0 || ms == 0 {
            return 0;
        }
        (ms.div_ceil(frame_ms) as usize).max(1)
    }
}

/// Pure per-frame barge detector (Python `_BargeDetector`).
#[derive(Debug, Clone)]
pub struct BargeDetector {
    config: BargeConfig,
    frame_ms: u32,
    trip_needed: usize,
    ambient: VecDeque<f64>,
    recent_above: VecDeque<bool>,
    quiet_floor: f64,
    floor_locked: bool,
    playing_prev: bool,
    playback_seen: bool,
    grace_remaining: usize,
    blocks_since_playback: u64,
    block_idx: u64,
    last_trigger: f64,
}

impl BargeDetector {
    /// New detector for `frame_ms`-long frames (30 ms canonical).
    pub fn new(config: BargeConfig, frame_ms: u32) -> Self {
        let frame_ms = if frame_ms == 0 { 30 } else { frame_ms };
        let trip_blocks = config.blocks(config.sustained_ms, frame_ms).max(1);
        BargeDetector {
            trip_needed: ((trip_blocks as f64) * 0.8).round().max(1.0) as usize,
            config,
            frame_ms,
            ambient: VecDeque::new(),
            recent_above: VecDeque::with_capacity(trip_blocks),
            quiet_floor: 0.0,
            floor_locked: false,
            playing_prev: false,
            playback_seen: false,
            grace_remaining: 0,
            blocks_since_playback: 10_000,
            block_idx: 0,
            last_trigger: 0.0,
        }
    }

    /// Locked quiet floor (0 before calibration locks).
    pub fn quiet_floor(&self) -> f64 {
        self.quiet_floor
    }

    /// Trigger computed for the most recent `feed`.
    pub fn last_trigger(&self) -> f64 {
        self.last_trigger
    }

    /// Whether the quiet floor has locked.
    pub fn floor_locked(&self) -> bool {
        self.floor_locked
    }

    fn floor(&self) -> f64 {
        let values: Vec<f64> = self.ambient.iter().copied().collect();
        let pct = if values.is_empty() {
            self.config.silence_rms_threshold
        } else {
            percentile90(&values)
        };
        pct.max(self.config.silence_rms_threshold)
    }

    fn calibrate(&mut self, rms: f64, playing: bool) -> bool {
        if !playing {
            self.ambient.push_back(rms);
            if self.ambient.len() > 100 {
                self.ambient.pop_front();
            }
        }
        let calib = self
            .config
            .blocks(self.config.calibration_ms, self.frame_ms);
        if self.ambient.len() >= calib || playing {
            self.quiet_floor = self.floor();
            self.floor_locked = true;
        }
        self.floor_locked
    }

    fn track_playback(&mut self, playing: bool) {
        if playing && !self.playing_prev {
            if !self.playback_seen || self.blocks_since_playback > 33 {
                self.grace_remaining = self.config.blocks(self.config.grace_ms, self.frame_ms);
            }
            self.playback_seen = true;
        }
        self.playing_prev = playing;
        self.blocks_since_playback = if playing {
            0
        } else {
            self.blocks_since_playback + 1
        };
    }

    /// Consume one frame's RMS with the current playback flag; returns
    /// the phase when speech trips.
    pub fn feed_rms(&mut self, rms: f64, playing: bool) -> Option<BargePhase> {
        self.block_idx += 1;
        if !self.floor_locked && !self.calibrate(rms, playing) {
            return None;
        }
        self.track_playback(playing);
        let min_trigger = if playing {
            self.config.playback_min_trigger
        } else {
            self.config.generation_min_trigger
        };
        let trigger = (self.quiet_floor * self.config.multiplier)
            .max(min_trigger)
            .min(self.config.trigger_ceiling);
        self.last_trigger = trigger;
        if !playing && rms < trigger {
            self.ambient.push_back(rms);
            if self.ambient.len() > 100 {
                self.ambient.pop_front();
            }
            self.quiet_floor = self.floor();
        }
        let mut above = rms >= trigger;
        if above && self.grace_remaining > 0 {
            above = false;
        }
        if self.grace_remaining > 0 {
            self.grace_remaining -= 1;
        }
        self.recent_above.push_back(above);
        let cap = self
            .config
            .blocks(self.config.sustained_ms, self.frame_ms)
            .max(1);
        while self.recent_above.len() > cap {
            self.recent_above.pop_front();
        }
        let above_count = self.recent_above.iter().filter(|&&a| a).count();
        if above && above_count >= self.trip_needed {
            return Some(if playing {
                BargePhase::Playback
            } else {
                BargePhase::Generation
            });
        }
        None
    }

    /// Consume one PCM frame.
    pub fn feed(&mut self, frame: &[i16], playing: bool) -> Option<BargePhase> {
        self.feed_rms(frame_stats(frame).rms, playing)
    }
}

/// Monitor lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BargeState {
    /// Not armed (before `arm` / after `disarm`).
    Idle,
    /// Watching mic frames while the assistant works/speaks.
    Monitoring,
    /// Tripped; playback cut (playback phase) and ready to listen.
    Interrupted,
}

/// One barge-in interrupt.
#[derive(Debug, Clone, PartialEq)]
pub struct BargeInterrupt {
    /// Phase at trip time.
    pub phase: BargePhase,
    /// Frames fed to the monitor since `arm` (1-based at trip).
    pub frame_index: u64,
    /// RMS of the tripping frame.
    pub rms: f64,
    /// Trigger that was exceeded.
    pub trigger: f64,
    /// Locked quiet floor at trip time.
    pub floor: f64,
    /// Pre-roll capture (flattened mono i16) from the first syllable —
    /// the interruption utterance audio, Python `_capture_until_quiet`
    /// input. Caller endpoints/records the rest of the utterance.
    pub captured: Vec<i16>,
}

/// Speaking-state machine owning a playback sink: sustained voice over
/// the floor → interrupt event + `sink.stop()` (playback phase) →
/// listening state. Frames fed while `Idle`/`Interrupted` are ignored
/// for detection (but an interrupted monitor keeps its capture until
/// `arm`/`disarm`).
#[derive(Debug)]
pub struct BargeMonitor<P: Playback> {
    detector: BargeDetector,
    config: BargeConfig,
    frame_ms: u32,
    sink: P,
    state: BargeState,
    pre_roll: VecDeque<Vec<i16>>,
    pre_roll_cap: usize,
    frames_seen: u64,
}

impl<P: Playback> BargeMonitor<P> {
    /// New monitor over `sink`, canonical 30 ms frames.
    pub fn new(config: BargeConfig, sink: P) -> Self {
        Self::with_frame_ms(config, sink, 30)
    }

    /// New monitor with explicit frame duration (ms).
    pub fn with_frame_ms(config: BargeConfig, sink: P, frame_ms: u32) -> Self {
        let frame_ms = if frame_ms == 0 { 30 } else { frame_ms };
        let pre_roll_cap = config.blocks(config.pre_roll_ms, frame_ms).max(1);
        BargeMonitor {
            detector: BargeDetector::new(config.clone(), frame_ms),
            config,
            frame_ms,
            sink,
            state: BargeState::Idle,
            pre_roll: VecDeque::with_capacity(pre_roll_cap),
            pre_roll_cap,
            frames_seen: 0,
        }
    }

    /// Borrow the owned sink (e.g. to enqueue assistant audio).
    pub fn sink(&mut self) -> &mut P {
        &mut self.sink
    }

    /// Current state.
    pub fn state(&self) -> BargeState {
        self.state
    }

    /// The underlying detector (floor/trigger diagnostics).
    pub fn detector(&self) -> &BargeDetector {
        &self.detector
    }

    /// Arm for a new assistant turn: fresh detector + pre-roll,
    /// state → `Monitoring`. Arming at turn submit calibrates the
    /// quiet room before any TTS exists (Python parity).
    pub fn arm(&mut self) {
        self.detector = BargeDetector::new(self.config.clone(), self.frame_ms);
        self.pre_roll.clear();
        self.frames_seen = 0;
        self.state = BargeState::Monitoring;
    }

    /// Disarm without tripping (turn finished normally).
    pub fn disarm(&mut self) {
        self.state = BargeState::Idle;
        self.pre_roll.clear();
    }

    /// Feed one mic frame with the current playback flag. On trip:
    /// stops the sink when `playing`, transitions to `Interrupted`
    /// (the listening state), and returns the interrupt with the
    /// pre-roll capture. Feeds outside `Monitoring` return `None`.
    pub fn feed(&mut self, frame: &[i16], playing: bool) -> Option<BargeInterrupt> {
        if self.state != BargeState::Monitoring {
            return None;
        }
        self.frames_seen += 1;
        self.pre_roll.push_back(frame.to_vec());
        while self.pre_roll.len() > self.pre_roll_cap {
            self.pre_roll.pop_front();
        }
        let stats = frame_stats(frame);
        let phase = self.detector.feed_rms(stats.rms, playing)?;
        if playing {
            self.sink.stop();
        }
        self.state = BargeState::Interrupted;
        let captured: Vec<i16> = self.pre_roll.iter().flatten().copied().collect();
        Some(BargeInterrupt {
            phase,
            frame_index: self.frames_seen,
            rms: stats.rms,
            trigger: self.detector.last_trigger(),
            floor: self.detector.quiet_floor(),
            captured,
        })
    }
}

/// Frame-length helper for callers using canonical frames.
pub fn canonical_frame_ms() -> u32 {
    (FRAME_SAMPLES as u32 * 1000) / crate::stats::SAMPLE_RATE
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::playback::FakeSink;
    use crate::synth;

    fn fast() -> BargeConfig {
        // 30 ms frames: calib 5, sustained window 5 (trip >=4), grace 3.
        BargeConfig {
            calibration_ms: 150,
            sustained_ms: 150,
            grace_ms: 90,
            pre_roll_ms: 300,
            ..BargeConfig::default()
        }
    }

    #[test]
    fn default_config_matches_python() {
        let c = BargeConfig::default();
        assert_eq!(c.multiplier, 3.0);
        assert_eq!(c.playback_min_trigger, 1500.0);
        assert_eq!(c.generation_min_trigger, 400.0);
        assert_eq!(c.trigger_ceiling, 4000.0);
        assert_eq!(c.calibration_ms, 450);
        assert_eq!(c.sustained_ms, 300);
        assert_eq!(c.grace_ms, 500);
        assert_eq!(c.pre_roll_ms, 1200);
        assert_eq!(BargePhase::Playback.as_str(), "playback");
        assert_eq!(BargePhase::Generation.as_str(), "generation");
        assert_eq!(canonical_frame_ms(), 30);
    }

    #[test]
    fn quiet_calibration_locks_floor() {
        let mut det = BargeDetector::new(fast(), 30);
        let quiet = synth::dc_frame(100);
        for _ in 0..4 {
            assert_eq!(det.feed(&quiet, false), None);
            assert!(!det.floor_locked());
        }
        assert_eq!(det.feed(&quiet, false), None);
        assert!(det.floor_locked());
        assert_eq!(det.quiet_floor(), 200.0); // clamped to silence threshold
        // Generation trigger: max(200*3, 400) = 600.
        det.feed(&synth::dc_frame(100), false);
        assert_eq!(det.last_trigger(), 600.0);
        // Playback trigger: max(600, 1500) = 1500.
        det.feed(&synth::dc_frame(100), true);
        assert_eq!(det.last_trigger(), 1500.0);
    }

    #[test]
    fn playback_bleed_never_trips() {
        // Speaker bleed ~1000-1400 RMS during playback stays below the
        // 1500 playback floor; floor is locked from quiet before TTS.
        let mut det = BargeDetector::new(fast(), 30);
        for _ in 0..5 {
            det.feed(&synth::dc_frame(100), false);
        }
        for _ in 0..50 {
            assert_eq!(det.feed(&synth::dc_frame(1400), true), None);
        }
    }

    #[test]
    fn sustained_speech_trips_playback_after_grace() {
        let mut det = BargeDetector::new(fast(), 30);
        for _ in 0..5 {
            det.feed(&synth::dc_frame(100), false);
        }
        // Playback starts (grace 3 blocks suppress), bleed, then loud speech.
        assert_eq!(det.feed(&synth::dc_frame(1200), true), None);
        let loud = synth::dc_frame(6000);
        let mut phase = None;
        for _ in 0..10 {
            phase = det.feed(&loud, true);
            if phase.is_some() {
                break;
            }
        }
        assert_eq!(phase, Some(BargePhase::Playback));
    }

    #[test]
    fn generation_phase_trips_on_loud_speech() {
        let mut det = BargeDetector::new(fast(), 30);
        for _ in 0..5 {
            det.feed(&synth::dc_frame(100), false);
        }
        let mut phase = None;
        for _ in 0..10 {
            phase = det.feed(&synth::dc_frame(3000), false);
            if phase.is_some() {
                break;
            }
        }
        assert_eq!(phase, Some(BargePhase::Generation));
    }

    #[test]
    fn short_burst_does_not_trip() {
        // 80% of 5 = 4 above-trigger in window; 2-frame burst < 4.
        let mut det = BargeDetector::new(fast(), 30);
        for _ in 0..5 {
            det.feed(&synth::dc_frame(100), false);
        }
        assert_eq!(det.feed(&synth::dc_frame(6000), false), None);
        assert_eq!(det.feed(&synth::dc_frame(6000), false), None);
        for _ in 0..10 {
            assert_eq!(det.feed(&synth::dc_frame(100), false), None);
        }
    }

    #[test]
    fn dips_tolerated_by_window_vote() {
        // 4-of-5 vote: loud, loud, dip, loud, loud trips on the 5th.
        let mut det = BargeDetector::new(fast(), 30);
        for _ in 0..5 {
            det.feed(&synth::dc_frame(100), false);
        }
        let loud = synth::dc_frame(6000);
        let quiet = synth::dc_frame(100);
        assert_eq!(det.feed(&loud, false), None);
        assert_eq!(det.feed(&loud, false), None);
        assert_eq!(det.feed(&quiet, false), None); // dip tolerated
        assert_eq!(det.feed(&loud, false), None); // 3 of last 4... window needs >=4 & current above
        assert_eq!(det.feed(&loud, false), Some(BargePhase::Generation));
    }

    #[test]
    fn trigger_ceiling_caps_noisy_room() {
        let mut det = BargeDetector::new(fast(), 30);
        for _ in 0..5 {
            det.feed(&synth::dc_frame(2000), false);
        }
        assert!(det.floor_locked());
        det.feed(&synth::dc_frame(2000), false);
        assert_eq!(det.last_trigger(), 4000.0); // min(2000*3, 4000)
    }

    #[test]
    fn monitor_trips_stops_playback_and_listens() {
        let mut mon = BargeMonitor::new(fast(), FakeSink::new());
        // Not armed: feeds ignored.
        assert!(mon.feed(&synth::dc_frame(6000), true).is_none());
        assert_eq!(mon.state(), BargeState::Idle);
        mon.arm();
        assert_eq!(mon.state(), BargeState::Monitoring);
        // Assistant audio playing.
        mon.sink()
            .play_frame(&synth::tone_frame(440.0, 5000))
            .unwrap();
        // Quiet calibration (generation, not playing yet in our drive:
        // feed with playing=false until playback flag flips).
        for _ in 0..5 {
            assert!(mon.feed(&synth::dc_frame(90), false).is_none());
        }
        let mut interrupt = None;
        for _ in 0..12 {
            interrupt = mon.feed(&synth::dc_frame(6000), true);
            if interrupt.is_some() {
                break;
            }
        }
        let interrupt = interrupt.expect("sustained loud speech must trip");
        assert_eq!(interrupt.phase, BargePhase::Playback);
        assert!(interrupt.trigger >= 1500.0);
        assert!(interrupt.rms >= interrupt.trigger);
        assert!(!interrupt.captured.is_empty(), "pre-roll capture kept");
        // Playback-stop callback fired exactly once.
        assert_eq!(mon.sink().stop_calls, 1);
        assert!(!mon.sink().is_playing());
        assert_eq!(mon.state(), BargeState::Interrupted);
        // Latched: further loud frames do not re-trip.
        assert!(mon.feed(&synth::dc_frame(6000), false).is_none());
        // Re-arm works for the next turn.
        mon.arm();
        assert_eq!(mon.state(), BargeState::Monitoring);
        assert_eq!(mon.sink().stop_calls, 1);
    }

    #[test]
    fn monitor_generation_trip_does_not_stop_playback() {
        let mut mon = BargeMonitor::new(fast(), FakeSink::new());
        mon.arm();
        for _ in 0..5 {
            mon.feed(&synth::dc_frame(100), false);
        }
        let mut hit = None;
        for _ in 0..10 {
            hit = mon.feed(&synth::dc_frame(5000), false);
            if hit.is_some() {
                break;
            }
        }
        let hit = hit.expect("generation speech trips");
        assert_eq!(hit.phase, BargePhase::Generation);
        assert_eq!(mon.sink().stop_calls, 0, "no playback to cut in generation");
        assert_eq!(mon.state(), BargeState::Interrupted);
    }

    #[test]
    fn monitor_disarm_prevents_trip() {
        let mut mon = BargeMonitor::new(fast(), FakeSink::new());
        mon.arm();
        for _ in 0..5 {
            mon.feed(&synth::dc_frame(100), false);
        }
        mon.disarm();
        assert_eq!(mon.state(), BargeState::Idle);
        assert!(mon.feed(&synth::dc_frame(9000), true).is_none());
    }

    #[test]
    fn monitor_bleed_only_never_trips() {
        let mut mon = BargeMonitor::new(fast(), FakeSink::new());
        mon.arm();
        for _ in 0..5 {
            mon.feed(&synth::dc_frame(120), false);
        }
        mon.sink()
            .play_frame(&synth::tone_frame(440.0, 5000))
            .unwrap();
        for _ in 0..40 {
            assert!(mon.feed(&synth::dc_frame(1300), true).is_none());
        }
        assert_eq!(mon.state(), BargeState::Monitoring);
        assert_eq!(mon.sink().stop_calls, 0);
    }
}
