//! Wake-word detection seam.
//!
//! [`WakeWord`] consumes mono 16 kHz frames and reports whether the
//! wake phrase fired on that frame. [`FakeWakeWord`] is the offline
//! detector: it mirrors the Python openWakeWord contract — a streak of
//! `confirmation_frames` consecutive over-threshold frames (default 3,
//! from `wake_word.confirmation_frames`) fires once, then a cooldown
//! (default 2 s, expressed in frames by the caller) suppresses repeats.
//! It is *driven by VAD-grade energy*: frames below the RMS threshold
//! break the streak, exactly like a stray-phoneme spike being rejected.
//! The sherpa-onnx keyword spotter sits behind `wake-sherpa`.

use crate::error::Result;
use crate::stats::frame_stats;
use crate::vad::VadEvent;

/// Streaming wake-word detector over mono 16 kHz frames.
pub trait WakeWord {
    /// Feed one frame; `Ok(true)` when the wake phrase fired.
    fn process(&mut self, frame: &[i16]) -> Result<bool>;
    /// Clear buffered audio/streaks (Python engines reset on every arm
    /// so pause→resume cannot re-fire stale audio).
    fn reset(&mut self);
    /// Phrase/profile that last fired, when the engine reports one.
    fn last_match(&self) -> Option<(&str, Option<&str>)> {
        None
    }
    /// Feed a VAD event so detectors can key off confirmed speech.
    /// Default no-op; energy-driven detectors ignore it.
    fn on_vad_event(&mut self, _event: &VadEvent) {}
}

/// Offline fake wake detector with Python-parity streak + cooldown.
#[derive(Debug, Clone)]
pub struct FakeWakeWord {
    /// RMS threshold a frame must exceed to count toward the streak.
    pub threshold_rms: f64,
    /// Consecutive over-threshold frames required to fire (≥1).
    pub confirmation_frames: usize,
    /// Frames to suppress after firing (2 s ≈ 67 frames at 30 ms).
    pub cooldown_frames: u64,
    /// Optional scripted behaviour: fire on exactly these `process`
    /// call indexes (0-based) regardless of energy. Empty = energy mode.
    pub scripted_fire_at: Vec<u64>,
    phrase: String,
    streak: usize,
    cooldown_left: u64,
    calls: u64,
    last_is_speech: bool,
}

impl FakeWakeWord {
    /// Energy-mode detector for `phrase` with Python defaults:
    /// threshold 200 RMS, 3 confirmation frames, 2 s cooldown.
    pub fn new(phrase: impl Into<String>) -> Self {
        FakeWakeWord {
            threshold_rms: 200.0,
            confirmation_frames: 3,
            cooldown_frames: 67,
            scripted_fire_at: Vec::new(),
            phrase: phrase.into(),
            streak: 0,
            cooldown_left: 0,
            calls: 0,
            last_is_speech: false,
        }
    }

    /// Scripted detector that fires exactly at the given call indexes.
    pub fn scripted(phrase: impl Into<String>, fire_at: Vec<u64>) -> Self {
        let mut d = FakeWakeWord::new(phrase);
        d.scripted_fire_at = fire_at;
        d
    }

    /// Total `process` calls seen.
    pub fn calls(&self) -> u64 {
        self.calls
    }

    /// Whether the most recent frame counted toward the streak.
    pub fn last_frame_was_speech_like(&self) -> bool {
        self.last_is_speech
    }
}

impl Default for FakeWakeWord {
    fn default() -> Self {
        FakeWakeWord::new("hey hermes")
    }
}

impl WakeWord for FakeWakeWord {
    fn process(&mut self, frame: &[i16]) -> Result<bool> {
        let call = self.calls;
        self.calls += 1;
        if !self.scripted_fire_at.is_empty() {
            self.last_is_speech = frame_stats(frame).rms > self.threshold_rms;
            return Ok(self.scripted_fire_at.contains(&call));
        }
        if self.cooldown_left > 0 {
            self.cooldown_left -= 1;
            self.streak = 0;
            self.last_is_speech = false;
            return Ok(false);
        }
        let loud = frame_stats(frame).rms > self.threshold_rms;
        self.last_is_speech = loud;
        if loud {
            self.streak += 1;
        } else {
            self.streak = 0;
        }
        if self.streak >= self.confirmation_frames.max(1) {
            self.streak = 0;
            self.cooldown_left = self.cooldown_frames;
            return Ok(true);
        }
        Ok(false)
    }

    fn reset(&mut self) {
        self.streak = 0;
        self.cooldown_left = 0;
        self.last_is_speech = false;
    }

    fn last_match(&self) -> Option<(&str, Option<&str>)> {
        Some((&self.phrase, None))
    }
}

/// Sensitivity → sherpa keyword threshold, mirroring Python
/// `0.05 + 0.4 * sensitivity` with sensitivity clamped to [0, 1].
/// Pure; shared by the sherpa backend and tests.
pub fn sherpa_threshold(sensitivity: f64) -> f32 {
    let s = if sensitivity.is_finite() {
        sensitivity.clamp(0.0, 1.0)
    } else {
        0.6
    };
    (0.05 + 0.4 * s) as f32
}

/// Clamp a wake sensitivity into [0, 1]; NaN/inf fall back to 0.6
/// (Python `_sensitivity` default).
pub fn clamp_sensitivity(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.6
    }
}

/// Clamp confirmation frames into [1, 10] (Python range).
pub fn clamp_confirmation_frames(v: usize) -> usize {
    v.clamp(1, 10)
}

#[cfg(feature = "wake-sherpa")]
mod sherpa_backend {
    use super::*;
    use crate::error::VoiceError;
    use crate::stats::{SAMPLE_RATE, i16_to_f32};
    use sherpa_onnx::{KeywordSpotter, KeywordSpotterConfig, OnlineStream};
    use std::path::PathBuf;

    /// Sherpa-onnx zipformer keyword-spotting wake word.
    ///
    /// `sensitivity` maps to the keyword threshold via
    /// [`sherpa_threshold`] (Python parity). The phrase is detection
    /// config (BPE-tokenised by sherpa from the keywords file/buffer);
    /// `model_dir` must contain the encoder/decoder/joiner ONNX files,
    /// `tokens.txt`, and the keywords file — the caller downloads them
    /// (Python auto-downloads ~13 MB once; this port leaves fetching to
    /// the integrator and fails with a typed error instead).
    pub struct SherpaWakeWord {
        spotter: KeywordSpotter,
        stream: OnlineStream,
        phrase: String,
        last_keyword: String,
    }

    impl SherpaWakeWord {
        /// Load a spotter from `model_dir` for `phrase`.
        ///
        /// Recognised layouts: a zipformer2-CTC model file
        /// (`model.onnx` or `*_encoder*`/`model-encoder.onnx` style is
        /// *not* guessed — pass `model` explicitly via
        /// [`Self::with_model`]); this constructor expects
        /// `model_dir/model.onnx` + `tokens.txt` + `keywords.txt`.
        pub fn new(
            model_dir: impl Into<PathBuf>,
            phrase: impl Into<String>,
            sensitivity: f64,
        ) -> Result<Self> {
            let dir = model_dir.into();
            Self::with_model(
                dir.join("model.onnx"),
                dir.join("tokens.txt"),
                dir.join("keywords.txt"),
                phrase,
                sensitivity,
            )
        }

        /// Load a spotter from explicit file paths.
        pub fn with_model(
            model: PathBuf,
            tokens: PathBuf,
            keywords_file: PathBuf,
            phrase: impl Into<String>,
            sensitivity: f64,
        ) -> Result<Self> {
            for (what, path) in [
                ("model", &model),
                ("tokens", &tokens),
                ("keywords", &keywords_file),
            ] {
                if !path.is_file() {
                    return Err(VoiceError::BackendUnavailable(format!(
                        "sherpa wake {what} not found: {}",
                        path.display()
                    )));
                }
            }
            let mut config = KeywordSpotterConfig::default();
            config.model_config.zipformer2_ctc.model = Some(model.to_string_lossy().into_owned());
            config.model_config.tokens = Some(tokens.to_string_lossy().into_owned());
            config.keywords_file = Some(keywords_file.to_string_lossy().into_owned());
            config.keywords_threshold = sherpa_threshold(sensitivity);
            let spotter = KeywordSpotter::create(&config).ok_or_else(|| {
                VoiceError::BackendUnavailable(
                    "sherpa-onnx KeywordSpotter::create returned None".into(),
                )
            })?;
            let stream = spotter.create_stream();
            Ok(SherpaWakeWord {
                spotter,
                stream,
                phrase: phrase.into(),
                last_keyword: String::new(),
            })
        }

        /// Keyword that last fired (display form), if any.
        pub fn last_keyword(&self) -> &str {
            &self.last_keyword
        }
    }

    impl WakeWord for SherpaWakeWord {
        fn process(&mut self, frame: &[i16]) -> Result<bool> {
            if frame.is_empty() {
                return Ok(false);
            }
            let samples: Vec<f32> = frame.iter().map(|&s| i16_to_f32(s)).collect();
            self.stream.accept_waveform(SAMPLE_RATE as i32, &samples);
            if !self.spotter.is_ready(&self.stream) {
                return Ok(false);
            }
            self.spotter.decode(&self.stream);
            match self.spotter.get_result(&self.stream) {
                Some(result) if !result.keyword.is_empty() => {
                    self.last_keyword = result.keyword;
                    // Python resets the stream on fire (single-fire).
                    self.spotter.reset(&self.stream);
                    Ok(true)
                }
                _ => Ok(false),
            }
        }

        fn reset(&mut self) {
            self.spotter.reset(&self.stream);
            self.last_keyword.clear();
        }

        fn last_match(&self) -> Option<(&str, Option<&str>)> {
            if self.last_keyword.is_empty() {
                Some((&self.phrase, None))
            } else {
                Some((&self.last_keyword, None))
            }
        }
    }
}

#[cfg(feature = "wake-sherpa")]
pub use sherpa_backend::SherpaWakeWord;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth;

    #[test]
    fn fake_fires_after_confirmation_streak() {
        let mut w = FakeWakeWord::new("hey hermes");
        let loud = synth::tone_frame(440.0, 8000);
        assert!(!w.process(&loud).unwrap());
        assert!(!w.process(&loud).unwrap());
        assert!(
            w.process(&loud).unwrap(),
            "3rd consecutive loud frame fires"
        );
        assert_eq!(w.last_match().map(|(p, _)| p), Some("hey hermes"));
    }

    #[test]
    fn fake_streak_broken_by_quiet_frame() {
        let mut w = FakeWakeWord::new("hey hermes");
        let loud = synth::tone_frame(440.0, 8000);
        let quiet = synth::silence_frame();
        assert!(!w.process(&loud).unwrap());
        assert!(!w.process(&loud).unwrap());
        assert!(!w.process(&quiet).unwrap());
        assert!(!w.process(&loud).unwrap());
        assert!(!w.process(&loud).unwrap());
        assert!(w.process(&loud).unwrap());
    }

    #[test]
    fn fake_cooldown_suppresses_refire() {
        let mut w = FakeWakeWord {
            cooldown_frames: 2,
            ..FakeWakeWord::new("hey hermes")
        };
        let loud = synth::tone_frame(440.0, 8000);
        for _ in 0..3 {
            w.process(&loud).unwrap();
        }
        // Fired on 3rd; next 2 calls are cooldown, then streak rebuilds.
        assert!(!w.process(&loud).unwrap());
        assert!(!w.process(&loud).unwrap());
        assert!(!w.process(&loud).unwrap());
        assert!(!w.process(&loud).unwrap());
        assert!(w.process(&loud).unwrap());
    }

    #[test]
    fn fake_silence_never_fires_and_empty_frame_ok() {
        let mut w = FakeWakeWord::default();
        for _ in 0..20 {
            assert!(!w.process(&synth::silence_frame()).unwrap());
        }
        assert!(!w.process(&[]).unwrap());
    }

    #[test]
    fn fake_scripted_fires_at_indexes() {
        let mut w = FakeWakeWord::scripted("hey hermes", vec![2, 5]);
        let q = synth::silence_frame();
        assert!(!w.process(&q).unwrap());
        assert!(!w.process(&q).unwrap());
        assert!(w.process(&q).unwrap());
        assert!(!w.process(&q).unwrap());
        assert!(!w.process(&q).unwrap());
        assert!(w.process(&q).unwrap());
        assert_eq!(w.calls(), 6);
    }

    #[test]
    fn fake_reset_clears_streak() {
        let mut w = FakeWakeWord::new("hey hermes");
        let loud = synth::tone_frame(440.0, 8000);
        w.process(&loud).unwrap();
        w.process(&loud).unwrap();
        w.reset();
        assert!(!w.process(&loud).unwrap());
        assert!(!w.process(&loud).unwrap());
        assert!(w.process(&loud).unwrap());
    }

    #[test]
    fn sensitivity_mapping_and_clamps() {
        assert!((sherpa_threshold(0.5) - 0.25).abs() < 1e-6);
        assert!((sherpa_threshold(0.0) - 0.05).abs() < 1e-6);
        assert!((sherpa_threshold(1.0) - 0.45).abs() < 1e-6);
        assert!((sherpa_threshold(99.0) - 0.45).abs() < 1e-6);
        assert_eq!(clamp_sensitivity(f64::NAN), 0.6);
        assert_eq!(clamp_confirmation_frames(0), 1);
        assert_eq!(clamp_confirmation_frames(99), 10);
        assert_eq!(clamp_confirmation_frames(3), 3);
    }

    #[test]
    fn vad_event_hook_is_noop_safe() {
        let mut w = FakeWakeWord::default();
        w.on_vad_event(&VadEvent::SpeechStarted {
            frame_index: 1,
            rms: 1000.0,
        });
        assert!(!w.last_frame_was_speech_like());
    }
}
