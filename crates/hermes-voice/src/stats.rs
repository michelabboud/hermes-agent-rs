//! Pure PCM frame statistics: RMS energy, peak, zero-crossing rate.
//!
//! Everything downstream (VAD, wake confirmation, barge-in) is a pure
//! function of these numbers over mono 16 kHz i16 frames, mirroring the
//! Python `mode.py` RMS thresholds while adding a zero-crossing-rate
//! guard so broadband noise bursts do not read as voice.

/// Canonical sample rate for the whole pipeline (Python `SAMPLE_RATE`).
pub const SAMPLE_RATE: u32 = 16_000;
/// Canonical frame length: 30 ms at 16 kHz — the block size Python VAD
/// and barge-in loops consume.
pub const FRAME_SAMPLES: usize = 480;
/// Frame duration in milliseconds at the canonical rate.
pub const FRAME_MS: u32 = 30;

/// Statistics for one mono i16 frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameStats {
    /// Root-mean-square amplitude (Python `rms` units, 0..=32768).
    pub rms: f64,
    /// Largest absolute sample.
    pub peak: i16,
    /// Zero-crossing rate: sign changes per sample, in [0, 1].
    /// Silence is 0; a 440 Hz tone at 16 kHz is ~0.055; white noise ~0.5.
    pub zcr: f64,
    /// Number of samples in the frame.
    pub len: usize,
}

impl FrameStats {
    /// Statistics of an empty frame: all zeros, never NaN.
    pub const EMPTY: FrameStats = FrameStats {
        rms: 0.0,
        peak: 0,
        zcr: 0.0,
        len: 0,
    };
}

/// Compute RMS/peak/ZCR for one frame. Empty frames yield
/// [`FrameStats::EMPTY`]; this function never panics and never NaNs.
pub fn frame_stats(samples: &[i16]) -> FrameStats {
    if samples.is_empty() {
        return FrameStats::EMPTY;
    }
    let mut sum_sq: f64 = 0.0;
    let mut peak: i32 = 0;
    let mut crossings: usize = 0;
    let mut prev_negative = samples[0] < 0;
    for &s in samples {
        let v = i32::from(s);
        sum_sq += f64::from(v) * f64::from(v);
        peak = peak.max(v.abs());
        let negative = s < 0;
        if negative != prev_negative {
            crossings += 1;
        }
        prev_negative = negative;
    }
    let n = samples.len() as f64;
    FrameStats {
        rms: (sum_sq / n).sqrt(),
        peak: peak.min(i32::from(i16::MAX)) as i16,
        // First sample has no predecessor, so intervals are len-1.
        zcr: if samples.len() > 1 {
            crossings as f64 / (samples.len() - 1) as f64
        } else {
            0.0
        },
        len: samples.len(),
    }
}

/// Convert one i16 sample to f32 in [-1, 1) (playback/wake inputs).
pub fn i16_to_f32(s: i16) -> f32 {
    f32::from(s) / 32768.0
}

/// Convert an f32 sample to i16, clamped; NaN maps to 0.
pub fn f32_to_i16(v: f32) -> i16 {
    if v.is_nan() {
        return 0;
    }
    (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16
}

/// 90th percentile of a non-empty slice (linear interpolation, matching
/// numpy's default `percentile` closely enough for floor tracking).
/// Returns 0.0 for an empty slice.
pub fn percentile90(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let rank = 0.90 * (sorted.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = rank - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_frame_is_zero_stats() {
        assert_eq!(frame_stats(&[]), FrameStats::EMPTY);
    }

    #[test]
    fn silence_frame() {
        let s = frame_stats(&[0; FRAME_SAMPLES]);
        assert_eq!(s.rms, 0.0);
        assert_eq!(s.peak, 0);
        assert_eq!(s.zcr, 0.0);
    }

    #[test]
    fn constant_dc_frame() {
        let s = frame_stats(&[1000; FRAME_SAMPLES]);
        assert!((s.rms - 1000.0).abs() < 1e-9);
        assert_eq!(s.peak, 1000);
        assert_eq!(s.zcr, 0.0);
    }

    #[test]
    fn sine_tone_rms_and_low_zcr() {
        // 440 Hz sine at amplitude 8000: RMS ~ 8000/sqrt(2), ZCR ~ 0.055.
        let samples: Vec<i16> = (0..FRAME_SAMPLES)
            .map(|i| {
                (8000.0 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 16_000.0).sin()) as i16
            })
            .collect();
        let s = frame_stats(&samples);
        assert!((s.rms - 5656.0).abs() < 120.0, "rms={}", s.rms);
        assert!(s.zcr < 0.1, "zcr={}", s.zcr);
        assert!(s.peak > 7500);
    }

    #[test]
    fn alternating_noise_has_high_zcr() {
        let samples: Vec<i16> = (0..FRAME_SAMPLES)
            .map(|i| if i % 2 == 0 { 8000 } else { -8000 })
            .collect();
        let s = frame_stats(&samples);
        assert_eq!(s.rms, 8000.0);
        assert!(s.zcr > 0.9, "zcr={}", s.zcr);
    }

    #[test]
    fn single_sample_frame() {
        let s = frame_stats(&[-5]);
        assert_eq!(s.rms, 5.0);
        assert_eq!(s.zcr, 0.0);
        assert_eq!(s.len, 1);
    }

    #[test]
    fn percentile90_basics() {
        assert_eq!(percentile90(&[]), 0.0);
        assert_eq!(percentile90(&[42.0]), 42.0);
        let v: Vec<f64> = (1..=100).map(f64::from).collect();
        assert!((percentile90(&v) - 90.1).abs() < 0.01);
        assert_eq!(percentile90(&[f64::NAN, 10.0]), 10.0);
    }

    #[test]
    fn f32_roundtrip_clamps() {
        assert_eq!(f32_to_i16(2.0), i16::MAX);
        assert_eq!(f32_to_i16(-2.0), i16::MIN);
        assert_eq!(f32_to_i16(f32::NAN), 0);
        assert_eq!(f32_to_i16(i16_to_f32(-32768)), i16::MIN);
    }
}
