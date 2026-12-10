//! Playback seam: push mono i16 frames to a speaker, stop on demand.
//!
//! [`FakeSink`] records every played frame and counts stops, so the
//! barge-in machine can be tested offline ("playback stop callback"
//! is observable). The rodio implementation sits behind
//! `playback-rodio`.

use crate::error::Result;

/// A sink for mono i16 PCM at [`Self::sample_rate`].
pub trait Playback {
    /// Sample rate the sink plays at.
    fn sample_rate(&self) -> u32;
    /// Queue one frame for playback.
    fn play_frame(&mut self, frame: &[i16]) -> Result<()>;
    /// Stop immediately, dropping queued audio (barge-in path).
    fn stop(&mut self);
    /// Whether audio is currently playing/queued.
    fn is_playing(&self) -> bool;

    /// Queue several frames in order.
    fn play_frames(&mut self, frames: &[Vec<i16>]) -> Result<()> {
        for f in frames {
            self.play_frame(f)?;
        }
        Ok(())
    }
}

/// Recording fake sink for offline tests.
#[derive(Debug, Clone)]
pub struct FakeSink {
    sample_rate: u32,
    /// Every frame handed to `play_frame`, in order.
    pub played: Vec<Vec<i16>>,
    /// Number of `stop()` calls.
    pub stop_calls: usize,
    /// Number of frames discarded by `stop` while playing.
    pub stopped_frames: usize,
    playing: bool,
}

impl FakeSink {
    /// New fake sink at 16 kHz.
    pub fn new() -> Self {
        FakeSink {
            sample_rate: crate::stats::SAMPLE_RATE,
            played: Vec::new(),
            stop_calls: 0,
            stopped_frames: 0,
            playing: false,
        }
    }

    /// Total played samples across all frames.
    pub fn played_samples(&self) -> usize {
        self.played.iter().map(Vec::len).sum()
    }

    /// Flattened played samples (what a speaker would have heard).
    pub fn played_flat(&self) -> Vec<i16> {
        self.played.iter().flatten().copied().collect()
    }
}

impl Default for FakeSink {
    fn default() -> Self {
        FakeSink::new()
    }
}

impl Playback for FakeSink {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn play_frame(&mut self, frame: &[i16]) -> Result<()> {
        self.played.push(frame.to_vec());
        self.playing = true;
        Ok(())
    }

    fn stop(&mut self) {
        self.stop_calls += 1;
        if self.playing {
            self.stopped_frames = self.played.len();
        }
        // Played history is kept for assertions; "playing" clears.
        self.playing = false;
    }

    fn is_playing(&self) -> bool {
        self.playing
    }
}

#[cfg(feature = "playback-rodio")]
mod rodio_sink {
    use super::*;
    use crate::error::VoiceError;
    use crate::stats::i16_to_f32;
    use rodio::buffer::SamplesBuffer;
    use rodio::{DeviceSinkBuilder, Player};

    /// rodio-backed playback sink. Owns the device sink (dropping it
    /// stops output) and one `Player`; `stop()` clears the queue.
    pub struct RodioSink {
        // Held to keep the output stream alive; dropping stops playback.
        #[allow(dead_code)]
        sink: rodio::MixerDeviceSink,
        player: Player,
        sample_rate: u32,
        playing: bool,
    }

    impl RodioSink {
        /// Open the default output device at 16 kHz mono.
        pub fn open() -> Result<Self> {
            let sink = DeviceSinkBuilder::open_default_sink()
                .map_err(|e| VoiceError::BackendUnavailable(format!("rodio default sink: {e}")))?;
            let player = Player::connect_new(sink.mixer());
            Ok(RodioSink {
                sink,
                player,
                sample_rate: crate::stats::SAMPLE_RATE,
                playing: false,
            })
        }
    }

    impl Playback for RodioSink {
        fn sample_rate(&self) -> u32 {
            self.sample_rate
        }

        fn play_frame(&mut self, frame: &[i16]) -> Result<()> {
            if frame.is_empty() {
                return Ok(());
            }
            let samples: Vec<f32> = frame.iter().map(|&s| i16_to_f32(s)).collect();
            let rate = std::num::NonZero::new(self.sample_rate).ok_or_else(|| {
                VoiceError::BackendUnavailable("rodio sink sample rate is zero".into())
            })?;
            let channels = std::num::NonZero::new(1u16).ok_or_else(|| {
                VoiceError::BackendUnavailable("rodio channel count is zero".into())
            })?;
            let buffer = SamplesBuffer::new(channels, rate, samples);
            self.player.append(buffer);
            self.player.play();
            self.playing = true;
            Ok(())
        }

        fn stop(&mut self) {
            self.player.stop();
            self.playing = false;
        }

        fn is_playing(&self) -> bool {
            self.playing && !self.player.empty()
        }
    }
}

#[cfg(feature = "playback-rodio")]
pub use rodio_sink::RodioSink;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth;

    #[test]
    fn fake_sink_records_and_stops() {
        let mut sink = FakeSink::new();
        assert!(!sink.is_playing());
        sink.play_frame(&synth::tone_frame(440.0, 8000)).unwrap();
        sink.play_frames(&[synth::silence_frame(), vec![1, 2, 3]])
            .unwrap();
        assert!(sink.is_playing());
        assert_eq!(sink.played.len(), 3);
        assert_eq!(sink.played_samples(), 480 + 480 + 3);
        sink.stop();
        assert!(!sink.is_playing());
        assert_eq!(sink.stop_calls, 1);
        assert_eq!(sink.stopped_frames, 3);
        // History survives stop (assertions), playback resumes after.
        sink.play_frame(&[9]).unwrap();
        assert!(sink.is_playing());
        assert_eq!(sink.played_flat().last(), Some(&9));
    }

    #[test]
    fn fake_sink_empty_frame_recorded() {
        let mut sink = FakeSink::new();
        sink.play_frame(&[]).unwrap();
        assert_eq!(sink.played.len(), 1);
        assert_eq!(sink.played_samples(), 0);
    }
}
