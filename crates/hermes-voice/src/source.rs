//! Audio capture seam: [`AudioSource`] yields mono i16 PCM frames.
//!
//! The canonical rate is 16 kHz ([`crate::stats::SAMPLE_RATE`]); a source
//! reports its own rate so callers can resample (the cpal source keeps
//! the device rate and documents that the caller canonicalises).
//! [`FakeSource`] replays scripted frames for offline tests. The cpal
//! implementation sits behind the `audio-capture` feature.

use crate::error::{Result, VoiceError};
use crate::stats::{SAMPLE_RATE, f32_to_i16};
use std::collections::VecDeque;

/// A pull-based source of mono i16 PCM frames.
pub trait AudioSource {
    /// Sample rate of the frames this source yields.
    fn sample_rate(&self) -> u32;
    /// Next frame, or `None` when exhausted/ended. Frames may be any
    /// length; empty frames are legal and read as silence downstream.
    fn next_frame(&mut self) -> Option<Vec<i16>>;
}

/// Scripted in-memory source for tests and offline drivers.
#[derive(Debug, Clone)]
pub struct FakeSource {
    frames: VecDeque<Vec<i16>>,
    sample_rate: u32,
    /// Frames handed out so far (diagnostics/tests).
    pub handed_out: u64,
}

impl FakeSource {
    /// Source replaying `frames` in order at `sample_rate` (0 → 16 kHz).
    pub fn new(frames: Vec<Vec<i16>>, sample_rate: u32) -> Self {
        FakeSource {
            frames: frames.into(),
            sample_rate: if sample_rate == 0 {
                SAMPLE_RATE
            } else {
                sample_rate
            },
            handed_out: 0,
        }
    }

    /// `count` copies of one frame (e.g. silence runs).
    pub fn repeating(frame: Vec<i16>, count: usize) -> Self {
        FakeSource::new(vec![frame; count], SAMPLE_RATE)
    }

    /// Frames not yet handed out.
    pub fn remaining(&self) -> usize {
        self.frames.len()
    }

    /// Push another frame onto the back of the script.
    pub fn push(&mut self, frame: Vec<i16>) {
        self.frames.push_back(frame);
    }
}

impl AudioSource for FakeSource {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn next_frame(&mut self) -> Option<Vec<i16>> {
        let frame = self.frames.pop_front()?;
        self.handed_out += 1;
        Some(frame)
    }
}

impl AudioSource for Vec<Vec<i16>> {
    fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    fn next_frame(&mut self) -> Option<Vec<i16>> {
        if self.is_empty() {
            None
        } else {
            Some(self.remove(0))
        }
    }
}

/// Validate + normalise one captured chunk into a mono i16 frame.
/// Interleaved multi-channel f32 input is downmixed by mean; misaligned
/// input is a typed error, never a panic. Used by the cpal callback path
/// and tested offline.
pub fn interleaved_f32_to_mono(samples: &[f32], channels: usize) -> Result<Vec<i16>> {
    if channels == 0 {
        return Err(VoiceError::InvalidArgument("channels must be >= 1".into()));
    }
    if !samples.len().is_multiple_of(channels) {
        return Err(VoiceError::InvalidArgument(
            "f32 sample count not multiple of channels".into(),
        ));
    }
    let i16s: Vec<i16> = samples.iter().map(|&v| f32_to_i16(v)).collect();
    downmix_i16(&i16s, channels)
}

/// Downmix interleaved i16 to mono by truncating mean.
pub fn downmix_i16(interleaved: &[i16], channels: usize) -> Result<Vec<i16>> {
    if channels == 0 {
        return Err(VoiceError::InvalidArgument("channels must be >= 1".into()));
    }
    if !interleaved.len().is_multiple_of(channels) {
        return Err(VoiceError::InvalidArgument(
            "i16 sample count not multiple of channels".into(),
        ));
    }
    if channels == 1 {
        return Ok(interleaved.to_vec());
    }
    Ok(interleaved
        .chunks_exact(channels)
        .map(|frame| {
            let sum: i32 = frame.iter().map(|&s| i32::from(s)).sum();
            (sum / channels as i32) as i16
        })
        .collect())
}

#[cfg(feature = "audio-capture")]
mod cpal_source {
    use super::*;
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use std::sync::{Arc, Mutex};

    /// Live microphone source backed by a cpal input stream. The
    /// callback converts device samples to mono i16 into a bounded
    /// buffer; `next_frame` drains `frame_samples` at a time and
    /// returns `None` when the buffer is momentarily empty (callers
    /// drive it in a loop, so an empty poll simply retries).
    ///
    /// Frames are at the **device** sample rate ([`Self::sample_rate`]);
    /// callers canonicalising to 16 kHz resample upstream
    /// (`hermes-media::audio`). Not exercised without hardware.
    pub struct CpalSource {
        #[allow(dead_code)]
        stream: cpal::Stream,
        buffer: Arc<Mutex<VecDeque<i16>>>,
        sample_rate: u32,
        frame_samples: usize,
        error: Arc<Mutex<Option<String>>>,
        ended: bool,
    }

    impl CpalSource {
        /// Open the default input device. `frame_samples` is the chunk
        /// size per `next_frame` call (0 → 480).
        pub fn open(frame_samples: usize) -> Result<Self> {
            let host = cpal::default_host();
            let device = host
                .default_input_device()
                .ok_or_else(|| VoiceError::BackendUnavailable("no default input device".into()))?;
            let config = device.default_input_config().map_err(|e| {
                VoiceError::BackendUnavailable(format!("default input config: {e}"))
            })?;
            let rate = config.sample_rate();
            let channels = config.channels() as usize;
            if rate == 0 || channels == 0 {
                return Err(VoiceError::BackendUnavailable(
                    "device reported zero rate/channels".into(),
                ));
            }
            let format = config.sample_format();
            if !matches!(
                format,
                cpal::SampleFormat::F32 | cpal::SampleFormat::I16 | cpal::SampleFormat::U16
            ) {
                return Err(VoiceError::BackendUnavailable(format!(
                    "unsupported device sample format: {format:?}"
                )));
            }
            let buffer: Arc<Mutex<VecDeque<i16>>> = Arc::new(Mutex::new(VecDeque::new()));
            let error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
            let max_buffered = (rate as usize) * 4; // ~4 s cap, drops oldest
            fn push_mono(buf: &Arc<Mutex<VecDeque<i16>>>, mono: Vec<i16>, max_buffered: usize) {
                if let Ok(mut b) = buf.lock() {
                    b.extend(mono);
                    while b.len() > max_buffered {
                        b.pop_front();
                    }
                }
            }
            fn set_error(slot: &Arc<Mutex<Option<String>>>, msg: String) {
                if let Ok(mut e) = slot.lock() {
                    *e = Some(msg);
                }
            }
            let stream = match format {
                cpal::SampleFormat::F32 => {
                    let buf = Arc::clone(&buffer);
                    let err_data = Arc::clone(&error);
                    let err_cb = Arc::clone(&error);
                    device.build_input_stream(
                        config.into(),
                        move |data: &[f32], _| match interleaved_f32_to_mono(data, channels) {
                            Ok(mono) => push_mono(&buf, mono, max_buffered),
                            Err(e) => set_error(&err_data, e.to_string()),
                        },
                        move |e| set_error(&err_cb, e.to_string()),
                        None,
                    )
                }
                cpal::SampleFormat::I16 => {
                    let buf = Arc::clone(&buffer);
                    let err_data = Arc::clone(&error);
                    let err_cb = Arc::clone(&error);
                    device.build_input_stream(
                        config.into(),
                        move |data: &[i16], _| match downmix_i16(data, channels) {
                            Ok(mono) => push_mono(&buf, mono, max_buffered),
                            Err(e) => set_error(&err_data, e.to_string()),
                        },
                        move |e| set_error(&err_cb, e.to_string()),
                        None,
                    )
                }
                _ => {
                    let buf = Arc::clone(&buffer);
                    let err_cb = Arc::clone(&error);
                    device.build_input_stream(
                        config.into(),
                        move |data: &[u16], _| {
                            let i16s: Vec<i16> = data
                                .iter()
                                .map(|&v| (i32::from(v) - 32768) as i16)
                                .collect();
                            if let Ok(mono) = downmix_i16(&i16s, channels) {
                                push_mono(&buf, mono, max_buffered);
                            }
                        },
                        move |e| set_error(&err_cb, e.to_string()),
                        None,
                    )
                }
            }
            .map_err(|e| VoiceError::BackendUnavailable(format!("input stream: {e}")))?;
            stream
                .play()
                .map_err(|e| VoiceError::BackendUnavailable(format!("input stream play: {e}")))?;
            Ok(CpalSource {
                stream,
                buffer,
                sample_rate: rate,
                frame_samples: if frame_samples == 0 {
                    480
                } else {
                    frame_samples
                },
                error,
                ended: false,
            })
        }

        /// Last stream/conversion error reported by the callback, if any.
        pub fn last_error(&self) -> Option<String> {
            self.error.lock().ok().and_then(|e| e.clone())
        }
    }

    impl AudioSource for CpalSource {
        fn sample_rate(&self) -> u32 {
            self.sample_rate
        }

        fn next_frame(&mut self) -> Option<Vec<i16>> {
            if self.ended {
                return None;
            }
            let mut b = self.buffer.lock().ok()?;
            if b.len() < self.frame_samples {
                // Not enough yet: report end-of-script semantics only
                // when the stream errored; otherwise an empty frame
                // signals "nothing yet" to polling drivers.
                if self.last_error().is_some() {
                    self.ended = true;
                    return None;
                }
                return Some(Vec::new());
            }
            Some(b.drain(..self.frame_samples).collect())
        }
    }
}

#[cfg(feature = "audio-capture")]
pub use cpal_source::CpalSource;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fake_source_replays_in_order() {
        let mut s = FakeSource::new(vec![vec![1, 2], vec![3]], 0);
        assert_eq!(s.sample_rate(), 16_000);
        assert_eq!(s.next_frame(), Some(vec![1, 2]));
        assert_eq!(s.handed_out, 1);
        assert_eq!(s.remaining(), 1);
        assert_eq!(s.next_frame(), Some(vec![3]));
        assert_eq!(s.next_frame(), None);
        s.push(vec![9]);
        assert_eq!(s.next_frame(), Some(vec![9]));
    }

    #[test]
    fn vec_source_drains() {
        let mut s: Vec<Vec<i16>> = vec![vec![7]];
        assert_eq!(s.next_frame(), Some(vec![7]));
        assert_eq!(s.next_frame(), None);
    }

    #[test]
    fn conversion_rejects_misaligned() {
        assert!(interleaved_f32_to_mono(&[0.5], 2).is_err());
        assert!(interleaved_f32_to_mono(&[0.5], 0).is_err());
        assert!(downmix_i16(&[1, 2, 3], 2).is_err());
        assert_eq!(
            interleaved_f32_to_mono(&[0.5, -0.5, 1.0, 1.0], 2).unwrap(),
            vec![0, 32767]
        );
        assert_eq!(downmix_i16(&[10, 20, 30, 40], 2).unwrap(), vec![15, 35]);
    }
}
