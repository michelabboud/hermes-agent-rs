//! Microphone capture seam behind the `audio-capture` feature (cpal).
//!
//! The default build never touches audio hardware. With the feature on,
//! [`list_input_devices`] enumerates device names and
//! [`_capture_mono_pcm16`] records a bounded duration into memory,
//! converting any sample format to i16 and any channel count to mono via
//! the pure `audio` math (rubato resampling is available through
//! [`crate::audio::rubato_resample_f32`] for callers that need rates other
//! than the device default; capture keeps the device rate and leaves
//! canonicalisation to `to_stt_pcm16`).
//!
//! Nothing here is exercised without hardware in CI: the offline tests
//! cover only the format-conversion callback used by the stream.

#[cfg(feature = "audio-capture")]
use crate::audio::downmix_to_mono;
#[cfg(feature = "audio-capture")]
use crate::error::{MediaError, Result};
#[cfg(feature = "audio-capture")]
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
#[cfg(feature = "audio-capture")]
use std::sync::{Arc, Mutex};
#[cfg(feature = "audio-capture")]
use std::time::Duration;

/// Convert one interleaved f32 frame buffer to mono i16 (nearest rounding
/// via the shared `f32_to_i16`). Pure; used by the capture callback for
/// f32 devices and tested offline.
#[cfg(feature = "audio-capture")]
pub fn f32_interleaved_to_mono_pcm16(samples: &[f32], channels: usize) -> Result<Vec<i16>> {
    if channels == 0 {
        return Err(MediaError::InvalidArgument("channels must be >= 1".into()));
    }
    if !samples.len().is_multiple_of(channels) {
        return Err(MediaError::InvalidArgument(
            "f32 sample count not multiple of channels".into(),
        ));
    }
    let i16s: Vec<i16> = samples
        .iter()
        .map(|&v| crate::audio::f32_to_i16(v))
        .collect();
    downmix_to_mono(&i16s, channels)
}

/// Names of available audio **input** devices. Empty when no host/device
/// is present — never an error, never a panic, never blocks.
#[cfg(feature = "audio-capture")]
pub fn list_input_devices() -> Vec<String> {
    let host = cpal::default_host();
    match host.input_devices() {
        Ok(devices) => devices
            .filter_map(|d| d.description().ok().map(|desc| desc.name().to_string()))
            .collect::<Vec<_>>(),
        Err(_) => Vec::new(),
    }
}

/// One captured clip: mono i16 PCM at the device sample rate.
#[cfg(feature = "audio-capture")]
#[derive(Debug, Clone, PartialEq)]
pub struct CapturedAudio {
    /// Mono i16 samples.
    pub samples: Vec<i16>,
    /// Device sample rate.
    pub sample_rate: u32,
}

/// Record up to `max_duration` from the default input device into memory.
///
/// Returns a typed error when no input device/config exists. The stream
/// is dropped (stopped) on drop of this call; the buffer is capped at
/// `sample_rate * max_duration` frames so a stuck device cannot grow
/// memory without bound.
#[cfg(feature = "audio-capture")]
pub fn capture_mono_pcm16(max_duration: Duration) -> Result<CapturedAudio> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or_else(|| MediaError::InvalidArgument("no default input device".into()))?;
    let config = device
        .default_input_config()
        .map_err(|e| MediaError::InvalidArgument(format!("default input config: {e}")))?;
    let sample_rate: u32 = config.sample_rate();
    let channels = config.channels() as usize;
    if sample_rate == 0 || channels == 0 {
        return Err(MediaError::InvalidArgument(
            "device reported zero rate/channels".into(),
        ));
    }
    if !matches!(
        config.sample_format(),
        cpal::SampleFormat::F32 | cpal::SampleFormat::I16
    ) {
        return Err(MediaError::InvalidArgument(format!(
            "unsupported device sample format: {:?}",
            config.sample_format()
        )));
    }
    let max_frames = (f64::from(sample_rate) * max_duration.as_secs_f64()).ceil() as usize;
    let buffer: Arc<Mutex<Vec<i16>>> = Arc::new(Mutex::new(Vec::new()));
    let err_slot: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let stream = {
        let buf = Arc::clone(&buffer);
        let err = Arc::clone(&err_slot);
        let err_for_stream = Arc::clone(&err_slot);
        let push_f32 = move |data: &[f32], ch: usize| {
            if let Ok(mut b) = buf.lock() {
                if b.len() >= max_frames {
                    return;
                }
                match f32_interleaved_to_mono_pcm16(data, ch) {
                    Ok(mono) => {
                        let room = max_frames.saturating_sub(b.len());
                        b.extend(mono.into_iter().take(room));
                    }
                    Err(_) => {
                        if let Ok(mut e) = err.lock() {
                            *e = Some("device delivered misaligned frames".into());
                        }
                    }
                }
            }
        };
        match config.sample_format() {
            cpal::SampleFormat::F32 => device.build_input_stream(
                config.into(),
                move |data: &[f32], _| push_f32(data, channels),
                move |e| {
                    if let Ok(mut slot) = err_for_stream.lock() {
                        *slot = Some(e.to_string());
                    }
                },
                None,
            ),
            cpal::SampleFormat::I16 => {
                let buf = Arc::clone(&buffer);
                let err = Arc::clone(&err_slot);
                let err_for_stream = Arc::clone(&err_slot);
                device.build_input_stream(
                    config.into(),
                    move |data: &[i16], _| {
                        if let Ok(mut b) = buf.lock() {
                            if b.len() >= max_frames {
                                return;
                            }
                            match downmix_to_mono(data, channels) {
                                Ok(mono) => {
                                    let room = max_frames.saturating_sub(b.len());
                                    b.extend(mono.into_iter().take(room));
                                }
                                Err(_) => {
                                    if let Ok(mut e) = err.lock() {
                                        *e = Some("device delivered misaligned frames".into());
                                    }
                                }
                            }
                        }
                    },
                    move |e| {
                        if let Ok(mut slot) = err_for_stream.lock() {
                            *slot = Some(e.to_string());
                        }
                    },
                    None,
                )
            }
            // Gated by the format check above, immediately before this
            // match on the same `config`; this arm cannot be reached.
            _ => unreachable!("sample format gated above"),
        }
    };
    let stream = stream.map_err(|e| MediaError::InvalidArgument(format!("input stream: {e}")))?;
    stream
        .play()
        .map_err(|e| MediaError::InvalidArgument(format!("input stream play: {e}")))?;
    std::thread::sleep(max_duration.max(Duration::from_millis(1)));
    drop(stream);
    if let Ok(slot) = err_slot.lock()
        && let Some(msg) = slot.as_ref()
    {
        return Err(MediaError::InvalidArgument(format!("capture error: {msg}")));
    }
    let samples = buffer.lock().map(|b| b.clone()).unwrap_or_default();
    Ok(CapturedAudio {
        samples,
        sample_rate,
    })
}

#[cfg(all(test, feature = "audio-capture"))]
mod tests {
    use super::*;

    #[test]
    fn f32_callback_conversion_offline() {
        // stereo frames: (0.5, -0.5)->0, (1.0, 1.0)->32767 (clamped mean)
        let out = f32_interleaved_to_mono_pcm16(&[0.5, -0.5, 1.0, 1.0], 2).unwrap();
        assert_eq!(out, vec![0, 32767]);
        assert!(f32_interleaved_to_mono_pcm16(&[1.0], 2).is_err());
        assert!(f32_interleaved_to_mono_pcm16(&[1.0], 0).is_err());
    }

    #[test]
    fn device_listing_never_panics() {
        let _names = list_input_devices(); // may be empty without hardware
    }
}
