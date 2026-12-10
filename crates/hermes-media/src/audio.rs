//! Pure audio format math: sample conversion, channel conversion, linear
//! resampling, and PCM chunking. Everything here is deterministic and
//! tested offline; no device is touched.
//!
//! The linear resampler is the always-available baseline (exact for integer
//! rate ratios). The `rubato-resample` feature adds rubato's FFT resampler
//! ([`rubato_resample_f32`]) for higher quality; both must agree on output
//! length for integer ratios.

use crate::error::{MediaError, Result};

/// STT providers and whisper expect 16 kHz mono (Python `_STT_M4A_ENCODE_ARGS`).
pub const STT_SAMPLE_RATE: u32 = 16_000;
/// Vision prep default longest-side cap (Python `auxiliary.vision.max_dimension`).
pub const DEFAULT_VISION_MAX_DIMENSION: u32 = 1568;
/// Vision data-URL byte cap (Python rejects >20MB base64 payloads).
pub const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;

/// Convert an i16 sample to f32 in [-1, 1). Exact for all i16 values within
/// f32 precision at the extremes (32767 -> 32767/32768).
pub fn i16_to_f32(s: i16) -> f32 {
    f32::from(s) / 32768.0
}

/// Convert an f32 sample to i16, clamped to [-32768, 32767] and rounded to
/// nearest (ties away from the value that truncates toward zero in the
/// naive cast; Rust `as` truncates, so round first). NaN maps to 0.
pub fn f32_to_i16(v: f32) -> i16 {
    if v.is_nan() {
        return 0;
    }
    let scaled = (v * 32768.0).round();
    scaled.clamp(-32768.0, 32767.0) as i16
}

/// Downmix interleaved multi-channel i16 to mono by arithmetic mean,
/// truncating toward zero (documented, deterministic).
pub fn downmix_to_mono(interleaved: &[i16], channels: usize) -> Result<Vec<i16>> {
    if channels == 0 {
        return Err(MediaError::InvalidArgument("channels must be >= 1".into()));
    }
    if !interleaved.len().is_multiple_of(channels) {
        return Err(MediaError::InvalidArgument(format!(
            "sample count {} is not a multiple of channels {channels}",
            interleaved.len()
        )));
    }
    if channels == 1 {
        return Ok(interleaved.to_vec());
    }
    let mut out = Vec::with_capacity(interleaved.len() / channels);
    for frame in interleaved.chunks_exact(channels) {
        let sum: i32 = frame.iter().map(|&s| i32::from(s)).sum();
        out.push((sum / channels as i32) as i16);
    }
    Ok(out)
}

/// Upmix mono i16 to `channels` by duplication.
pub fn upmix_from_mono(mono: &[i16], channels: usize) -> Result<Vec<i16>> {
    if channels == 0 {
        return Err(MediaError::InvalidArgument("channels must be >= 1".into()));
    }
    let mut out = Vec::with_capacity(mono.len() * channels);
    for &s in mono {
        out.extend(std::iter::repeat_n(s, channels));
    }
    Ok(out)
}

/// Convert interleaved samples between channel counts via mono intermediate
/// when downmixing, duplication when upmixing.
pub fn convert_channels(interleaved: &[i16], from: usize, to: usize) -> Result<Vec<i16>> {
    if from == to {
        // Still validate the frame alignment.
        let _ = downmix_to_mono(interleaved, from.max(1))?;
        return Ok(interleaved.to_vec());
    }
    if from == 0 || to == 0 {
        return Err(MediaError::InvalidArgument("channels must be >= 1".into()));
    }
    if to > from {
        // General upmix: repeat the frame's channels cyclically? No: only
        // mono->N duplication is well-defined without a fold rule. Reject
        // N->M upmix except from mono so callers never guess silently.
        if from != 1 {
            return Err(MediaError::InvalidArgument(format!(
                "channel upmix {from}->{to} is supported only from mono; downmix to mono first"
            )));
        }
        return upmix_from_mono(interleaved, to);
    }
    let mono = downmix_to_mono(interleaved, from)?;
    if to == 1 {
        Ok(mono)
    } else {
        upmix_from_mono(&mono, to)
    }
}

/// Number of output samples for a rate conversion: `ceil(in * out / in_rate)`
/// computed in integer arithmetic (no float error).
pub fn resampled_len(input_len: usize, in_rate: u32, out_rate: u32) -> Result<usize> {
    if in_rate == 0 || out_rate == 0 {
        return Err(MediaError::InvalidArgument(
            "sample rates must be >= 1".into(),
        ));
    }
    let num = (input_len as u128) * u128::from(out_rate);
    let den = u128::from(in_rate);
    Ok(num.div_ceil(den) as usize)
}

/// Linear-interpolation resampling of mono f32 samples.
///
/// Output `i` samples the input at position `i * in_rate / out_rate`,
/// interpolating between neighbours. For integer downsample ratios this
/// picks exact input samples; for integer upsample ratios interior values
/// are exact midpoints/quarters of neighbours. The final output sample
/// past the last input position clamps to the final input value.
pub fn resample_linear_f32(input: &[f32], in_rate: u32, out_rate: u32) -> Result<Vec<f32>> {
    if in_rate == 0 || out_rate == 0 {
        return Err(MediaError::InvalidArgument(
            "sample rates must be >= 1".into(),
        ));
    }
    if input.is_empty() {
        return Ok(Vec::new());
    }
    if in_rate == out_rate {
        return Ok(input.to_vec());
    }
    let out_len = resampled_len(input.len(), in_rate, out_rate)?;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * f64::from(in_rate) / f64::from(out_rate);
        let lo = pos.floor() as usize;
        if lo + 1 >= input.len() {
            out.push(*input.last().unwrap_or(&0.0));
        } else {
            let frac = (pos - lo as f64) as f32;
            out.push(input[lo] * (1.0 - frac) + input[lo + 1] * frac);
        }
    }
    Ok(out)
}

/// Resample mono i16 samples through the f32 linear path (no clipping:
/// interpolation of in-range values stays in range).
pub fn resample_linear_i16(input: &[i16], in_rate: u32, out_rate: u32) -> Result<Vec<i16>> {
    let f32_in: Vec<f32> = input.iter().map(|&s| i16_to_f32(s)).collect();
    let out = resample_linear_f32(&f32_in, in_rate, out_rate)?;
    Ok(out.iter().map(|&v| f32_to_i16(v)).collect())
}

/// Convert PCM to the STT canonical form: mono 16 kHz i16.
pub fn to_stt_pcm16(interleaved: &[i16], channels: usize, sample_rate: u32) -> Result<Vec<i16>> {
    let mono = downmix_to_mono(interleaved, channels)?;
    resample_linear_i16(&mono, sample_rate, STT_SAMPLE_RATE)
}

/// Duration of `samples` at `sample_rate` in milliseconds (integer division).
pub fn duration_ms(samples: usize, sample_rate: u32) -> Result<u64> {
    if sample_rate == 0 {
        return Err(MediaError::InvalidArgument(
            "sample rate must be >= 1".into(),
        ));
    }
    Ok((samples as u128 * 1000 / u128::from(sample_rate)) as u64)
}

/// Split PCM16 bytes into chunks of at most `max_bytes` (even, so no sample
/// is torn) without dropping any bytes: concatenating the chunks reproduces
/// the input exactly. An odd trailing byte is an error, never silently cut.
pub fn chunk_pcm16_bytes(data: &[u8], max_bytes: usize) -> Result<Vec<Vec<u8>>> {
    if !data.len().is_multiple_of(2) {
        return Err(MediaError::InvalidArgument(format!(
            "pcm16 byte length {} is odd",
            data.len()
        )));
    }
    if max_bytes == 0 {
        return Err(MediaError::InvalidArgument("max_bytes must be >= 1".into()));
    }
    let step = (max_bytes / 2).max(1) * 2;
    if data.is_empty() {
        return Ok(Vec::new());
    }
    Ok(data.chunks(step).map(<[u8]>::to_vec).collect())
}

/// Encode mono i16 samples as little-endian PCM bytes (s16le, the STT wire format).
pub fn pcm16le_bytes(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Decode s16le PCM bytes; odd length is an error, never a panic.
pub fn pcm16le_from_bytes(data: &[u8]) -> Result<Vec<i16>> {
    if !data.len().is_multiple_of(2) {
        return Err(MediaError::InvalidArgument(format!(
            "pcm16le byte length {} is odd",
            data.len()
        )));
    }
    Ok(data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes(*c))
        .collect())
}

/// rubato FFT resampling (feature `rubato-resample`; included by `audio-capture`). Mono f32 in/out.
/// Output length equals `ceil(input_len * out_rate / in_rate)` per rubato's
/// `process_all` contract. Errors map to `InvalidArgument` (bad rates) so
/// callers see one error type.
#[cfg(feature = "rubato-resample")]
pub fn rubato_resample_f32(input: &[f32], in_rate: u32, out_rate: u32) -> Result<Vec<f32>> {
    use rubato::{Fft, FixedSync, Resampler};
    if in_rate == 0 || out_rate == 0 {
        return Err(MediaError::InvalidArgument(
            "sample rates must be >= 1".into(),
        ));
    }
    if input.is_empty() {
        return Ok(Vec::new());
    }
    if in_rate == out_rate {
        return Ok(input.to_vec());
    }
    // rubato needs the input as channel-major slices; chunk size 1024 mirrors
    // its own test guidance for process_all.
    let chunk = 1024usize;
    let mut resampler = Fft::<f32>::new(
        in_rate as usize,
        out_rate as usize,
        chunk,
        1,
        FixedSync::Input,
    )
    .map_err(|e| MediaError::InvalidArgument(format!("rubato resampler: {e}")))?;
    let channels: Vec<Vec<f32>> = vec![input.to_vec()];
    let adapter =
        rubato::audioadapter_buffers::direct::SequentialSliceOfVecs::new(&channels, 1, input.len())
            .map_err(|e| MediaError::InvalidArgument(format!("rubato adapter: {e}")))?;
    let out = resampler
        .process_all(&adapter, input.len(), None)
        .map_err(|e| MediaError::InvalidArgument(format!("rubato process: {e}")))?;
    use rubato::audioadapter::Adapter as _;
    let mut samples = Vec::with_capacity(out.frames());
    for i in 0..out.frames() {
        samples.push(out.read_sample(0, i).unwrap_or(0.0));
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i16_f32_roundtrip_exact() {
        for v in [0i16, 1, -1, 32767, -32768, 12345, -22222] {
            assert_eq!(f32_to_i16(i16_to_f32(v)), v, "v={v}");
        }
        assert_eq!(i16_to_f32(32767), 32767.0 / 32768.0);
        assert_eq!(f32_to_i16(2.0), 32767);
        assert_eq!(f32_to_i16(-2.0), -32768);
        assert_eq!(f32_to_i16(f32::NAN), 0);
        // Rounding, not truncation: 0.5 ulp rounds up in magnitude.
        assert_eq!(f32_to_i16(0.5 / 32768.0), 1);
        assert_eq!(f32_to_i16(-0.5 / 32768.0), -1);
    }

    #[test]
    fn downmix_and_upmix_exact() {
        // (100 + 300)/2 = 200; (100 - 200)/2 = -50
        assert_eq!(
            downmix_to_mono(&[100, 300, 100, -200], 2).unwrap(),
            vec![200, -50]
        );
        assert_eq!(downmix_to_mono(&[5], 1).unwrap(), vec![5]);
        assert!(downmix_to_mono(&[1, 2, 3], 2).is_err());
        assert!(downmix_to_mono(&[1], 0).is_err());
        assert_eq!(
            upmix_from_mono(&[7, -9], 3).unwrap(),
            vec![7, 7, 7, -9, -9, -9]
        );
        assert_eq!(convert_channels(&[100, 300], 2, 1).unwrap(), vec![200]);
        assert_eq!(convert_channels(&[9], 1, 2).unwrap(), vec![9, 9]);
        assert!(convert_channels(&[1, 2, 3, 4], 2, 4).is_err());
        assert_eq!(convert_channels(&[1, 2], 2, 2).unwrap(), vec![1, 2]);
    }

    #[test]
    fn resample_integer_ratios_exact() {
        // 48k -> 16k: every 3rd sample, exact.
        let input: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let out = resample_linear_f32(&input, 48_000, 16_000).unwrap();
        assert_eq!(out, vec![0.0, 3.0, 6.0, 9.0]);
        // 16k -> 48k: exact thirds interpolation.
        let input = vec![0.0f32, 3.0, 6.0];
        let out = resample_linear_f32(&input, 16_000, 48_000).unwrap();
        assert_eq!(out.len(), 9);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 1.0);
        assert_eq!(out[2], 2.0);
        assert_eq!(out[3], 3.0);
        // Identity and empty.
        assert_eq!(
            resample_linear_f32(&[1.0, 2.0], 16_000, 16_000).unwrap(),
            vec![1.0, 2.0]
        );
        assert!(resample_linear_f32(&[], 48_000, 16_000).unwrap().is_empty());
        assert!(resample_linear_f32(&[1.0], 0, 16_000).is_err());
    }

    #[test]
    fn resampled_len_matches_contract() {
        assert_eq!(resampled_len(48_000, 48_000, 16_000).unwrap(), 16_000);
        assert_eq!(resampled_len(1, 44_100, 16_000).unwrap(), 1); // ceil(0.36)
        assert_eq!(resampled_len(0, 48_000, 16_000).unwrap(), 0);
        assert!(resampled_len(10, 0, 16_000).is_err());
    }

    #[test]
    fn stt_conversion_and_pcm_bytes() {
        // stereo 48k -> mono 16k: mean then decimate by 3.
        let mut stereo = Vec::new();
        for i in 0..12i16 {
            stereo.push(i * 100);
            stereo.push(i * 100 + 100); // frame mean = i*100+50
        }
        let pcm = to_stt_pcm16(&stereo, 2, 48_000).unwrap();
        assert_eq!(pcm, vec![50, 350, 650, 950]);
        let bytes = pcm16le_bytes(&pcm);
        assert_eq!(pcm16le_from_bytes(&bytes).unwrap(), pcm);
        assert_eq!(bytes.len(), 8);
        assert!(pcm16le_from_bytes(&[0]).is_err());
        assert_eq!(duration_ms(16_000, 16_000).unwrap(), 1000);
        assert_eq!(duration_ms(8_000, 16_000).unwrap(), 500);
    }

    #[test]
    fn chunking_never_truncates() {
        let data: Vec<u8> = (0..20u8).collect();
        let chunks = chunk_pcm16_bytes(&data, 6).unwrap();
        assert_eq!(chunks.len(), 4); // 6+6+6+2
        let joined: Vec<u8> = chunks.iter().flatten().copied().collect();
        assert_eq!(joined, data);
        assert!(chunk_pcm16_bytes(&[0], 6).is_err());
        assert!(chunk_pcm16_bytes(&data, 0).is_err());
        assert!(chunk_pcm16_bytes(&[], 6).unwrap().is_empty());
    }

    #[cfg(feature = "rubato-resample")]
    #[test]
    fn rubato_matches_length_contract() {
        let input: Vec<f32> = (0..4800).map(|i| i as f32 / 4800.0).collect();
        let out = rubato_resample_f32(&input, 48_000, 16_000).unwrap();
        assert_eq!(out.len(), 1600);
        let up = rubato_resample_f32(&input[..160], 16_000, 48_000).unwrap();
        assert_eq!(up.len(), 480);
        assert!(rubato_resample_f32(&input, 0, 16_000).is_err());
    }
}
