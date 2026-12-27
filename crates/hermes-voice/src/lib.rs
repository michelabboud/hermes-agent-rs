//! `hermes-voice` — live voice pipeline for the Hermes Rust port
//! (Wave 5, W5-C).
//!
//! Everything is trait-driven so the whole pipeline tests offline on
//! synthetic PCM — no audio hardware, no network in tests:
//!
//! - [`source`] — [`source::AudioSource`] (mono i16 frames) +
//!   [`source::FakeSource`]; cpal capture behind `audio-capture`.
//! - [`vad`] — energy + zero-crossing-rate VAD with confirmation/dip
//!   hangover counters (Python recorder parity), pure logic.
//! - [`wake`] — [`wake::WakeWord`] + energy-streak fake detector with
//!   confirmation frames and cooldown; sherpa-onnx behind
//!   `wake-sherpa`.
//! - [`playback`] — [`playback::Playback`] + recording
//!   [`playback::FakeSink`]; rodio behind `playback-rodio`.
//! - [`barge`] — full-duplex barge-in detector (quiet-floor
//!   calibration, phase-clamped trigger, grace, 80% trip vote) plus
//!   the speaking-state [`barge::BargeMonitor`] that cuts playback.
//! - [`live`] — GPT-Live SDP offer builder + answer parser (typed
//!   errors on malformed SDP), session-config builder, and the
//!   conversation state machine over an injected
//!   [`live::LiveTransport`].
//! - [`pipeline`] — [`pipeline::VoicePipeline`] wiring the seams into
//!   wake → listen → speak/barge → listen.
//!
//! Hard constraints honoured: this crate owns **no database**, binds
//! **no ports** (the SDP `m=` port field is the RFC 4566 dummy; no
//! socket is ever opened), and touches no user files. Native/audio
//! backends (cpal, rodio, sherpa-onnx) are default-off features: the
//! default build is pure and green offline.

pub mod barge;
pub mod error;
pub mod live;
pub mod pipeline;
pub mod playback;
pub mod recording;
pub mod source;
pub mod stats;
pub mod vad;
pub mod wake;

pub use barge::{BargeConfig, BargeDetector, BargeInterrupt, BargeMonitor, BargePhase, BargeState};
pub use error::{Result, VoiceError};
pub use live::{
    ConversationState, CreatedSession, FakeLiveTransport, GPT_LIVE_VOICES, LIVE_PERSONA,
    LiveCredentialKind, LiveSession, LiveStatus, LiveTransport, SdpMedia, SdpOfferParams,
    SdpSession, VOICE_LIVE_TURN_NOTE, build_sdp_offer, build_session_config,
    build_session_config_with_credential, live_instructions, live_model, live_status,
    live_status_with_credential, parse_sdp, parse_sdp_answer, voice_chat_mode,
    voice_live_turn_note,
};
pub use pipeline::{PipelineEvent, PipelineState, VoicePipeline};
pub use playback::{FakeSink, Playback};
pub use source::{AudioSource, FakeSource, downmix_i16, interleaved_f32_to_mono};
pub use stats::{FRAME_MS, FRAME_SAMPLES, FrameStats, SAMPLE_RATE, frame_stats};
pub use vad::{UtteranceEnd, VadConfig, VadDetector, VadEvent};
pub use wake::{
    FakeWakeWord, WakeWord, clamp_confirmation_frames, clamp_sensitivity, sherpa_threshold,
};

#[cfg(feature = "playback-rodio")]
pub use playback::RodioSink;
#[cfg(feature = "audio-capture")]
pub use source::CpalSource;
#[cfg(feature = "wake-sherpa")]
pub use wake::SherpaWakeWord;

/// Synthetic PCM builders for offline tests (canonical 480-sample
/// frames unless stated). Deterministic — no RNG state.
#[cfg(test)]
pub(crate) mod synth {
    use crate::stats::FRAME_SAMPLES;

    /// All-zero frame.
    pub fn silence_frame() -> Vec<i16> {
        vec![0; FRAME_SAMPLES]
    }

    /// `count` copies of a frame.
    pub fn silence_run(count: usize) -> Vec<Vec<i16>> {
        vec![silence_frame(); count]
    }

    /// Sine tone frame at `freq` Hz with `amplitude` peak.
    pub fn tone_frame(freq: f64, amplitude: i16) -> Vec<i16> {
        (0..FRAME_SAMPLES)
            .map(|i| {
                (f64::from(amplitude)
                    * (2.0 * std::f64::consts::PI * freq * i as f64 / 16_000.0).sin())
                    as i16
            })
            .collect()
    }

    /// `count` copies of a tone frame.
    pub fn tone_run(freq: f64, amplitude: i16, count: usize) -> Vec<Vec<i16>> {
        vec![tone_frame(freq, amplitude); count]
    }

    /// Constant DC frame (RMS == amplitude, ZCR == 0).
    pub fn dc_frame(amplitude: i16) -> Vec<i16> {
        vec![amplitude; FRAME_SAMPLES]
    }

    /// `count` copies of a DC frame.
    pub fn dc_run(amplitude: i16, count: usize) -> Vec<Vec<i16>> {
        vec![dc_frame(amplitude); count]
    }

    /// Deterministic broadband-noise frame (LCG) at `amplitude` peak —
    /// high RMS with ZCR near 0.5.
    pub fn noise_frame(amplitude: i16, seed: u32) -> Vec<i16> {
        let mut state = seed.wrapping_add(1).max(1);
        (0..FRAME_SAMPLES)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let unit = (state >> 16) as i32 % 65_536;
                ((unit - 32_768) * i32::from(amplitude) / 32_768) as i16
            })
            .collect()
    }

    /// `count` noise frames with advancing seeds.
    pub fn noise_run(amplitude: i16, count: usize, seed: u32) -> Vec<Vec<i16>> {
        (0..count)
            .map(|i| noise_frame(amplitude, seed.wrapping_add(i as u32)))
            .collect()
    }
}
