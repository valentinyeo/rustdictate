use aec3::nodes::audio::AudioFormat;
use aec3::pipelines::linear::{self, LinearPipeline};

use crate::core::audio::{chunk_rms, SAMPLE_RATE};

/// 10 ms at 16 kHz mono = 160 samples (native WebRTC AEC3 frame size).
pub const AEC_FRAME_SAMPLES: usize = (SAMPLE_RATE as usize) / 100;

const RENDER_ACTIVE_RMS: f64 = 0.004;
const RENDER_HANGOVER_FRAMES: u32 = 30; // 300 ms tail after speaker sound stops

#[derive(Debug, Clone, Copy)]
pub struct AecFrameStats {
    pub render_rms: f64,
    pub raw_mic_rms: f64,
    pub clean_rms: f64,
    pub render_active: bool,
    pub residual_clamped: bool,
}

/// Pure-Rust WebRTC AEC3 + Noise Suppression wrapper for eliminating speaker bleed
/// (such as YouTube narration or system audio) from microphone input before VAD/STT.
pub struct EchoCanceller {
    pipeline: LinearPipeline,
    render_buf: [f32; AEC_FRAME_SAMPLES],
    capture_buf: [f32; AEC_FRAME_SAMPLES],
    output_buf: [f32; AEC_FRAME_SAMPLES],
    hangover_frames: u32,
}

impl EchoCanceller {
    pub fn new(initial_delay_ms: i32) -> Result<Self, String> {
        let format = AudioFormat::ten_ms(SAMPLE_RATE, 1);
        let pipeline = linear::builder(format, format)
            .enable_high_pass_filter(true)
            .enable_noise_suppression(true)
            .enable_gain_controller2(false)
            .enable_post_filter(false)
            .initial_delay_ms(initial_delay_ms)
            .build()
            .map_err(|e| format!("init AEC3 pipeline failed: {e:?}"))?;

        Ok(Self {
            pipeline,
            render_buf: [0.0; AEC_FRAME_SAMPLES],
            capture_buf: [0.0; AEC_FRAME_SAMPLES],
            output_buf: [0.0; AEC_FRAME_SAMPLES],
            hangover_frames: 0,
        })
    }

    /// Process one 10 ms frame (`160` samples at 16 kHz mono) of speaker loopback (`render`)
    /// and microphone input (`capture`), returning echo-cancelled audio and frame metrics.
    pub fn process_10ms_i16(
        &mut self,
        render: &[i16; AEC_FRAME_SAMPLES],
        capture: &[i16; AEC_FRAME_SAMPLES],
        out: &mut [i16; AEC_FRAME_SAMPLES],
    ) -> AecFrameStats {
        let render_rms = chunk_rms(render);
        let raw_mic_rms = chunk_rms(capture);

        if render_rms >= RENDER_ACTIVE_RMS {
            self.hangover_frames = RENDER_HANGOVER_FRAMES;
        } else if self.hangover_frames > 0 {
            self.hangover_frames -= 1;
        }
        let render_active = self.hangover_frames > 0;

        for i in 0..AEC_FRAME_SAMPLES {
            self.render_buf[i] = f32::from(render[i]) / 32768.0;
            self.capture_buf[i] = f32::from(capture[i]) / 32768.0;
        }

        let _ = self.pipeline.handle_render_frame(&self.render_buf);
        let produced = self
            .pipeline
            .process_capture_frame(&self.capture_buf, &mut self.output_buf)
            .unwrap_or(false);

        if produced {
            for i in 0..AEC_FRAME_SAMPLES {
                let v = if self.output_buf[i].is_finite() {
                    (self.output_buf[i].clamp(-1.0, 1.0) * 32767.0).round() as i16
                } else {
                    0
                };
                out[i] = v;
            }
        } else {
            out.fill(0);
        }

        let mut clean_rms = chunk_rms(out);
        let mut residual_clamped = false;

        // Secondary residual-bleed guard: while system audio is actively playing,
        // if AEC3 heavily attenuated the signal (meaning the mic signal was mostly echo)
        // and only low-level nonlinear speaker residual remains, gate it cleanly so VAD
        // never triggers on faint YouTube leftovers while close-mic speech passes through.
        if render_active
            && raw_mic_rms > 0.005
            && clean_rms < raw_mic_rms * 0.45
            && clean_rms < 0.032
        {
            out.fill(0);
            clean_rms = 0.0;
            residual_clamped = true;
        }

        AecFrameStats {
            render_rms,
            raw_mic_rms,
            clean_rms,
            render_active,
            residual_clamped,
        }
    }
}

/// Deterministic broadband speech-modulated fixture (filtered noise bursts, no stationary
/// sine peaks that trigger WebRTC's narrowband-tone filter freeze) for verifying AEC3 in CI.
pub fn synthesize_speech_like_signal(num_samples: usize) -> Vec<i16> {
    let mut out = Vec::with_capacity(num_samples);
    let mut lcg: u64 = 0x5EED_CAFE_1234_5678;
    let mut lp1 = 0.0f64;
    let mut lp2 = 0.0f64;
    for i in 0..num_samples {
        let t = i as f64 / f64::from(SAMPLE_RATE);
        // Natural syllable cadence (~4 Hz bursts with brief pauses)
        let burst = ((2.0 * std::f64::consts::PI * 3.7 * t).sin() + 0.35).clamp(0.0, 1.0);
        lcg = lcg
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let white = (((lcg >> 33) as f64) / (u32::MAX as f64)) * 2.0 - 1.0;
        // Two-pole speech-band shaping (~300 Hz - 3400 Hz broadband voice spectrum)
        lp1 += 0.38 * (white - lp1);
        lp2 += 0.06 * (lp1 - lp2);
        let speech_band = lp1 - lp2;
        let sample = (speech_band * burst * 24_000.0).clamp(-32767.0, 32767.0) as i16;
        out.push(sample);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suppresses_delayed_speaker_bleed_by_more_than_12_db() {
        let total_frames = 250; // 2.5 seconds
        let delay_samples = 480; // 30 ms acoustic + buffer delay
        let render_all = synthesize_speech_like_signal(total_frames * AEC_FRAME_SAMPLES);
        let mut capture_all = vec![0i16; render_all.len()];
        for i in delay_samples..render_all.len() {
            let direct = f64::from(render_all[i - delay_samples]) * 0.65;
            let refl = if i >= delay_samples + 160 {
                f64::from(render_all[i - delay_samples - 160]) * 0.15
            } else {
                0.0
            };
            capture_all[i] = (direct + refl).clamp(-32767.0, 32767.0) as i16;
        }

        let mut aec = EchoCanceller::new(30).unwrap();
        let mut raw_tail = Vec::new();
        let mut clean_tail = Vec::new();

        for frame_idx in 0..total_frames {
            let start = frame_idx * AEC_FRAME_SAMPLES;
            let r: [i16; AEC_FRAME_SAMPLES] = render_all[start..start + AEC_FRAME_SAMPLES]
                .try_into()
                .unwrap();
            let c: [i16; AEC_FRAME_SAMPLES] = capture_all[start..start + AEC_FRAME_SAMPLES]
                .try_into()
                .unwrap();
            let mut out = [0i16; AEC_FRAME_SAMPLES];
            let _ = aec.process_10ms_i16(&r, &c, &mut out);
            // Evaluate the last 1.0 second after AEC3 converges
            if frame_idx >= 150 {
                raw_tail.extend_from_slice(&c);
                clean_tail.extend_from_slice(&out);
            }
        }

        let raw_rms = chunk_rms(&raw_tail);
        let clean_rms = chunk_rms(&clean_tail);
        assert!(raw_rms > 0.05, "raw echo fixture too quiet: {raw_rms}");
        let suppression_db = 20.0 * (raw_rms / clean_rms.max(1e-7)).log10();
        assert!(
            suppression_db > 12.0,
            "expected >12 dB echo suppression, got {suppression_db:.1} dB (raw={raw_rms:.4}, clean={clean_rms:.4})"
        );
    }

    #[test]
    fn preserves_near_end_voice_when_speakers_are_silent() {
        let total_frames = 80;
        let voice = synthesize_speech_like_signal(total_frames * AEC_FRAME_SAMPLES);
        let silent = [0i16; AEC_FRAME_SAMPLES];
        let mut aec = EchoCanceller::new(30).unwrap();
        let mut clean = Vec::new();

        for frame_idx in 0..total_frames {
            let start = frame_idx * AEC_FRAME_SAMPLES;
            let c: [i16; AEC_FRAME_SAMPLES] =
                voice[start..start + AEC_FRAME_SAMPLES].try_into().unwrap();
            let mut out = [0i16; AEC_FRAME_SAMPLES];
            let _ = aec.process_10ms_i16(&silent, &c, &mut out);
            if frame_idx >= 20 {
                clean.extend_from_slice(&out);
            }
        }

        let voice_rms = chunk_rms(&voice[20 * AEC_FRAME_SAMPLES..]);
        let clean_rms = chunk_rms(&clean);
        assert!(
            clean_rms > voice_rms * 0.45,
            "near-end voice over-attenuated: voice={voice_rms:.4}, clean={clean_rms:.4}"
        );
    }
}
