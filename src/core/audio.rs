use std::f64::consts::PI;

pub const SAMPLE_RATE: u32 = 16_000;
pub const CHANNELS: u16 = 1;
pub const BITS_PER_SAMPLE: u16 = 16;

/// Encode signed 16-bit mono 16 kHz PCM samples as a standard 44-byte RIFF WAVE buffer.
pub fn encode_wav_16khz_mono(samples: &[i16]) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_len);
    let byte_rate = SAMPLE_RATE * u32::from(CHANNELS) * u32::from(BITS_PER_SAMPLE / 8);
    let block_align = CHANNELS * (BITS_PER_SAMPLE / 8);

    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&CHANNELS.to_le_bytes());
    out.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&BITS_PER_SAMPLE.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());

    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// First-order high-pass RC filter to remove low-frequency train/HVAC rumble.
#[derive(Debug, Clone)]
pub struct HighPassFilter {
    alpha: f64,
    prev_in: f64,
    prev_out: f64,
}

impl HighPassFilter {
    pub fn new(sample_rate: u32, cutoff_hz: f64) -> Self {
        let rc = 1.0 / (2.0 * PI * cutoff_hz.max(1.0));
        let dt = 1.0 / f64::from(sample_rate.max(1));
        let alpha = rc / (rc + dt);
        Self {
            alpha,
            prev_in: 0.0,
            prev_out: 0.0,
        }
    }

    pub fn process_in_place(&mut self, samples: &mut [i16]) {
        for sample in samples.iter_mut() {
            let x = f64::from(*sample);
            let y = self.alpha * (self.prev_out + x - self.prev_in);
            self.prev_in = x;
            self.prev_out = y;
            *sample = y.clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16;
        }
    }
}

pub fn chunk_rms(samples: &[i16]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let n = f64::from(s) / f64::from(i16::MAX);
            n * n
        })
        .sum();
    (sum_sq / samples.len() as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_header_matches_pcm_length() {
        let samples = vec![0i16, 1000, -1000, 32767, -32768];
        let wav = encode_wav_16khz_mono(&samples);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(wav.len(), 44 + samples.len() * 2);
        let data_len = u32::from_le_bytes(wav[40..44].try_into().unwrap());
        assert_eq!(data_len, 10);
    }

    #[test]
    fn high_pass_removes_dc_offset() {
        let mut hpf = HighPassFilter::new(16_000, 120.0);
        let mut dc = vec![10_000i16; 1600];
        hpf.process_in_place(&mut dc);
        assert!(dc.last().unwrap().abs() < 50);
    }
}
