use std::collections::VecDeque;

use crate::core::audio::chunk_rms;
use crate::core::config::VadConfig;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadEvent {
    SpeechStarted,
    Speaking,
    SilenceDetected,
    Silence,
}

#[derive(Debug, Clone)]
pub struct VoiceActivityDetector {
    cfg: VadConfig,
    pause_ms: u64,
    is_speaking: bool,
    speech_start_count: usize,
    silence_ms: u64,
    noise_floor: f64,
    noise_floor_ready: bool,
    last_rms: f64,
    last_threshold: f64,
}

impl VoiceActivityDetector {
    pub fn new(cfg: VadConfig, pause_ms: u64) -> Self {
        Self {
            cfg: cfg.effective(),
            pause_ms: pause_ms.max(200),
            is_speaking: false,
            speech_start_count: 0,
            silence_ms: 0,
            noise_floor: 0.0,
            noise_floor_ready: false,
            last_rms: 0.0,
            last_threshold: 0.0,
        }
    }

    pub fn is_speaking(&self) -> bool {
        self.is_speaking
    }

    pub fn last_rms(&self) -> f64 {
        self.last_rms
    }

    pub fn last_threshold(&self) -> f64 {
        self.last_threshold
    }

    pub fn reset(&mut self) {
        self.is_speaking = false;
        self.speech_start_count = 0;
        self.silence_ms = 0;
    }

    pub fn effective_threshold(&self, speaking: bool) -> f64 {
        let mut threshold = f64::from(self.cfg.energy_threshold);
        if !self.cfg.adaptive_noise {
            return threshold;
        }
        let min_start = f64::from(self.cfg.min_start_threshold);
        if min_start > threshold {
            threshold = min_start;
        }
        if self.noise_floor_ready {
            let adaptive = self.noise_floor * f64::from(self.cfg.noise_multiplier);
            if adaptive > threshold {
                threshold = adaptive;
            }
        }
        if speaking {
            let mut release = threshold * 0.60;
            let mut min_release = f64::from(self.cfg.energy_threshold);
            if min_start * 0.55 > min_release {
                min_release = min_start * 0.55;
            }
            if release < min_release {
                release = min_release;
            }
            return release;
        }
        threshold
    }

    fn update_noise_floor(&mut self, rms: f64) {
        if !self.cfg.adaptive_noise || rms < 0.0 {
            return;
        }
        if !self.noise_floor_ready {
            self.noise_floor = rms;
            self.noise_floor_ready = true;
            return;
        }
        if rms > self.noise_floor * 3.0 && rms > f64::from(self.cfg.min_start_threshold) * 0.75 {
            return;
        }
        let alpha = if rms < self.noise_floor { 0.20 } else { 0.04 };
        self.noise_floor += alpha * (rms - self.noise_floor);
    }

    pub fn process_chunk(&mut self, samples: &[i16], chunk_ms: u64) -> VadEvent {
        let rms = chunk_rms(samples);
        self.last_rms = rms;
        let threshold = self.effective_threshold(self.is_speaking);
        self.last_threshold = threshold;

        if rms > threshold {
            self.silence_ms = 0;
            if !self.is_speaking {
                self.speech_start_count += 1;
                if self.speech_start_count < self.cfg.speech_start_chunks {
                    return VadEvent::Silence;
                }
                self.is_speaking = true;
                return VadEvent::SpeechStarted;
            }
            return VadEvent::Speaking;
        }

        self.speech_start_count = 0;
        if !self.is_speaking {
            self.update_noise_floor(rms);
            return VadEvent::Silence;
        }

        self.silence_ms = self.silence_ms.saturating_add(chunk_ms);
        if self.silence_ms >= self.pause_ms {
            self.is_speaking = false;
            self.silence_ms = 0;
            return VadEvent::SilenceDetected;
        }
        VadEvent::Speaking
    }
}

/// Accumulates pre-roll + voiced chunks into bounded phrase utterances.
#[derive(Debug, Clone)]
pub struct UtteranceAccumulator {
    pre_roll: VecDeque<Vec<i16>>,
    max_pre_roll_chunks: usize,
    active_samples: Vec<i16>,
    max_utterance_samples: usize,
    recording: bool,
}

impl UtteranceAccumulator {
    pub fn new(max_pre_roll_chunks: usize, max_utterance_samples: usize) -> Self {
        Self {
            pre_roll: VecDeque::with_capacity(max_pre_roll_chunks + 1),
            max_pre_roll_chunks: max_pre_roll_chunks.max(1),
            active_samples: Vec::new(),
            max_utterance_samples: max_utterance_samples.max(16_000),
            recording: false,
        }
    }

    pub fn is_recording(&self) -> bool {
        self.recording
    }

    pub fn pre_roll_len(&self) -> usize {
        self.pre_roll.len()
    }

    pub fn push_event(&mut self, event: VadEvent, chunk: &[i16]) -> Option<Vec<i16>> {
        match event {
            VadEvent::Silence => {
                self.recording = false;
                if self.pre_roll.len() >= self.max_pre_roll_chunks {
                    self.pre_roll.pop_front();
                }
                self.pre_roll.push_back(chunk.to_vec());
                None
            }
            VadEvent::SpeechStarted => {
                self.active_samples.clear();
                while let Some(prev) = self.pre_roll.pop_front() {
                    self.append_bounded(&prev);
                }
                self.append_bounded(chunk);
                self.recording = true;
                None
            }
            VadEvent::Speaking => {
                if self.recording {
                    self.append_bounded(chunk);
                    if self.active_samples.len() >= self.max_utterance_samples {
                        self.recording = false;
                        return Some(std::mem::take(&mut self.active_samples));
                    }
                }
                None
            }
            VadEvent::SilenceDetected => {
                self.recording = false;
                if self.active_samples.is_empty() {
                    None
                } else {
                    Some(std::mem::take(&mut self.active_samples))
                }
            }
        }
    }

    pub fn flush(&mut self) -> Option<Vec<i16>> {
        self.recording = false;
        if self.active_samples.is_empty() {
            None
        } else {
            Some(std::mem::take(&mut self.active_samples))
        }
    }

    fn append_bounded(&mut self, chunk: &[i16]) {
        let remaining = self
            .max_utterance_samples
            .saturating_sub(self.active_samples.len());
        let take = remaining.min(chunk.len());
        self.active_samples.extend_from_slice(&chunk[..take]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_speech_then_emits_utterance_on_pause() {
        let mut vad = VoiceActivityDetector::new(VadConfig::default(), 400);
        let mut acc = UtteranceAccumulator::new(3, 16_000 * 60);
        let quiet = vec![10i16; 1600];
        let loud = vec![6000i16; 1600];

        assert_eq!(vad.process_chunk(&quiet, 100), VadEvent::Silence);
        assert!(acc.push_event(VadEvent::Silence, &quiet).is_none());

        let e1 = vad.process_chunk(&loud, 100);
        assert_eq!(e1, VadEvent::Silence);
        let e2 = vad.process_chunk(&loud, 100);
        assert_eq!(e2, VadEvent::SpeechStarted);
        assert!(acc.push_event(e2, &loud).is_none());

        let mut emitted = None;
        for _ in 0..5 {
            let ev = vad.process_chunk(&quiet, 100);
            if let Some(u) = acc.push_event(ev, &quiet) {
                emitted = Some(u);
            }
        }
        let samples = emitted.expect("should emit utterance after pause");
        assert!(samples.len() >= 3200);
    }
}
