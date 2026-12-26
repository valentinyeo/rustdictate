use proptest::prelude::*;
use rustdictate::core::aec::{EchoCanceller, AEC_FRAME_SAMPLES};
use rustdictate::core::audio::encode_wav_16khz_mono;
use rustdictate::core::config::{ApiKey, AppConfig, NoiseMode, VadConfig};
use rustdictate::core::stt::{build_cohere_multipart, is_retriable_status};
use rustdictate::core::vad::{UtteranceAccumulator, VadEvent, VoiceActivityDetector};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    #[test]
    fn wav_encoding_preserves_exact_pcm_payload_and_sizes(samples in prop::collection::vec(any::<i16>(), 0..2048)) {
        let wav = encode_wav_16khz_mono(&samples);
        prop_assert_eq!(&wav[0..4], b"RIFF");
        prop_assert_eq!(&wav[8..12], b"WAVE");
        prop_assert_eq!(&wav[36..40], b"data");
        prop_assert_eq!(wav.len(), 44 + samples.len() * 2);
        let data_len = u32::from_le_bytes(wav[40..44].try_into().unwrap()) as usize;
        prop_assert_eq!(data_len, samples.len() * 2);
        let riff_len = u32::from_le_bytes(wav[4..8].try_into().unwrap()) as usize;
        prop_assert_eq!(riff_len, 36 + data_len);
    }

    #[test]
    fn cohere_multipart_always_preserves_model_lang_and_audio(
        model in "[a-z0-9._-]{3,28}",
        lang in "[a-z]{2,4}",
        payload in prop::collection::vec(any::<u8>(), 0..512),
    ) {
        let body = build_cohere_multipart("BOUND42", &model, &lang, &payload);
        prop_assert!(body.starts_with(b"--BOUND42\r\n"));
        prop_assert!(body.ends_with(b"--BOUND42--\r\n"));
        let model_hdr = format!("name=\"model\"\r\n\r\n{model}\r\n");
        let lang_hdr = format!("name=\"language\"\r\n\r\n{lang}\r\n");
        prop_assert!(body.windows(model_hdr.len()).any(|w| w == model_hdr.as_bytes()));
        prop_assert!(body.windows(lang_hdr.len()).any(|w| w == lang_hdr.as_bytes()));
        if !payload.is_empty() {
            prop_assert!(body.windows(payload.len()).any(|w| w == payload.as_slice()));
        }
    }

    #[test]
    fn api_key_debug_never_leaks_secret(secret in "[A-Za-z0-9_-]{8,64}") {
        let key = ApiKey::new(secret.clone());
        let formatted = format!("{key:?}");
        prop_assert!(!formatted.contains(&secret));
    }

    #[test]
    fn utterance_accumulator_bounds_pre_roll_and_output(
        events in prop::collection::vec(0u8..4, 1..40),
        max_pre in 1usize..6,
    ) {
        let max_samples = 16_000usize;
        let mut acc = UtteranceAccumulator::new(max_pre, max_samples);
        let chunk = vec![123i16; 1600];
        for code in events {
            let ev = match code {
                0 => VadEvent::Silence,
                1 => VadEvent::SpeechStarted,
                2 => VadEvent::Speaking,
                _ => VadEvent::SilenceDetected,
            };
            if let Some(utt) = acc.push_event(ev, &chunk) {
                prop_assert!(utt.len() <= max_samples);
                prop_assert!(!utt.is_empty());
            }
            prop_assert!(acc.pre_roll_len() <= max_pre);
        }
    }
}

#[test]
fn train_noise_mode_enforces_strict_floors_and_retry_table_is_exact() {
    let cfg = VadConfig {
        noise_mode: NoiseMode::Train,
        energy_threshold: 0.001,
        speech_start_chunks: 1,
        ..VadConfig::default()
    };
    let eff = cfg.effective();
    assert!(eff.adaptive_noise);
    assert!(eff.energy_threshold >= 0.018);
    assert!(eff.noise_multiplier >= 4.0);
    assert!(eff.speech_start_chunks >= 4);

    let vad = VoiceActivityDetector::new(eff, 500);
    assert!(vad.effective_threshold(false) >= vad.effective_threshold(true));

    for code in [408, 429, 500, 502, 503, 504] {
        assert!(is_retriable_status(code));
    }
    for code in [200, 400, 401, 403, 404] {
        assert!(!is_retriable_status(code));
    }

    let mut app = AppConfig::default();
    assert_eq!(app.toggle_en_de(), "de");
    assert_eq!(app.toggle_en_de(), "en");

    // Silent speaker + silent mic must remain completely silent after AEC3
    let mut aec = EchoCanceller::new(30).unwrap();
    let zeros = [0i16; AEC_FRAME_SAMPLES];
    let mut out = [123i16; AEC_FRAME_SAMPLES];
    for _ in 0..20 {
        let stats = aec.process_10ms_i16(&zeros, &zeros, &mut out);
        assert!(stats.clean_rms < 1e-4);
        assert!(!stats.render_active);
    }
}
