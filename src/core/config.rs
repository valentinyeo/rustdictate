use serde::{Deserialize, Serialize};
use std::env;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

pub const COHERE_MODEL_STANDARD: &str = "cohere-transcribe-2.0";
pub const COHERE_MODEL_NANO: &str = "cohere-transcribe-2.0-nano";
pub const DEEPGRAM_MODEL_NOVA3: &str = "nova-3";

#[derive(Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ApiKey(String);

impl ApiKey {
    pub fn new(raw: impl Into<String>) -> Self {
        Self(raw.into().trim().to_string())
    }

    pub fn expose(&self) -> &str {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.trim().is_empty()
    }
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        #[cfg(feature = "break-invariant")]
        {
            return write!(f, "ApiKey({})", self.0);
        }
        #[cfg(not(feature = "break-invariant"))]
        {
            write!(f, "ApiKey(***REDACTED***)")
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum SttProvider {
    #[default]
    Cohere,
    Deepgram,
}

impl SttProvider {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cohere => "cohere",
            Self::Deepgram => "deepgram",
        }
    }

    pub fn parse_loose(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "deepgram" | "dg" | "nova" | "nova-3" => Self::Deepgram,
            _ => Self::Cohere,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum NoiseMode {
    #[default]
    Normal,
    Train,
}

impl NoiseMode {
    pub fn parse_loose(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "train" | "travel" | "noisy" | "noisy_travel" | "noisy-travel" => Self::Train,
            _ => Self::Normal,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SttSection {
    pub provider: SttProvider,
}

impl Default for SttSection {
    fn default() -> Self {
        Self {
            provider: SttProvider::Cohere,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CohereConfig {
    pub api_key: ApiKey,
    pub model: String,
    pub language: String,
}

impl Default for CohereConfig {
    fn default() -> Self {
        Self {
            api_key: ApiKey::default(),
            model: COHERE_MODEL_STANDARD.to_string(),
            language: "en".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DeepgramConfig {
    pub api_key: ApiKey,
    pub language: String,
    pub model: String,
    pub punctuate: bool,
    pub smart_format: bool,
    pub filler_words: bool,
    pub holdback: bool,
    pub keyterms: Vec<String>,
}

impl Default for DeepgramConfig {
    fn default() -> Self {
        Self {
            api_key: ApiKey::default(),
            language: "en".to_string(),
            model: DEEPGRAM_MODEL_NOVA3.to_string(),
            punctuate: true,
            smart_format: true,
            filler_words: false,
            holdback: false,
            keyterms: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioConfig {
    pub push_to_talk: bool,
    pub silence_threshold_ms: u64,
    pub phrase_pause_ms: u64,
    pub duck_volume: f32,
    pub duck_enabled: bool,
    pub ignore_system_audio: bool,
    pub auto_pause_on_media: bool,
    pub device_name: String,
    pub zero_latency: bool,
    pub battery_budget_saver: bool,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            push_to_talk: false,
            silence_threshold_ms: 5000,
            phrase_pause_ms: 1100,
            duck_volume: 0.05,
            duck_enabled: false,
            ignore_system_audio: true,
            auto_pause_on_media: false,
            device_name: String::new(),
            zero_latency: true,
            battery_budget_saver: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VadConfig {
    pub energy_threshold: f32,
    pub adaptive_noise: bool,
    pub noise_multiplier: f32,
    pub min_start_threshold: f32,
    pub speech_start_chunks: usize,
    pub noise_mode: NoiseMode,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            energy_threshold: 0.012,
            adaptive_noise: true,
            noise_multiplier: 3.0,
            min_start_threshold: 0.012,
            speech_start_chunks: 2,
            noise_mode: NoiseMode::Normal,
        }
    }
}

impl VadConfig {
    pub fn effective(&self) -> Self {
        let mut out = self.clone();
        if out.energy_threshold < 0.005 {
            out.energy_threshold = 0.012;
        }
        if out.noise_multiplier <= 0.0 {
            out.noise_multiplier = 3.0;
        }
        if out.min_start_threshold <= 0.0 {
            out.min_start_threshold = 0.012;
        }
        if out.speech_start_chunks == 0 {
            out.speech_start_chunks = 2;
        }
        if out.noise_mode == NoiseMode::Train {
            out.adaptive_noise = true;
            if out.energy_threshold < 0.018 {
                out.energy_threshold = 0.018;
            }
            if out.noise_multiplier < 4.0 {
                out.noise_multiplier = 4.0;
            }
            if out.min_start_threshold < 0.020 {
                out.min_start_threshold = 0.020;
            }
            if out.speech_start_chunks < 4 {
                out.speech_start_chunks = 4;
            }
        }
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct DiagnosticsConfig {
    pub save_failed_audio: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct KeyboardConfig {
    pub injection: String,
}

impl Default for KeyboardConfig {
    fn default() -> Self {
        Self {
            injection: "paste".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub profile: String,
    pub stt: SttSection,
    pub cohere: CohereConfig,
    pub deepgram: DeepgramConfig,
    pub audio: AudioConfig,
    pub vad: VadConfig,
    pub diagnostics: DiagnosticsConfig,
    pub keyboard: KeyboardConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            profile: "custom".to_string(),
            stt: SttSection::default(),
            cohere: CohereConfig::default(),
            deepgram: DeepgramConfig::default(),
            audio: AudioConfig::default(),
            vad: VadConfig::default(),
            diagnostics: DiagnosticsConfig::default(),
            keyboard: KeyboardConfig::default(),
        }
    }
}

impl AppConfig {
    pub fn default_config_path() -> PathBuf {
        if let Ok(custom) = env::var("RUSTDICTATE_CONFIG") {
            let trimmed = custom.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        if let Ok(appdata) = env::var("APPDATA") {
            let trimmed = appdata.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("dictation").join("config.toml");
            }
        }
        if let Ok(home) = env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join(".config")
                    .join("dictation")
                    .join("config.toml");
            }
        }
        PathBuf::from("config.toml")
    }

    pub fn parse_toml(raw: &str) -> Result<Self, String> {
        let mut cfg: Self = toml::from_str(raw).map_err(|e| format!("invalid config.toml: {e}"))?;
        if !raw.contains("[cohere]") && !cfg.deepgram.language.trim().is_empty() {
            cfg.cohere.language = cfg.deepgram.language.clone();
        }
        cfg.normalize();
        Ok(cfg)
    }

    pub fn normalize(&mut self) {
        if self.cohere.model.trim().is_empty() {
            self.cohere.model = COHERE_MODEL_STANDARD.to_string();
        }
        if self.cohere.language.trim().is_empty() {
            self.cohere.language = if self.deepgram.language.trim().is_empty() {
                "en".to_string()
            } else {
                self.deepgram.language.clone()
            };
        }
        if self.deepgram.model.trim().is_empty() {
            self.deepgram.model = DEEPGRAM_MODEL_NOVA3.to_string();
        }
        if self.deepgram.language.trim().is_empty() {
            self.deepgram.language = "en".to_string();
        }
        if self.audio.phrase_pause_ms < 300 {
            self.audio.phrase_pause_ms = 1100;
        }
        if self.audio.silence_threshold_ms < 500 {
            self.audio.silence_threshold_ms = 5000;
        }
        if self.keyboard.injection != "type" {
            self.keyboard.injection = "paste".to_string();
        }
    }

    pub fn apply_env_overrides(&mut self) {
        if let Ok(v) = env::var("COHERE_API_KEY") {
            if !v.trim().is_empty() {
                self.cohere.api_key = ApiKey::new(v);
            }
        }
        if let Ok(v) = env::var("DEEPGRAM_API_KEY") {
            if !v.trim().is_empty() {
                self.deepgram.api_key = ApiKey::new(v);
            }
        }
        if let Ok(v) = env::var("RUSTDICTATE_PROVIDER") {
            if !v.trim().is_empty() {
                self.stt.provider = SttProvider::parse_loose(&v);
            }
        }
    }

    pub fn load_from_path(path: &Path) -> Self {
        let mut cfg = match fs::read_to_string(path) {
            Ok(raw) => Self::parse_toml(&raw).unwrap_or_default(),
            Err(_) => Self::default(),
        };
        cfg.apply_env_overrides();
        cfg
    }

    pub fn load() -> Self {
        Self::load_from_path(&Self::default_config_path())
    }

    pub fn save_atomic(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create config dir: {e}"))?;
        }
        let body = toml::to_string_pretty(self).map_err(|e| format!("serialize config: {e}"))?;
        let tmp = path.with_extension(format!("toml.tmp.{}", std::process::id()));
        fs::write(&tmp, body).map_err(|e| format!("write temp config: {e}"))?;
        if fs::rename(&tmp, path).is_err() {
            let _ = fs::remove_file(path);
            fs::rename(&tmp, path).map_err(|e| format!("replace config: {e}"))?;
        }
        Ok(())
    }

    pub fn active_language(&self) -> &str {
        match self.stt.provider {
            SttProvider::Cohere => &self.cohere.language,
            SttProvider::Deepgram => &self.deepgram.language,
        }
    }

    pub fn set_language_both(&mut self, lang: &str) {
        self.cohere.language = lang.to_string();
        self.deepgram.language = lang.to_string();
    }

    pub fn toggle_en_de(&mut self) -> &str {
        let next = if self.active_language() == "en" {
            "de"
        } else {
            "en"
        };
        self.set_language_both(next);
        self.active_language()
    }

    pub fn has_active_key(&self) -> bool {
        match self.stt.provider {
            SttProvider::Cohere => !self.cohere.api_key.is_empty(),
            SttProvider::Deepgram => !self.deepgram.api_key.is_empty(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_key_debug_is_redacted() {
        let k = ApiKey::new("super-secret-cohere-token-12345");
        let dbg = format!("{k:?}");
        assert!(!dbg.contains("super-secret"));
        assert!(dbg.contains("REDACTED"));
    }

    #[test]
    fn loads_legacy_go_dictate_toml_cleanly() {
        let legacy = r#"
profile = 'custom'

[deepgram]
api_key = 'dg_test_key'
language = 'de'
model = 'nova-3'
punctuate = true
smart_format = true

[audio]
silence_threshold_ms = 5000
device_name = 'Microphone (3- KLIM Talk)'
"#;
        let cfg = AppConfig::parse_toml(legacy).unwrap();
        assert_eq!(cfg.stt.provider, SttProvider::Cohere);
        assert_eq!(cfg.cohere.model, COHERE_MODEL_STANDARD);
        assert_eq!(cfg.cohere.language, "de");
        assert_eq!(cfg.deepgram.api_key.expose(), "dg_test_key");
        assert_eq!(cfg.audio.device_name, "Microphone (3- KLIM Talk)");
    }
}
