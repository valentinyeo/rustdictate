use std::env;
use std::thread;
use std::time::Duration;

use crate::core::config::{AppConfig, SttProvider};

pub const DEFAULT_COHERE_BASE_URL: &str = "https://api.cohere.com";
pub const DEFAULT_DEEPGRAM_BASE_URL: &str = "https://api.deepgram.com";

pub fn resolve_cohere_base_url() -> String {
    env::var("COHERE_BASE_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_COHERE_BASE_URL.to_string())
}

pub fn resolve_deepgram_base_url() -> String {
    env::var("DEEPGRAM_BASE_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_DEEPGRAM_BASE_URL.to_string())
}

pub fn is_retriable_status(status: u16) -> bool {
    matches!(status, 408 | 429 | 500 | 502 | 503 | 504)
}

/// Build an RFC 7578 multipart/form-data payload for Cohere `/v2/audio/transcriptions`.
pub fn build_cohere_multipart(
    boundary: &str,
    model: &str,
    language: &str,
    wav_bytes: &[u8],
) -> Vec<u8> {
    let mut body = Vec::with_capacity(wav_bytes.len() + 512);
    let fields = [("model", model), ("language", language)];
    for (name, val) in fields {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
        );
        body.extend_from_slice(val.as_bytes());
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n",
    );
    body.extend_from_slice(b"Content-Type: audio/wav\r\n\r\n");
    body.extend_from_slice(wav_bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

pub fn extract_cohere_text(raw_json: &str) -> Result<String, String> {
    let val: serde_json::Value =
        serde_json::from_str(raw_json).map_err(|e| format!("invalid Cohere JSON: {e}"))?;
    let text = val
        .get("text")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| "missing `text` in Cohere response".to_string())?;
    Ok(text.trim().to_string())
}

pub fn build_deepgram_url(base_url: &str, cfg: &AppConfig) -> String {
    let mut url = format!(
        "{}/v1/listen?model={}&language={}&punctuate={}&smart_format={}&filler_words={}",
        base_url.trim_end_matches('/'),
        percent_encode(&cfg.deepgram.model),
        percent_encode(&cfg.deepgram.language),
        cfg.deepgram.punctuate,
        cfg.deepgram.smart_format,
        cfg.deepgram.filler_words
    );
    if !cfg.audio.battery_budget_saver {
        for kt in &cfg.deepgram.keyterms {
            let trimmed = kt.trim();
            if !trimmed.is_empty() {
                url.push_str("&keyterm=");
                url.push_str(&percent_encode(trimmed));
            }
        }
    }
    url
}

pub fn extract_deepgram_text(raw_json: &str) -> Result<String, String> {
    let val: serde_json::Value =
        serde_json::from_str(raw_json).map_err(|e| format!("invalid Deepgram JSON: {e}"))?;
    let text = val
        .pointer("/results/channels/0/alternatives/0/transcript")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    Ok(text.trim().to_string())
}

pub fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

pub fn transcribe_wav(cfg: &AppConfig, wav_bytes: &[u8]) -> Result<String, String> {
    match cfg.stt.provider {
        SttProvider::Cohere => transcribe_cohere(
            &resolve_cohere_base_url(),
            cfg.cohere.api_key.expose(),
            &cfg.cohere.model,
            &cfg.cohere.language,
            wav_bytes,
        ),
        SttProvider::Deepgram => transcribe_deepgram(
            &resolve_deepgram_base_url(),
            cfg.deepgram.api_key.expose(),
            cfg,
            wav_bytes,
        ),
    }
}

pub fn transcribe_cohere(
    base_url: &str,
    api_key: &str,
    model: &str,
    language: &str,
    wav_bytes: &[u8],
) -> Result<String, String> {
    if api_key.trim().is_empty() {
        return Err("Cohere API key is not configured".to_string());
    }
    let url = format!("{}/v2/audio/transcriptions", base_url.trim_end_matches('/'));
    let boundary = "----RustDictateBoundary7f9a3e2c";
    let body = build_cohere_multipart(boundary, model, language, wav_bytes);
    let content_type = format!("multipart/form-data; boundary={boundary}");

    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(30))
        .build();

    let mut last_err = String::new();
    for attempt in 0..3u32 {
        let resp = agent
            .post(&url)
            .set("Authorization", &format!("Bearer {api_key}"))
            .set("Content-Type", &content_type)
            .set("User-Agent", "RustDictate/0.1")
            .send_bytes(&body);

        match resp {
            Ok(ok) => {
                let raw = ok
                    .into_string()
                    .map_err(|e| format!("read Cohere response: {e}"))?;
                return extract_cohere_text(&raw);
            }
            Err(ureq::Error::Status(code, resp)) => {
                let detail = resp.into_string().unwrap_or_default();
                last_err = format!("Cohere HTTP {code}: {}", detail.trim());
                if is_retriable_status(code) && attempt < 2 {
                    thread::sleep(Duration::from_millis(300 * u64::from(attempt + 1)));
                    continue;
                }
                return Err(last_err);
            }
            Err(ureq::Error::Transport(t)) => {
                last_err = format!("Cohere network error: {t}");
                if attempt < 2 {
                    thread::sleep(Duration::from_millis(300 * u64::from(attempt + 1)));
                    continue;
                }
                return Err(last_err);
            }
        }
    }
    Err(last_err)
}

pub fn transcribe_deepgram(
    base_url: &str,
    api_key: &str,
    cfg: &AppConfig,
    wav_bytes: &[u8],
) -> Result<String, String> {
    if api_key.trim().is_empty() {
        return Err("Deepgram API key is not configured".to_string());
    }
    let url = build_deepgram_url(base_url, cfg);
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(30))
        .build();

    let mut last_err = String::new();
    for attempt in 0..3u32 {
        let resp = agent
            .post(&url)
            .set("Authorization", &format!("Token {api_key}"))
            .set("Content-Type", "audio/wav")
            .set("User-Agent", "RustDictate/0.1")
            .send_bytes(wav_bytes);

        match resp {
            Ok(ok) => {
                let raw = ok
                    .into_string()
                    .map_err(|e| format!("read Deepgram response: {e}"))?;
                return extract_deepgram_text(&raw);
            }
            Err(ureq::Error::Status(code, resp)) => {
                let detail = resp.into_string().unwrap_or_default();
                last_err = format!("Deepgram HTTP {code}: {}", detail.trim());
                if is_retriable_status(code) && attempt < 2 {
                    thread::sleep(Duration::from_millis(300 * u64::from(attempt + 1)));
                    continue;
                }
                return Err(last_err);
            }
            Err(ureq::Error::Transport(t)) => {
                last_err = format!("Deepgram network error: {t}");
                if attempt < 2 {
                    thread::sleep(Duration::from_millis(300 * u64::from(attempt + 1)));
                    continue;
                }
                return Err(last_err);
            }
        }
    }
    Err(last_err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multipart_preserves_fields_and_wav_bytes() {
        let wav = b"RIFF1234WAVE";
        let body = build_cohere_multipart("B123", "cohere-transcribe-2.0", "en", wav);
        let as_str = String::from_utf8_lossy(&body);
        assert!(as_str.contains("name=\"model\"\r\n\r\ncohere-transcribe-2.0"));
        assert!(as_str.contains("name=\"language\"\r\n\r\nen"));
        assert!(as_str.contains("filename=\"audio.wav\""));
        assert!(body.windows(wav.len()).any(|w| w == wav));
        assert!(as_str.ends_with("--B123--\r\n"));
    }

    #[test]
    fn parses_cohere_and_deepgram_json() {
        assert_eq!(
            extract_cohere_text(r#"{"text":" hello world "}"#).unwrap(),
            "hello world"
        );
        assert_eq!(
            extract_deepgram_text(
                r#"{"results":{"channels":[{"alternatives":[{"transcript":" nova three "}]}]}}"#
            )
            .unwrap(),
            "nova three"
        );
    }
}
