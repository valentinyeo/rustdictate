---
name: formal-verify-rustdictate
description: Property-based formal verification for rustdictate WAV framing, Cohere multipart payloads, VAD pre-roll/utterance bounds, and API key non-leakage.
---

# Formal Verification for rustdictate

## Covered Properties

1. **WAV RIFF/data conservation (`src/core/audio.rs`):** Across 512 random PCM buffers, RIFF chunk size, data chunk size, and byte length match `44 + samples.len() * 2` exactly.
2. **Cohere multipart integrity (`src/core/stt.rs`):** Across 512 random models, language codes, and binary audio payloads, boundary framing and exact payload bytes are always preserved.
3. **Secret non-leakage (`src/core/config.rs`):** Across 512 random API keys, `Debug` formatting of `ApiKey` never contains the raw secret.
4. **Utterance & VAD bounds (`src/core/vad.rs`):** Across 512 random event traces, pre-roll never exceeds `max_pre_roll_chunks` and emitted utterances never exceed `max_utterance_samples`.

## How to Run

On GitHub Actions (never on shared VPS hosts):

```sh
cargo test --test formal_invariants
python3 .claude/skills/formal-verify-rustdictate/scripts/check-mutation.py
```

## Coverage Record

- Files: `src/core/aec.rs`, `src/core/audio.rs`, `src/core/config.rs`, `src/core/stt.rs`, `src/core/vad.rs`
- Sync status: verified with v0.2.2 paced WASAPI loopback, Condvar idle sleep, display-off suspend, and clipboard-free Unicode typing default
