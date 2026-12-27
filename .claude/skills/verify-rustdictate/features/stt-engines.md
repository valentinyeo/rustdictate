# Cohere Transcribe 2 & Deepgram Nova-3 Engines

## Scope
- `src/core/stt.rs`
- `src/core/config.rs`

## User Flow
Switch between Cohere Transcribe 2 (`cohere-transcribe-2.0`), Cohere Transcribe 2 Nano (`cohere-transcribe-2.0-nano`), and Deepgram Nova-3 (`nova-3`) via the tray menu, `Ctrl+Alt+P`, or `--transcribe <wav> --provider <cohere|deepgram>`.

## Automated Proof
`verify.py` drives the real compiled binary against a local mock HTTP server implementing `/v2/audio/transcriptions` (including HTTP 429 retry) and `/v1/listen`, asserting exact auth headers, multipart WAV fields, and returned transcripts (audited for v0.2.2 default `injection = "type"` clipboard-free Unicode typing).
