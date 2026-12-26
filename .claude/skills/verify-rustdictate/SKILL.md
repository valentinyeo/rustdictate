---
name: verify-rustdictate
description: Drive the compiled rustdictate binary end-to-end against local mock Cohere Transcribe 2 and Deepgram Nova-3 HTTP servers to verify multipart WAV upload, 429 retry recovery, keyterm query encoding, and hook-free hotkey safety with zero paid API calls.
---

# Verify rustdictate

## Launch

Build the release binary on GitHub Actions (`ubuntu-latest` or `windows-latest`):

```sh
cargo build --release
```

Do not build locally on shared VPS hosts.

## Doctor

```sh
target/release/rustdictate --doctor
```

Expected: exit code `0`, stdout containing `ok version=`, `provider=`, and `hook_free=true`.

## Drive

Run the bundled end-to-end verification harness with local mock Cohere and Deepgram HTTP servers:

```sh
python3 .claude/skills/verify-rustdictate/scripts/verify.py --bin target/release/rustdictate
```

The harness runs `--version`, `--doctor`, and `--self-test`, generates a 16 kHz mono WAV fixture, drives `--transcribe` against mock Cohere `/v2/audio/transcriptions` (proving `Bearer` auth, multipart fields, and automatic retry recovery after HTTP 429) and mock Deepgram `/v1/listen` (proving `Token` auth, `nova-3`, and encoded `keyterm` params), and scans `src/` to prove zero `WH_KEYBOARD_LL` calls exist.

## Evidence

CI logs capture every mock request assertion and binary output on both Linux and Windows runners.

## Cleanup

Temporary WAV and config directories are removed in a `finally` block and the local mock HTTP server shuts down cleanly on exit.

## Helpers

- `.claude/skills/verify-rustdictate/scripts/verify.py`
- `.claude/skills/verify-rustdictate/features/README.md`
