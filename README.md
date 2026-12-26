# rustdictate

Lightweight Windows dictation tray app and cross-platform CLI rewritten in Rust from [go-dictate](https://github.com/valentinyeo/go-dictate), with **Cohere Transcribe 2** (`cohere-transcribe-2.0` / `cohere-transcribe-2.0-nano`) as default and **Deepgram Nova-3** as a live-switchable fallback.

## Features

- **Real-time WebRTC AEC3 Echo Cancellation:** Captures live Windows system playback via WASAPI loopback and cancels YouTube narration, video audio, and speaker bleed in pure Rust (`aec3`) before VAD or STT ever sees it.
- **Dual engines:** Switch live between Cohere Transcribe 2, Cohere Transcribe 2 Nano, and Deepgram Nova-3 right from the system tray menu or `Ctrl+Alt+P`.
- **Always-on VAD + Push-to-Talk:** Adaptive noise-floor voice activity detection with pre-roll audio capture, Train/Noisy Travel rumble filter, and optional `Ctrl+Alt+Space` Push-to-Talk mode.
- **Safe clipboard paste-restore:** Preserves your existing clipboard when pasting transcripts, or switches to direct Unicode typing (`injection = "type"`).
- **Hook-free global hotkeys:** `Ctrl+Alt+X` (Pause/Resume), `Ctrl+Alt+L` (EN/DE toggle), `Ctrl+Alt+M` (Cycle Mic), `Ctrl+Alt+P` (Switch Engine). Zero `WH_KEYBOARD_LL` hooks.
- **Existing config compatibility:** Reads `%APPDATA%\dictation\config.toml` directly alongside existing Deepgram settings and keyterms.

## Download

Pre-built Windows (`rustdictate-windows-x64.exe`) and Linux (`rustdictate-linux-x64`) binaries with `SHA256SUMS.txt` are published on [GitHub Releases](https://github.com/valentinyeo/rustdictate/releases).

## Verification

- End-to-end verification skill (local mock Cohere + Deepgram HTTP server, zero paid calls): `.claude/skills/verify-rustdictate/SKILL.md`
- Formal invariant & mutation proof skill: `.claude/skills/formal-verify-rustdictate/SKILL.md`
