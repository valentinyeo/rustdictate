# Audio Capture, Adaptive VAD, Tray & Hook-Free Hotkeys

## Scope
- `src/core/audio.rs`
- `src/core/vad.rs`
- `src/main.rs`

## User Flow
Launch `rustdictate.exe` on Windows; speak naturally in Always-On VAD mode (or hold `Ctrl+Alt+Space` in Push-to-Talk mode) to transcribe and paste into the active window while preserving clipboard contents. Toggle pause with `Ctrl+Alt+X` or left-click the tray icon.

## Automated Proof
`rustdictate --self-test` verifies 16 kHz mono WAV encoding, 120 Hz rumble filtering, VAD start/pause detection, and utterance bounds. `verify.py` verifies `hook_free=true` and zero `WH_KEYBOARD_LL` references across `src/` (audited after packed `WAVEINCAPSW` alignment and rustfmt cleanup).
