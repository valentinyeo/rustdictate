# Audio Capture, Adaptive VAD, Tray & Hook-Free Hotkeys

## Scope
- `src/core/aec.rs`
- `src/core/audio.rs`
- `src/core/vad.rs`
- `src/main.rs`

## User Flow
Launch `rustdictate.exe` on Windows; WASAPI loopback captures system playback (YouTube, video, music) and pure-Rust WebRTC AEC3 cancels speaker bleed in real time before VAD/STT so computer audio is never transcribed. Speak naturally in Always-On VAD mode (or hold `Ctrl+Alt+Space` in Push-to-Talk mode) to transcribe and paste while preserving clipboard contents.

## Automated Proof
`rustdictate --self-test` verifies >12 dB WebRTC AEC3 echo suppression on delayed broadband speaker bleed, 16 kHz mono WAV encoding, 48 kHz -> 16 kHz loopback resampling, 120 Hz rumble filtering, VAD start/pause detection, and utterance bounds. `verify.py` verifies `aec3_echo_cancel=true`, `hook_free=true`, and zero `WH_KEYBOARD_LL` references across `src/` (audited for v0.2.2 paced WASAPI loopback, Condvar idle sleep, Push-to-Talk idle capture gating, and GUID_CONSOLE_DISPLAY_STATE display-off suspend).
